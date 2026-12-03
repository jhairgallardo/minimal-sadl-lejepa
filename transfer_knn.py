"""Weighted kNN evaluation of a frozen encoder.

The k nearest neighbors of each image, by cosine similarity, vote for their
labels with weights ``exp(similarity / T)``, as in DINO. k and T are chosen
on the validation split with the training split as the neighbor pool; the
test split is then evaluated once with the training and validation splits
together as the pool, as the linear evaluation refits on both.

The features are the same as in the linear evaluation (``--features``):
by default the concatenated CLS tokens of the last two blocks, or the final
CLS token alone. They are not centered: a component shared by all images
stays in the cosine similarity, unlike in a linear probe, which can absorb
it in its bias. As a control, the same evaluation is also reported on
centered features, with the mean of the neighbor pool subtracted.
"""

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from lightning.fabric import Fabric
from torch.utils.data import DataLoader

from datasets_utils import load_linear_dataset
from transfer_linear import FEATURES_HELP, extract_features, load_encoder
from utils import Tee, format_duration, save_args

QUERY_CHUNK = 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="kNN Eval")
    parser.add_argument(
        "--dataset",
        type=str,
        default="im100",
        choices=[
            "im100", "cifar10", "cifar100", "food101", "pets", "flowers102",
            "caltech101", "cars", "aircraft", "dtd", "sun397", "mit67",
            "cub200",
        ],
    )
    parser.add_argument(
        "--data_path", type=str, default="/data/datasets/ImageNet-100"
    )
    parser.add_argument("--pretrained_encoder", type=str, required=True)
    parser.add_argument(
        "--vision_model", type=str, default="vit_small_patch16_224"
    )
    parser.add_argument(
        "--metric",
        type=str,
        required=True,
        choices=["micro", "macro"],
        help="Top-1 accuracy used on the validation split to choose k and "
        "T: micro (top-1) or macro (mean per-class).",
    )
    parser.add_argument(
        "--features",
        type=str,
        default="concat",
        choices=["concat", "last"],
        help=FEATURES_HELP,
    )
    parser.add_argument(
        "--ks", nargs="+", type=int, default=[1, 3, 5, 10, 20, 50, 100, 200]
    )
    parser.add_argument(
        "--temperatures", nargs="+", type=float, default=[0.02, 0.07, 0.2]
    )
    parser.add_argument("--bs", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--save_dir", type=str, default="results/knn")
    return parser.parse_args()


def main():
    start_time = time.perf_counter()
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    # Configure logging and single-GPU float32 evaluation.
    fabric = Fabric(
        accelerator="gpu", strategy="auto", devices=1, precision="32-true"
    )
    fabric.launch()
    sys.stdout = Tee(os.path.join(args.save_dir, "log.log"))
    save_args(args, args.save_dir)

    # Extract the features once; CUB's crops are averaged per image.
    image_datasets = load_linear_dataset(
        name=args.dataset, root=args.data_path
    )
    encoder = load_encoder(
        args.pretrained_encoder, args.vision_model, args.features
    )
    encoder = encoder.to(fabric.device)
    (train_x, train_y), (val_x, val_y), (test_x, test_y) = [
        extract_features(
            encoder,
            DataLoader(
                dataset,
                batch_size=args.bs,
                shuffle=False,
                drop_last=False,
                num_workers=args.workers,
                pin_memory=True,
            ),
            fabric,
            split,
            crops="mean",
        )
        for dataset, split in zip(image_datasets, ("train", "val", "test"))
    ]
    del encoder
    torch.cuda.empty_cache()

    labels = (train_y, val_y, test_y)
    num_classes = int(max(y.max().item() for y in labels)) + 1
    fabric.print(
        f"Features: train={len(train_y)} | val={len(val_y)} | "
        f"test={len(test_y)} | dim={train_x.shape[1]} | classes={num_classes}"
    )
    fabric.print(f"Choosing k and T by validation acc_top1_{args.metric}.")

    trainval_x = torch.cat([train_x, val_x])
    trainval_y = torch.cat([train_y, val_y])
    key = f"acc_top1_{args.metric}"
    results = {}
    for variant in ("raw", "centered"):
        fabric.print(f"\n{variant} features")
        # Choose k and T on the validation split, with train as the pool.
        neighbors = nearest_neighbors(
            *prepare(val_x, train_x, variant), max(args.ks)
        )
        best = None
        for k in sorted(args.ks):
            for temperature in sorted(args.temperatures):
                preds = weighted_vote(
                    *neighbors, train_y, k, temperature, num_classes
                )
                metrics = accuracy(preds, val_y)
                fabric.print(
                    f"k={k} T={temperature:g} | val: {format_metrics(metrics)}"
                )
                if best is None or metrics[key] > best["val"][key]:
                    best = {"k": k, "T": temperature, "val": metrics}

        # Evaluate the test split once, with train and val as the pool.
        neighbors = nearest_neighbors(
            *prepare(test_x, trainval_x, variant), best["k"]
        )
        preds = weighted_vote(
            *neighbors, trainval_y, best["k"], best["T"], num_classes
        )
        best["test"] = accuracy(preds, test_y)
        fabric.print(
            f"Best: k={best['k']} T={best['T']:g} | "
            f"val: {format_metrics(best['val'])}\n"
            f"Test: {format_metrics(best['test'])}"
        )
        results[variant] = best

    with open(os.path.join(args.save_dir, "results.json"), "w") as file:
        json.dump(results, file, indent=2)
    fabric.print("")
    prefixes = {"raw": "Report", "centered": "Report (centered)"}
    for variant, prefix in prefixes.items():
        best = results[variant]
        fabric.print(
            f"{prefix}: {key}={best['test'][key]:.2f}% (top-1 {args.metric}, "
            f"test, k={best['k']}, T={best['T']:g})"
        )
    fabric.print(
        f"\nTotal time: {format_duration(time.perf_counter() - start_time)}"
    )


def prepare(queries, pool, variant):
    """Return unit-length queries and pool; ``centered`` first subtracts
    the pool mean from both."""
    if variant == "centered":
        mean = pool.mean(dim=0)
        queries, pool = queries - mean, pool - mean
    return F.normalize(queries, dim=1), F.normalize(pool, dim=1)


@torch.no_grad()
def nearest_neighbors(queries, pool, k):
    """Return the similarities and pool indices of each query's k nearest
    neighbors, most similar first. Inputs are unit-length rows, so the dot
    product is the cosine similarity."""
    k = min(k, len(pool))
    similarities, indices = [], []
    for chunk in queries.split(QUERY_CHUNK):
        top = (chunk @ pool.T).topk(k, dim=1)
        similarities.append(top.values)
        indices.append(top.indices)
    return torch.cat(similarities), torch.cat(indices)


@torch.no_grad()
def weighted_vote(
    similarities, indices, pool_labels, k, temperature, num_classes
):
    """Predict each query's class from its k nearest neighbors.

    Each neighbor votes for its label with weight ``exp(similarity / T)``.
    Subtracting each query's top similarity keeps the exponentials finite and
    does not change the prediction.
    """
    similarities, indices = similarities[:, :k], indices[:, :k]
    weights = ((similarities - similarities[:, :1]) / temperature).exp()
    votes = torch.zeros(
        len(similarities), num_classes, device=similarities.device
    )
    votes.scatter_add_(1, pool_labels[indices], weights)
    return votes.argmax(dim=1)


def accuracy(preds, labels):
    """Return top-1 micro and macro accuracy in percent.

    Macro accuracy averages per-class accuracy over the classes present, as
    in the linear evaluation.
    """
    correct = (preds == labels).float()
    class_correct = torch.bincount(labels, weights=correct)
    class_counts = torch.bincount(labels)
    present = class_counts > 0
    class_accuracy = class_correct[present] / class_counts[present]
    return {
        "acc_top1_micro": 100.0 * correct.mean().item(),
        "acc_top1_macro": 100.0 * class_accuracy.mean().item(),
    }


def format_metrics(metrics):
    """Format accuracy metrics for the log."""
    return (
        f"acc_top1_micro={metrics['acc_top1_micro']:.2f}% | "
        f"acc_top1_macro={metrics['acc_top1_macro']:.2f}%"
    )


if __name__ == "__main__":
    main()
