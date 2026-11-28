"""Pretrain LeJEPA, optionally with SADL, on the frames of one video.

Frames come from ``video2frames.py``. Batches hold random frames
(``--batch_mode shuffle``) or consecutive frames (``temporal``). The frames
have no labels, so there is no online probe; evaluate the checkpoints with
``transfer_linear.py``. The defaults are the LeJEPA + SADL run of the
README; ``--sadl_coef 0`` trains plain LeJEPA.
"""

import argparse
import math
import os
import sys
import time

import timm
import torch
from lightning.fabric import Fabric
from lightning.fabric.loggers import TensorBoardLogger
from torch.optim.lr_scheduler import LambdaLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from torchmetrics import MeanMetric
from tqdm import tqdm

from datasets_video_utils import (
    ShuffledFrameSampler,
    TemporalWindowBatchSampler,
    VideoFrames,
)
from jepa_models import LeJEPA
from sigreg import SIGReg
from utils import Tee, format_duration, save_args


def parse_args() -> argparse.Namespace:
    """Parse the data, optimization, and output settings."""
    parser = argparse.ArgumentParser(description="Video pretraining")
    parser.add_argument(
        "--frames_dir",
        type=str,
        required=True,
        help="Frames folder written by video2frames.py.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=3.75,
        help="Training frame rate; the frames' rate divided by a whole "
        "number.",
    )
    parser.add_argument(
        "--batch_mode",
        default="temporal",
        choices=["shuffle", "temporal"],
        help="shuffle: random frames; temporal: each global batch is one "
        "window of consecutive frames.",
    )
    parser.add_argument(
        "--samples_per_epoch",
        type=int,
        default=126689,
        help="Frames per epoch (default: the ImageNet-100 training set "
        "size, so the number of updates matches).",
    )
    parser.add_argument(
        "--vision_model", type=str, default="vit_small_patch16_224"
    )
    parser.add_argument(
        "--proj_dim",
        type=int,
        default=64,
        help="Output dimension of the projector (the SIGReg embedding).",
    )
    parser.add_argument("--num_views", type=int, default=2)
    parser.add_argument("--devices", type=int, default=4)
    parser.add_argument(
        "--strategy", default="ddp", choices=["auto", "ddp"]
    )
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--warmup_epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--wd", type=float, default=5e-2)
    parser.add_argument(
        "--bs", type=int, default=128, help="Batch size per GPU."
    )
    parser.add_argument("--lamb", type=float, default=0.01)
    parser.add_argument(
        "--sadl_coef",
        type=float,
        default=0.01,
        help="SADL Supply Regularizer weight; 0 trains plain LeJEPA.",
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_dir", type=str, default="results/ssl_video")
    args = parser.parse_args()
    return args


def main():
    start_time = time.perf_counter()

    # Parse arguments
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    # Set up logging and Fabric
    tb_logger = TensorBoardLogger(
        root_dir=os.path.join(args.save_dir, "logs"), name="tb_logs"
    )
    fabric = Fabric(
        accelerator="gpu",
        strategy=args.strategy,
        devices=args.devices,
        precision="bf16-mixed",
        loggers=[tb_logger],
    )
    fabric.launch()

    # Write the log and arguments files only on rank zero.
    if fabric.is_global_zero:
        sys.stdout = Tee(os.path.join(args.save_dir, "log.log"))
        save_args(args, args.save_dir)

    # Seed for reproducibility
    fabric.seed_everything(args.seed)

    # Load the frames. The samplers split them across GPUs themselves.
    train_dataset = VideoFrames(
        args.frames_dir, fps=args.fps, num_views=args.num_views
    )
    if args.batch_mode == "shuffle":
        sampler = ShuffledFrameSampler(
            len(train_dataset),
            args.samples_per_epoch,
            num_replicas=fabric.world_size,
            rank=fabric.global_rank,
            seed=args.seed,
        )
        batching = {
            "sampler": sampler,
            "batch_size": args.bs,
            "drop_last": True,
        }
    else:
        batch_sampler = TemporalWindowBatchSampler(
            len(train_dataset),
            args.bs,
            args.samples_per_epoch,
            num_replicas=fabric.world_size,
            rank=fabric.global_rank,
            seed=args.seed,
        )
        batching = {"batch_sampler": batch_sampler}
    train_dl = DataLoader(
        train_dataset,
        **batching,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    train_dl = fabric.setup_dataloaders(
        train_dl, use_distributed_sampler=False
    )
    fabric.print(
        f"Frames: {len(train_dataset)} from {args.frames_dir} "
        f"(every {train_dataset.stride}, {train_dataset.fps:.3f} fps) | "
        f"batch mode: {args.batch_mode} | {len(train_dl)} steps per epoch, "
        f"{args.epochs * len(train_dl)} updates"
    )

    # Create the ViT encoder without a classification head; its output
    # is the final-norm CLS token.
    if "vit" not in args.vision_model:
        raise ValueError(
            f"Only timm ViT encoders are supported, got {args.vision_model!r}."
        )
    vision_encoder = timm.create_model(
        args.vision_model,
        pretrained=False,
        num_classes=0,
        global_pool="token",
        drop_path_rate=0.1,
    )

    # Construct LeJEPA with the configured SIGReg regularizer.
    sigreg = SIGReg(
        knots=17,
        num_proj=1024,
        distributed=fabric.world_size > 1,
    )
    ssl_model = LeJEPA(
        vision_encoder=vision_encoder,
        sigreg=sigreg,
        lamb=args.lamb,
        sadl_coef=args.sadl_coef,
        proj_dim=args.proj_dim,
    )
    ssl_model = fabric.setup_module(ssl_model)

    # Define the optimizer (no probe, so a single parameter group)
    optimizer = torch.optim.AdamW(
        ssl_model.parameters(), lr=args.lr, weight_decay=args.wd
    )

    # Define the learning-rate scheduler
    warmup_steps = args.warmup_epochs * len(train_dl)
    total_steps = args.epochs * len(train_dl)
    s1 = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_steps)
    def ssl_lr_factor(step):
        """Cosine decay from the SSL base rate to one thousandth of it."""
        progress = step / (total_steps - warmup_steps)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return 0.001 + 0.999 * cosine
    s2 = LambdaLR(optimizer, lr_lambda=ssl_lr_factor)
    scheduler = SequentialLR(
        optimizer, schedulers=[s1, s2], milestones=[warmup_steps]
    )

    # Set up the optimizer with Fabric
    optimizer = fabric.setup_optimizers(optimizer)

    # Training loop
    for epoch in range(args.epochs):
        epoch_start = time.perf_counter()
        fabric.print(f"\nEpoch {epoch + 1}/{args.epochs}")
        train_step(ssl_model, train_dl, optimizer, scheduler, fabric)
        if (epoch + 1) % 50 == 0 or epoch == args.epochs - 1:
            # Save each SSL submodule's weights under its own name.
            fabric.save(
                os.path.join(args.save_dir, f"model_epoch_{epoch}.pth"),
                dict(ssl_model.module.named_children()),
            )
        now = time.perf_counter()
        fabric.print(
            f"Time: epoch={format_duration(now - epoch_start)} | "
            f"elapsed={format_duration(now - start_time)}"
        )

    fabric.barrier()  # Wait for all processes before finishing.
    fabric.print(
        f"\nTotal time: {format_duration(time.perf_counter() - start_time)}"
    )
    fabric.print("\nEND")

    return None


def train_step(ssl_model, train_dl, optimizer, scheduler, fabric):
    """Training step with batch progress and returned epoch metrics."""
    ssl_model.train()

    loss_means = {}
    with tqdm(
        train_dl,
        desc="Training",
        leave=False,
        dynamic_ncols=True,
        disable=not fabric.is_global_zero,
    ) as progress:
        for views in progress:
            optimizer.zero_grad(set_to_none=True)
            losses = ssl_model(views)
            fabric.backward(losses["ssl_loss"])
            optimizer.step()

            batch_losses = {
                name: value.detach() for name, value in losses.items()
            }
            for name, value in batch_losses.items():
                if name not in loss_means:
                    loss_means[name] = MeanMetric().to(fabric.device)
                loss_means[name].update(value, weight=views.size(0))

            metrics = {
                f"train/{name}": value for name, value in batch_losses.items()
            }
            fabric.log_dict(metrics, step=scheduler.last_epoch)
            scheduler.step()

            if fabric.is_global_zero:
                # Keep the bar short: SADL diagnostics (sadl/...) are logged
                # to TensorBoard and the epoch summary instead.
                postfix = {
                    name: f"{value.item():.4g}"
                    for name, value in batch_losses.items()
                    if "/" not in name
                }
                progress.set_postfix(postfix)

    epoch_losses = {
        name: metric.compute().item() for name, metric in loss_means.items()
    }
    metrics = {
        f"train_epoch/{name}": value for name, value in epoch_losses.items()
    }
    fabric.log_dict(metrics, step=scheduler.last_epoch)
    summary = " | ".join(
        f"{name}={value:.4g}" for name, value in epoch_losses.items()
    )
    fabric.print(f"Training: {summary}")
    return metrics


if __name__ == "__main__":
    main()
