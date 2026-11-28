"""Video-frame dataset and batch samplers for SSL pretraining.

Frames come from ``video2frames.py``: time-ordered JPEGs plus a
``meta.json``. ``VideoFrames`` subsamples them to a training frame rate and
returns augmented views without labels. Two samplers set how batches are
formed: ``ShuffledFrameSampler`` (random frames) and
``TemporalWindowBatchSampler`` (consecutive frames). Both split their
indices across GPUs themselves, so set up the dataloader with
``use_distributed_sampler=False`` in Fabric.
"""

import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

from datasets_utils import MultiView, ssl_view_transform


class VideoFrames(Dataset):
    """Frames of one video, subsampled to ``fps`` and kept in time order.

    ``frames_dir`` is an output folder of ``video2frames.py``. Every k-th
    frame is used, with k chosen so the frame rate matches ``fps`` within
    1%. Each item stacks ``num_views`` augmented views of one frame, shaped
    ``(num_views, 3, 224, 224)``; there are no labels.
    """

    def __init__(self, frames_dir, fps, num_views):
        frames_dir = Path(frames_dir)
        with open(frames_dir / "meta.json") as file:
            meta = json.load(file)

        source_fps = meta["fps_float"]
        stride = round(source_fps / fps)
        if stride < 1 or abs(source_fps / stride - fps) > 0.01 * fps:
            raise ValueError(
                f"fps={fps} is not the frames' {source_fps:.3f} fps divided "
                "by a whole number."
            )
        self.stride = stride
        self.fps = source_fps / stride
        self.paths = [
            frames_dir / (meta["filename_format"] % index)
            for index in range(0, meta["num_frames"], stride)
        ]
        self.transform = MultiView(ssl_view_transform(), num_views)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            image = image.convert("RGB")
        return self.transform(image)


class ShuffledFrameSampler(Sampler):
    """Random frames, ``samples_per_epoch`` per epoch, split across GPUs.

    Each epoch concatenates random permutations of all frames until it has
    enough indices, so every frame appears about equally often. The order
    depends only on ``seed`` and the epoch, so every GPU builds the same
    list and GPU ``rank`` takes every ``num_replicas``-th index.
    """

    def __init__(
        self, num_frames, samples_per_epoch, num_replicas, rank, seed
    ):
        self.num_frames = num_frames
        self.num_samples = samples_per_epoch // num_replicas
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        # Count epochs here too, in case nothing calls set_epoch.
        self.epoch += 1
        total = self.num_samples * self.num_replicas
        num_permutations = -(-total // self.num_frames)
        indices = torch.cat(
            [
                torch.randperm(self.num_frames, generator=generator)
                for _ in range(num_permutations)
            ]
        )[:total]
        return iter(indices[self.rank :: self.num_replicas].tolist())

    def __len__(self):
        return self.num_samples


class TemporalWindowBatchSampler(Sampler):
    """Batches of consecutive frames, one window per global batch.

    Each step draws a random start ``s``. The global batch is the
    ``batch_size * num_replicas`` consecutive frames from ``s``, and GPU
    ``rank`` gets the ``batch_size`` of them that start at
    ``s + rank * batch_size``. Starts depend only on ``seed`` and the epoch,
    so every GPU agrees on the window. An epoch has
    ``samples_per_epoch // (batch_size * num_replicas)`` steps.
    """

    def __init__(
        self,
        num_frames,
        batch_size,
        samples_per_epoch,
        num_replicas,
        rank,
        seed,
    ):
        self.window = batch_size * num_replicas
        if self.window > num_frames:
            raise ValueError(
                f"A window of {self.window} frames does not fit in "
                f"{num_frames} frames."
            )
        self.num_frames = num_frames
        self.batch_size = batch_size
        self.num_batches = samples_per_epoch // self.window
        self.rank = rank
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        # Fabric does not call set_epoch on a custom batch sampler, so
        # count epochs here.
        self.epoch += 1
        starts = torch.randint(
            0,
            self.num_frames - self.window + 1,
            (self.num_batches,),
            generator=generator,
        )
        offset = self.rank * self.batch_size
        return iter(
            list(range(start + offset, start + offset + self.batch_size))
            for start in starts.tolist()
        )

    def __len__(self):
        return self.num_batches
