"""Dataset loading, deterministic train/val splitting, and fast tensor preprocessing for CIFAR-10."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

CIFAR10_CLASSES = (
    "aeroplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


def compute_stratified_split(
    targets: np.ndarray,
    val_size: int = 5000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create a deterministic stratified train/validation index split."""
    rng = np.random.default_rng(seed)
    classes = np.unique(targets)
    val_per_class = val_size // len(classes)
    if val_per_class * len(classes) != val_size:
        raise ValueError(f"val_size ({val_size}) must be divisible by {len(classes)} classes.")

    train_indices = []
    val_indices = []
    for cls in classes:
        cls_idx = np.where(targets == cls)[0]
        rng.shuffle(cls_idx)
        val_indices.append(cls_idx[:val_per_class])
        train_indices.append(cls_idx[val_per_class:])

    train_idx = np.concatenate(train_indices)
    val_idx = np.concatenate(val_indices)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def compute_channel_stats(images_nchw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-channel mean and std (shape [1, 3, 1, 1]) from float32 NCHW images in [0, 1]."""
    mean = images_nchw.mean(dim=(0, 2, 3), keepdim=True)
    std = images_nchw.std(dim=(0, 2, 3), keepdim=True)
    return mean, std


def apply_batch_augmentation(
    images: torch.Tensor,
    max_deg: float = 10.0,
    max_shift: float = 0.1,
    flip_prob: float = 0.5,
) -> torch.Tensor:
    """Apply independent random horizontal flip, rotation, and translation per image in a batch."""
    b, _, h, w = images.shape
    device = images.device

    # Independent per-image horizontal flip
    flip_mask = torch.rand(b, device=device) < flip_prob
    out = images.clone()
    if flip_mask.any():
        out[flip_mask] = torch.flip(out[flip_mask], dims=[3])

    # Independent per-image affine transformation (small rotation +-10 deg, translation +-10%)
    angles = (torch.rand(b, device=device) * 2.0 - 1.0) * (max_deg * np.pi / 180.0)
    tx = (torch.rand(b, device=device) * 2.0 - 1.0) * (2.0 * max_shift)
    ty = (torch.rand(b, device=device) * 2.0 - 1.0) * (2.0 * max_shift)

    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)
    theta = torch.zeros(b, 2, 3, device=device, dtype=images.dtype)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, size=(b, images.size(1), h, w), align_corners=False)
    return F.grid_sample(out, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def get_dataloaders(
    data_dir: str | Path = "data",
    batch_size: int = 128,
    val_size: int = 5000,
    seed: int = 42,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, object]]:
    """Build fast pre-tensorised train, validation, and held-out test DataLoaders for CIFAR-10.

    The 50,000-image CIFAR-10 training partition is split into (50,000 - val_size)
    training images and val_size validation images using a fixed stratified seed.
    Channel normalisation statistics are computed exclusively on the training split.
    The 10,000-image test partition remains strictly untouched during training and tuning.
    """
    data_path = Path(data_dir)
    raw_train = datasets.CIFAR10(root=data_path, train=True, download=True)
    raw_test = datasets.CIFAR10(root=data_path, train=False, download=True)

    targets = np.asarray(raw_train.targets)
    train_idx, val_idx = compute_stratified_split(targets, val_size=val_size, seed=seed)

    all_train_x = torch.from_numpy(raw_train.data).permute(0, 3, 1, 2).float() / 255.0
    all_train_y = torch.tensor(raw_train.targets, dtype=torch.long)

    train_x_raw = all_train_x[train_idx]
    mean, std = compute_channel_stats(train_x_raw)

    train_x = (train_x_raw - mean) / std
    train_y = all_train_y[train_idx]
    val_x = (all_train_x[val_idx] - mean) / std
    val_y = all_train_y[val_idx]

    test_x = (torch.from_numpy(raw_test.data).permute(0, 3, 1, 2).float() / 255.0 - mean) / std
    test_y = torch.tensor(raw_test.targets, dtype=torch.long)

    train_ds = TensorDataset(train_x, train_y)
    val_ds = TensorDataset(val_x, val_y)
    test_ds = TensorDataset(test_x, test_y)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=256,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=256,
        shuffle=False,
        num_workers=num_workers,
    )

    metadata = {
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
        "mean": tuple(float(v) for v in mean.squeeze().tolist()),
        "std": tuple(float(v) for v in std.squeeze().tolist()),
        "seed": seed,
        "batch_size": batch_size,
    }
    return train_loader, val_loader, test_loader, metadata
