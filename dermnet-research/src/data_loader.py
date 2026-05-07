"""
src/data_loader.py
──────────────────
DermNet 23-class DataLoader with:
  • ImageFolder-based loading (train/ and test/ directory layout)
  • Weighted Random Sampler to correct severe class imbalance
  • MixUp / CutMix collate function
  • Normalisation matching ConvNeXt V2 pretrain (ImageNet stats)
  • Deterministic val/test transforms at 384px

Dataset structure expected on disk:
    data/dermnet/
    ├── train/
    │   ├── Acne and Rosacea/          (≈459 images)
    │   ├── Eczema/                    (≈1677 images)
    │   └── ...  (23 classes total)
    └── test/
        ├── Acne and Rosacea/
        └── ...

Total ≈ 19,500 images across 23 classes.  Split: ~15,557 train / ~2,001 val+test.
"""

from __future__ import annotations

import os
import random
from collections import Counter
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.datasets import ImageFolder


# ──────────────────────────────────────────────────────────────────────────────
# ImageNet normalisation constants (matching ConvNeXt V2 pretrain)
# ──────────────────────────────────────────────────────────────────────────────
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

# DermNet 23 class names (canonical order from Kaggle / original dataset)
DERMNET_CLASSES = [
    "Acne and Rosacea",
    "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions",
    "Atopic Dermatitis",
    "Bullous Disease",
    "Cellulitis Impetigo and other Bacterial Infections",
    "Eczema",
    "Exanthems and Drug Eruptions",
    "Hair Loss Alopecia and other Hair Diseases",
    "Herpes HPV and other STDs",
    "Light Diseases and Disorders of Pigmentation",
    "Lupus and other Connective Tissue diseases",
    "Melanoma Skin Cancer Nevi and Moles",
    "Nail Fungus and other Nail Disease",
    "Poison Ivy Photos and other Contact Dermatitis",
    "Psoriasis pictures Lichen Planus and related diseases",
    "Scabies Lyme Disease and other Infestations and Bites",
    "Seborrheic Keratoses and other Benign Tumors",
    "Systemic Disease",
    "Tinea Ringworm Candidiasis and other Fungal Infections",
    "Urticaria Hives",
    "Vascular Tumors",
    "Vasculitis",
    "Warts Molluscum and other Viral Infections",
]
NUM_CLASSES = len(DERMNET_CLASSES)  # 23


# ──────────────────────────────────────────────────────────────────────────────
# Transforms
# ──────────────────────────────────────────────────────────────────────────────
def build_train_transforms(image_size: int = 384) -> T.Compose:
    """
    Augmentation pipeline for training.
    Aggressive augmentation is important given DermNet's limited ~15k train set.
    """
    return T.Compose([
        T.RandomResizedCrop(
            image_size,
            scale=(0.5, 1.0),         # wider crop scale for diversity
            ratio=(0.75, 1.33),
            interpolation=T.InterpolationMode.BICUBIC,
        ),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.1),  # skin lesions can appear in any orientation
        T.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.05,
        ),
        T.RandomRotation(degrees=15),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        T.RandomErasing(p=0.1, scale=(0.02, 0.15)),  # simulate occlusions
    ])


def build_val_transforms(image_size: int = 384) -> T.Compose:
    """Deterministic centre-crop transforms for validation and test."""
    resize_to = int(image_size * 1.125)   # e.g. 384 → 432, then centre crop
    return T.Compose([
        T.Resize(resize_to, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_tta_transforms(image_size: int = 384) -> list[T.Compose]:
    """5-crop TTA: centre + four corners (used at evaluation time)."""
    resize_to = int(image_size * 1.125)
    transforms = []
    for hflip in [False, True]:
        for crop_fn in [T.CenterCrop(image_size), T.FiveCrop(image_size)]:
            base = [
                T.Resize(resize_to, interpolation=T.InterpolationMode.BICUBIC),
            ]
            if hflip:
                base.append(T.RandomHorizontalFlip(p=1.0))
            base += [
                crop_fn,
                T.Lambda(lambda crops: torch.stack([T.ToTensor()(c) for c in crops])
                         if isinstance(crops, tuple) else T.ToTensor()(crops)),
            ]
            transforms.append(T.Compose(base))
    return transforms


# ──────────────────────────────────────────────────────────────────────────────
# MixUp / CutMix collate
# ──────────────────────────────────────────────────────────────────────────────
class MixUpCutMixCollate:
    """
    Collate function that applies MixUp or CutMix to a batch.
    Randomly selects one of the two strategies per batch.
    Produces soft one-hot targets suitable for CrossEntropyLoss(label_smoothing=...).
    """

    def __init__(
        self,
        num_classes: int = 23,
        mixup_alpha: float = 0.2,
        cutmix_alpha: float = 1.0,
        mixup_prob: float = 0.5,   # probability of MixUp vs CutMix
    ) -> None:
        self.num_classes  = num_classes
        self.mixup_alpha  = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.mixup_prob   = mixup_prob

    def _one_hot(self, labels: torch.Tensor) -> torch.Tensor:
        return torch.zeros(labels.size(0), self.num_classes).scatter_(
            1, labels.unsqueeze(1), 1.0
        )

    def _rand_bbox(self, size: tuple, lam: float) -> Tuple[int, int, int, int]:
        W, H = size[3], size[2]
        cut_ratio = np.sqrt(1.0 - lam)
        cut_w = int(W * cut_ratio)
        cut_h = int(H * cut_ratio)
        cx = random.randint(0, W)
        cy = random.randint(0, H)
        x1 = max(cx - cut_w // 2, 0)
        y1 = max(cy - cut_h // 2, 0)
        x2 = min(cx + cut_w // 2, W)
        y2 = min(cy + cut_h // 2, H)
        return x1, y1, x2, y2

    def __call__(self, batch):
        images, labels = zip(*batch)
        images = torch.stack(images)
        labels = torch.tensor(labels, dtype=torch.long)
        targets = self._one_hot(labels)

        if random.random() < self.mixup_prob and self.mixup_alpha > 0:
            # ── MixUp ────────────────────────────────────────────────
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
            idx = torch.randperm(images.size(0))
            images  = lam * images + (1 - lam) * images[idx]
            targets = lam * targets + (1 - lam) * targets[idx]
        else:
            # ── CutMix ───────────────────────────────────────────────
            lam = np.random.beta(self.cutmix_alpha, self.cutmix_alpha)
            idx = torch.randperm(images.size(0))
            x1, y1, x2, y2 = self._rand_bbox(images.size(), lam)
            images[:, :, y1:y2, x1:x2] = images[idx, :, y1:y2, x1:x2]
            lam_actual = 1 - ((x2 - x1) * (y2 - y1) / (images.size(-1) * images.size(-2)))
            targets = lam_actual * targets + (1 - lam_actual) * targets[idx]

        return images, targets


# ──────────────────────────────────────────────────────────────────────────────
# Weighted Random Sampler (class-balance correction)
# ──────────────────────────────────────────────────────────────────────────────
def make_weighted_sampler(dataset: ImageFolder) -> WeightedRandomSampler:
    """
    Creates a WeightedRandomSampler so every class is seen equally per epoch.
    This compensates for DermNet's class imbalance
    (e.g. Eczema ~1677 vs Vasculitis ~27 images in train split).
    """
    class_counts = Counter(dataset.targets)
    class_weights = {
        cls: 1.0 / count for cls, count in class_counts.items()
    }
    sample_weights = [class_weights[label] for label in dataset.targets]
    return WeightedRandomSampler(
        weights     = sample_weights,
        num_samples = len(sample_weights),
        replacement = True,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Dataset statistics (for logging / sanity checks)
# ──────────────────────────────────────────────────────────────────────────────
def print_dataset_stats(dataset: ImageFolder, split: str = "train") -> None:
    counts = Counter(dataset.targets)
    print(f"\n── DermNet {split} split ──────────────────────")
    print(f"  Total images : {len(dataset)}")
    print(f"  Num classes  : {len(dataset.classes)}")
    print(f"  Class distribution:")
    for idx, cls in enumerate(dataset.classes):
        n = counts[idx]
        bar = "█" * (n // 30)
        print(f"    [{idx:02d}] {cls[:45]:<45} {n:>5}  {bar}")
    print()


# ──────────────────────────────────────────────────────────────────────────────
# Main factory — returns (train_loader, val_loader, test_loader)
# ──────────────────────────────────────────────────────────────────────────────
def build_dataloaders(cfg: dict) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """
    Builds train / val / test DataLoaders from the config dict.

    Args:
        cfg: full YAML config dict (keys: data, training).

    Returns:
        Tuple of (train_loader, val_loader, test_loader).
        test_loader may be None if no test/ directory exists.
    """
    data_cfg     = cfg["data"]
    training_cfg = cfg["training"]

    root       = Path(data_cfg["dataset_root"])
    image_size = data_cfg.get("image_size", 384)
    num_workers = data_cfg.get("num_workers", 8)
    pin_memory  = data_cfg.get("pin_memory", True)
    batch_size  = training_cfg.get("batch_size", 16)
    use_sampler = training_cfg.get("weighted_sampler", True)

    # ── Datasets ──────────────────────────────────────────────────────────
    train_dir = root / "train"
    val_dir   = root / "val"    if (root / "val").exists()  else root / "test"
    test_dir  = root / "test"   if (root / "test").exists() else None

    train_dataset = ImageFolder(str(train_dir), transform=build_train_transforms(image_size))
    val_dataset   = ImageFolder(str(val_dir),   transform=build_val_transforms(image_size))

    print_dataset_stats(train_dataset, "train")
    print_dataset_stats(val_dataset,   "val")

    # Verify class alignment with canonical DERMNET_CLASSES
    if sorted(train_dataset.classes) != sorted(DERMNET_CLASSES):
        print(
            "[WARNING] Folder class names don't match canonical DERMNET_CLASSES.\n"
            "          Ensure your dataset directory names match exactly."
        )

    # ── Sampler (train only) ──────────────────────────────────────────────
    sampler  = make_weighted_sampler(train_dataset) if use_sampler else None
    shuffle  = not use_sampler   # mutually exclusive with sampler

    # ── MixUp / CutMix collate ────────────────────────────────────────────
    aug_cfg  = data_cfg.get("augmentation", {}).get("train", {})
    collate  = MixUpCutMixCollate(
        num_classes  = NUM_CLASSES,
        mixup_alpha  = aug_cfg.get("mixup_alpha",  0.2),
        cutmix_alpha = aug_cfg.get("cutmix_alpha", 1.0),
    )

    # ── DataLoaders ───────────────────────────────────────────────────────
    train_loader = DataLoader(
        train_dataset,
        batch_size  = batch_size,
        sampler     = sampler,
        shuffle     = shuffle,
        num_workers = num_workers,
        pin_memory  = pin_memory,
        collate_fn  = collate,
        drop_last   = True,
        persistent_workers = (num_workers > 0),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size  = batch_size * 2,   # no gradients — fit more in memory
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = pin_memory,
        drop_last   = False,
        persistent_workers = (num_workers > 0),
    )

    test_loader = None
    if test_dir and test_dir.exists():
        test_dataset = ImageFolder(str(test_dir), transform=build_val_transforms(image_size))
        print_dataset_stats(test_dataset, "test")
        test_loader = DataLoader(
            test_dataset,
            batch_size  = batch_size * 2,
            shuffle     = False,
            num_workers = num_workers,
            pin_memory  = pin_memory,
            drop_last   = False,
        )

    return train_loader, val_loader, test_loader