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
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision.datasets import ImageFolder


# ──────────────────────────────────────────────────────────────────────────────
# ImageNet normalisation constants (matching ConvNeXt V2 pretrain)
# ──────────────────────────────────────────────────────────────────────────────
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

# DermNet 23 class names — must match exact on-disk folder names (ImageFolder sorts alphabetically)
DERMNET_CLASSES = [
    "Acne and Rosacea Photos",
    "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions",
    "Atopic Dermatitis Photos",
    "Bullous Disease Photos",
    "Cellulitis Impetigo and other Bacterial Infections",
    "Eczema Photos",
    "Exanthems and Drug Eruptions",
    "Hair Loss Photos Alopecia and other Hair Diseases",
    "Herpes HPV and other STDs Photos",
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
    "Vasculitis Photos",
    "Warts Molluscum and other Viral Infections",
]
NUM_CLASSES = len(DERMNET_CLASSES)  # 23

# Class indices (alphabetical ImageFolder order) that struggled on EfficientFormer-v2-L.
# These receive a stronger augmentation pipeline via ClassAwareDermNetDataset.
#
# Critical failures (F1 < 0.60):
#   4  Cellulitis/Bacterial (288 train)    7  Hair Loss/Alopecia (239)
#   13 Contact Dermatitis (260)            6  Exanthems/Drug Eruptions (404)
#   8  Herpes/HPV/STDs (405)
# Moderate failures (F1 0.60–0.70):
#   3  Bullous Disease (448)   9  Light/Pigmentation (568)  10 Lupus (420)
#   14 Psoriasis/Lichen (1405) 15 Scabies/Bites (431)       21 Vasculitis (416)
WEAK_CLASS_INDICES: frozenset[int] = frozenset({3, 4, 6, 7, 8, 9, 10, 13, 14, 15, 21})

# Classes involved in the 5 highest-confusion pairs from EfficientFormer-v2-L analysis.
# SupCon in the trainer is restricted to batches containing these classes so gradients
# sharpen the specific decision boundaries that are actually confused.
#   cellulitis(4)↔eczema(5)   contact_derm(13)↔psoriasis(14)
#   exanthems/drug(6)          herpes(8)↔warts(22)   hair_loss(7)
#   bullous(3)  lupus(10)  light/pig(9)  scabies(15)  vasculitis(21)
CONFUSED_CLASS_INDICES: frozenset[int] = frozenset({3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15, 21, 22})


# ──────────────────────────────────────────────────────────────────────────────
# Transforms
# ──────────────────────────────────────────────────────────────────────────────
def build_train_transforms(image_size: int = 384) -> T.Compose:
    """
    Augmentation pipeline for training.
    Aggressive augmentation is important given DermNet's ~19k train set and 196M-param model.
    """
    return T.Compose([
        T.RandomResizedCrop(
            image_size,
            scale=(0.5, 1.0),
            ratio=(0.75, 1.33),
            interpolation=T.InterpolationMode.BICUBIC,
        ),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.3),   # 0.1→0.3: skin lesions have no canonical orientation
        T.ColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.3,
            hue=0.05,                  # keep tight — hue shift alters erythema/pigmentation appearance
        ),
        T.RandomRotation(degrees=30),  # 15→30: lesions appear at arbitrary angles
        T.RandomGrayscale(p=0.05),     # rarely drop colour — teaches texture-over-colour features
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        T.RandomErasing(p=0.2, scale=(0.02, 0.20)),  # 0.1→0.2, wider patch: simulate occlusions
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


def build_heavy_train_transforms(image_size: int = 384) -> T.Compose:
    """
    Aggressive augmentation pipeline for WEAK_CLASS_INDICES.

    Key differences from the standard pipeline:
      • Wider crop scale (0.3–1.0) — simulates different lesion zoom levels
        and body locations (important for scabies, alopecia, systemic disease).
      • Stronger ColorJitter + larger hue shift — approximates Fitzpatrick
        scale diversity (skin tone simulation without explicit dermoscopy tools).
      • Higher vertical flip probability — skin lesions on limbs/trunk can
        appear in any orientation.
      • Doubled rotation range (30°) — especially useful for bullous, vasculitis.
      • Stronger RandomErasing — simulates partial occlusion by hair/clothing.
      • RandomGrayscale — forces the model to rely on texture rather than hue,
        preventing colour-cue shortcuts on minority classes.
    """
    return T.Compose([
        T.RandomResizedCrop(
            image_size,
            scale=(0.3, 1.0),          # wider: different zoom/body-location views
            ratio=(0.65, 1.5),
            interpolation=T.InterpolationMode.BICUBIC,
        ),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.3),   # higher than standard (0.1)
        T.RandomRotation(degrees=30),  # doubled from standard 15°
        T.ColorJitter(
            brightness=0.4,            # 2× standard for Fitzpatrick scale variance
            contrast=0.4,
            saturation=0.4,
            hue=0.15,                  # 3× standard — broadens apparent skin tone range
        ),
        T.RandomGrayscale(p=0.05),     # force texture-over-colour learning
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        T.RandomErasing(p=0.25, scale=(0.02, 0.25), ratio=(0.3, 3.3)),
    ])


# ──────────────────────────────────────────────────────────────────────────────
# Class-aware dataset — per-class augmentation routing
# ──────────────────────────────────────────────────────────────────────────────
class ClassAwareDermNetDataset(torch.utils.data.Dataset):
    """
    Drop-in replacement for ImageFolder that routes each sample through either
    a standard or a heavy augmentation pipeline depending on its class index.

    Classes listed in `weak_class_indices` receive `heavy_transform`; all
    others receive `standard_transform`.  This gives the struggling minority
    classes more diverse training signal without touching the majority classes.

    Implements `.targets` and `.classes` so it is compatible with
    `make_weighted_sampler`, `print_dataset_stats`, and sklearn's
    `train_test_split` stratification.

    Example::
        ds = ClassAwareDermNetDataset(
            root="./dataset/train",
            standard_transform=build_train_transforms(384),
            heavy_transform=build_heavy_train_transforms(384),
            weak_class_indices=WEAK_CLASS_INDICES,
        )
        # Can be wrapped in Subset for stratified split
        train_ds = Subset(ds, train_indices)
    """

    def __init__(
        self,
        root: str,
        standard_transform: T.Compose,
        heavy_transform: T.Compose,
        weak_class_indices: frozenset,
    ) -> None:
        # Load ImageFolder without transforms — we apply them manually per class
        self._folder           = ImageFolder(root)
        self.standard_transform = standard_transform
        self.heavy_transform    = heavy_transform
        self.weak_class_indices = weak_class_indices

    def __len__(self) -> int:
        return len(self._folder)

    def __getitem__(self, idx: int):
        path, label = self._folder.samples[idx]
        img = Image.open(path).convert("RGB")
        transform = (
            self.heavy_transform
            if label in self.weak_class_indices
            else self.standard_transform
        )
        return transform(img), label

    @property
    def targets(self) -> list[int]:
        return self._folder.targets

    @property
    def classes(self) -> list[str]:
        return self._folder.classes


# ──────────────────────────────────────────────────────────────────────────────
# MixUp / CutMix collate
# ──────────────────────────────────────────────────────────────────────────────
class MixUpCutMixCollate:
    """
    Collate function that applies MixUp or CutMix to a batch.
    Randomly selects one of the two strategies per batch.
    Produces soft one-hot targets suitable for CrossEntropyLoss(label_smoothing=...).

    `prob` controls how often any augmentation is applied.  Setting prob=0.5 means
    half of all batches are left clean — important for minority classes (Urticaria: 212,
    Hair Loss: 239) where always-mixing dilutes the limited clean signal.  SupConLoss
    also only fires on clean (hard-label) batches, so this controls SupCon frequency too.
    """

    def __init__(
        self,
        num_classes: int = 23,
        mixup_alpha: float = 0.2,
        cutmix_alpha: float = 1.0,
        mixup_prob: float = 0.5,   # probability of MixUp vs CutMix (given aug is applied)
        prob: float = 0.5,         # probability of applying any augmentation at all
    ) -> None:
        self.num_classes  = num_classes
        self.mixup_alpha  = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.mixup_prob   = mixup_prob
        self.prob         = prob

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

        # Pass-through: return clean hard-label batch (enables SupCon + clean signal for tiny classes)
        if random.random() > self.prob:
            return images, labels   # hard labels — SupCon will fire on these batches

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
def make_weighted_sampler(dataset) -> WeightedRandomSampler:
    """
    Creates a WeightedRandomSampler so every class is seen equally per epoch.
    Accepts both ImageFolder (has .targets) and Subset (wraps ImageFolder).
    """
    if hasattr(dataset, "targets"):
        targets = dataset.targets
    else:
        # Subset — read targets through the underlying dataset
        targets = [dataset.dataset.targets[i] for i in dataset.indices]

    class_counts  = Counter(targets)
    class_weights = {cls: 1.0 / count for cls, count in class_counts.items()}
    sample_weights = [class_weights[label] for label in targets]
    return WeightedRandomSampler(
        weights     = sample_weights,
        num_samples = len(sample_weights),
        replacement = True,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Dataset statistics (for logging / sanity checks)
# ──────────────────────────────────────────────────────────────────────────────
def print_dataset_stats(dataset, split: str = "train") -> None:
    if hasattr(dataset, "targets"):
        targets = dataset.targets
        classes = dataset.classes
    else:
        # Subset
        targets = [dataset.dataset.targets[i] for i in dataset.indices]
        classes = dataset.dataset.classes

    counts = Counter(targets)
    print(f"\n── DermNet {split} split ──────────────────────")
    print(f"  Total images : {len(dataset)}")
    print(f"  Num classes  : {len(classes)}")
    print(f"  Class distribution:")
    for idx, cls in enumerate(classes):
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

    Validation strategy:
      • If a val/ directory exists beside train/, use it directly.
      • Otherwise carve a stratified holdout from train/ (default 15%).
        Two ImageFolder instances are created over the same train/ root so each
        Subset gets the correct transform (augmented for train, deterministic for val).

    Args:
        cfg: full YAML config dict (keys: data, training).

    Returns:
        Tuple of (train_loader, val_loader, test_loader).
        test_loader may be None if no test/ directory exists.
    """
    data_cfg     = cfg["data"]
    training_cfg = cfg["training"]

    root        = Path(data_cfg["dataset_root"])
    image_size  = data_cfg.get("image_size", 384)
    num_workers = data_cfg.get("num_workers", 8)
    pin_memory  = data_cfg.get("pin_memory", True)
    batch_size  = training_cfg.get("batch_size", 16)
    use_sampler = training_cfg.get("weighted_sampler", True)
    val_split   = data_cfg.get("val_split", 0.15)

    train_dir = root / "train"
    test_dir  = root / "test" if (root / "test").exists() else None

    # ── Val split ─────────────────────────────────────────────────────────
    if (root / "val").exists():
        train_dataset = ClassAwareDermNetDataset(
            str(train_dir),
            standard_transform  = build_train_transforms(image_size),
            heavy_transform     = build_heavy_train_transforms(image_size),
            weak_class_indices  = WEAK_CLASS_INDICES,
        )
        val_dataset = ImageFolder(str(root / "val"), transform=build_val_transforms(image_size))
    else:
        # ClassAwareDermNetDataset for train (per-class augment routing)
        # Plain ImageFolder for val (always deterministic transforms)
        full_train_aware = ClassAwareDermNetDataset(
            str(train_dir),
            standard_transform = build_train_transforms(image_size),
            heavy_transform    = build_heavy_train_transforms(image_size),
            weak_class_indices = WEAK_CLASS_INDICES,
        )
        full_val_base = ImageFolder(str(train_dir), transform=build_val_transforms(image_size))

        all_targets = full_train_aware.targets
        train_idx, val_idx = train_test_split(
            range(len(all_targets)),
            test_size    = val_split,
            stratify     = all_targets,
            random_state = 42,
        )
        train_dataset = Subset(full_train_aware, train_idx)
        val_dataset   = Subset(full_val_base,    val_idx)

    # ── Verify class alignment ─────────────────────────────────────────────
    actual_classes = (
        train_dataset.classes
        if hasattr(train_dataset, "classes")
        else train_dataset.dataset.classes
    )
    if sorted(actual_classes) != sorted(DERMNET_CLASSES):
        print(
            "[WARNING] Folder class names don't match DERMNET_CLASSES.\n"
            "          Check that dataset folder names match src/data_loader.py exactly."
        )

    print_dataset_stats(train_dataset, "train")
    print_dataset_stats(val_dataset,   "val")

    # ── Sampler (train only) ──────────────────────────────────────────────
    sampler = make_weighted_sampler(train_dataset) if use_sampler else None
    shuffle = not use_sampler  # mutually exclusive with sampler

    # ── MixUp / CutMix collate (train only) ──────────────────────────────
    aug_cfg = data_cfg.get("augmentation", {}).get("train", {})
    collate = MixUpCutMixCollate(
        num_classes  = NUM_CLASSES,
        mixup_alpha  = aug_cfg.get("mixup_alpha",      0.2),
        cutmix_alpha = aug_cfg.get("cutmix_alpha",     1.0),
        prob         = aug_cfg.get("mixup_cutmix_prob", 0.5),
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
        batch_size  = batch_size * 2,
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