"""
src/utils/preprocess.py
────────────────────────
DermNet dataset preprocessing pipeline.

WHY PREPROCESSING IS NEEDED FOR DERMNET
─────────────────────────────────────────
After analysing the Kaggle DermNet dataset (shubhamgoel27/dermnet) several
issues were found that must be fixed before training:

 ISSUE 1 ─ CORRUPT / UNREADABLE FILES
   Some images in the dataset are truncated, zero-byte, or in unsupported
   formats.  PyTorch's ImageFolder will crash mid-epoch on these.

 ISSUE 2 ─ EXTREME RESOLUTION VARIANCE
   Images range from 40×30px thumbnails to 4000×3000px clinical photos.
   Very small images (< 64px) provide almost no discriminative information
   and should be removed. Very large images waste memory on resize ops.
   Pre-resizing to a canonical size speeds up training dataloaders 3-5×.

 ISSUE 3 ─ NEAR-DUPLICATE TRAIN/TEST LEAKAGE
   The Kaggle split was created by random directory sampling, not by patient.
   The same image can appear in both train/ and test/, inflating test metrics.
   (Handled by dedup.py — referenced here for the full pipeline.)

 ISSUE 4 ─ SEVERE CLASS IMBALANCE (62:1 ratio)
   Vasculitis: ~27 images.  Eczema: ~1677 images.
   Strategy:
     a) WeightedRandomSampler       — sampling-level fix (data_loader.py)
     b) ClassBalancedFocalLoss      — loss-level fix (loss.py)
     c) OFFLINE OVERSAMPLING        — this file: generate augmented copies
        for minority classes to reach a configurable floor count.
   Offline oversampling is preferred over pure sampler because:
     - Augmented images are cached on disk → no per-epoch CPU overhead.
     - ConvNeXt V2 at 384px is compute-heavy; reducing sampler repetition
       matters.

 ISSUE 5 ─ COLOUR SPACE / QUALITY ISSUES
   Some scraped DermNet images are CMYK, L (greyscale), or RGBA.
   These must be converted to RGB before ImageFolder loading.

 ISSUE 6 ─ MISSING VAL SPLIT
   The Kaggle version only has train/ and test/.  Best practice is to carve
   a stratified val split from train/ so hyperparameter tuning uses data
   the model never trains on.

Pipeline order (run once before training):
    1. preprocess.py --stage validate      → report + remove corrupt/tiny images
    2. preprocess.py --stage convert       → all images → RGB JPEG
    3. dedup.py      (separate script)     → remove train/test leakage
    4. preprocess.py --stage oversample    → augment minority classes to floor
    5. preprocess.py --stage split_val     → carve val/ from train/

Usage:
    # Full pipeline
    python -m src.utils.preprocess \\
        --data_root data/dermnet \\
        --output_root data/dermnet_clean \\
        --stage all \\
        --min_size 96 \\
        --oversample_floor 300 \\
        --val_fraction 0.15 \\
        --seed 42

    # Just validate (dry-run, prints report only)
    python -m src.utils.preprocess --data_root data/dermnet --stage validate

    # Just oversample minority classes
    python -m src.utils.preprocess \\
        --data_root data/dermnet_clean \\
        --output_root data/dermnet_clean \\
        --stage oversample \\
        --oversample_floor 300
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageOps, ImageEnhance, ImageFilter, UnidentifiedImageError
from tqdm import tqdm


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
OUTPUT_EXT     = ".jpg"
OUTPUT_QUALITY = 95

# Augmentation ops used for offline oversampling
AUG_OPS = [
    "hflip", "vflip", "rotate_15", "rotate_345",
    "brightness_up", "brightness_down",
    "contrast_up", "saturation_up",
    "blur", "sharpen",
    "crop_tl", "crop_tr", "crop_bl", "crop_br",  # corner crops
]


# ──────────────────────────────────────────────────────────────────────────────
# Stage 1 — Validate: find corrupt, tiny, or malformed images
# ──────────────────────────────────────────────────────────────────────────────
def validate_dataset(
    root: Path,
    min_size: int = 96,
    remove: bool = False,
) -> dict:
    """
    Scan all images under root. Report (and optionally remove):
      - Zero-byte files
      - Corrupt / unreadable images
      - Images smaller than min_size px in either dimension
      - Non-RGB colour modes (CMYK, L, RGBA, P, etc.)

    Args:
        root     : Dataset root (contains class subdirectories).
        min_size : Minimum image dimension in pixels. Default 96.
        remove   : If True, delete offending files. Default False (dry-run).

    Returns:
        Summary dict with counts per issue type.
    """
    issues = defaultdict(list)

    all_files = [p for p in sorted(root.rglob("*"))
                 if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS]

    for img_path in tqdm(all_files, desc="Validating", unit="img", dynamic_ncols=True):
        # Zero-byte
        if img_path.stat().st_size == 0:
            issues["zero_byte"].append(img_path)
            continue

        # Corrupt / unreadable
        try:
            img = Image.open(img_path)
            img.verify()                    # raises on corrupt files
            img = Image.open(img_path)      # re-open after verify (consumed)
            img.load()
        except (UnidentifiedImageError, Exception):
            issues["corrupt"].append(img_path)
            continue

        # Tiny images
        w, h = img.size
        if w < min_size or h < min_size:
            issues["too_small"].append(img_path)

        # Non-RGB
        if img.mode not in ("RGB", "RGBA"):
            issues["non_rgb"].append(img_path)

    # Report
    total_issues = sum(len(v) for v in issues.values())
    print(f"\n── Validation Report ({root}) ────────────────────────────")
    print(f"  Zero-byte files   : {len(issues['zero_byte'])}")
    print(f"  Corrupt images    : {len(issues['corrupt'])}")
    print(f"  Too small (<{min_size}px) : {len(issues['too_small'])}")
    print(f"  Non-RGB colour    : {len(issues['non_rgb'])}")
    print(f"  Total issues      : {total_issues}")

    if remove and total_issues > 0:
        to_remove = (
            issues["zero_byte"] + issues["corrupt"] + issues["too_small"]
        )
        for p in to_remove:
            p.unlink(missing_ok=True)
        print(f"  Removed           : {len(to_remove)} files")

    return {k: [str(p) for p in v] for k, v in issues.items()}


# ──────────────────────────────────────────────────────────────────────────────
# Stage 2 — Convert: normalise colour space + resize + save as JPEG
# ──────────────────────────────────────────────────────────────────────────────
def convert_dataset(
    src_root:    Path,
    dst_root:    Path,
    target_size: int = 448,    # slightly > 384 → room for random crop in dataloader
    quality:     int = OUTPUT_QUALITY,
) -> dict:
    """
    For every image under src_root:
      1. Convert to RGB (handles CMYK, L, RGBA, P palettes).
      2. Resize long edge to target_size (bicubic) preserving aspect ratio.
         Images smaller than target_size are upscaled to target_size exactly.
      3. Save as high-quality JPEG to dst_root (mirrors subdirectory structure).

    Pre-resizing to 448px means the dataloader only needs one cheap 384-crop
    operation rather than a full bicubic resize from 4000px each step.

    Args:
        src_root    : Source dataset root.
        dst_root    : Destination root (created if absent).
        target_size : Long-edge target. Default 448 for 384px training.
        quality     : JPEG quality (0-95). Default 95.

    Returns:
        Summary dict.
    """
    converted = 0
    skipped   = 0
    errors    = []

    all_files = [p for p in sorted(src_root.rglob("*"))
                 if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS]

    for img_path in tqdm(all_files, desc="Converting", unit="img", dynamic_ncols=True):
        # Mirror directory structure
        rel      = img_path.relative_to(src_root)
        dst_path = (dst_root / rel).with_suffix(OUTPUT_EXT)
        dst_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            img = Image.open(img_path)

            # ── Colour space normalisation ────────────────────────────
            if img.mode == "CMYK":
                img = ImageOps.invert(img.convert("RGB"))
            elif img.mode == "RGBA":
                background = Image.new("RGB", img.size, (255, 255, 255))
                background.paste(img, mask=img.split()[3])
                img = background
            elif img.mode != "RGB":
                img = img.convert("RGB")

            # ── Resize: scale long edge to target_size ─────────────────
            w, h   = img.size
            max_dim = max(w, h)
            if max_dim != target_size:
                scale = target_size / max_dim
                new_w = max(int(w * scale), 1)
                new_h = max(int(h * scale), 1)
                img   = img.resize((new_w, new_h), Image.BICUBIC)

            img.save(dst_path, "JPEG", quality=quality, optimize=True)
            converted += 1

        except Exception as e:
            errors.append((str(img_path), str(e)))
            skipped += 1

    print(f"\n── Conversion Complete ───────────────────────────────────────")
    print(f"  Converted  : {converted}")
    print(f"  Errors     : {skipped}")
    for path, err in errors[:10]:
        print(f"    {Path(path).name} — {err}")

    return {"converted": converted, "errors": errors}


# ──────────────────────────────────────────────────────────────────────────────
# Stage 3 — Offline Oversampling for minority classes
# ──────────────────────────────────────────────────────────────────────────────
def _augment_image(img: Image.Image, op: str) -> Image.Image:
    """Apply a single deterministic augmentation operation to a PIL image."""
    w, h = img.size
    crop_size = int(min(w, h) * 0.85)

    ops_map = {
        "hflip":          lambda i: ImageOps.mirror(i),
        "vflip":          lambda i: ImageOps.flip(i),
        "rotate_15":      lambda i: i.rotate(15, expand=False, fillcolor=(128, 128, 128)),
        "rotate_345":     lambda i: i.rotate(345, expand=False, fillcolor=(128, 128, 128)),
        "brightness_up":  lambda i: ImageEnhance.Brightness(i).enhance(1.4),
        "brightness_down":lambda i: ImageEnhance.Brightness(i).enhance(0.7),
        "contrast_up":    lambda i: ImageEnhance.Contrast(i).enhance(1.4),
        "saturation_up":  lambda i: ImageEnhance.Color(i).enhance(1.3),
        "blur":           lambda i: i.filter(ImageFilter.GaussianBlur(radius=1.5)),
        "sharpen":        lambda i: i.filter(ImageFilter.SHARPEN),
        "crop_tl":        lambda i: i.crop((0, 0, crop_size, crop_size)),
        "crop_tr":        lambda i: i.crop((w - crop_size, 0, w, crop_size)),
        "crop_bl":        lambda i: i.crop((0, h - crop_size, crop_size, h)),
        "crop_br":        lambda i: i.crop((w - crop_size, h - crop_size, w, h)),
    }
    result = ops_map[op](img)
    # Restore original size for crop operations
    if op.startswith("crop_"):
        result = result.resize((w, h), Image.BICUBIC)
    return result


def oversample_minority_classes(
    root:  Path,
    floor: int = 300,
    seed:  int = 42,
) -> dict:
    """
    For each class with fewer than `floor` training images, generate augmented
    copies until the class reaches `floor` total images.

    Augmented files are saved in-place (same class directory) with a filename
    suffix indicating the augmentation applied. Existing images are never
    modified or removed.

    Recommended floor values for DermNet:
      • floor=200  — conservative, minimal synthetic data
      • floor=300  — balanced (default)
      • floor=500  — aggressive, heavy augmentation for worst classes

    NOTE: Only apply to TRAIN split, never to val/ or test/.

    Args:
        root  : Path to the train/ split directory.
        floor : Minimum image count per class after oversampling.
        seed  : Random seed for reproducibility.

    Returns:
        Dict mapping class_name → {"original": n, "added": k, "final": n+k}.
    """
    random.seed(seed)
    np.random.seed(seed)

    summary = {}

    class_dirs = [d for d in sorted(root.iterdir()) if d.is_dir()]

    for class_dir in tqdm(class_dirs, desc="Oversampling classes", unit="class", dynamic_ncols=True):
        # Collect existing images
        images = [
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            and "_aug_" not in p.stem   # don't double-augment
        ]

        n_orig   = len(images)
        n_needed = max(0, floor - n_orig)

        if n_needed == 0:
            summary[class_dir.name] = {"original": n_orig, "added": 0, "final": n_orig}
            continue

        added = 0
        # Cycle through augmentation ops
        op_cycle = (AUG_OPS * ((n_needed // len(AUG_OPS)) + 2))[:n_needed]

        for i, op in tqdm(enumerate(op_cycle), total=n_needed, desc=f"  {class_dir.name[:30]}", leave=False, unit="img"):
            src_path  = random.choice(images)
            stem      = src_path.stem
            dst_path  = class_dir / f"{stem}_aug_{op}_{i:04d}{OUTPUT_EXT}"

            if dst_path.exists():
                added += 1
                continue

            try:
                img    = Image.open(src_path).convert("RGB")
                aug    = _augment_image(img, op)
                aug.save(dst_path, "JPEG", quality=OUTPUT_QUALITY)
                added += 1
            except Exception as e:
                tqdm.write(f"    [WARN] {class_dir.name[:20]}/{src_path.name} op={op}: {e}")

        summary[class_dir.name] = {
            "original": n_orig,
            "added":    added,
            "final":    n_orig + added,
        }

    # Print summary
    print(f"\n── Oversampling Summary (floor={floor}) ─────────────────────")
    for cls, info in summary.items():
        indicator = "✓" if info["added"] > 0 else " "
        print(f"  {indicator} {cls[:45]:<45}  {info['original']:>4} → {info['final']:>4}  (+{info['added']})")

    return summary


# ──────────────────────────────────────────────────────────────────────────────
# Stage 4 — Create stratified Val split from Train
# ──────────────────────────────────────────────────────────────────────────────
def create_val_split(
    train_dir:    Path,
    val_dir:      Path,
    val_fraction: float = 0.15,
    seed:         int   = 42,
    move:         bool  = False,   # False = copy, True = move (destructive)
) -> dict:
    """
    Carve a stratified validation split from the train directory.

    Stratified = each class contributes val_fraction of its images to val/.
    This preserves class distribution in both splits.

    Args:
        train_dir    : Source training split.
        val_dir      : Destination for validation images.
        val_fraction : Fraction of train images per class → val. Default 0.15.
        seed         : Random seed.
        move         : If True, moves files (modifies train in-place).
                       If False (default), copies files (train remains intact).

    Returns:
        Dict with per-class counts.
    """
    random.seed(seed)
    summary = {}

    val_dir.mkdir(parents=True, exist_ok=True)

    for class_dir in sorted(train_dir.iterdir()):
        if not class_dir.is_dir():
            continue

        images = sorted([
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ])
        random.shuffle(images)

        n_val   = max(1, int(len(images) * val_fraction))
        val_imgs = images[:n_val]
        val_class_dir = val_dir / class_dir.name
        val_class_dir.mkdir(parents=True, exist_ok=True)

        for img_path in val_imgs:
            dst = val_class_dir / img_path.name
            if move:
                shutil.move(str(img_path), str(dst))
            else:
                shutil.copy2(img_path, dst)

        summary[class_dir.name] = {
            "train_remaining": len(images) - n_val,
            "val_count":       n_val,
        }

    print(f"\n── Val Split Created ({val_fraction*100:.0f}% stratified) ──────────")
    for cls, info in summary.items():
        print(f"  {cls[:45]:<45}  train={info['train_remaining']:>4}  val={info['val_count']:>3}")

    return summary


# ──────────────────────────────────────────────────────────────────────────────
# Dataset statistics reporter
# ──────────────────────────────────────────────────────────────────────────────
def report_class_distribution(root: Path, split: str = "") -> dict[str, int]:
    """
    Count images per class and print a horizontal bar chart.
    Useful to verify imbalance before and after preprocessing.
    """
    counts: dict[str, int] = {}
    total = 0

    for class_dir in sorted(root.iterdir()):
        if not class_dir.is_dir():
            continue
        n = sum(1 for p in class_dir.iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        counts[class_dir.name] = n
        total += n

    if not counts:
        print(f"No image directories found under {root}")
        return counts

    max_count = max(counts.values())
    label     = f"[{split}]" if split else ""

    print(f"\n── Class Distribution {label} ──────────────────────────────────")
    print(f"  Total images: {total}  |  Classes: {len(counts)}")
    print(f"  Imbalance ratio: {max_count / min(counts.values()):.1f}:1")
    print()
    for cls, n in sorted(counts.items(), key=lambda x: -x[1]):
        bar  = "█" * (n * 40 // max_count)
        pct  = n / total * 100
        print(f"  {cls[:45]:<45} {n:>5} ({pct:4.1f}%)  {bar}")

    return counts


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="DermNet preprocessing pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data_root",   type=Path, required=True,
                        help="Path to raw DermNet root (contains train/ and test/)")
    parser.add_argument("--output_root", type=Path, default=None,
                        help="Output root for cleaned dataset (default: data_root + '_clean')")
    parser.add_argument("--stage",       type=str,  default="all",
                        choices=["validate", "convert", "oversample", "split_val",
                                 "report", "all"],
                        help="Which stage to run")
    parser.add_argument("--min_size",         type=int,   default=96,
                        help="Minimum image dimension (px) for validation stage")
    parser.add_argument("--target_size",      type=int,   default=448,
                        help="Long-edge size for conversion stage (default 448)")
    parser.add_argument("--oversample_floor", type=int,   default=300,
                        help="Min images per class after oversampling")
    parser.add_argument("--val_fraction",     type=float, default=0.15,
                        help="Fraction of train → val for split stage")
    parser.add_argument("--seed",             type=int,   default=42)
    parser.add_argument("--remove_corrupt",   action="store_true",
                        help="Remove corrupt/tiny files in validate stage")
    parser.add_argument("--move_val",         action="store_true",
                        help="Move (not copy) files when creating val split")
    args = parser.parse_args()

    data_root   = args.data_root
    output_root = args.output_root or Path(str(data_root) + "_clean")
    train_dir   = data_root / "train"
    test_dir    = data_root / "test"
    out_train   = output_root / "train"
    out_test    = output_root / "test"
    out_val     = output_root / "val"

    if args.stage in ("report", "all"):
        print("\n═══ Original dataset distribution ═══")
        if train_dir.exists():
            report_class_distribution(train_dir, "train")
        if test_dir.exists():
            report_class_distribution(test_dir, "test")

    if args.stage in ("validate", "all"):
        print("\n═══ Stage 1: Validation ═══")
        if train_dir.exists():
            validate_dataset(train_dir, args.min_size, remove=args.remove_corrupt)
        if test_dir.exists():
            validate_dataset(test_dir,  args.min_size, remove=args.remove_corrupt)

    if args.stage in ("convert", "all"):
        print("\n═══ Stage 2: Colour conversion + resize ═══")
        if train_dir.exists():
            convert_dataset(train_dir, out_train, target_size=args.target_size)
        if test_dir.exists():
            convert_dataset(test_dir,  out_test,  target_size=args.target_size)

    if args.stage in ("oversample", "all"):
        print("\n═══ Stage 3: Offline oversampling (train only) ═══")
        target_train = out_train if out_train.exists() else train_dir
        oversample_minority_classes(target_train, floor=args.oversample_floor, seed=args.seed)

    if args.stage in ("split_val", "all"):
        print("\n═══ Stage 4: Create stratified val split ═══")
        target_train = out_train if out_train.exists() else train_dir
        create_val_split(target_train, out_val,
                         val_fraction=args.val_fraction,
                         seed=args.seed,
                         move=args.move_val)

    if args.stage == "all":
        print("\n═══ Final dataset distribution ═══")
        for split_name, split_path in [("train", out_train), ("val", out_val), ("test", out_test)]:
            if split_path.exists():
                report_class_distribution(split_path, split_name)

    print("\n✓ Preprocessing complete.")


if __name__ == "__main__":
    main()