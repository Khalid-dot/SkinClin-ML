"""
src/utils/dedup.py
──────────────────
Image deduplication utilities for DermNet.

DermNet (Kaggle version) contains near-duplicate images between
train and test splits, which inflates evaluation metrics.
This module provides perceptual-hash-based deduplication.

Usage:
    python -m src.utils.dedup --train_dir data/dermnet/train \
                               --test_dir  data/dermnet/test \
                               --output_dir data/dermnet_deduped
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path
from collections import defaultdict
from typing import Optional

import numpy as np
from PIL import Image


# ──────────────────────────────────────────────────────────────────────────────
# Perceptual hash (pHash) — 64-bit DCT-based fingerprint
# ──────────────────────────────────────────────────────────────────────────────
def phash(img_path: Path, hash_size: int = 8) -> str:
    """
    Compute a 64-bit perceptual hash (pHash) for an image.
    Images with Hamming distance ≤ 10 are considered near-duplicates.
    """
    try:
        img = Image.open(img_path).convert("L")          # greyscale
        img = img.resize((hash_size * 4, hash_size * 4), Image.LANCZOS)
        pixels = np.array(img, dtype=float)

        # DCT per row then per column (2-D DCT approximation)
        dct_rows = np.fft.fft2(pixels)
        dct_low  = dct_rows[:hash_size, :hash_size].real

        avg   = dct_low.mean()
        bits  = (dct_low > avg).flatten()
        return "".join(str(int(b)) for b in bits)
    except Exception:
        # Fall back to MD5 on corrupt files
        return hashlib.md5(img_path.read_bytes()).hexdigest()


def hamming_distance(h1: str, h2: str) -> int:
    return sum(c1 != c2 for c1, c2 in zip(h1, h2))


# ──────────────────────────────────────────────────────────────────────────────
# Exact duplicate removal (MD5)
# ──────────────────────────────────────────────────────────────────────────────
def find_exact_duplicates(directory: Path) -> dict[str, list[Path]]:
    """Group files by MD5 hash. Returns dict of hash → list of paths."""
    md5_groups: dict[str, list[Path]] = defaultdict(list)
    for f in directory.rglob("*"):
        if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
            md5 = hashlib.md5(f.read_bytes()).hexdigest()
            md5_groups[md5].append(f)
    return {k: v for k, v in md5_groups.items() if len(v) > 1}


# ──────────────────────────────────────────────────────────────────────────────
# Cross-split near-duplicate detection (train ↔ test)
# ──────────────────────────────────────────────────────────────────────────────
def find_cross_split_near_dupes(
    train_dir: Path,
    test_dir:  Path,
    threshold: int = 10,      # Hamming distance threshold
) -> list[tuple[Path, Path, int]]:
    """
    Detect images that appear in both train and test with perceptual similarity.

    Returns list of (train_path, test_path, hamming_dist) tuples.
    """
    exts = {".jpg", ".jpeg", ".png", ".bmp"}

    print("Computing pHash for train images …")
    train_hashes = {
        f: phash(f)
        for f in train_dir.rglob("*")
        if f.is_file() and f.suffix.lower() in exts
    }

    print("Computing pHash for test images …")
    test_hashes = {
        f: phash(f)
        for f in test_dir.rglob("*")
        if f.is_file() and f.suffix.lower() in exts
    }

    print(f"Comparing {len(train_hashes)} train × {len(test_hashes)} test images …")
    near_dupes: list[tuple[Path, Path, int]] = []

    for test_path, test_h in test_hashes.items():
        for train_path, train_h in train_hashes.items():
            dist = hamming_distance(train_h, test_h)
            if dist <= threshold:
                near_dupes.append((train_path, test_path, dist))

    return near_dupes


# ──────────────────────────────────────────────────────────────────────────────
# Main deduplication workflow
# ──────────────────────────────────────────────────────────────────────────────
def deduplicate_dataset(
    train_dir:  Path,
    test_dir:   Path,
    output_dir: Path,
    threshold:  int = 10,
    dry_run:    bool = False,
) -> dict:
    """
    Full deduplication pipeline:
      1. Exact duplicates within train/
      2. Exact duplicates within test/
      3. Near-duplicates across splits (pHash)

    Copies clean files to output_dir (non-destructive).
    Returns a summary dict.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"exact_train": 0, "exact_test": 0, "cross_near_dupes": 0, "removed": []}

    # ── 1. Exact within train ─────────────────────────────────────────────
    print("\n[1/3] Checking exact duplicates in train …")
    train_dupes = find_exact_duplicates(train_dir)
    for paths in train_dupes.values():
        for dup in paths[1:]:    # keep first, remove rest
            summary["exact_train"] += 1
            summary["removed"].append(str(dup))

    # ── 2. Exact within test ──────────────────────────────────────────────
    print("[2/3] Checking exact duplicates in test …")
    test_dupes = find_exact_duplicates(test_dir)
    for paths in test_dupes.values():
        for dup in paths[1:]:
            summary["exact_test"] += 1
            summary["removed"].append(str(dup))

    # ── 3. Cross-split near-dupes ─────────────────────────────────────────
    print("[3/3] Checking cross-split near-duplicates …")
    cross_dupes = find_cross_split_near_dupes(train_dir, test_dir, threshold)
    for _, test_path, dist in cross_dupes:
        summary["cross_near_dupes"] += 1
        summary["removed"].append(str(test_path))
        print(f"  Near-dupe  dist={dist:2d}  {test_path.name}")

    # Build set of paths to exclude
    exclude = set(summary["removed"])

    # ── Copy clean files ──────────────────────────────────────────────────
    if not dry_run:
        for split, src_dir in [("train", train_dir), ("test", test_dir)]:
            for f in src_dir.rglob("*"):
                if f.is_file() and str(f) not in exclude:
                    rel   = f.relative_to(src_dir.parent)
                    dest  = output_dir / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dest)

    print(f"\nDeduplication summary:")
    print(f"  Exact dupes removed (train): {summary['exact_train']}")
    print(f"  Exact dupes removed (test):  {summary['exact_test']}")
    print(f"  Cross-split near-dupes:      {summary['cross_near_dupes']}")
    print(f"  Total removed:               {len(summary['removed'])}")
    return summary


# ──────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DermNet deduplication utility")
    parser.add_argument("--train_dir",   required=True, type=Path)
    parser.add_argument("--test_dir",    required=True, type=Path)
    parser.add_argument("--output_dir",  required=True, type=Path)
    parser.add_argument("--threshold",   default=10, type=int,
                        help="Hamming distance threshold for pHash near-dupe detection")
    parser.add_argument("--dry_run",     action="store_true",
                        help="Report duplicates without copying files")
    args = parser.parse_args()

    deduplicate_dataset(
        args.train_dir,
        args.test_dir,
        args.output_dir,
        threshold=args.threshold,
        dry_run=args.dry_run,
    )