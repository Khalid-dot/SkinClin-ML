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
from scipy.fft import dctn
from tqdm import tqdm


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

        # Proper 2-D DCT-II (orthonormal); low-frequency top-left corner used as fingerprint.
        # np.fft.fft2 was wrong here: FFT DC component >> AC components, biasing avg and
        # producing all-zero hashes for every image (Hamming dist ≈ 0 for all pairs).
        dct_2d  = dctn(pixels, norm="ortho")
        dct_low = dct_2d[:hash_size, :hash_size]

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
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    all_files  = [f for f in directory.rglob("*") if f.is_file() and f.suffix.lower() in exts]
    md5_groups: dict[str, list[Path]] = defaultdict(list)
    for f in tqdm(all_files, desc=f"MD5 {directory.name:5s}", unit="file", dynamic_ncols=True):
        md5 = hashlib.md5(f.read_bytes()).hexdigest()
        md5_groups[md5].append(f)
    return {k: v for k, v in md5_groups.items() if len(v) > 1}


# ──────────────────────────────────────────────────────────────────────────────
# Cross-split near-duplicate detection (train ↔ test)
# ──────────────────────────────────────────────────────────────────────────────
def find_cross_split_near_dupes(
    train_dir: Path,
    test_dir:  Path,
    threshold: int = 10,
) -> list[tuple[Path, Path, int]]:
    """
    Detect images that appear in both train and test with perceptual similarity.

    Uses vectorised numpy matrix multiplication to compute all N_train × N_test
    Hamming distances in one BLAS call (~seconds) instead of a Python nested loop
    (~hours).  For binary hash vectors of length D:
        hamming(a, b) = a.sum() + b.sum() - 2 * dot(a, b)
    which lets us compute the full (N_test, N_train) distance matrix at once.

    Returns list of (train_path, test_path, hamming_dist) tuples.
    """
    exts = {".jpg", ".jpeg", ".png", ".bmp"}

    train_files = [f for f in train_dir.rglob("*") if f.is_file() and f.suffix.lower() in exts]
    test_files  = [f for f in test_dir.rglob("*")  if f.is_file() and f.suffix.lower() in exts]

    def _hash_to_vec(h: str) -> np.ndarray:
        return np.frombuffer(h.encode(), dtype=np.uint8) - ord("0")  # "0"/"1" → 0/1

    print("Computing pHash for train images …")
    train_paths, train_vecs = [], []
    for f in tqdm(train_files, desc="pHash train", unit="img", dynamic_ncols=True):
        train_paths.append(f)
        train_vecs.append(_hash_to_vec(phash(f)))

    print("Computing pHash for test images …")
    test_paths, test_vecs = [], []
    for f in tqdm(test_files, desc="pHash test ", unit="img", dynamic_ncols=True):
        test_paths.append(f)
        test_vecs.append(_hash_to_vec(phash(f)))

    # Build (N, 64) int16 matrices
    A = np.array(train_vecs, dtype=np.int16)   # (N_train, 64)
    B = np.array(test_vecs,  dtype=np.int16)   # (N_test,  64)

    print(f"Vectorised compare: {len(train_paths)} train × {len(test_paths)} test …")

    # hamming[i,j] = A[i].sum() + B[j].sum() - 2 * dot(A[i], B[j])
    a_sum = A.sum(axis=1)                      # (N_train,)
    b_sum = B.sum(axis=1)                      # (N_test,)
    dot   = B.astype(np.int32) @ A.T.astype(np.int32)   # (N_test, N_train)
    dist_matrix = b_sum[:, None] + a_sum[None, :] - 2 * dot  # (N_test, N_train)

    test_idx, train_idx = np.where(dist_matrix <= threshold)

    near_dupes = [
        (train_paths[ti], test_paths[bi], int(dist_matrix[bi, ti]))
        for bi, ti in zip(test_idx, train_idx)
    ]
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
        for dup in paths[1:]:
            summary["exact_train"] += 1
            summary["removed"].append(str(dup))
    print(f"      Found {summary['exact_train']} exact duplicates in train")

    # ── 2. Exact within test ──────────────────────────────────────────────
    print("[2/3] Checking exact duplicates in test …")
    test_dupes = find_exact_duplicates(test_dir)
    for paths in test_dupes.values():
        for dup in paths[1:]:
            summary["exact_test"] += 1
            summary["removed"].append(str(dup))
    print(f"      Found {summary['exact_test']} exact duplicates in test")

    # ── 3. Cross-split near-dupes ─────────────────────────────────────────
    print("[3/3] Checking cross-split near-duplicates …")
    cross_dupes = find_cross_split_near_dupes(train_dir, test_dir, threshold)
    for _, test_path, dist in cross_dupes:
        summary["cross_near_dupes"] += 1
        summary["removed"].append(str(test_path))
        tqdm.write(f"  Near-dupe  dist={dist:2d}  {test_path.name}")
    print(f"      Found {summary['cross_near_dupes']} cross-split near-duplicates")

    # Build set of paths to exclude
    exclude = set(summary["removed"])

    # ── Copy clean files ──────────────────────────────────────────────────
    if not dry_run:
        for split, src_dir in [("train", train_dir), ("test", test_dir)]:
            all_files = [f for f in src_dir.rglob("*") if f.is_file()]
            n_skip    = sum(1 for f in all_files if str(f) in exclude)
            print(f"\nCopying {split}: {len(all_files) - n_skip} files → {output_dir / split}  ({n_skip} excluded)")

            # Pre-create all class subdirectories to avoid per-file mkdir overhead
            for f in all_files:
                dest_dir = output_dir / f.relative_to(src_dir.parent).parent
                dest_dir.mkdir(parents=True, exist_ok=True)

            for f in tqdm(all_files, desc=f"Copy {split:5s}", unit="file", dynamic_ncols=True):
                if str(f) in exclude:
                    continue
                dest = output_dir / f.relative_to(src_dir.parent)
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