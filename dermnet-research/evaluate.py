"""
evaluate.py
───────────
Evaluation script for ConvNeXt V2-Large on DermNet 23-class test split.

Generates:
  • Per-class Precision / Recall / F1
  • Top-1 and Top-5 accuracy
  • Confusion matrix (saved as PNG)
  • GradCAM++ overlays for misclassified samples
  • Classification report (CSV + console)

Usage:
    python evaluate.py \
        --config     configs/convnext_v2.yaml \
        --checkpoint checkpoints/convnextv2_large/epoch045_score84.20.pt

    # With TTA (5-crop ensemble)
    python evaluate.py --config configs/convnext_v2.yaml \
                       --checkpoint <path> \
                       --tta

    # Also generate GradCAM for N misclassified images
    python evaluate.py --config configs/convnext_v2.yaml \
                       --checkpoint <path> \
                       --gradcam --gradcam_n 50
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm
import torch.nn.functional as F
import yaml
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)
from sklearn.model_selection import train_test_split
from torch.amp import autocast   # torch.cuda.amp deprecated in PyTorch ≥ 2.4
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from src.data_loader     import build_val_transforms, DERMNET_CLASSES, NUM_CLASSES
def _import_build_model(cfg: dict):
    _arch = cfg.get("model", {}).get("architecture", "convnext")
    if _arch == "vmamba":
        from src.models.vmamba import build_model as _bm
    else:
        from src.models.convnext import build_model as _bm
    return _bm


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_model(cfg: dict, ckpt_path: str, device: torch.device) -> torch.nn.Module:
    build_model = _import_build_model(cfg)
    model = build_model(cfg)
    ckpt  = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model_state", ckpt)  # handle both formats
    model.load_state_dict(state)
    model.to(device).eval()
    print(f"[Eval] Loaded weights from {ckpt_path}")
    return model


# ──────────────────────────────────────────────────────────────────────────────
# Standard (single-pass) inference
# ──────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    mixed_precision: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
        all_preds:  (N,)  predicted class indices
        all_labels: (N,)  ground-truth class indices
        all_probs:  (N, C) softmax probabilities
    """
    all_preds, all_labels, all_probs = [], [], []

    for images, labels in tqdm(loader, desc="Inference", unit="batch"):
        images = images.to(device, non_blocking=True)

        with autocast("cuda", enabled=mixed_precision):
            logits = model(images)
            probs  = F.softmax(logits, dim=-1)

        preds = probs.argmax(dim=1)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.numpy())
        all_probs.append(probs.cpu().numpy())

    return (
        np.concatenate(all_preds),
        np.concatenate(all_labels),
        np.concatenate(all_probs),
    )


# ──────────────────────────────────────────────────────────────────────────────
# 5-Crop TTA inference
# ──────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def run_tta_inference(
    model: torch.nn.Module,
    dataset: ImageFolder,
    image_size: int,
    device: torch.device,
    batch_size: int = 16,
    mixed_precision: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """5-crop + H-flip TTA: averages predictions across 10 augmented views."""
    from torchvision import transforms as T
    from torch.utils.data import DataLoader

    resize_to  = int(image_size * 1.125)
    five_crop  = T.FiveCrop(image_size)
    to_tensor  = T.ToTensor()
    normalise  = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    resize_tf  = T.Resize(resize_to, interpolation=T.InterpolationMode.BICUBIC)

    all_preds, all_labels, all_probs = [], [], []

    n_batches = (len(dataset) + batch_size - 1) // batch_size
    for idx in tqdm(range(0, len(dataset), batch_size), total=n_batches, desc="TTA inference", unit="batch"):
        batch_imgs = []
        batch_lbls = []

        for i in range(idx, min(idx + batch_size, len(dataset))):
            img_path, label = dataset.samples[i]
            from PIL import Image
            img = Image.open(img_path).convert("RGB")
            img = resize_tf(img)
            batch_lbls.append(label)

            # 5 crops (no flip) + 5 crops (H-flip) = 10 views
            crops    = list(five_crop(img))
            flipped  = T.functional.hflip(img)
            crops   += list(five_crop(flipped))

            tensors = torch.stack([normalise(to_tensor(c)) for c in crops])  # (10, 3, H, W)
            batch_imgs.append(tensors)

        batch_tensors = torch.stack(batch_imgs).to(device)  # (B, 10, 3, H, W)
        B = batch_tensors.size(0)
        # Merge batch and crop dimensions
        flat = batch_tensors.view(B * 10, 3, image_size, image_size)

        with autocast("cuda", enabled=mixed_precision):
            logits = model(flat)           # (B*10, C)
            probs  = F.softmax(logits, -1) # (B*10, C)

        probs = probs.view(B, 10, -1).mean(dim=1)  # average over 10 views
        preds = probs.argmax(dim=1)

        all_preds.append(preds.cpu().numpy())
        all_labels.extend(batch_lbls)
        all_probs.append(probs.cpu().numpy())

    return (
        np.concatenate(all_preds),
        np.array(all_labels),
        np.concatenate(all_probs),
    )


# ──────────────────────────────────────────────────────────────────────────────
# Confusion Matrix
# ──────────────────────────────────────────────────────────────────────────────
def save_confusion_matrix(
    labels: np.ndarray,
    preds:  np.ndarray,
    class_names: list[str],
    output_path: str,
) -> None:
    cm = confusion_matrix(labels, preds)

    # Short class names for readability on the plot
    short_names = [c.split()[0][:12] for c in class_names]

    fig, ax = plt.subplots(figsize=(18, 16))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=short_names)
    disp.plot(
        ax=ax,
        colorbar=True,
        cmap="Blues",
        xticks_rotation=45,
        values_format="d",
    )
    ax.set_title("DermNet 23-class — ConvNeXt V2-Large Confusion Matrix", fontsize=14, pad=20)
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Eval] Confusion matrix saved to {output_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Classification report → CSV
# ──────────────────────────────────────────────────────────────────────────────
def save_classification_report(
    labels: np.ndarray,
    preds:  np.ndarray,
    class_names: list[str],
    output_path: str,
) -> None:
    report = classification_report(
        labels, preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "precision", "recall", "f1-score", "support"])
        for cls_name in class_names:
            if cls_name in report:
                r = report[cls_name]
                writer.writerow([cls_name, f"{r['precision']:.4f}",
                                  f"{r['recall']:.4f}", f"{r['f1-score']:.4f}",
                                  int(r["support"])])
        # Summary rows
        for key in ["macro avg", "weighted avg"]:
            r = report[key]
            writer.writerow([key, f"{r['precision']:.4f}", f"{r['recall']:.4f}",
                              f"{r['f1-score']:.4f}", int(r["support"])])
    print(f"[Eval] Classification report saved to {output_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Per-class threshold calibration
# ──────────────────────────────────────────────────────────────────────────────
def calibrate_thresholds(
    labels: np.ndarray,
    probs: np.ndarray,
    class_names: list[str],
    n_thresholds: int = 100,
    output_path: Optional[str] = None,
) -> np.ndarray:
    """
    Sweep 100 probability thresholds per class and select the one that
    maximises per-class F1 on `labels` / `probs`.

    Run this on the held-out validation split (not the test set) to avoid
    optimistic bias.  The returned thresholds are then applied to test probs
    via `predict_with_thresholds`.

    Args:
        labels      : (N,) ground-truth integer class indices.
        probs       : (N, C) softmax probability matrix.
        class_names : List of C class name strings.
        n_thresholds: Number of threshold candidates per class (default 100).
        output_path : Optional CSV path to save threshold table.

    Returns:
        thresholds: np.ndarray of shape (C,) — best threshold per class.
    """
    num_classes = probs.shape[1]
    sweep = np.linspace(0.05, 0.95, n_thresholds)
    best_thresholds = np.full(num_classes, 0.5)
    rows = []

    print(f"\n{'='*62}")
    print(f"  Per-class threshold calibration  ({n_thresholds} candidates)")
    print(f"{'='*62}")
    print(f"  {'cls':>3}  {'class name':<40}  {'thresh':>6}  {'F1':>6}")
    print(f"  {'-'*60}")

    for c in tqdm(range(num_classes), desc="Calibrating thresholds", unit="class"):
        y_true = (labels == c).astype(int)
        f1s = [
            f1_score(y_true, (probs[:, c] >= t).astype(int), zero_division=0)
            for t in sweep
        ]
        best_t  = float(sweep[int(np.argmax(f1s))])
        best_f1 = float(max(f1s))
        best_thresholds[c] = best_t

        marker = " ←" if best_f1 < 0.65 else ""
        print(f"  [{c:02d}] {class_names[c][:40]:<40}  {best_t:.3f}  {best_f1:.3f}{marker}")
        rows.append([class_names[c], f"{best_t:.4f}", f"{best_f1:.4f}"])

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["class", "best_threshold", "best_val_f1"])
            writer.writerows(rows)
        print(f"\n  Threshold table saved to {output_path}")

    return best_thresholds


def predict_with_thresholds(probs: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """
    Soft-threshold prediction: assign the class with the largest positive margin
    over its per-class threshold (prob_c - threshold_c).

    This naturally raises recall for conservative classes (high threshold →
    needs more confidence) and lowers it for over-predicting ones (low threshold).
    Falls back to argmax, so it always produces a valid prediction.

    Args:
        probs      : (N, C) softmax probabilities.
        thresholds : (C,) per-class thresholds from `calibrate_thresholds`.

    Returns:
        preds: (N,) predicted class indices.
    """
    margin = probs - thresholds[np.newaxis, :]   # (N, C)  signed margin
    return margin.argmax(axis=1)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ConvNeXt V2-Large on DermNet")
    parser.add_argument("--config",     required=True,  help="YAML config path")
    parser.add_argument("--checkpoint", required=True,  help="Model checkpoint (.pt)")
    parser.add_argument("--tta",        action="store_true", help="Use 5-crop TTA")
    parser.add_argument("--merge_val_test", action="store_true", help="Evaluate on merged val and test data")
    parser.add_argument("--calibrate",  action="store_true",
                        help="Per-class threshold calibration on the val split "
                             "(same stratified split used during training, seed=42)")
    parser.add_argument("--gradcam",    action="store_true", help="Generate GradCAM overlays")
    parser.add_argument("--gradcam_n",  type=int, default=20,
                        help="Number of misclassified samples to visualise with GradCAM")
    args = parser.parse_args()

    cfg    = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Eval] Device: {device}")

    data_cfg    = cfg["data"]
    eval_cfg    = cfg.get("evaluation", {})
    image_size  = data_cfg.get("image_size", 384)
    output_dir  = Path(eval_cfg.get("output_dir", "./results/convnextv2_large"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Model ──────────────────────────────────────────────────────────────
    model = load_model(cfg, args.checkpoint, device)

    # ── Dataset (test split) ───────────────────────────────────────────────
    test_root = Path(data_cfg["dataset_root"]) / "test"
    if not test_root.exists():
        test_root = Path(data_cfg["dataset_root"]) / "val"
    test_dataset = ImageFolder(str(test_root), transform=build_val_transforms(image_size))

    if args.merge_val_test:
        print("[Eval] Merging test set with validation split (15% of train) ...")
        train_root = Path(data_cfg["dataset_root"]) / "train"
        val_split = data_cfg.get("val_split", 0.15)
        val_full_ds = ImageFolder(str(train_root), transform=build_val_transforms(image_size))
        _, val_idx = train_test_split(
            range(len(val_full_ds.targets)),
            test_size=val_split,
            stratify=val_full_ds.targets,
            random_state=42,
        )
        val_subset = Subset(val_full_ds, val_idx)
        dataset = torch.utils.data.ConcatDataset([test_dataset, val_subset])
        
        # Monkey-patch .samples for TTA inference compatibility
        val_samples = [val_full_ds.samples[i] for i in val_idx]
        dataset.samples = test_dataset.samples + val_samples
    else:
        dataset = test_dataset

    loader  = torch.utils.data.DataLoader(
        dataset,
        batch_size  = eval_cfg.get("batch_size", 32),
        shuffle     = False,
        num_workers = data_cfg.get("num_workers", 8),
        pin_memory  = True,
    )

    class_names = DERMNET_CLASSES  # canonical ordering

    # ── Inference ──────────────────────────────────────────────────────────
    mixed_precision = cfg["training"].get("mixed_precision", True)

    if args.tta:
        print("[Eval] Running 5-crop TTA inference …")
        preds, labels, probs = run_tta_inference(
            model, dataset, image_size, device,
            batch_size=eval_cfg.get("batch_size", 16),
            mixed_precision=mixed_precision,
        )
    else:
        print("[Eval] Running standard inference …")
        preds, labels, probs = run_inference(model, loader, device, mixed_precision)

    # ── Metrics ────────────────────────────────────────────────────────────
    top1 = (preds == labels).mean() * 100
    top5_correct = sum(
        int(labels[i]) in np.argsort(probs[i])[-5:]
        for i in tqdm(range(len(labels)), desc="Top-5 accuracy", unit="sample")
    )
    top5 = top5_correct / len(labels) * 100

    print(f"\n{'='*55}")
    print(f"  DermNet 23-class  —  ConvNeXt V2-Large Results")
    print(f"  Mode: {'TTA (5-crop)' if args.tta else 'Standard'}")
    print(f"{'='*55}")
    print(f"  Top-1 Accuracy : {top1:.2f}%")
    print(f"  Top-5 Accuracy : {top5:.2f}%")
    print(f"\n{classification_report(labels, preds, target_names=class_names, zero_division=0)}")

    # ── Per-class threshold calibration ───────────────────────────────────
    use_calibrate = args.calibrate or cfg.get("evaluation", {}).get("calibrate_thresholds", False)
    if use_calibrate:
        # Re-create the same val split used during training (seed=42, same ratio)
        train_root   = Path(data_cfg["dataset_root"]) / "train"
        val_split    = data_cfg.get("val_split", 0.15)
        val_full_ds  = ImageFolder(str(train_root), transform=build_val_transforms(image_size))
        _, val_idx   = train_test_split(
            range(len(val_full_ds.targets)),
            test_size    = val_split,
            stratify     = val_full_ds.targets,
            random_state = 42,
        )
        val_subset = Subset(val_full_ds, val_idx)
        val_cal_loader = DataLoader(
            val_subset,
            batch_size  = eval_cfg.get("batch_size", 32),
            shuffle     = False,
            num_workers = data_cfg.get("num_workers", 4),
            pin_memory  = True,
        )

        print("\n[Calibrate] Running inference on val split …")
        _, val_labels, val_probs = run_inference(model, val_cal_loader, device, mixed_precision)

        thresholds = calibrate_thresholds(
            val_labels, val_probs, class_names,
            output_path=str(output_dir / "calibrated_thresholds.csv"),
        )

        cal_preds = predict_with_thresholds(probs, thresholds)
        cal_top1  = (cal_preds == labels).mean() * 100

        print(f"\n{'='*55}")
        print(f"  Calibrated Results  (val-tuned thresholds)")
        print(f"{'='*55}")
        print(f"  Top-1 Accuracy (calibrated) : {cal_top1:.2f}%  "
              f"(Δ {cal_top1 - top1:+.2f}% vs uncalibrated)")
        print(f"\n{classification_report(labels, cal_preds, target_names=class_names, zero_division=0)}")

        save_confusion_matrix(
            labels, cal_preds, class_names,
            output_path=str(output_dir / "confusion_matrix_calibrated.png"),
        )
        save_classification_report(
            labels, cal_preds, class_names,
            output_path=str(output_dir / "classification_report_calibrated.csv"),
        )

    # ── Save outputs ───────────────────────────────────────────────────────
    save_confusion_matrix(
        labels, preds, class_names,
        output_path=str(output_dir / "confusion_matrix.png"),
    )
    save_classification_report(
        labels, preds, class_names,
        output_path=str(output_dir / "classification_report.csv"),
    )

    # ── GradCAM on misclassified samples ───────────────────────────────────
    if args.gradcam:
        from src.utils.xai_hookups import batch_gradcam
        from PIL import Image as PILImage

        wrong_idx = np.where(preds != labels)[0][:args.gradcam_n]
        print(f"\n[GradCAM] Generating overlays for {len(wrong_idx)} misclassified samples …")

        raw_imgs, raw_tensors, raw_cls = [], [], []
        for i in tqdm(wrong_idx, desc="Loading GradCAM samples", unit="img"):
            img_path, label = dataset.samples[i]
            img = np.array(PILImage.open(img_path).convert("RGB").resize((image_size, image_size)))
            tensor = dataset.transform(PILImage.open(img_path).convert("RGB"))
            raw_imgs.append(img)
            raw_tensors.append(tensor)
            raw_cls.append(int(preds[i]))

        batch_gradcam(
            model,
            raw_imgs,
            torch.stack(raw_tensors).to(device),
            raw_cls,
            class_names,
            output_dir=str(output_dir / "gradcam"),
        )

    print(f"\n[Eval] All outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()