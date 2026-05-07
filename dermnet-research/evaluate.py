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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from torch.cuda.amp import autocast
from torchvision.datasets import ImageFolder

from src.data_loader     import build_val_transforms, DERMNET_CLASSES, NUM_CLASSES
from src.models.convnext import build_model


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_model(cfg: dict, ckpt_path: str, device: torch.device) -> torch.nn.Module:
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

    for images, labels in loader:
        images = images.to(device, non_blocking=True)

        with autocast(enabled=mixed_precision):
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

    for idx in range(0, len(dataset), batch_size):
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

        with autocast(enabled=mixed_precision):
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
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ConvNeXt V2-Large on DermNet")
    parser.add_argument("--config",     required=True,  help="YAML config path")
    parser.add_argument("--checkpoint", required=True,  help="Model checkpoint (.pt)")
    parser.add_argument("--tta",        action="store_true", help="Use 5-crop TTA")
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
    dataset = ImageFolder(str(test_root), transform=build_val_transforms(image_size))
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
        for i in range(len(labels))
    )
    top5 = top5_correct / len(labels) * 100

    print(f"\n{'='*55}")
    print(f"  DermNet 23-class  —  ConvNeXt V2-Large Results")
    print(f"  Mode: {'TTA (5-crop)' if args.tta else 'Standard'}")
    print(f"{'='*55}")
    print(f"  Top-1 Accuracy : {top1:.2f}%")
    print(f"  Top-5 Accuracy : {top5:.2f}%")
    print(f"\n{classification_report(labels, preds, target_names=class_names, zero_division=0)}")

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
        from src.utils.xai_hooks import batch_gradcam
        import numpy as np
        from PIL import Image as PILImage

        wrong_idx = np.where(preds != labels)[0][:args.gradcam_n]
        print(f"\n[GradCAM] Generating overlays for {len(wrong_idx)} misclassified samples …")

        raw_imgs, raw_tensors, raw_cls = [], [], []
        for i in wrong_idx:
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