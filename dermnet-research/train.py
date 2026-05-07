"""
train.py
────────
Main entry point for training ConvNeXt V2-Large on DermNet 23-class.

Usage:
    # Standard fine-tune (all layers, LLRD enabled)
    python train.py --config configs/convnext_v2.yaml

    # Two-phase: freeze backbone first, then full fine-tune
    python train.py --config configs/convnext_v2.yaml --two_phase

    # Override batch size & epochs from CLI
    python train.py --config configs/convnext_v2.yaml --batch_size 8 --epochs 30

    # Resume from checkpoint
    python train.py --config configs/convnext_v2.yaml --resume checkpoints/epoch010_score72.34.pt

Prerequisites:
    pip install torch torchvision timm pyyaml tensorboard opencv-python pillow numpy
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def override_config(cfg: dict, args: argparse.Namespace) -> dict:
    """Apply CLI overrides on top of YAML config."""
    if args.batch_size:
        cfg["training"]["batch_size"] = args.batch_size
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.lr:
        cfg["training"]["optimizer"]["lr"] = args.lr
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ConvNeXt V2-Large on DermNet")
    parser.add_argument("--config",     default="configs/convnext_v2.yaml",
                        help="Path to YAML config file")
    parser.add_argument("--resume",     default=None,
                        help="Path to checkpoint to resume training from")
    parser.add_argument("--two_phase",  action="store_true",
                        help="Phase 1: train head only; Phase 2: full fine-tune")
    parser.add_argument("--seed",       type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--epochs",     type=int, default=None)
    parser.add_argument("--lr",         type=float, default=None)
    args = parser.parse_args()

    # ── Reproducibility ───────────────────────────────────────────────────
    set_seed(args.seed)

    # ── Config ────────────────────────────────────────────────────────────
    cfg = load_config(args.config)
    cfg = override_config(cfg, args)

    print(f"\n[Config] Loaded from: {args.config}")
    print(f"  Model       : {cfg['model']['name']}")
    print(f"  Dataset     : {cfg['data']['dataset_root']}")
    print(f"  Num classes : {cfg['model']['num_classes']}")

    # ── Imports (delayed to speed up --help) ──────────────────────────────
    from src.models.convnext import build_model
    from src.data_loader     import build_dataloaders
    from src.trainer         import DermNetTrainer

    # ── Data ──────────────────────────────────────────────────────────────
    train_loader, val_loader, _ = build_dataloaders(cfg)

    # ── Model ─────────────────────────────────────────────────────────────
    model = build_model(cfg)

    # ── Optional resume ───────────────────────────────────────────────────
    start_epoch = 1
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model_state"])
        print(f"[Resume] Loaded checkpoint from {args.resume}  "
              f"(epoch {ckpt.get('epoch', '?')})")

    # ── Two-phase training ────────────────────────────────────────────────
    if args.two_phase:
        print("\n── Phase 1: Backbone frozen — training head only ──────────")
        model.freeze_backbone()

        # Short warm-up: ~5 epochs, higher LR for head
        warmup_cfg = {**cfg}
        warmup_cfg["training"] = {
            **cfg["training"],
            "epochs": 5,
            "optimizer": {**cfg["training"]["optimizer"], "lr": 1e-3},
            "scheduler": {"name": "cosine_with_warmup", "warmup_epochs": 1, "min_lr": 1e-5},
            "save_dir":  cfg["training"]["save_dir"] + "_phase1",
        }
        trainer1 = DermNetTrainer(model, train_loader, val_loader, warmup_cfg)
        trainer1.train()

        print("\n── Phase 2: Full fine-tune (all layers, LLRD) ─────────────")
        model.unfreeze_backbone()

    # ── Main training ─────────────────────────────────────────────────────
    trainer = DermNetTrainer(model, train_loader, val_loader, cfg)
    best_ckpt = trainer.train()

    print(f"\n✓ Training complete.")
    print(f"  Best checkpoint: {best_ckpt}")
    print(f"\nNext step — evaluate:")
    print(f"  python evaluate.py --config {args.config} --checkpoint {best_ckpt}")


if __name__ == "__main__":
    main()