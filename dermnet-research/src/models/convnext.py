"""
src/models/convnext.py
──────────────────────
ConvNeXt V2-Large backbone wrapper for DermNet 23-class classification.

Architecture Overview (ConvNeXt V2-Large):
  • 4 stages with depths [3, 3, 27, 3]
  • Channel widths [192, 384, 768, 1536]
  • Depthwise Conv  →  LayerNorm  →  1×1 Conv  →  GELU  →  GRN  →  1×1 Conv
  • Global Response Normalization (GRN) replaces V1's Layer Scale
  • Pretrained via FCMAE (Fully Convolutional Masked AutoEncoder) on ImageNet-22k
    then fine-tuned on ImageNet-1k at 384px resolution.

timm model_name: convnextv2_large.fcmae_ft_in22k_in1k_384
"""

from __future__ import annotations

import torch
import torch.nn as nn
import timm
from typing import Optional


# ──────────────────────────────────────────────────────────────────────────────
# ConvNeXt V2 Stage / Block spec (for documentation / assertions)
# ──────────────────────────────────────────────────────────────────────────────
CONVNEXTV2_LARGE_SPEC = {
    "depths":   [3, 3, 27, 3],
    "dims":     [192, 384, 768, 1536],
    "params_M": 197.96,          # ~198 M parameters
    "top1_in1k_384": 87.26,      # ImageNet-1k top-1 (%) at 384px
}


class ConvNeXtV2Classifier(nn.Module):
    """
    ConvNeXt V2-Large fine-tuned for DermNet 23-class skin disease classification.

    Modifications over the ImageNet head:
      1. Dropout before the final linear (regularisation for small medical dataset).
      2. Optional layer-wise learning-rate decay groups exposed via
         `get_param_groups()` for AdamW.
      3. Forward returns raw logits (no softmax) — pair with
         LabelSmoothingCrossEntropy or standard CE + softmax at inference.

    Args:
        num_classes (int): Number of output classes. Default 23 for DermNet.
        pretrained (bool): Load FCMAE + IN22k + IN1k weights from timm hub.
        drop_path_rate (float): Stochastic depth rate. 0.2 for Large variant.
        dropout (float): Dropout rate inserted before classifier head.
        layer_decay (float): LLRD multiplier; each stage gets lr * layer_decay^depth.
    """

    TIMM_MODEL_NAME = "convnextv2_large.fcmae_ft_in22k_in1k_384"

    def __init__(
        self,
        num_classes: int = 23,
        pretrained: bool = True,
        drop_path_rate: float = 0.2,
        dropout: float = 0.3,
        layer_decay: float = 0.8,
    ) -> None:
        super().__init__()

        self.num_classes = num_classes
        self.layer_decay = layer_decay

        # ── 1. Load backbone (head removed; we build our own) ──────────────
        self.backbone = timm.create_model(
            self.TIMM_MODEL_NAME,
            pretrained=pretrained,
            num_classes=0,            # strip the IN1k 1000-class head
            drop_path_rate=drop_path_rate,
            global_pool="avg",        # global average pooling after stage-4
        )

        # Feature dimension after backbone (1536 for Large)
        in_features: int = self.backbone.num_features  # 1536

        # ── 2. Custom classification head ───────────────────────────────────
        #   LayerNorm  →  Dropout  →  Linear(1536, 23)
        #   (timm's ConvNeXtV2 already has a head norm; we keep ours explicit)
        self.head = nn.Sequential(
            nn.LayerNorm(in_features, eps=1e-6),
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

        # Initialise new head weights
        nn.init.trunc_normal_(self.head[-1].weight, std=0.02)
        nn.init.zeros_(self.head[-1].bias)

    # ──────────────────────────────────────────────────────────────────────
    # Forward
    # ──────────────────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, 384, 384) input tensor, ImageNet-normalised.
        Returns:
            logits: (B, num_classes) raw logits.
        """
        features = self.backbone(x)   # (B, 1536)
        logits   = self.head(features) # (B, 23)
        return logits

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return pooled feature vector before the classifier head (for XAI / embedding)."""
        return self.backbone(x)  # (B, 1536)

    # ──────────────────────────────────────────────────────────────────────
    # Layer-wise LR Decay (LLRD)
    # ──────────────────────────────────────────────────────────────────────
    def get_param_groups(self, base_lr: float) -> list[dict]:
        """
        Builds parameter groups with layer-wise LR decay for AdamW.

        ConvNeXt V2-Large has 4 stages (0-3) + stem (downsampling layers).
        Deeper stages (closer to input) get exponentially smaller LRs.

        LR assignments:
          head          → base_lr
          stage 3       → base_lr * layer_decay^1
          stage 2       → base_lr * layer_decay^2
          stage 1       → base_lr * layer_decay^3
          stage 0       → base_lr * layer_decay^4
          stem          → base_lr * layer_decay^5

        Returns list of dicts compatible with torch.optim.AdamW.
        """
        decay = self.layer_decay

        # Named stage → LR multiplier
        stage_lr_map = {
            "head":       base_lr * (decay ** 0),
            "stages.3":   base_lr * (decay ** 1),
            "stages.2":   base_lr * (decay ** 2),
            "stages.1":   base_lr * (decay ** 3),
            "stages.0":   base_lr * (decay ** 4),
            "stem":       base_lr * (decay ** 5),
            "downsample": base_lr * (decay ** 5),
        }

        # Bucket each named parameter
        groups: dict[str, list] = {k: [] for k in stage_lr_map}
        assigned: set[str] = set()

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            for stage_key in stage_lr_map:
                if stage_key in name and name not in assigned:
                    groups[stage_key].append(param)
                    assigned.add(name)
                    break

        # backbone.norm.* (final LayerNorm before global avg-pool) doesn't match any
        # stage key above — without this catch-all it is silently never updated.
        # Treat it as stage-3 depth (it immediately follows stage 3).
        for name, param in self.named_parameters():
            if param.requires_grad and name not in assigned:
                groups["stages.3"].append(param)
                assigned.add(name)

        return [
            {"params": groups[k], "lr": lr, "name": k}
            for k, lr in stage_lr_map.items()
            if groups[k]
        ]

    # ──────────────────────────────────────────────────────────────────────
    # Convenience helpers
    # ──────────────────────────────────────────────────────────────────────
    def freeze_backbone(self) -> None:
        """Freeze all backbone parameters (train head only — phase-1 warm-up)."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze full network for end-to-end fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def count_params(self) -> dict[str, int]:
        total    = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}

    @staticmethod
    def architecture_summary() -> dict:
        """Return ConvNeXt V2-Large spec for logging."""
        return CONVNEXTV2_LARGE_SPEC


# ──────────────────────────────────────────────────────────────────────────────
# Factory function (used by train.py / evaluate.py)
# ──────────────────────────────────────────────────────────────────────────────
def build_model(cfg: dict) -> ConvNeXtV2Classifier:
    """
    Instantiate ConvNeXtV2Classifier from a config dict (loaded from YAML).

    Expected cfg keys (under 'model'):
        num_classes, pretrained, drop_path_rate
    Expected cfg keys (under 'training'):
        layer_decay
    """
    model_cfg    = cfg.get("model", {})
    training_cfg = cfg.get("training", {})

    model = ConvNeXtV2Classifier(
        num_classes    = model_cfg.get("num_classes", 23),
        pretrained     = model_cfg.get("pretrained", True),
        drop_path_rate = model_cfg.get("drop_path_rate", 0.2),
        layer_decay    = training_cfg.get("layer_decay", 0.8),
    )

    params = model.count_params()
    print(
        f"[ConvNeXtV2-Large] "
        f"Total params: {params['total']/1e6:.2f}M  |  "
        f"Trainable: {params['trainable']/1e6:.2f}M  |  "
        f"Frozen: {params['frozen']/1e6:.2f}M"
    )
    return model