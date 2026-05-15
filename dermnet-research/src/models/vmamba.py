"""
src/models/vmamba.py
────────────────────
VMamba-B wrapper for DermNet 23-class classification.

Architecture (VMamba-B / vssm_base_s2l15):
  • 4 stages — depths [2, 2, 15, 2], dims [128, 256, 512, 1024]
  • SS2D (Visual State Space) blocks with 2-D selective scanning
  • 89M parameters, ImageNet-1K top-1 ≈ 83.9%
  • Pretrained via FCMAE / IN-1K at 224px; fine-tuned here at 384px

Selective scan backend:
  • Tries oflex / core / mamba CUDA extensions → all absent on this stack
  • Falls back automatically to selective_scan_torch (pure PyTorch)
  • Cross-scan uses Triton kernel (already available in the env)

Pretrained weights: downloaded on first use to ~/.cache/vmamba/
  Source: MzeroMiko/VMamba GitHub release #v2cls
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

# ── 1. Inject VMamba repo into sys.path so its relative imports resolve ───────
_VMAMBA_MODELS_DIR = str(
    Path(__file__).resolve().parents[3]  # project root …
    / "VMamba" / "classification" / "models"
)
if _VMAMBA_MODELS_DIR not in sys.path:
    sys.path.insert(0, _VMAMBA_MODELS_DIR)

warnings.filterwarnings("ignore", message="Can not import selective_scan_cuda_oflex")
warnings.filterwarnings("ignore", category=FutureWarning, module="timm")

from vmamba import VSSM  # noqa: E402  (import after sys.path patch)


# ──────────────────────────────────────────────────────────────────────────────
VMAMBA_B_SPEC = {
    "depths":       [2, 2, 15, 2],
    "dims":         [128, 256, 512, 1024],
    "params_M":     89,
    "top1_in1k":    83.9,
    "pretrain_res": 224,
}

_PRETRAINED_URL = (
    "https://github.com/MzeroMiko/VMamba/releases/download/"
    "%23v2cls/vssm_base_0229_ckpt_epoch_237.pth"
)
_PRETRAINED_CACHE = Path.home() / ".cache" / "vmamba" / "vssm_base_0229_ckpt_epoch_237.pth"


# ──────────────────────────────────────────────────────────────────────────────
class VMambaBClassifier(nn.Module):
    """
    VMamba-B fine-tuned for DermNet 23-class skin disease classification.

    Modifications over the ImageNet head:
      1. Dropout + fresh Linear classifier (DermNet 23 classes).
      2. forward_features() exposes pooled (B, 1024) embeddings — reused by
         SupCon loss without an extra forward pass.
      3. get_param_groups() provides 6-group LLRD for AdamW.

    The backbone's final avgpool + flatten are kept inside forward_features();
    the original head is bypassed entirely.
    """

    def __init__(
        self,
        num_classes: int = 23,
        pretrained: bool = True,
        drop_path_rate: float = 0.3,
        dropout: float = 0.3,
        layer_decay: float = 0.75,
        use_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.layer_decay = layer_decay
        self.num_classes  = num_classes

        # ── 1. Build VMamba-B backbone (IN-1K head kept temporarily) ─────────
        self.backbone = VSSM(
            depths=[2, 2, 15, 2],
            dims=128,
            drop_path_rate=drop_path_rate,
            patch_size=4,
            in_chans=3,
            num_classes=1000,          # replaced below
            ssm_d_state=1,
            ssm_ratio=2.0,
            ssm_dt_rank="auto",
            ssm_act_layer="silu",
            ssm_conv=3,
            ssm_conv_bias=False,
            ssm_drop_rate=0.0,
            ssm_init="v0",
            forward_type="v05_noz",
            mlp_ratio=4.0,
            mlp_act_layer="gelu",
            mlp_drop_rate=0.0,
            gmlp=False,
            patch_norm=True,
            norm_layer="ln2d",         # channel_first=True path
            downsample_version="v3",
            patchembed_version="v2",
            use_checkpoint=use_checkpoint,
            posembed=False,
            imgsize=224,               # positional embed size (unused — posembed=False)
        )

        in_features: int = self.backbone.num_features  # 1024

        # ── 2. Load pretrained weights (before head replacement) ──────────────
        if pretrained:
            self._load_pretrained()

        # ── 3. Custom head: Dropout + Linear(1024 → 23) ───────────────────────
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        nn.init.trunc_normal_(self.head[-1].weight, std=0.02)
        nn.init.zeros_(self.head[-1].bias)

        self._in_features = in_features

    # ── Pretrained weight loading ─────────────────────────────────────────────

    def _load_pretrained(self) -> None:
        if not _PRETRAINED_CACHE.exists():
            _PRETRAINED_CACHE.parent.mkdir(parents=True, exist_ok=True)
            print(f"[VMamba-B] Downloading pretrained weights …")
            torch.hub.download_url_to_file(_PRETRAINED_URL, str(_PRETRAINED_CACHE))

        ckpt = torch.load(_PRETRAINED_CACHE, map_location="cpu")
        state_dict = ckpt.get("model", ckpt)

        missing, unexpected = self.backbone.load_state_dict(state_dict, strict=False)
        backbone_missing = [k for k in missing if "classifier.head" not in k]
        if backbone_missing:
            print(f"[VMamba-B] Missing backbone keys ({len(backbone_missing)}): "
                  f"{backbone_missing[:3]} …")
        print(f"[VMamba-B] Loaded IN-1K pretrained weights  "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return pooled (B, 1024) feature vector — reused by head and SupCon."""
        x = self.backbone.patch_embed(x)
        if self.backbone.pos_embed is not None:
            pos_embed = (
                self.backbone.pos_embed
                if self.backbone.channel_first
                else self.backbone.pos_embed.permute(0, 2, 3, 1)
            )
            x = x + pos_embed
        for layer in self.backbone.layers:
            x = layer(x)
        # Run classifier up to (not including) the IN-1K linear head
        x = self.backbone.classifier.norm(x)
        x = self.backbone.classifier.permute(x)
        x = self.backbone.classifier.avgpool(x)
        x = self.backbone.classifier.flatten(x)
        return x  # (B, 1024)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))

    # ── Layer-wise LR decay ────────────────────────────────────────────────────

    def get_param_groups(self, base_lr: float) -> list[dict]:
        """
        6-group LLRD for AdamW.  VMamba-B has 4 stages (0-3) + patch_embed.

          head                  → base_lr
          backbone.classifier.* → base_lr × decay^1   (final norm before pool)
          backbone.layers.3     → base_lr × decay^1
          backbone.layers.2     → base_lr × decay^2
          backbone.layers.1     → base_lr × decay^3
          backbone.layers.0     → base_lr × decay^4
          backbone.patch_embed  → base_lr × decay^5
        """
        d = self.layer_decay
        lr_map = {
            "head":                    base_lr * (d ** 0),
            "backbone.classifier":     base_lr * (d ** 1),
            "backbone.layers.3":       base_lr * (d ** 1),
            "backbone.layers.2":       base_lr * (d ** 2),
            "backbone.layers.1":       base_lr * (d ** 3),
            "backbone.layers.0":       base_lr * (d ** 4),
            "backbone.patch_embed":    base_lr * (d ** 5),
        }

        groups: dict[str, list] = {k: [] for k in lr_map}
        assigned: set[str] = set()

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            for key in lr_map:
                if name.startswith(key) and name not in assigned:
                    groups[key].append(param)
                    assigned.add(name)
                    break

        # catch-all: anything unmatched goes to stage-3 bucket
        for name, param in self.named_parameters():
            if param.requires_grad and name not in assigned:
                groups["backbone.layers.3"].append(param)
                assigned.add(name)

        return [
            {"params": groups[k], "lr": lr, "name": k}
            for k, lr in lr_map.items()
            if groups[k]
        ]

    # ── Helpers ───────────────────────────────────────────────────────────────

    def freeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = True

    def count_params(self) -> dict[str, int]:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}

    @staticmethod
    def architecture_summary() -> dict:
        return VMAMBA_B_SPEC


# ──────────────────────────────────────────────────────────────────────────────
# Factory function  (mirrors convnext.build_model interface)
# ──────────────────────────────────────────────────────────────────────────────
def build_model(cfg: dict) -> VMambaBClassifier:
    """
    Instantiate VMambaBClassifier from a YAML config dict.

    Expected cfg keys (under 'model'):
        num_classes, pretrained, drop_path_rate
    Expected cfg keys (under 'training'):
        layer_decay
    """
    model_cfg    = cfg.get("model", {})
    training_cfg = cfg.get("training", {})

    model = VMambaBClassifier(
        num_classes    = model_cfg.get("num_classes", 23),
        pretrained     = model_cfg.get("pretrained", True),
        drop_path_rate = model_cfg.get("drop_path_rate", 0.3),
        dropout        = model_cfg.get("dropout", 0.3),
        layer_decay    = training_cfg.get("layer_decay", 0.75),
        use_checkpoint = model_cfg.get("use_checkpoint", True),
    )

    params = model.count_params()
    print(
        f"[VMamba-B] "
        f"Total params: {params['total']/1e6:.2f}M  |  "
        f"Trainable: {params['trainable']/1e6:.2f}M  |  "
        f"Frozen: {params['frozen']/1e6:.2f}M"
    )
    return model
