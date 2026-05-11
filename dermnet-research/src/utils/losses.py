"""
src/utils/loss.py
─────────────────
Loss functions for DermNet 23-class imbalanced classification.

DermNet Class Imbalance Reality (actual train counts from ./dataset/train/):
─────────────────────────────────────────────────────────────────
 Psoriasis pictures Lichen Planus              1405  ← majority
 Seborrheic Keratoses                          1371
 Tinea / Fungal                                1300
 Eczema Photos                                 1235
 Actinic Keratosis / Malignant                 1149
 Warts / Molluscum                             1086
 Nail Fungus                                   1040
 Acne and Rosacea Photos                        840
 Systemic Disease                               606
 Light Diseases / Pigmentation                  568
 Atopic Dermatitis Photos                       489
 Vascular Tumors                                482
 Melanoma / Nevi                                463
 Bullous Disease Photos                         448
 Scabies / Lyme / Infestations                  431
 Lupus / Connective Tissue                      420
 Vasculitis Photos                              416
 Herpes HPV and other STDs Photos               405
 Exanthems / Drug Eruptions                     404
 Cellulitis / Bacterial                         288
 Poison Ivy / Contact Dermatitis                260
 Hair Loss Photos Alopecia                      239
 Urticaria Hives                                212  ← smallest class
─────────────────────────────────────────────────────────────────
Imbalance ratio ≈ 6.6:1  (Psoriasis vs Urticaria Hives)

Available losses:
  1. LabelSmoothingCrossEntropy  — baseline, handles MixUp soft labels
  2. FocalLoss                   — downweights easy examples (best for imbalance)
  3. ClassBalancedFocalLoss      — Focal + class-frequency-based re-weighting (CB Loss)
  4. WeightedCrossEntropy        — inverse-frequency class weights + optional smoothing
  5. AsymmetricLoss              — separate γ for positive/negative (medical imaging)
  6. CombinedLoss                — FocalLoss + LabelSmoothing composite

Recommendation for DermNet:
  • During TRAINING     → ClassBalancedFocalLoss  (best handles 62:1 ratio)
  • During FINE-TUNE    → FocalLoss (γ=2)         (standard, well-validated)
  • With MixUp/CutMix   → always wrap with LabelSmoothingCrossEntropy branch

All losses accept both:
  • Hard targets  : LongTensor (B,)    — integer class indices
  • Soft targets  : FloatTensor (B, C) — from MixUp / CutMix
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ──────────────────────────────────────────────────────────────────────────────
# 1. Label-Smoothing Cross-Entropy
# ──────────────────────────────────────────────────────────────────────────────
class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross-entropy with label smoothing.

    Handles both hard (long) and soft (float) targets produced by MixUp/CutMix.
    ε-smoothing pushes probability mass from the ground-truth class onto all
    others, reducing overconfidence and improving calibration.

    Args:
        smoothing   : Label-smoothing ε ∈ [0, 1).  Typically 0.1.
        num_classes : Number of output classes (23 for DermNet).
    """

    def __init__(self, smoothing: float = 0.1, num_classes: int = 23) -> None:
        super().__init__()
        self.smoothing   = smoothing
        self.num_classes = num_classes

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)          # (B, C)

        if targets.dim() == 2:                             # soft targets (MixUp)
            soft = targets * (1 - self.smoothing) + self.smoothing / self.num_classes
            return -(soft * log_probs).sum(dim=-1).mean()

        # Hard integer targets
        smooth_val = self.smoothing / (self.num_classes - 1)
        with torch.no_grad():
            smooth_targets = torch.full_like(log_probs, smooth_val)
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        return -(smooth_targets * log_probs).sum(dim=-1).mean()


# ──────────────────────────────────────────────────────────────────────────────
# 2. Focal Loss
# ──────────────────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    """
    Focal Loss (Lin et al., 2017) — reduces loss contribution from easy,
    well-classified examples and focuses learning on hard examples.

    FL(p_t) = -α_t · (1 - p_t)^γ · log(p_t)

    Particularly effective for DermNet because:
      • Minority classes (Vasculitis, Vascular Tumors) are hard to learn.
      • Majority classes (Eczema) are over-represented but easy.
      • γ > 0 suppresses the dominant easy-example gradient signal.

    Args:
        gamma       : Focusing parameter γ ≥ 0. Typical: 2.0.
                      γ=0 → standard CE. Higher γ → more focus on hard examples.
        alpha       : Per-class weighting tensor of shape (C,).
                      Pass class-frequency inverse weights for combined effect.
                      If None, uniform weights are used.
        reduction   : 'mean' | 'sum' | 'none'.
        num_classes : 23 for DermNet.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        reduction: str = "mean",
        num_classes: int = 23,
    ) -> None:
        super().__init__()
        self.gamma       = gamma
        self.reduction   = reduction
        self.num_classes = num_classes

        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.register_buffer("alpha", torch.ones(num_classes))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs    = F.softmax(logits, dim=-1)                  # (B, C)
        log_probs = F.log_softmax(logits, dim=-1)             # (B, C)

        if targets.dim() == 2:
            # Soft targets: compute weighted sum over classes
            p_t      = (probs * targets).sum(dim=-1)          # (B,)
            log_p_t  = (log_probs * targets).sum(dim=-1)      # (B,)
            # Alpha: expected alpha under soft distribution
            alpha_t  = (self.alpha.unsqueeze(0) * targets).sum(dim=-1)
        else:
            # Hard integer targets
            B = logits.size(0)
            p_t     = probs[torch.arange(B), targets]         # (B,)
            log_p_t = log_probs[torch.arange(B), targets]     # (B,)
            alpha_t = self.alpha[targets]                      # (B,)

        focal_weight = (1 - p_t) ** self.gamma
        loss = -alpha_t * focal_weight * log_p_t              # (B,)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ──────────────────────────────────────────────────────────────────────────────
# 3. Class-Balanced Focal Loss  (CB Loss, Cui et al., 2019)
# ──────────────────────────────────────────────────────────────────────────────
class ClassBalancedFocalLoss(nn.Module):
    """
    Class-Balanced Focal Loss (Cui et al., CVPR 2019).

    Addresses the effective number of samples problem. Instead of weighting by
    1/n_i, uses (1 - β^n_i) / (1 - β) which better reflects the diminishing
    marginal value of new samples in the long-tailed regime.

    CB weight_i = (1 - β) / (1 - β^n_i)

    With β → 1 this approaches 1/n_i; with β = 0 it gives uniform weights.
    β = 0.9999 is recommended for highly imbalanced datasets.

    Good choice for DermNet when using CB-focal; for actual 6.6:1 ratio CombinedLoss is preferred.

    Args:
        samples_per_class : list or tensor of per-class sample counts.
                            e.g. [1677, 1400, ..., 27] for 23 DermNet classes.
        beta              : Hyperparameter β ∈ [0, 1). Default 0.9999.
        gamma             : Focal loss γ. Default 2.0.
        num_classes       : 23.
    """

    def __init__(
        self,
        samples_per_class: list[int],
        beta: float = 0.9999,
        gamma: float = 2.0,
        num_classes: int = 23,
    ) -> None:
        super().__init__()
        self.gamma       = gamma
        self.num_classes = num_classes

        # Compute CB weights
        effective_num = [1.0 - beta ** n for n in samples_per_class]
        weights = [(1.0 - beta) / en for en in effective_num]
        # Normalise so they sum to num_classes (keeps loss magnitude stable)
        total = sum(weights)
        weights = [w * num_classes / total for w in weights]
        self.register_buffer("cb_weights", torch.tensor(weights, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs    = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)

        if targets.dim() == 2:
            p_t      = (probs * targets).sum(dim=-1)
            log_p_t  = (log_probs * targets).sum(dim=-1)
            alpha_t  = (self.cb_weights.unsqueeze(0) * targets).sum(dim=-1)
        else:
            B = logits.size(0)
            p_t     = probs[torch.arange(B), targets]
            log_p_t = log_probs[torch.arange(B), targets]
            alpha_t = self.cb_weights[targets]

        focal_weight = (1 - p_t) ** self.gamma
        loss = -alpha_t * focal_weight * log_p_t
        return loss.mean()


# ──────────────────────────────────────────────────────────────────────────────
# 4. Weighted Cross-Entropy
# ──────────────────────────────────────────────────────────────────────────────
class WeightedCrossEntropy(nn.Module):
    """
    Standard cross-entropy with inverse-frequency class weights + label smoothing.

    Simpler alternative to Focal Loss. Good when γ tuning is undesirable.

    weight_i = total_samples / (num_classes × n_i)   [normalised inverse freq]

    Args:
        samples_per_class : per-class sample counts.
        smoothing         : label smoothing ε. 0.0 = standard WCE.
        num_classes       : 23.
    """

    def __init__(
        self,
        samples_per_class: list[int],
        smoothing: float = 0.05,
        num_classes: int = 23,
    ) -> None:
        super().__init__()
        self.smoothing   = smoothing
        self.num_classes = num_classes

        total   = sum(samples_per_class)
        weights = [total / (num_classes * n) for n in samples_per_class]
        self.register_buffer("class_weights", torch.tensor(weights, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.dim() == 2:
            # Soft targets (MixUp/CutMix): compute per-sample CE then scale by expected class weight.
            # Do NOT renormalise after weighting — that cancels the weights entirely.
            log_probs  = F.log_softmax(logits, dim=-1)
            smooth     = targets * (1 - self.smoothing) + self.smoothing / self.num_classes
            per_sample = -(smooth * log_probs).sum(dim=-1)          # (B,)
            w          = (self.class_weights.unsqueeze(0) * targets).sum(dim=-1)  # (B,)
            return (w * per_sample).mean()

        return F.cross_entropy(
            logits,
            targets,
            weight          = self.class_weights,
            label_smoothing = self.smoothing,
        )


# ──────────────────────────────────────────────────────────────────────────────
# 5. Asymmetric Loss  (Ridnik et al., 2021)
# ──────────────────────────────────────────────────────────────────────────────
class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss for multi-label / multi-class (adapted for single-label).

    Uses different focusing parameters for positive (γ+) and negative (γ-)
    predictions, with a probability margin shift (m) to hard-discard easy negatives.

    ASL is effective in medical imaging where:
      • False negatives (missing disease) are far more costly than false positives.
      • Background / "normal" predictions dominate the negative gradient.

    Args:
        gamma_pos : γ for positive (correct) class. Default 0. (no focusing on pos)
        gamma_neg : γ for negative classes. Default 4. (strong downweight of easy neg)
        clip      : Probability shift margin m ∈ [0, 0.5]. Default 0.05.
        num_classes: 23.
    """

    def __init__(
        self,
        gamma_pos: float = 0,
        gamma_neg: float = 4,
        clip: float = 0.05,
        num_classes: int = 23,
    ) -> None:
        super().__init__()
        self.gamma_pos   = gamma_pos
        self.gamma_neg   = gamma_neg
        self.clip        = clip
        self.num_classes = num_classes

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)              # (B, C)

        # Convert hard targets to one-hot
        if targets.dim() == 1:
            one_hot = torch.zeros_like(probs)
            one_hot.scatter_(1, targets.unsqueeze(1), 1.0)
            targets = one_hot

        # Positive / negative split
        xs_pos = probs
        xs_neg = 1 - probs

        # Probability shift (margin clipping for negatives)
        if self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)

        # Asymmetric focal weights
        log_xs_pos  = torch.log(xs_pos.clamp(min=1e-8))
        log_xs_neg  = torch.log(xs_neg.clamp(min=1e-8))

        loss_pos = targets       * (1 - xs_pos) ** self.gamma_pos * log_xs_pos
        loss_neg = (1 - targets) * xs_neg       ** self.gamma_neg * log_xs_neg

        loss = -(loss_pos + loss_neg)
        return loss.sum(dim=-1).mean()


# ──────────────────────────────────────────────────────────────────────────────
# 6. Combined Loss  (Focal + LabelSmoothing composite)
# ──────────────────────────────────────────────────────────────────────────────
class CombinedLoss(nn.Module):
    """
    Weighted sum of Focal Loss and Label-Smoothing Cross-Entropy.

    loss = α · FocalLoss + (1-α) · LabelSmoothingCE

    Useful when MixUp/CutMix augmentation is active (LS handles soft targets
    more gracefully) but you still want focal down-weighting.

    Args:
        focal_weight  : α ∈ [0,1]. Weight for focal component. Default 0.7.
        gamma         : Focal γ. Default 2.0.
        smoothing     : Label smoothing ε. Default 0.1.
        alpha         : Optional per-class weight tensor of shape (C,).
        num_classes   : 23.
    """

    def __init__(
        self,
        focal_weight: float = 0.7,
        gamma: float = 2.0,
        smoothing: float = 0.1,
        alpha: Optional[torch.Tensor] = None,
        num_classes: int = 23,
    ) -> None:
        super().__init__()
        self.w_focal   = focal_weight
        self.w_ls      = 1.0 - focal_weight
        self.focal     = FocalLoss(gamma=gamma, alpha=alpha, num_classes=num_classes)
        self.ls_ce     = LabelSmoothingCrossEntropy(smoothing=smoothing, num_classes=num_classes)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        return_components: bool = False,
    ):
        focal_val = self.focal(logits, targets)
        ls_val    = self.ls_ce(logits, targets)
        combined  = self.w_focal * focal_val + self.w_ls * ls_val
        if return_components:
            return combined, focal_val, ls_val
        return combined


# ──────────────────────────────────────────────────────────────────────────────
# 7. Supervised Contrastive Loss  (Khosla et al., NeurIPS 2020)
# ──────────────────────────────────────────────────────────────────────────────
class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss for second-stage confusion-aware fine-tuning.

    Pulls same-class embeddings together and pushes different-class embeddings
    apart in the feature space, sharpening decision boundaries between the
    visually confused DermNet class pairs:
        cellulitis ↔ eczema,  contact dermatitis ↔ psoriasis,
        exanthems ↔ drug eruptions,  herpes ↔ warts

    Usage — two-phase training:
        Phase 1: standard classification (CombinedLoss on logits)
        Phase 2: add SupConLoss on L2-normalised feature embeddings

    In the trainer, after the forward pass::

        logits   = model(images)
        features = model.forward_features(images)          # (B, 1536)
        features = F.normalize(features, dim=-1)           # L2 normalise

        cls_loss  = criterion(logits, targets)             # CombinedLoss
        supcon    = supcon_loss(features, targets)         # SupConLoss
        loss      = cls_loss + supcon_weight * supcon      # supcon_weight ≈ 0.1–0.3

    Note: SupConLoss requires hard integer labels. When the collate returns soft
    labels (MixUp/CutMix batch), SupConLoss returns a zero-gradient tensor and
    is effectively skipped — this is intentional and correct.

    Args:
        temperature : Scaling temperature τ. Default 0.07 (standard from paper).
                      Lower τ → sharper distribution; higher → smoother.
    """

    def __init__(self, temperature: float = 0.15) -> None:
        super().__init__()
        # temperature ≥ 0.1 required: at 0.07 exp(sim/τ) overflows fp16 (max ~65504)
        # for batch_size=16.  0.15 is safe and still produces sharp contrastive distributions.
        self.temperature = temperature

    def forward(self, features: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features : (B, D) — L2-normalised embedding vectors.
            targets  : (B,) integer labels OR (B, C) soft labels (MixUp — skipped).

        Returns:
            Scalar SupCon loss.
        """
        if targets.dim() == 2:
            # Soft labels (MixUp/CutMix): contrastive learning with mixed labels is
            # ill-defined — argmax fallback assigns wrong pairs (50/50 mix → one class).
            # Return zero gradient instead of incorrect contrastive signal.
            return features.sum() * 0.0

        device = features.device
        B = features.size(0)

        # Pairwise cosine similarity (features already L2-normalised)
        sim = torch.matmul(features, features.T) / self.temperature  # (B, B)

        # Positive mask: same class, exclude diagonal (self-pairs)
        labels_row = targets.unsqueeze(1).expand(B, B)
        labels_col = targets.unsqueeze(0).expand(B, B)
        mask_pos   = (labels_row == labels_col).float()
        mask_diag  = torch.eye(B, device=device)
        mask_pos   = mask_pos - mask_diag

        # Numerically stable log-sum-exp over all non-self pairs
        sim_max  = sim.max(dim=1, keepdim=True).values.detach()
        exp_sim  = torch.exp(sim - sim_max) * (1 - mask_diag)
        log_denom = torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12) + sim_max

        # Per-anchor loss: mean over positive pairs
        loss_matrix = -(sim - log_denom) * mask_pos      # (B, B)
        n_pos       = mask_pos.sum(dim=1)                 # (B,)
        valid       = n_pos > 0

        if valid.sum() == 0:
            return features.sum() * 0.0                   # zero grad, avoids NaN

        loss = (loss_matrix.sum(dim=1) / n_pos.clamp(min=1))[valid].mean()
        return loss


# ──────────────────────────────────────────────────────────────────────────────
# Factory: build_loss()  —  called by trainer.py from config YAML
# ──────────────────────────────────────────────────────────────────────────────
# Approximate DermNet training-split counts per class (canonical order)
DERMNET_TRAIN_COUNTS = [
     840,  # Acne and Rosacea Photos
    1149,  # Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions
     489,  # Atopic Dermatitis Photos
     448,  # Bullous Disease Photos
     288,  # Cellulitis Impetigo and other Bacterial Infections
    1235,  # Eczema Photos
     404,  # Exanthems and Drug Eruptions
     239,  # Hair Loss Photos Alopecia and other Hair Diseases  ← smallest class
     405,  # Herpes HPV and other STDs Photos
     568,  # Light Diseases and Disorders of Pigmentation
     420,  # Lupus and other Connective Tissue diseases
     463,  # Melanoma Skin Cancer Nevi and Moles
    1040,  # Nail Fungus and other Nail Disease
     260,  # Poison Ivy Photos and other Contact Dermatitis
    1405,  # Psoriasis pictures Lichen Planus and related diseases  ← largest class
     431,  # Scabies Lyme Disease and other Infestations and Bites
    1371,  # Seborrheic Keratoses and other Benign Tumors
     606,  # Systemic Disease
    1300,  # Tinea Ringworm Candidiasis and other Fungal Infections
     212,  # Urticaria Hives
     482,  # Vascular Tumors
     416,  # Vasculitis Photos
    1086,  # Warts Molluscum and other Viral Infections
]
# Actual imbalance ratio: 6.6:1  (Psoriasis 1405 vs Urticaria 212)
# Source: counted from ./dataset/train/ on disk — update if dataset changes


def build_loss(cfg: dict, device: torch.device) -> nn.Module:
    """
    Instantiate the loss function from config dict.

    Config key: training.loss.name
    Options:
        label_smoothing_ce        → LabelSmoothingCrossEntropy
        focal                     → FocalLoss
        class_balanced_focal      → ClassBalancedFocalLoss  (recommended)
        weighted_ce               → WeightedCrossEntropy
        asymmetric                → AsymmetricLoss
        combined                  → CombinedLoss

    Example YAML:
        training:
          loss:
            name: class_balanced_focal
            gamma: 2.0
            beta: 0.9999
            smoothing: 0.1
    """
    loss_cfg    = cfg.get("training", {}).get("loss", {})
    name        = loss_cfg.get("name", "class_balanced_focal")
    num_classes = cfg.get("model", {}).get("num_classes", 23)

    # Use dataset counts from config if provided, else fall back to hardcoded estimates
    data_cfg = cfg.get("data", {})
    counts   = data_cfg.get("samples_per_class", DERMNET_TRAIN_COUNTS)

    print(f"[Loss] Building '{name}' loss for {num_classes} classes")

    if name == "label_smoothing_ce":
        return LabelSmoothingCrossEntropy(
            smoothing   = loss_cfg.get("smoothing", 0.1),
            num_classes = num_classes,
        ).to(device)

    elif name == "focal":
        alpha = None
        if loss_cfg.get("use_alpha_weights", False):
            total = sum(counts)
            weights = [total / (num_classes * n) for n in counts]
            alpha = torch.tensor(weights, dtype=torch.float32).to(device)
        return FocalLoss(
            gamma       = loss_cfg.get("gamma", 2.0),
            alpha       = alpha,
            num_classes = num_classes,
        ).to(device)

    elif name == "class_balanced_focal":
        return ClassBalancedFocalLoss(
            samples_per_class = counts,
            beta              = loss_cfg.get("beta", 0.9999),
            gamma             = loss_cfg.get("gamma", 2.0),
            num_classes       = num_classes,
        ).to(device)

    elif name == "weighted_ce":
        return WeightedCrossEntropy(
            samples_per_class = counts,
            smoothing         = loss_cfg.get("smoothing", 0.05),
            num_classes       = num_classes,
        ).to(device)

    elif name == "asymmetric":
        return AsymmetricLoss(
            gamma_pos   = loss_cfg.get("gamma_pos", 0),
            gamma_neg   = loss_cfg.get("gamma_neg", 4),
            clip        = loss_cfg.get("clip", 0.05),
            num_classes = num_classes,
        ).to(device)

    elif name == "combined":
        alpha = None
        if loss_cfg.get("use_alpha_weights", False):
            total = sum(counts)
            weights = [total / (num_classes * n) for n in counts]
            alpha = torch.tensor(weights, dtype=torch.float32).to(device)
        return CombinedLoss(
            focal_weight = loss_cfg.get("focal_weight", 0.7),
            gamma        = loss_cfg.get("gamma", 2.0),
            smoothing    = loss_cfg.get("smoothing", 0.1),
            alpha        = alpha,
            num_classes  = num_classes,
        ).to(device)

    elif name == "supcon":
        return SupConLoss(
            temperature = loss_cfg.get("temperature", 0.15),
        ).to(device)

    else:
        raise ValueError(
            f"Unknown loss name '{name}'. Choose from: "
            "label_smoothing_ce, focal, class_balanced_focal, "
            "weighted_ce, asymmetric, combined, supcon"
        )