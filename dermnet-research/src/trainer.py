from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross-entropy loss with label smoothing.
    Accepts both integer targets (hard) and float tensors (soft / MixUp).
    """

    def __init__(self, smoothing: float = 0.1, num_classes: int = 23) -> None:
        super().__init__()
        self.smoothing   = smoothing
        self.num_classes = num_classes
        self.confidence  = 1.0 - smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = torch.log_softmax(logits, dim=-1)

        # Soft targets from MixUp / CutMix (float tensor of shape [B, C])
        if targets.dim() == 2:
            soft = targets * (1 - self.smoothing) + self.smoothing / self.num_classes
            loss = -(soft * log_probs).sum(dim=-1).mean()
        else:
            # Hard integer targets → standard label smoothing
            smooth_val = self.smoothing / (self.num_classes - 1)
            with torch.no_grad():
                smooth_targets = torch.full_like(log_probs, smooth_val)
                smooth_targets.scatter_(1, targets.unsqueeze(1), self.confidence)
            loss = -(smooth_targets * log_probs).sum(dim=-1).mean()
        return loss


def build_cosine_schedule_with_warmup(
    optimizer: AdamW,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 1e-3,
) -> LambdaLR:
    """
    Linear warmup then cosine annealing down to min_lr_ratio × base_lr.
    Applied as a LambdaLR multiplicative factor.
    """

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step) / max(1, warmup_steps)
        progress = (current_step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine   = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(min_lr_ratio, cosine)

    return LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def accuracy(logits: torch.Tensor, labels: torch.Tensor, topk=(1, 5)):
    """Compute top-k accuracy. labels must be integer class indices."""
    maxk  = max(topk)
    batch = labels.size(0)
    _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
    pred    = pred.t()
    correct = pred.eq(labels.view(1, -1).expand_as(pred))
    return {
        f"top{k}": correct[:k].reshape(-1).float().sum(0).item() / batch * 100
        for k in topk
    }

class CheckpointManager:
    def __init__(self, save_dir: str, top_k: int = 3, metric_mode: str = "max") -> None:
        self.save_dir    = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.top_k       = top_k
        self.mode        = metric_mode
        self.best_scores: list[tuple[float, str]] = []  # (score, path)

    def save(self, state: dict, epoch: int, score: float) -> None:
        ckpt_path = self.save_dir / f"epoch{epoch:03d}_score{score:.4f}.pt"
        torch.save(state, ckpt_path)

        self.best_scores.append((score, str(ckpt_path)))
        self.best_scores.sort(key=lambda x: x[0], reverse=(self.mode == "max"))

        # Prune if we exceed top_k
        while len(self.best_scores) > self.top_k:
            _, old_path = self.best_scores.pop()
            if os.path.exists(old_path):
                os.remove(old_path)

    @property
    def best_score(self) -> float:
        if not self.best_scores:
            return float("-inf") if self.mode == "max" else float("inf")
        return self.best_scores[0][0]

    @property
    def best_ckpt_path(self) -> Optional[str]:
        if not self.best_scores:
            return None
        return self.best_scores[0][1]


class DermNetTrainer:
    """
    Full training loop for ConvNeXt V2-Large on DermNet.

    Usage:
        trainer = DermNetTrainer(model, train_loader, val_loader, cfg)
        trainer.train()
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: dict,
        device: Optional[torch.device] = None,
    ) -> None:
        self.cfg          = cfg
        self.device       = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model        = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader   = val_loader

        training_cfg = cfg["training"]
        model_cfg    = cfg["model"]

        self.epochs            = training_cfg["epochs"]
        self.accum_steps       = training_cfg.get("accumulation_steps", 4)
        self.grad_clip         = training_cfg.get("gradient_clipping", 1.0)
        self.mixed_precision   = training_cfg.get("mixed_precision", True)
        self.num_classes       = model_cfg["num_classes"]
 
        loss_cfg     = training_cfg.get("loss", {})
        self.criterion = LabelSmoothingCrossEntropy(
            smoothing   = loss_cfg.get("smoothing", 0.1),
            num_classes = self.num_classes,
        )
 
        opt_cfg   = training_cfg["optimizer"]
        base_lr   = float(opt_cfg["lr"])
        param_groups = model.get_param_groups(base_lr)

        self.optimizer = AdamW(
            param_groups,
            lr           = base_lr,
            weight_decay = float(opt_cfg.get("weight_decay", 0.05)),
            betas        = tuple(opt_cfg.get("betas", [0.9, 0.999])),
            eps          = float(opt_cfg.get("eps", 1e-8)),
        )
 
        sched_cfg     = training_cfg["scheduler"]
        warmup_epochs = sched_cfg.get("warmup_epochs", 5)
        steps_per_epoch = len(train_loader) // self.accum_steps
        total_steps     = self.epochs * steps_per_epoch
        warmup_steps    = warmup_epochs * steps_per_epoch
        min_lr_ratio    = float(sched_cfg.get("min_lr", 1e-7)) / base_lr

        self.scheduler = build_cosine_schedule_with_warmup(
            self.optimizer, warmup_steps, total_steps, min_lr_ratio
        )
 
        self.scaler = GradScaler(enabled=self.mixed_precision)
 
        ckpt_cfg   = training_cfg
        self.ckpt_mgr = CheckpointManager(
            save_dir = ckpt_cfg.get("save_dir", "./checkpoints/convnextv2_large"),
            top_k    = ckpt_cfg.get("save_top_k", 3),
        )

        log_cfg = cfg.get("logging", {})
        self.writer = (
            SummaryWriter(log_dir=log_cfg.get("log_dir", "./runs/convnextv2_large"))
            if log_cfg.get("use_tensorboard", True) else None
        )
        self.log_interval       = log_cfg.get("log_interval", 10)
        self.early_stop_patience = training_cfg.get("early_stopping_patience", 10)
        self._no_improve_count  = 0
        self.global_step        = 0
 
    def _train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        total_loss = 0.0
        t0         = time.time()

        self.optimizer.zero_grad()

        for step, (images, targets) in enumerate(self.train_loader):
            images  = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            with autocast(enabled=self.mixed_precision):
                logits = self.model(images)
                loss   = self.criterion(logits, targets) / self.accum_steps

            self.scaler.scale(loss).backward()

            if (step + 1) % self.accum_steps == 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1

                # Logging
                if self.writer and self.global_step % self.log_interval == 0:
                    current_lr = self.scheduler.get_last_lr()[0]
                    self.writer.add_scalar("train/loss",   loss.item() * self.accum_steps, self.global_step)
                    self.writer.add_scalar("train/lr",     current_lr,                     self.global_step)

            total_loss += loss.item() * self.accum_steps

        elapsed = time.time() - t0
        return {
            "loss":    total_loss / len(self.train_loader),
            "elapsed": elapsed,
        }
 
    @torch.no_grad()
    def _validate(self) -> dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        top1_sum   = 0.0
        top5_sum   = 0.0
        n_batches  = 0

        for images, targets in self.val_loader:
            images  = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            with autocast(enabled=self.mixed_precision):
                logits = self.model(images)
                # Val targets are always hard integer labels
                loss   = self.criterion(logits, targets)

            accs = accuracy(logits, targets, topk=(1, 5))
            total_loss += loss.item()
            top1_sum   += accs["top1"]
            top5_sum   += accs["top5"]
            n_batches  += 1

        return {
            "loss":     total_loss / n_batches,
            "acc_top1": top1_sum   / n_batches,
            "acc_top5": top5_sum   / n_batches,
        }
 
    def train(self) -> str:
        """Run full training. Returns path to the best checkpoint."""
        print(f"\n{'='*60}")
        print(f"  Training ConvNeXt V2-Large on DermNet 23-class")
        print(f"  Device      : {self.device}")
        print(f"  Epochs      : {self.epochs}")
        print(f"  Batch size  : {self.cfg['training']['batch_size']}  "
              f"(effective: {self.cfg['training']['batch_size'] * self.accum_steps})")
        print(f"  Mixed prec. : {self.mixed_precision}")
        print(f"{'='*60}\n")

        for epoch in range(1, self.epochs + 1):
            # ── Train ──────────────────────────────────────────────────
            train_metrics = self._train_epoch(epoch)

            # ── Validate ───────────────────────────────────────────────
            val_metrics   = self._validate()

            # ── Log ────────────────────────────────────────────────────
            if self.writer:
                for k, v in val_metrics.items():
                    self.writer.add_scalar(f"val/{k}", v, epoch)

            print(
                f"[Epoch {epoch:03d}/{self.epochs}]  "
                f"train_loss={train_metrics['loss']:.4f}  "
                f"val_loss={val_metrics['loss']:.4f}  "
                f"val_top1={val_metrics['acc_top1']:.2f}%  "
                f"val_top5={val_metrics['acc_top5']:.2f}%  "
                f"({train_metrics['elapsed']:.1f}s)"
            )

            # ── Checkpoint ─────────────────────────────────────────────
            score = val_metrics["acc_top1"]
            if score > self.ckpt_mgr.best_score:
                self._no_improve_count = 0
                self.ckpt_mgr.save(
                    state = {
                        "epoch":       epoch,
                        "model_state": self.model.state_dict(),
                        "optim_state": self.optimizer.state_dict(),
                        "val_metrics": val_metrics,
                        "cfg":         self.cfg,
                    },
                    epoch = epoch,
                    score = score,
                )
                print(f"  ✓ New best checkpoint  val_top1={score:.2f}%")
            else:
                self._no_improve_count += 1 
        # early stop
            if self._no_improve_count >= self.early_stop_patience:
                print(f"\n  Early stopping triggered after {epoch} epochs.")
                break

        if self.writer:
            self.writer.close()

        print(f"\nTraining complete. Best checkpoint: {self.ckpt_mgr.best_ckpt_path}")
        return self.ckpt_mgr.best_ckpt_path