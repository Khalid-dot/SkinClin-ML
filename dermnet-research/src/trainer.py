from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast   # torch.cuda.amp deprecated in PyTorch ≥ 2.4
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.utils.losses import build_loss, SupConLoss, CombinedLoss
from src.data_loader import CONFUSED_CLASS_INDICES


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
    def __init__(
        self,
        save_dir: str,
        top_k: int = 3,
        metric_mode: str = "max",
        periodic_every: int = 5,
    ) -> None:
        self.save_dir       = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.top_k          = top_k
        self.mode           = metric_mode
        self.periodic_every = periodic_every          # save every N epochs unconditionally
        self.best_scores: list[tuple[float, str]] = []

    def save(self, state: dict, epoch: int, score: float) -> None:
        """Save when val metric improves. Keeps top-k, removes the rest."""
        ckpt_path = self.save_dir / f"epoch{epoch:03d}_score{score:.4f}.pt"
        torch.save(state, ckpt_path)

        self.best_scores.append((score, str(ckpt_path)))
        self.best_scores.sort(key=lambda x: x[0], reverse=(self.mode == "max"))

        # Prune — never delete best.pt (written separately) or periodic checkpoints
        while len(self.best_scores) > self.top_k:
            _, old_path = self.best_scores.pop()
            if os.path.exists(old_path):
                os.remove(old_path)

    def save_best(self, state: dict) -> str:
        """Overwrite best.pt whenever val metric improves."""
        best_path = self.save_dir / "best.pt"
        torch.save(state, best_path)
        return str(best_path)

    def save_periodic(self, state: dict, epoch: int) -> Optional[str]:
        """Save every `periodic_every` epochs regardless of metric."""
        if self.periodic_every <= 0 or epoch % self.periodic_every != 0:
            return None
        path = self.save_dir / f"periodic_epoch{epoch:03d}.pt"
        torch.save(state, path)
        return str(path)

    @property
    def best_score(self) -> float:
        if not self.best_scores:
            return float("-inf") if self.mode == "max" else float("inf")
        return self.best_scores[0][0]

    @property
    def best_ckpt_path(self) -> Optional[str]:
        return str(self.save_dir / "best.pt") if (self.save_dir / "best.pt").exists() else None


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

        self.criterion = build_loss(cfg, self.device)

        # Supervised Contrastive loss — applied only on hard-label batches (pass-through from collate)
        # and only for samples belonging to CONFUSED_CLASS_INDICES to sharpen those decision boundaries.
        self.supcon_weight = float(training_cfg.get("supcon_weight", 0.0))
        if self.supcon_weight > 0:
            supcon_temp = float(training_cfg.get("supcon_temperature", 0.15))
            self.supcon_criterion = SupConLoss(temperature=supcon_temp).to(self.device)
            print(f"[Trainer] SupConLoss enabled  weight={self.supcon_weight}  τ={supcon_temp}")
        else:
            self.supcon_criterion = None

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
 
        self.scaler = GradScaler("cuda", enabled=self.mixed_precision)
 
        ckpt_cfg   = training_cfg
        self.ckpt_mgr = CheckpointManager(
            save_dir       = ckpt_cfg.get("save_dir", "./checkpoints/convnextv2_large"),
            top_k          = ckpt_cfg.get("save_top_k", 3),
            periodic_every = ckpt_cfg.get("save_every_n_epochs", 5),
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
        total_loss    = 0.0
        total_focal   = 0.0
        total_lsce    = 0.0
        total_supcon  = 0.0   # raw SupCon (before weight)
        t0            = time.time()

        # Detect whether the criterion exposes focal/ls-ce components
        _is_combined = isinstance(self.criterion, CombinedLoss)

        self.optimizer.zero_grad()

        n_batches = len(self.train_loader)
        pbar = tqdm(
            self.train_loader,
            desc          = f"Epoch {epoch:03d} [train]",
            total         = n_batches,
            unit          = "batch",
            dynamic_ncols = True,
            leave         = False,
        )

        for step, (images, targets) in enumerate(pbar):
            images  = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            with autocast("cuda", enabled=self.mixed_precision):
                # Single backbone pass — features reused for both head and SupCon.
                features = self.model.forward_features(images)   # (B, 1536)
                logits   = self.model.head(features)             # (B, 23)

                # Classification loss — expose focal/ls-ce split when using CombinedLoss
                if _is_combined:
                    cls_loss, focal_val, lsce_val = self.criterion(logits, targets, return_components=True)
                else:
                    cls_loss  = self.criterion(logits, targets)
                    focal_val = cls_loss
                    lsce_val  = cls_loss

                # SupCon: only on hard-label batches and only for confused classes
                raw_supcon     = torch.tensor(0.0, device=self.device)
                supcon_contrib = torch.tensor(0.0, device=self.device)
                if self.supcon_criterion is not None and targets.dim() == 1:
                    confused_mask = torch.tensor(
                        [int(lbl.item()) in CONFUSED_CLASS_INDICES for lbl in targets],
                        device=self.device, dtype=torch.bool,
                    )
                    if confused_mask.sum() >= 2:
                        normed         = F.normalize(features[confused_mask].detach(), dim=-1)
                        raw_supcon     = self.supcon_criterion(normed, targets[confused_mask])
                        supcon_contrib = self.supcon_weight * raw_supcon

                loss = (cls_loss + supcon_contrib) / self.accum_steps

            self.scaler.scale(loss).backward()

            if (step + 1) % self.accum_steps == 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1

                if self.writer and self.global_step % self.log_interval == 0:
                    current_lr = self.scheduler.get_last_lr()[0]
                    self.writer.add_scalar("train/loss",        loss.item() * self.accum_steps, self.global_step)
                    self.writer.add_scalar("train/focal",       focal_val.item(),               self.global_step)
                    self.writer.add_scalar("train/lsce",        lsce_val.item(),                self.global_step)
                    self.writer.add_scalar("train/supcon_raw",  raw_supcon.item(),              self.global_step)
                    self.writer.add_scalar("train/supcon_wtd",  supcon_contrib.item(),          self.global_step)
                    self.writer.add_scalar("train/lr",          current_lr,                     self.global_step)

            batch_loss    = loss.item() * self.accum_steps
            total_loss   += batch_loss
            total_focal  += focal_val.item()
            total_lsce   += lsce_val.item()
            total_supcon += raw_supcon.item()

            pbar.set_postfix(
                loss   = f"{batch_loss:.3f}",
                focal  = f"{focal_val.item():.3f}",
                lsce   = f"{lsce_val.item():.3f}",
                supcon = f"{raw_supcon.item():.3f}",
                wtd_sc = f"{supcon_contrib.item():.3f}",
                lr     = f"{self.scheduler.get_last_lr()[0]:.2e}",
            )

        pbar.close()
        elapsed = time.time() - t0
        return {
            "loss":        total_loss   / n_batches,
            "focal":       total_focal  / n_batches,
            "lsce":        total_lsce   / n_batches,
            "supcon_raw":  total_supcon / n_batches,
            "elapsed":     elapsed,
        }
 
    @torch.no_grad()
    def _validate(self) -> dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        top1_sum   = 0.0
        top5_sum   = 0.0
        n_batches  = 0

        pbar = tqdm(
            self.val_loader,
            desc          = "           [val]  ",
            unit          = "batch",
            dynamic_ncols = True,
            leave         = False,
        )

        for images, targets in pbar:
            images  = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            with autocast("cuda", enabled=self.mixed_precision):
                logits = self.model(images)
                loss   = self.criterion(logits, targets)

            accs = accuracy(logits, targets, topk=(1, 5))
            total_loss += loss.item()
            top1_sum   += accs["top1"]
            top5_sum   += accs["top5"]
            n_batches  += 1

            pbar.set_postfix(
                loss = f"{loss.item():.4f}",
                top1 = f"{accs['top1']:.2f}%",
            )

        pbar.close()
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
                f"loss={train_metrics['loss']:.4f}  "
                f"focal={train_metrics['focal']:.4f}  "
                f"lsce={train_metrics['lsce']:.4f}  "
                f"supcon={train_metrics['supcon_raw']:.4f}  "
                f"| val={val_metrics['loss']:.4f}  "
                f"top1={val_metrics['acc_top1']:.2f}%  "
                f"top5={val_metrics['acc_top5']:.2f}%  "
                f"({train_metrics['elapsed']:.0f}s)"
            )

            # ── Checkpoint ─────────────────────────────────────────────
            score = val_metrics["acc_top1"]
            state = {
                "epoch":       epoch,
                "model_state": self.model.state_dict(),
                "optim_state": self.optimizer.state_dict(),
                "val_metrics": val_metrics,
                "cfg":         self.cfg,
            }

            if score > self.ckpt_mgr.best_score:
                self._no_improve_count = 0
                self.ckpt_mgr.save(state, epoch=epoch, score=score)
                self.ckpt_mgr.save_best(state)
                print(f"  ✓ New best  val_top1={score:.2f}%  → best.pt + top-k saved")
            else:
                self._no_improve_count += 1

            periodic_path = self.ckpt_mgr.save_periodic(state, epoch=epoch)
            if periodic_path:
                print(f"  ↓ Periodic checkpoint  epoch={epoch}  → {Path(periodic_path).name}")
        # early stop
            if self._no_improve_count >= self.early_stop_patience:
                print(f"\n  Early stopping triggered after {epoch} epochs.")
                break

        if self.writer:
            self.writer.close()

        print(f"\nTraining complete. Best checkpoint: {self.ckpt_mgr.best_ckpt_path}")
        return self.ckpt_mgr.best_ckpt_path