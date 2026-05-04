import math
import sys
from typing import Iterable, Optional

import torch

from timm.data import Mixup
from timm.utils import accuracy, ModelEma

from .losses import DistillationLoss, FocalLoss
import util.utils as utils


# ==============================================================================
# PHASE 1 — Single-dataset training (DermNet only, original behaviour)
# ==============================================================================

def train_one_epoch(model, criterion, data_loader, optimizer, device, epoch,
                    loss_scaler, max_norm=0, max_mode='agc', model_ema=None,
                    mixup_fn=None, set_training_mode=True):
    """
    Standard single-head training loop.
    Used for Phase 1 (DermNet-only) training.
    data_loader yields (samples, targets).
    """
    model.train(set_training_mode)
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = f'Epoch: [{epoch}]'
    print_freq = 10

    step_losses = []  # per-step loss for logging

    for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if mixup_fn is not None:
            samples, targets = mixup_fn(samples, targets)

        with torch.cuda.amp.autocast():
            outputs = model(samples)
            loss = criterion(outputs, targets)

        loss_value = loss.item()
        step_losses.append(loss_value)

        if not math.isfinite(loss_value):
            print(f"Loss is {loss_value}, stopping training")
            sys.exit(1)

        optimizer.zero_grad()
        is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
        loss_scaler(loss, optimizer, clip_grad=max_norm, clip_mode=max_mode,
                    parameters=model.parameters(), create_graph=is_second_order)
 
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if model_ema is not None:
            model_ema.update(model)

        metric_logger.update(loss=loss_value)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    stats['step_losses'] = step_losses
    return stats


# ==============================================================================
# PHASE 2 — Joint multi-head training (DermNet + HAM10000 simultaneously)
# ==============================================================================

def train_one_epoch_joint(model, data_loader, optimizer, device, epoch,
                           loss_scaler, max_norm=0, max_mode='agc',
                           model_ema=None,
                           derm_weight=0.6, ham_weight=0.4):
    """
    Joint multi-head training loop for MultiHeadEfficientFormer.

    data_loader must yield (samples, targets, domains) — as produced by
    util.dataset.JointDataset.

    domains is a [B] int tensor:
        0  →  DermNet  →  routed through model.head_dermnet
        1  →  HAM10k   →  routed through model.head_ham

    Loss:
        total_loss = derm_weight * loss_dermnet + ham_weight * loss_ham
    Both losses backpropagate through the shared backbone, so the backbone
    learns a unified skin-feature representation.
    """
    model.train()

    criterion = FocalLoss(gamma=2.0)

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr',         utils.SmoothedValue(window_size=1,  fmt='{value:.6f}'))
    metric_logger.add_meter('loss_derm',  utils.SmoothedValue(window_size=20, fmt='{avg:.4f}'))
    metric_logger.add_meter('loss_ham',   utils.SmoothedValue(window_size=20, fmt='{avg:.4f}'))
    metric_logger.add_meter('loss_total', utils.SmoothedValue(window_size=20, fmt='{avg:.4f}'))

    header = f'Joint Epoch [{epoch}]'
    print_freq = 10
    step_losses = []

    for samples, targets, domains in metric_logger.log_every(data_loader, print_freq, header):
        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        domains = domains.to(device, non_blocking=True)   # [B] tensor of 0s and 1s

        derm_mask = (domains == 0)   # boolean mask for DermNet samples in this batch
        ham_mask  = (domains == 1)   # boolean mask for HAM samples in this batch

        total_loss = torch.tensor(0.0, device=device, requires_grad=False)
        loss_d_val = 0.0
        loss_h_val = 0.0

        with torch.cuda.amp.autocast():

            # ---- DermNet sub-batch ------------------------------------------
            if derm_mask.any():
                out_d  = model(samples[derm_mask], domain='dermnet')
                loss_d = criterion(out_d, targets[derm_mask])
                total_loss = total_loss + derm_weight * loss_d
                loss_d_val = loss_d.item()

            # ---- HAM10k sub-batch -------------------------------------------
            if ham_mask.any():
                out_h  = model(samples[ham_mask], domain='ham')
                loss_h = criterion(out_h, targets[ham_mask])
                total_loss = total_loss + ham_weight * loss_h
                loss_h_val = loss_h.item()

        loss_value = total_loss.item()
        step_losses.append(loss_value)

        if not math.isfinite(loss_value):
            print(f"Loss is {loss_value}, stopping training")
            sys.exit(1)

        optimizer.zero_grad()
        is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
        loss_scaler(total_loss, optimizer,
                    clip_grad=max_norm, clip_mode=max_mode,
                    parameters=model.parameters(),
                    create_graph=is_second_order)

        # torch.cuda.synchronize()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if model_ema is not None:
            model_ema.update(model)

        metric_logger.update(
            loss_total=loss_value,
            loss_derm=loss_d_val,
            loss_ham=loss_h_val,
        )
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    stats['step_losses'] = step_losses
    return stats


# ==============================================================================
# Evaluation — works for both single-head and multi-head models
# ==============================================================================

@torch.no_grad()
def evaluate(data_loader, model, device, domain='dermnet'):
    """
    Evaluate a model on a validation loader.

    For MultiHeadEfficientFormer pass domain='dermnet' or domain='ham'.
    For single-head models the domain arg is silently ignored.

    data_loader may yield (images, target) or (images, target, domain_flag);
    the third element is stripped automatically.
    """
    criterion = torch.nn.CrossEntropyLoss()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = f'Test [{domain}]:'

    model.eval()

    is_multihead = hasattr(model, 'head_dermnet')   # duck-type check

    for batch in metric_logger.log_every(data_loader, 10, header):
        # Support both 2-tuple (single dataset) and 3-tuple (JointDataset)
        if len(batch) == 3:
            images, target, _ = batch
        else:
            images, target = batch

        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        with torch.cuda.amp.autocast():
            if is_multihead:
                output = model(images, domain=domain)
            else:
                output = model(images)
                # timm distillation head returns a tuple — take first element
                if not isinstance(output, torch.Tensor):
                    output, _ = output

            loss = criterion(output, target)

        acc1, acc5 = accuracy(output, target, topk=(1, 5))

        batch_size = images.shape[0]
        metric_logger.update(loss=loss.item())
        metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
        metric_logger.meters['acc5'].update(acc5.item(), n=batch_size)

    metric_logger.synchronize_between_processes()
    print(
        f'* Acc@1 {metric_logger.acc1.global_avg:.3f} '
        f'Acc@5 {metric_logger.acc5.global_avg:.3f} '
        f'loss {metric_logger.loss.global_avg:.3f}'
    )

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}