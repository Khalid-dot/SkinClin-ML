import argparse
import datetime
import numpy as np
import time
import torch
import torch.backends.cudnn as cudnn
import json
from pathlib import Path

from timm.data import Mixup
from timm import create_model
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
from timm.scheduler import create_scheduler
from timm.optim import create_optimizer
from timm.utils import NativeScaler, get_state_dict, ModelEma

from util import *
from model import *

from util.dataset import build_dataset
from util.engine import train_one_epoch, train_one_epoch_joint, evaluate
from util.losses import DistillationLoss, FocalLoss
from util.samplers import RASampler

import model.dinov2
import model
import model.efficientformer_v2
import util


# ==============================================================================
# Argument Parser
# ==============================================================================

def get_args_parser():
    parser = argparse.ArgumentParser(
        'EfficientFormer training and evaluation script', add_help=False)

    parser.add_argument('--batch-size', default=128, type=int)
    parser.add_argument('--epochs', default=300, type=int)

    # Model parameters
    parser.add_argument('--model', default='efficientformer_l1', type=str, metavar='MODEL',
                        help='Name of model to train')
    parser.add_argument('--input-size', default=224,
                        type=int, help='images input size')

    parser.add_argument('--model-ema', action='store_true')
    parser.add_argument('--no-model-ema', action='store_false', dest='model_ema')
    parser.set_defaults(model_ema=True)
    parser.add_argument('--model-ema-decay', type=float, default=0.99996, help='')
    parser.add_argument('--model-ema-force-cuda', action='store_true', default=False, help='')

    # Optimizer parameters
    parser.add_argument('--opt', default='adamw', type=str, metavar='OPTIMIZER')
    parser.add_argument('--opt-eps', default=1e-8, type=float, metavar='EPSILON')
    parser.add_argument('--opt-betas', default=None, type=float, nargs='+', metavar='BETA')
    parser.add_argument('--clip-grad', type=float, default=0.01, metavar='NORM')
    parser.add_argument('--clip-mode', type=str, default='agc')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M')
    parser.add_argument('--weight-decay', type=float, default=0.025)

    # Learning rate schedule parameters
    parser.add_argument('--sched', default='cosine', type=str, metavar='SCHEDULER')
    parser.add_argument('--lr', type=float, default=1e-3, metavar='LR')
    parser.add_argument('--lr-noise', type=float, nargs='+', default=None, metavar='pct, pct')
    parser.add_argument('--lr-noise-pct', type=float, default=0.67, metavar='PERCENT')
    parser.add_argument('--lr-noise-std', type=float, default=1.0, metavar='STDDEV')
    parser.add_argument('--warmup-lr', type=float, default=1e-5, metavar='LR')
    parser.add_argument('--min-lr', type=float, default=1e-5, metavar='LR')
    parser.add_argument('--decay-epochs', type=float, default=30, metavar='N')
    parser.add_argument('--warmup-epochs', type=int, default=5, metavar='N')
    parser.add_argument('--cooldown-epochs', type=int, default=10, metavar='N')
    parser.add_argument('--patience-epochs', type=int, default=10, metavar='N')
    parser.add_argument('--decay-rate', '--dr', type=float, default=0.1, metavar='RATE')

    # Augmentation parameters
    parser.add_argument('--color-jitter', type=float, default=0.4, metavar='PCT')
    parser.add_argument('--aa', type=str, default='rand-m9-mstd0.5-inc1', metavar='NAME')
    parser.add_argument('--smoothing', type=float, default=0.1)
    parser.add_argument('--train-interpolation', type=str, default='bicubic')

    parser.add_argument('--repeated-aug', action='store_true')
    parser.add_argument('--no-repeated-aug', action='store_false', dest='repeated_aug')
    parser.set_defaults(repeated_aug=True)

    # Random Erase params
    parser.add_argument('--reprob', type=float, default=0.25, metavar='PCT')
    parser.add_argument('--remode', type=str, default='pixel')
    parser.add_argument('--recount', type=int, default=1)
    parser.add_argument('--resplit', action='store_true', default=False)

    # Mixup params
    parser.add_argument('--mixup', type=float, default=0.8)
    parser.add_argument('--cutmix', type=float, default=1.0)
    parser.add_argument('--cutmix-minmax', type=float, nargs='+', default=None)
    parser.add_argument('--mixup-prob', type=float, default=1.0)
    parser.add_argument('--mixup-switch-prob', type=float, default=0.5)
    parser.add_argument('--mixup-mode', type=str, default='batch')

    # Distillation parameters
    parser.add_argument('--teacher-model', default='regnety_160', type=str, metavar='MODEL')
    parser.add_argument('--teacher-path', type=str,
                        default='https://dl.fbaipublicfiles.com/deit/regnety_160-a5fe301d.pth')
    parser.add_argument('--distillation-type', default='hard',
                        choices=['none', 'soft', 'hard'], type=str)
    parser.add_argument('--distillation-alpha', default=0.5, type=float)
    parser.add_argument('--distillation-tau', default=1.0, type=float)

    # Finetuning params
    parser.add_argument('--finetune', default='',
                        help='Path to Phase 1 checkpoint for Phase 2 joint training, '
                             'or any checkpoint to resume single-dataset finetuning')

    # ---- Dataset parameters --------------------------------------------------
    parser.add_argument('--data-path', default='./data', type=str,
                        help='Dataset root (used for single-dataset modes: DERMNET, HAM10000, PAD)')
    parser.add_argument('--data-set', default='DERMNET',
                        choices=['PAD', 'DERMNET', 'HAM10000', 'JOINT'],
                        type=str, help='Dataset selection')

    # JOINT-mode specific paths (ignored for single-dataset modes)
    parser.add_argument('--dermnet-path', default='', type=str,
                        help='[JOINT mode] Path to the cleaned DermNet dataset root')
    parser.add_argument('--ham-path', default='', type=str,
                        help='[JOINT mode] Path to the HAM10000 dataset root')

    # JOINT-mode loss weighting
    parser.add_argument('--derm-weight', type=float, default=0.6,
                        help='[JOINT mode] Loss weight for the DermNet head (default 0.6). '
                             'HAM weight = 1 - derm_weight.')

    parser.add_argument('--inat-category', default='name',
                        choices=['kingdom', 'phylum', 'class', 'order',
                                 'supercategory', 'family', 'genus', 'name'],
                        type=str)

    parser.add_argument('--output_dir', default='',
                        help='Path where to save checkpoints; empty = no saving')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='', help='Resume from checkpoint')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N')
    parser.add_argument('--eval', action='store_true', help='Evaluation only')
    parser.add_argument('--dist-eval', action='store_true', default=True)
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--pin-mem', action='store_true')
    parser.add_argument('--no-pin-mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)
    parser.add_argument('--sync-bn', action='store_true')
    parser.set_defaults(sync_bn=True)

    # Distributed training parameters
    parser.add_argument('--world_size', default=1, type=int)
    parser.add_argument('--dist_url', default='env://')

    return parser


# ==============================================================================
# Top-K Checkpoint Manager
# ==============================================================================

import util.utils as utils
import heapq
import os


class TopKCheckpointManager:
    """Keeps at most `k` checkpoint files on disk, always the best by acc1."""

    def __init__(self, output_dir: Path, k: int = 10):
        self.output_dir = output_dir
        self.k = k
        self._heap: list = []   # min-heap of (-acc1, epoch, filepath)

    def update(self, acc1: float, epoch: int, state: dict) -> None:
        ckpt_path = self.output_dir / f"checkpoint_epoch{epoch:04d}_acc{acc1:.4f}.pth"

        if len(self._heap) < self.k:
            utils.save_on_master(state, ckpt_path)
            heapq.heappush(self._heap, (-acc1, epoch, str(ckpt_path)))
        else:
            worst_neg_acc, worst_epoch, worst_path = self._heap[0]
            if acc1 > -worst_neg_acc:
                utils.save_on_master(state, ckpt_path)
                heapq.heapreplace(self._heap, (-acc1, epoch, str(ckpt_path)))
                if utils.is_main_process() and os.path.exists(worst_path):
                    os.remove(worst_path)
                    print(f"[TopK] Evicted checkpoint: {worst_path}")

        print(
            f"[TopK] Top-{self.k} checkpoints: "
            + ", ".join(
                f"epoch={ep} acc={-neg_acc:.4f}"
                for neg_acc, ep, _ in sorted(self._heap)
            )
        )


# ==============================================================================
# Helper: build data loaders for JOINT mode
# ==============================================================================

def _build_joint_loaders(args, num_tasks, global_rank):
    """
    Builds separate DermNet and HAM10k datasets, wraps them in a JointDataset,
    and returns (train_loader, val_loader_derm, val_loader_ham).

    The joint train loader yields (image, label, domain_flag).
    The two val loaders yield (image, label) — standard ImageFolder format.
    """
    from util.dataset import build_dataset, JointDataset
    from torchvision import datasets
    from util.dataset import build_transform

    # ---- Training datasets ---------------------------------------------------
    # Temporarily swap data-path so build_dataset can still be used for HAM
    _orig_path     = args.data_path
    _orig_dataset  = args.data_set

    # DermNet train
    args.data_path = args.dermnet_path
    args.data_set  = 'DERMNET'
    derm_train, num_classes_derm = build_dataset(is_train=True, args=args)

    # HAM10k train
    args.data_path = args.ham_path
    args.data_set  = 'HAM10000'
    ham_train, num_classes_ham = build_dataset(is_train=True, args=args)

    # ---- Validation datasets -------------------------------------------------
    args.data_path = args.dermnet_path
    args.data_set  = 'DERMNET'
    derm_val, _ = build_dataset(is_train=False, args=args)

    args.data_path = args.ham_path
    args.data_set  = 'HAM10000'
    ham_val, _  = build_dataset(is_train=False, args=args)

    # Restore args
    args.data_path = _orig_path
    args.data_set  = _orig_dataset

    # Store class counts on args for model construction
    args.num_classes_dermnet = num_classes_derm
    args.num_classes_ham     = num_classes_ham

    print(f"[JOINT] DermNet classes: {num_classes_derm} | HAM10k classes: {num_classes_ham}")
    print(f"[JOINT] DermNet train: {len(derm_train)} | HAM train: {len(ham_train)}")
    print(f"[JOINT] DermNet val:   {len(derm_val)}   | HAM val:   {len(ham_val)}")

    joint_train = JointDataset(derm_train, ham_train)

    # ---- Samplers ------------------------------------------------------------
    if args.repeated_aug:
        sampler_train = RASampler(joint_train, num_replicas=num_tasks,
                                  rank=global_rank, shuffle=True)
    else:
        sampler_train = torch.utils.data.DistributedSampler(
            joint_train, num_replicas=num_tasks, rank=global_rank, shuffle=True)

    if args.dist_eval:
        sampler_val_derm = torch.utils.data.DistributedSampler(
            derm_val, num_replicas=num_tasks, rank=global_rank, shuffle=False)
        sampler_val_ham = torch.utils.data.DistributedSampler(
            ham_val, num_replicas=num_tasks, rank=global_rank, shuffle=False)
    else:
        sampler_val_derm = torch.utils.data.SequentialSampler(derm_val)
        sampler_val_ham  = torch.utils.data.SequentialSampler(ham_val)

    # ---- DataLoaders ---------------------------------------------------------
    loader_train = torch.utils.data.DataLoader(
        joint_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )
    loader_val_derm = torch.utils.data.DataLoader(
        derm_val, sampler=sampler_val_derm,
        batch_size=int(1.5 * args.batch_size),
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False,
    )
    loader_val_ham = torch.utils.data.DataLoader(
        ham_val, sampler=sampler_val_ham,
        batch_size=int(1.5 * args.batch_size),
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False,
    )

    return loader_train, loader_val_derm, loader_val_ham


# ==============================================================================
# Main
# ==============================================================================

def main(args):
    utils.init_distributed_mode(args)
    print(args)

    if args.distillation_type != 'none' and args.finetune and not args.eval:
        raise NotImplementedError("Finetuning with distillation not yet supported")

    device = torch.device(args.device)

    # Reproducibility
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    num_tasks    = utils.get_world_size()
    global_rank  = utils.get_rank()

    # ==========================================================================
    # BRANCH A — JOINT training (Phase 2)
    # ==========================================================================
    if args.data_set == 'JOINT':

        # Validate required paths
        if not args.dermnet_path or not args.ham_path:
            raise ValueError(
                "--dermnet-path and --ham-path are required for --data-set JOINT")

        # Build all data loaders
        (data_loader_train,
         data_loader_val_derm,
         data_loader_val_ham) = _build_joint_loaders(args, num_tasks, global_rank)

        # Build multi-head model
        from model.multihead import MultiHeadEfficientFormer

        print(f"[JOINT] Creating MultiHeadEfficientFormer: {args.model}")
        model = MultiHeadEfficientFormer(
            backbone_name=args.model,
            num_classes_dermnet=args.num_classes_dermnet,
            num_classes_ham=args.num_classes_ham,
            pretrained=False,
        )

        # Load Phase 1 backbone weights if a checkpoint path is given
        if args.finetune:
            print(f"[JOINT] Loading Phase 1 backbone weights from: {args.finetune}")
            ckpt = torch.load(args.finetune, map_location='cpu', weights_only=False)
            # The Phase 1 model stored its weights under 'model' key
            phase1_state = ckpt.get('model', ckpt)

            # Keep only weights whose names match the backbone (strip the
            # 'backbone.' prefix that MultiHeadEfficientFormer adds)
            head_keys = {'head.weight', 'head.bias',
                         'head_dist.weight', 'head_dist.bias'}
            backbone_state = {}
            for k, v in phase1_state.items():
                if k in head_keys:
                    continue                        # skip old classification head
                # Phase 1 keys have NO 'backbone.' prefix; our backbone submodule
                # expects them without prefix, so we load directly into backbone
                backbone_state[k] = v

            missing, unexpected = model.backbone.load_state_dict(
                backbone_state, strict=False)
            print(f"[JOINT] Backbone load — missing: {len(missing)}, "
                  f"unexpected: {len(unexpected)}")
            if missing:
                print(f"  Missing keys (first 10): {missing[:10]}")

        # For compatibility with shared code paths below
        args.nb_classes = args.num_classes_dermnet
        # No Mixup for joint training (domain-split complicates soft labels)
        mixup_fn = None

    # ==========================================================================
    # BRANCH B — Single-dataset training / evaluation (Phase 1 or eval)
    # ==========================================================================
    else:
        dataset_train, args.nb_classes = build_dataset(is_train=True,  args=args)
        dataset_val,   _               = build_dataset(is_train=False, args=args)

        if args.repeated_aug:
            sampler_train = RASampler(
                dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True)
        else:
            sampler_train = torch.utils.data.DistributedSampler(
                dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True)

        if args.dist_eval:
            if len(dataset_val) % num_tasks != 0:
                print('Warning: Enabling distributed evaluation with an eval dataset not '
                      'divisible by process number. Slight validation result alteration may occur.')
            sampler_val = torch.utils.data.DistributedSampler(
                dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=False)
        else:
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)

        data_loader_train = torch.utils.data.DataLoader(
            dataset_train, sampler=sampler_train,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=True,
        )
        data_loader_val = torch.utils.data.DataLoader(
            dataset_val, sampler=sampler_val,
            batch_size=int(1.5 * args.batch_size),
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=False,
        )

        # Mixup (only meaningful for single-dataset training)
        mixup_fn = None
        mixup_active = args.mixup > 0 or args.cutmix > 0. or args.cutmix_minmax is not None
        if mixup_active:
            mixup_fn = Mixup(
                mixup_alpha=args.mixup, cutmix_alpha=args.cutmix,
                cutmix_minmax=args.cutmix_minmax,
                prob=args.mixup_prob, switch_prob=args.mixup_switch_prob,
                mode=args.mixup_mode,
                label_smoothing=args.smoothing, num_classes=args.nb_classes)

        print(f"Creating model: {args.model}")
        model = create_model(
            args.model,
            num_classes=args.nb_classes,
            distillation=(args.distillation_type != 'none'),
            pretrained=args.eval,
            fuse=args.eval,
        )

        if args.finetune:
            if args.finetune.startswith('https'):
                checkpoint = torch.hub.load_state_dict_from_url(
                    args.finetune, map_location=args.device, check_hash=True)
            else:
                checkpoint = torch.load(args.finetune, map_location=args.device,
                                        weights_only=False)

            checkpoint_model = checkpoint['model']
            state_dict = model.state_dict()
            for k in ['head.weight', 'head.bias',
                      'head_dist.weight', 'head_dist.bias']:
                if k in checkpoint_model and \
                        checkpoint_model[k].shape != state_dict[k].shape:
                    print(f"Removing key {k} from pretrained checkpoint")
                    del checkpoint_model[k]
            model.load_state_dict(checkpoint_model, strict=False)

    # ==========================================================================
    # Shared setup: EMA, SyncBN, DDP, optimizer, scheduler, loss
    # ==========================================================================

    model.to(device)

    model_ema = None
    if args.model_ema:
        model_ema = ModelEma(
            model,
            decay=args.model_ema_decay,
            device='cuda' if args.model_ema_force_cuda else '',
            resume='')

    if args.sync_bn:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)

    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=False)
        model_without_ddp = model.module

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('Number of params:', n_parameters)

    optimizer    = create_optimizer(args, model_without_ddp)
    loss_scaler  = NativeScaler()
    lr_scheduler, _ = create_scheduler(args, optimizer)

    # Loss function
    print("Using Focal Loss (gamma=2.0) for class imbalance.")
    criterion = FocalLoss(gamma=2.0)

    # Distillation (single-dataset only)
    teacher_model = None
    if args.data_set != 'JOINT' and args.distillation_type != 'none':
        assert args.teacher_path, 'Need to specify --teacher-path when using distillation'
        print(f"Creating teacher model: {args.teacher_model}")
        teacher_model = create_model(
            args.teacher_model,
            pretrained=False,
            num_classes=args.nb_classes,
            global_pool='avg',
        )
        if args.teacher_path.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(
                args.teacher_path, map_location=args.device, check_hash=True)
        else:
            checkpoint = torch.load(args.teacher_path, map_location=args.device)
        teacher_model.load_state_dict(checkpoint['model'])
        teacher_model.to(device)
        teacher_model.eval()

        criterion = DistillationLoss(
            criterion, teacher_model, args.distillation_type,
            args.distillation_alpha, args.distillation_tau)

    output_dir = Path(args.output_dir)

    # Resume from checkpoint
    if args.resume:
        if args.resume.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(
                args.resume, map_location=args.device, check_hash=True)
        else:
            checkpoint = torch.load(args.resume, map_location=args.device, weights_only=False)
        model_without_ddp.load_state_dict(checkpoint['model'], strict=True)
        if not args.eval and 'optimizer' in checkpoint and \
                'lr_scheduler' in checkpoint and 'epoch' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            args.start_epoch = checkpoint['epoch'] + 1
            if args.model_ema:
                utils._load_checkpoint_for_ema(model_ema, checkpoint['model_ema'])
            if 'scaler' in checkpoint:
                loss_scaler.load_state_dict(checkpoint['scaler'])

    # ------------------------------------------------------------------
    # Eval-only mode
    # ------------------------------------------------------------------
    if args.eval:
        if args.data_set == 'JOINT':
            # Evaluate both heads
            stats_derm = evaluate(data_loader_val_derm, model, device, domain='dermnet')
            stats_ham  = evaluate(data_loader_val_ham,  model, device, domain='ham')
            print(f"DermNet Acc@1: {stats_derm['acc1']:.1f}% | "
                  f"HAM Acc@1: {stats_ham['acc1']:.1f}%")
        else:
            test_stats = evaluate(data_loader_val, model, device)
            print(f"Accuracy of the network on the {len(dataset_val)} test images: "
                  f"{test_stats['acc1']:.1f}%")
        return

    # ------------------------------------------------------------------
    # Top-K checkpoint manager
    # ------------------------------------------------------------------
    topk_manager = TopKCheckpointManager(output_dir, k=10) if args.output_dir else None

    print(f"Start training for {args.epochs} epochs")
    start_time   = time.time()
    max_accuracy = 0.0   # tracks primary metric (DermNet acc for JOINT, acc for single)

    # ==========================================================================
    # Training loop
    # ==========================================================================
    for epoch in range(args.start_epoch, args.epochs):

        # Set epoch on sampler for proper shuffling in distributed mode
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)

        # ------------------------------------------------------------------
        # Forward pass — branch on training mode
        # ------------------------------------------------------------------
        if args.data_set == 'JOINT':
            train_stats = train_one_epoch_joint(
                model=model,
                data_loader=data_loader_train,
                optimizer=optimizer,
                device=device,
                epoch=epoch,
                loss_scaler=loss_scaler,
                max_norm=args.clip_grad,
                max_mode=args.clip_mode,
                model_ema=model_ema,
                derm_weight=args.derm_weight,
                ham_weight=1.0 - args.derm_weight,
            )
        else:
            train_stats = train_one_epoch(
                model=model,
                criterion=criterion,
                data_loader=data_loader_train,
                optimizer=optimizer,
                device=device,
                epoch=epoch,
                loss_scaler=loss_scaler,
                max_norm=args.clip_grad,
                max_mode=args.clip_mode,
                model_ema=model_ema,
                mixup_fn=mixup_fn,
                set_training_mode=args.finetune == '',
            )

        lr_scheduler.step(epoch)

        # ------------------------------------------------------------------
        # Validation — every 4 epochs
        # ------------------------------------------------------------------
        test_stats = {}
        if epoch % 4 == 3:

            if args.data_set == 'JOINT':
                # Evaluate both heads independently
                stats_derm = evaluate(data_loader_val_derm, model, device, domain='dermnet')
                stats_ham  = evaluate(data_loader_val_ham,  model, device, domain='ham')

                print(
                    f"[Epoch {epoch}] "
                    f"DermNet Acc@1: {stats_derm['acc1']:.1f}%  |  "
                    f"HAM Acc@1: {stats_ham['acc1']:.1f}%"
                )

                # Primary metric = DermNet accuracy (thesis focus)
                primary_acc = stats_derm['acc1']
                test_stats  = {
                    'acc1':         primary_acc,
                    'acc1_derm':    stats_derm['acc1'],
                    'acc1_ham':     stats_ham['acc1'],
                    'acc5_derm':    stats_derm.get('acc5', 0.0),
                    'acc5_ham':     stats_ham.get('acc5', 0.0),
                    'loss_derm':    stats_derm.get('loss', 0.0),
                    'loss_ham':     stats_ham.get('loss', 0.0),
                }

            else:
                test_stats  = evaluate(data_loader_val, model, device)
                primary_acc = test_stats['acc1']
                print(
                    f"Accuracy of the network on the {len(dataset_val)} test images: "
                    f"{primary_acc:.1f}%"
                )

            max_accuracy = max(max_accuracy, primary_acc)
            print(f'Max accuracy: {max_accuracy:.2f}%')

            # Save top-10 checkpoints keyed by primary accuracy
            if args.output_dir:
                ckpt_state = {
                    'model':        model_without_ddp.state_dict(),
                    'optimizer':    optimizer.state_dict(),
                    'lr_scheduler': lr_scheduler.state_dict(),
                    'epoch':        epoch,
                    'model_ema':    get_state_dict(model_ema),
                    'scaler':       loss_scaler.state_dict(),
                    'args':         args,
                    'acc1':         primary_acc,
                }
                # For JOINT mode, also store per-head accuracies in the checkpoint
                if args.data_set == 'JOINT':
                    ckpt_state['acc1_derm'] = stats_derm['acc1']
                    ckpt_state['acc1_ham']  = stats_ham['acc1']

                topk_manager.update(primary_acc, epoch, ckpt_state)

        # ------------------------------------------------------------------
        # Logging
        # ------------------------------------------------------------------
        step_losses = train_stats.pop('step_losses', [])

        log_stats = {
            **{f'train_{k}': v for k, v in train_stats.items()},
            **{f'test_{k}':  v for k, v in test_stats.items()},
            'epoch':              epoch,
            'n_parameters':       n_parameters,
            'train_step_losses':  step_losses,
        }

        if args.output_dir and utils.is_main_process():
            with (output_dir / "log.txt").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time     = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


# ==============================================================================
# Entry point
# ==============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        'EfficientFormer training and evaluation script',
        parents=[get_args_parser()])
    args = parser.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)