"""Training entrypoint for street safety regression models.

Tiny-data fine-tune recipe:
- Permanent backbone freeze (default): pretrained features stay locked, only the
  light head/FPN modules are trained — keeps trainable params <5M for ~358 samples.
- MixUp regularization: mixes images and targets to fight memorization.
- EMA shadow weights: predictions averaged across the last ~hundred steps,
  much stabler than raw weights for checkpoint selection.
- Linear LR warmup → cosine decay.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from street_safety.config import ExperimentConfig
from street_safety.data.dataset import SafetyDataset
from street_safety.models.efficientnet import build_model as build_efficientnet
from street_safety.models.fpn_multiscale import build_model as build_fpn
from street_safety.models.swin import build_model as build_swin


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train street safety model")
    parser.add_argument("--arch", choices=["efficientnet", "swin", "fpn"], required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--labels-csv", default="data/labels_safety.csv")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use ImageNet-pretrained backbones (default: True). 358 train images can't train from scratch.",
    )
    parser.add_argument(
        "--freeze-backbone",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep backbone permanently frozen (default: True). Fine-tuning a 25M-param backbone on 358 samples overfits hard.",
    )
    parser.add_argument("--mixup-alpha", type=float, default=0.2,
                        help="MixUp Beta(alpha,alpha). 0 disables. 0.2 is a good regression default.")
    parser.add_argument("--ema-decay", type=float, default=0.99,
                        help="EMA decay for shadow weights (default 0.99 — half-life ~3 epochs at 22 steps/epoch). Set 0 to disable.")
    parser.add_argument("--head-lr", type=float, default=3e-4, help="LR for head/FPN/Swin/EffNet head modules.")
    parser.add_argument("--backbone-lr", type=float, default=1e-5,
                        help="LR for backbone params (only used when --no-freeze-backbone).")
    parser.add_argument("--warmup-epochs", type=int, default=2, help="Linear LR warmup epochs.")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for reproducibility")
    parser.add_argument("--weight-decay", type=float, default=None,
                        help="AdamW weight decay (default: 0.05 for swin, 0.02 for efficientnet/fpn).")
    parser.add_argument(
        "--checkpoint-metric",
        choices=["val_loss", "val_r2", "val_pr2", "val_pairacc"],
        default="val_pairacc",
        help="Save best.pt on this metric (val_pairacc directly optimises the eval objective; default).",
    )
    parser.add_argument("--pair-loss-weight", type=float, default=0.5,
                        help="Weight λ for pairwise ranking loss term (regression loss is the (1-λ) factor "
                             "with λ=0 disabling pairwise loss entirely).")
    parser.add_argument("--pair-margin-train", type=float, default=0.05,
                        help="Min |y_i - y_j| for a training pair to contribute to ranking loss.")
    parser.add_argument("--pair-loss-margin", type=float, default=0.05,
                        help="Margin for the soft-ranking loss (smaller = stricter ordering).")
    parser.add_argument("--pair-margin-val", type=float, default=0.10,
                        help="Margin used for VAL pairwise accuracy logging / checkpointing (eval-time uses 0.10).")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_weight_decay(arch: str, override: float | None) -> float:
    if override is not None:
        return override
    return 0.05 if arch == "swin" else 0.02


def get_target_size(arch: str) -> int:
    return 380 if arch == "efficientnet" else 224


def build_model(arch: str, pretrained: bool, prior: float = 0.5) -> nn.Module:
    if arch == "efficientnet":
        return build_efficientnet(pretrained=pretrained, prior=prior)
    if arch == "swin":
        return build_swin(pretrained=pretrained, prior=prior)
    return build_fpn(pretrained=pretrained, prior=prior)


_FPN_BACKBONE_PREFIXES = frozenset({"stem", "layer1", "layer2", "layer3", "layer4"})


def freeze_backbone(model: nn.Module, arch: str) -> None:
    """Lock pretrained backbone params; only head/FPN modules update."""

    if arch == "efficientnet":
        for p in model.backbone.parameters():
            p.requires_grad = False
    elif arch == "swin":
        for p in model.backbone.parameters():
            p.requires_grad = False
    elif arch == "fpn":
        for name in ("stem", "layer1", "layer2", "layer3", "layer4"):
            module = getattr(model, name, None)
            if module is None:
                continue
            for p in module.parameters():
                p.requires_grad = False


def split_param_groups(model: nn.Module, arch: str) -> Tuple[list, list]:
    """Return (backbone_params, head_params)."""

    if arch == "fpn":
        backbone, head = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            top = name.split(".", 1)[0]
            (backbone if top in _FPN_BACKBONE_PREFIXES else head).append(p)
        return backbone, head

    backbone = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    head = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    return backbone, head


def create_optimizer(model: nn.Module, arch: str, head_lr: float, backbone_lr: float, weight_decay: float) -> AdamW:
    backbone_params, head_params = split_param_groups(model, arch)
    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": backbone_lr})
    if head_params:
        groups.append({"params": head_params, "lr": head_lr})
    if not groups:
        raise RuntimeError("No trainable parameters found.")
    return AdamW(groups, weight_decay=weight_decay)


def make_lr_lambda(warmup_epochs: int, total_epochs: int):
    """Linear warmup followed by cosine decay to 0.05 of peak."""

    warmup_epochs = max(1, warmup_epochs)

    def lr_lambda(current_epoch: int) -> float:
        if current_epoch < warmup_epochs:
            return float(current_epoch + 1) / warmup_epochs
        progress = (current_epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return 0.05 + 0.95 * cosine

    return lr_lambda


class EMA:
    """Exponential moving average of model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model.state_dict())
        for k, v in self.shadow.items():
            self.shadow[k] = v.detach().clone()

    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in msd.items():
            shadow = self.shadow[k]
            if v.dtype.is_floating_point:
                shadow.mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[k] = v.detach().clone()

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in self.shadow.items()}


def make_dataloaders(args: argparse.Namespace, target_size: int, pin_memory: bool) -> Dict[str, DataLoader]:
    common = dict(
        csv_path=args.labels_csv,
        data_root=args.data_root,
        target_size=target_size,
        image_column="image_id",
        score_column="safety_score",
        image_subdir="final_photo_dataset",
        image_extension=".jpg",
        split_seed=args.seed,
    )
    train_ds = SafetyDataset(split="train", **common)
    val_ds = SafetyDataset(split="val", **common)
    test_ds = SafetyDataset(split="test", **common)
    return {
        "train": DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.num_workers, pin_memory=pin_memory, drop_last=True),
        "val": DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, pin_memory=pin_memory),
        "test": DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                           num_workers=args.num_workers, pin_memory=pin_memory),
    }


def _pearson_r_squared(preds: torch.Tensor, targets: torch.Tensor) -> float:
    preds = preds.reshape(-1).float()
    targets = targets.reshape(-1).float()
    if preds.numel() < 2:
        return float("nan")
    preds_c = preds - preds.mean()
    targets_c = targets - targets.mean()
    denom = torch.sqrt((preds_c * preds_c).sum() * (targets_c * targets_c).sum())
    if denom < 1e-12:
        return float("nan")
    r = ((preds_c * targets_c).sum() / denom).clamp(-1.0, 1.0)
    return float((r * r).item())


def regression_metrics(preds: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    preds = preds.reshape(-1)
    targets = targets.reshape(-1)
    mae = torch.mean(torch.abs(preds - targets)).item()
    rmse = torch.sqrt(torch.mean((preds - targets) ** 2)).item()
    target_mean = torch.mean(targets)
    ss_tot = torch.sum((targets - target_mean) ** 2)
    ss_res = torch.sum((targets - preds) ** 2)
    r2 = 1.0 - (ss_res / ss_tot).item() if ss_tot.item() > 0 else float("nan")
    pearson_r2 = _pearson_r_squared(preds, targets)
    return {"mae": mae, "rmse": rmse, "r2": r2, "pearson_r2": pearson_r2}


def pairwise_ranking_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    train_margin: float,
    loss_margin: float,
) -> torch.Tensor:
    """Margin ranking loss over all in-batch pairs with |Δy| ≥ train_margin.

    For each qualifying pair (i, j) where y_i > y_j we want preds_i > preds_j.
    Loss = mean(max(0, loss_margin - (p_i - p_j))).  Returns 0 if no qualifying
    pairs exist in the batch (e.g. a mixup-flattened batch).
    """

    p = preds.reshape(-1)
    t = targets.reshape(-1)
    n = p.size(0)
    if n < 2:
        return torch.zeros((), device=preds.device, dtype=preds.dtype)

    # Pairwise diffs (vectorised, O(n²) in batch — n is ≤32 so fine)
    pi = p.unsqueeze(1)            # (n, 1)
    pj = p.unsqueeze(0)            # (1, n)
    ti = t.unsqueeze(1)
    tj = t.unsqueeze(0)

    # We only keep ordered pairs where target_i > target_j by at least train_margin
    target_gap = ti - tj           # (n, n)
    mask = target_gap > train_margin
    if not mask.any():
        return torch.zeros((), device=preds.device, dtype=preds.dtype)

    pred_diff = pi - pj            # we want this > 0 (preferably > loss_margin)
    hinge = torch.clamp(loss_margin - pred_diff, min=0.0)
    return hinge[mask].mean()


def pairwise_accuracy_torch(preds: torch.Tensor, targets: torch.Tensor, margin: float) -> float:
    """Place-Pulse pairwise accuracy on (already-collected) val/test tensors."""

    p = preds.reshape(-1).float()
    t = targets.reshape(-1).float()
    n = p.numel()
    if n < 2:
        return float("nan")
    pi, pj = p.unsqueeze(1), p.unsqueeze(0)
    ti, tj = t.unsqueeze(1), t.unsqueeze(0)
    gap = ti - tj
    valid = gap.abs() >= margin
    # only count each unordered pair once
    triu = torch.triu(torch.ones_like(valid, dtype=torch.bool), diagonal=1)
    valid = valid & triu
    total = int(valid.sum().item())
    if total == 0:
        return float("nan")
    correct = int(((gap > 0) == ((pi - pj) > 0))[valid].sum().item())
    return correct / total


def mixup_batch(images: torch.Tensor, targets: torch.Tensor, alpha: float) -> Tuple[torch.Tensor, torch.Tensor]:
    if alpha <= 0 or images.size(0) < 2:
        return images, targets
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(images.size(0), device=images.device)
    mixed_images = lam * images + (1 - lam) * images[idx]
    mixed_targets = lam * targets + (1 - lam) * targets[idx]
    return mixed_images, mixed_targets


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: AdamW,
    device: torch.device,
    grad_clip_norm: float,
    mixup_alpha: float,
    ema: EMA | None,
    pair_loss_weight: float = 0.0,
    pair_train_margin: float = 0.05,
    pair_loss_margin: float = 0.05,
) -> Tuple[float, Dict[str, float]]:
    """Train one epoch.

    Loss = (1 - λ) * SmoothL1(pred_mixed, y_mixed) + λ * RankingLoss(pred_clean, y_clean)

    The pairwise term sees the *unmixed* batch so the ground-truth ordering is real.
    """

    model.train(True)
    losses, preds_all, targets_all = [], [], []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        # MixUp on inputs/targets only (not on features) to keep regression linear.
        mixed_images, mixed_targets = mixup_batch(images, targets, mixup_alpha)

        preds_mixed = model(mixed_images)
        reg_loss = criterion(preds_mixed, mixed_targets)

        if pair_loss_weight > 0.0:
            # second forward pass on clean batch for the ranking term
            preds_clean_train = model(images)
            rank_loss = pairwise_ranking_loss(
                preds_clean_train, targets,
                train_margin=pair_train_margin,
                loss_margin=pair_loss_margin,
            )
            loss = (1.0 - pair_loss_weight) * reg_loss + pair_loss_weight * rank_loss
            preds_for_metrics = preds_clean_train
        else:
            loss = reg_loss
            preds_for_metrics = None

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
        optimizer.step()

        if ema is not None:
            ema.update(model)

        losses.append(loss.item())
        if preds_for_metrics is None:
            with torch.no_grad():
                preds_for_metrics = model(images)
        preds_all.append(preds_for_metrics.detach().cpu())
        targets_all.append(targets.detach().cpu())

    metrics = regression_metrics(torch.cat(preds_all, 0), torch.cat(targets_all, 0))
    return float(sum(losses) / max(1, len(losses))), metrics


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    pair_margin: float = 0.10,
) -> Tuple[float, Dict[str, float]]:
    model.train(False)
    losses, preds_all, targets_all = [], [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        preds = model(images)
        loss = criterion(preds, targets)
        losses.append(loss.item())
        preds_all.append(preds.detach().cpu())
        targets_all.append(targets.detach().cpu())
    preds_cat = torch.cat(preds_all, 0)
    targets_cat = torch.cat(targets_all, 0)
    metrics = regression_metrics(preds_cat, targets_cat)
    metrics["pair_acc"] = pairwise_accuracy_torch(preds_cat, targets_cat, pair_margin)
    return float(sum(losses) / max(1, len(losses))), metrics


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    cfg = ExperimentConfig()
    cfg.training.arch = args.arch
    cfg.training.epochs = args.epochs
    cfg.training.weight_decay = resolve_weight_decay(args.arch, args.weight_decay)
    weight_decay = cfg.training.weight_decay

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    target_size = get_target_size(args.arch)

    loaders = make_dataloaders(args, target_size, pin_memory=pin_memory)
    train_mean = float(loaders["train"].dataset.frame[loaders["train"].dataset.score_column].mean())

    model = build_model(args.arch, pretrained=args.pretrained, prior=train_mean).to(device)
    if args.freeze_backbone:
        freeze_backbone(model, args.arch)

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[setup] arch={args.arch} pretrained={args.pretrained} freeze_backbone={args.freeze_backbone} "
          f"trainable={n_train:,}/{n_total:,} prior={train_mean:.3f} mixup={args.mixup_alpha} ema={args.ema_decay} "
          f"pair_loss_w={args.pair_loss_weight} ckpt_metric={args.checkpoint_metric}",
          flush=True)

    criterion = nn.SmoothL1Loss()
    optimizer = create_optimizer(model, args.arch, head_lr=args.head_lr,
                                 backbone_lr=args.backbone_lr, weight_decay=weight_decay)
    scheduler = LambdaLR(optimizer, lr_lambda=make_lr_lambda(args.warmup_epochs, args.epochs))

    ema = EMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None
    ema_eval_model = copy.deepcopy(model) if ema is not None else None

    output_dir = Path(args.output_dir)
    run_name = args.run_name or f"{args.arch}_safety"
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    higher_is_better = args.checkpoint_metric in {"val_r2", "val_pr2", "val_pairacc"}
    best = -math.inf if higher_is_better else math.inf
    bad_epochs = 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_metrics = train_epoch(
            model, loaders["train"], criterion, optimizer, device,
            grad_clip_norm=cfg.training.grad_clip_norm,
            mixup_alpha=args.mixup_alpha, ema=ema,
            pair_loss_weight=args.pair_loss_weight,
            pair_train_margin=args.pair_margin_train,
            pair_loss_margin=args.pair_loss_margin,
        )
        scheduler.step()

        # Validation: prefer EMA weights if available — they are far stabler.
        eval_model = model
        if ema is not None and ema_eval_model is not None:
            ema_eval_model.load_state_dict(ema.state_dict())
            eval_model = ema_eval_model.to(device)
        val_loss, val_metrics = eval_epoch(
            eval_model, loaders["val"], criterion, device, pair_margin=args.pair_margin_val,
        )

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("r2/val", val_metrics["r2"], epoch)
        writer.add_scalar("pearson_r2/val", val_metrics["pearson_r2"], epoch)
        writer.add_scalar("mae/val", val_metrics["mae"], epoch)
        writer.add_scalar("rmse/val", val_metrics["rmse"], epoch)
        writer.add_scalar("pair_acc/val", val_metrics["pair_acc"] if val_metrics["pair_acc"] == val_metrics["pair_acc"] else 0.0, epoch)
        writer.add_scalar("lr/head", optimizer.param_groups[-1]["lr"], epoch)

        pa = val_metrics["pair_acc"]
        pa_str = f"{pa:.4f}" if pa == pa else "nan"
        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_r2={val_metrics['r2']:.4f} val_pr2={val_metrics['pearson_r2']:.4f} "
            f"val_mae={val_metrics['mae']:.4f} val_rmse={val_metrics['rmse']:.4f} "
            f"val_pairacc={pa_str}",
            flush=True,
        )

        if args.checkpoint_metric == "val_pr2":
            current = val_metrics["pearson_r2"]
        elif args.checkpoint_metric == "val_r2":
            current = val_metrics["r2"]
        elif args.checkpoint_metric == "val_pairacc":
            current = val_metrics["pair_acc"]
        else:
            current = val_loss

        if higher_is_better:
            improved = (current == current) and current > best + 1e-6  # NaN-safe
        else:
            improved = (current == current) and current < best - 1e-6

        if improved:
            best = current
            bad_epochs = 0
            save_state = ema.state_dict() if ema is not None else model.state_dict()
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": save_state,
                    "arch": args.arch,
                    "val_metrics": val_metrics,
                    "checkpoint_metric": args.checkpoint_metric,
                    "freeze_backbone": args.freeze_backbone,
                    "mixup_alpha": args.mixup_alpha,
                    "ema_decay": args.ema_decay,
                },
                run_dir / "best.pt",
            )
        else:
            bad_epochs += 1

        if bad_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch} (patience={args.patience}).", flush=True)
            break

    writer.close()
    with (run_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2, default=str)


if __name__ == "__main__":
    main()
