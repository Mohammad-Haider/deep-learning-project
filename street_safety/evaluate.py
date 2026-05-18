"""Evaluate trained checkpoints and compare architectures.

Reports R², Pearson R², MAE, RMSE, and pairwise accuracy on the test split.
Pairwise accuracy is the metric used in the Place Pulse / Streetscore paper:
for every pair (i, j) with |y_i - y_j| above a threshold, count whether the
model's predicted ordering matches the ground truth.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from street_safety.data.dataset import SafetyDataset
from street_safety.models.efficientnet import build_model as build_efficientnet
from street_safety.models.fpn_multiscale import FPNSafetyNet
from street_safety.models.swin import build_model as build_swin
from street_safety.train import get_target_size, regression_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate street safety checkpoints")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--labels-csv", default="data/labels_safety.csv")
    parser.add_argument("--efficientnet-ckpt", default="outputs/efficientnet_safety/best.pt")
    parser.add_argument("--swin-ckpt", default="outputs/swin_safety/best.pt")
    parser.add_argument("--fpn-ckpt", default="outputs/fpn_safety/best.pt")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--out-dir", default="outputs/eval")
    parser.add_argument("--tta", action=argparse.BooleanOptionalAction, default=True,
                        help="Horizontal-flip TTA at inference (default: on).")
    parser.add_argument("--pair-margin", type=float, default=0.10,
                        help="Minimum |y_i - y_j| for a pair to count toward pairwise accuracy.")
    return parser.parse_args()


def build_eval_loader(args: argparse.Namespace, target_size: int) -> DataLoader:
    ds = SafetyDataset(
        csv_path=args.labels_csv,
        data_root=args.data_root,
        split="test",
        target_size=target_size,
        image_column="image_id",
        score_column="safety_score",
        image_subdir="final_photo_dataset",
        image_extension=".jpg",
    )
    return DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                      num_workers=args.num_workers, pin_memory=torch.cuda.is_available())


def load_arch_model(arch: str, checkpoint_path: Path, device: torch.device):
    if arch == "efficientnet":
        model = build_efficientnet(pretrained=False)
    elif arch == "swin":
        model = build_swin(pretrained=False)
    else:
        model = FPNSafetyNet(pretrained=False, return_attention=True)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval()


@torch.no_grad()
def forward_with_tta(model: torch.nn.Module, images: torch.Tensor, arch: str, tta: bool):
    if arch == "fpn":
        out, attn = model(images)
        if tta:
            out_flip, _ = model(torch.flip(images, dims=[3]))
            out = 0.5 * (out + out_flip)
        return out, attn
    out = model(images)
    if tta:
        out = 0.5 * (out + model(torch.flip(images, dims=[3])))
    return out, None


def pairwise_accuracy(preds: torch.Tensor, targets: torch.Tensor, margin: float) -> Tuple[float, int]:
    """Pairwise ranking accuracy with a minimum target gap (Place Pulse convention)."""

    p = preds.reshape(-1).cpu().numpy()
    t = targets.reshape(-1).cpu().numpy()
    n = len(p)
    correct = total = 0
    for i, j in itertools.combinations(range(n), 2):
        gap = t[i] - t[j]
        if abs(gap) < margin:
            continue
        total += 1
        if (gap > 0) == (p[i] > p[j]):
            correct += 1
    if total == 0:
        return float("nan"), 0
    return correct / total, total


def evaluate_model(arch: str, model: torch.nn.Module, loader: DataLoader,
                   device: torch.device, tta: bool) -> Tuple[Dict[str, float], torch.Tensor, torch.Tensor, torch.Tensor | None]:
    preds_list: List[torch.Tensor] = []
    targets_list: List[torch.Tensor] = []
    attention_list: List[torch.Tensor] = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            outputs, attn = forward_with_tta(model, images, arch=arch, tta=tta)
            if attn is not None:
                attention_list.append(attn.cpu())
            preds_list.append(outputs.cpu())
            targets_list.append(targets.cpu())

    preds = torch.cat(preds_list, dim=0)
    targets = torch.cat(targets_list, dim=0)
    metrics = regression_metrics(preds, targets)
    avg_attn = torch.cat(attention_list, dim=0).mean(dim=0) if attention_list else None
    return metrics, preds, targets, avg_attn


def scatter_plot(preds: torch.Tensor, targets: torch.Tensor, out_path: Path, title: str) -> None:
    plt.figure(figsize=(6, 6))
    plt.scatter(targets.numpy().flatten(), preds.numpy().flatten(), alpha=0.5)
    plt.xlabel("True safety score")
    plt.ylabel("Predicted safety score")
    plt.title(title)
    min_v = float(min(targets.min(), preds.min()))
    max_v = float(max(targets.max(), preds.max()))
    plt.plot([min_v, max_v], [min_v, max_v], linestyle="--")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    configs = {
        "efficientnet": Path(args.efficientnet_ckpt),
        "swin": Path(args.swin_ckpt),
        "fpn": Path(args.fpn_ckpt),
    }

    rows = []
    ensemble_preds = None
    targets_ref = None

    for arch, ckpt_path in configs.items():
        if not ckpt_path.is_file():
            print(f"[skip] {arch}: checkpoint missing at {ckpt_path}")
            continue
        loader = build_eval_loader(args, target_size=get_target_size(arch))
        model = load_arch_model(arch, ckpt_path, device)
        metrics, preds, targets, avg_attn = evaluate_model(arch, model, loader, device, tta=args.tta)
        pair_acc, n_pairs = pairwise_accuracy(preds, targets, margin=args.pair_margin)

        rows.append((arch, metrics["r2"], metrics["pearson_r2"], metrics["mae"],
                     metrics["rmse"], pair_acc, n_pairs))
        scatter_plot(preds, targets, out_dir / f"{arch}_scatter.png",
                     title=f"{arch} predictions vs targets")

        if avg_attn is not None:
            print(f"[{arch}] mean FPN attention [P2,P3,P4,P5] = {avg_attn.tolist()}")

        if ensemble_preds is None:
            ensemble_preds = preds.clone()
            targets_ref = targets
        else:
            ensemble_preds = ensemble_preds + preds

    if ensemble_preds is not None and len(rows) > 1:
        ensemble_preds = ensemble_preds / len(rows)
        em = regression_metrics(ensemble_preds, targets_ref)
        ep, en = pairwise_accuracy(ensemble_preds, targets_ref, margin=args.pair_margin)
        rows.append(("ensemble", em["r2"], em["pearson_r2"], em["mae"], em["rmse"], ep, en))
        scatter_plot(ensemble_preds, targets_ref, out_dir / "ensemble_scatter.png",
                     title="ensemble predictions vs targets")

    print("\nArchitecture Comparison (Test Set)")
    print("-" * 95)
    print(f"{'Architecture':<14} {'R2':>8} {'PearsonR2':>10} {'MAE':>8} {'RMSE':>8}"
          f" {'PairAcc':>10} {'#pairs':>8}")
    print("-" * 95)
    for arch, r2, pr2, mae, rmse, pacc, np_ in rows:
        pacc_s = f"{pacc:.4f}" if pacc == pacc else "  nan"
        print(f"{arch:<14} {r2:>8.4f} {pr2:>10.4f} {mae:>8.4f} {rmse:>8.4f}"
              f" {pacc_s:>10} {np_:>8}")
    print("-" * 95)
    print(f"(pairwise accuracy uses margin |Δy| ≥ {args.pair_margin}; tta={args.tta})")


if __name__ == "__main__":
    main()
