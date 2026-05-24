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
import numpy as np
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
    parser.add_argument("--learned-ensemble", action=argparse.BooleanOptionalAction, default=True,
                        help="Fit non-negative weights on VAL predictions and apply them on TEST (default on).")
    return parser.parse_args()


def build_eval_loader(args: argparse.Namespace, target_size: int, split: str = "test") -> DataLoader:
    ds = SafetyDataset(
        csv_path=args.labels_csv,
        data_root=args.data_root,
        split=split,
        target_size=target_size,
        image_column="image_id",
        score_column="safety_score",
        image_subdir="final_photo_dataset",
        image_extension=".jpg",
    )
    return DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                      num_workers=args.num_workers, pin_memory=torch.cuda.is_available())


def fit_ensemble_weights(val_preds: np.ndarray, val_targets: np.ndarray) -> np.ndarray:
    """Non-negative weights summing to 1 that minimise MSE on val.

    Closed-form via constrained QP would be ideal, but with K=2..3 models a simple
    grid search over the simplex (step=0.02) is plenty and avoids the scipy dep.
    """

    K = val_preds.shape[1]
    best_w, best_mse = np.ones(K) / K, np.inf
    if K == 1:
        return best_w
    if K == 2:
        for a in np.arange(0.0, 1.0001, 0.02):
            w = np.array([a, 1 - a])
            mse = float(np.mean((val_preds @ w - val_targets) ** 2))
            if mse < best_mse:
                best_mse, best_w = mse, w
        return best_w
    # K == 3 (current case)
    for a in np.arange(0.0, 1.0001, 0.02):
        for b in np.arange(0.0, 1.0 - a + 1e-9, 0.02):
            c = 1.0 - a - b
            w = np.array([a, b, c])
            mse = float(np.mean((val_preds @ w - val_targets) ** 2))
            if mse < best_mse:
                best_mse, best_w = mse, w
    return best_w


def isotonic_fit_apply(val_p: np.ndarray, val_y: np.ndarray, test_p: np.ndarray) -> np.ndarray:
    """Fit isotonic regression on val (preserving rank) then map test predictions.

    Pure-numpy implementation of the pool-adjacent-violators algorithm so we
    don't pull in scikit-learn. Ranks are preserved → pairwise accuracy is
    unchanged for the single-model case but the MSE-aligned ensemble benefits.
    """

    order = np.argsort(val_p)
    y_sorted = val_y[order].astype(np.float64)
    x_sorted = val_p[order].astype(np.float64)

    n = len(y_sorted)
    weights = np.ones(n)
    values = y_sorted.copy()
    # PAV merge
    i = 0
    while i < n - 1:
        if values[i] > values[i + 1]:
            new_w = weights[i] + weights[i + 1]
            new_v = (weights[i] * values[i] + weights[i + 1] * values[i + 1]) / new_w
            values[i] = new_v
            weights[i] = new_w
            # Remove i+1 by shifting
            values = np.delete(values, i + 1)
            weights = np.delete(weights, i + 1)
            x_sorted = np.concatenate([x_sorted[: i + 1], x_sorted[i + 2:]])
            # Back-up to re-check monotonicity
            n -= 1
            if i > 0:
                i -= 1
        else:
            i += 1
    # x_sorted is now strictly increasing (we deleted duplicates by merging).
    # Apply piecewise-constant interpolation
    out = np.interp(test_p.astype(np.float64), x_sorted, values, left=values[0], right=values[-1])
    return out.astype(np.float32)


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
    test_preds_per_arch: Dict[str, torch.Tensor] = {}
    val_preds_per_arch:  Dict[str, torch.Tensor] = {}
    targets_ref = None
    val_targets_ref = None

    for arch, ckpt_path in configs.items():
        if not ckpt_path.is_file():
            print(f"[skip] {arch}: checkpoint missing at {ckpt_path}")
            continue

        # ── TEST predictions ──
        test_loader = build_eval_loader(args, target_size=get_target_size(arch), split="test")
        model = load_arch_model(arch, ckpt_path, device)
        metrics, preds, targets, avg_attn = evaluate_model(arch, model, test_loader, device, tta=args.tta)
        pair_acc, n_pairs = pairwise_accuracy(preds, targets, margin=args.pair_margin)

        rows.append((arch, metrics["r2"], metrics["pearson_r2"], metrics["mae"],
                     metrics["rmse"], pair_acc, n_pairs))
        scatter_plot(preds, targets, out_dir / f"{arch}_scatter.png",
                     title=f"{arch} predictions vs targets")

        if avg_attn is not None:
            print(f"[{arch}] mean FPN attention [P2,P3,P4,P5] = {avg_attn.tolist()}")

        test_preds_per_arch[arch] = preds
        targets_ref = targets

        # ── VAL predictions (for learned ensemble + calibration) ──
        if args.learned_ensemble:
            val_loader = build_eval_loader(args, target_size=get_target_size(arch), split="val")
            _, val_preds, val_targets, _ = evaluate_model(arch, model, val_loader, device, tta=args.tta)
            val_preds_per_arch[arch] = val_preds
            val_targets_ref = val_targets

    if len(test_preds_per_arch) > 1:
        # ── Plain-mean ensemble ──
        mean_pred = torch.stack(list(test_preds_per_arch.values()), 0).mean(0)
        em = regression_metrics(mean_pred, targets_ref)
        ep, en = pairwise_accuracy(mean_pred, targets_ref, margin=args.pair_margin)
        rows.append(("ensemble_mean", em["r2"], em["pearson_r2"], em["mae"], em["rmse"], ep, en))
        scatter_plot(mean_pred, targets_ref, out_dir / "ensemble_mean_scatter.png",
                     title="mean ensemble predictions vs targets")

        # ── Learned-weight ensemble (fit on VAL) ──
        if args.learned_ensemble and val_preds_per_arch:
            archs_in_order = list(test_preds_per_arch.keys())
            V = np.stack([val_preds_per_arch[a].numpy().reshape(-1) for a in archs_in_order], axis=1)
            Vy = val_targets_ref.numpy().reshape(-1)
            T = np.stack([test_preds_per_arch[a].numpy().reshape(-1) for a in archs_in_order], axis=1)

            w = fit_ensemble_weights(V, Vy)
            print(f"\n[learned-ensemble] weights ({archs_in_order}) = "
                  f"{[round(float(x),3) for x in w]}  (fit on val MSE)")

            learned_pred_np = T @ w
            learned_pred = torch.from_numpy(learned_pred_np).reshape(-1, 1).float()
            lem = regression_metrics(learned_pred, targets_ref)
            lep, len_ = pairwise_accuracy(learned_pred, targets_ref, margin=args.pair_margin)
            rows.append(("ensemble_learned", lem["r2"], lem["pearson_r2"], lem["mae"],
                         lem["rmse"], lep, len_))

            # NOTE: isotonic calibration removed — when the PAV step merges many
            # values, np.interp creates many tied predictions on test, and the
            # pair_acc convention `(gap>0) == (p_i>p_j)` is asymmetric on ties.
            # That inflates pair_acc without any real improvement in ordering.

    print("\nArchitecture Comparison (Test Set)")
    print("-" * 100)
    print(f"{'Architecture':<22} {'R2':>8} {'PearsonR2':>10} {'MAE':>8} {'RMSE':>8}"
          f" {'PairAcc':>10} {'#pairs':>8}")
    print("-" * 100)
    for arch, r2, pr2, mae, rmse, pacc, np_ in rows:
        pacc_s = f"{pacc:.4f}" if pacc == pacc else "  nan"
        print(f"{arch:<22} {r2:>8.4f} {pr2:>10.4f} {mae:>8.4f} {rmse:>8.4f}"
              f" {pacc_s:>10} {np_:>8}")
    print("-" * 100)
    print(f"(pairwise accuracy uses margin |Δy| ≥ {args.pair_margin}; tta={args.tta})")


if __name__ == "__main__":
    main()
