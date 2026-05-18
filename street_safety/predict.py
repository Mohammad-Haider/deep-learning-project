"""Run inference: write per-image true labels and model predictions to CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from street_safety.data.dataset import SafetyDataset
from street_safety.models.efficientnet import build_model as build_efficientnet
from street_safety.models.fpn_multiscale import FPNSafetyNet
from street_safety.models.swin import build_model as build_swin
from street_safety.train import get_target_size


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict safety scores for images")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to best.pt checkpoint")
    parser.add_argument(
        "--split",
        choices=["train", "val", "test", "all"],
        default="test",
        help="Which split to score (same 70/15/15 seed as training unless split=all)",
    )
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--labels-csv", default="data/labels_safety.csv")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--out", type=str, default="outputs/predictions.csv")
    parser.add_argument("--device", default=None, help="cuda | cpu (default: auto)")
    parser.add_argument("--tta", action=argparse.BooleanOptionalAction, default=True,
                        help="Test-time augmentation (horizontal flip averaging). Default on.")
    return parser.parse_args()


@torch.no_grad()
def forward_with_tta(model: torch.nn.Module, images: torch.Tensor, tta: bool) -> torch.Tensor:
    """Average predictions over the image and its horizontal flip."""

    out = model(images)
    if not tta:
        return out
    flipped = model(torch.flip(images, dims=[3]))
    return 0.5 * (out + flipped)


def load_model(arch: str, model_state: dict, device: torch.device) -> torch.nn.Module:
    if arch == "efficientnet":
        model = build_efficientnet(pretrained=False)
    elif arch == "swin":
        model = build_swin(pretrained=False)
    else:
        model = FPNSafetyNet(pretrained=False, return_attention=False)

    model.load_state_dict(model_state)
    return model.to(device).eval()


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(ckpt_path, map_location=device)
    arch = str(checkpoint.get("arch", ""))
    if arch not in {"efficientnet", "swin", "fpn"}:
        raise ValueError(f"Checkpoint missing valid 'arch' key; got {arch!r}")

    target_size = get_target_size(arch)
    model = load_model(arch, checkpoint["model_state"], device)

    ds = SafetyDataset(
        csv_path=args.labels_csv,
        data_root=args.data_root,
        split=args.split,
        target_size=target_size,
        image_column="image_id",
        score_column="safety_score",
        image_subdir="final_photo_dataset",
        image_extension=".jpg",
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    image_ids: list[str] = []
    true_scores: list[float] = []
    pred_scores: list[float] = []

    col_id = ds.image_column
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            outputs = forward_with_tta(model, images, tta=args.tta)
            batch_preds = outputs.squeeze(1).detach().cpu().tolist()
            batch_true = targets.squeeze(1).detach().cpu().tolist()

            start = len(image_ids)
            batch_len = len(batch_preds)
            frame_slice = ds.frame.iloc[start : start + batch_len]
            image_ids.extend(frame_slice[col_id].astype(str).tolist())
            true_scores.extend(float(x) for x in batch_true)
            pred_scores.extend(float(x) for x in batch_preds)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(
        {
            "image_id": image_ids,
            "true_safety_score": true_scores,
            "predicted_safety_score": pred_scores,
        }
    )
    out_df["abs_error"] = (out_df["predicted_safety_score"] - out_df["true_safety_score"]).abs()
    out_df.to_csv(out_path, index=False)

    mae = float(out_df["abs_error"].mean())
    print(f"Wrote {len(out_df)} rows to {out_path.resolve()}")
    print(f"Split={args.split} | MAE vs labels: {mae:.4f} | device={device}")


if __name__ == "__main__":
    main()
