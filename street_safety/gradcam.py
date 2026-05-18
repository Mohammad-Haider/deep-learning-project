"""Grad-CAM visualizations for street safety models.

Generates gradient-weighted class activation maps (Grad-CAM) for the CNN-based
models (EfficientNet-B4, ResNet50-FPN) and a feature-gradient map for the
Swin Transformer.  Outputs side-by-side overlays saved to --out-dir.

Usage
-----
python -m street_safety.gradcam \
    --efficientnet-ckpt outputs/efficientnet_safety/best.pt \
    --swin-ckpt         outputs/swin_safety/best.pt \
    --fpn-ckpt          outputs/fpn_safety/best.pt \
    --n-samples 6       # images per category (high / mid / low safety)
    --out-dir outputs/gradcam
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from street_safety.data.dataset import SafetyDataset
from street_safety.data.transforms import build_eval_transform
from street_safety.models.efficientnet import build_model as build_efficientnet
from street_safety.models.fpn_multiscale import FPNSafetyNet
from street_safety.models.swin import build_model as build_swin
from street_safety.train import get_target_size

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Grad-CAM for street safety models")
    p.add_argument("--data-root",          default="data")
    p.add_argument("--labels-csv",         default="data/labels_safety.csv")
    p.add_argument("--efficientnet-ckpt",  default="outputs/efficientnet_safety/best.pt")
    p.add_argument("--swin-ckpt",          default="outputs/swin_safety/best.pt")
    p.add_argument("--fpn-ckpt",           default="outputs/fpn_safety/best.pt")
    p.add_argument("--out-dir",            default="outputs/gradcam")
    p.add_argument("--n-samples",          type=int, default=3,
                   help="Images per safety tier (high/mid/low) for each model.")
    p.add_argument("--alpha",              type=float, default=0.45,
                   help="Opacity of the CAM overlay on the original image.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """Convert a normalized CHW tensor → HWC uint8 numpy array."""
    img = tensor.cpu().numpy().transpose(1, 2, 0)          # HWC float32
    img = img * IMAGENET_STD + IMAGENET_MEAN               # undo ImageNet norm
    img = np.clip(img, 0.0, 1.0)
    return (img * 255).astype(np.uint8)


def apply_colormap(cam: np.ndarray, alpha: float, bg: np.ndarray) -> np.ndarray:
    """Blend a [0,1] float CAM heat-map onto a uint8 HWC background image."""
    h, w = bg.shape[:2]
    # resize CAM to image size
    cam_resized = np.array(
        Image.fromarray((cam * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    # apply jet colormap
    cmap = plt.get_cmap("jet")
    heatmap = (cmap(cam_resized)[:, :, :3] * 255).astype(np.uint8)
    # blend
    overlay = (alpha * heatmap + (1 - alpha) * bg).astype(np.uint8)
    return overlay


def load_model(arch: str, ckpt_path: Path, device: torch.device) -> nn.Module:
    if arch == "efficientnet":
        model = build_efficientnet(pretrained=False)
    elif arch == "swin":
        model = build_swin(pretrained=False)
    else:
        model = FPNSafetyNet(pretrained=False, return_attention=False)

    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state["model_state"])
    return model.to(device).eval()


# ---------------------------------------------------------------------------
# Grad-CAM engine
# ---------------------------------------------------------------------------

class GradCAM:
    """Registers hooks on *target_layer* and computes the Grad-CAM heat-map.

    Works for any module that produces a 4-D (B, C, H, W) feature map when
    called as part of a forward pass.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self._activations: Optional[torch.Tensor] = None
        self._gradients:   Optional[torch.Tensor] = None

        self._fwd_hook = target_layer.register_forward_hook(self._save_activations)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, input, output):
        # output: (B, C, H, W)
        self._activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        # grad_output[0]: (B, C, H, W)
        self._gradients = grad_output[0].detach()

    def __call__(self, image_tensor: torch.Tensor) -> Tuple[np.ndarray, float]:
        """Run forward+backward, return (cam_HW, predicted_score)."""
        self.model.zero_grad()
        image_tensor = image_tensor.unsqueeze(0).requires_grad_(False)

        # forward — allow gradients to flow back through backbone
        image_tensor = image_tensor.clone().detach().requires_grad_(True)
        pred = self.model(image_tensor)
        if isinstance(pred, tuple):          # FPN returns (pred, attn)
            pred = pred[0]
        score = pred.squeeze()

        # backward w.r.t. the scalar prediction
        score.backward()

        acts = self._activations[0]          # (C, H, W)
        grads = self._gradients[0]           # (C, H, W)

        # weight each channel by its mean gradient (Grad-CAM eq.)
        weights = grads.mean(dim=(1, 2), keepdim=True)   # (C, 1, 1)
        cam = (weights * acts).sum(dim=0)                 # (H, W)
        cam = F.relu(cam)

        # normalize to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        else:
            cam = torch.zeros_like(cam)

        return cam.cpu().numpy(), score.item()

    def remove(self):
        self._fwd_hook.remove()
        self._bwd_hook.remove()


# ---------------------------------------------------------------------------
# Architecture-specific target layer resolution
# ---------------------------------------------------------------------------

def get_target_layer(arch: str, model: nn.Module) -> nn.Module:
    """Return the last meaningful spatial feature layer for Grad-CAM."""
    if arch == "fpn":
        # ResNet layer4 → C5 feature map (2048 ch, 1/32 spatial)
        return model.layer4[-1]

    if arch == "efficientnet":
        # timm EfficientNet: backbone.blocks[-1] is the last MBConv stage
        # backbone.conv_head is a 1×1 pointwise conv after blocks (1792 ch)
        return model.backbone.conv_head

    if arch == "swin":
        # Swin does NOT produce spatial 2-D conv maps in the standard sense.
        # We hook the last patch-merging / last stage norm and reshape tokens.
        # timm Swin: model.backbone.layers[-1] is a SwinStage
        return model.backbone.layers[-1]

    raise ValueError(f"Unknown arch: {arch}")


# ---------------------------------------------------------------------------
# Swin special-case  (feature-gradient map, not standard Grad-CAM)
# ---------------------------------------------------------------------------

class SwinFeatureMap:
    """Approximate spatial attention map for Swin Transformer.

    Hooks the output of the last stage (B, L, C) token sequence, reshapes
    it to a 2-D grid, and weights by gradient magnitudes.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._tokens:    Optional[torch.Tensor] = None
        self._grad_tokens: Optional[torch.Tensor] = None

        last_stage = model.backbone.layers[-1]
        self._fwd_hook = last_stage.register_forward_hook(self._save)
        self._bwd_hook = last_stage.register_full_backward_hook(self._save_grad)

    def _save(self, module, input, output):
        # output may be (B, L, C) for stages that keep sequence or (B, H, W, C)
        self._tokens = output.detach()

    def _save_grad(self, module, grad_input, grad_output):
        self._grad_tokens = grad_output[0].detach()

    def __call__(self, image_tensor: torch.Tensor) -> Tuple[np.ndarray, float]:
        self.model.zero_grad()
        inp = image_tensor.unsqueeze(0).clone().detach().requires_grad_(True)

        pred = self.model(inp)
        if isinstance(pred, tuple):
            pred = pred[0]
        score = pred.squeeze()
        score.backward()

        tokens = self._tokens[0]        # (L, C) or (H, W, C)
        grads  = self._grad_tokens[0]

        # flatten to (N, C) regardless of shape
        tokens = tokens.reshape(-1, tokens.shape[-1])
        grads  = grads.reshape(-1, grads.shape[-1])

        # importance per token = mean absolute gradient
        importance = grads.abs().mean(dim=1)    # (N,)

        # determine spatial grid size
        n = importance.shape[0]
        side = int(n ** 0.5)
        cam = importance[:side * side].reshape(side, side)

        # normalize
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        else:
            cam = torch.zeros_like(cam)

        return cam.cpu().numpy(), score.item()

    def remove(self):
        self._fwd_hook.remove()
        self._bwd_hook.remove()


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def build_test_loader(args: argparse.Namespace, target_size: int) -> DataLoader:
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
    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)


def collect_tier_indices(
    loader: DataLoader,
    model: nn.Module,
    device: torch.device,
    n: int,
) -> Tuple[List[int], List[int], List[int]]:
    """Collect image indices for high, mid, and low predicted-safety tiers."""
    scores = []
    with torch.no_grad():
        for img, _ in loader:
            img = img.to(device)
            out = model(img)
            if isinstance(out, tuple):
                out = out[0]
            scores.append(out.squeeze().item())

    scores_arr = np.array(scores)
    sorted_idx = np.argsort(scores_arr)
    low  = sorted_idx[:n].tolist()
    high = sorted_idx[-n:][::-1].tolist()
    mid_center = len(scores_arr) // 2
    mid = sorted_idx[max(0, mid_center - n // 2) : mid_center + (n - n // 2)].tolist()
    return high, mid, low


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def save_gradcam_grid(
    image_tensors: List[torch.Tensor],
    cam_arrays:    List[np.ndarray],
    pred_scores:   List[float],
    gt_scores:     List[float],
    out_path:      Path,
    title:         str,
    alpha:         float,
) -> None:
    n = len(image_tensors)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8))
    if n == 1:
        axes = axes.reshape(2, 1)

    for col in range(n):
        img_np = denormalize(image_tensors[col])
        cam_np = cam_arrays[col]

        # row 0 — original image
        axes[0, col].imshow(img_np)
        axes[0, col].set_title(f"GT={gt_scores[col]:.3f}\nPred={pred_scores[col]:.3f}",
                               fontsize=9)
        axes[0, col].axis("off")

        # row 1 — Grad-CAM overlay
        overlay = apply_colormap(cam_np, alpha, img_np)
        axes[1, col].imshow(overlay)
        axes[1, col].set_title("Grad-CAM", fontsize=9)
        axes[1, col].axis("off")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved → {out_path}")


# ---------------------------------------------------------------------------
# Per-architecture run
# ---------------------------------------------------------------------------

def run_gradcam_for_arch(
    arch:     str,
    ckpt:     Path,
    args:     argparse.Namespace,
    device:   torch.device,
    out_dir:  Path,
) -> None:
    print(f"\n[{arch}] loading checkpoint …")
    model = load_model(arch, ckpt, device)
    target_size = get_target_size(arch)

    loader = build_test_loader(args, target_size)

    # collect tier indices using model predictions
    print(f"[{arch}] collecting tier indices …")
    high_idx, mid_idx, low_idx = collect_tier_indices(loader, model, device, args.n_samples)

    # build cam engine
    if arch == "swin":
        cam_engine = SwinFeatureMap(model)
    else:
        target_layer = get_target_layer(arch, model)
        cam_engine = GradCAM(model, target_layer)

    # put model in eval but enable grad for CAM
    model.eval()

    tiers = {
        "high_safety":   high_idx,
        "mid_safety":    mid_idx,
        "low_safety":    low_idx,
    }

    dataset = loader.dataset

    for tier_name, indices in tiers.items():
        imgs, cams, preds, gts = [], [], [], []

        for idx in indices:
            img_tensor, gt_score = dataset[idx]
            img_tensor = img_tensor.to(device)

            cam_np, pred_score = cam_engine(img_tensor)
            imgs.append(img_tensor.cpu())
            cams.append(cam_np)
            preds.append(pred_score)
            gts.append(float(gt_score))

        title = f"{arch.upper()} – {tier_name.replace('_', ' ').title()} Grad-CAM"
        out_path = out_dir / f"{arch}_{tier_name}.png"
        save_gradcam_grid(imgs, cams, preds, gts, out_path, title, args.alpha)

    cam_engine.remove()
    print(f"[{arch}] done.")


# ---------------------------------------------------------------------------
# Summary mosaic  (one figure, all three tiers × all archs)
# ---------------------------------------------------------------------------

def save_summary_mosaic(out_dir: Path, archs: List[str]) -> None:
    """Stitch individual per-arch pngs into one comparison figure."""
    tiers = ["high_safety", "mid_safety", "low_safety"]
    available = []
    for arch in archs:
        for tier in tiers:
            p = out_dir / f"{arch}_{tier}.png"
            if p.exists():
                available.append((arch, tier, p))

    if not available:
        return

    n_rows = len(available)
    fig, axes = plt.subplots(n_rows, 1, figsize=(16, 5 * n_rows))
    if n_rows == 1:
        axes = [axes]

    for ax, (arch, tier, path) in zip(axes, available):
        img = np.array(Image.open(path))
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(f"{arch} | {tier}", fontsize=11)

    plt.tight_layout()
    mosaic_path = out_dir / "gradcam_summary.png"
    plt.savefig(mosaic_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSummary mosaic saved → {mosaic_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    configs = {
        "efficientnet": Path(args.efficientnet_ckpt),
        "swin":         Path(args.swin_ckpt),
        "fpn":          Path(args.fpn_ckpt),
    }

    done_archs = []
    for arch, ckpt_path in configs.items():
        if not ckpt_path.is_file():
            print(f"[skip] {arch}: checkpoint not found at {ckpt_path}")
            continue
        run_gradcam_for_arch(arch, ckpt_path, args, device, out_dir)
        done_archs.append(arch)

    if len(done_archs) > 1:
        save_summary_mosaic(out_dir, done_archs)

    print("\nGrad-CAM generation complete.")


if __name__ == "__main__":
    main()
