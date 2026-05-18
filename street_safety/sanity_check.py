"""Sanity checks for model outputs and parameter counts."""

from __future__ import annotations

import torch

from street_safety.models.efficientnet import build_model as build_efficientnet
from street_safety.models.fpn_multiscale import FPNSafetyNet
from street_safety.models.swin import build_model as build_swin


def count_params(model: torch.nn.Module) -> int:
    """Count trainable parameters."""

    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def validate_output(name: str, output: torch.Tensor, batch_size: int) -> None:
    """Validate output shape and print summary range."""

    if output.shape != (batch_size, 1):
        raise ValueError(f"{name}: expected output shape {(batch_size, 1)} but got {tuple(output.shape)}")
    min_val = float(output.min())
    max_val = float(output.max())
    print(f"{name}: output shape OK, value range [{min_val:.4f}, {max_val:.4f}]")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 4

    efficientnet = build_efficientnet(pretrained=False).to(device).eval()
    swin = build_swin(pretrained=False).to(device).eval()
    fpn = FPNSafetyNet(pretrained=False, return_attention=True).to(device).eval()

    x_380 = torch.randn(batch_size, 3, 380, 380, device=device)
    x_224 = torch.randn(batch_size, 3, 224, 224, device=device)

    with torch.no_grad():
        eff_out = efficientnet(x_380)
        swin_out = swin(x_224)
        fpn_out, attn = fpn(x_224)

    validate_output("EfficientNet-B4", eff_out, batch_size)
    validate_output("Swin-Base", swin_out, batch_size)
    validate_output("FPN Multi-Scale", fpn_out, batch_size)

    if attn.shape != (batch_size, 4):
        raise ValueError(f"FPN attention weights should have shape {(batch_size, 4)}")
    print(f"FPN attention shape OK: {tuple(attn.shape)}")

    print("\nTrainable parameter counts")
    print(f"EfficientNet-B4 : {count_params(efficientnet):,}")
    print(f"Swin-Base       : {count_params(swin):,}")
    print(f"FPN Multi-Scale : {count_params(fpn):,}")


if __name__ == "__main__":
    main()
