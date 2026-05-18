"""Swin Transformer safety regressor."""

from __future__ import annotations

import math

import timm
import torch
import torch.nn as nn


class SwinSafetyRegressor(nn.Module):
    """Swin backbone with lightweight regression head."""

    def __init__(self, pretrained: bool = True, prior: float = 0.5) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            "swin_base_patch4_window7_224",
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )
        self.head = nn.Sequential(
            nn.Linear(1024, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )
        prior = float(min(max(prior, 1e-3), 1 - 1e-3))
        self.head[-1].bias.data.fill_(math.log(prior / (1 - prior)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return torch.sigmoid(self.head(features))


def build_model(pretrained: bool = True, prior: float = 0.5) -> nn.Module:
    return SwinSafetyRegressor(pretrained=pretrained, prior=prior)
