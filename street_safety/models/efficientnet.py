"""EfficientNet-B4 safety regressor."""

from __future__ import annotations

import math

import timm
import torch
import torch.nn as nn


class EfficientNetSafetyRegressor(nn.Module):
    """EfficientNet-B4 backbone with regression head."""

    def __init__(self, pretrained: bool = True, prior: float = 0.5) -> None:
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b4", pretrained=pretrained, num_classes=0, global_pool="avg")
        self.head = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(1792, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 1),
        )
        # Bias the final logit so initial sigmoid output ≈ dataset mean.
        prior = float(min(max(prior, 1e-3), 1 - 1e-3))
        self.head[-1].bias.data.fill_(math.log(prior / (1 - prior)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return torch.sigmoid(self.head(features))


def build_model(pretrained: bool = True, prior: float = 0.5) -> nn.Module:
    return EfficientNetSafetyRegressor(pretrained=pretrained, prior=prior)
