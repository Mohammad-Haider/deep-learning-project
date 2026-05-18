"""Multi-scale FPN model with attention-weighted feature fusion."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50


class FPNSafetyNet(nn.Module):
    """ResNet50-FPN model for multi-scale safety prediction."""

    def __init__(self, pretrained: bool = True, return_attention: bool = False, prior: float = 0.5) -> None:
        super().__init__()
        self.return_attention = return_attention

        weights = ResNet50_Weights.DEFAULT if pretrained else None
        backbone = resnet50(weights=weights)

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.layer1 = backbone.layer1  # C2: 256
        self.layer2 = backbone.layer2  # C3: 512
        self.layer3 = backbone.layer3  # C4: 1024
        self.layer4 = backbone.layer4  # C5: 2048

        self.lateral_c2 = nn.Conv2d(256, 256, kernel_size=1)
        self.lateral_c3 = nn.Conv2d(512, 256, kernel_size=1)
        self.lateral_c4 = nn.Conv2d(1024, 256, kernel_size=1)
        self.lateral_c5 = nn.Conv2d(2048, 256, kernel_size=1)

        self.smooth_p2 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.smooth_p3 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.smooth_p4 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.smooth_p5 = nn.Conv2d(256, 256, kernel_size=3, padding=1)

        self.attention_logits = nn.Linear(256 * 4, 4)
        self.head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )
        prior = float(min(max(prior, 1e-3), 1 - 1e-3))
        self.head[-1].bias.data.fill_(math.log(prior / (1 - prior)))

    @staticmethod
    def _bounded_score(logits: torch.Tensor) -> torch.Tensor:
        """Map logits to (0, 1) to match normalized safety labels."""

        return torch.sigmoid(logits)

    def _build_pyramid(self, c2, c3, c4, c5):
        p5 = self.lateral_c5(c5)
        p4 = self.lateral_c4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="nearest")
        p3 = self.lateral_c3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p2 = self.lateral_c2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest")

        p5 = self.smooth_p5(p5)
        p4 = self.smooth_p4(p4)
        p3 = self.smooth_p3(p3)
        p2 = self.smooth_p2(p2)
        return p2, p3, p4, p5

    def forward(self, x: torch.Tensor) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)

        p2, p3, p4, p5 = self._build_pyramid(c2, c3, c4, c5)

        pooled = [
            F.adaptive_avg_pool2d(p2, output_size=1).flatten(1),
            F.adaptive_avg_pool2d(p3, output_size=1).flatten(1),
            F.adaptive_avg_pool2d(p4, output_size=1).flatten(1),
            F.adaptive_avg_pool2d(p5, output_size=1).flatten(1),
        ]
        concat = torch.cat(pooled, dim=1)

        attn_weights = torch.softmax(self.attention_logits(concat), dim=1)
        fused = (
            pooled[0] * attn_weights[:, 0:1]
            + pooled[1] * attn_weights[:, 1:2]
            + pooled[2] * attn_weights[:, 2:3]
            + pooled[3] * attn_weights[:, 3:4]
        )

        logits = self.head(fused)
        prediction = self._bounded_score(logits)
        if self.return_attention:
            return prediction, attn_weights
        return prediction


def build_model(pretrained: bool = True, prior: float = 0.5) -> nn.Module:
    """Return FPN-based regressor ready for training."""

    return FPNSafetyNet(pretrained=pretrained, return_attention=False, prior=prior)
