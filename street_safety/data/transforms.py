"""Image transform builders for different splits and backbones."""

from __future__ import annotations

from typing import Callable

from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_train_transform(target_size: int) -> Callable:
    """Train augmentation tuned for ~360 samples — keep aug mild so signal survives."""

    return transforms.Compose(
        [
            transforms.Resize((int(target_size * 1.15), int(target_size * 1.15))),
            transforms.RandomCrop(target_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_eval_transform(target_size: int) -> Callable:
    """Build deterministic validation/test transform pipeline."""

    return transforms.Compose(
        [
            transforms.Resize((target_size, target_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
