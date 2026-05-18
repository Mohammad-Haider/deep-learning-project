"""Configuration dataclasses for training and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DataConfig:
    """Dataset and dataloader settings."""

    data_root: Path = Path("data")
    labels_csv: Path = Path("data/labels_safety.csv")
    image_column: str = "image_id"
    score_column: str = "safety_score"
    image_extension: str = ".jpg"
    image_subdir: str = "final_photo_dataset"
    split_seed: int = 42
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True


@dataclass
class TrainingConfig:
    """Training loop settings."""

    arch: str = "efficientnet"
    epochs: int = 50
    patience: int = 10
    grad_clip_norm: float = 1.0
    weight_decay: float = 0.05
    backbone_lr: float = 1e-4
    head_lr: float = 1e-3
    min_lr: float = 1e-6
    warmup_epochs: int = 5
    output_dir: Path = Path("outputs")
    log_dir: Path = Path("runs")
    checkpoint_name: str = "best.pt"


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""

    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
