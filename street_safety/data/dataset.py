"""Dataset and split helpers for safety regression."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from street_safety.data.transforms import build_eval_transform, build_train_transform


@dataclass
class SplitIndices:
    """Indices for train/val/test splits."""

    train: list[int]
    val: list[int]
    test: list[int]


class SafetyDataset(Dataset):
    """PyTorch dataset for street-level images and normalized safety scores."""

    def __init__(
        self,
        csv_path: str | Path,
        data_root: str | Path,
        split: str,
        target_size: int,
        image_column: str = "image_path",
        score_column: str = "safety_score",
        image_subdir: Optional[str] = None,
        image_extension: str = "",
        split_indices: Optional[SplitIndices] = None,
        split_file: Optional[str | Path] = None,
        transform: Optional[Callable] = None,
        split_seed: int = 42,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
    ) -> None:
        """Create dataset for a specific split."""

        if split not in {"train", "val", "test", "all"}:
            raise ValueError("split must be one of: train, val, test, all")

        self.csv_path = Path(csv_path)
        self.data_root = Path(data_root)
        self.split = split
        self.target_size = target_size
        self.image_column = image_column
        self.score_column = score_column
        self.image_subdir = image_subdir
        self.image_extension = image_extension

        frame = pd.read_csv(self.csv_path)
        if image_column not in frame.columns or score_column not in frame.columns:
            raise ValueError(
                f"CSV must contain columns '{image_column}' and '{score_column}'. Found: {list(frame.columns)}"
            )

        if split == "all":
            self.frame = frame.reset_index(drop=True)
            if transform is not None:
                self.transform = transform
            else:
                self.transform = build_eval_transform(target_size)
            return

        if split_indices is None:
            split_indices = SafetyDataset._load_or_create_splits(
                frame=frame,
                split_file=split_file,
                seed=split_seed,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
            )

        indices = getattr(split_indices, split)
        self.frame = frame.iloc[indices].reset_index(drop=True)

        if transform is not None:
            self.transform = transform
        else:
            self.transform = build_train_transform(target_size) if split == "train" else build_eval_transform(target_size)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.frame.iloc[index]
        image_path = self._resolve_image_path(row[self.image_column])

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image_tensor = self.transform(image)

        score = torch.tensor(float(row[self.score_column]), dtype=torch.float32)
        return image_tensor, score.unsqueeze(0)

    def _resolve_image_path(self, value: str) -> Path:
        path = Path(str(value))
        if not path.suffix and self.image_extension:
            path = path.with_suffix(self.image_extension)

        if path.is_absolute():
            resolved = path
        else:
            base = self.data_root / self.image_subdir if self.image_subdir else self.data_root
            resolved = base / path

        if not resolved.exists():
            raise FileNotFoundError(f"Image file does not exist: {resolved}")
        return resolved

    @staticmethod
    def _load_or_create_splits(
        frame: pd.DataFrame,
        split_file: Optional[str | Path],
        seed: int,
        train_ratio: float,
        val_ratio: float,
        test_ratio: float,
    ) -> SplitIndices:
        if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-8:
            raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

        if split_file is not None:
            split_path = Path(split_file)
            split_df = pd.read_csv(split_path)
            if "index" not in split_df.columns or "split" not in split_df.columns:
                raise ValueError("split_file must contain 'index' and 'split' columns")
            train = split_df.loc[split_df["split"] == "train", "index"].astype(int).tolist()
            val = split_df.loc[split_df["split"] == "val", "index"].astype(int).tolist()
            test = split_df.loc[split_df["split"] == "test", "index"].astype(int).tolist()
            return SplitIndices(train=train, val=val, test=test)

        # Stratified split on safety_score quintiles. With ~512 samples and a
        # continuous target, an IID split routinely yields val/test sets whose
        # mean/variance drift from train — making R² unstable. Quintile bins
        # ensure every split sees the full score range.
        scores = frame["safety_score"].to_numpy()
        try:
            bins = pd.qcut(scores, q=5, labels=False, duplicates="drop")
        except ValueError:
            bins = np.zeros(len(scores), dtype=int)

        rng = np.random.default_rng(seed)
        train: list[int] = []
        val: list[int] = []
        test: list[int] = []
        for b in np.unique(bins):
            idx = np.where(bins == b)[0]
            rng.shuffle(idx)
            n = len(idx)
            n_tr = int(round(n * train_ratio))
            n_va = int(round(n * val_ratio))
            train.extend(int(i) for i in idx[:n_tr])
            val.extend(int(i) for i in idx[n_tr : n_tr + n_va])
            test.extend(int(i) for i in idx[n_tr + n_va :])
        return SplitIndices(train=train, val=val, test=test)


def load_or_create_split_indices(
    frame: pd.DataFrame,
    split_file: Optional[str | Path] = None,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> SplitIndices:
    """Load splits from CSV or create a deterministic 70/15/15 split."""

    return SafetyDataset._load_or_create_splits(
        frame=frame,
        split_file=split_file,
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )
