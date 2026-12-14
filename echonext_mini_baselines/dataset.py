"""Dataset utilities for EchoNext-Mini baselines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .constants import LABEL_COLUMNS, TABULAR_COLUMNS


@dataclass(frozen=True)
class SplitArrays:
    waveforms: np.ndarray
    tabular: np.ndarray
    labels: np.ndarray


def metadata_path(data_dir: Path) -> Path:
    return data_dir / "echonext_metadata_100k.csv"


def split_prefix(split: str) -> str:
    return f"EchoNext_{split}"


def load_metadata(data_dir: Path) -> pd.DataFrame:
    metadata = pd.read_csv(metadata_path(data_dir))
    missing_labels = [col for col in LABEL_COLUMNS if col not in metadata.columns]
    missing_tabular = [col for col in TABULAR_COLUMNS if col not in metadata.columns]
    if missing_labels or missing_tabular:
        raise ValueError(
            f"Metadata missing labels={missing_labels} tabular={missing_tabular}"
        )
    return metadata


def load_split_arrays(data_dir: Path, split: str, *, mmap: bool = True) -> SplitArrays:
    metadata = load_metadata(data_dir)
    split_meta = metadata.loc[metadata["split"] == split]
    waveforms = np.load(
        data_dir / f"{split_prefix(split)}_waveforms.npy",
        mmap_mode="r" if mmap else None,
    )
    tabular = np.load(
        data_dir / f"{split_prefix(split)}_tabular_features.npy",
        mmap_mode="r" if mmap else None,
    )
    if len(split_meta) != waveforms.shape[0] or len(split_meta) != tabular.shape[0]:
        raise ValueError(
            f"{split}: metadata={len(split_meta)} waveforms={waveforms.shape[0]} tabular={tabular.shape[0]}"
        )
    labels = split_meta[LABEL_COLUMNS].to_numpy(dtype=np.float32)
    if labels.shape[1] != len(LABEL_COLUMNS):
        raise ValueError(f"{split}: expected {len(LABEL_COLUMNS)} labels, got {labels.shape[1]}")
    if tabular.shape[1] != len(TABULAR_COLUMNS):
        raise ValueError(f"{split}: expected {len(TABULAR_COLUMNS)} tabular columns, got {tabular.shape[1]}")
    if not np.isfinite(labels).all():
        bad = np.argwhere(~np.isfinite(labels))[0].tolist()
        raise ValueError(f"{split}: labels contain NaN/inf at {bad}")
    return SplitArrays(waveforms=waveforms, tabular=tabular, labels=labels)


class EchoNextDataset(Dataset):
    """Returns (index, waveform, labels, tabular) for one EchoNext-Mini split."""

    def __init__(self, data_dir: Path, split: str):
        self.arrays = load_split_arrays(data_dir, split, mmap=True)
        self.length = int(self.arrays.waveforms.shape[0])

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        waveform = np.asarray(self.arrays.waveforms[idx], dtype=np.float32)
        tabular = np.asarray(self.arrays.tabular[idx], dtype=np.float32)
        labels = np.asarray(self.arrays.labels[idx], dtype=np.float32)
        tabular = np.nan_to_num(tabular, nan=0.0, posinf=0.0, neginf=0.0)
        return (
            torch.tensor(idx, dtype=torch.long),
            torch.from_numpy(waveform.copy()),
            torch.from_numpy(labels.copy()),
            torch.from_numpy(tabular.copy()),
        )


class EchoNextTabularDataset(Dataset):
    """Returns (index, tiny waveform placeholder, labels, tabular)."""

    def __init__(self, data_dir: Path, split: str):
        self.tabular, self.labels = load_tabular_numpy(data_dir, split)
        self.length = int(self.tabular.shape[0])
        self._waveform_placeholder = torch.zeros((1, 1, 12), dtype=torch.float32)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        tabular = np.asarray(self.tabular[idx], dtype=np.float32)
        labels = np.asarray(self.labels[idx], dtype=np.float32)
        tabular = np.nan_to_num(tabular, nan=0.0, posinf=0.0, neginf=0.0)
        return (
            torch.tensor(idx, dtype=torch.long),
            self._waveform_placeholder.clone(),
            torch.from_numpy(labels.copy()),
            torch.from_numpy(tabular.copy()),
        )


def load_tabular_numpy(data_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    metadata = load_metadata(data_dir)
    split_meta = metadata.loc[metadata["split"] == split]
    tabular = np.load(data_dir / f"{split_prefix(split)}_tabular_features.npy", mmap_mode=None)
    if len(split_meta) != tabular.shape[0]:
        raise ValueError(f"{split}: metadata={len(split_meta)} tabular={tabular.shape[0]}")
    if tabular.shape[1] != len(TABULAR_COLUMNS):
        raise ValueError(f"{split}: expected {len(TABULAR_COLUMNS)} tabular columns, got {tabular.shape[1]}")
    x = np.asarray(tabular, dtype=np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    y = split_meta[LABEL_COLUMNS].to_numpy(dtype=np.float32)
    if not np.isfinite(y).all():
        bad = np.argwhere(~np.isfinite(y))[0].tolist()
        raise ValueError(f"{split}: labels contain NaN/inf at {bad}")
    return x, y
