"""Guarded mmap dataset and objectives for MIMIC-IV-Ext-SHD."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from shd.constants import LABEL_COLUMNS, TABULAR_COLUMNS
from shd.data.test_guard import authorize_test_access
from shd.training.losses import masked_bce_with_logits
from shd.training.metrics import compute_metrics, metric_summary
from shd.utils.paths import get_path


class V6MimicDataset(Dataset):
    """Guarded mmap-backed dataset over runs_v2/manifests and split_outputs_v2."""

    def __init__(
        self,
        split: str,
        *,
        manifests_dir: Path | None = None,
        split_outputs_dir: Path | None = None,
        stats_path: Path | None = None,
        indices: np.ndarray | None = None,
        limit: int = 0,
        tabular_columns: list[str] | None = None,
    ):
        if split not in {"expert", "fusion", "val", "test"}:
            raise ValueError(f"Unsupported split: {split!r}")
        self.split = split
        original = "train" if split in {"expert", "fusion"} else split
        self.original_split = original

        m_dir = Path(manifests_dir) if manifests_dir is not None else (get_path("checkpoints", "mimic_iv_ext_shd") / "manifests")
        s_dir = Path(split_outputs_dir) if split_outputs_dir is not None else get_path("processed", "mimic_iv_ext_shd_splits")

        self._w_path = s_dir / f"MIMIC_SHD_{original}_waveforms.npy"
        authorize_test_access(self._w_path, caller="shd.v6.dataset.V6MimicDataset", split=split)

        if not self._w_path.exists():
            raise FileNotFoundError(self._w_path)

        if indices is not None:
            rows = np.asarray(indices, dtype=np.int64)
        else:
            rows = np.load(m_dir / f"{split}_indices.npy")
            rows = np.asarray(rows, dtype=np.int64)
        if limit and limit > 0:
            rows = rows[:limit]
        self.rows = rows

        # Small label & tabular arrays are loaded directly into RAM (safe; <= 10 MB)
        labels_path = m_dir / f"{original}_labels.npy"
        tab_path = m_dir / f"{original}_tabular_raw.npy"
        authorize_test_access(labels_path, caller="shd.v6.dataset.V6MimicDataset", split=split)
        self._labels = np.asarray(np.load(labels_path), dtype=np.float32)

        st_path = Path(stats_path) if stats_path is not None else (m_dir / "normalization_stats.json")
        stats = json.loads(st_path.read_text(encoding="utf-8"))
        self.stats = stats

        self.wav_mean = np.asarray(stats["waveform_mean"], dtype=np.float32)
        self.wav_std = np.asarray(stats["waveform_std"], dtype=np.float32)
        self.wav_scale = np.float32(stats["waveform_scale"])

        tab_med = np.asarray(stats["tabular_median"], dtype=np.float32)
        tab_mean = np.asarray(stats["tabular_mean"], dtype=np.float32)
        tab_std = np.asarray(stats["tabular_std"], dtype=np.float32)
        if tabular_columns is None:
            raw_tab = np.asarray(np.load(tab_path), dtype=np.float32)
            self._tabular = ((np.where(np.isnan(raw_tab), tab_med, raw_tab) - tab_mean) / tab_std).astype(np.float32)
        else:
            # Keep the original input shape and supply constants for the removed fields.
            keep = [TABULAR_COLUMNS.index(column) for column in tabular_columns]
            self._tabular = np.zeros((len(self._labels), len(TABULAR_COLUMNS)), dtype=np.float32)
            if keep:
                raw_tab = np.asarray(np.load(tab_path, mmap_mode="r")[:, keep], dtype=np.float32)
                imputed = np.where(np.isnan(raw_tab), tab_med[keep], raw_tab)
                self._tabular[:, keep] = (imputed - tab_mean[keep]) / tab_std[keep]
        self._wave_mmap: np.ndarray | None = None

    def _waveforms(self) -> np.ndarray:
        if self._wave_mmap is None:
            authorize_test_access(self._w_path, caller="shd.v6.dataset.V6MimicDataset._waveforms", split=self.split)
            self._wave_mmap = np.load(self._w_path, mmap_mode="r")
        return self._wave_mmap

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_wave_mmap"] = None
        return state

    def __len__(self) -> int:
        return int(len(self.rows))

    def __getitem__(self, index: int):
        rows, waves, labels, tabs = self.__getitems__([int(index)])
        return rows[0], waves[0], labels[0], tabs[0]

    def __getitems__(self, indices: list[int]):
        idx = self.rows[np.asarray(indices, dtype=np.int64)]
        if len(idx) == 0:
            return (
                torch.empty((0,), dtype=torch.long),
                torch.empty((0, 1, 5000, 12), dtype=torch.float32),
                torch.empty((0, len(LABEL_COLUMNS)), dtype=torch.float32),
                torch.empty((0, self._tabular.shape[1]), dtype=torch.float32),
            )
        mmap = self._waveforms()
        if np.all(idx[1:] == idx[:-1] + 1):
            waves = np.array(mmap[int(idx[0]) : int(idx[-1]) + 1], dtype=np.float32, copy=True)
        else:
            waves = np.array(mmap[idx], dtype=np.float32, copy=True)
        waves *= self.wav_scale
        waves -= self.wav_mean
        waves /= self.wav_std
        return (
            torch.from_numpy(idx.copy()),
            torch.from_numpy(waves),
            torch.from_numpy(self._labels[idx].copy()),
            torch.from_numpy(self._tabular[idx].copy()),
        )


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def _batch_collate(batch: Any):
    if isinstance(batch, tuple) and len(batch) == 4 and isinstance(batch[0], torch.Tensor):
        return batch
    return torch.utils.data.dataloader.default_collate(batch)


def make_v6_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int = 2026,
    num_workers: int = 2,
    prefetch_factor: int = 2,
    pin_memory: bool | None = None,
) -> DataLoader:
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=gen,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        persistent_workers=(num_workers > 0),
        pin_memory=pin_memory,
        collate_fn=_batch_collate,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        drop_last=False,
    )


def v6_objective(
    logits: torch.Tensor,
    labels: torch.Tensor,
    loss_config: dict[str, Any],
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    kind = loss_config["kind"]
    z = logits.float()
    y = labels.float()
    if kind == "bce":
        base = F.binary_cross_entropy_with_logits(z, y)
    elif kind == "weighted_bce":
        base = masked_bce_with_logits(z, y, pos_weight=pos_weight)
    else:
        raise ValueError(f"Unsupported loss kind: {kind!r}")

    ranking_weight = float(loss_config.get("ranking_weight", 0.0) or 0.0)
    if not ranking_weight:
        return base

    values = []
    for j in range(z.shape[1] - 1):  # 10 component labels, excluding composite SHD
        pos = z[y[:, j] > 0.5, j]
        neg = z[y[:, j] <= 0.5, j]
        if pos.numel() and neg.numel():
            values.append(F.softplus(neg[None, :] - pos[:, None]).mean())
    ranking = torch.stack(values).mean() if values else z.sum() * 0.0
    return base + ranking_weight * ranking


def metrics_v6(labels: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    return metric_summary(compute_metrics(labels, probs, LABEL_COLUMNS), LABEL_COLUMNS)


class V6TabularOnlyDataset(Dataset):
    """Lightweight tabular-only dataset for TabularMLP (never reads 43 GB waveforms)."""

    def __init__(
        self,
        split: str,
        *,
        manifests_dir: Path | None = None,
        stats_path: Path | None = None,
        indices: np.ndarray | None = None,
        limit: int = 0,
    ):
        if split not in {"expert", "fusion", "val", "test"}:
            raise ValueError(f"Unsupported split: {split!r}")
        self.split = split
        original = "train" if split in {"expert", "fusion"} else split
        m_dir = Path(manifests_dir) if manifests_dir is not None else (get_path("checkpoints", "mimic_iv_ext_shd") / "manifests")
        labels_path = m_dir / f"{original}_labels.npy"
        tab_path = m_dir / f"{original}_tabular_raw.npy"
        authorize_test_access(labels_path, caller="shd.v6.dataset.V6TabularOnlyDataset", split=split)

        if indices is not None:
            rows = np.asarray(indices, dtype=np.int64)
        else:
            rows = np.asarray(np.load(m_dir / f"{split}_indices.npy"), dtype=np.int64)
        if limit and limit > 0:
            rows = rows[:limit]
        self.rows = rows

        self._labels = np.asarray(np.load(labels_path), dtype=np.float32)
        st_path = Path(stats_path) if stats_path is not None else (m_dir / "normalization_stats.json")
        stats = json.loads(st_path.read_text(encoding="utf-8"))
        self.stats = stats

        raw_tab = np.asarray(np.load(tab_path), dtype=np.float32)
        tab_med = np.asarray(stats["tabular_median"], dtype=np.float32)
        tab_mean = np.asarray(stats["tabular_mean"], dtype=np.float32)
        tab_std = np.asarray(stats["tabular_std"], dtype=np.float32)
        self._tabular = ((np.where(np.isnan(raw_tab), tab_med, raw_tab) - tab_mean) / tab_std).astype(np.float32)
        self._dummy_wave = torch.zeros((1, 1, 1), dtype=torch.float32)

    def __len__(self) -> int:
        return int(len(self.rows))

    def __getitem__(self, index: int):
        row = int(self.rows[int(index)])
        return (
            torch.tensor(row, dtype=torch.long),
            self._dummy_wave,
            torch.from_numpy(self._labels[row].copy()),
            torch.from_numpy(self._tabular[row].copy()),
        )

    def __getitems__(self, indices: list[int]):
        idx = self.rows[np.asarray(indices, dtype=np.int64)]
        return (
            torch.from_numpy(idx.copy()),
            torch.zeros((len(idx), 1, 1, 1), dtype=torch.float32),
            torch.from_numpy(self._labels[idx].copy()),
            torch.from_numpy(self._tabular[idx].copy()),
        )


# Canonical manuscript-aligned aliases
MimicExtShdDataset = V6MimicDataset
MimicTabularOnlyDataset = V6TabularOnlyDataset
make_split_loader = make_v6_loader
metrics_summary = metrics_v6
predictor_objective = v6_objective
