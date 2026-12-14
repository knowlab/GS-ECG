"""Unified dataset and normalization-stats utilities for MIMIC-SHD splits.

Split files are expected as NumPy .npy arrays (preferred) or HDF5 files:
    <data_dir>/MIMIC_SHD_{split}_waveforms.npy        (N, 1, 5000, 12)
    <data_dir>/MIMIC_SHD_{split}_tabular_features.npy  (N, 6)
    <data_dir>/MIMIC_SHD_{split}_labels.npy            (N, 11)
    <data_dir>/MIMIC_SHD_{split}.h5                    (legacy fallback)
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from shd.data.test_guard import authorize_test_access


@dataclass
class AugConfig:
    """ECG training-time augmentation configuration.

    All augmentations operate on the z-score normalised waveform (shape
    (1, 5000, 12)) and are applied independently per sample.

    Presets
    -------
    AugConfig.light()  – amplitude scale + noise
    AugConfig.medium() – light + baseline wander
    AugConfig.full()   – medium + lead dropout
    """

    # Amplitude scaling: multiply waveform by U(scale_lo, scale_hi)
    scale_lo: float = 0.85
    scale_hi: float = 1.15
    # Gaussian noise: add N(0, sigma), sigma ~ U(noise_lo, noise_hi)
    noise_lo: float = 0.01
    noise_hi: float = 0.04
    # Baseline wander: sinusoidal drift added per lead independently
    # wander_amp > 0 enables; amplitude drawn from U(0, wander_amp)
    # frequency drawn from U(wander_flo, wander_fhi) Hz (assumes 500 Hz ECG)
    wander_amp: float = 0.0
    wander_flo: float = 0.05
    wander_fhi: float = 0.50
    # Lead dropout: zero one randomly chosen lead with probability lead_drop_p
    lead_drop_p: float = 0.0

    @classmethod
    def light(cls) -> "AugConfig":
        return cls()

    @classmethod
    def medium(cls) -> "AugConfig":
        return cls(wander_amp=0.12)

    @classmethod
    def full(cls) -> "AugConfig":
        return cls(wander_amp=0.12, lead_drop_p=0.20)


def _augment(waveform: np.ndarray, aug: AugConfig, rng: np.random.Generator) -> np.ndarray:
    """Apply random augmentations to a single normalised waveform (1, T, L)."""
    waveform = waveform.copy()
    T, L = waveform.shape[1], waveform.shape[2]

    # Amplitude scaling
    waveform *= rng.uniform(aug.scale_lo, aug.scale_hi)

    # Gaussian noise
    sigma = rng.uniform(aug.noise_lo, aug.noise_hi)
    waveform += rng.standard_normal(waveform.shape).astype(np.float32) * sigma

    # Baseline wander (per-lead sinusoid)
    if aug.wander_amp > 0.0:
        t = np.linspace(0.0, T / 500.0, T, endpoint=False, dtype=np.float32)
        for lead in range(L):
            amp = rng.uniform(0.0, aug.wander_amp)
            freq = rng.uniform(aug.wander_flo, aug.wander_fhi)
            phase = rng.uniform(0.0, 2.0 * np.pi)
            waveform[0, :, lead] += amp * np.sin(2.0 * np.pi * freq * t + phase)

    # Lead dropout
    if aug.lead_drop_p > 0.0 and rng.random() < aug.lead_drop_p:
        waveform[:, :, int(rng.integers(0, L))] = 0.0

    return waveform


def _npy_path(data_dir: Path, split: str, key: str) -> Path:
    return data_dir / f"MIMIC_SHD_{split}_{key}.npy"


def _h5_path(data_dir: Path, split: str) -> Path:
    return data_dir / f"MIMIC_SHD_{split}.h5"


def _has_npy(data_dir: Path, split: str) -> bool:
    keys = ("waveforms", "tabular_features", "labels")
    return all(_npy_path(data_dir, split, k).exists() for k in keys)


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def load_split_array(data_dir: Path, split: str, key: str, *, mmap: bool = False) -> np.ndarray:
    authorize_test_access(_npy_path(data_dir, split, key), caller="shd.data.dataset.load_split_array", split=split)
    if _has_npy(data_dir, split):
        return np.load(_require(_npy_path(data_dir, split, key)), mmap_mode="r" if mmap else None)
    with h5py.File(_require(_h5_path(data_dir, split)), "r") as h5:
        return np.asarray(h5[key], dtype=np.float32)


def compute_or_load_stats(
    data_dir: Path,
    output_dir: Path,
    *,
    waveform_scale: float = 1000.0,
    waveform_stats_samples: int = 10_000,
    stats_batch_size: int = 128,
    seed: int = 0,
    rank: int = 0,
    recompute: bool = False,
) -> dict[str, Any]:
    stats_path = output_dir / "normalization_stats.json"
    if stats_path.exists() and not recompute:
        with stats_path.open() as f:
            return json.load(f)

    if rank != 0:
        while not stats_path.exists():
            time.sleep(2)
        with stats_path.open() as f:
            return json.load(f)

    output_dir.mkdir(parents=True, exist_ok=True)
    tabular = np.asarray(load_split_array(data_dir, "train", "tabular_features"), dtype=np.float32)
    tabular_median = np.nanmedian(tabular, axis=0).astype(np.float64)
    tabular_imputed = np.where(np.isnan(tabular), tabular_median, tabular)
    tabular_mean = tabular_imputed.mean(axis=0).astype(np.float64)
    tabular_std = tabular_imputed.std(axis=0).astype(np.float64)
    tabular_std = np.where(tabular_std < 1e-6, 1.0, tabular_std)

    rng = np.random.default_rng(seed)
    waveforms = load_split_array(data_dir, "train", "waveforms", mmap=True)
    n = waveforms.shape[0]
    sample_n = n if waveform_stats_samples <= 0 else min(waveform_stats_samples, n)
    indices = np.sort(rng.choice(n, size=sample_n, replace=False))

    total = np.zeros(12, dtype=np.float64)
    total_sq = np.zeros(12, dtype=np.float64)
    count = 0
    for start in range(0, len(indices), stats_batch_size):
        batch_idx = indices[start : start + stats_batch_size]
        x = waveforms[batch_idx, 0, :, :].astype(np.float64) * waveform_scale
        total += x.sum(axis=(0, 1))
        total_sq += np.square(x).sum(axis=(0, 1))
        count += x.shape[0] * x.shape[1]

    waveform_mean = total / count
    waveform_std = np.sqrt(np.maximum(total_sq / count - np.square(waveform_mean), 1e-6))

    labels = np.asarray(load_split_array(data_dir, "train", "labels"), dtype=np.float32)
    positives = np.nansum(labels == 1, axis=0)
    negatives = np.nansum(labels == 0, axis=0)
    pos_weight = np.divide(
        negatives, positives,
        out=np.ones_like(negatives, dtype=np.float64),
        where=positives > 0,
    ).clip(1.0, 100.0)

    stats: dict[str, Any] = {
        "tabular_median": tabular_median.tolist(),
        "tabular_mean": tabular_mean.tolist(),
        "tabular_std": tabular_std.tolist(),
        "waveform_mean": waveform_mean.tolist(),
        "waveform_std": waveform_std.tolist(),
        "waveform_scale": waveform_scale,
        "pos_weight": pos_weight.tolist(),
    }
    tmp = stats_path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(stats, f, indent=2)
    os.replace(tmp, stats_path)
    return stats


class NpyEcgDataset(Dataset):
    """Returns (idx, waveform, labels, tabular) tensors for one split."""

    def __init__(
        self,
        data_dir: Path,
        split: str,
        stats: dict[str, Any],
        aug_cfg: AugConfig | None = None,
    ):
        authorize_test_access(_npy_path(data_dir, split, "waveforms"), caller="shd.data.dataset.NpyEcgDataset", split=split)
        self._w_path = str(_require(_npy_path(data_dir, split, "waveforms")))
        self._t_path = str(_require(_npy_path(data_dir, split, "tabular_features")))
        self._l_path = str(_require(_npy_path(data_dir, split, "labels")))
        self._w: np.ndarray | None = None
        self._t: np.ndarray | None = None
        self._l: np.ndarray | None = None
        length_arr = np.load(self._w_path, mmap_mode="r")
        self.length = int(length_arr.shape[0])
        self._set_stats(stats)
        self.aug_cfg = aug_cfg
        self._aug_rng: np.random.Generator | None = None

    def _set_stats(self, stats: dict[str, Any]) -> None:
        self.tab_median = np.asarray(stats["tabular_median"], dtype=np.float32)
        self.tab_mean = np.asarray(stats["tabular_mean"], dtype=np.float32)
        self.tab_std = np.asarray(stats["tabular_std"], dtype=np.float32)
        self.wav_mean = np.asarray(stats["waveform_mean"], dtype=np.float32)
        self.wav_std = np.asarray(stats["waveform_std"], dtype=np.float32)
        self.wav_scale = np.float32(stats["waveform_scale"])

    def __getstate__(self) -> dict[str, Any]:
        s = self.__dict__.copy()
        s["_w"] = s["_t"] = s["_l"] = None
        s["_aug_rng"] = None  # RNG is re-seeded per worker after fork
        return s

    def _rng(self) -> np.random.Generator:
        if self._aug_rng is None:
            worker_info = torch.utils.data.get_worker_info()
            seed = int.from_bytes(os.urandom(8), "little")
            if worker_info is not None:
                # XOR with worker id so each worker gets a distinct stream
                seed ^= worker_info.id * 0x9E3779B97F4A7C15
            self._aug_rng = np.random.default_rng(seed & 0xFFFFFFFFFFFFFFFF)
        return self._aug_rng

    def _arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._w is None:
            self._w = np.load(self._w_path, mmap_mode="r")
        if self._t is None:
            self._t = np.load(self._t_path, mmap_mode="r")
        if self._l is None:
            self._l = np.load(self._l_path, mmap_mode="r")
        return self._w, self._t, self._l

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        w, t, l = self._arrays()
        waveform = (np.asarray(w[idx], np.float32) * self.wav_scale - self.wav_mean) / self.wav_std
        if self.aug_cfg is not None:
            waveform = _augment(waveform, self.aug_cfg, self._rng())
        tabular = np.asarray(t[idx], np.float32)
        tabular = np.where(np.isnan(tabular), self.tab_median, tabular)
        tabular = (tabular - self.tab_mean) / self.tab_std
        labels = np.asarray(l[idx], np.float32)
        return (
            torch.tensor(idx, dtype=torch.long),
            torch.from_numpy(waveform.copy()),
            torch.from_numpy(labels.copy()),
            torch.from_numpy(tabular.copy()),
        )


class FastNpyEcgDataset(NpyEcgDataset):
    """Batched __getitems__ for contiguous index reads."""

    def __getitems__(
        self, indices: list[int]
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        idx = np.asarray(indices, dtype=np.int64)
        if len(idx) == 0:
            return []
        w, t, l = self._arrays()
        if np.all(idx[1:] == idx[:-1] + 1):
            s, e = int(idx[0]), int(idx[-1]) + 1
            waveforms = np.asarray(w[s:e], np.float32)
            tabular = np.asarray(t[s:e], np.float32)
            labels = np.asarray(l[s:e], np.float32)
        else:
            order = np.argsort(idx)
            rev = np.empty_like(order)
            rev[order] = np.arange(len(order))
            waveforms = np.asarray(w[idx[order]], np.float32)[rev]
            tabular = np.asarray(t[idx[order]], np.float32)[rev]
            labels = np.asarray(l[idx[order]], np.float32)[rev]

        waveforms = (waveforms * self.wav_scale - self.wav_mean) / self.wav_std
        if self.aug_cfg is not None:
            rng = self._rng()
            waveforms = np.stack([_augment(waveforms[k], self.aug_cfg, rng) for k in range(len(idx))])
        tabular = np.where(np.isnan(tabular), self.tab_median, tabular)
        tabular = (tabular - self.tab_mean) / self.tab_std
        return [
            (
                torch.tensor(int(i), dtype=torch.long),
                torch.from_numpy(waveforms[k].copy()),
                torch.from_numpy(labels[k].copy()),
                torch.from_numpy(tabular[k].copy()),
            )
            for k, i in enumerate(idx)
        ]


def make_split_dataset(
    data_dir: Path,
    split: str,
    stats: dict[str, Any],
    aug_cfg: AugConfig | None = None,
) -> FastNpyEcgDataset:
    return FastNpyEcgDataset(data_dir, split, stats, aug_cfg=aug_cfg)
