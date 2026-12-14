"""Patient-indexed views and train-subset statistics without copying ECG files."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from shd.data.dataset import FastNpyEcgDataset, load_split_array
from shd.data.test_guard import authorize_test_access


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class PatientIndexedDataset(FastNpyEcgDataset):
    """Keep original split row IDs while selecting a fixed list of ECG rows."""

    def __init__(self, data_dir, split, stats, indices, aug_cfg=None):
        authorize_test_access(
            Path(data_dir) / f"MIMIC_SHD_{split}_waveforms.npy",
            caller="shd.data.patient_subset.PatientIndexedDataset",
            split=split,
        )
        if split not in {"train", "val"}:
            raise ValueError(f"Validation-only experiment cannot open split {split}")
        super().__init__(Path(data_dir), split, stats, aug_cfg=aug_cfg)
        self.row_indices = np.asarray(indices, dtype=np.int64)
        if self.row_indices.ndim != 1 or not len(self.row_indices):
            raise ValueError("A nonempty one-dimensional row index is required")
        if np.any(self.row_indices < 0) or np.any(self.row_indices >= self.length):
            raise ValueError("Row index outside original split")
        if len(np.unique(self.row_indices)) != len(self.row_indices):
            raise ValueError("Duplicate rows in patient subset")

    def __len__(self):
        return len(self.row_indices)

    def __getitem__(self, index):
        return super().__getitem__(int(self.row_indices[index]))

    def __getitems__(self, indices):
        return super().__getitems__(self.row_indices[np.asarray(indices, dtype=np.int64)].tolist())


def subset_normalization_stats(data_dir, indices, *, seed=0, waveform_samples=10_000):
    """Use the existing normalization formula, fitted only to T_expert rows."""
    data_dir = Path(data_dir)
    indices = np.asarray(indices, dtype=np.int64)
    tab = np.asarray(load_split_array(data_dir, "train", "tabular_features", mmap=True)[indices], dtype=np.float32)
    median = np.nanmedian(tab, axis=0).astype(np.float64)
    imputed = np.where(np.isnan(tab), median, tab)
    mean, std = imputed.mean(axis=0), imputed.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    waves = load_split_array(data_dir, "train", "waveforms", mmap=True)
    rng = np.random.default_rng(seed)
    sampled = np.sort(rng.choice(indices, min(waveform_samples, len(indices)), replace=False))
    total = np.zeros(12, dtype=np.float64)
    square = np.zeros(12, dtype=np.float64)
    count = 0
    for start in range(0, len(sampled), 64):
        x = waves[sampled[start:start + 64], 0].astype(np.float64) * 1000.0
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite waveform in normalization sample")
        total += x.sum(axis=(0, 1))
        square += np.square(x).sum(axis=(0, 1))
        count += x.shape[0] * x.shape[1]
    wave_mean = total / count
    wave_std = np.sqrt(np.maximum(square / count - np.square(wave_mean), 1e-6))
    labels = np.asarray(load_split_array(data_dir, "train", "labels", mmap=True)[indices])
    positives, negatives = (labels == 1).sum(axis=0), (labels == 0).sum(axis=0)
    weight = np.divide(negatives, positives, out=np.ones_like(negatives, dtype=np.float64), where=positives > 0).clip(1, 100)
    stats = {"tabular_median": median.tolist(), "tabular_mean": mean.tolist(),
             "tabular_std": std.tolist(), "waveform_mean": wave_mean.tolist(),
             "waveform_std": wave_std.tolist(), "waveform_scale": 1000.0,
             "pos_weight": weight.tolist()}
    if not all(np.isfinite(value).all() for value in stats.values()):
        raise ValueError("Nonfinite normalization statistic")
    return stats, sampled


def multilabel_patient_partition(labels, *, fraction=0.15, seed=2026):
    """Deterministic iterative two-fold stratification with exact patient counts."""
    labels = np.asarray(labels, dtype=bool)
    n, k = labels.shape
    rng = np.random.default_rng(seed)
    capacities = np.array([n - round(n * fraction), round(n * fraction)], dtype=np.int64)
    remaining_capacity = capacities.copy()
    desired = capacities[:, None] / n * labels.sum(axis=0)[None, :]
    assignment = np.full(n, -1, dtype=np.int8)
    remaining = np.ones(n, dtype=bool)
    while remaining.any():
        counts = labels[remaining].sum(axis=0)
        nonzero = np.flatnonzero(counts)
        if not len(nonzero):
            for row in rng.permutation(np.flatnonzero(remaining)):
                fold = int(rng.choice(2, p=remaining_capacity / remaining_capacity.sum()))
                assignment[row] = fold
                remaining_capacity[fold] -= 1
            break
        rare = int(nonzero[np.argmin(counts[nonzero])])
        for row in rng.permutation(np.flatnonzero(remaining & labels[:, rare])):
            possible = np.flatnonzero(remaining_capacity > 0)
            wanted = desired[possible, rare]
            possible = possible[wanted == wanted.max()]
            if len(possible) > 1:
                possible = possible[remaining_capacity[possible] == remaining_capacity[possible].max()]
            fold = int(rng.choice(possible))
            assignment[row] = fold
            remaining[row] = False
            remaining_capacity[fold] -= 1
            desired[fold, labels[row]] -= 1
    if np.any(assignment < 0) or np.any(remaining_capacity):
        raise AssertionError("Patient partition did not fill exact capacities")
    return assignment
