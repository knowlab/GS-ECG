#!/usr/bin/env python3
"""Generate Stage 0 v2 training manifests in runs_v2/manifests/ without touching test data."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shd.constants import LABEL_COLUMNS, NUM_TABULAR_FEATURES
from shd.data.patient_subset import subset_normalization_stats
from shd.utils.paths import get_path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    manifests_src = get_path("processed", "mimic_iv_ext_shd_manifests")
    split_dir = get_path("processed", "mimic_iv_ext_shd_splits")
    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    out_dir = runs_dir / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)

    copy_names = (
        "expert_indices.npy",
        "fusion_indices.npy",
        "train_row_map.csv",
        "val_row_map.csv",
        "train_labels.npy",
        "val_labels.npy",
        "train_tabular_raw.npy",
        "val_tabular_raw.npy",
    )
    for name in copy_names:
        src = manifests_src / name
        dst = out_dir / name
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copy2(src, dst)

    expert_indices = np.load(out_dir / "expert_indices.npy")
    fusion_indices = np.load(out_dir / "fusion_indices.npy")
    train_labels = np.load(out_dir / "train_labels.npy")
    val_labels = np.load(out_dir / "val_labels.npy")
    train_tab = np.load(out_dir / "train_tabular_raw.npy")
    val_tab = np.load(out_dir / "val_tabular_raw.npy")

    train_map = pd.read_csv(out_dir / "train_row_map.csv", dtype={"patient_key": str})
    val_map = pd.read_csv(out_dir / "val_row_map.csv", dtype={"patient_key": str})

    # Verify index and patient-disjoint integrity across T_expert, T_fusion, and val
    n_train = len(train_labels)
    assert len(train_map) == n_train == len(train_tab)
    assert train_labels.shape == (n_train, len(LABEL_COLUMNS))
    assert train_tab.shape == (n_train, NUM_TABULAR_FEATURES)
    assert np.intersect1d(expert_indices, fusion_indices).size == 0
    assert len(expert_indices) + len(fusion_indices) == n_train
    assert np.array_equal(np.sort(np.concatenate([expert_indices, fusion_indices])), np.arange(n_train))
    assert len(expert_indices) == 162256 and len(fusion_indices) == 28606

    val_indices = np.arange(len(val_labels), dtype=np.int64)
    np.save(out_dir / "val_indices.npy", val_indices)
    assert len(val_map) == len(val_labels) == len(val_tab) == 7603

    expert_pts = set(train_map.iloc[expert_indices]["patient_key"])
    fusion_pts = set(train_map.iloc[fusion_indices]["patient_key"])
    val_pts = set(val_map["patient_key"])
    assert len(expert_pts) == 30161 and len(fusion_pts) == 5322 and len(val_pts) == 7603
    assert not (expert_pts & fusion_pts)
    assert not (expert_pts & val_pts)
    assert not (fusion_pts & val_pts)

    # Recompute normalization statistics strictly on v2 T_expert
    stats, sampled_indices = subset_normalization_stats(
        split_dir, expert_indices, seed=0, waveform_samples=10_000
    )
    assert len(sampled_indices) == 10_000
    assert np.intersect1d(sampled_indices, fusion_indices).size == 0
    assert np.all(np.isin(sampled_indices, expert_indices))
    assert all(np.all(np.isfinite(v)) for v in stats.values())

    np.save(out_dir / "normalization_sample_indices.npy", sampled_indices)
    stats_meta = {
        **stats,
        "computed_on": "v2_T_expert",
        "expert_ecgs": int(len(expert_indices)),
        "expert_patients": int(len(expert_pts)),
        "fusion_ecgs": int(len(fusion_indices)),
        "fusion_patients": int(len(fusion_pts)),
        "val_ecgs": int(len(val_indices)),
        "val_patients": int(len(val_pts)),
        "waveform_stats_samples": int(len(sampled_indices)),
        "sample_seed": 0,
        "created_london": datetime.now(ZoneInfo("Europe/London")).isoformat(),
    }
    (out_dir / "normalization_stats.json").write_text(
        json.dumps(stats_meta, indent=2) + "\n", encoding="utf-8"
    )

    # Record SHA256s of all files in runs_v2/manifests/
    checksum_lines = []
    manifest_records = []
    for path in sorted(p for p in out_dir.iterdir() if p.is_file() and p.name not in {"SHA256SUMS", "manifest_summary.json"}):
        digest = sha256_file(path)
        checksum_lines.append(f"{digest}  {path.name}")
        info = {"file": path.name, "path": str(path), "bytes": path.stat().st_size, "sha256": digest}
        if path.suffix == ".npy":
            arr = np.load(path, mmap_mode="r")
            info["shape"] = list(arr.shape)
            info["dtype"] = str(arr.dtype)
        manifest_records.append(info)

    (out_dir / "SHA256SUMS").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    summary = {
        "created_london": datetime.now(ZoneInfo("Europe/London")).isoformat(),
        "manifests_dir": str(out_dir),
        "test_accessed": False,
        "counts": {
            "train_ecgs": int(n_train),
            "T_expert_ecgs": int(len(expert_indices)),
            "T_expert_patients": int(len(expert_pts)),
            "T_fusion_ecgs": int(len(fusion_indices)),
            "T_fusion_patients": int(len(fusion_pts)),
            "val_ecgs": int(len(val_indices)),
            "val_patients": int(len(val_pts)),
        },
        "files": manifest_records,
    }
    (out_dir / "manifest_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary["counts"], indent=2), flush=True)


if __name__ == "__main__":
    main()
