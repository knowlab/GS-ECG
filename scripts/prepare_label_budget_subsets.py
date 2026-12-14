#!/usr/bin/env python3
"""Create strictly nested P2 patient-stratified subsets within v2 T_expert."""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shd.constants import LABEL_COLUMNS
from shd.data.patient_subset import multilabel_patient_partition
from shd.utils.paths import get_path


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    m_dir = get_path("checkpoints", "mimic_iv_ext_shd") / "manifests"
    expert_idx = np.load(m_dir / "expert_indices.npy")
    train_map = pd.read_csv(m_dir / "train_row_map.csv", dtype={"patient_key": str})
    train_labels = np.load(m_dir / "train_labels.npy")

    exp_df = train_map.iloc[expert_idx].copy()
    exp_df["orig_row"] = expert_idx

    # Deterministic patient ordering + patient-level multi-label OR matrix
    patients = np.array(sorted(exp_df["patient_key"].unique()), dtype=object)
    pt_to_pos = {p: i for i, p in enumerate(patients)}
    row_pt_pos = exp_df["patient_key"].map(pt_to_pos).to_numpy()
    exp_y = train_labels[expert_idx] > 0.5
    pt_y = np.zeros((len(patients), len(LABEL_COLUMNS)), dtype=bool)
    for j in range(len(LABEL_COLUMNS)):
        pos_pts = row_pt_pos[exp_y[:, j]]
        pt_y[pos_pts, j] = True

    n_total = len(patients)
    assert n_total == 30161

    # Nested top-down stratification: 25% -> 10% -> 5% -> 1% of T_expert patients
    # multilabel_patient_partition puts round(N * fraction) patients into fold 1.
    target_counts = {
        25: round(n_total * 0.25),  # 7540
        10: round(n_total * 0.10),  # 3016
        5: round(n_total * 0.05),   # 1508
        1: round(n_total * 0.01),   # 302
    }

    current_pos = np.arange(n_total, dtype=np.int64)
    selected_pts: dict[int, set[str]] = {}
    summary_fractions: dict[str, dict] = {}

    # Also build pt -> row indices lookup once
    pt_rows: dict[str, np.ndarray] = {}
    for pk, grp in exp_df.groupby("patient_key", sort=False):
        pt_rows[pk] = np.sort(grp["orig_row"].to_numpy(dtype=np.int64))

    for pct in (25, 10, 5, 1):
        target_n = target_counts[pct]
        frac = target_n / len(current_pos)
        assign = multilabel_patient_partition(pt_y[current_pos], fraction=frac, seed=2026)
        chosen_pos = current_pos[assign == 1]
        assert len(chosen_pos) == target_n
        chosen_pks = set(patients[chosen_pos].tolist())
        selected_pts[pct] = chosen_pks

        row_indices = np.sort(np.concatenate([pt_rows[pk] for pk in sorted(chosen_pks)]))
        out_npy = m_dir / f"scaling_{pct}pct_indices.npy"
        np.save(out_npy, row_indices)

        sub_y = train_labels[row_indices]
        label_pos = {col: int((sub_y[:, j] == 1).sum()) for j, col in enumerate(LABEL_COLUMNS)}
        zero_pos_labels = [col for col, cnt in label_pos.items() if cnt == 0]
        summary_fractions[f"{pct}pct"] = {
            "percent": pct,
            "patients": int(len(chosen_pks)),
            "ecgs": int(len(row_indices)),
            "file": out_npy.name,
            "sha256": sha256_file(out_npy),
            "label_positives": label_pos,
            "zero_positive_labels": zero_pos_labels,
        }
        current_pos = chosen_pos

    # Assert strict nesting S_1 subset S_5 subset S_10 subset S_25 subset T_expert
    assert selected_pts[1] <= selected_pts[5] <= selected_pts[10] <= selected_pts[25] <= set(patients.tolist())
    r1, r5, r10, r25 = [set(np.load(m_dir / f"scaling_{p}pct_indices.npy").tolist()) for p in (1, 5, 10, 25)]
    assert r1 <= r5 <= r10 <= r25 <= set(expert_idx.tolist())

    doc = {
        "created_london": datetime.now(ZoneInfo("Europe/London")).isoformat(),
        "seed": 2026,
        "normalization_stats_reused": str(m_dir / "normalization_stats.json"),
        "nested_verified": True,
        "T_expert_patients": n_total,
        "T_expert_ecgs": int(len(expert_idx)),
        "subsets": summary_fractions,
    }
    (m_dir / "scaling_subsets_summary.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {"patients": v["patients"], "ecgs": v["ecgs"], "zero_pos": v["zero_positive_labels"]} for k, v in summary_fractions.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
