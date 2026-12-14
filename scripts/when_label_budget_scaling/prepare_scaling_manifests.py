#!/usr/bin/env python3
"""Create Track 1 low-data patient manifests and strictly nested 5-fold patient-grouped CV splits."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shd.constants import LABEL_COLUMNS, SHD_LABEL_IDX
from shd.data.test_guard import verify_test_locks
from shd.utils.paths import get_path

BUDGETS = {
    100: [101, 102, 103, 104, 105],
    300: [301, 302, 303, 304, 305],
    1000: [1001, 1002, 1003],
    3000: [3001, 3002, 3003],
    10000: [10001, 10002, 10003],
}


def main() -> None:
    locks_dir = get_path("checkpoints", "governance_locks")
    verify_test_locks(locks_dir)

    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    m_dir = runs_dir / "manifests"
    out_dir = runs_dir / "track1_low_data" / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)

    expert_idx = np.load(m_dir / "expert_indices.npy").astype(np.int64)
    train_map = pd.read_csv(m_dir / "train_row_map.csv", usecols=["row_index_in_split", "patient_key"], dtype={"patient_key": str})
    train_labels = np.load(m_dir / "train_labels.npy")
    exp_df = train_map.iloc[expert_idx].copy()
    exp_df["orig_row"] = expert_idx

    patients = np.array(sorted(exp_df["patient_key"].unique()), dtype=object)
    assert len(patients) == 30161
    pt_to_pos = {p: i for i, p in enumerate(patients)}
    row_pt_pos = exp_df["patient_key"].map(pt_to_pos).to_numpy()
    exp_y = train_labels[expert_idx] > 0.5
    pt_y = np.zeros((len(patients), len(LABEL_COLUMNS)), dtype=np.int64)
    for j in range(len(LABEL_COLUMNS)):
        pt_y[row_pt_pos[exp_y[:, j]], j] = 1

    pt_rows: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(len(patients))]
    for pk, grp in exp_df.groupby("patient_key", sort=False):
        pt_rows[pt_to_pos[pk]] = np.sort(grp["orig_row"].to_numpy(dtype=np.int64))

    summary_rows = []
    for n, seeds in BUDGETS.items():
        for draw, seed in enumerate(seeds):
            rng = np.random.default_rng(seed)
            chosen_pos = np.sort(rng.choice(len(patients), size=n, replace=False))
            assert len(set(chosen_pos.tolist())) == n

            all_rows = np.sort(np.concatenate([pt_rows[p] for p in chosen_pos]))
            np.save(out_dir / f"n{n}_draw{draw}_indices.npy", all_rows)

            # 5-fold patient-grouped CV stratified by patient SHD status inside these n patients
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            sub_shd = pt_y[chosen_pos, SHD_LABEL_IDX]
            oof_union = []
            for f, (tr_i, va_i) in enumerate(skf.split(chosen_pos, sub_shd)):
                tr_pts = chosen_pos[tr_i]
                va_pts = chosen_pos[va_i]
                assert set(tr_pts.tolist()).isdisjoint(va_pts.tolist())
                tr_rows = np.sort(np.concatenate([pt_rows[p] for p in tr_pts]))
                va_rows = np.sort(np.concatenate([pt_rows[p] for p in va_pts]))
                assert set(tr_rows.tolist()).isdisjoint(va_rows.tolist())
                np.save(out_dir / f"n{n}_draw{draw}_fold{f}_train_indices.npy", tr_rows)
                np.save(out_dir / f"n{n}_draw{draw}_fold{f}_oof_indices.npy", va_rows)
                oof_union.append(va_rows)
            np.testing.assert_array_equal(np.sort(np.concatenate(oof_union)), all_rows)

            row_y = train_labels[all_rows]
            sub_pt_y = pt_y[chosen_pos]
            pt_pos_counts = {lbl: int(sub_pt_y[:, j].sum()) for j, lbl in enumerate(LABEL_COLUMNS)}
            ecg_pos_counts = {lbl: int((row_y[:, j] > 0.5).sum()) for j, lbl in enumerate(LABEL_COLUMNS)}
            low_pos_labels = [lbl for lbl, c in pt_pos_counts.items() if c < 2]
            summary_rows.append(
                {
                    "n_patients": int(n),
                    "draw": int(draw),
                    "seed": int(seed),
                    "n_ecgs": int(len(all_rows)),
                    "patient_pos_counts": pt_pos_counts,
                    "ecg_pos_counts": ecg_pos_counts,
                    "lt2_positive_patient_labels": low_pos_labels,
                    "indices_sha256": hashlib.sha256((out_dir / f"n{n}_draw{draw}_indices.npy").read_bytes()).hexdigest(),
                }
            )

    manifest = {
        "pool": "T_expert",
        "pool_patients": int(len(patients)),
        "pool_ecgs": int(len(expert_idx)),
        "budgets": BUDGETS,
        "draws": summary_rows,
        "test_accessed": False,
    }
    (out_dir / "manifest_summary.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    verify_test_locks(locks_dir)
    print(f"Created {len(summary_rows)} low-data patient manifests + 5-fold CV splits -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
