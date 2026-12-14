#!/usr/bin/env python3
"""Prepare Module D deconfounded Track 2 manifests (zero-G tabular controls & 1-baseline-ECG strict G selection)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.cluster import MiniBatchKMeans

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.which_deployment_and_transfer.prepare_allocation_manifests import (
    BUDGET_SEEDS,
    RARE4_IDX,
    _rows_from_patients,
    _sqrt_quotas,
)
from shd.constants import LABEL_COLUMNS
from shd.data.test_guard import verify_test_locks
from shd.utils.paths import get_path

DECONFOUNDED_STRATEGIES = (
    "tab6_clinical_all_ecg",
    "tab6_kmeans_all_ecg",
    "g150_1ecg_strict",
    "g_embed_1ecg_strict",
    "g150_1ecg_upto3ecg",
    "g_embed_1ecg_upto3ecg",
)


def _select_upto3(pt_rows: list[np.ndarray], pts: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    parts = [
        pt_rows[int(p)] if len(pt_rows[int(p)]) <= 3 else np.sort(rng.choice(pt_rows[int(p)], size=3, replace=False))
        for p in pts
    ]
    return np.sort(np.concatenate(parts).astype(np.int64))


def main() -> None:
    locks_dir = get_path("checkpoints", "governance_locks")
    verify_test_locks(locks_dir)

    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    m_dir = runs_dir / "manifests"
    cache_dir = runs_dir / "shared_g_cache"
    out_dir = runs_dir / "track2_deconfounded" / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)

    expert_idx = np.load(m_dir / "expert_indices.npy").astype(np.int64)
    train_map = pd.read_csv(m_dir / "train_row_map.csv", usecols=["row_index_in_split", "patient_key"], dtype={"patient_key": str})
    train_labels = np.load(m_dir / "train_labels.npy")
    raw_tr_tab = np.load(m_dir / "train_tabular_raw.npy").astype(np.float32)

    exp_df = train_map.iloc[expert_idx].copy()
    exp_df["orig_row"] = expert_idx
    patients = np.array(sorted(exp_df["patient_key"].unique()), dtype=object)
    n_total = len(patients)
    assert n_total == 30161
    pt_to_pos = {p: i for i, p in enumerate(patients)}
    row_pt_pos = exp_df["patient_key"].map(pt_to_pos).to_numpy(dtype=np.int64)

    exp_y = train_labels[expert_idx] > 0.5
    pt_y = np.zeros((n_total, len(LABEL_COLUMNS)), dtype=np.int64)
    for j in range(len(LABEL_COLUMNS)):
        pt_y[row_pt_pos[exp_y[:, j]], j] = 1

    pt_rows: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(n_total)]
    for pk, grp in exp_df.groupby("patient_key", sort=False):
        pt_rows[pt_to_pos[pk]] = np.sort(grp["orig_row"].to_numpy(dtype=np.int64))

    # Map each patient's single baseline ECG (first sorted index row) to expert cache
    first_row = np.array([int(pt_rows[p][0]) for p in range(n_total)], dtype=np.int64)
    pos_map = np.full(int(expert_idx.max()) + 1, -1, dtype=np.int64)
    pos_map[expert_idx] = np.arange(len(expert_idx), dtype=np.int64)
    first_exp_pos = pos_map[first_row]
    assert (first_exp_pos >= 0).all()
    np.testing.assert_array_equal(expert_idx[first_exp_pos], first_row)

    # Zero-G tabular arrays strictly from single baseline ECG
    tab_first = raw_tr_tab[first_row]  # cols: sex, vr, pr, qrs, qtc, age
    tab_med = np.nanmedian(tab_first, axis=0)
    tab_imp = np.where(np.isnan(tab_first), tab_med, tab_first)
    tab_std = (tab_imp - tab_imp.mean(axis=0, keepdims=True)) / np.maximum(tab_imp.std(axis=0, keepdims=True), 1e-6)

    sex, vr, pr, qrs, qtc, age = [tab_first[:, k] for k in range(6)]
    tab6_strata = np.full(n_total, 7, dtype=np.int64)
    conds = [
        np.isfinite(qrs) & (qrs >= 120.0),
        np.isfinite(qtc) & (qtc >= 470.0),
        np.isfinite(pr) & ((pr >= 200.0) | (pr < 120.0)),
        np.isfinite(vr) & ((vr >= 100.0) | (vr <= 50.0)),
        np.isfinite(age) & (age >= 75.0),
        np.isfinite(age) & (age >= 65.0) & np.isfinite(sex) & (sex >= 0.5),
        np.isfinite(age) & (age >= 60.0),
    ]
    for pi in range(n_total):
        for s_idx, c in enumerate(conds):
            if c[pi]:
                tab6_strata[pi] = s_idx
                break
    tab6_counts = np.bincount(tab6_strata, minlength=8)
    print("tab6_clinical strata counts (0..7):", tab6_counts.tolist(), flush=True)

    # G150 & G embedding strictly on single baseline ECG (no repeat-visit max/mean)
    g150_probs = expit(np.load(cache_dir / "expert_g150_logits.npy").astype(np.float32))[first_exp_pos]
    g_emb_1ecg = np.load(cache_dir / "expert_g_pooled.npy").astype(np.float32)[first_exp_pos]
    g_emb_1ecg /= np.maximum(np.linalg.norm(g_emb_1ecg, axis=1, keepdims=True), 1e-8)

    pheno_scores = np.column_stack([
        np.maximum(g150_probs[:, 15], g150_probs[:, 131]),
        np.maximum(g150_probs[:, 5], g150_probs[:, 32]),
        g150_probs[:, [20, 62, 89, 112, 52, 75, 84, 85]].max(axis=1),
        np.maximum(g150_probs[:, 11], g150_probs[:, 82]),
        np.maximum(g150_probs[:, 26], g150_probs[:, 63]),
        g150_probs[:, [13, 60, 74, 12, 17, 24, 40, 54, 61, 87, 132]].max(axis=1),
    ])
    pheno_z = (pheno_scores - pheno_scores.mean(axis=0, keepdims=True)) / np.maximum(pheno_scores.std(axis=0, keepdims=True), 1e-6)
    g150_1ecg_strata = np.where(
        pheno_z.max(axis=1) >= 1.0,
        pheno_z.argmax(axis=1),
        np.where(g150_probs[:, 0] >= 0.5, 6, 7),
    )
    g150_1ecg_counts = np.bincount(g150_1ecg_strata, minlength=8)
    print("G150 1-ECG strata counts (0..7):", g150_1ecg_counts.tolist(), flush=True)

    summary_rows: list[dict[str, Any]] = []
    for n, seeds in BUDGET_SEEDS.items():
        for d, seed in enumerate(seeds):
            # 1) tab6_clinical_all_ecg
            q_tc = _sqrt_quotas(tab6_counts, n)
            rng_tc = np.random.default_rng(seed + 60000)
            pts_tc = np.sort(np.concatenate([
                rng_tc.choice(np.flatnonzero(tab6_strata == k), size=int(q_tc[k]), replace=False)
                for k in range(8) if q_tc[k] > 0
            ]))
            rows_tc = _rows_from_patients(pt_rows, pts_tc)

            # 2) tab6_kmeans_all_ecg
            cl_tk = MiniBatchKMeans(n_clusters=30, random_state=seed, batch_size=2048, n_init=10).fit_predict(tab_std)
            q_tk = _sqrt_quotas(np.bincount(cl_tk, minlength=30), n)
            rng_tk = np.random.default_rng(seed + 70000)
            pts_tk = np.sort(np.concatenate([
                rng_tk.choice(np.flatnonzero(cl_tk == k), size=int(q_tk[k]), replace=False)
                for k in range(30) if q_tk[k] > 0
            ]))
            rows_tk = _rows_from_patients(pt_rows, pts_tk)

            # 3 & 5) g150_1ecg_strict + g150_1ecg_upto3ecg
            q_g1 = _sqrt_quotas(g150_1ecg_counts, n)
            rng_g1 = np.random.default_rng(seed + 80000)
            pts_g1 = np.sort(np.concatenate([
                rng_g1.choice(np.flatnonzero(g150_1ecg_strata == k), size=int(q_g1[k]), replace=False)
                for k in range(8) if q_g1[k] > 0
            ]))
            rows_g1_strict = np.sort(first_row[pts_g1])
            rows_g1_upto3 = _select_upto3(pt_rows, pts_g1, seed + 20000)

            # 4 & 6) g_embed_1ecg_strict + g_embed_1ecg_upto3ecg
            cl_gk = MiniBatchKMeans(n_clusters=30, random_state=seed, batch_size=2048, n_init=10).fit_predict(g_emb_1ecg)
            q_gk = _sqrt_quotas(np.bincount(cl_gk, minlength=30), n)
            rng_gk = np.random.default_rng(seed + 90000)
            pts_gk = np.sort(np.concatenate([
                rng_gk.choice(np.flatnonzero(cl_gk == k), size=int(q_gk[k]), replace=False)
                for k in range(30) if q_gk[k] > 0
            ]))
            rows_gk_strict = np.sort(first_row[pts_gk])
            rows_gk_upto3 = _select_upto3(pt_rows, pts_gk, seed + 20000)

            strat_map = {
                "tab6_clinical_all_ecg": (pts_tc, rows_tc, "zero_G_tabular_control"),
                "tab6_kmeans_all_ecg": (pts_tk, rows_tk, "zero_G_tabular_control"),
                "g150_1ecg_strict": (pts_g1, rows_g1_strict, "strict_1ecg_deconfounded"),
                "g_embed_1ecg_strict": (pts_gk, rows_gk_strict, "strict_1ecg_deconfounded"),
                "g150_1ecg_upto3ecg": (pts_g1, rows_g1_upto3, "upto3ecg_deconfounded"),
                "g_embed_1ecg_upto3ecg": (pts_gk, rows_gk_upto3, "upto3ecg_deconfounded"),
            }
            for sname, (sel_pts, sel_rows, tier) in strat_map.items():
                assert len(sel_pts) == n and len(np.unique(sel_pts)) == n
                np.save(out_dir / f"N{n}_{sname}_draw{d}_indices.npy", sel_rows)
                sub_pt_y = pt_y[sel_pts]
                rare4_union_pts = int(sub_pt_y[:, list(RARE4_IDX)].any(axis=1).sum())
                summary_rows.append({
                    "N_patients": int(n),
                    "strategy": sname,
                    "tier": tier,
                    "uses_echo_labels_to_select": False,
                    "draw": int(d),
                    "seed": int(seed),
                    "n_ecgs": int(len(sel_rows)),
                    "ecgs_per_patient": float(len(sel_rows) / n),
                    "rare4_any_pos_patients": rare4_union_pts,
                    **{f"pt_pos_{lbl}": int(sub_pt_y[:, j].sum()) for j, lbl in enumerate(LABEL_COLUMNS)},
                })

    pd.DataFrame(summary_rows).to_csv(out_dir / "deconfounded_cohort_yield_per_draw.csv", index=False)
    manifest = {
        "pool": "T_expert",
        "pool_patients": int(n_total),
        "tab6_strata_counts": tab6_counts.tolist(),
        "g150_1ecg_strata_counts": g150_1ecg_counts.tolist(),
        "test_accessed": False,
        "strategies": list(DECONFOUNDED_STRATEGIES),
    }
    (out_dir / "manifest_summary.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    verify_test_locks(locks_dir)
    print(f"Prepared {len(summary_rows)} Track 2 deconfounded manifests -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
