#!/usr/bin/env python3
"""Prepare Track 2 patient-budget label allocation manifests (N = 300, 1000) from T_expert."""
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

from shd.constants import LABEL_COLUMNS, SHD_LABEL_IDX
from shd.data.patient_subset import multilabel_patient_partition
from shd.data.test_guard import verify_test_locks
from shd.utils.paths import get_path

BUDGET_SEEDS = {300: [301, 302, 303, 304, 305], 1000: [1001, 1002, 1003]}
RARE4_IDX = (8, 3, 6, 7)  # EFF, AR, PR, RV (ordered roughly rarest to least rare)
STRATEGIES = (
    "random_all_ecg",
    "random_1ecg",
    "random_upto3ecg",
    "g150_phenotype_stratified",
    "g_embed_kmeans_coverage",
    "oracle_shd_stratified",
    "oracle_rare_pos_enriched",
)


def _sqrt_quotas(counts: np.ndarray, total: int) -> np.ndarray:
    """Largest-remainder integer quotas proportional to sqrt(counts), capped at counts."""
    counts = np.asarray(counts, dtype=np.int64)
    assert counts.sum() >= total
    w = np.sqrt(counts.astype(np.float64))
    w = np.where(counts > 0, w, 0.0)
    raw = w / w.sum() * total
    quotas = np.minimum(np.floor(raw).astype(np.int64), counts)
    # Give every non-empty stratum at least 1 if total >= number of non-empty strata
    nonzero = counts > 0
    if nonzero.sum() <= total:
        quotas = np.maximum(quotas, nonzero.astype(np.int64))
    while quotas.sum() > total:
        dec = np.flatnonzero(quotas > 1)
        idx = dec[np.argmax(quotas[dec])]
        quotas[idx] -= 1
    while quotas.sum() < total:
        rem = raw - quotas
        rem[quotas >= counts] = -np.inf
        idx = int(np.argmax(rem))
        quotas[idx] += 1
    assert quotas.sum() == total and np.all(quotas <= counts)
    return quotas


def _rows_from_patients(pt_rows: list[np.ndarray], pts: np.ndarray) -> np.ndarray:
    return np.sort(np.concatenate([pt_rows[int(p)] for p in pts])).astype(np.int64)


def main() -> None:
    locks_dir = get_path("checkpoints", "governance_locks")
    verify_test_locks(locks_dir)

    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    m_dir = runs_dir / "manifests"
    cache_dir = runs_dir / "shared_g_cache"
    t1_mdir = runs_dir / "track1_low_data" / "manifests"
    out_dir = runs_dir / "track2_allocation" / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)

    expert_idx = np.load(m_dir / "expert_indices.npy").astype(np.int64)
    train_map = pd.read_csv(m_dir / "train_row_map.csv", usecols=["row_index_in_split", "patient_key"], dtype={"patient_key": str})
    train_labels = np.load(m_dir / "train_labels.npy")

    exp_df = train_map.iloc[expert_idx].copy()
    exp_df["orig_row"] = expert_idx
    exp_df["exp_pos"] = np.arange(len(expert_idx), dtype=np.int64)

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
    pt_exp_pos: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(n_total)]
    for pk, grp in exp_df.groupby("patient_key", sort=False):
        pi = pt_to_pos[pk]
        pt_rows[pi] = np.sort(grp["orig_row"].to_numpy(dtype=np.int64))
        pt_exp_pos[pi] = grp["exp_pos"].to_numpy(dtype=np.int64)

    # Load frozen G caches for prospective echo-free strategies
    g150_probs = expit(np.load(cache_dir / "expert_g150_logits.npy").astype(np.float32))
    g_pooled = np.load(cache_dir / "expert_g_pooled.npy").astype(np.float32)
    assert len(g150_probs) == len(expert_idx) and len(g_pooled) == len(expert_idx)

    # Compute patient-level max G150 prob and patient-level L2-normalized mean G embedding
    pt_g150_max = np.zeros((n_total, 150), dtype=np.float32)
    np.maximum.at(pt_g150_max, row_pt_pos, g150_probs)

    pt_emb_sum = np.zeros((n_total, 1024), dtype=np.float32)
    np.add.at(pt_emb_sum, row_pt_pos, g_pooled)
    pt_counts = np.bincount(row_pt_pos, minlength=n_total).astype(np.float32)[:, None]
    pt_emb = pt_emb_sum / np.maximum(pt_counts, 1.0)
    pt_emb /= np.maximum(np.linalg.norm(pt_emb, axis=1, keepdims=True), 1e-8)

    # Build G150 8 mutually-exclusive phenotype strata (ECHO-FREE)
    # Index 0..149 matching ecgfounder_150_tasks.txt
    pheno_scores = np.column_stack([
        np.maximum(pt_g150_max[:, 15], pt_g150_max[:, 131]),  # 0: low_volt / pericarditis
        np.maximum(pt_g150_max[:, 5], pt_g150_max[:, 32]),    # 1: AF / AFL
        pt_g150_max[:, [20, 62, 89, 112, 52, 75, 84, 85]].max(axis=1),  # 2: LBBB / IVCD / paced
        np.maximum(pt_g150_max[:, 11], pt_g150_max[:, 82]),   # 3: RBBB / RVH
        np.maximum(pt_g150_max[:, 26], pt_g150_max[:, 63]),   # 4: LVH
        pt_g150_max[:, [13, 60, 74, 12, 17, 24, 40, 54, 61, 87, 132]].max(axis=1),  # 5: LAE/RAE/Infarct
    ])
    pheno_z = (pheno_scores - pheno_scores.mean(axis=0, keepdims=True)) / np.maximum(pheno_scores.std(axis=0, keepdims=True), 1e-6)
    g150_strata = np.empty(n_total, dtype=np.int64)
    best_z_idx = np.argmax(pheno_z, axis=1)
    best_z_val = np.max(pheno_z, axis=1)
    for pi in range(n_total):
        if best_z_val[pi] >= 1.0:
            g150_strata[pi] = int(best_z_idx[pi])
        elif pt_g150_max[pi, 0] >= 0.5:
            g150_strata[pi] = 6  # other abnormal ECG
        else:
            g150_strata[pi] = 7  # normal / low-risk control
    strata_counts = np.bincount(g150_strata, minlength=8)
    print("G150 patient strata counts (0..7):", strata_counts.tolist(), flush=True)

    summary_rows: list[dict[str, Any]] = []
    for n, seeds in BUDGET_SEEDS.items():
        for d, seed in enumerate(seeds):
            # 1) random_all_ecg (MUST equal Track 1 n{n}_draw{d})
            rng_base = np.random.default_rng(seed)
            base_pts = np.sort(rng_base.choice(n_total, size=n, replace=False))
            rows_all = _rows_from_patients(pt_rows, base_pts)
            t1_rows = np.load(t1_mdir / f"n{n}_draw{d}_indices.npy").astype(np.int64)
            np.testing.assert_array_equal(rows_all, t1_rows)

            # 2) random_1ecg & 3) random_upto3ecg (paired on exact same N patients)
            rng_sub = np.random.default_rng(seed + 10000)
            rows_1ecg = np.sort(np.array([int(rng_sub.choice(pt_rows[p])) for p in base_pts], dtype=np.int64))
            rng_sub3 = np.random.default_rng(seed + 20000)
            rows_3ecg = np.sort(np.concatenate([
                pt_rows[p] if len(pt_rows[p]) <= 3 else np.sort(rng_sub3.choice(pt_rows[p], size=3, replace=False))
                for p in base_pts
            ]).astype(np.int64))

            # 4) g150_phenotype_stratified (prospective echo-free)
            rng_g150 = np.random.default_rng(seed + 30000)
            q_g150 = _sqrt_quotas(strata_counts, n)
            pts_g150 = np.sort(np.concatenate([
                rng_g150.choice(np.flatnonzero(g150_strata == k), size=int(q_g150[k]), replace=False)
                for k in range(8) if q_g150[k] > 0
            ]))
            assert len(set(pts_g150.tolist())) == n
            rows_g150 = _rows_from_patients(pt_rows, pts_g150)

            # 5) g_embed_kmeans_coverage (prospective echo-free)
            km = MiniBatchKMeans(n_clusters=30, random_state=seed, batch_size=2048, n_init=10)
            cl = km.fit_predict(pt_emb)
            cl_counts = np.bincount(cl, minlength=30)
            q_km = _sqrt_quotas(cl_counts, n)
            rng_km = np.random.default_rng(seed + 40000)
            pts_km = np.sort(np.concatenate([
                rng_km.choice(np.flatnonzero(cl == k), size=int(q_km[k]), replace=False)
                for k in range(30) if q_km[k] > 0
            ]))
            assert len(set(pts_km.tolist())) == n
            rows_km = _rows_from_patients(pt_rows, pts_km)

            # 6) oracle_shd_stratified (uses echo labels via multilabel_patient_partition)
            assign = multilabel_patient_partition(pt_y > 0, fraction=n / n_total, seed=seed)
            pts_shd = np.flatnonzero(assign == 1)
            assert len(pts_shd) == n
            rows_shd = _rows_from_patients(pt_rows, pts_shd)

            # 7) oracle_rare_pos_enriched (uses echo labels: 40% rare-4 positives + 60% SHD-stratified remainder)
            rng_rare = np.random.default_rng(seed + 50000)
            target_rare = round(0.40 * n)
            picked: set[int] = set()
            # Pass 1: allocate up to target_rare // 4 per rare label, starting rarest first
            per_r = target_rare // len(RARE4_IDX)
            for idx_lbl in RARE4_IDX:
                cands = [p for p in np.flatnonzero(pt_y[:, idx_lbl] > 0).tolist() if p not in picked]
                take = min(per_r, len(cands))
                if take > 0:
                    chosen = rng_rare.choice(np.asarray(cands, dtype=np.int64), size=take, replace=False)
                    picked.update(int(x) for x in chosen)
            # Pass 2: if still < target_rare, fill from any remaining rare-4 positive patient
            if len(picked) < target_rare:
                any_rare = [p for p in np.flatnonzero(pt_y[:, list(RARE4_IDX)].any(axis=1)).tolist() if p not in picked]
                need = min(target_rare - len(picked), len(any_rare))
                if need > 0:
                    chosen = rng_rare.choice(np.asarray(any_rare, dtype=np.int64), size=need, replace=False)
                    picked.update(int(x) for x in chosen)
            # Remainder stratified on SHD among unpicked
            rem_pool = np.array([p for p in range(n_total) if p not in picked], dtype=np.int64)
            rem_need = n - len(picked)
            rem_shd = pt_y[rem_pool, SHD_LABEL_IDX]
            rem_pos = rem_pool[rem_shd == 1]
            rem_neg = rem_pool[rem_shd == 0]
            pos_take = min(len(rem_pos), round(rem_need * float(rem_shd.mean())))
            neg_take = rem_need - pos_take
            chosen_pos = rng_rare.choice(rem_pos, size=pos_take, replace=False) if pos_take > 0 else np.empty(0, dtype=np.int64)
            chosen_neg = rng_rare.choice(rem_neg, size=neg_take, replace=False) if neg_take > 0 else np.empty(0, dtype=np.int64)
            pts_rare = np.sort(np.array(sorted(picked) + chosen_pos.tolist() + chosen_neg.tolist(), dtype=np.int64))
            assert len(set(pts_rare.tolist())) == n
            rows_rare = _rows_from_patients(pt_rows, pts_rare)

            strat_map = {
                "random_all_ecg": (base_pts, rows_all, "baseline", False),
                "random_1ecg": (base_pts, rows_1ecg, "prospective_echo_free", False),
                "random_upto3ecg": (base_pts, rows_3ecg, "prospective_echo_free", False),
                "g150_phenotype_stratified": (pts_g150, rows_g150, "prospective_echo_free", False),
                "g_embed_kmeans_coverage": (pts_km, rows_km, "prospective_echo_free", False),
                "oracle_shd_stratified": (pts_shd, rows_shd, "retrospective_oracle", True),
                "oracle_rare_pos_enriched": (pts_rare, rows_rare, "retrospective_oracle", True),
            }

            for sname, (sel_pts, sel_rows, tier, uses_echo) in strat_map.items():
                assert len(sel_pts) == n and len(np.unique(sel_pts)) == n
                np.save(out_dir / f"N{n}_{sname}_draw{d}_indices.npy", sel_rows)
                sub_pt_y = pt_y[sel_pts]
                rare4_union_pts = int(sub_pt_y[:, list(RARE4_IDX)].any(axis=1).sum())
                rec = {
                    "N_patients": int(n),
                    "strategy": sname,
                    "tier": tier,
                    "uses_echo_labels_to_select": uses_echo,
                    "draw": int(d),
                    "seed": int(seed),
                    "n_ecgs": int(len(sel_rows)),
                    "ecgs_per_patient": float(len(sel_rows) / n),
                    "rare4_any_pos_patients": rare4_union_pts,
                    **{f"pt_pos_{lbl}": int(sub_pt_y[:, j].sum()) for j, lbl in enumerate(LABEL_COLUMNS)},
                }
                summary_rows.append(rec)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "allocation_cohort_yield_per_draw.csv", index=False)
    manifest = {
        "pool": "T_expert",
        "pool_patients": int(n_total),
        "g150_strata_counts": strata_counts.tolist(),
        "one_ecg_definition": "Deterministic uniform draw of 1 ECG (or <=3 ECGs) per patient from patient's T_expert ECGs (same N patients as random_all_ecg)",
        "test_accessed": False,
        "strategies": STRATEGIES,
    }
    (out_dir / "manifest_summary.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    verify_test_locks(locks_dir)
    print(f"Prepared {len(summary_rows)} Track 2 allocation manifests -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
