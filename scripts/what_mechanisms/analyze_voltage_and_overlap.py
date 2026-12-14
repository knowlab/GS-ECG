#!/usr/bin/env python3
"""Step 4: Unified statistical engine for Panels A-C (Task 6), Panel D (Tasks 2 & 5), Panel E (Tasks 3 & 5), and Task 4 closure.

Uses cache-friendly transposed (N, B) vectorization + Linux fork multiprocessing (24 workers)
with exact (<1e-12) parity verification against shd.v6.metrics_and_bootstrap.eval_member_bootstrap.
Produces all publication CSVs under reports_v2/core_fig_ade/ with zero test-split access.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as student_t
from sklearn.metrics import average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.what_mechanisms.common import (  # noqa: E402
    CONCEPT_CLINICAL_TARGETS,
    CONCEPT_ORDER,
    EN_TO_11_IDX,
    K,
    REPORTS_ROOT,
    RUNS_ROOT,
    SHORT_LABELS,
    assert_test_seal,
    logit_clip,
    logit_equal_fusion,
)
from shd.experiments.reviewer_multiseed import dependent_pair_metrics, mixed_seed_metrics  # noqa: E402
from shd.utils.paths import get_path  # noqa: E402
from shd.protocol.metrics_and_bootstrap import (  # noqa: E402
    DISTINCT_PAIRS,
    eval_member_bootstrap,
    prepare_ranks,
    summarize_ci,
)

MIMIC_BUDGETS = {100: 5, 300: 5, 1000: 3, 3000: 3, 10000: 3, 30161: 3}
EN_BUDGETS = {100: 3, 300: 3, 1000: 3, 3000: 3, 10000: 3, 26218: 3}
SEEDS = (2026, 2027, 2028)
DGR_PAIRS = ((0, 1), (0, 2), (1, 2))
N_WORKERS = 24

REQUIRED_ABC_METHODS = {
    "S", "G_echo", "G_FT",
    "S_x2_raw_equal", "S_x2_logit_equal",
    "GS_raw_equal", "GS_logit_equal",
    "G_echo_x2_raw_equal", "G_echo_x2_logit_equal",
    "GS_cached_logit_equal", "GS_cached_raw_equal",
    "S_x2_distinct_raw", "S_x2_distinct_logit",
}

_PANEL_E_KEYS = (
    "rho_G_S", "rho_GFT_S", "rho_S_S2",
    "cond_logOR_G_given_S", "cond_logOR_S_given_G",
    "fn_rescue_by_G", "fn_rescue_by_GS", "err_rescue_by_GS", "net_err_red_by_GS",
)

# Shared copy-on-write state populated immediately before fork Pool creation
_G_STATE: dict[str, Any] = {}


def _fast_auc(y: np.ndarray, score: np.ndarray) -> float:
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _batch_weighted_auc_T(y: np.ndarray, score: np.ndarray, W_T: np.ndarray) -> np.ndarray:
    """Exact tie-aware weighted AUROC across B bootstrap columns W_T: (M, B) -> (B,)."""
    order = np.argsort(score, kind="mergesort")
    so = score[order]
    yo = y[order].astype(np.float64)
    Wo = W_T[order, :]  # (M, B) contiguous row gathers
    pos_w = Wo * yo[:, None]
    neg_w = Wo * (1.0 - yo[:, None])

    diff = np.empty(len(so), dtype=bool)
    diff[0] = True
    diff[1:] = so[1:] != so[:-1]
    if not np.all(diff):
        starts = np.flatnonzero(diff)
        pos_g = np.add.reduceat(pos_w, starts, axis=0)
        neg_g = np.add.reduceat(neg_w, starts, axis=0)
    else:
        pos_g, neg_g = pos_w, neg_w

    neg_cum = np.cumsum(neg_g, axis=0)
    neg_before = neg_cum - neg_g
    concordant = np.sum(pos_g * (neg_before + 0.5 * neg_g), axis=0)
    denom = pos_g.sum(axis=0) * neg_g.sum(axis=0)
    return np.where(denom > 0, concordant / np.maximum(denom, 1e-30), np.nan)


def _batch_weighted_rank_metrics_T(
    ranks: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None],
    pc_T: np.ndarray,
    chunk_size: int = 128,
) -> np.ndarray:
    """Cache-friendly transposed (N, B) exact replica of weighted_rank_metrics -> (B, 2*K + 2)."""
    n_labels = len(ranks)
    n_boot = pc_T.shape[1]
    out = np.full((n_boot, 2 * n_labels + 2), np.nan, dtype=np.float64)

    for b0 in range(0, n_boot, chunk_size):
        b1 = min(n_boot, b0 + chunk_size)
        W_chunk = np.ascontiguousarray(pc_T[:, b0:b1])  # (N, bc) ~7.8 MB for bc=128
        bc = b1 - b0
        aurocs = np.full((bc, n_labels), np.nan, dtype=np.float64)
        auprcs = np.full((bc, n_labels), np.nan, dtype=np.float64)

        for k, entry in enumerate(ranks):
            if entry is None:
                continue
            rows, targets, ends = entry
            w = W_chunk[rows, :]  # (N_v, bc) contiguous row copies
            tp = np.cumsum(w * targets[:, None], axis=0)[ends, :]
            all_counts = np.cumsum(w, axis=0)[ends, :]
            positives = tp[-1, :]
            negatives = all_counts[-1, :] - positives
            valid = (positives > 0.0) & (negatives > 0.0)
            if not np.any(valid):
                continue

            precision = np.divide(tp, all_counts, out=np.zeros_like(tp, dtype=np.float64), where=all_counts > 0)
            # AUPRC: sum((tp[i] - tp[i-1]) * precision[i]) / positives
            ap_num = tp[0, :] * precision[0, :]
            if tp.shape[0] > 1:
                ap_num = ap_num + np.sum((tp[1:, :] - tp[:-1, :]) * precision[1:, :], axis=0)
            ap_v = ap_num / np.maximum(positives, 1e-30)

            # AUROC: trapezoid(tp/pos, fp/neg)
            fp = all_counts - tp
            au_num = 0.5 * tp[0, :] * fp[0, :]
            if tp.shape[0] > 1:
                au_num = au_num + np.sum(0.5 * (tp[:-1, :] + tp[1:, :]) * (fp[1:, :] - fp[:-1, :]), axis=0)
            au_v = au_num / np.maximum(positives * negatives, 1e-30)

            auprcs[:, k] = np.where(valid, ap_v, np.nan)
            aurocs[:, k] = np.where(valid, au_v, np.nan)

        all_au_ok = np.all(np.isfinite(aurocs), axis=1)
        all_ap_ok = np.all(np.isfinite(auprcs), axis=1)
        out[b0:b1, :n_labels] = aurocs
        out[b0:b1, n_labels : 2 * n_labels] = auprcs
        out[b0:b1, 2 * n_labels] = np.where(all_au_ok, np.mean(aurocs, axis=1), np.nan)
        out[b0:b1, 2 * n_labels + 1] = np.where(all_ap_ok, np.mean(auprcs, axis=1), np.nan)
    return out


def _eval_member_fast_T(
    labels: np.ndarray,
    plist: list[np.ndarray],
    pc_T: np.ndarray,
    sc: np.ndarray,
    is_pair_ensemble: bool = False,
) -> dict[str, Any]:
    n_members = len(plist)
    k_labels = labels.shape[1]
    n_boot = pc_T.shape[1]
    ones_T = np.ones((labels.shape[0], 1), dtype=np.float64)

    member_point = np.full((n_members, 2 * k_labels + 2), np.nan, dtype=np.float64)
    member_boot = np.full((n_members, n_boot, 2 * k_labels + 2), np.nan, dtype=np.float64)

    for m_idx, p in enumerate(plist):
        ranks = prepare_ranks(labels, p)
        member_point[m_idx] = _batch_weighted_rank_metrics_T(ranks, ones_T, chunk_size=1)[0]
        member_boot[m_idx] = _batch_weighted_rank_metrics_T(ranks, pc_T, chunk_size=128)

    if n_members == 1:
        boot_combined = member_boot[0]
    elif is_pair_ensemble:
        assert n_members == len(DISTINCT_PAIRS)
        boot_combined = dependent_pair_metrics(member_boot, DISTINCT_PAIRS, sc)
    else:
        boot_combined = mixed_seed_metrics(member_boot, sc)

    point_mean = np.nanmean(member_point, axis=0) if np.all(np.isfinite(member_point)) else np.mean(member_point, axis=0)
    point_sd = (
        np.std(member_point, axis=0, ddof=1)
        if n_members > 1
        else np.full(2 * k_labels + 2, np.nan, dtype=np.float64)
    )
    return {
        "member_point": member_point,
        "point_mean": point_mean,
        "point_sd": point_sd,
        "boot_combined": boot_combined,
        "member_boot_mean_pat": np.mean(member_boot, axis=0),
    }


def _fit_cond_logreg_2f(y: np.ndarray, z_s: np.ndarray, z_g: np.ndarray, w: np.ndarray | None = None) -> tuple[float, float]:
    """Exact 2-feature logistic regression Y ~ 1 + b_s * z_s + b_g * z_g via damped 3x3 Newton-IRLS."""
    y64 = y.astype(np.float64)
    w64 = np.ones(len(y), dtype=np.float64) if w is None else w.astype(np.float64)
    w_sum = float(w64.sum())
    py = float((w64 * y64).sum())
    if w_sum <= 0 or py <= 0 or (w_sum - py) <= 0:
        return float("nan"), float("nan")
    X = np.column_stack([np.ones(len(y), dtype=np.float64), z_s.astype(np.float64), z_g.astype(np.float64)])
    reg_mat = np.diag([0.0, 1e-6, 1e-6])
    beta = np.array([math.log(py / (w_sum - py)), 0.0, 0.0], dtype=np.float64)
    for _ in range(12):
        eta = np.clip(X @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        grad = (X.T @ (w64 * (p - y64))) / w_sum + reg_mat @ beta
        if float(np.max(np.abs(grad))) < 1e-9:
            break
        wt = w64 * np.maximum(p * (1.0 - p), 1e-12)
        H = (X.T @ (wt[:, None] * X)) / w_sum + reg_mat
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        beta = beta - step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return float(beta[1]), float(beta[2])


def _load_mimic_predictions(protocol: str) -> tuple[np.ndarray, dict[int, dict[str, list[np.ndarray]]]]:
    m_dir = PROJECT_ROOT / "manifests_v2"
    val_y = np.load(m_dir / "val_labels.npy").astype(np.float32)
    t1_dir = PROJECT_ROOT / "runs_v2/track1_low_data"
    strict_lo = PROJECT_ROOT / "runs_v2/track1_strict_internal"
    strict_hi = RUNS_ROOT / "strict_runs"
    t4_dir = RUNS_ROOT / "task4_g_amp" / "strict"
    p0_dir = PROJECT_ROOT / "runs_v2/p0_core"

    preds: dict[int, dict[str, list[np.ndarray]]] = {}
    for n, nd in MIMIC_BUDGETS.items():
        bm: dict[str, list[np.ndarray]] = {
            m: [] for m in (
                "S", "S2", "G_echo", "G_FT",
                "S_x2_raw_equal", "S_x2_logit_equal",
                "GS_raw_equal", "GS_logit_equal",
            )
        }
        if protocol == "strict":
            bm["G_echo_cached_base"] = []
            bm["G_echo2_cached_base"] = []
            bm["G_echo_x2_raw_equal"] = []
            bm["G_echo_x2_logit_equal"] = []
            bm["GS_cached_logit_equal"] = []
            bm["GS_cached_raw_equal"] = []
            bm["G_echo_amp12"] = []
            bm["G_echo_amp12_direct"] = []

        for d in range(nd):
            if protocol == "strict":
                if n <= 3000:
                    base = strict_lo / f"n{n}_draw{d}" / "fold0"
                elif n == 10000:
                    base = strict_hi / f"n10000_draw{d}" / "fold0"
                else:
                    base = strict_hi / f"n30161_draw{d}" / "tfusion_es"
                ps = np.load(base / "S" / "heldout_val_probs.npy").astype(np.float32)
                ps2 = np.load(base / "S2" / "heldout_val_probs.npy").astype(np.float32)
                pg = np.load(base / "G_echo" / "heldout_val_probs.npy").astype(np.float32)
                pft = np.load(base / "G_FT" / "heldout_val_probs.npy").astype(np.float32)

                pg_cb = np.load(t4_dir / f"n{n}_draw{d}" / "G_echo_base" / "heldout_val_probs.npy").astype(np.float32)
                pg_cb2 = np.load(t4_dir / f"n{n}_draw{d}" / "G_echo2_base" / "heldout_val_probs.npy").astype(np.float32)
                pg_amp = np.load(t4_dir / f"n{n}_draw{d}" / "G_echo_amp12_p99p1" / "heldout_val_probs.npy").astype(np.float32)
                pg_amp_dir = np.load(t4_dir / f"n{n}_draw{d}" / "G_echo_amp12_direct" / "heldout_val_probs.npy").astype(np.float32)
                bm["G_echo_cached_base"].append(pg_cb)
                bm["G_echo2_cached_base"].append(pg_cb2)
                bm["G_echo_x2_raw_equal"].append((0.5 * pg_cb + 0.5 * pg_cb2).astype(np.float32))
                bm["G_echo_x2_logit_equal"].append(logit_equal_fusion(pg_cb, pg_cb2))
                bm["GS_cached_logit_equal"].append(logit_equal_fusion(pg_cb, ps))
                bm["GS_cached_raw_equal"].append((0.5 * pg_cb + 0.5 * ps).astype(np.float32))
                bm["G_echo_amp12"].append(pg_amp)
                bm["G_echo_amp12_direct"].append(pg_amp_dir)
            else:
                if n < 30161:
                    base = t1_dir / f"n{n}_draw{d}"
                    ps = np.load(base / "S" / "val_probs.npy").astype(np.float32)
                    ps2 = np.load(base / "S2" / "val_probs.npy").astype(np.float32)
                    pg = np.load(base / "G_echo" / "val_probs.npy").astype(np.float32)
                    pft = np.load(base / "G_FT" / "val_probs.npy").astype(np.float32)
                else:
                    s_seed = SEEDS[d]
                    s2_seed = SEEDS[(d + 1) % 3]
                    ps = np.load(p0_dir / f"DGRNet_seed{s_seed}" / "val_probs.npy").astype(np.float32)
                    ps2 = np.load(p0_dir / f"DGRNet_seed{s2_seed}" / "val_probs.npy").astype(np.float32)
                    pg = np.load(p0_dir / f"ECGFounder-Frozen_seed{s_seed}" / "val_probs.npy").astype(np.float32)
                    pft = np.load(p0_dir / f"ECGFounder-FT_seed{s_seed}" / "val_probs.npy").astype(np.float32)

            for arr in (ps, ps2, pg, pft):
                assert arr.shape == val_y.shape and np.isfinite(arr).all()
            bm["S"].append(ps)
            bm["S2"].append(ps2)
            bm["G_echo"].append(pg)
            bm["G_FT"].append(pft)
            bm["S_x2_raw_equal"].append((0.5 * ps + 0.5 * ps2).astype(np.float32))
            bm["S_x2_logit_equal"].append(logit_equal_fusion(ps, ps2))
            bm["GS_raw_equal"].append((0.5 * pg + 0.5 * ps).astype(np.float32))
            bm["GS_logit_equal"].append(logit_equal_fusion(pg, ps))

        if n == 30161:
            bm["S_x2_distinct_raw"] = [(0.5 * bm["S"][a] + 0.5 * bm["S"][b]).astype(np.float32) for a, b in DGR_PAIRS]
            bm["S_x2_distinct_logit"] = [logit_equal_fusion(bm["S"][a], bm["S"][b]) for a, b in DGR_PAIRS]
        preds[n] = bm
    return val_y, preds


def _load_echonext_predictions() -> tuple[np.ndarray, dict[int, dict[str, list[np.ndarray]]]]:
    en_data = get_path("processed", "echonext_mini")
    en_runs = get_path("checkpoints", "echonext_mini")
    t3_dir = PROJECT_ROOT / "runs_v2/track3_echonext_gen/recipe_runs"

    meta_all = pd.read_csv(en_data / "echonext_metadata_100k.csv")
    va_meta = meta_all[meta_all["split"] == "val"].reset_index(drop=True)
    del meta_all
    from shd.constants import LABEL_COLUMNS
    y10 = va_meta[LABEL_COLUMNS[:-1]].to_numpy(dtype=np.float32)
    y_shd = np.max(y10, axis=1, keepdims=True)
    va_y11 = np.concatenate([y10, y_shd], axis=1)
    assert va_y11.shape == (4626, 11)

    preds: dict[int, dict[str, list[np.ndarray]]] = {}
    for n, nd in EN_BUDGETS.items():
        bm: dict[str, list[np.ndarray]] = {
            m: [] for m in ("S", "S2", "G_echo", "G_FT", "S_x2_raw_equal", "S_x2_logit_equal", "GS_raw_equal", "GS_logit_equal")
        }
        for d in range(nd):
            if n < 26218:
                dd = t3_dir / f"n{n}_draw{d}"
                ps = np.load(dd / "S" / "val_probs_11lbl.npy").astype(np.float32)
                ps2 = np.load(dd / "S2" / "val_probs_11lbl.npy").astype(np.float32)
                pg = np.load(dd / "G_echo" / "val_probs_11lbl.npy").astype(np.float32)
                pft = np.load(dd / "G_FT" / "val_probs_11lbl.npy").astype(np.float32)
            else:
                s_seed = SEEDS[d]
                s2_seed = SEEDS[(d + 1) % 3]
                ps = np.load(en_runs / f"trials/DGRNET_seed{s_seed}/val_probs.npy")[:, EN_TO_11_IDX].astype(np.float32)
                ps2 = np.load(en_runs / f"trials/DGRNET_seed{s2_seed}/val_probs.npy")[:, EN_TO_11_IDX].astype(np.float32)
                pg = np.load(en_runs / f"trials/FROZEN_seed{s_seed}/val_probs.npy")[:, EN_TO_11_IDX].astype(np.float32)
                pft = np.load(en_runs / f"trials/FT_lr1e-4_ema0995_seed{s_seed}/val_probs.npy")[:, EN_TO_11_IDX].astype(np.float32)
            assert ps.shape == va_y11.shape
            bm["S"].append(ps)
            bm["S2"].append(ps2)
            bm["G_echo"].append(pg)
            bm["G_FT"].append(pft)
            bm["S_x2_raw_equal"].append((0.5 * ps + 0.5 * ps2).astype(np.float32))
            bm["S_x2_logit_equal"].append(logit_equal_fusion(ps, ps2))
            bm["GS_raw_equal"].append((0.5 * pg + 0.5 * ps).astype(np.float32))
            bm["GS_logit_equal"].append(logit_equal_fusion(pg, ps))
        preds[n] = bm
    return va_y11, preds


def _interpolate_crossover(ns: np.ndarray, diffs: np.ndarray) -> float:
    """Log-linear interpolated n* where S - G crosses from < 0 to >= 0 (sustained to final point)."""
    if np.all(diffs >= 0):
        return float(ns[0])
    if diffs[-1] < 0:
        return float("inf")
    neg_idx = np.flatnonzero(diffs < 0)
    i = int(neg_idx[-1])
    if i >= len(ns) - 1:
        return float("inf")
    d0, d1 = float(diffs[i]), float(diffs[i + 1])
    if d1 <= d0:
        return float(ns[i + 1])
    frac = -d0 / (d1 - d0)
    log_n = math.log10(float(ns[i])) + frac * (math.log10(float(ns[i + 1])) - math.log10(float(ns[i])))
    return float(10.0 ** log_n)


def _dual_ci_contrast(
    res_a: dict[str, Any],
    res_b: dict[str, Any],
    col: int,
    n_draws: int,
    is_distinct_pair_b: bool = False,
) -> dict[str, Any]:
    """Return both joint patient x draw bootstrap 95% CI and small-R Welch-Satterthwaite t-calibrated 95% CI."""
    point_delta = float(res_a["point_mean"][col] - res_b["point_mean"][col])
    joint_diff = res_a["boot_combined"][:, col] - res_b["boot_combined"][:, col]
    j_ci = summarize_ci(joint_diff)

    if (not is_distinct_pair_b) and res_a["member_point"].shape[0] == n_draws and res_b["member_point"].shape[0] == n_draws:
        per_draw_delta = res_a["member_point"][:, col] - res_b["member_point"][:, col]
        s_draw = float(np.std(per_draw_delta, ddof=1)) if n_draws > 1 else 0.0
        v_draw = (s_draw ** 2) / n_draws if n_draws > 1 else 0.0
        pat_boot_mean = res_a["member_boot_mean_pat"][:, col] - res_b["member_boot_mean_pat"][:, col]
        v_pat = float(np.var(pat_boot_mean, ddof=1))
        v_tot = v_pat + v_draw
        se_tot = math.sqrt(max(v_tot, 1e-18))
        denom = ((v_draw ** 2) / max(n_draws - 1, 1)) + ((v_pat ** 2) / max(len(pat_boot_mean) - 1, 1))
        df_eff = min(1000.0, max(float(n_draws - 1), (v_tot ** 2) / max(denom, 1e-30)))
        t_crit = float(student_t.ppf(0.975, df_eff))
        t_lo = point_delta - t_crit * se_tot
        t_hi = point_delta + t_crit * se_tot
    else:
        s_draw, se_tot, df_eff, t_lo, t_hi = float("nan"), float("nan"), float("nan"), float("nan"), float("nan")

    return {
        "point_delta": point_delta,
        "boot_ci95_lo": j_ci["ci95_low"],
        "boot_ci95_hi": j_ci["ci95_high"],
        "boot_valid_draws": j_ci["valid_draws"],
        "draw_sd": s_draw,
        "se_total": se_tot,
        "df_satterthwaite": df_eff,
        "t_ci95_lo": t_lo,
        "t_ci95_hi": t_hi,
    }


def _abc_worker(task: tuple[int, str, bool]) -> tuple[int, str, dict[str, Any]]:
    n, m, is_pair = task
    val_y = _G_STATE["val_y"]
    pc_T = _G_STATE["pc_T"]
    sc = _G_STATE["sc_map"][n]
    plist = _G_STATE["preds"][n][m]
    res = _eval_member_fast_T(val_y, plist, pc_T, sc, is_pair_ensemble=is_pair)
    return n, m, res


def run_panel_abc(
    protocol: str,
    val_y: np.ndarray,
    preds: dict[int, dict[str, list[np.ndarray]]],
    shared_pc: np.ndarray,
    shared_pc_T: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    t0 = time.monotonic()
    n_boot = shared_pc.shape[0]
    sc_map: dict[int, np.ndarray] = {}
    tasks: list[tuple[int, str, bool]] = []
    methods_per_n: dict[int, list[str]] = {}

    for n, nd in MIMIC_BUDGETS.items():
        rng_sc = np.random.default_rng(2026 + n)
        sc = np.empty((n_boot, nd), dtype=np.int64)
        for b in range(n_boot):
            sc[b] = np.bincount(rng_sc.integers(nd, size=nd), minlength=nd)
        sc_map[n] = sc
        ms = [m for m in preds[n].keys() if m in REQUIRED_ABC_METHODS]
        methods_per_n[n] = ms
        for m in ms:
            is_pair = (n == 30161 and m in ("S_x2_distinct_raw", "S_x2_distinct_logit"))
            tasks.append((n, m, is_pair))

    _G_STATE.clear()
    _G_STATE["val_y"] = val_y
    _G_STATE["pc_T"] = shared_pc_T
    _G_STATE["sc_map"] = sc_map
    _G_STATE["preds"] = preds

    ctx = mp.get_context("fork")
    boot_cache: dict[tuple[int, str], dict[str, Any]] = {}
    with ctx.Pool(processes=min(N_WORKERS, len(tasks))) as pool:
        for n, m, res in pool.imap_unordered(_abc_worker, tasks):
            boot_cache[(n, m)] = res
    _G_STATE.clear()

    curve_rows, contrast_rows = [], []
    for n, nd in MIMIC_BUDGETS.items():
        for m in methods_per_n[n]:
            res = boot_cache[(n, m)]
            ci_ap = summarize_ci(res["boot_combined"][:, 2 * K + 1])
            ci_au = summarize_ci(res["boot_combined"][:, 2 * K])
            ci_shd = summarize_ci(res["boot_combined"][:, 2 * K - 1])
            curve_rows.append({
                "protocol": protocol, "n_patients": n, "n_draws": nd, "method": m,
                "macro_auprc": float(res["point_mean"][2 * K + 1]),
                "macro_auprc_draw_sd": float(res["point_sd"][2 * K + 1]),
                "macro_auprc_lo": ci_ap["ci95_low"], "macro_auprc_hi": ci_ap["ci95_high"],
                "macro_auroc": float(res["point_mean"][2 * K]),
                "macro_auroc_lo": ci_au["ci95_low"], "macro_auroc_hi": ci_au["ci95_high"],
                "shd_auprc": float(res["point_mean"][2 * K - 1]),
                "shd_auprc_lo": ci_shd["ci95_low"], "shd_auprc_hi": ci_shd["ci95_high"],
                **{f"{lab}_auprc": float(res["point_mean"][K + j]) for j, lab in enumerate(SHORT_LABELS)},
            })

        contrast_specs = [
            ("GS_logit_equal", "S_x2_raw_equal", False),
            ("GS_logit_equal", "S_x2_logit_equal", False),
            ("GS_logit_equal", "G_echo", False),
            ("GS_logit_equal", "G_FT", False),
            ("GS_raw_equal", "S_x2_raw_equal", False),
            ("GS_raw_equal", "G_echo", False),
            ("GS_raw_equal", "G_FT", False),
            ("S", "G_echo", False),
            ("S", "G_FT", False),
        ]
        if protocol == "strict":
            contrast_specs.extend([
                ("GS_cached_logit_equal", "G_echo_x2_logit_equal", False),
                ("GS_cached_raw_equal", "G_echo_x2_raw_equal", False),
                ("GS_logit_equal", "G_echo_x2_logit_equal", False),
            ])
        if n == 30161:
            contrast_specs.append(("GS_logit_equal", "S_x2_distinct_raw", True))
            contrast_specs.append(("GS_logit_equal", "S_x2_distinct_logit", True))

        for ma, mb, is_dp in contrast_specs:
            st_ap = _dual_ci_contrast(boot_cache[(n, ma)], boot_cache[(n, mb)], 2 * K + 1, nd, is_distinct_pair_b=is_dp)
            st_au = _dual_ci_contrast(boot_cache[(n, ma)], boot_cache[(n, mb)], 2 * K, nd, is_distinct_pair_b=is_dp)
            st_shd = _dual_ci_contrast(boot_cache[(n, ma)], boot_cache[(n, mb)], 2 * K - 1, nd, is_distinct_pair_b=is_dp)
            contrast_rows.append({
                "protocol": protocol, "n_patients": n, "n_draws": nd,
                "contrast": f"{ma}_minus_{mb}", "method_a": ma, "method_b": mb,
                **{f"macro_auprc_{k}": v for k, v in st_ap.items()},
                "macro_auroc_delta": st_au["point_delta"],
                "macro_auroc_boot_lo": st_au["boot_ci95_lo"], "macro_auroc_boot_hi": st_au["boot_ci95_hi"],
                "shd_auprc_delta": st_shd["point_delta"],
                "shd_auprc_boot_lo": st_shd["boot_ci95_lo"], "shd_auprc_boot_hi": st_shd["boot_ci95_hi"],
            })

    ns_arr = np.array(sorted(MIMIC_BUDGETS.keys()), dtype=np.float64)
    cross_rows = []
    for ref_m in ("G_echo", "G_FT"):
        for col_idx, lab in [(K + j, lab) for j, lab in enumerate(SHORT_LABELS)] + [(2 * K + 1, "Macro_11")]:
            pt_diffs = np.array([
                boot_cache[(int(nv), "S")]["point_mean"][col_idx] - boot_cache[(int(nv), ref_m)]["point_mean"][col_idx]
                for nv in ns_arr
            ])
            pt_nstar = _interpolate_crossover(ns_arr, pt_diffs)

            boot_nstars = np.empty(n_boot, dtype=np.float64)
            for b in range(n_boot):
                bd = np.array([
                    boot_cache[(int(nv), "S")]["boot_combined"][b, col_idx] - boot_cache[(int(nv), ref_m)]["boot_combined"][b, col_idx]
                    for nv in ns_arr
                ])
                boot_nstars[b] = _interpolate_crossover(ns_arr, bd)

            pct_gt = float(np.mean(np.isinf(boot_nstars)))
            pct_le100 = float(np.mean(boot_nstars <= 100.0))
            enc = np.where(np.isinf(boot_nstars), 1e9, boot_nstars)
            q025, q50, q975 = np.percentile(enc, [2.5, 50.0, 97.5])
            cross_rows.append({
                "protocol": protocol, "reference": ref_m, "label": lab,
                "n_star_point": None if math.isinf(pt_nstar) else float(pt_nstar),
                "n_star_point_censored": ">30161" if math.isinf(pt_nstar) else ("<=100" if pt_nstar <= 100.0 else f"{pt_nstar:.0f}"),
                "n_star_boot_med": None if q50 >= 1e8 else float(q50),
                "n_star_ci95_lo": None if q025 >= 1e8 else float(q025),
                "n_star_ci95_hi": None if q975 >= 1e8 else float(q975),
                "pct_boot_gt_30161": pct_gt,
                "pct_boot_le_100": pct_le100,
                **{f"S_minus_{ref_m}_n{int(nv)}": float(pt_diffs[idx]) for idx, nv in enumerate(ns_arr)},
            })

    print(f"[Step4 Panel A-C {protocol}] Done ({len(tasks)} method-budgets) in {time.monotonic()-t0:.1f}s", flush=True)
    return pd.DataFrame(curve_rows), pd.DataFrame(contrast_rows), pd.DataFrame(cross_rows)


def _panel_d_worker(task: tuple[int, int, str, str]) -> tuple[list[dict], list[dict], list[dict]]:
    n, nd, concept, col_name = task
    cohort_tag = _G_STATE["cohort_tag"]
    val_y = _G_STATE["val_y"]
    n_val = len(val_y)
    pc_T = _G_STATE["pc_T"]
    n_boot = pc_T.shape[1]
    sc = _G_STATE["sc_map"][n]
    s_logits = _G_STATE["s_logits"][n]
    s2_logits = _G_STATE["s2_logits"][n]
    g_logits = _G_STATE["g_logits"][n]
    X = _G_STATE["strata_arrays"][col_name]

    m1 = X == 1
    m0 = X == 0
    n1_tot = int(m1.sum())
    idx1 = np.flatnonzero(m1)
    idx0 = np.flatnonzero(m0)
    W1_T = np.ascontiguousarray(pc_T[idx1, :])  # (M1, B)
    W0_T = np.ascontiguousarray(pc_T[idx0, :])  # (M0, B)
    w_sc = sc.T.astype(np.float64)
    w_sum = np.sum(w_sc, axis=0)

    detail_rows, summary_rows, fake_rows = [], [], []
    per_lab_dw1_boot: dict[str, np.ndarray] = {}
    per_lab_iw_boot: dict[str, np.ndarray] = {}
    per_lab_dw1_pt: dict[str, float] = {}
    per_lab_iw_pt: dict[str, float] = {}
    per_lab_pos1: dict[str, int] = {}

    for j, lab in enumerate(SHORT_LABELS):
        yj = val_y[:, j].astype(np.int8)
        y1, y0 = yj[idx1], yj[idx0]
        pos1 = int(y1.sum())
        neg1 = int(len(y1) - pos1)
        pos0 = int(y0.sum())
        neg0 = int(len(y0) - pos0)
        per_lab_pos1[lab] = pos1
        if min(pos1, neg1, pos0, neg0) < 10:
            continue

        dw1_draws, dw0_draws, iw_draws, iw_null_draws = [], [], [], []
        fake_dw1_max, fake_iw_max, beta2_list = 0.0, 0.0, []
        dw1_m = np.empty((nd, n_boot), dtype=np.float64)
        iw_m = np.empty((nd, n_boot), dtype=np.float64)

        for d in range(nd):
            s = s_logits[d][:, j]
            s2 = s2_logits[d][:, j]
            g = g_logits[d][:, j]
            a1g, a1s = _fast_auc(y1, g[idx1]), _fast_auc(y1, s[idx1])
            a0g, a0s = _fast_auc(y0, g[idx0]), _fast_auc(y0, s[idx0])
            dw1_draws.append(a1g - a1s)
            dw0_draws.append(a0g - a0s)
            iw_draws.append((a1g - a1s) - (a0g - a0s))
            iw_null_draws.append((_fast_auc(y1, s2[idx1]) - a1s) - (_fast_auc(y0, s2[idx0]) - a0s))

            # Shift-only fake G: projection of g onto (1, s, X)
            Z = np.column_stack([np.ones(n_val), s, X.astype(np.float64)])
            beta = np.linalg.lstsq(Z, g, rcond=None)[0]
            if beta[1] <= 0:
                beta[1] = 1.0
            g_fake = Z @ beta
            f_dw1 = _fast_auc(y1, g_fake[idx1]) - a1s
            f_dw0 = _fast_auc(y0, g_fake[idx0]) - a0s
            fake_dw1_max = max(fake_dw1_max, abs(f_dw1))
            fake_iw_max = max(fake_iw_max, abs(f_dw1 - f_dw0))
            beta2_list.append(float(beta[2]))

            d1 = _batch_weighted_auc_T(y1, g[idx1], W1_T) - _batch_weighted_auc_T(y1, s[idx1], W1_T)
            d0 = _batch_weighted_auc_T(y0, g[idx0], W0_T) - _batch_weighted_auc_T(y0, s[idx0], W0_T)
            dw1_m[d] = d1
            iw_m[d] = d1 - d0

        assert fake_dw1_max < 1e-9 and fake_iw_max < 1e-9, f"fake-G check FAILED: {fake_dw1_max}, {fake_iw_max}"

        dw1_boot = np.sum(np.where(w_sc > 0, dw1_m * w_sc, 0.0), axis=0) / w_sum
        iw_boot = np.sum(np.where(w_sc > 0, iw_m * w_sc, 0.0), axis=0) / w_sum
        ci_dw1 = summarize_ci(dw1_boot)
        ci_iw = summarize_ci(iw_boot)
        pt_dw1 = float(np.mean(dw1_draws))
        pt_iw = float(np.mean(iw_draws))

        per_lab_dw1_boot[lab] = dw1_boot
        per_lab_iw_boot[lab] = iw_boot
        per_lab_dw1_pt[lab] = pt_dw1
        per_lab_iw_pt[lab] = pt_iw

        detail_rows.append({
            "cohort_mode": cohort_tag, "concept": concept, "stratum_col": col_name,
            "n_patients": n, "n_draws": nd, "label": lab,
            "stratum_n": n1_tot, "pos1": pos1, "neg1": neg1, "pos0": pos0, "neg0": neg0,
            "dw1_point": pt_dw1, "dw1_lo": ci_dw1["ci95_low"], "dw1_hi": ci_dw1["ci95_high"],
            "dw0_point": float(np.mean(dw0_draws)),
            "iw_point": pt_iw, "iw_lo": ci_iw["ci95_low"], "iw_hi": ci_iw["ci95_high"],
            "iw_null_rms": float(np.sqrt(np.mean(np.square(iw_null_draws)))),
            "fake_g_dw1_maxabs": fake_dw1_max, "fake_g_iw_maxabs": fake_iw_max,
            "fake_g_shift_beta2": float(np.mean(beta2_list)),
        })
        fake_rows.append({
            "cohort_mode": cohort_tag, "concept": concept, "n_patients": n, "label": lab,
            "fake_g_dw1_maxabs": fake_dw1_max, "fake_g_iw_maxabs": fake_iw_max,
            "fake_g_shift_beta2": float(np.mean(beta2_list)),
        })

    eval_labs = [lab for lab in SHORT_LABELS if lab in per_lab_dw1_pt and per_lab_pos1[lab] >= 15]
    clin_labs = [lab for lab in CONCEPT_CLINICAL_TARGETS.get(concept, ["SHD"]) if lab in per_lab_dw1_pt]

    for agg_name, lab_list in (
        ("SHD", ["SHD"] if "SHD" in per_lab_dw1_pt else []),
        ("Macro_evaluable", eval_labs),
        ("Clinical_paired", clin_labs),
    ):
        if not lab_list:
            continue
        b_dw1 = np.nanmean(np.stack([per_lab_dw1_boot[l] for l in lab_list], axis=0), axis=0)
        b_iw = np.nanmean(np.stack([per_lab_iw_boot[l] for l in lab_list], axis=0), axis=0)
        c1 = summarize_ci(b_dw1)
        c2 = summarize_ci(b_iw)
        summary_rows.append({
            "cohort_mode": cohort_tag, "concept": concept, "stratum_col": col_name,
            "n_patients": n, "n_draws": nd, "agg_view": agg_name,
            "n_labels_used": len(lab_list), "labels_used": ",".join(lab_list),
            "stratum_n": n1_tot,
            "dw1_point": float(np.mean([per_lab_dw1_pt[l] for l in lab_list])),
            "dw1_lo": c1["ci95_low"], "dw1_hi": c1["ci95_high"],
            "iw_point": float(np.mean([per_lab_iw_pt[l] for l in lab_list])),
            "iw_lo": c2["ci95_low"], "iw_hi": c2["ci95_high"],
        })

    return detail_rows, summary_rows, fake_rows


def run_panel_d(
    cohort_tag: str,
    val_y: np.ndarray,
    preds: dict[int, dict[str, list[np.ndarray]]],
    strata_df: pd.DataFrame,
    stratum_prefix: str,
    budgets_map: dict[int, int],
    n_boot: int = 1000,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    t0 = time.monotonic()
    n_val = len(val_y)
    rng_pat = np.random.default_rng(2026)
    pc = np.empty((n_boot, n_val), dtype=np.float64)
    for b in range(n_boot):
        pc[b] = np.bincount(rng_pat.integers(n_val, size=n_val), minlength=n_val)
    pc_T = np.ascontiguousarray(pc.T)

    stratum_cols = [(c, f"{stratum_prefix}_{c}") for c in CONCEPT_ORDER if f"{stratum_prefix}_{c}" in strata_df.columns]
    for extra_c, extra_col in (
        ("volt_low_sens", f"{stratum_prefix}_volt_low_only"),
        ("sex_male_sens", f"{stratum_prefix}_sex_male"),
        ("age_p67_sens", f"{stratum_prefix}_age_p67"),
    ):
        if extra_col in strata_df.columns:
            stratum_cols.append((extra_c, extra_col))

    sc_map, s_logits, s2_logits, g_logits = {}, {}, {}, {}
    tasks: list[tuple[int, int, str, str]] = []
    for n, nd in budgets_map.items():
        rng_sc = np.random.default_rng(3026 + n)
        sc = np.empty((n_boot, nd), dtype=np.int64)
        for b in range(n_boot):
            sc[b] = np.bincount(rng_sc.integers(nd, size=nd), minlength=nd)
        sc_map[n] = sc
        s_logits[n] = [logit_clip(p) for p in preds[n]["S"]]
        s2_logits[n] = [logit_clip(p) for p in preds[n]["S2"]]
        g_logits[n] = [logit_clip(p) for p in preds[n]["G_echo"]]
        for concept, col_name in stratum_cols:
            tasks.append((n, nd, concept, col_name))

    strata_arrays = {col_name: strata_df[col_name].to_numpy(dtype=np.int8) for _, col_name in stratum_cols}

    _G_STATE.clear()
    _G_STATE.update({
        "cohort_tag": cohort_tag,
        "val_y": val_y,
        "pc_T": pc_T,
        "sc_map": sc_map,
        "s_logits": s_logits,
        "s2_logits": s2_logits,
        "g_logits": g_logits,
        "strata_arrays": strata_arrays,
    })

    detail_rows, summary_rows, fake_rows = [], [], []
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=min(N_WORKERS, max(1, len(tasks)))) as pool:
        for d_r, s_r, f_r in pool.map(_panel_d_worker, tasks):
            detail_rows.extend(d_r)
            summary_rows.extend(s_r)
            fake_rows.extend(f_r)
    _G_STATE.clear()

    max_fk = max((r["fake_g_iw_maxabs"] for r in fake_rows), default=0.0)
    print(f"[Step4 Panel D {cohort_tag}] Done ({len(tasks)} tasks) in {time.monotonic()-t0:.1f}s | max fake-G err = {max_fk:.2e}", flush=True)
    return pd.DataFrame(detail_rows), pd.DataFrame(summary_rows), pd.DataFrame(fake_rows)


def _err_metrics_e(y_arr: np.ndarray, s_arr: np.ndarray, g_arr: np.ndarray, gs_arr: np.ndarray, k_top: int):
    def _topk(arr):
        out = np.zeros(len(arr), dtype=bool)
        if k_top > 0:
            top = np.argpartition(-arr, min(k_top, len(arr) - 1))[:k_top]
            out[top] = True
        return out
    bs_p = _topk(s_arr)
    bg_p = _topk(g_arr)
    bgs_p = _topk(gs_arr)
    fn_s = (y_arr == 1) & (~bs_p)
    err_s = bs_p != (y_arr == 1)
    err_gs = bgs_p != (y_arr == 1)
    n_fn = int(fn_s.sum())
    n_err = int(err_s.sum())
    r_g = float((fn_s & bg_p).sum() / n_fn) if n_fn > 0 else float("nan")
    r_gs = float((fn_s & bgs_p).sum() / n_fn) if n_fn > 0 else float("nan")
    er_gs = float((err_s & (~err_gs)).sum() / n_err) if n_err > 0 else float("nan")
    net_er = float((n_err - int(err_gs.sum())) / n_err) if n_err > 0 else float("nan")
    net_tp = float(((y_arr == 1) & bgs_p).sum() - ((y_arr == 1) & bs_p).sum())
    return r_g, r_gs, er_gs, net_er, net_tp


def _fast_spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = rankdata(a)
    rb = rankdata(b)
    da = ra - ra.mean()
    db = rb - rb.mean()
    den = math.sqrt(float(np.dot(da, da) * np.dot(db, db)))
    return float(np.dot(da, db) / den) if den > 0 else float("nan")


def _panel_e_worker(task: tuple[int, int, int, str]) -> tuple[int, dict[str, Any], dict[str, float], dict[str, np.ndarray]]:
    n, nd, j, lab = task
    cohort_tag = _G_STATE["cohort_tag"]
    yj = _G_STATE["val_y"][:, j].astype(np.int8)
    n_val = len(yj)
    boot_idx = _G_STATE["boot_idx"]
    n_boot = boot_idx.shape[0]
    w_sc = _G_STATE["w_sc_map"][n]
    w_sum = _G_STATE["w_sum_map"][n]
    preds_n = _G_STATE["preds"][n]

    k_pos = int(yj.sum())
    k_20 = int(math.ceil(0.20 * n_val))

    pt_d: dict[str, list[float]] = {k: [] for k in _PANEL_E_KEYS}
    shd20_fn_g, shd20_fn_gs, shd20_net_tp = [], [], []
    b_d: dict[str, np.ndarray] = {k: np.empty((nd, n_boot), dtype=np.float64) for k in _PANEL_E_KEYS}

    for d in range(nd):
        ps = preds_n["S"][d][:, j]
        ps2 = preds_n["S2"][d][:, j]
        pg = preds_n["G_echo"][d][:, j]
        pft = preds_n["G_FT"][d][:, j]
        pgs = preds_n["GS_logit_equal"][d][:, j]

        ls = logit_clip(ps)
        lg = logit_clip(pg)
        zs = (ls - ls.mean()) / max(float(ls.std()), 1e-8)
        zg = (lg - lg.mean()) / max(float(lg.std()), 1e-8)

        pt_d["rho_G_S"].append(_fast_spearman(pg, ps))
        pt_d["rho_GFT_S"].append(_fast_spearman(pft, ps))
        pt_d["rho_S_S2"].append(_fast_spearman(ps, ps2))
        bs_hat, bg_hat = _fit_cond_logreg_2f(yj, zs, zg)
        pt_d["cond_logOR_G_given_S"].append(bg_hat)
        pt_d["cond_logOR_S_given_G"].append(bs_hat)

        rg, rgs, ergs, neter, _ = _err_metrics_e(yj, ps, pg, pgs, k_pos)
        if lab == "SHD":
            rg20, rgs20, _, _, ntp20 = _err_metrics_e(yj, ps, pg, pgs, k_20)
            shd20_fn_g.append(rg20); shd20_fn_gs.append(rgs20); shd20_net_tp.append(ntp20)
        pt_d["fn_rescue_by_G"].append(rg)
        pt_d["fn_rescue_by_GS"].append(rgs)
        pt_d["err_rescue_by_GS"].append(ergs)
        pt_d["net_err_red_by_GS"].append(neter)

        for b in range(n_boot):
            ii = boot_idx[b]
            yb = yj[ii]
            b_d["rho_G_S"][d, b] = _fast_spearman(pg[ii], ps[ii])
            b_d["rho_GFT_S"][d, b] = _fast_spearman(pft[ii], ps[ii])
            b_d["rho_S_S2"][d, b] = _fast_spearman(ps[ii], ps2[ii])
            bsb, bgb = _fit_cond_logreg_2f(yb, zs[ii], zg[ii])
            b_d["cond_logOR_S_given_G"][d, b] = bsb
            b_d["cond_logOR_G_given_S"][d, b] = bgb
            rgb, rgsb, ergsb, neterb, _ = _err_metrics_e(yb, ps[ii], pg[ii], pgs[ii], int(yb.sum()))
            b_d["fn_rescue_by_G"][d, b] = rgb
            b_d["fn_rescue_by_GS"][d, b] = rgsb
            b_d["err_rescue_by_GS"][d, b] = ergsb
            b_d["net_err_red_by_GS"][d, b] = neterb

    row: dict[str, Any] = {"cohort_mode": cohort_tag, "n_patients": n, "n_draws": nd, "label": lab, "n_val_pos": k_pos}
    pts_out, boots_out = {}, {}
    for k in _PANEL_E_KEYS:
        pt_v = float(np.nanmean(pt_d[k]))
        comb_b = np.sum(np.where(w_sc > 0, b_d[k] * w_sc, 0.0), axis=0) / w_sum
        ci = summarize_ci(comb_b)
        row[k] = pt_v; row[f"{k}_lo"] = ci["ci95_low"]; row[f"{k}_hi"] = ci["ci95_high"]
        pts_out[k] = pt_v; boots_out[k] = comb_b
    if lab == "SHD":
        row["shd_top20pct_fn_rescue_by_G"] = float(np.mean(shd20_fn_g))
        row["shd_top20pct_fn_rescue_by_GS"] = float(np.mean(shd20_fn_gs))
        row["shd_top20pct_net_tp_gain_GS"] = float(np.mean(shd20_net_tp))
    return n, row, pts_out, boots_out


def run_panel_e(
    cohort_tag: str,
    val_y: np.ndarray,
    preds: dict[int, dict[str, list[np.ndarray]]],
    budgets_map: dict[int, int],
    n_boot: int = 500,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    t0 = time.monotonic()
    n_val = len(val_y)
    rng_pat = np.random.default_rng(4026)
    boot_idx = rng_pat.integers(0, n_val, size=(n_boot, n_val))

    w_sc_map, w_sum_map = {}, {}
    tasks: list[tuple[int, int, int, str]] = []
    for n, nd in budgets_map.items():
        rng_sc = np.random.default_rng(5026 + n)
        sc = np.empty((n_boot, nd), dtype=np.int64)
        for b in range(n_boot):
            sc[b] = np.bincount(rng_sc.integers(nd, size=nd), minlength=nd)
        w_sc = sc.T.astype(np.float64)
        w_sc_map[n] = w_sc
        w_sum_map[n] = np.sum(w_sc, axis=0)
        for j, lab in enumerate(SHORT_LABELS):
            tasks.append((n, nd, j, lab))

    _G_STATE.clear()
    _G_STATE.update({
        "cohort_tag": cohort_tag,
        "val_y": val_y,
        "boot_idx": boot_idx,
        "w_sc_map": w_sc_map,
        "w_sum_map": w_sum_map,
        "preds": preds,
    })

    ctx = mp.get_context("fork")
    with ctx.Pool(processes=min(N_WORKERS, len(tasks))) as pool:
        results = pool.map(_panel_e_worker, tasks)
    _G_STATE.clear()

    per_lbl_rows: list[dict[str, Any]] = []
    grouped: dict[int, list[tuple[dict[str, float], dict[str, np.ndarray]]]] = {n: [] for n in budgets_map}
    for n, row, pts_out, boots_out in results:
        per_lbl_rows.append(row)
        grouped[n].append((pts_out, boots_out))

    macro_rows: list[dict[str, Any]] = []
    for n, nd in budgets_map.items():
        mrow: dict[str, Any] = {"cohort_mode": cohort_tag, "n_patients": n, "n_draws": nd, "label": "Macro_11"}
        for k in _PANEL_E_KEYS:
            pts_k = [p[k] for p, _ in grouped[n]]
            boots_k = [b[k] for _, b in grouped[n]]
            comb_mac = np.nanmean(np.stack(boots_k, axis=0), axis=0)
            ci = summarize_ci(comb_mac)
            mrow[k] = float(np.nanmean(pts_k))
            mrow[f"{k}_lo"] = ci["ci95_low"]
            mrow[f"{k}_hi"] = ci["ci95_high"]
        macro_rows.append(mrow)

    print(f"[Step4 Panel E {cohort_tag}] Done ({len(tasks)} tasks) in {time.monotonic()-t0:.1f}s", flush=True)
    return pd.DataFrame(per_lbl_rows), pd.DataFrame(macro_rows)


def compute_task4_voltage_gap_closure(
    val_y: np.ndarray,
    strict_preds: dict[int, dict[str, list[np.ndarray]]],
    mimic_va_strata: pd.DataFrame,
) -> pd.DataFrame:
    """Quantify how much of S - G_echo gap on LVWT & Voltage/hypertrophy is closed by adding 12 lead amplitudes (4A LayerNorm & 4B Direct)."""
    X_volt = mimic_va_strata["indep_voltage_hypertrophy"].to_numpy(dtype=np.int8)
    m1 = X_volt == 1
    m0 = X_volt == 0
    rows = []
    for n, nd in MIMIC_BUDGETS.items():
        s_ap_lv, gb_ap_lv, ga_ap_lv, gd_ap_lv = [], [], [], []
        s_ap_mac, gb_ap_mac, ga_ap_mac, gd_ap_mac = [], [], [], []
        dw1_base_lv, dw1_amp_lv, dw1_dir_lv = [], [], []
        iw_base_lv, iw_amp_lv, iw_dir_lv = [], [], []
        dw1_base_shd, dw1_amp_shd, dw1_dir_shd = [], [], []
        iw_base_shd, iw_amp_shd, iw_dir_shd = [], [], []

        for d in range(nd):
            ps = strict_preds[n]["S"][d]
            pgb = strict_preds[n]["G_echo_cached_base"][d]
            pga = strict_preds[n]["G_echo_amp12"][d]
            pgd = strict_preds[n]["G_echo_amp12_direct"][d]
            s_ap_lv.append(average_precision_score(val_y[:, 1], ps[:, 1]))
            gb_ap_lv.append(average_precision_score(val_y[:, 1], pgb[:, 1]))
            ga_ap_lv.append(average_precision_score(val_y[:, 1], pga[:, 1]))
            gd_ap_lv.append(average_precision_score(val_y[:, 1], pgd[:, 1]))
            s_ap_mac.append(np.mean([average_precision_score(val_y[:, j], ps[:, j]) for j in range(K)]))
            gb_ap_mac.append(np.mean([average_precision_score(val_y[:, j], pgb[:, j]) for j in range(K)]))
            ga_ap_mac.append(np.mean([average_precision_score(val_y[:, j], pga[:, j]) for j in range(K)]))
            gd_ap_mac.append(np.mean([average_precision_score(val_y[:, j], pgd[:, j]) for j in range(K)]))

            for j, out_dw_b, out_dw_a, out_dw_d, out_iw_b, out_iw_a, out_iw_d in (
                (1, dw1_base_lv, dw1_amp_lv, dw1_dir_lv, iw_base_lv, iw_amp_lv, iw_dir_lv),
                (10, dw1_base_shd, dw1_amp_shd, dw1_dir_shd, iw_base_shd, iw_amp_shd, iw_dir_shd),
            ):
                yj = val_y[:, j].astype(np.int8)
                a1s, a0s = _fast_auc(yj[m1], ps[m1, j]), _fast_auc(yj[m0], ps[m0, j])
                a1gb, a0gb = _fast_auc(yj[m1], pgb[m1, j]), _fast_auc(yj[m0], pgb[m0, j])
                a1ga, a0ga = _fast_auc(yj[m1], pga[m1, j]), _fast_auc(yj[m0], pga[m0, j])
                a1gd, a0gd = _fast_auc(yj[m1], pgd[m1, j]), _fast_auc(yj[m0], pgd[m0, j])
                out_dw_b.append(a1gb - a1s); out_dw_a.append(a1ga - a1s); out_dw_d.append(a1gd - a1s)
                out_iw_b.append((a1gb - a1s) - (a0gb - a0s))
                out_iw_a.append((a1ga - a1s) - (a0ga - a0s))
                out_iw_d.append((a1gd - a1s) - (a0gd - a0s))

        gap_lv_before = float(np.mean(s_ap_lv) - np.mean(gb_ap_lv))
        gain_lv_4a = float(np.mean(ga_ap_lv) - np.mean(gb_ap_lv))
        gain_lv_4b = float(np.mean(gd_ap_lv) - np.mean(gb_ap_lv))
        gap_mac_before = float(np.mean(s_ap_mac) - np.mean(gb_ap_mac))
        gain_mac_4a = float(np.mean(ga_ap_mac) - np.mean(gb_ap_mac))
        gain_mac_4b = float(np.mean(gd_ap_mac) - np.mean(gb_ap_mac))
        rows.append({
            "n_patients": n, "n_draws": nd,
            "S_macro_auprc": float(np.mean(s_ap_mac)),
            "G_base_macro_auprc": float(np.mean(gb_ap_mac)),
            "G_amp12_tabLN_macro_auprc": float(np.mean(ga_ap_mac)),
            "G_amp12_direct_macro_auprc": float(np.mean(gd_ap_mac)),
            "delta_tabLN_macro_auprc": gain_mac_4a,
            "delta_direct_macro_auprc": gain_mac_4b,
            "S_minus_Gbase_macro": gap_mac_before,
            "macro_gap_closed_direct_pct": (100.0 * gain_mac_4b / gap_mac_before) if gap_mac_before > 0.002 else float("nan"),
            "S_lvwt_auprc": float(np.mean(s_ap_lv)),
            "G_base_lvwt_auprc": float(np.mean(gb_ap_lv)),
            "G_amp12_tabLN_lvwt_auprc": float(np.mean(ga_ap_lv)),
            "G_amp12_direct_lvwt_auprc": float(np.mean(gd_ap_lv)),
            "delta_tabLN_lvwt_auprc": gain_lv_4a,
            "delta_direct_lvwt_auprc": gain_lv_4b,
            "S_minus_Gbase_lvwt": gap_lv_before,
            "lvwt_gap_closed_tabLN_pct": (100.0 * gain_lv_4a / gap_lv_before) if gap_lv_before > 0.002 else float("nan"),
            "lvwt_gap_closed_direct_pct": (100.0 * gain_lv_4b / gap_lv_before) if gap_lv_before > 0.002 else float("nan"),
            "volt_stratum_lvwt_dw1_Gbase_minus_S": float(np.mean(dw1_base_lv)),
            "volt_stratum_lvwt_dw1_Gamp12_tabLN_minus_S": float(np.mean(dw1_amp_lv)),
            "volt_stratum_lvwt_dw1_Gamp12_direct_minus_S": float(np.mean(dw1_dir_lv)),
            "volt_stratum_lvwt_iw_Gbase_minus_S": float(np.mean(iw_base_lv)),
            "volt_stratum_lvwt_iw_Gamp12_tabLN_minus_S": float(np.mean(iw_amp_lv)),
            "volt_stratum_lvwt_iw_Gamp12_direct_minus_S": float(np.mean(iw_dir_lv)),
            "volt_stratum_shd_dw1_Gbase_minus_S": float(np.mean(dw1_base_shd)),
            "volt_stratum_shd_dw1_Gamp12_direct_minus_S": float(np.mean(dw1_dir_shd)),
            "volt_stratum_shd_iw_Gbase_minus_S": float(np.mean(iw_base_shd)),
            "volt_stratum_shd_iw_Gamp12_direct_minus_S": float(np.mean(iw_dir_shd)),
        })
    return pd.DataFrame(rows)


def main() -> None:
    assert_test_seal()
    REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    mimic_y, strict_preds = _load_mimic_predictions("strict")
    _, oracle_preds = _load_mimic_predictions("oracle")

    # Shared patient bootstrap for Panels A-C (2,000 draws)
    n_boot_abc = 2000
    rng_pat = np.random.default_rng(2026)
    n_val = len(mimic_y)
    shared_pc = np.empty((n_boot_abc, n_val), dtype=np.float64)
    for b in range(n_boot_abc):
        shared_pc[b] = np.bincount(rng_pat.integers(n_val, size=n_val), minlength=n_val)
    shared_pc_T = np.ascontiguousarray(shared_pc.T)

    # One-time synchronous exact parity check vs eval_member_bootstrap BEFORE fork pools
    sc_chk = np.ones((20, 1), dtype=np.int64)
    fast_chk = _eval_member_fast_T(mimic_y, strict_preds[100]["S"][:1], shared_pc_T[:, :20], sc_chk, is_pair_ensemble=False)
    ref_chk = eval_member_bootstrap(mimic_y, strict_preds[100]["S"][:1], shared_pc[:20], sc_chk, is_pair_ensemble=False)
    pt_err = float(np.nanmax(np.abs(fast_chk["member_point"][0] - ref_chk["member_point"][0])))
    bt_err = float(np.nanmax(np.abs(fast_chk["boot_combined"] - ref_chk["boot_combined"])))
    assert pt_err < 1e-12 and bt_err < 1e-12, f"Transposed bootstrap parity failed: {pt_err}, {bt_err}"
    print(f"[Step4] Transposed (N,B) bootstrap exact parity verified: pt_err={pt_err:.2e}, boot_err={bt_err:.2e}", flush=True)

    # 1. Panels A-C (Strict primary + Oracle comparison)
    c_str, ct_str, x_str = run_panel_abc("strict", mimic_y, strict_preds, shared_pc, shared_pc_T)
    c_ora, ct_ora, x_ora = run_panel_abc("oracle", mimic_y, oracle_preds, shared_pc, shared_pc_T)
    pd.concat([c_str, c_ora], ignore_index=True).to_csv(REPORTS_ROOT / "panel_a_scaling_curves.csv", index=False)
    pd.concat([ct_str, ct_ora], ignore_index=True).to_csv(REPORTS_ROOT / "panel_b_paired_contrasts.csv", index=False)
    pd.concat([x_str, x_ora], ignore_index=True).to_csv(REPORTS_ROOT / "panel_c_per_label_crossovers.csv", index=False)

    # 2. Panel D + Task 4 closure
    mimic_st_all = pd.read_parquet(RUNS_ROOT / "mimic_strata_7concepts.parquet")
    mimic_va_st = mimic_st_all[mimic_st_all["split"] == "val"].reset_index(drop=True)
    assert len(mimic_va_st) == len(mimic_y)

    en_y, en_preds = _load_echonext_predictions()
    en_va_st = pd.read_parquet(RUNS_ROOT / "echonext_strata_7concepts.parquet")
    assert len(en_va_st) == len(en_y)

    df_closure = compute_task4_voltage_gap_closure(mimic_y, strict_preds, mimic_va_st)
    df_closure.to_csv(REPORTS_ROOT / "task4_voltage_stratum_closure.csv", index=False)
    print(f"[Step4] Saved task4_voltage_stratum_closure.csv ({len(df_closure)} rows)", flush=True)

    d_det_list, d_sum_list, d_fake_list = [], [], []
    for tag, vy, pr, stdf, pfx, bmap in (
        ("MIMIC_strict_indep", mimic_y, strict_preds, mimic_va_st, "indep", MIMIC_BUDGETS),
        ("MIMIC_strict_g150", mimic_y, strict_preds, mimic_va_st, "g150", MIMIC_BUDGETS),
        ("MIMIC_oracle_indep", mimic_y, oracle_preds, mimic_va_st, "indep", MIMIC_BUDGETS),
        ("EchoNext_g150", en_y, en_preds, en_va_st, "g150", EN_BUDGETS),
        ("EchoNext_g150_mimictau", en_y, en_preds, en_va_st, "g150_mimictau", EN_BUDGETS),
        ("EchoNext_phys", en_y, en_preds, en_va_st, "phys", EN_BUDGETS),
    ):
        det, sm, fk = run_panel_d(tag, vy, pr, stdf, pfx, bmap, n_boot=1000)
        d_det_list.append(det)
        d_sum_list.append(sm)
        d_fake_list.append(fk)

    pd.concat(d_det_list, ignore_index=True).to_csv(REPORTS_ROOT / "panel_d_concept_strata_detail.csv", index=False)
    pd.concat(d_sum_list, ignore_index=True).to_csv(REPORTS_ROOT / "panel_d_concept_strata_summary.csv", index=False)
    pd.concat(d_fake_list, ignore_index=True).to_csv(REPORTS_ROOT / "panel_d_fake_g_audit.csv", index=False)

    # 3. Panel E (MIMIC Strict, MIMIC Oracle, EchoNext)
    e_per_list, e_mac_list = [], []
    for tag, vy, pr, bmap in (
        ("MIMIC_strict", mimic_y, strict_preds, MIMIC_BUDGETS),
        ("MIMIC_oracle", mimic_y, oracle_preds, MIMIC_BUDGETS),
        ("EchoNext", en_y, en_preds, EN_BUDGETS),
    ):
        ep, em = run_panel_e(tag, vy, pr, bmap, n_boot=500)
        e_per_list.append(ep)
        e_mac_list.append(em)

    pd.concat(e_per_list, ignore_index=True).to_csv(REPORTS_ROOT / "panel_e_overlap_per_label.csv", index=False)
    pd.concat(e_mac_list, ignore_index=True).to_csv(REPORTS_ROOT / "panel_e_overlap_macro.csv", index=False)

    assert_test_seal()
    print(f"[Step4] ALL ANALYSES COMPLETED in {time.monotonic()-t0:.1f}s & TEST SEAL VERIFIED.", flush=True)


if __name__ == "__main__":
    main()
