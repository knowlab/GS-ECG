#!/usr/bin/env python3
"""Step 12: Complete validation-only Table 3 & EchoNext native replication items (Register #7 and #16).

Strict zero-test-split-access script:
  - Phase 'train': Train EchoNext cached frozen-G heads (G_echo_cached seed=2026+d and
    G_echo2_cached seed=3026+d) for n in {100, 300, 1000, 3000, 10000} x 3 draws using
    existing shared_g_cache/ tokens.
  - Phase 'analyze': Pure CPU multiprocessing (fork pool, no CUDA) computing:
      1) EchoNext native scaling contrasts (GS - Sx2, GS - Gx2, GS - S) across 6 budgets
         (11 shared outputs + 12 native outputs) & EchoNext native per-label crossovers n*
         with 95% CIs and cross-system rank correlation vs MIMIC strict crossovers.
      2) Per-label GS - Sx2, GS - Gx2, GS - S with Holm-Bonferroni correction across
         10 individual findings and all 11 outputs in BOTH MIMIC_strict and EchoNext val,
         plus fixed-effect between-system heterogeneity (Q, p_het, I^2).
      3) Per-label same-family baseline cond_logOR(S' | S) vs cond_logOR(G | S) and
         paired Delta log-OR + likelihood-ratio deviance gain 2*Delta_LL(G|S) vs 2*Delta_LL(S'|S)
         with 95% CIs and Holm correction in BOTH MIMIC_strict and EchoNext val.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import math
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.what_mechanisms.common import (  # noqa: E402
    EN_TO_11_IDX,
    K,
    PYTHON_BIN,
    REPORTS_ROOT,
    SHORT_LABELS,
    assert_no_test_path,
    assert_test_seal,
    logit_clip,
    logit_equal_fusion,
    pick_available_gpus,
)
from scripts.what_mechanisms.analyze_voltage_and_overlap import (  # noqa: E402
    DGR_PAIRS,
    EN_BUDGETS,
    MIMIC_BUDGETS,
    N_WORKERS,
    SEEDS,
    _dual_ci_contrast,
    _eval_member_fast_T,
    _fit_cond_logreg_2f,
    _interpolate_crossover,
    _load_mimic_predictions,
)
from shd.utils.paths import get_path  # noqa: E402
from shd.protocol.metrics_and_bootstrap import summarize_ci  # noqa: E402

EN_SHORT_12 = ("LVEF", "LVWT", "AS", "AR", "MR", "TR", "PR", "RV", "EFF", "PASP", "TRV", "SHD_12")
_STATE: dict[str, Any] = {}


def _holm_adjust(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    finite = np.isfinite(p)
    if not np.any(finite):
        return out
    pf = p[finite]
    m = len(pf)
    order = np.argsort(pf)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pf[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    out[finite] = adj
    return out


def _boot_p_two_sided(diff_arr: np.ndarray) -> float:
    v = diff_arr[np.isfinite(diff_arr)]
    n = len(v)
    if n == 0:
        return float("nan")
    p_lo = float(np.mean(v <= 0.0))
    p_hi = float(np.mean(v >= 0.0))
    p_raw = 2.0 * min(p_lo, p_hi)
    return float(max(1.0 / (n + 1.0), min(1.0, p_raw)))


def _fit_logreg_with_ll(y: np.ndarray, X: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Damped Newton-IRLS returning (beta, weighted_log_likelihood)."""
    y64 = y.astype(np.float64)
    w64 = np.ones(len(y), dtype=np.float64) if w is None else w.astype(np.float64)
    w_sum = float(w64.sum())
    py = float((w64 * y64).sum())
    p_dim = X.shape[1]
    if w_sum <= 0 or py <= 0 or (w_sum - py) <= 0:
        return np.full(p_dim, np.nan, dtype=np.float64), float("nan")
    reg_diag = np.full(p_dim, 1e-6, dtype=np.float64)
    reg_diag[0] = 0.0
    reg_mat = np.diag(reg_diag)
    beta = np.zeros(p_dim, dtype=np.float64)
    beta[0] = math.log(py / (w_sum - py))
    for _ in range(14):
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
    eta = np.clip(X @ beta, -30.0, 30.0)
    # Numerically stable log-likelihood: sum w * (y * eta - log(1 + exp(eta)))
    ll = float(np.sum(w64 * (y64 * eta - np.logaddexp(0.0, eta))))
    return beta, ll


def run_train_echonext_g_cached() -> None:
    import torch
    import scripts.which_deployment_and_transfer.run_echonext_mini_scaling_and_lookup as t3b
    from scripts.which_deployment_and_transfer.run_echonext_mini_scaling_and_lookup import (
        BUDGET_SEEDS,
        _load_en_raw_arrays,
        train_single_en,
    )

    # Cached head training discards model.ecgfounder immediately; avoid touching backbone checkpoint file
    orig_make_cfg = t3b._make_en_cfg

    def _make_cached_cfg(model_tag: str, seed: int) -> dict[str, Any]:
        cfg = orig_make_cfg(model_tag, seed)
        cfg["model"]["load_pretrained"] = False
        cfg["model"]["checkpoint"] = None
        return cfg

    t3b._make_en_cfg = _make_cached_cfg

    t0 = time.monotonic()
    gpu_id = pick_available_gpus(min_free_mib=12000, max_gpus=1)[0]
    device = torch.device(f"cuda:{gpu_id}")
    print(f"[Step12 Train] Using cuda:{gpu_id}", flush=True)

    tr_meta, _, tr_y12, va_y12, tr_tab, va_tab, en_stats = _load_en_raw_arrays()
    patients = np.array(sorted(tr_meta["patient_key"].astype(str).unique()), dtype=object)
    assert len(patients) == 26218
    pt_to_pos = {p: i for i, p in enumerate(patients)}
    pt_rows: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(len(patients))]
    for pk, grp in tr_meta.groupby(tr_meta["patient_key"].astype(str), sort=False):
        pt_rows[pt_to_pos[str(pk)]] = np.sort(grp.index.to_numpy(dtype=np.int64))

    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    t3_dir = runs_dir / "track3_echonext_gen" / "recipe_runs"
    cache_dir = runs_dir / "track3_echonext_gen" / "shared_g_cache"
    assert (cache_dir / "cache_manifest.json").exists(), f"Missing cache at {cache_dir}"
    tr_seq_mm = np.load(cache_dir / "train_ecg_seq_bf16_u16.npy", mmap_mode="r")
    va_seq_u16 = np.load(cache_dir / "val_ecg_seq_bf16_u16.npy")
    arrays = (tr_y12, va_y12, tr_tab, va_tab, en_stats, None, None, tr_seq_mm, va_seq_u16)

    n_done = 0
    for n, seeds in BUDGET_SEEDS.items():
        for d, sub_seed in enumerate(seeds):
            rng = np.random.default_rng(sub_seed)
            chosen_pts = np.sort(rng.choice(len(patients), size=n, replace=False))
            all_rows = np.sort(np.concatenate([pt_rows[p] for p in chosen_pts]))
            draw_dir = t3_dir / f"n{n}_draw{d}"
            ref_comp = json.loads((draw_dir / "G_echo" / "completed.json").read_text(encoding="utf-8"))
            assert len(all_rows) == int(ref_comp["train_rows"]), (
                f"Subsample row mismatch at n={n} draw={d}: {len(all_rows)} vs {ref_comp['train_rows']}"
            )
            train_single_en(
                model_tag="FROZEN",
                seed=2026 + d,
                train_rows=all_rows,
                oof_rows=None,
                out_dir=draw_dir / "G_echo_cached",
                cached=True,
                arrays=arrays,
                device=device,
            )
            train_single_en(
                model_tag="FROZEN",
                seed=3026 + d,
                train_rows=all_rows,
                oof_rows=None,
                out_dir=draw_dir / "G_echo2_cached",
                cached=True,
                arrays=arrays,
                device=device,
            )
            n_done += 2
            print(f"[Step12 Train] Completed n={n} draw={d} ({n_done}/30 heads, {time.monotonic()-t0:.1f}s)", flush=True)

    # Parity check against existing parity_cached for n=300 draw=0
    p_ref = json.loads((t3_dir / "parity_cached" / "completed.json").read_text(encoding="utf-8"))
    p_new = json.loads((t3_dir / "n300_draw0" / "G_echo_cached" / "completed.json").read_text(encoding="utf-8"))
    diff_par = abs(p_ref["val_mean_auprc_12"] - p_new["val_mean_auprc_12"])
    print(f"[Step12 Train] Parity n300_draw0 G_echo_cached vs parity_cached |dAUPRC_12|={diff_par:.6f}", flush=True)
    assert diff_par < 1e-4, f"Parity mismatch: {diff_par}"
    print(f"[Step12 Train] All 30 cached heads finished in {time.monotonic()-t0:.1f}s", flush=True)


def _load_echonext_with_gx2(native12: bool = False) -> tuple[np.ndarray, dict[int, dict[str, list[np.ndarray]]]]:
    en_data = get_path("processed", "echonext_mini")
    en_runs = get_path("checkpoints", "echonext_mini")
    t3_dir = PROJECT_ROOT / "runs_v2/track3_echonext_gen/recipe_runs"

    meta_path = en_data / "echonext_metadata_100k.csv"
    assert_no_test_path(meta_path)
    meta_all = pd.read_csv(meta_path)
    va_meta = meta_all[meta_all["split"] == "val"].reset_index(drop=True)
    del meta_all

    if native12:
        va_y = np.load(en_runs / "manifests" / "val_labels.npy").astype(np.float32)
        assert va_y.shape == (4626, 12)
        fname = "val_probs_12lbl.npy"
    else:
        from shd.constants import LABEL_COLUMNS

        y10 = va_meta[LABEL_COLUMNS[:-1]].to_numpy(dtype=np.float32)
        y_shd = np.max(y10, axis=1, keepdims=True)
        va_y = np.concatenate([y10, y_shd], axis=1)
        assert va_y.shape == (4626, 11)
        fname = "val_probs_11lbl.npy"

    preds: dict[int, dict[str, list[np.ndarray]]] = {}
    for n, nd in EN_BUDGETS.items():
        bm: dict[str, list[np.ndarray]] = {
            m: []
            for m in (
                "S",
                "S2",
                "G_echo",
                "G_FT",
                "G_echo_cached_base",
                "G_echo2_cached_base",
                "S_x2_raw_equal",
                "S_x2_logit_equal",
                "G_echo_x2_raw_equal",
                "G_echo_x2_logit_equal",
                "GS_raw_equal",
                "GS_logit_equal",
                "GS_cached_raw_equal",
                "GS_cached_logit_equal",
            )
        }
        for d in range(nd):
            if n < 26218:
                dd = t3_dir / f"n{n}_draw{d}"
                ps = np.load(dd / "S" / fname).astype(np.float32)
                ps2 = np.load(dd / "S2" / fname).astype(np.float32)
                pg = np.load(dd / "G_echo" / fname).astype(np.float32)
                pft = np.load(dd / "G_FT" / fname).astype(np.float32)
                pg_cb = np.load(dd / "G_echo_cached" / fname).astype(np.float32)
                pg_cb2 = np.load(dd / "G_echo2_cached" / fname).astype(np.float32)
            else:
                s_seed = SEEDS[d]
                s2_seed = SEEDS[(d + 1) % 3]
                sl = slice(None) if native12 else EN_TO_11_IDX
                ps = np.load(en_runs / f"trials/DGRNET_seed{s_seed}/val_probs.npy")[:, sl].astype(np.float32)
                ps2 = np.load(en_runs / f"trials/DGRNET_seed{s2_seed}/val_probs.npy")[:, sl].astype(np.float32)
                pg = np.load(en_runs / f"trials/FROZEN_seed{s_seed}/val_probs.npy")[:, sl].astype(np.float32)
                pg2 = np.load(en_runs / f"trials/FROZEN_seed{s2_seed}/val_probs.npy")[:, sl].astype(np.float32)
                pft = np.load(en_runs / f"trials/FT_lr1e-4_ema0995_seed{s_seed}/val_probs.npy")[:, sl].astype(np.float32)
                pg_cb = pg
                pg_cb2 = pg2
            for arr in (ps, ps2, pg, pft, pg_cb, pg_cb2):
                assert arr.shape == va_y.shape and np.isfinite(arr).all()
            bm["S"].append(ps)
            bm["S2"].append(ps2)
            bm["G_echo"].append(pg)
            bm["G_FT"].append(pft)
            bm["G_echo_cached_base"].append(pg_cb)
            bm["G_echo2_cached_base"].append(pg_cb2)
            bm["S_x2_raw_equal"].append((0.5 * ps + 0.5 * ps2).astype(np.float32))
            bm["S_x2_logit_equal"].append(logit_equal_fusion(ps, ps2))
            bm["G_echo_x2_raw_equal"].append((0.5 * pg_cb + 0.5 * pg_cb2).astype(np.float32))
            bm["G_echo_x2_logit_equal"].append(logit_equal_fusion(pg_cb, pg_cb2))
            bm["GS_raw_equal"].append((0.5 * pg + 0.5 * ps).astype(np.float32))
            bm["GS_logit_equal"].append(logit_equal_fusion(pg, ps))
            bm["GS_cached_raw_equal"].append((0.5 * pg_cb + 0.5 * ps).astype(np.float32))
            bm["GS_cached_logit_equal"].append(logit_equal_fusion(pg_cb, ps))
        if n == 26218:
            bm["S_x2_distinct_raw"] = [(0.5 * bm["S"][a] + 0.5 * bm["S"][b]).astype(np.float32) for a, b in DGR_PAIRS]
            bm["S_x2_distinct_logit"] = [logit_equal_fusion(bm["S"][a], bm["S"][b]) for a, b in DGR_PAIRS]
            bm["G_echo_x2_distinct_logit"] = [
                logit_equal_fusion(bm["G_echo"][a], bm["G_echo"][b]) for a, b in DGR_PAIRS
            ]
        preds[n] = bm
    return va_y, preds


def _eval_worker(task: tuple[int, str, bool]) -> tuple[int, str, dict[str, Any]]:
    n, m, is_pair = task
    res = _eval_member_fast_T(
        _STATE["val_y"],
        _STATE["preds"][n][m],
        _STATE["pc_T"],
        _STATE["sc_map"][n],
        is_pair_ensemble=is_pair,
    )
    return n, m, res


def _run_boot_cache(
    val_y: np.ndarray,
    preds: dict[int, dict[str, list[np.ndarray]]],
    budgets_map: dict[int, int],
    methods: tuple[str, ...],
    n_boot: int,
    full_n: int,
) -> dict[tuple[int, str], dict[str, Any]]:
    n_val = len(val_y)
    rng_pat = np.random.default_rng(2026)
    pc = np.empty((n_boot, n_val), dtype=np.float64)
    for b in range(n_boot):
        pc[b] = np.bincount(rng_pat.integers(n_val, size=n_val), minlength=n_val)
    pc_T = np.ascontiguousarray(pc.T)

    sc_map: dict[int, np.ndarray] = {}
    tasks: list[tuple[int, str, bool]] = []
    for n, nd in budgets_map.items():
        rng_sc = np.random.default_rng(2026 + n)
        sc = np.empty((n_boot, nd), dtype=np.int64)
        for b in range(n_boot):
            sc[b] = np.bincount(rng_sc.integers(nd, size=nd), minlength=nd)
        sc_map[n] = sc
        for m in methods:
            if m in preds[n]:
                is_pair = (n == full_n) and (m in ("S_x2_distinct_raw", "S_x2_distinct_logit", "G_echo_x2_distinct_logit"))
                tasks.append((n, m, is_pair))

    _STATE.clear()
    _STATE.update({"val_y": val_y, "pc_T": pc_T, "sc_map": sc_map, "preds": preds})
    ctx = mp.get_context("fork")
    out: dict[tuple[int, str], dict[str, Any]] = {}
    with ctx.Pool(processes=min(N_WORKERS, len(tasks))) as pool:
        for n, m, res in pool.imap_unordered(_eval_worker, tasks):
            out[(n, m)] = res
    _STATE.clear()
    return out


def _logor_worker(task: tuple[int, int, int, str]) -> dict[str, Any]:
    n, nd, j, lab = task
    yj = _STATE["val_y"][:, j].astype(np.int8)
    pc = _STATE["pc"]
    n_boot = pc.shape[0]
    w_sc = _STATE["w_sc_map"][n]
    w_sum = _STATE["w_sum_map"][n]
    preds_n = _STATE["preds"][n]
    cohort_tag = _STATE["cohort_tag"]

    k_pos = int(yj.sum())
    keys = (
        "logOR_G_given_S",
        "logOR_S2_given_S",
        "delta_logOR_G_minus_S2",
        "lr2_G_given_S",
        "lr2_S2_given_S",
        "delta_lr2_G_minus_S2",
    )
    pt_d: dict[str, list[float]] = {k: [] for k in keys}
    b_d: dict[str, np.ndarray] = {k: np.empty((nd, n_boot), dtype=np.float64) for k in keys}
    ones = np.ones(len(yj), dtype=np.float64)

    for d in range(nd):
        ps = preds_n["S"][d][:, j]
        ps2 = preds_n["S2"][d][:, j]
        pg = preds_n["G_echo"][d][:, j]
        ls = logit_clip(ps)
        ls2 = logit_clip(ps2)
        lg = logit_clip(pg)
        zs = (ls - ls.mean()) / max(float(ls.std()), 1e-8)
        zs2 = (ls2 - ls2.mean()) / max(float(ls2.std()), 1e-8)
        zg = (lg - lg.mean()) / max(float(lg.std()), 1e-8)

        X_s = np.column_stack([ones, zs])
        X_sg = np.column_stack([ones, zs, zg])
        X_ss2 = np.column_stack([ones, zs, zs2])

        _, ll_s = _fit_logreg_with_ll(yj, X_s)
        b_sg, ll_sg = _fit_logreg_with_ll(yj, X_sg)
        b_ss2, ll_ss2 = _fit_logreg_with_ll(yj, X_ss2)
        bg = float(b_sg[2])
        bs2 = float(b_ss2[2])
        lr_g = 2.0 * (ll_sg - ll_s)
        lr_s2 = 2.0 * (ll_ss2 - ll_s)

        pt_d["logOR_G_given_S"].append(bg)
        pt_d["logOR_S2_given_S"].append(bs2)
        pt_d["delta_logOR_G_minus_S2"].append(bg - bs2)
        pt_d["lr2_G_given_S"].append(lr_g)
        pt_d["lr2_S2_given_S"].append(lr_s2)
        pt_d["delta_lr2_G_minus_S2"].append(lr_g - lr_s2)

        for b in range(n_boot):
            wb = pc[b]
            _, ll_sb = _fit_logreg_with_ll(yj, X_s, wb)
            b_sgb, ll_sgb = _fit_logreg_with_ll(yj, X_sg, wb)
            b_ss2b, ll_ss2b = _fit_logreg_with_ll(yj, X_ss2, wb)
            bgb = float(b_sgb[2])
            bs2b = float(b_ss2b[2])
            lrgb = 2.0 * (ll_sgb - ll_sb)
            lrs2b = 2.0 * (ll_ss2b - ll_sb)
            b_d["logOR_G_given_S"][d, b] = bgb
            b_d["logOR_S2_given_S"][d, b] = bs2b
            b_d["delta_logOR_G_minus_S2"][d, b] = bgb - bs2b
            b_d["lr2_G_given_S"][d, b] = lrgb
            b_d["lr2_S2_given_S"][d, b] = lrs2b
            b_d["delta_lr2_G_minus_S2"][d, b] = lrgb - lrs2b

    row: dict[str, Any] = {
        "cohort": cohort_tag,
        "n_patients": n,
        "n_draws": nd,
        "label": lab,
        "n_val_pos": k_pos,
    }
    for k in keys:
        pt_v = float(np.nanmean(pt_d[k]))
        comb_b = np.sum(np.where(w_sc > 0, b_d[k] * w_sc, 0.0), axis=0) / w_sum
        ci = summarize_ci(comb_b)
        row[k] = pt_v
        row[f"{k}_lo"] = ci["ci95_low"]
        row[f"{k}_hi"] = ci["ci95_high"]
        if k.startswith("delta_") or k.startswith("logOR_"):
            row[f"{k}_p_raw"] = _boot_p_two_sided(comb_b)
    return row


def run_logor_vs_sprime(
    cohort_tag: str,
    val_y: np.ndarray,
    preds: dict[int, dict[str, list[np.ndarray]]],
    budgets_list: list[int],
    budgets_map: dict[int, int],
    n_boot: int = 2000,
) -> pd.DataFrame:
    t0 = time.monotonic()
    n_val = len(val_y)
    rng_pat = np.random.default_rng(4026)
    pc = np.empty((n_boot, n_val), dtype=np.float64)
    for b in range(n_boot):
        idx = rng_pat.integers(0, n_val, size=n_val)
        pc[b] = np.bincount(idx, minlength=n_val).astype(np.float64)

    w_sc_map, w_sum_map = {}, {}
    tasks: list[tuple[int, int, int, str]] = []
    for n in budgets_list:
        nd = budgets_map[n]
        rng_sc = np.random.default_rng(5026 + n)
        sc = np.empty((n_boot, nd), dtype=np.int64)
        for b in range(n_boot):
            sc[b] = np.bincount(rng_sc.integers(nd, size=nd), minlength=nd)
        w_sc = sc.T.astype(np.float64)
        w_sc_map[n] = w_sc
        w_sum_map[n] = np.sum(w_sc, axis=0)
        for j, lab in enumerate(SHORT_LABELS):
            tasks.append((n, nd, j, lab))

    _STATE.clear()
    _STATE.update({
        "cohort_tag": cohort_tag,
        "val_y": val_y,
        "pc": pc,
        "w_sc_map": w_sc_map,
        "w_sum_map": w_sum_map,
        "preds": preds,
    })
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=min(N_WORKERS, len(tasks))) as pool:
        rows = pool.map(_logor_worker, tasks)
    _STATE.clear()

    df = pd.DataFrame(rows)
    for col_base in ("delta_logOR_G_minus_S2", "delta_lr2_G_minus_S2", "logOR_G_given_S"):
        df[f"{col_base}_p_holm_10"] = np.nan
        df[f"{col_base}_p_holm_11"] = np.nan
        for n in budgets_list:
            m11 = df["n_patients"] == n
            m10 = m11 & (df["label"] != "SHD")
            df.loc[m10, f"{col_base}_p_holm_10"] = _holm_adjust(df.loc[m10, f"{col_base}_p_raw"].to_numpy())
            df.loc[m11, f"{col_base}_p_holm_11"] = _holm_adjust(df.loc[m11, f"{col_base}_p_raw"].to_numpy())
    print(f"[Step12 log-OR vs S' {cohort_tag}] Done ({len(tasks)} tasks) in {time.monotonic()-t0:.1f}s", flush=True)
    return df


def run_analyze() -> None:
    t0 = time.monotonic()
    n_boot = 4000
    methods_eval = (
        "S",
        "G_echo",
        "G_FT",
        "S_x2_raw_equal",
        "S_x2_logit_equal",
        "G_echo_x2_raw_equal",
        "G_echo_x2_logit_equal",
        "GS_raw_equal",
        "GS_logit_equal",
        "GS_cached_logit_equal",
        "S_x2_distinct_raw",
        "S_x2_distinct_logit",
        "G_echo_x2_distinct_logit",
    )

    print("[Step12 Analyze] Loading MIMIC strict & EchoNext val predictions...", flush=True)
    mimic_y, mimic_preds = _load_mimic_predictions("strict")
    en_y11, en_preds11 = _load_echonext_with_gx2(native12=False)
    en_y12, en_preds12 = _load_echonext_with_gx2(native12=True)

    print(f"[Step12 Analyze] Running {n_boot}-draw bootstrap caches...", flush=True)
    mimic_bc = _run_boot_cache(mimic_y, mimic_preds, MIMIC_BUDGETS, methods_eval, n_boot, 30161)
    en11_bc = _run_boot_cache(en_y11, en_preds11, EN_BUDGETS, methods_eval, n_boot, 26218)
    en12_bc = _run_boot_cache(en_y12, en_preds12, EN_BUDGETS, methods_eval, n_boot, 26218)

    # 1) EchoNext native contrasts (11 shared + 12 native)
    en_contrast_rows = []
    for tag, bc, k_dim in (("EchoNext_11shared", en11_bc, 11), ("EchoNext_12native", en12_bc, 12)):
        for n, nd in EN_BUDGETS.items():
            pairs = [
                ("GS_logit_equal_minus_S_x2_raw_equal", "GS_logit_equal", "S_x2_raw_equal", False),
                ("GS_logit_equal_minus_S_x2_logit_equal", "GS_logit_equal", "S_x2_logit_equal", False),
                ("GS_cached_logit_equal_minus_G_echo_x2_logit_equal", "GS_cached_logit_equal", "G_echo_x2_logit_equal", False),
                ("GS_logit_equal_minus_G_echo_x2_logit_equal", "GS_logit_equal", "G_echo_x2_logit_equal", False),
                ("GS_logit_equal_minus_S", "GS_logit_equal", "S", False),
            ]
            if n == 26218:
                pairs.append(("GS_logit_equal_minus_S_x2_distinct_logit", "GS_logit_equal", "S_x2_distinct_logit", True))
                pairs.append(("GS_logit_equal_minus_G_echo_x2_distinct_logit", "GS_logit_equal", "G_echo_x2_distinct_logit", True))
            for cname, ma, mb, is_dp in pairs:
                ra, rb = bc[(n, ma)], bc[(n, mb)]
                st_ap = _dual_ci_contrast(ra, rb, 2 * k_dim + 1, nd, is_distinct_pair_b=is_dp)
                st_au = _dual_ci_contrast(ra, rb, 2 * k_dim, nd, is_distinct_pair_b=is_dp)
                st_shd = _dual_ci_contrast(ra, rb, 2 * k_dim - 1, nd, is_distinct_pair_b=is_dp)
                en_contrast_rows.append({
                    "label_set": tag,
                    "n_patients": n,
                    "n_draws": nd,
                    "contrast": cname,
                    "method_a": ma,
                    "method_b": mb,
                    "macro_auprc_a": float(ra["point_mean"][2 * k_dim + 1]),
                    "macro_auprc_b": float(rb["point_mean"][2 * k_dim + 1]),
                    **{f"macro_auprc_{k}": v for k, v in st_ap.items()},
                    "macro_auroc_delta": st_au["point_delta"],
                    "macro_auroc_boot_lo": st_au["boot_ci95_lo"],
                    "macro_auroc_boot_hi": st_au["boot_ci95_hi"],
                    "shd_auprc_delta": st_shd["point_delta"],
                    "shd_auprc_boot_lo": st_shd["boot_ci95_lo"],
                    "shd_auprc_boot_hi": st_shd["boot_ci95_hi"],
                })
    df_en_contrasts = pd.DataFrame(en_contrast_rows)
    df_en_contrasts.to_csv(REPORTS_ROOT / "step12_echonext_native_contrasts.csv", index=False)

    # 2) EchoNext native per-label crossovers (11 shared + PASP/Macro_12)
    ns_en = np.array(sorted(EN_BUDGETS.keys()), dtype=np.float64)
    mimic_cross = pd.read_csv(REPORTS_ROOT / "panel_c_per_label_crossovers.csv")
    mimic_cross_strict = mimic_cross[mimic_cross["protocol"] == "strict"].copy()
    mimic_map = {
        (r["reference"], r["label"]): r for _, r in mimic_cross_strict.iterrows()
    }

    cross_rows = []
    for ref_m in ("G_echo", "G_FT"):
        # 11 shared outputs + Macro_11
        specs_11 = [(11 + j, lab, en11_bc) for j, lab in enumerate(SHORT_LABELS)] + [(23, "Macro_11", en11_bc)]
        # Add PASP (col 9 -> AUPRC col 12+9=21) and Macro_12 (col 25)
        specs_12 = [(21, "PASP", en12_bc), (25, "Macro_12", en12_bc)]
        for col_idx, lab, bc in specs_11 + specs_12:
            pt_diffs = np.array([
                bc[(int(nv), "S")]["point_mean"][col_idx] - bc[(int(nv), ref_m)]["point_mean"][col_idx]
                for nv in ns_en
            ])
            pt_nstar = _interpolate_crossover(ns_en, pt_diffs)
            boot_nstars = np.empty(n_boot, dtype=np.float64)
            for b in range(n_boot):
                bd = np.array([
                    bc[(int(nv), "S")]["boot_combined"][b, col_idx] - bc[(int(nv), ref_m)]["boot_combined"][b, col_idx]
                    for nv in ns_en
                ])
                boot_nstars[b] = _interpolate_crossover(ns_en, bd)
            pct_gt = float(np.mean(np.isinf(boot_nstars)))
            pct_le100 = float(np.mean(boot_nstars <= 100.0))
            enc = np.where(np.isinf(boot_nstars), 1e9, boot_nstars)
            q025, q50, q975 = np.percentile(enc, [2.5, 50.0, 97.5])
            m_row = mimic_map.get((ref_m, lab))
            cross_rows.append({
                "reference": ref_m,
                "label": lab,
                "en_n_star_point": None if math.isinf(pt_nstar) else float(pt_nstar),
                "en_n_star_censored": ">26218" if math.isinf(pt_nstar) else ("<=100" if pt_nstar <= 100.0 else f"{pt_nstar:.0f}"),
                "en_n_star_boot_med": None if q50 >= 1e8 else float(q50),
                "en_n_star_ci95_lo": None if q025 >= 1e8 else float(q025),
                "en_n_star_ci95_hi": None if q975 >= 1e8 else float(q975),
                "en_pct_boot_gt_26218": pct_gt,
                "en_pct_boot_le_100": pct_le100,
                "mimic_n_star_point": None if m_row is None or pd.isna(m_row["n_star_point"]) else float(m_row["n_star_point"]),
                "mimic_n_star_censored": None if m_row is None else str(m_row["n_star_point_censored"]),
                "mimic_n_star_ci95_lo": None if m_row is None or pd.isna(m_row["n_star_ci95_lo"]) else float(m_row["n_star_ci95_lo"]),
                "mimic_n_star_ci95_hi": None if m_row is None or pd.isna(m_row["n_star_ci95_hi"]) else float(m_row["n_star_ci95_hi"]),
                **{f"en_S_minus_{ref_m}_n{int(nv)}": float(pt_diffs[idx]) for idx, nv in enumerate(ns_en)},
            })
    df_en_cross = pd.DataFrame(cross_rows)
    df_en_cross.to_csv(REPORTS_ROOT / "step12_echonext_per_label_crossovers.csv", index=False)

    # Cross-system crossover rank correlation (10 individual shared findings & all 11 shared outputs)
    corr_summary: dict[str, Any] = {}
    for ref_m in ("G_echo", "G_FT"):
        sub11 = df_en_cross[(df_en_cross["reference"] == ref_m) & (df_en_cross["label"].isin(SHORT_LABELS))].copy()
        sub10 = sub11[sub11["label"] != "SHD"].copy()
        for subset_name, sub in (("10_findings", sub10), ("11_outputs", sub11)):
            # Censoring-aware: encode >max as 1e6
            mx = np.where(sub["mimic_n_star_point"].notna(), sub["mimic_n_star_point"].astype(float), 1e6)
            ex = np.where(sub["en_n_star_point"].notna(), sub["en_n_star_point"].astype(float), 1e6)
            rho_all, p_all = spearmanr(np.log10(mx), np.log10(ex))
            both_fin = sub["mimic_n_star_point"].notna() & sub["en_n_star_point"].notna()
            if int(both_fin.sum()) >= 3:
                rho_fin, p_fin = spearmanr(
                    np.log10(sub.loc[both_fin, "mimic_n_star_point"].astype(float)),
                    np.log10(sub.loc[both_fin, "en_n_star_point"].astype(float)),
                )
            else:
                rho_fin, p_fin = float("nan"), float("nan")
            corr_summary[f"{ref_m}_{subset_name}"] = {
                "n_total": int(len(sub)),
                "n_both_finite": int(both_fin.sum()),
                "spearman_rho_censored": float(rho_all),
                "spearman_p_censored": float(p_all),
                "spearman_rho_finite": float(rho_fin),
                "spearman_p_finite": float(p_fin),
            }

    # 3) Per-label contrasts with Holm correction in BOTH MIMIC_strict & EchoNext
    per_lbl_rows = []
    full_diffs_cache: dict[tuple[str, str, str], tuple[float, np.ndarray]] = {}
    for cohort_tag, bc, budgets_map, full_n in (
        ("MIMIC_strict", mimic_bc, MIMIC_BUDGETS, 30161),
        ("EchoNext", en11_bc, EN_BUDGETS, 26218),
    ):
        for n, nd in budgets_map.items():
            contrast_specs = [
                ("GS_minus_Sx2_raw", "GS_logit_equal", "S_x2_raw_equal"),
                ("GS_minus_Sx2_logit", "GS_logit_equal", "S_x2_logit_equal"),
                ("GS_minus_Gx2_logit", "GS_cached_logit_equal", "G_echo_x2_logit_equal"),
                ("GS_minus_S", "GS_logit_equal", "S"),
            ]
            for cname, ma, mb in contrast_specs:
                ra, rb = bc[(n, ma)], bc[(n, mb)]
                raw_block = []
                for j, lab in enumerate(SHORT_LABELS):
                    col = K + j
                    pt_d = float(ra["point_mean"][col] - rb["point_mean"][col])
                    bdiff = ra["boot_combined"][:, col] - rb["boot_combined"][:, col]
                    ci = summarize_ci(bdiff)
                    p_raw = _boot_p_two_sided(bdiff)
                    if n == full_n:
                        full_diffs_cache[(cohort_tag, cname, lab)] = (pt_d, bdiff)
                    raw_block.append({
                        "cohort": cohort_tag,
                        "n_patients": n,
                        "n_draws": nd,
                        "contrast": cname,
                        "label": lab,
                        "auprc_a": float(ra["point_mean"][col]),
                        "auprc_b": float(rb["point_mean"][col]),
                        "delta": pt_d,
                        "ci95_lo": ci["ci95_low"],
                        "ci95_hi": ci["ci95_high"],
                        "p_raw": p_raw,
                    })
                p11 = np.array([r["p_raw"] for r in raw_block], dtype=np.float64)
                p10 = np.array([r["p_raw"] for r in raw_block if r["label"] != "SHD"], dtype=np.float64)
                adj11 = _holm_adjust(p11)
                adj10 = _holm_adjust(p10)
                i10 = 0
                for idx, r in enumerate(raw_block):
                    r["p_holm_11"] = float(adj11[idx])
                    r["sig_holm_11"] = bool(adj11[idx] < 0.05)
                    if r["label"] != "SHD":
                        r["p_holm_10"] = float(adj10[i10])
                        r["sig_holm_10"] = bool(adj10[i10] < 0.05)
                        i10 += 1
                    else:
                        r["p_holm_10"] = float("nan")
                        r["sig_holm_10"] = False
                    per_lbl_rows.append(r)

    df_per_lbl = pd.DataFrame(per_lbl_rows)
    df_per_lbl.to_csv(REPORTS_ROOT / "step12_per_label_contrasts_holm.csv", index=False)

    # Between-system heterogeneity at full data
    het_rows = []
    for cname in ("GS_minus_Sx2_raw", "GS_minus_Sx2_logit", "GS_minus_Gx2_logit", "GS_minus_S"):
        for lab in SHORT_LABELS:
            dm, bm = full_diffs_cache[("MIMIC_strict", cname, lab)]
            de, be = full_diffs_cache[("EchoNext", cname, lab)]
            vm = float(np.var(bm[np.isfinite(bm)], ddof=1))
            ve = float(np.var(be[np.isfinite(be)], ddof=1))
            wm, we = 1.0 / max(vm, 1e-18), 1.0 / max(ve, 1e-18)
            mu_fe = (wm * dm + we * de) / (wm + we)
            q_stat = wm * ((dm - mu_fe) ** 2) + we * ((de - mu_fe) ** 2)
            p_het = float(1.0 - chi2.cdf(q_stat, df=1))
            i2 = float(max(0.0, (q_stat - 1.0) / q_stat)) if q_stat > 0 else 0.0
            het_rows.append({
                "contrast": cname,
                "label": lab,
                "mimic_delta": dm,
                "echonext_delta": de,
                "same_sign": bool((dm >= 0 and de >= 0) or (dm < 0 and de < 0)),
                "fe_pooled_delta": float(mu_fe),
                "Q_stat": float(q_stat),
                "p_het": p_het,
                "I2": i2,
            })
    df_het = pd.DataFrame(het_rows)
    df_het.to_csv(REPORTS_ROOT / "step12_between_system_heterogeneity.csv", index=False)

    # 4) Conditional log-OR(G | S) vs same-family baseline log-OR(S' | S)
    df_logor_m = run_logor_vs_sprime("MIMIC_strict", mimic_y, mimic_preds, [1000, 3000, 30161], MIMIC_BUDGETS, n_boot=2000)
    df_logor_e = run_logor_vs_sprime("EchoNext", en_y11, en_preds11, [1000, 3000, 26218], EN_BUDGETS, n_boot=2000)
    df_logor = pd.concat([df_logor_m, df_logor_e], ignore_index=True)
    df_logor.to_csv(REPORTS_ROOT / "step12_cond_logor_vs_sprime.csv", index=False)

    # Parity verification against panel_e_overlap_per_label.csv on MIMIC_strict full
    pe = pd.read_csv(REPORTS_ROOT / "panel_e_overlap_per_label.csv")
    pe_m_full = pe[(pe["cohort_mode"] == "MIMIC_strict") & (pe["n_patients"] == 30161)].set_index("label")
    m_full_check = df_logor[(df_logor["cohort"] == "MIMIC_strict") & (df_logor["n_patients"] == 30161)].set_index("label")
    max_logor_err = float(np.max(np.abs(m_full_check["logOR_G_given_S"] - pe_m_full["cond_logOR_G_given_S"])))
    print(f"[Step12 Parity] MIMIC full cond_logOR_G_given_S max|diff| vs panel_e = {max_logor_err:.2e}", flush=True)
    assert max_logor_err < 1e-6, f"logOR parity failed: {max_logor_err}"

    # Write summary JSON & print concise readable tables
    summary = {
        "crossover_rank_correlation": corr_summary,
        "parity_max_logor_err": max_logor_err,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    (REPORTS_ROOT / "step12_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== 1. EchoNext Native Scaling Contrasts (11 shared outputs) ===")
    sub_c = df_en_contrasts[
        (df_en_contrasts["label_set"] == "EchoNext_11shared")
        & (df_en_contrasts["contrast"].isin([
            "GS_logit_equal_minus_S_x2_raw_equal",
            "GS_cached_logit_equal_minus_G_echo_x2_logit_equal",
            "GS_logit_equal_minus_S",
        ]))
    ]
    for _, r in sub_c.iterrows():
        print(
            f"n={int(r['n_patients']):5d} | {r['contrast']:50s} | "
            f"{r['macro_auprc_point_delta']:+.4f} ({r['macro_auprc_boot_ci95_lo']:+.4f}, {r['macro_auprc_boot_ci95_hi']:+.4f})"
        )

    print("\n=== 2. EchoNext vs MIMIC Per-Label Crossovers (S >= G_echo) ===")
    sub_x = df_en_cross[df_en_cross["reference"] == "G_echo"]
    for _, r in sub_x.iterrows():
        m_lo = f"{r['mimic_n_star_ci95_lo']:.0f}" if pd.notna(r["mimic_n_star_ci95_lo"]) else ">30k"
        m_hi = f"{r['mimic_n_star_ci95_hi']:.0f}" if pd.notna(r["mimic_n_star_ci95_hi"]) else ">30k"
        e_lo = f"{r['en_n_star_ci95_lo']:.0f}" if pd.notna(r["en_n_star_ci95_lo"]) else ">26k"
        e_hi = f"{r['en_n_star_ci95_hi']:.0f}" if pd.notna(r["en_n_star_ci95_hi"]) else ">26k"
        print(
            f"{r['label']:8s} | MIMIC: {str(r['mimic_n_star_censored']):>7s} ({m_lo}-{m_hi}) | "
            f"EchoNext: {str(r['en_n_star_censored']):>7s} ({e_lo}-{e_hi})"
        )
    print("Rank correlations:", json.dumps(corr_summary, indent=2))

    print("\n=== 3. Per-Label GS - Sx2 (raw_equal) & GS - Gx2 at Full Data with Holm ===")
    for cname in ("GS_minus_Sx2_raw", "GS_minus_Gx2_logit"):
        print(f"--- {cname} ---")
        for lab in SHORT_LABELS:
            rm = df_per_lbl[(df_per_lbl["cohort"] == "MIMIC_strict") & (df_per_lbl["n_patients"] == 30161) & (df_per_lbl["contrast"] == cname) & (df_per_lbl["label"] == lab)].iloc[0]
            re = df_per_lbl[(df_per_lbl["cohort"] == "EchoNext") & (df_per_lbl["n_patients"] == 26218) & (df_per_lbl["contrast"] == cname) & (df_per_lbl["label"] == lab)].iloc[0]
            print(
                f"{lab:4s} | MIMIC: {rm['delta']:+.4f} [{rm['ci95_lo']:+.4f},{rm['ci95_hi']:+.4f}] pH10={rm['p_holm_10']:.4f} | "
                f"EN: {re['delta']:+.4f} [{re['ci95_lo']:+.4f},{re['ci95_hi']:+.4f}] pH10={re['p_holm_10']:.4f}"
            )

    print("\n=== 4. Per-Label GS - Sx2 (raw_equal) at n=1,000 & n=3,000 with Holm ===")
    for n_m, n_e in ((1000, 1000), (3000, 3000)):
        print(f"--- n={n_m} ---")
        for lab in SHORT_LABELS:
            rm = df_per_lbl[(df_per_lbl["cohort"] == "MIMIC_strict") & (df_per_lbl["n_patients"] == n_m) & (df_per_lbl["contrast"] == "GS_minus_Sx2_raw") & (df_per_lbl["label"] == lab)].iloc[0]
            re = df_per_lbl[(df_per_lbl["cohort"] == "EchoNext") & (df_per_lbl["n_patients"] == n_e) & (df_per_lbl["contrast"] == "GS_minus_Sx2_raw") & (df_per_lbl["label"] == lab)].iloc[0]
            print(
                f"{lab:4s} | MIMIC: {rm['delta']:+.4f} [{rm['ci95_lo']:+.4f},{rm['ci95_hi']:+.4f}] pH10={rm['p_holm_10']:.4f} | "
                f"EN: {re['delta']:+.4f} [{re['ci95_lo']:+.4f},{re['ci95_hi']:+.4f}] pH10={re['p_holm_10']:.4f}"
            )

    print("\n=== 5. Cond. log-OR(G|S) vs Same-Family Baseline log-OR(S'|S) & 2*Delta_LL at Full Data ===")
    for lab in SHORT_LABELS:
        rm = df_logor[(df_logor["cohort"] == "MIMIC_strict") & (df_logor["n_patients"] == 30161) & (df_logor["label"] == lab)].iloc[0]
        re = df_logor[(df_logor["cohort"] == "EchoNext") & (df_logor["n_patients"] == 26218) & (df_logor["label"] == lab)].iloc[0]
        print(
            f"{lab:4s} | MIMIC logOR G|S={rm['logOR_G_given_S']:+.2f} S'|S={rm['logOR_S2_given_S']:+.2f} "
            f"dLR={rm['delta_lr2_G_minus_S2']:+.1f} [{rm['delta_lr2_G_minus_S2_lo']:+.1f},{rm['delta_lr2_G_minus_S2_hi']:+.1f}] pH10={rm['delta_lr2_G_minus_S2_p_holm_10']:.4f} | "
            f"EN logOR G|S={re['logOR_G_given_S']:+.2f} S'|S={re['logOR_S2_given_S']:+.2f} "
            f"dLR={re['delta_lr2_G_minus_S2']:+.1f} [{re['delta_lr2_G_minus_S2_lo']:+.1f},{re['delta_lr2_G_minus_S2_hi']:+.1f}] pH10={re['delta_lr2_G_minus_S2_p_holm_10']:.4f}"
        )

    print(f"\n[Step12 Analyze] Finished in {time.monotonic()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=("all", "train", "analyze"), default="all")
    args = ap.parse_args()

    assert_test_seal()
    if args.phase == "all":
        # Run train and analyze in separate processes so CUDA is never initialized before fork Pool
        subprocess.check_call([PYTHON_BIN, str(Path(__file__).resolve()), "--phase", "train"])
        subprocess.check_call([PYTHON_BIN, str(Path(__file__).resolve()), "--phase", "analyze"])
    elif args.phase == "train":
        run_train_echonext_g_cached()
    elif args.phase == "analyze":
        run_analyze()
    assert_test_seal()
    print("[Step12] TEST SEAL VERIFIED INTACT (15 lines, exact SHA-256).", flush=True)


if __name__ == "__main__":
    main()

