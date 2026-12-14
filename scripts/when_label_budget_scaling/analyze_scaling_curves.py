#!/usr/bin/env python3
"""Analyze Track 1: Low-data recipe scaling, strict-n fusion, S capacity scaling, crossovers & frozen rule."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.fit_probability_calibration_and_fusion import DGR_PAIRS, SEEDS
from shd.constants import LABEL_COLUMNS
from shd.data.test_guard import verify_test_locks
from shd.experiments.echonext_budget import apply_fusion, calibrate, calibrated, logistic_fit
from shd.experiments.echonext_calgrid_bce import equal_patient_weights, grid_alpha
from shd.utils.paths import get_path
from shd.protocol.metrics_and_bootstrap import (
    eval_member_bootstrap,
    generate_patient_seed_draws,
    summarize_ci,
)

SHORT_LABELS = ("LVEF", "LVWT", "AS", "AR", "MR", "TR", "PR", "RV", "EFF", "TRV", "SHD")
LABELS = (*SHORT_LABELS, "Macro (11)")
K = len(LABEL_COLUMNS)
AU_COLS = np.r_[0:K, 2 * K]
AP_COLS = np.r_[K : 2 * K, 2 * K + 1]

BUDGET_DRAWS = {100: 5, 300: 5, 1000: 3, 3000: 3, 10000: 3}
FULL_N = 30161
SIZES = ("DGRNet-tiny", "DGRNet-small", "DGRNet", "DGRNet-xlarge")
SIZE_PARAMS = {
    "DGRNet-tiny": 107475,
    "DGRNet-small": 265219,
    "DGRNet": 734307,
    "DGRNet-xlarge": 1721635,
}
PRIMARY_GSECG_COST_ORDER = (
    "S",
    "S_x2_raw_equal",
    "G_echo",
    "GS_raw_equal",
    "GS_logit_equal",
    "GS_cal_equal_oof",
    "GS_cal_grid_oof",
    "GS_logit_ridge_oof",
    "G_FT",
)
CEILING_COST_ORDER = (
    *PRIMARY_GSECG_COST_ORDER,
    "G_FT_x2_raw_equal",
    "FT_S_raw_equal",
)
RECIPE_COST_ORDER = PRIMARY_GSECG_COST_ORDER
PARSIMONY_TOL = 0.002
EQUIV_TOL = 0.005


def _safe_calibrate(
    oof_probs: np.ndarray,
    oof_y: np.ndarray,
    weights: np.ndarray,
    patient_keys: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Per-label Platt calibration with strict rare-label safety guard."""
    coef = np.tile(np.array([1.0, 0.0], dtype=np.float64), (K, 1))
    fallbacks = []
    # Check patient-level positives per label
    df_tmp = pd.DataFrame({"pk": patient_keys})
    valid_labels = []
    for j in range(K):
        pos_pts = df_tmp.loc[oof_y[:, j] > 0.5, "pk"].nunique()
        neg_pts = df_tmp.loc[oof_y[:, j] <= 0.5, "pk"].nunique()
        if pos_pts >= 2 and neg_pts >= 2:
            valid_labels.append(j)
        else:
            fallbacks.append({"label": SHORT_LABELS[j], "reason": f"pos_pts={pos_pts},neg_pts={neg_pts}"})

    fitted, audit = calibrate(oof_probs, oof_y, weights)
    for j in valid_labels:
        if audit.get("converged", False) or np.all(np.isfinite(fitted[j])):
            coef[j] = fitted[j]
        else:
            fallbacks.append({"label": SHORT_LABELS[j], "reason": "nonfinite_or_unconverged"})
    return coef, {"converged": bool(audit.get("converged", False)), "fallbacks": fallbacks}


def _safe_grid_alpha(
    oof_y: np.ndarray,
    pa_cal: np.ndarray,
    pc_cal: np.ndarray,
    weights: np.ndarray,
    patient_keys: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Run grid_alpha on OOF with fallback to 0.5 when a rare label lacks >= 2 positive patients."""
    alpha = np.full(K, 0.5, dtype=np.float64)
    fb_count = 0
    df_tmp = pd.DataFrame({"pk": patient_keys})
    fit_alpha, _ = grid_alpha(oof_y, pa_cal, pc_cal, weights, penalty=0.01)
    for j in range(K):
        pos_pts = df_tmp.loc[oof_y[:, j] > 0.5, "pk"].nunique()
        neg_pts = df_tmp.loc[oof_y[:, j] <= 0.5, "pk"].nunique()
        if pos_pts >= 2 and neg_pts >= 2 and np.isfinite(fit_alpha[j]):
            alpha[j] = float(fit_alpha[j])
        else:
            fb_count += 1
    return alpha, fb_count


def _safe_logit_ridge(
    oof_y: np.ndarray,
    pa_cal: np.ndarray,
    pc_cal: np.ndarray,
    weights: np.ndarray,
    patient_keys: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Fit shrunk logistic stacking on OOF (logit_a, logit_c, 1) -> target [0.5, 0.5, 0.0]."""
    za = logit(np.clip(pa_cal.astype(np.float64), 1e-6, 1 - 1e-6))
    zc = logit(np.clip(pc_cal.astype(np.float64), 1e-6, 1 - 1e-6))
    feat = np.stack((za, zc, np.ones_like(za)), axis=-1)
    coef, audit = logistic_fit(
        feat,
        oof_y,
        weights,
        ridge=0.1,
        target=[0.5, 0.5, 0.0],
        bounds=[(0.0, 4.0), (0.0, 4.0), (-10.0, 10.0)],
    )
    df_tmp = pd.DataFrame({"pk": patient_keys})
    fb_count = 0
    for j in range(K):
        pos_pts = df_tmp.loc[oof_y[:, j] > 0.5, "pk"].nunique()
        neg_pts = df_tmp.loc[oof_y[:, j] <= 0.5, "pk"].nunique()
        if pos_pts < 2 or neg_pts < 2 or not np.all(np.isfinite(coef[j])):
            coef[j] = np.array([0.5, 0.5, 0.0], dtype=np.float64)
            fb_count += 1
    return coef, fb_count


def _logit_equal(pa: np.ndarray, pc: np.ndarray) -> np.ndarray:
    za = logit(np.clip(pa.astype(np.float64), 1e-6, 1 - 1e-6))
    zc = logit(np.clip(pc.astype(np.float64), 1e-6, 1 - 1e-6))
    return expit(0.5 * za + 0.5 * zc).astype(np.float32)


def _assemble_oof(run_dir: Path, oof_name: str, expected_rows: np.ndarray, expected_y: np.ndarray) -> np.ndarray:
    idx_parts, y_parts, p_parts = [], [], []
    for f in range(5):
        fdir = run_dir / f"fold{f}"
        idx_parts.append(np.load(fdir / f"{oof_name}_indices.npy"))
        y_parts.append(np.load(fdir / f"{oof_name}_labels.npy"))
        p_parts.append(np.load(fdir / f"{oof_name}_probs.npy"))
    all_idx = np.concatenate(idx_parts, axis=0)
    all_y = np.concatenate(y_parts, axis=0)
    all_p = np.concatenate(p_parts, axis=0)
    order = np.argsort(all_idx)
    all_idx, all_y, all_p = all_idx[order], all_y[order], all_p[order]
    np.testing.assert_array_equal(all_idx, np.sort(expected_rows))
    np.testing.assert_array_equal(all_y, expected_y)
    assert np.isfinite(all_p).all()
    return all_p


def _crossover_n(ns: list[float], diffs: list[float], target: float = 0.0, increasing: bool = True) -> tuple[str, float | None, bool]:
    """Find log-linear crossover where diffs crosses target (upward if increasing else downward)."""
    s = [d - target if increasing else target - d for d in diffs]
    # Check monotonic sign transitions across consecutive budgets
    crossings = []
    for i in range(len(ns) - 1):
        if s[i] < 0.0 and s[i + 1] >= 0.0:
            frac = -s[i] / (s[i + 1] - s[i]) if s[i + 1] != s[i] else 0.0
            n_star = float(np.exp(np.log(ns[i]) + frac * (np.log(ns[i + 1]) - np.log(ns[i]))))
            crossings.append(n_star)
    non_mono = any(s[i] >= 0 and s[i + 1] < 0 for i in range(len(ns) - 1))
    if not crossings:
        if all(v >= 0 for v in s):
            return f"<= {int(ns[0])}", float(ns[0]), non_mono
        if all(v < 0 for v in s):
            return f"> {int(ns[-1])}", float(ns[-1]), non_mono
        return "mixed", None, True
    last_n = crossings[-1]
    return f"{last_n:.0f}", last_n, (len(crossings) > 1 or non_mono)


def main() -> None:
    locks_dir = get_path("checkpoints", "governance_locks")
    verify_test_locks(locks_dir)

    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    m_dir = runs_dir / "manifests"
    t1_dir = runs_dir / "track1_low_data"
    t1_mdir = t1_dir / "manifests"
    rep_dir = get_path("results", "root") / "track1_low_data"
    rep_dir.mkdir(parents=True, exist_ok=True)

    train_map = pd.read_csv(m_dir / "train_row_map.csv", usecols=["row_index_in_split", "patient_key"], dtype={"patient_key": str})
    train_labels = np.load(m_dir / "train_labels.npy")
    val_idx = np.load(m_dir / "val_indices.npy")
    val_y = np.load(m_dir / "val_labels.npy")[val_idx]

    # Precompute fusion predictions per (n, draw)
    budget_probs: dict[int, dict[str, list[np.ndarray]]] = {}
    oof_audit_rows = []

    for n, n_draws in BUDGET_DRAWS.items():
        bmap: dict[str, list[np.ndarray]] = {m: [] for m in (
            "S", "S2", "G_echo", "G_FT",
            "GS_raw_equal", "GS_logit_equal", "GS_cal_equal_oof", "GS_cal_grid_oof", "GS_logit_ridge_oof",
            "S_x2_raw_equal", "S_x2_logit_equal", "S_x2_cal_equal_oof", "FT_S_raw_equal",
        )}
        for d in range(n_draws):
            draw_dir = t1_dir / f"n{n}_draw{d}"
            rows = np.sort(np.load(t1_mdir / f"n{n}_draw{d}_indices.npy").astype(np.int64))
            y_oof = train_labels[rows]
            pk_oof = train_map.iloc[rows]["patient_key"].to_numpy()
            w_oof = equal_patient_weights(pk_oof)

            def _load_val(sub: str) -> np.ndarray:
                p = np.load(draw_dir / sub / "val_probs.npy")
                assert p.shape == val_y.shape and np.isfinite(p).all()
                return p

            p_s = _load_val("S")
            p_s2 = _load_val("S2")
            p_g = _load_val("G_echo")
            p_ft = _load_val("G_FT")

            oof_s = _assemble_oof(draw_dir / "oof_S", "oof", rows, y_oof)
            oof_g = _assemble_oof(draw_dir / "oof_G_echo", "oof", rows, y_oof)

            c_g, aud_g = _safe_calibrate(oof_g, y_oof, w_oof, pk_oof)
            c_s, aud_s = _safe_calibrate(oof_s, y_oof, w_oof, pk_oof)

            pg_cal_oof = calibrated(oof_g, c_g)
            ps_cal_oof = calibrated(oof_s, c_s)

            alpha_gs, fb_gs = _safe_grid_alpha(y_oof, pg_cal_oof, ps_cal_oof, w_oof, pk_oof)
            coef_ridge, fb_r = _safe_logit_ridge(y_oof, pg_cal_oof, ps_cal_oof, w_oof, pk_oof)

            oof_audit_rows.append({
                "n_patients": n, "draw": d, "n_ecgs": len(rows),
                "cal_fb_G": len(aud_g["fallbacks"]), "cal_fb_S": len(aud_s["fallbacks"]),
                "grid_fb_GS": fb_gs, "ridge_fb_GS": fb_r,
            })

            bmap["S"].append(p_s)
            bmap["S2"].append(p_s2)
            bmap["G_echo"].append(p_g)
            bmap["G_FT"].append(p_ft)
            bmap["GS_raw_equal"].append((0.5 * p_g + 0.5 * p_s).astype(np.float32))
            bmap["GS_logit_equal"].append(_logit_equal(p_g, p_s))
            bmap["GS_cal_equal_oof"].append(apply_fusion(p_g, p_s, {"kind": "probability", "calibration": True, "A_calibration": c_g, "C_calibration": c_s, "alpha": [0.5] * K}))
            bmap["GS_cal_grid_oof"].append(apply_fusion(p_g, p_s, {"kind": "probability", "calibration": True, "A_calibration": c_g, "C_calibration": c_s, "alpha": alpha_gs.tolist()}))
            bmap["GS_logit_ridge_oof"].append(apply_fusion(p_g, p_s, {"kind": "stack", "calibration": True, "A_calibration": c_g, "C_calibration": c_s, "coefficients": coef_ridge.tolist()}))
            bmap["S_x2_raw_equal"].append((0.5 * p_s + 0.5 * p_s2).astype(np.float32))
            bmap["S_x2_logit_equal"].append(_logit_equal(p_s, p_s2))
            # Apply oof_S calibration symmetrically to both i.i.d. seeds S and S2
            bmap["S_x2_cal_equal_oof"].append(apply_fusion(p_s, p_s2, {"kind": "probability", "calibration": True, "A_calibration": c_s, "C_calibration": c_s, "alpha": [0.5] * K}))
            bmap["FT_S_raw_equal"].append((0.5 * p_ft + 0.5 * p_s).astype(np.float32))
        budget_probs[n] = bmap

    # Full dataset n = 30161 from p0_core & p0_fusion
    p0c = runs_dir / "p0_core"
    p0f = runs_dir / "p0_fusion"
    p_s_full = [np.load(p0c / f"DGRNet_seed{s}" / "val_probs.npy") for s in SEEDS]
    p_g_full = [np.load(p0c / f"ECGFounder-Frozen_seed{s}" / "val_probs.npy") for s in SEEDS]
    p_ft_full = [np.load(p0c / f"ECGFounder-FT_seed{s}" / "val_probs.npy") for s in SEEDS]
    budget_probs[FULL_N] = {
        "S": p_s_full,
        "G_echo": p_g_full,
        "G_FT": p_ft_full,
        "GS_raw_equal": [(0.5 * g + 0.5 * s).astype(np.float32) for g, s in zip(p_g_full, p_s_full)],
        "GS_logit_equal": [_logit_equal(g, s) for g, s in zip(p_g_full, p_s_full)],
        "S_x2_raw_equal": [(0.5 * p_s_full[a] + 0.5 * p_s_full[b]).astype(np.float32) for a, b in ((0, 1), (0, 2), (1, 2))],
        "S_x2_logit_equal": [_logit_equal(p_s_full[a], p_s_full[b]) for a, b in ((0, 1), (0, 2), (1, 2))],
        "G_FT_x2_raw_equal": [(0.5 * p_ft_full[a] + 0.5 * p_ft_full[b]).astype(np.float32) for a, b in ((0, 1), (0, 2), (1, 2))],
        "FT_S_raw_equal": [(0.5 * ft + 0.5 * s).astype(np.float32) for ft, s in zip(p_ft_full, p_s_full)],
        "GS_cal_grid_Tfusion": [np.load(p0f / "GS_ECG" / f"seed{s}" / "cal_grid" / "val_probs.npy") for s in SEEDS],
        "S_x2_cal_grid_Tfusion": [np.load(p0f / "DGRNet_x2" / f"seed{sa}_seed{sb}" / "cal_grid" / "val_probs.npy") for sa, sb in DGR_PAIRS],
    }

    # Bootstrap evaluation across n & methods
    overall_rows, per_label_rows = [], []
    boot_cache: dict[tuple[int, str], dict[str, Any]] = {}
    for n, mmap in budget_probs.items():
        n_mem_ref = len(mmap["S"])
        pc, sc = generate_patient_seed_draws(len(val_y), n_boot=1000, n_seeds=n_mem_ref, seed=2026)
        for mname, plist in mmap.items():
            is_pair = (n == FULL_N and mname in {"S_x2_raw_equal", "S_x2_logit_equal", "S_x2_cal_grid_Tfusion", "G_FT_x2_raw_equal"})
            res = eval_member_bootstrap(val_y, plist, pc, sc, is_pair_ensemble=is_pair)
            boot_cache[(n, mname)] = res
            macro_au_ci = summarize_ci(res["boot_combined"][:, 2 * K])
            macro_ap_ci = summarize_ci(res["boot_combined"][:, 2 * K + 1])
            shd_au_ci = summarize_ci(res["boot_combined"][:, K - 1])
            shd_ap_ci = summarize_ci(res["boot_combined"][:, 2 * K - 1])
            overall_rows.append({
                "n_patients": int(n),
                "method": mname,
                "n_draws": int(len(plist)),
                "mean_auprc": float(res["point_mean"][2 * K + 1]),
                "mean_auprc_sd": float(res["point_sd"][2 * K + 1]),
                "mean_auprc_lo": macro_ap_ci["ci95_low"],
                "mean_auprc_hi": macro_ap_ci["ci95_high"],
                "mean_auroc": float(res["point_mean"][2 * K]),
                "mean_auroc_sd": float(res["point_sd"][2 * K]),
                "mean_auroc_lo": macro_au_ci["ci95_low"],
                "mean_auroc_hi": macro_au_ci["ci95_high"],
                "shd_auprc": float(res["point_mean"][2 * K - 1]),
                "shd_auprc_sd": float(res["point_sd"][2 * K - 1]),
                "shd_auprc_lo": shd_ap_ci["ci95_low"],
                "shd_auprc_hi": shd_ap_ci["ci95_high"],
                "shd_auroc": float(res["point_mean"][K - 1]),
                "shd_auroc_sd": float(res["point_sd"][K - 1]),
                "shd_auroc_lo": shd_au_ci["ci95_low"],
                "shd_auroc_hi": shd_au_ci["ci95_high"],
            })
            for j, lbl in enumerate(LABELS):
                au_idx = j if j < K else 2 * K
                ap_idx = (K + j) if j < K else (2 * K + 1)
                per_label_rows.append({
                    "n_patients": int(n),
                    "method": mname,
                    "label": lbl,
                    "auprc": float(res["point_mean"][ap_idx]),
                    "auprc_sd": float(res["point_sd"][ap_idx]),
                    "auroc": float(res["point_mean"][au_idx]),
                    "auroc_sd": float(res["point_sd"][au_idx]),
                })

    df_overall = pd.DataFrame(overall_rows)
    df_per_label = pd.DataFrame(per_label_rows)

    # Crossover points n* per label
    ns_all = [100.0, 300.0, 1000.0, 3000.0, 10000.0, float(FULL_N)]
    crossover_rows = []
    for metric_col in ("auprc", "auroc"):
        for lbl in LABELS:
            sub = df_per_label[df_per_label["label"] == lbl].set_index(["n_patients", "method"])[metric_col]
            d_s_g = [float(sub[(int(n), "S")] - sub[(int(n), "G_echo")]) for n in ns_all]
            d_s_ft = [float(sub[(int(n), "S")] - sub[(int(n), "G_FT")]) for n in ns_all]
            # Beyond-ensemble GS advantage over S_x2_raw_equal
            d_gs_sx2 = [float(sub[(int(n), "GS_raw_equal")] - sub[(int(n), "S_x2_raw_equal")]) for n in ns_all]
            s_ge_g_str, s_ge_g_num, nm1 = _crossover_n(ns_all, d_s_g, 0.0, increasing=True)
            s_ge_ft_str, s_ge_ft_num, nm2 = _crossover_n(ns_all, d_s_ft, 0.0, increasing=True)
            gs_fade_str, gs_fade_num, nm3 = _crossover_n(ns_all, d_gs_sx2, 0.003, increasing=False)
            crossover_rows.append({
                "metric": metric_col,
                "label": lbl,
                "n_star_S_ge_G_echo": s_ge_g_str,
                "n_star_S_ge_G_echo_num": s_ge_g_num,
                "n_star_S_ge_G_FT": s_ge_ft_str,
                "n_star_S_ge_G_FT_num": s_ge_ft_num,
                "n_star_GS_raw_minus_Sx2_le_0003": gs_fade_str,
                "n_star_GS_fade_num": gs_fade_num,
                "non_monotonic": bool(nm1 or nm2 or nm3),
                **{f"S_minus_G_{int(n)}": d_s_g[i] for i, n in enumerate(ns_all)},
            })
    df_cross = pd.DataFrame(crossover_rows)

    # S Capacity Scaling at n = 300 and n = 1000
    cap_rows = []
    for n in (300, 1000):
        n_draws = BUDGET_DRAWS[n]
        pc, sc = generate_patient_seed_draws(len(val_y), n_boot=1000, n_seeds=n_draws, seed=2026)
        size_res = {}
        for sz in SIZES:
            plist_s = []
            plist_gs_raw = []
            plist_gs_logit = []
            for d in range(n_draws):
                draw_dir = t1_dir / f"n{n}_draw{d}"
                s_dir = draw_dir / ("S" if sz == "DGRNet" else f"size_{sz}")
                p_s = np.load(s_dir / "val_probs.npy")
                p_g = np.load(draw_dir / "G_echo" / "val_probs.npy")
                plist_s.append(p_s)
                plist_gs_raw.append((0.5 * p_g + 0.5 * p_s).astype(np.float32))
                plist_gs_logit.append(_logit_equal(p_g, p_s))
            for mode, plist in (("standalone_S", plist_s), ("GS_raw_equal", plist_gs_raw), ("GS_logit_equal", plist_gs_logit)):
                res = eval_member_bootstrap(val_y, plist, pc, sc)
                size_res[(sz, mode)] = res
        # Tabulate with paired deltas vs default DGRNet (0.734M)
        for sz in SIZES:
            for mode in ("standalone_S", "GS_raw_equal", "GS_logit_equal"):
                if (sz, mode) not in size_res:
                    continue
                res = size_res[(sz, mode)]
                ref = size_res[("DGRNet", mode)]
                d_ap = res["point_mean"][2 * K + 1] - ref["point_mean"][2 * K + 1]
                ci_dap = summarize_ci(res["boot_combined"][:, 2 * K + 1] - ref["boot_combined"][:, 2 * K + 1])
                cap_rows.append({
                    "n_patients": n,
                    "size": sz,
                    "parameters": SIZE_PARAMS[sz],
                    "mode": mode,
                    "mean_auprc": float(res["point_mean"][2 * K + 1]),
                    "mean_auprc_sd": float(res["point_sd"][2 * K + 1]),
                    "mean_auroc": float(res["point_mean"][2 * K]),
                    "shd_auprc": float(res["point_mean"][2 * K - 1]),
                    "delta_auprc_vs_default": float(d_ap),
                    "delta_auprc_lo": ci_dap["ci95_low"],
                    "delta_auprc_hi": ci_dap["ci95_high"],
                })
    df_cap = pd.DataFrame(cap_rows)

    # Freeze MIMIC Decision Rule BEFORE Track 3 (Primary GS-ECG scope vs Compute-Unbounded Ceiling)
    def _build_rule_dict(order: tuple[str, ...]) -> dict[str, Any]:
        out = {}
        for n in (100, 300, 1000, 3000, 10000, FULL_N):
            cands = [m for m in order if (n, m) in boot_cache]
            scores = {m: float(boot_cache[(n, m)]["point_mean"][2 * K + 1]) for m in cands}
            best_m = max(cands, key=lambda m: scores[m])
            top_ap = scores[best_m]
            parsi_m = next(m for m in cands if scores[m] >= top_ap - PARSIMONY_TOL)
            equiv_m = next(m for m in cands if scores[m] >= top_ap - EQUIV_TOL)
            out[str(n)] = {
                "n_patients": int(n),
                "unconstrained_best": best_m,
                "unconstrained_best_auprc": scores[best_m],
                "parsimonious_rule": parsi_m,
                "parsimonious_auprc": scores[parsi_m],
                "gap_to_best": float(scores[best_m] - scores[parsi_m]),
                "equivalence_rule_005": equiv_m,
                "equivalence_auprc_005": scores[equiv_m],
                "gap_to_best_005": float(scores[best_m] - scores[equiv_m]),
                "candidate_auprcs": scores,
            }
        return out

    recipe_rules = _build_rule_dict(PRIMARY_GSECG_COST_ORDER)
    ceiling_rules = _build_rule_dict(CEILING_COST_ORDER)

    size_rules = {}
    for n in (300, 1000):
        size_rules[str(n)] = {}
        for mode in ("standalone_S", "GS_raw_equal"):
            sub = df_cap[(df_cap["n_patients"] == n) & (df_cap["mode"] == mode)].set_index("size")
            cands = [sz for sz in SIZES if sz in sub.index]
            scores = {sz: float(sub.loc[sz, "mean_auprc"]) for sz in cands}
            best_sz = max(cands, key=lambda sz: scores[sz])
            top_ap = scores[best_sz]
            parsi_sz = next(sz for sz in cands if scores[sz] >= top_ap - PARSIMONY_TOL)
            size_rules[str(n)][mode] = {
                "unconstrained_best": best_sz,
                "parsimonious_size": parsi_sz,
                "gap_to_best": float(scores[best_sz] - scores[parsi_sz]),
                "candidate_auprcs": scores,
            }

    decision_rule = {
        "rule_version": "v2_mimic_val_locked_before_echonext_6rung",
        "exploratory_val_only": True,
        "test_accessed": False,
        "parsimony_tolerance_macro_auprc": PARSIMONY_TOL,
        "equivalence_tolerance_macro_auprc": EQUIV_TOL,
        "recipe_cost_order": list(PRIMARY_GSECG_COST_ORDER),
        "ceiling_cost_order": list(CEILING_COST_ORDER),
        "size_cost_order": list(SIZES),
        "by_budget": recipe_rules,
        "compute_unbounded_by_budget": ceiling_rules,
        "s_size_by_budget": size_rules,
    }

    df_overall.to_csv(rep_dir / "overall_scaling_metrics.csv", index=False)
    df_per_label.to_csv(rep_dir / "per_label_scaling_metrics.csv", index=False)
    df_cross.to_csv(rep_dir / "per_label_crossovers.csv", index=False)
    df_cap.to_csv(rep_dir / "s_capacity_scaling.csv", index=False)
    pd.DataFrame(oof_audit_rows).to_csv(rep_dir / "oof_calibration_audit.csv", index=False)
    (rep_dir / "mimic_decision_rule.json").write_text(json.dumps(decision_rule, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Generate English Report
    lines = [
        "# Track 1 Report: Low-Label Scaling Curves (G vs S vs equal-logit G+S) and Specialist Capacity Scaling",
        "",
        "> **Exploratory Note**: Low-data runs are evaluated on `val` (7,603 patients); strict budget fusion uses either in-sample 5-fold OOF or zero-parameter `equal-logit G+S` without external `T_fusion`, and the `test` split remains sealed.",
        "",
        "## 1. Overall Budget Scaling Curves (6 Budgets: 100 -> 30,161, Macro-11 AUPRC)",
        "",
        "| n (patients) | S (0.73M) | S x 2 (equal) | G (frozen) | ECGFounder-FT | GS_raw_equal | equal-logit G+S | GS_cal_grid_oof | GS_logit_ridge_oof | FT_S_raw_equal |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    piv = df_overall.set_index(["n_patients", "method"])
    for n in (100, 300, 1000, 3000, 10000, FULL_N):
        cols = ["S", "S_x2_raw_equal", "G_echo", "G_FT", "GS_raw_equal", "GS_logit_equal", "GS_cal_grid_oof", "GS_logit_ridge_oof", "FT_S_raw_equal"]
        vals = [f"{piv.loc[(n, c), 'mean_auprc']:.5f}" if (n, c) in piv.index else "-" for c in cols]
        lines.append(f"| {n} | " + " | ".join(vals) + " |")

    lines += [
        "",
        "## 2. Per-Label Crossover Estimates (n*: AUPRC)",
        "",
        "| Label | n*(S >= G) | n*(S >= ECGFounder-FT) | n*(GS - Sx2 <= 0.003) | S-G (100) | S-G (300) | S-G (1000) | S-G (3000) | S-G (10000) | S-G (Full) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in df_cross[df_cross["metric"] == "auprc"].iterrows():
        lines.append(
            f"| {r['label']} | {r['n_star_S_ge_G_echo']} | {r['n_star_S_ge_G_FT']} | {r['n_star_GS_raw_minus_Sx2_le_0003']} | "
            + " | ".join(f"{r[f'S_minus_G_{int(nn)}']:+.5f}" for nn in ns_all)
            + " |"
        )

    lines += [
        "",
        "## 3. Specialist Parameter-Scale Ablation (n = 300 and n = 1,000)",
        "",
        "| n (patients) | Mode | S Variant | Parameters | Macro AUPRC | Macro AUROC | SHD AUPRC | Delta vs Default S (0.73M) [95% CI] |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in df_cap.iterrows():
        lo, hi = r["delta_auprc_lo"], r["delta_auprc_hi"]
        ci_s = f"{r['delta_auprc_vs_default']:+.5f} [{lo:+.5f}, {hi:+.5f}]" if pd.notna(lo) else "-"
        lines.append(
            f"| {int(r['n_patients'])} | {r['mode']} | {r['size']} | {int(r['parameters']):,} | "
            f"{r['mean_auprc']:.5f} | {r['mean_auroc']:.5f} | {r['shd_auprc']:.5f} | {ci_s} |"
        )

    lines += [
        "",
        "## 4. Locked Prospective Decision Rule (`mimic_decision_rule.json`, frozen prior to EchoNext transfer)",
        "",
        "Primary parsimonious rule restricts to frozen `G` + compact `S` / standalone candidates (unconstrained fine-tuning ceilings `FT_S_raw_equal` and `G_FT_x2_raw_equal` reported separately):",
        "",
        "| n (patients) | Parsimonious Rule (tol=0.002) | Rule AUPRC | Equivalence Rule (tol=0.005) | Best GS-ECG Candidate | Unconstrained Ceiling |",
        "| ---: | --- | ---: | --- | --- | --- |",
    ]
    for n in (100, 300, 1000, 3000, 10000, FULL_N):
        rr = recipe_rules[str(n)]
        cr = ceiling_rules[str(n)]
        lines.append(
            f"| {n} | `{rr['parsimonious_rule']}` | {rr['parsimonious_auprc']:.5f} | `{rr['equivalence_rule_005']}` | "
            f"`{rr['unconstrained_best']}` ({rr['unconstrained_best_auprc']:.5f}) | `{cr['unconstrained_best']}` ({cr['unconstrained_best_auprc']:.5f}) |"
        )

    lines += [
        "",
        f"Full numeric CSVs: [overall_scaling_metrics.csv](file://{rep_dir / 'overall_scaling_metrics.csv'}), [per_label_crossovers.csv](file://{rep_dir / 'per_label_crossovers.csv'}), [s_capacity_scaling.csv](file://{rep_dir / 's_capacity_scaling.csv'}), and [mimic_decision_rule.json](file://{rep_dir / 'mimic_decision_rule.json'}).",
    ]
    (rep_dir / "REPORT_track1_low_data_and_S_scaling.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    verify_test_locks(locks_dir)
    print(f"Completed Track 1 analysis -> {rep_dir / 'REPORT_track1_low_data_and_S_scaling.md'}", flush=True)


if __name__ == "__main__":
    main()
