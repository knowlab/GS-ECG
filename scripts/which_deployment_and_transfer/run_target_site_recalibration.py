#!/usr/bin/env python3
"""Track 3A: Locked MIMIC GS-ECG zero-shot transfer & n_cal={100,300} target recalibration on EchoNext train+val ONLY."""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.special import logit
from sklearn.metrics import average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.fit_probability_calibration_and_fusion import DGR_PAIRS, SEEDS
from shd.constants import LABEL_COLUMNS, SHD_LABEL_IDX
from shd.data.test_guard import verify_test_locks
from shd.experiments.echonext_abcd import BoundedNpy
from shd.experiments.echonext_budget import apply_fusion, calibrated, logistic_fit
from shd.experiments.echonext_calgrid_bce import equal_patient_weights
from shd.experiments.reviewer_multiseed import dependent_pair_metrics, mixed_seed_metrics
from shd.utils.paths import get_path
from shd.protocol.metrics_and_bootstrap import (
    DISTINCT_PAIRS,
    calibration_metrics,
    eval_member_bootstrap,
    generate_patient_seed_draws,
    prepare_ranks,
    summarize_ci,
    weighted_rank_metrics,
)
from shd.protocol.recipes import build_v6_model

K = len(LABEL_COLUMNS)
MUSE_UV_PER_UNIT = 4.88
NCAL_LIST = (100, 300)
N_DRAWS = 20

_G_CTX: dict[str, Any] = {}


def _assert_no_test_path(path: Path) -> None:
    if "test" in path.name.lower():
        raise PermissionError(f"STRICT GUARD BLOCKED test file access: {path}")


def _harmonized_y_from_en_metadata(meta_df: pd.DataFrame) -> np.ndarray:
    comp10 = LABEL_COLUMNS[:-1]
    y10 = meta_df[comp10].to_numpy(dtype=np.float32)
    y_shd_no_pasp = np.max(y10, axis=1, keepdims=True)
    return np.concatenate([y10, y_shd_no_pasp], axis=1)


def _upsample_2500_to_5000(w_2500: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(w_2500[:, 0, :, :].transpose(0, 2, 1).copy())
    up = F.interpolate(t, size=5000, mode="linear", align_corners=False)
    return up.numpy().transpose(0, 2, 1)[:, None, :, :].astype(np.float32)


def _preprocess_en_for_mimic(
    wav_raw: np.ndarray,
    meta_df: pd.DataFrame,
    author_wav_p: dict[str, Any],
    mimic_stats: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    en_muse = wav_raw * np.asarray(author_wav_p["std"], dtype=np.float32) + np.asarray(author_wav_p["mean"], dtype=np.float32)
    en_uv_2500 = en_muse * np.float32(MUSE_UV_PER_UNIT)
    en_uv_5000 = _upsample_2500_to_5000(en_uv_2500)
    m_wmean = np.asarray(mimic_stats["waveform_mean"], dtype=np.float32)
    m_wstd = np.asarray(mimic_stats["waveform_std"], dtype=np.float32)
    w_mimic = ((en_uv_5000 - m_wmean) / m_wstd).astype(np.float32)

    sex_bin = meta_df["sex"].astype(str).str.lower().map({"male": 1.0, "female": 0.0}).to_numpy(dtype=np.float32)
    raw_tab6 = np.column_stack([
        sex_bin,
        pd.to_numeric(meta_df["ventricular_rate"], errors="coerce").to_numpy(dtype=np.float32),
        pd.to_numeric(meta_df["pr_interval"], errors="coerce").to_numpy(dtype=np.float32),
        pd.to_numeric(meta_df["qrs_duration"], errors="coerce").to_numpy(dtype=np.float32),
        pd.to_numeric(meta_df["qt_corrected"], errors="coerce").to_numpy(dtype=np.float32),
        pd.to_numeric(meta_df["age_at_ecg"], errors="coerce").to_numpy(dtype=np.float32),
    ])
    m_tmed = np.asarray(mimic_stats["tabular_median"], dtype=np.float32)
    m_tmean = np.asarray(mimic_stats["tabular_mean"], dtype=np.float32)
    m_tstd = np.asarray(mimic_stats["tabular_std"], dtype=np.float32)
    t_mimic = ((np.where(np.isnan(raw_tab6), m_tmed, raw_tab6) - m_tmean) / m_tstd).astype(np.float32)
    return w_mimic, t_mimic


@torch.no_grad()
def _infer_fp32(model: torch.nn.Module, w_np: np.ndarray, t_np: np.ndarray, device: torch.device, bs: int = 256) -> np.ndarray:
    model.eval().to(device)
    parts = []
    for s in range(0, len(w_np), bs):
        w = torch.from_numpy(np.ascontiguousarray(w_np[s : s + bs], dtype=np.float32)).to(device)
        t = torch.from_numpy(np.ascontiguousarray(t_np[s : s + bs], dtype=np.float32)).to(device)
        out = model((w, t))
        logits = out if isinstance(out, torch.Tensor) else out["logits"]
        parts.append(logits.float().sigmoid().cpu().numpy())
    model.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(parts, axis=0)


def _ece_binary(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        m = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if m.any():
            ece += (m.sum() / n) * abs(float(y_true[m].mean()) - float(p[m].mean()))
    return float(ece)


def _fit_intercept_recal(p_cal_base: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    z = logit(np.clip(p_cal_base.astype(np.float64), 1e-6, 1 - 1e-6))
    feat = np.stack((z, np.ones_like(z)), axis=-1)
    coef, _ = logistic_fit(
        feat, y, weights, ridge=0.005, target=[1.0, 0.0],
        bounds=[(1.0, 1.0), (-10.0, 10.0)],
    )
    return coef


def _fit_platt_shrunk(p_cal_base: np.ndarray, y: np.ndarray, weights: np.ndarray, patient_keys: np.ndarray) -> np.ndarray:
    z = logit(np.clip(p_cal_base.astype(np.float64), 1e-6, 1 - 1e-6))
    feat = np.stack((z, np.ones_like(z)), axis=-1)
    coef, _ = logistic_fit(
        feat, y, weights, ridge=0.05, target=[1.0, 0.0],
        bounds=[(0.1, 5.0), (-10.0, 10.0)],
    )
    df_tmp = pd.DataFrame({"pk": patient_keys})
    for j in range(K):
        pos_pts = df_tmp.loc[y[:, j] > 0.5, "pk"].nunique()
        neg_pts = df_tmp.loc[y[:, j] <= 0.5, "pk"].nunique()
        if pos_pts < 1 or neg_pts < 1 or not np.all(np.isfinite(coef[j])):
            coef[j] = [1.0, 0.0]
    return coef


def _fit_alpha_shrunk(y: np.ndarray, pa: np.ndarray, pc: np.ndarray, weights: np.ndarray, alpha_prior: np.ndarray, patient_keys: np.ndarray) -> np.ndarray:
    grid = np.array([0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95], dtype=np.float64)
    out = np.asarray(alpha_prior, dtype=np.float64).copy()
    df_tmp = pd.DataFrame({"pk": patient_keys})
    for j in range(K):
        pos_pts = df_tmp.loc[y[:, j] > 0.5, "pk"].nunique()
        neg_pts = df_tmp.loc[y[:, j] <= 0.5, "pk"].nunique()
        if pos_pts < 2 or neg_pts < 2:
            continue
        scores = [
            float(average_precision_score(y[:, j], a * pa[:, j] + (1.0 - a) * pc[:, j], sample_weight=weights))
            - 0.05 * (a - float(alpha_prior[j])) ** 2
            for a in grid
        ]
        out[j] = float(grid[int(np.argmax(scores))])
    return out


def _eval_array_boot(y_val: np.ndarray, p_val: np.ndarray, pc: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    ranks = prepare_ranks(y_val, p_val)
    ones = np.ones(len(y_val), dtype=np.float64)
    a_0, p_0, ma_0, mp_0 = weighted_rank_metrics(ranks, ones)
    pt = np.concatenate([a_0, p_0, [ma_0, mp_0]])
    n_boot = pc.shape[0]
    bt = np.empty((n_boot, 2 * K + 2), dtype=np.float64)
    for b in range(n_boot):
        a_b, p_b, ma_b, mp_b = weighted_rank_metrics(ranks, pc[b])
        bt[b] = np.concatenate([a_b, p_b, [ma_b, mp_b]])
    c_shd = calibration_metrics(y_val[:, SHD_LABEL_IDX], p_val[:, SHD_LABEL_IDX])
    ece_shd = _ece_binary(y_val[:, SHD_LABEL_IDX], p_val[:, SHD_LABEL_IDX])
    macro_brier = float(np.mean([calibration_metrics(y_val[:, j], p_val[:, j])["brier"] for j in range(K)]))
    cal_d = {
        "shd_brier": float(c_shd["brier"]),
        "shd_ece": float(ece_shd),
        "shd_cal_slope": float(c_shd["cal_slope"]),
        "shd_cal_intercept": float(c_shd["cal_intercept"]),
        "macro_brier": macro_brier,
    }
    return pt, bt, cal_d


def _draw_worker(task: tuple[str, int, int, np.ndarray]) -> dict[str, Any]:
    budget_mode, n_cal, draw_idx, orig_r = task
    ctx = _G_CTX
    u_pos = ctx["union_map"][orig_r]
    assert (u_pos >= 0).all()
    y_c = ctx["y_train"][orig_r].astype(np.float64)
    pk_c = ctx["en_tr_pk"][orig_r]
    w_c = equal_patient_weights(pk_c)
    preds_cal = ctx["preds_cal"]
    preds_val = ctx["preds_val"]
    y_val = ctx["y_val"]
    pc_v = ctx["pc_v"]
    gs_params = ctx["gs_params"]
    sx2_params = ctx["sx2_params"]

    member_preds: dict[tuple[str, str], list[np.ndarray]] = {}

    for fam in ("DGRNet", "ECGFounder-Frozen", "ECGFounder-FT"):
        p_int_s, p_pl_s = [], []
        for i in range(3):
            pc_raw = preds_cal[fam][i][u_pos]
            pv_raw = preds_val[fam][i]
            p_int_s.append(calibrated(pv_raw, _fit_intercept_recal(pc_raw, y_c, w_c)))
            p_pl_s.append(calibrated(pv_raw, _fit_platt_shrunk(pc_raw, y_c, w_c, pk_c)))
        member_preds[(fam, "Recal-Intercept")] = p_int_s
        member_preds[(fam, "Recal-Platt")] = p_pl_s

    gs_int, gs_pl, gs_pa = [], [], []
    for i in range(3):
        par = gs_params[i]
        ga_m = calibrated(preds_cal["ECGFounder-Frozen"][i][u_pos], par["A_calibration"])
        sc_m = calibrated(preds_cal["DGRNet"][i][u_pos], par["C_calibration"])
        ga_v = calibrated(preds_val["ECGFounder-Frozen"][i], par["A_calibration"])
        sc_v = calibrated(preds_val["DGRNet"][i], par["C_calibration"])
        al_p = np.asarray(par["alpha"], dtype=np.float64)

        ca_i, cc_i = _fit_intercept_recal(ga_m, y_c, w_c), _fit_intercept_recal(sc_m, y_c, w_c)
        gs_int.append((al_p * calibrated(ga_v, ca_i) + (1.0 - al_p) * calibrated(sc_v, cc_i)).astype(np.float32))

        ca_p, cc_p = _fit_platt_shrunk(ga_m, y_c, w_c, pk_c), _fit_platt_shrunk(sc_m, y_c, w_c, pk_c)
        va_p, vc_p = calibrated(ga_v, ca_p), calibrated(sc_v, cc_p)
        gs_pl.append((al_p * va_p + (1.0 - al_p) * vc_p).astype(np.float32))

        al_n = _fit_alpha_shrunk(y_c, calibrated(ga_m, ca_p), calibrated(sc_m, cc_p), w_c, al_p, pk_c)
        gs_pa.append((al_n * va_p + (1.0 - al_n) * vc_p).astype(np.float32))

    member_preds[("GS_ECG", "Recal-Intercept")] = gs_int
    member_preds[("GS_ECG", "Recal-Platt")] = gs_pl
    member_preds[("GS_ECG", "Recal-Platt+Alpha")] = gs_pa

    x2_int, x2_pl = [], []
    for k, (ia, ib) in enumerate(((0, 1), (0, 2), (1, 2))):
        par = sx2_params[k]
        pa_m = calibrated(preds_cal["DGRNet"][ia][u_pos], par["A_calibration"])
        pb_m = calibrated(preds_cal["DGRNet"][ib][u_pos], par["C_calibration"])
        pa_v = calibrated(preds_val["DGRNet"][ia], par["A_calibration"])
        pb_v = calibrated(preds_val["DGRNet"][ib], par["C_calibration"])
        al_p = np.asarray(par["alpha"], dtype=np.float64)
        x2_int.append((al_p * calibrated(pa_v, _fit_intercept_recal(pa_m, y_c, w_c)) + (1.0 - al_p) * calibrated(pb_v, _fit_intercept_recal(pb_m, y_c, w_c))).astype(np.float32))
        x2_pl.append((al_p * calibrated(pa_v, _fit_platt_shrunk(pa_m, y_c, w_c, pk_c)) + (1.0 - al_p) * calibrated(pb_v, _fit_platt_shrunk(pb_m, y_c, w_c, pk_c))).astype(np.float32))
    member_preds[("DGRNet_x2", "Recal-Intercept")] = x2_int
    member_preds[("DGRNet_x2", "Recal-Platt")] = x2_pl

    # Evaluate per-member bootstrap metrics & 3-seed ens calibration + probs (all compact arrays)
    per_seed_eval = {}
    ens3_probs = {}
    for key, plist in member_preds.items():
        pts, bts, cals = [], [], []
        for p in plist:
            pt, bt, cd = _eval_array_boot(y_val, p, pc_v)
            pts.append(pt)
            bts.append(bt)
            cals.append(cd)
        per_seed_eval[key] = (np.stack(pts, 0), np.stack(bts, 0), cals)
        ens3_probs[key] = np.mean(plist, axis=0).astype(np.float32)

    return {
        "budget_mode": budget_mode,
        "n_cal": n_cal,
        "draw_idx": draw_idx,
        "per_seed_eval": per_seed_eval,
        "ens3_probs": ens3_probs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", type=str, default="0")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    locks_dir = get_path("checkpoints", "governance_locks")
    verify_test_locks(locks_dir)

    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    en_data = get_path("processed", "echonext_mini")
    author_dir = get_path("checkpoints", "echonext_author_optional")
    out_dir = get_path("results", "root") / "track3_echonext_gen"
    cache_out = runs_dir / "track3_echonext_gen"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_out.mkdir(parents=True, exist_ok=True)

    en_meta_all = pd.read_csv(en_data / "echonext_metadata_100k.csv")
    en_meta = en_meta_all[en_meta_all["split"].isin(["train", "val"])].copy()
    del en_meta_all

    en_train_meta = en_meta[en_meta["split"] == "train"].reset_index(drop=True)
    en_val_meta = en_meta[en_meta["split"] == "val"].reset_index(drop=True)
    assert len(en_train_meta) == 72475 and len(en_val_meta) == 4626
    y_val = _harmonized_y_from_en_metadata(en_val_meta)
    y_train = _harmonized_y_from_en_metadata(en_train_meta)

    train_pks = sorted(en_train_meta["patient_key"].astype(str).unique())
    pt_to_rows: dict[str, np.ndarray] = {}
    en_tr_pk_col = en_train_meta["patient_key"].astype(str)
    for pk, grp in en_train_meta.groupby(en_tr_pk_col, sort=False):
        pt_to_rows[str(pk)] = grp.index.to_numpy(dtype=np.int64)

    cal_draws: list[dict[str, Any]] = []
    union_rows: set[int] = set()
    for n_cal in NCAL_LIST:
        for d in range(N_DRAWS):
            seed = 5000 + n_cal + d
            rng = np.random.default_rng(seed)
            sel_pks = rng.choice(len(train_pks), size=n_cal, replace=False)
            rows_all = np.sort(np.concatenate([pt_to_rows[train_pks[i]] for i in sel_pks])).astype(np.int64)
            rng_ecg = np.random.default_rng(seed + 10000)
            rows_1ecg = np.sort(np.array([int(rng_ecg.choice(pt_to_rows[train_pks[i]])) for i in sel_pks], dtype=np.int64))
            union_rows.update(rows_all.tolist())
            cal_draws.append({
                "n_cal": n_cal, "draw": d, "seed": seed,
                "rows_all": rows_all, "rows_1ecg": rows_1ecg,
            })

    union_sorted = np.array(sorted(union_rows), dtype=np.int64)
    union_map = np.full(len(en_train_meta), -1, dtype=np.int64)
    union_map[union_sorted] = np.arange(len(union_sorted), dtype=np.int64)

    val_w_path = en_data / "EchoNext_val_waveforms.npy"
    tr_w_path = en_data / "EchoNext_train_waveforms.npy"
    _assert_no_test_path(val_w_path)
    _assert_no_test_path(tr_w_path)

    p0c = runs_dir / "p0_core"
    p0f = runs_dir / "p0_fusion"
    preds_val: dict[str, list[np.ndarray]] = {"DGRNet": [], "ECGFounder-Frozen": [], "ECGFounder-FT": []}
    preds_cal: dict[str, list[np.ndarray]] = {"DGRNet": [], "ECGFounder-Frozen": [], "ECGFounder-FT": []}

    pred_cache = cache_out / "track3a_preds.npz"
    if pred_cache.exists():
        z = np.load(pred_cache)
        for fam in preds_val:
            for s in SEEDS:
                preds_val[fam].append(z[f"val_{fam}_{s}"])
                preds_cal[fam].append(z[f"cal_{fam}_{s}"])
    else:
        if torch.cuda.is_available():
            gpu_idx = 0 if torch.cuda.device_count() == 1 else int(args.gpu)
            device = torch.device(f"cuda:{gpu_idx}")
        else:
            device = torch.device("cpu")
        mimic_stats = json.loads((runs_dir / "manifests" / "normalization_stats.json").read_text(encoding="utf-8"))
        _wp = author_dir / "models/echonext_multilabel_minimodel/waveform_normalization_params.json"
        author_wav_p = json.loads((_wp if _wp.exists() else get_path("manifests", "echonext_mini_waveform_norm_params")).read_text(encoding="utf-8"))

        en_val_w_raw = np.load(val_w_path, allow_pickle=False).astype(np.float32)
        val_w_m, val_t_m = _preprocess_en_for_mimic(en_val_w_raw, en_val_meta, author_wav_p, mimic_stats)

        b_tr = BoundedNpy(tr_w_path)
        tr_w_parts = [b_tr.take(union_sorted[s : s + 1024]) for s in range(0, len(union_sorted), 1024)]
        tr_w_raw = np.concatenate(tr_w_parts, axis=0)
        tr_w_m, tr_t_m = _preprocess_en_for_mimic(tr_w_raw, en_train_meta.iloc[union_sorted].reset_index(drop=True), author_wav_p, mimic_stats)

        save_kw = {}
        for fam in ("DGRNet", "ECGFounder-Frozen", "ECGFounder-FT"):
            for s in SEEDS:
                rdir = p0c / f"{fam}_seed{s}"
                cfg = json.loads((rdir / "config.json").read_text(encoding="utf-8"))
                model = build_v6_model(cfg)
                ckpt = torch.load(rdir / "best_model.pt", map_location="cpu", weights_only=False)
                model.load_state_dict(ckpt["model"], strict=True)
                del ckpt
                pv = _infer_fp32(model, val_w_m, val_t_m, device)
                pc_u = _infer_fp32(model, tr_w_m, tr_t_m, device)
                preds_val[fam].append(pv)
                preds_cal[fam].append(pc_u)
                save_kw[f"val_{fam}_{s}"] = pv
                save_kw[f"cal_{fam}_{s}"] = pc_u
                del model
        np.savez(pred_cache, **save_kw)

    pc_v, sc_v = generate_patient_seed_draws(len(y_val), n_boot=1000, n_seeds=3, seed=2026)
    for fam in ("DGRNet", "ECGFounder-Frozen", "ECGFounder-FT"):
        m_val = eval_member_bootstrap(y_val, preds_val[fam], pc_v, sc_v)
        shd_au = float(m_val["point_mean"][SHD_LABEL_IDX])
        print(f"[Sanity EchoNext val zero-shot] {fam}: SHD AUROC = {shd_au:.4f}, Macro AUPRC = {m_val['point_mean'][2*K+1]:.4f}", flush=True)
        assert shd_au > 0.75, f"Sanity SHD AUROC failed threshold 0.75: {fam}={shd_au}"

    gs_params = [json.loads((p0f / "GS_ECG" / f"seed{s}" / "cal_grid" / "model.json").read_text(encoding="utf-8")) for s in SEEDS]
    sx2_params = [json.loads((p0f / "DGRNet_x2" / f"seed{sa}_seed{sb}" / "cal_grid" / "model.json").read_text(encoding="utf-8")) for sa, sb in DGR_PAIRS]

    preds_val["GS_ECG"] = [apply_fusion(preds_val["ECGFounder-Frozen"][i], preds_val["DGRNet"][i], gs_params[i]) for i in range(3)]
    preds_val["DGRNet_x2"] = [apply_fusion(preds_val["DGRNet"][ia], preds_val["DGRNet"][ib], sx2_params[k]) for k, (ia, ib) in enumerate(((0, 1), (0, 2), (1, 2)))]

    pc_20, sc_20 = generate_patient_seed_draws(len(y_val), n_boot=1000, n_seeds=N_DRAWS, seed=2026)
    sc_1 = generate_patient_seed_draws(len(y_val), n_boot=1000, n_seeds=1, seed=2026)[1]

    zs_per_seed_cache: dict[str, dict[str, Any]] = {}
    zs_ens_cache: dict[str, dict[str, Any]] = {}
    recal_per_seed_cache: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    recal_ens_cache: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []

    def _record_row(
        regime: str, budget_mode: str, n_cal: int, rmethod: str, mname: str,
        res: dict[str, Any], cal_stats: dict[str, float], ref_res: dict[str, Any] | None = None,
    ) -> None:
        ci_ap = summarize_ci(res["boot_combined"][:, 2 * K + 1])
        ci_au = summarize_ci(res["boot_combined"][:, 2 * K])
        d_ap = d_ap_lo = d_ap_hi = d_au = d_au_lo = d_au_hi = None
        if ref_res is not None:
            d_ap = float(res["point_mean"][2 * K + 1] - ref_res["point_mean"][2 * K + 1])
            ci_dap = summarize_ci(res["boot_combined"][:, 2 * K + 1] - ref_res["boot_combined"][:, 2 * K + 1])
            d_ap_lo, d_ap_hi = ci_dap["ci95_low"], ci_dap["ci95_high"]
            d_au = float(res["point_mean"][2 * K] - ref_res["point_mean"][2 * K])
            ci_dau = summarize_ci(res["boot_combined"][:, 2 * K] - ref_res["boot_combined"][:, 2 * K])
            d_au_lo, d_au_hi = ci_dau["ci95_low"], ci_dau["ci95_high"]
        all_rows.append({
            "regime": regime, "budget_mode": budget_mode, "n_cal": n_cal, "recal_method": rmethod, "model": mname,
            "mean_auprc": float(res["point_mean"][2 * K + 1]), "mean_auprc_lo": ci_ap["ci95_low"], "mean_auprc_hi": ci_ap["ci95_high"],
            "mean_auroc": float(res["point_mean"][2 * K]), "mean_auroc_lo": ci_au["ci95_low"], "mean_auroc_hi": ci_au["ci95_high"],
            "shd_auprc": float(res["point_mean"][2 * K - 1]), "shd_auroc": float(res["point_mean"][SHD_LABEL_IDX]),
            **cal_stats,
            "delta_auprc_vs_zs": d_ap, "delta_auprc_vs_zs_lo": d_ap_lo, "delta_auprc_vs_zs_hi": d_ap_hi,
            "delta_auroc_vs_zs": d_au, "delta_auroc_vs_zs_lo": d_au_lo, "delta_auroc_vs_zs_hi": d_au_hi,
        })

    def _summarize_pred_list(regime: str, budget_mode: str, n_cal: int, rmethod: str, mname: str, plist: list[np.ndarray], pc_u, sc_u, is_pair: bool = False, ref_res: dict | None = None) -> dict[str, Any]:
        res = eval_member_bootstrap(y_val, plist, pc_u, sc_u, is_pair_ensemble=is_pair)
        cals = [calibration_metrics(y_val[:, SHD_LABEL_IDX], p[:, SHD_LABEL_IDX]) for p in plist]
        eces = [_ece_binary(y_val[:, SHD_LABEL_IDX], p[:, SHD_LABEL_IDX]) for p in plist]
        macro_brier = float(np.mean([calibration_metrics(y_val[:, j], p[:, j])["brier"] for p in plist for j in range(K)]))
        cal_stats = {
            "shd_brier": float(np.mean([c["brier"] for c in cals])),
            "shd_ece": float(np.mean(eces)),
            "shd_cal_slope": float(np.mean([c["cal_slope"] for c in cals])),
            "shd_cal_intercept": float(np.mean([c["cal_intercept"] for c in cals])),
            "macro_brier": macro_brier,
        }
        _record_row(regime, budget_mode, n_cal, rmethod, mname, res, cal_stats, ref_res=ref_res)
        return res

    for mname in ("DGRNet", "ECGFounder-Frozen", "ECGFounder-FT", "GS_ECG", "DGRNet_x2"):
        zs_per_seed_cache[mname] = _summarize_pred_list("zero_shot_per_seed", "zero_shot", 0, "zero_shot", mname, preds_val[mname], pc_v, sc_v, is_pair=(mname == "DGRNet_x2"))
        p_zs_avg = np.mean(preds_val[mname], axis=0)
        zs_ens_cache[mname] = _summarize_pred_list("zero_shot_3seed_avg", "zero_shot", 0, "zero_shot_ens3", mname, [p_zs_avg], pc_20, sc_1)

    _G_CTX.update({
        "union_map": union_map,
        "y_train": y_train,
        "en_tr_pk": en_tr_pk_col.to_numpy(),
        "preds_cal": preds_cal,
        "preds_val": preds_val,
        "y_val": y_val,
        "pc_v": pc_v,
        "gs_params": gs_params,
        "sx2_params": sx2_params,
    })

    tasks = []
    for budget_mode, row_key in (("1_ecg_per_patient", "rows_1ecg"), ("all_ecgs_per_patient", "rows_all")):
        for n_cal in NCAL_LIST:
            for cd in [x for x in cal_draws if x["n_cal"] == n_cal]:
                tasks.append((budget_mode, n_cal, cd["draw"], cd[row_key]))

    print(f"[Track 3A] Evaluating {len(tasks)} recalibration tasks across {args.workers} CPU workers...", flush=True)
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    max_w = min(int(args.workers), max(1, (os.cpu_count() or 4) // 2))
    with ProcessPoolExecutor(max_workers=max_w, mp_context=multiprocessing.get_context("fork")) as pool:
        for res_d in pool.map(_draw_worker, tasks, chunksize=2):
            grouped.setdefault((res_d["budget_mode"], res_d["n_cal"]), []).append(res_d)

    for (budget_mode, n_cal), items in sorted(grouped.items()):
        keys = list(items[0]["per_seed_eval"].keys())
        for mname, rmethod in keys:
            # 1) Primary: per-seed / per-pair evaluation averaged over 20 draws & combined with sc_v
            pt_stack = np.stack([it["per_seed_eval"][(mname, rmethod)][0] for it in items], axis=0)  # (20, 3, 24)
            bt_stack = np.stack([it["per_seed_eval"][(mname, rmethod)][1] for it in items], axis=0)  # (20, 3, 1000, 24)
            cal_flat = [c for it in items for c in it["per_seed_eval"][(mname, rmethod)][2]]

            member_point = np.mean(pt_stack, axis=0)  # (3, 24)
            member_boot = np.mean(bt_stack, axis=0)   # (3, 1000, 24)
            if mname == "DGRNet_x2":
                boot_comb = dependent_pair_metrics(member_boot, DISTINCT_PAIRS, sc_v)
            else:
                boot_comb = mixed_seed_metrics(member_boot, sc_v)
            res_ps = {
                "member_point": member_point,
                "point_mean": np.mean(member_point, axis=0),
                "point_sd": np.std(member_point, axis=0, ddof=1),
                "boot_combined": boot_comb,
            }
            cal_ps = {k: float(np.mean([c[k] for c in cal_flat])) for k in cal_flat[0]}
            recal_per_seed_cache[(budget_mode, n_cal, rmethod, mname)] = res_ps
            _record_row("recalibrated_per_seed", budget_mode, n_cal, rmethod, mname, res_ps, cal_ps, ref_res=zs_per_seed_cache[mname])

            # 2) Secondary: 3-seed ensemble average per draw
            ens_plist = [it["ens3_probs"][(mname, rmethod)] for it in items]
            recal_ens_cache[(budget_mode, n_cal, rmethod, mname)] = _summarize_pred_list(
                "recalibrated_ens3", budget_mode, n_cal, rmethod, mname, ens_plist, pc_20, sc_20, ref_res=zs_ens_cache[mname]
            )

    # Contrast table (GS_ECG vs DGRNet_x2, DGRNet vs ECGFounder-FT, GS_ECG vs ECGFounder-FT)
    contrast_rows = []
    metric_cols = [("macro_auprc", 2 * K + 1), ("macro_auroc", 2 * K), ("shd_auprc", 2 * K - 1), ("shd_auroc", SHD_LABEL_IDX)]
    pairs_to_test = [
        ("GS_ECG", "DGRNet_x2"),
        ("DGRNet", "ECGFounder-FT"),
        ("DGRNet_x2", "ECGFounder-FT"),
        ("GS_ECG", "ECGFounder-FT"),
    ]

    def _emit_contrast(regime: str, budget_mode: str, n_cal: int, rmethod: str, res_a: dict, res_b: dict, label_a: str, label_b: str) -> None:
        for mcol, cidx in metric_cols:
            da = float(res_a["point_mean"][cidx] - res_b["point_mean"][cidx])
            ci = summarize_ci(res_a["boot_combined"][:, cidx] - res_b["boot_combined"][:, cidx])
            contrast_rows.append({
                "regime": regime, "budget_mode": budget_mode, "n_cal": n_cal, "recal_method": rmethod,
                "contrast": f"{label_a}_minus_{label_b}", "metric": mcol,
                "a_mean": float(res_a["point_mean"][cidx]), "b_mean": float(res_b["point_mean"][cidx]),
                "delta": da, "ci95_low": ci["ci95_low"], "ci95_high": ci["ci95_high"],
            })

    for ma, mb in pairs_to_test:
        _emit_contrast("zero_shot_per_seed", "zero_shot", 0, "zero_shot", zs_per_seed_cache[ma], zs_per_seed_cache[mb], ma, mb)
        _emit_contrast("zero_shot_3seed_avg", "zero_shot", 0, "zero_shot_ens3", zs_ens_cache[ma], zs_ens_cache[mb], ma, mb)
        for budget_mode in ("1_ecg_per_patient", "all_ecgs_per_patient"):
            for n_cal in NCAL_LIST:
                for rmethod in ("Recal-Intercept", "Recal-Platt"):
                    _emit_contrast(
                        "recalibrated_per_seed", budget_mode, n_cal, rmethod,
                        recal_per_seed_cache[(budget_mode, n_cal, rmethod, ma)],
                        recal_per_seed_cache[(budget_mode, n_cal, rmethod, mb)],
                        ma, mb,
                    )
                    _emit_contrast(
                        "recalibrated_ens3", budget_mode, n_cal, rmethod,
                        recal_ens_cache[(budget_mode, n_cal, rmethod, ma)],
                        recal_ens_cache[(budget_mode, n_cal, rmethod, mb)],
                        ma, mb,
                    )

    df_3a = pd.DataFrame(all_rows)
    df_3a.to_csv(out_dir / "track3a_echonext_val_recal.csv", index=False)
    df_con = pd.DataFrame(contrast_rows)
    df_con.to_csv(out_dir / "track3a_gs_vs_sx2_contrasts.csv", index=False)
    verify_test_locks(locks_dir)
    print(f"Completed Track 3A -> {out_dir / 'track3a_echonext_val_recal.csv'} + contrasts CSV", flush=True)


if __name__ == "__main__":
    main()
