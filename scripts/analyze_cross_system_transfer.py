#!/usr/bin/env python3
"""Stage 5: Bi-directional cross-system locked evaluation (MIMIC v2 <-> EchoNext-Mini + Author)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import scipy.signal
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from echonext_mini_baselines.constants import LABEL_COLUMNS as EN_LABELS
from scripts.lock_thresholds_and_models import compute_threshold_table
from shd.constants import LABEL_COLUMNS as MIMIC_LABELS
from shd.data.test_guard import authorize_test_access, verify_test_locks
from shd.experiments.echonext_budget import apply_fusion, make_model
from shd.experiments.reviewer_multiseed import dependent_pair_metrics, mixed_seed_metrics
from shd.utils.paths import get_path
from shd.protocol.metrics_and_bootstrap import (
    DISTINCT_PAIRS,
    calibration_metrics,
    confusion_at_cutoff,
    eval_member_bootstrap,
    generate_patient_seed_draws,
    paired_contrast,
    strict_label_and_macro_metrics,
    summarize_ci,
)
from shd.protocol.recipes import build_v6_model

SEEDS = (2026, 2027, 2028)
PAIRS = ((2026, 2027), (2026, 2028), (2027, 2028))
MUSE_UV_PER_UNIT = 4.88
EN_TO_11_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11]  # drops PASP (idx 9)


def _now() -> str:
    return datetime.now(ZoneInfo("Europe/London")).isoformat()


def _sha(path: Path) -> str:
    d = hashlib.sha256()
    with path.open("rb") as s:
        for c in iter(lambda: s.read(8 * 1024 * 1024), b""):
            d.update(c)
    return d.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _baseline_wander_250hz(waves_n_1_2500_12: np.ndarray) -> np.ndarray:
    """Exact replica of EchoNext parse_xml.baseline_wander_removal(..., sampling_frequency=250)."""
    # win1 = round(0.2*250)+1 = 51, win2 = round(0.6*250)+1 = 151
    x = waves_n_1_2500_12[:, 0, :, :]  # (N, 2500, 12)
    b1 = scipy.signal.medfilt(x, kernel_size=(1, 51, 1))
    b2 = scipy.signal.medfilt(b1, kernel_size=(1, 151, 1))
    return (x - b2)[:, None, :, :].astype(np.float32)


def _author_preprocess_mimic_waveforms(mimic_mv: np.ndarray, author_params: dict) -> np.ndarray:
    """Apply CROSS_SYSTEM_PREPROCESSING.md Direction 2/3 waveform transform -> (N, 1, 2500, 12)."""
    muse_250 = mimic_mv[:, :, ::2, :] * (1000.0 / MUSE_UV_PER_UNIT)
    bw_removed = _baseline_wander_250hz(muse_250)
    lo = np.asarray(author_params["lowerbound"], dtype=np.float32).reshape(1, 1, 1, 12)
    hi = np.asarray(author_params["upperbound"], dtype=np.float32).reshape(1, 1, 1, 12)
    mean = np.asarray(author_params["mean"], dtype=np.float32).reshape(1, 1, 1, 12)
    std = np.asarray(author_params["std"], dtype=np.float32).reshape(1, 1, 1, 12)
    clipped = np.clip(bw_removed, lo, hi)
    return ((clipped - mean) / std).astype(np.float32)


@torch.no_grad()
def _infer_array(model: torch.nn.Module, wave_np: np.ndarray, tab_np: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval().to(device)
    parts = []
    use_amp = False  # Strict FP32 cross-system inference for deterministic cross-pipeline parity
    for s in range(0, len(wave_np), batch_size):
        w = torch.from_numpy(np.asarray(wave_np[s : s + batch_size], dtype=np.float32).copy()).to(device)
        t = torch.from_numpy(np.asarray(tab_np[s : s + batch_size], dtype=np.float32).copy()).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model((w, t))
            logits = out if isinstance(out, torch.Tensor) else out["logits"]
        parts.append(logits.float().sigmoid().cpu().numpy())
    model.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(parts, axis=0)


def _upsample_2500_to_5000(w_2500: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(w_2500[:, 0, :, :].transpose(0, 2, 1).copy())  # (N, 12, 2500)
    up = F.interpolate(t, size=5000, mode="linear", align_corners=False)
    return up.numpy().transpose(0, 2, 1)[:, None, :, :].astype(np.float32)


def _harmonized_y_from_en_metadata(meta_test: pd.DataFrame) -> np.ndarray:
    comp10 = MIMIC_LABELS[:-1]
    y10 = meta_test[comp10].to_numpy(dtype=np.float32)
    y_shd_no_pasp = np.max(y10, axis=1, keepdims=True)
    return np.concatenate([y10, y_shd_no_pasp], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    locks_dir = get_path("checkpoints", "governance_locks")
    verify_test_locks(locks_dir)
    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    split_dir = get_path("processed", "mimic_iv_ext_shd_splits")
    en_runs = get_path("checkpoints", "echonext_mini")
    en_data = get_path("processed", "echonext_mini")
    author_dir = get_path("checkpoints", "echonext_author_optional")
    reports_root = get_path("results", "root")

    ts = datetime.now(ZoneInfo("Europe/London")).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else (reports_root / f"cross_system_{ts}")
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # ---- Load stats & author params ----
    mimic_stats = json.loads((runs_dir / "manifests" / "normalization_stats.json").read_text())
    en_stats = json.loads((en_runs / "manifests" / "normalization_stats.json").read_text())
    wav_param_path = author_dir / "models/echonext_multilabel_minimodel/waveform_normalization_params.json"
    if not wav_param_path.exists():
        wav_param_path = get_path("manifests", "echonext_mini_waveform_norm_params")
    author_wav_p = json.loads(wav_param_path.read_text(encoding="utf-8"))
    pipe_path = author_dir / "models/echonext_multilabel_minimodel/tabular_transformer.joblib"
    author_pipe = joblib.load(pipe_path) if pipe_path.exists() else None
    if author_pipe is not None:
        scaler_step = author_pipe.steps[0][1]
        imp_step = author_pipe.steps[1][1]
        assert list(scaler_step.feature_names_in_) == ["age_at_ecg", "ventricular_rate", "atrial_rate", "pr_interval", "qrs_duration", "qt_corrected"]
    else:
        scaler_step = None
        imp_step = None

    # =====================================================================
    # PART A: MIMIC v2 -> EchoNext-Mini official test (n = 5,442)
    # =====================================================================
    en_meta = pd.read_csv(en_data / "echonext_metadata_100k.csv")
    en_test_meta = en_meta[en_meta["split"] == "test"].reset_index(drop=True)
    y_en_11 = _harmonized_y_from_en_metadata(en_test_meta)
    assert len(en_test_meta) == 5442 and y_en_11.shape == (5442, 11)

    en_wav_raw = np.load(en_data / "EchoNext_test_waveforms.npy", allow_pickle=False).astype(np.float32)
    en_muse = en_wav_raw * np.asarray(author_wav_p["std"], dtype=np.float32) + np.asarray(author_wav_p["mean"], dtype=np.float32)
    en_uv_2500 = en_muse * np.float32(MUSE_UV_PER_UNIT)
    en_uv_5000 = _upsample_2500_to_5000(en_uv_2500)

    # Source-standardized MIMIC inputs (PRIMARY)
    m_wmean = np.asarray(mimic_stats["waveform_mean"], dtype=np.float32)
    m_wstd = np.asarray(mimic_stats["waveform_std"], dtype=np.float32)
    en_for_mimic_w = ((en_uv_5000 - m_wmean) / m_wstd).astype(np.float32)

    # Sensitivity: unscaled (without *4.88 MUSE->uV)
    en_muse_5000 = _upsample_2500_to_5000(en_muse)
    en_for_mimic_w_noscale = ((en_muse_5000 - m_wmean) / m_wstd).astype(np.float32)

    # Target unlabeled restandardization sensitivity on EchoNext test
    tgt_wmean = en_uv_5000.mean(axis=(0, 1, 2), keepdims=True)
    tgt_wstd = en_uv_5000.std(axis=(0, 1, 2), keepdims=True)
    en_for_mimic_w_restd = ((en_uv_5000 - tgt_wmean) / tgt_wstd).astype(np.float32)

    # MIMIC 6 tabular features from echonext_metadata_100k.csv (drop atrial_rate)
    sex_bin = en_test_meta["sex"].astype(str).str.lower().map({"male": 1.0, "female": 0.0}).to_numpy(dtype=np.float32)
    raw_en_tab6 = np.column_stack([
        sex_bin,
        pd.to_numeric(en_test_meta["ventricular_rate"], errors="coerce").to_numpy(dtype=np.float32),
        pd.to_numeric(en_test_meta["pr_interval"], errors="coerce").to_numpy(dtype=np.float32),
        pd.to_numeric(en_test_meta["qrs_duration"], errors="coerce").to_numpy(dtype=np.float32),
        pd.to_numeric(en_test_meta["qt_corrected"], errors="coerce").to_numpy(dtype=np.float32),
        pd.to_numeric(en_test_meta["age_at_ecg"], errors="coerce").to_numpy(dtype=np.float32),
    ])
    m_tmed = np.asarray(mimic_stats["tabular_median"], dtype=np.float32)
    m_tmean = np.asarray(mimic_stats["tabular_mean"], dtype=np.float32)
    m_tstd = np.asarray(mimic_stats["tabular_std"], dtype=np.float32)
    en_for_mimic_t = ((np.where(np.isnan(raw_en_tab6), m_tmed, raw_en_tab6) - m_tmean) / m_tstd).astype(np.float32)

    # Target-restandardized tabular
    tab6_imp = np.where(np.isnan(raw_en_tab6), np.nanmedian(raw_en_tab6, axis=0), raw_en_tab6)
    en_for_mimic_t_restd = ((tab6_imp - tab6_imp.mean(axis=0)) / tab6_imp.std(axis=0)).astype(np.float32)

    # Evaluate locked MIMIC models on EchoNext test
    mimic_to_en_probs: dict[str, list[np.ndarray]] = {"DGRNet": [], "ECGFounder-Frozen": [], "ECGFounder-FT": [], "GS_ECG": [], "DGRNet_x2": []}
    mimic_to_en_restd: dict[str, list[np.ndarray]] = {"DGRNet": [], "ECGFounder-Frozen": [], "ECGFounder-FT": [], "GS_ECG": [], "DGRNet_x2": []}
    mimic_to_en_noscale: dict[str, list[np.ndarray]] = {"DGRNet": [], "ECGFounder-FT": []}

    p0c = runs_dir / "p0_core"
    p0f = runs_dir / "p0_fusion"
    for fam in ("DGRNet", "ECGFounder-Frozen", "ECGFounder-FT"):
        for s in SEEDS:
            rdir = p0c / f"{fam}_seed{s}"
            cfg = json.loads((rdir / "config.json").read_text())
            model = build_v6_model(cfg)
            ckpt = torch.load(rdir / "best_model.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model"], strict=True)
            del ckpt
            p_main = _infer_array(model, en_for_mimic_w, en_for_mimic_t, device)
            p_re = _infer_array(model, en_for_mimic_w_restd, en_for_mimic_t_restd, device)
            mimic_to_en_probs[fam].append(p_main)
            mimic_to_en_restd[fam].append(p_re)
            np.save(pred_dir / f"mimic_to_en_{fam}_seed{s}.npy", p_main)
            if fam in mimic_to_en_noscale:
                mimic_to_en_noscale[fam].append(_infer_array(model, en_for_mimic_w_noscale, en_for_mimic_t, device))
            del model

    for i, s in enumerate(SEEDS):
        par = json.loads((p0f / "GS_ECG" / f"seed{s}" / "cal_grid" / "model.json").read_text())
        p_f = apply_fusion(mimic_to_en_probs["ECGFounder-Frozen"][i], mimic_to_en_probs["DGRNet"][i], par)
        mimic_to_en_probs["GS_ECG"].append(p_f)
        mimic_to_en_restd["GS_ECG"].append(apply_fusion(mimic_to_en_restd["ECGFounder-Frozen"][i], mimic_to_en_restd["DGRNet"][i], par))
        np.save(pred_dir / f"mimic_to_en_GS_ECG_seed{s}.npy", p_f)
    for (ia, ib), (sa, sb) in zip(DISTINCT_PAIRS, PAIRS):
        par = json.loads((p0f / "DGRNet_x2" / f"seed{sa}_seed{sb}" / "cal_grid" / "model.json").read_text())
        p_f = apply_fusion(mimic_to_en_probs["DGRNet"][ia], mimic_to_en_probs["DGRNet"][ib], par)
        mimic_to_en_probs["DGRNet_x2"].append(p_f)
        mimic_to_en_restd["DGRNet_x2"].append(apply_fusion(mimic_to_en_restd["DGRNet"][ia], mimic_to_en_restd["DGRNet"][ib], par))
        np.save(pred_dir / f"mimic_to_en_DGRNet_x2_seed{sa}_seed{sb}.npy", p_f)

    # Load within-system EchoNext predictions sliced to exact 11 harmonized outcomes
    within_en_probs = {
        "DGRNet": [np.load(en_runs / f"evaluation/DGRNet/seed{s}/test_probs.npy")[:, EN_TO_11_IDX] for s in SEEDS],
        "ECGFounder-Frozen": [np.load(en_runs / f"evaluation/Frozen/seed{s}/test_probs.npy")[:, EN_TO_11_IDX] for s in SEEDS],
        "ECGFounder-FT": [np.load(en_runs / f"evaluation/FT/seed{s}/test_probs.npy")[:, EN_TO_11_IDX] for s in SEEDS],
        "GS_ECG": [np.load(en_runs / f"evaluation/GS_ECG/seed{s}/test_probs.npy")[:, EN_TO_11_IDX] for s in SEEDS],
        "DGRNet_x2": [np.load(en_runs / f"evaluation/DGRNet_x2/seed{sa}_seed{sb}/test_probs.npy")[:, EN_TO_11_IDX] for sa, sb in PAIRS],
    }

    # =====================================================================
    # PART B: v5 EchoNext & Author EchoNext-Mini -> MIMIC v2 test (n = 7,604)
    # =====================================================================
    authorize_test_access(split_dir / "MIMIC_SHD_test_waveforms.npy", caller="scripts.run_v6_stage5_cross_system", split="test")
    y_mimic_11 = np.load(split_dir / "MIMIC_SHD_test_labels.npy")
    mimic_w_mv = np.load(split_dir / "MIMIC_SHD_test_waveforms.npy", allow_pickle=False)
    mimic_tab6_raw = np.load(get_path("processed", "mimic_iv_ext_shd_manifests") / "test_tabular_raw.npy")
    assert len(y_mimic_11) == 7604

    en_auth_wave_on_mimic = _author_preprocess_mimic_waveforms(mimic_w_mv, author_wav_p)
    np.save(pred_dir / "mimic_test_preprocessed_for_echonext_author.npy", en_auth_wave_on_mimic[:16])  # tiny sanity sample only

    # v5 EchoNext waveform preprocessing + upsample
    e_wmean = np.asarray(en_stats["waveform_mean"], dtype=np.float32)
    e_wstd = np.asarray(en_stats["waveform_std"], dtype=np.float32)
    mimic_for_en_w_norm250 = ((en_auth_wave_on_mimic - e_wmean) / e_wstd).astype(np.float32)
    mimic_for_en_w = _upsample_2500_to_5000(mimic_for_en_w_norm250)

    # Target unlabeled restandardization on MIMIC test
    m_tgt_wmean = en_auth_wave_on_mimic.mean(axis=(0, 1, 2), keepdims=True)
    m_tgt_wstd = en_auth_wave_on_mimic.std(axis=(0, 1, 2), keepdims=True)
    mimic_for_en_w_restd = _upsample_2500_to_5000(((en_auth_wave_on_mimic - m_tgt_wmean) / m_tgt_wstd).astype(np.float32))

    # v5 EchoNext 7 tabular cols: [sex, vr, ar(imputed=81.0), pr, qrs, qtc, age]
    def _build_v5_en_tab7(ar_fill: float) -> np.ndarray:
        raw7 = np.column_stack([
            mimic_tab6_raw[:, 0],
            mimic_tab6_raw[:, 1],
            np.full(len(mimic_tab6_raw), ar_fill, dtype=np.float32),
            mimic_tab6_raw[:, 2],
            mimic_tab6_raw[:, 3],
            mimic_tab6_raw[:, 4],
            mimic_tab6_raw[:, 5],
        ])
        e_tmed = np.asarray(en_stats["tabular_median"], dtype=np.float32)
        e_tmean = np.asarray(en_stats["tabular_mean"], dtype=np.float32)
        e_tstd = np.asarray(en_stats["tabular_std"], dtype=np.float32)
        return ((np.where(np.isnan(raw7), e_tmed, raw7) - e_tmean) / e_tstd).astype(np.float32)

    mimic_for_v5_en_t = _build_v5_en_tab7(81.0)
    mimic_for_v5_en_t_ar0 = _build_v5_en_tab7(0.0)

    # Author published tabular: [sex, age, vr, ar(0), pr(fillna 0), qrs, qtc]
    def _build_author_tab7(ar_fill: float) -> np.ndarray:
        float6 = np.column_stack([
            mimic_tab6_raw[:, 5],  # age
            mimic_tab6_raw[:, 1],  # vr
            np.full(len(mimic_tab6_raw), ar_fill, dtype=np.float32),  # ar
            np.where(np.isnan(mimic_tab6_raw[:, 2]), 0.0, mimic_tab6_raw[:, 2]),  # pr fillna(0)
            mimic_tab6_raw[:, 3],  # qrs
            mimic_tab6_raw[:, 4],  # qtc
        ]).astype(np.float64)
        scaled = (float6 - scaler_step.mean_) / scaler_step.scale_
        imputed = np.where(np.isnan(scaled), imp_step.statistics_, scaled)
        return np.column_stack([mimic_tab6_raw[:, 0], imputed]).astype(np.float32)

    mimic_for_author_t = _build_author_tab7(0.0)
    mimic_for_author_t_ar81 = _build_author_tab7(81.0)

    en_ft_cond = json.loads((en_runs / "selection/ft_selection.json").read_text())["selected"]["condition"]
    en_to_mimic_12: dict[str, list[np.ndarray]] = {"DGRNet": [], "ECGFounder-Frozen": [], "ECGFounder-FT": [], "GS_ECG": [], "DGRNet_x2": []}
    en_to_mimic_11: dict[str, list[np.ndarray]] = {"DGRNet": [], "ECGFounder-Frozen": [], "ECGFounder-FT": [], "GS_ECG": [], "DGRNet_x2": []}
    en_to_mimic_restd_11: dict[str, list[np.ndarray]] = {"DGRNet": [], "ECGFounder-FT": []}
    en_to_mimic_ar0_11: dict[str, list[np.ndarray]] = {"DGRNet": [], "ECGFounder-FT": []}

    for fam, tr_prefix in [("DGRNet", "DGRNET"), ("ECGFounder-Frozen", "FROZEN"), ("ECGFounder-FT", en_ft_cond)]:
        for s in SEEDS:
            tdir = en_runs / "trials" / f"{tr_prefix}_seed{s}"
            cfg = json.loads((en_runs / "configs" / f"{tr_prefix}_seed{s}.json").read_text())
            model = make_model(cfg)
            ckpt = torch.load(tdir / "best_model.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model"], strict=True)
            del ckpt
            p12 = _infer_array(model, mimic_for_en_w, mimic_for_v5_en_t, device)
            en_to_mimic_12[fam].append(p12)
            en_to_mimic_11[fam].append(p12[:, EN_TO_11_IDX])
            np.save(pred_dir / f"en_to_mimic_{fam}_seed{s}_12lbl.npy", p12)
            if fam in en_to_mimic_restd_11:
                en_to_mimic_restd_11[fam].append(_infer_array(model, mimic_for_en_w_restd, mimic_for_v5_en_t, device)[:, EN_TO_11_IDX])
                en_to_mimic_ar0_11[fam].append(_infer_array(model, mimic_for_en_w, mimic_for_v5_en_t_ar0, device)[:, EN_TO_11_IDX])
            del model

    for i, s in enumerate(SEEDS):
        par = json.loads((en_runs / "fusion" / "GS_ECG" / f"seed{s}" / "model.json").read_text())
        pf = apply_fusion(en_to_mimic_12["ECGFounder-Frozen"][i], en_to_mimic_12["DGRNet"][i], par)
        en_to_mimic_12["GS_ECG"].append(pf)
        en_to_mimic_11["GS_ECG"].append(pf[:, EN_TO_11_IDX])
        np.save(pred_dir / f"en_to_mimic_GS_ECG_seed{s}_12lbl.npy", pf)
    for (ia, ib), (sa, sb) in zip(DISTINCT_PAIRS, PAIRS):
        par = json.loads((en_runs / "fusion" / "DGRNet_x2" / f"seed{sa}_seed{sb}" / "model.json").read_text())
        pf = apply_fusion(en_to_mimic_12["DGRNet"][ia], en_to_mimic_12["DGRNet"][ib], par)
        en_to_mimic_12["DGRNet_x2"].append(pf)
        en_to_mimic_11["DGRNet_x2"].append(pf[:, EN_TO_11_IDX])
        np.save(pred_dir / f"en_to_mimic_DGRNet_x2_seed{sa}_seed{sb}_12lbl.npy", pf)

    # Direction 3: Author published EchoNext-Mini -> MIMIC v2 test
    spec = importlib.util.spec_from_file_location("author_resnet1d_tab", author_dir / "cradlenet/models/resnet1d_tabular.py")
    auth_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(auth_mod)
    auth_m = auth_mod.ResNet1dWithTabular(len_tabular_feature_vector=7, filter_size=16, num_classes=12)
    auth_w = torch.load(author_dir / "models/echonext_multilabel_minimodel/weights.pt", map_location="cpu", weights_only=False)
    auth_m.load_state_dict(auth_w["model"], strict=True)
    del auth_w
    p_auth_12 = _infer_array(auth_m, en_auth_wave_on_mimic, mimic_for_author_t, device)
    p_auth_ar81_12 = _infer_array(auth_m, en_auth_wave_on_mimic, mimic_for_author_t_ar81, device)
    np.save(pred_dir / "author_to_mimic_12lbl.npy", p_auth_12)
    del auth_m

    within_mimic_probs = {
        "DGRNet": [np.load(p0c / f"DGRNet_seed{s}" / "test_probs.npy") for s in SEEDS],
        "ECGFounder-Frozen": [np.load(p0c / f"ECGFounder-Frozen_seed{s}" / "test_probs.npy") for s in SEEDS],
        "ECGFounder-FT": [np.load(p0c / f"ECGFounder-FT_seed{s}" / "test_probs.npy") for s in SEEDS],
        "GS_ECG": [np.load(p0f / "GS_ECG" / f"seed{s}" / "cal_grid" / "test_probs.npy") for s in SEEDS],
        "DGRNet_x2": [np.load(p0f / "DGRNet_x2" / f"seed{sa}_seed{sb}" / "cal_grid" / "test_probs.npy") for sa, sb in PAIRS],
    }

    # =====================================================================
    # PART C: Compute Metrics, Transfer Gaps, H1 Verdicts & Locked Thresholds
    # =====================================================================
    pc_en, sc_en = generate_patient_seed_draws(len(y_en_11), n_boot=1000, n_seeds=3, seed=2026)
    pc_mi, sc_mi = generate_patient_seed_draws(len(y_mimic_11), n_boot=1000, n_seeds=3, seed=2026)

    perf_rows, label_rows, gap_rows, h1_rows, cal_rows, op_rows = [], [], [], [], [], []
    ap_ix = 2 * 11 + 1
    au_ix = 2 * 11
    shd_ap_ix = 11 + 10

    def _eval_block(setting: str, y_t: np.ndarray, pmap: dict[str, list[np.ndarray]], pc_t: np.ndarray, sc_t: np.ndarray) -> dict[str, dict]:
        res_map = {}
        for mname, plist in pmap.items():
            res = eval_member_bootstrap(y_t, plist, pc_t, sc_t, is_pair_ensemble=(mname == "DGRNet_x2"))
            res_map[mname] = res
            c_ap = summarize_ci(res["boot_combined"][:, ap_ix])
            c_au = summarize_ci(res["boot_combined"][:, au_ix])
            c_shd = summarize_ci(res["boot_combined"][:, shd_ap_ix])
            perf_rows.append(
                {
                    "setting": setting, "model": mname, "n": len(y_t), "n_members": len(plist),
                    "shd_prevalence_harmonized": float(y_t[:, -1].mean()),
                    "mean_auroc": float(res["point_mean"][au_ix]), "mean_auroc_ci95_low": c_au["ci95_low"], "mean_auroc_ci95_high": c_au["ci95_high"],
                    "mean_auprc": float(res["point_mean"][ap_ix]), "mean_auprc_ci95_low": c_ap["ci95_low"], "mean_auprc_ci95_high": c_ap["ci95_high"],
                    "shd_auprc": float(res["point_mean"][shd_ap_ix]), "shd_auprc_ci95_low": c_shd["ci95_low"], "shd_auprc_ci95_high": c_shd["ci95_high"],
                    "composite_note": "EchoNext models trained with PASP in composite head" if ("en_" in setting or "within_echonext" in setting or "author" in setting) else "MIMIC 10-comp SHD",
                }
            )
            for j, lbl in enumerate(MIMIC_LABELS):
                ca = summarize_ci(res["boot_combined"][:, j])
                cp = summarize_ci(res["boot_combined"][:, 11 + j])
                label_rows.append({"setting": setting, "model": mname, "label": lbl, "auroc": float(res["point_mean"][j]), "auroc_ci95_low": ca["ci95_low"], "auroc_ci95_high": ca["ci95_high"], "auprc": float(res["point_mean"][11 + j]), "auprc_ci95_low": cp["ci95_low"], "auprc_ci95_high": cp["ci95_high"]})
            cs = [calibration_metrics(y_t[:, -1], p[:, -1]) for p in plist]
            cal_rows.append({"setting": setting, "model": mname, "brier_mean": float(np.mean([c["brier"] for c in cs])), "slope_mean": float(np.mean([c["cal_slope"] for c in cs])), "intercept_mean": float(np.mean([c["cal_intercept"] for c in cs]))})
        return res_map

    r_within_en = _eval_block("within_echonext_11", y_en_11, within_en_probs, pc_en, sc_en)
    r_m_to_e = _eval_block("transfer_mimic_to_en_source_norm", y_en_11, mimic_to_en_probs, pc_en, sc_en)
    _ = _eval_block("transfer_mimic_to_en_target_restd", y_en_11, mimic_to_en_restd, pc_en, sc_en)
    _ = _eval_block("transfer_mimic_to_en_no_4p88_scale", y_en_11, mimic_to_en_noscale, pc_en, sc_en)

    r_within_mi = _eval_block("within_mimic_11", y_mimic_11, within_mimic_probs, pc_mi, sc_mi)
    r_e_to_m = _eval_block("transfer_en_to_mimic_source_norm", y_mimic_11, en_to_mimic_11, pc_mi, sc_mi)
    _ = _eval_block("transfer_en_to_mimic_target_restd", y_mimic_11, en_to_mimic_restd_11, pc_mi, sc_mi)
    _ = _eval_block("transfer_en_to_mimic_atrial_rate_0", y_mimic_11, en_to_mimic_ar0_11, pc_mi, sc_mi)
    _ = _eval_block("transfer_author_to_mimic", y_mimic_11, {"Official-EchoNext-Mini": [p_auth_12[:, EN_TO_11_IDX]], "Official-EchoNext-Mini-ar81": [p_auth_ar81_12[:, EN_TO_11_IDX]]}, pc_mi, sc_mi)

    # Transfer Gap = M_within(D) - M_transfer(S->D) and H1 formally tested
    for dir_name, r_in, r_tr in [
        ("target_EchoNext_primary_MIMIC_to_EN", r_within_en, r_m_to_e),
        ("target_MIMIC_secondary_EN_to_MIMIC", r_within_mi, r_e_to_m),
    ]:
        gap_boot_store: dict[str, np.ndarray] = {}
        gap_pt_store: dict[str, float] = {}
        for mname in ("DGRNet", "ECGFounder-Frozen", "ECGFounder-FT", "GS_ECG", "DGRNet_x2"):
            for mlabel, c_ix in [("mean_auprc", ap_ix), ("mean_auroc", au_ix), ("shd_auprc", shd_ap_ix)]:
                pt_g = float(r_in[mname]["point_mean"][c_ix] - r_tr[mname]["point_mean"][c_ix])
                bg = r_in[mname]["boot_combined"][:, c_ix] - r_tr[mname]["boot_combined"][:, c_ix]
                c_g = summarize_ci(bg)
                gap_rows.append({"target_direction": dir_name, "model": mname, "metric": mlabel, "within": float(r_in[mname]["point_mean"][c_ix]), "transfer": float(r_tr[mname]["point_mean"][c_ix]), "transfer_gap": pt_g, "ci95_low": c_g["ci95_low"], "ci95_high": c_g["ci95_high"], "valid_draws": c_g["valid_draws"]})
                if mlabel == "mean_auprc":
                    gap_pt_store[mname] = pt_g
                    gap_boot_store[mname] = bg

        for h1_id, ma, mb in [("H1_FT_vs_DGRNet", "ECGFounder-FT", "DGRNet"), ("H1_GS_vs_DGRNet_x2", "GS_ECG", "DGRNet_x2")]:
            diff_pt = gap_pt_store[ma] - gap_pt_store[mb]
            diff_b = gap_boot_store[ma] - gap_boot_store[mb]
            cd = summarize_ci(diff_b)
            verdict = "undefined"
            if cd["valid_draws"] > 0:
                if cd["ci95_high"] < 0.0:
                    verdict = "supported"
                elif cd["ci95_low"] > 0.0:
                    verdict = "opposite_direction"
                else:
                    verdict = "not_supported"
            h1_rows.append({"target_direction": dir_name, "id": h1_id, "gap_a": gap_pt_store[ma], "gap_b": gap_pt_store[mb], "gap_diff_a_minus_b": diff_pt, "ci95_low": cd["ci95_low"], "ci95_high": cd["ci95_high"], "valid_draws": cd["valid_draws"], "verdict": verdict})

    # Source-locked operating threshold transfer (zero target refit)
    mimic_thresh_map = {e["id"]: e["rules"] for e in json.loads((runs_dir / "thresholds.json").read_text())["items"]}
    en_val_y = np.load(en_runs / "trials/DGRNET_seed2026/val_labels.npy")[:, -1]
    en_val_map = {
        "DGRNet": [np.load(en_runs / f"trials/DGRNET_seed{s}/val_probs.npy")[:, -1] for s in SEEDS],
        "ECGFounder-Frozen": [np.load(en_runs / f"trials/FROZEN_seed{s}/val_probs.npy")[:, -1] for s in SEEDS],
        "ECGFounder-FT": [np.load(en_runs / f"trials/{en_ft_cond}_seed{s}/val_probs.npy")[:, -1] for s in SEEDS],
        "GS_ECG": [np.load(en_runs / f"fusion/GS_ECG/seed{s}/val_probs.npy")[:, -1] for s in SEEDS],
        "DGRNet_x2": [np.load(en_runs / f"fusion/DGRNet_x2/seed{sa}_seed{sb}/val_probs.npy")[:, -1] for sa, sb in PAIRS],
    }

    for fam, tids in [("GS_ECG", [f"fusion/GS_ECG/seed{s}/cal_grid" for s in SEEDS]), ("DGRNet", [f"DGRNet_seed{s}" for s in SEEDS]), ("ECGFounder-FT", [f"ECGFounder-FT_seed{s}" for s in SEEDS])]:
        for rname in ("sens80", "sens90_max_spec", "youden_max"):
            confs = []
            for mi, tid in enumerate(tids):
                if mimic_thresh_map[tid][rname]["achieved"]:
                    cut = mimic_thresh_map[tid][rname]["threshold"]
                    confs.append(confusion_at_cutoff(y_en_11[:, -1], mimic_to_en_probs[fam][mi][:, -1], cut))
            if confs:
                op_rows.append({"direction": "MIMIC_to_EchoNext", "model": fam, "source_rule": rname, "referral_rate": float(np.mean([c["referral_rate"] for c in confs])), "sensitivity": float(np.mean([c["sensitivity"] for c in confs])), "specificity": float(np.mean([c["specificity"] for c in confs])), "ppv": float(np.mean([c["ppv"] for c in confs])), "npv": float(np.mean([c["npv"] for c in confs]))})

    for fam in ("GS_ECG", "DGRNet", "ECGFounder-FT"):
        rules_list = [compute_threshold_table(en_val_y, vp) for vp in en_val_map[fam]]
        for rname in ("sens80", "sens90_max_spec", "youden_max"):
            confs = [confusion_at_cutoff(y_mimic_11[:, -1], en_to_mimic_11[fam][mi][:, -1], rl[rname]["threshold"]) for mi, rl in enumerate(rules_list) if rl[rname]["achieved"]]
            if confs:
                op_rows.append({"direction": "EchoNext_to_MIMIC", "model": fam, "source_rule": rname, "referral_rate": float(np.mean([c["referral_rate"] for c in confs])), "sensitivity": float(np.mean([c["sensitivity"] for c in confs])), "specificity": float(np.mean([c["specificity"] for c in confs])), "ppv": float(np.mean([c["ppv"] for c in confs])), "npv": float(np.mean([c["npv"] for c in confs]))})

    _write_csv(out_dir / "cross_system_overall.csv", perf_rows)
    _write_csv(out_dir / "cross_system_per_label.csv", label_rows)
    _write_csv(out_dir / "cross_system_transfer_gaps.csv", gap_rows)
    _write_csv(out_dir / "cross_system_h1_verdict.csv", h1_rows)
    _write_csv(out_dir / "cross_system_calibration.csv", cal_rows)
    _write_csv(out_dir / "cross_system_threshold_transfer.csv", op_rows)

    manifest = {
        "completed_london": _now(),
        "outputs": {str(p.relative_to(out_dir)): _sha(p) for p in sorted(out_dir.rglob("*.csv"))},
    }
    (out_dir / "cross_system_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STAGE5_CROSS_SYSTEM_OK", json.dumps({"out_dir": str(out_dir), "h1": h1_rows}), flush=True)


if __name__ == "__main__":
    main()
