#!/usr/bin/env python3
"""Complete single-session locked-test evaluation for GS-ECG (When / What / Which).

Evaluates all previously validation-only claims across BOTH locked test cohorts:
  - MIMIC-IV-Ext-SHD locked test (n = 7,604, 11 outputs)
  - EchoNext-Mini locked test (n = 5,442, 11 harmonized shared outputs + 12 native outputs)

Governance & Read-Only Source Guarantees:
  - Requires an existing frozen Git tag passed via --confirm-frozen-tag <TAG> (e.g. v1-frozen).
  - Verifies both ANALYSIS_PLAN_LOCK.json and MODEL_LOCK.json SHA256 locks before reading test data.
  - NEVER writes into read-only source workspaces (/data2/jiacong_working/mimic-shd-v6, etc.).
  - Stores intermediate test prediction caches under git-ignored checkpoints/locked_test_cache/.
  - Stores aggregate English CSV/JSON summaries under results/locked_test_when_what_which/.
  - Keeps CUDA strictly isolated inside GPU subprocess workers so the CPU fork multiprocessing
    phase never encounters CUDA-before-fork issues.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import copy
import csv
import gc
import hashlib
import json
import math
import multiprocessing as mp
import pickle
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import chi2, rankdata, spearmanr, t as student_t
from sklearn.metrics import average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_processing.harmonize_echonext_mini import (
    EN_TO_11_IDX,
    MUSE_UV_PER_UNIT,
    harmonized_labels_from_echonext_metadata,
    load_echonext_waveform_norm_params,
)
from shd.constants import LABEL_COLUMNS, SHD_LABEL_IDX, TABULAR_COLUMNS
from shd.data.test_guard import authorize_test_access, verify_test_locks
from shd.utils.paths import get_path

PYTHON_BIN = sys.executable
SEEDS = (2026, 2027, 2028)
DGR_PAIRS = ((0, 1), (0, 2), (1, 2))
DGR_SEED_PAIRS = ((2026, 2027), (2026, 2028), (2027, 2028))
SHORT_LABELS = ("LVEF", "LVWT", "AS", "AR", "MR", "TR", "PR", "RV", "EFF", "TRV", "SHD")
EN_SHORT_12 = ("LVEF", "LVWT", "AS", "AR", "MR", "TR", "PR", "RV", "EFF", "PASP", "TRV", "SHD_12")
K = len(LABEL_COLUMNS)
MIMIC_BUDGETS = {100: 5, 300: 5, 1000: 3, 3000: 3, 10000: 3, 30161: 3}
EN_BUDGETS = {100: 3, 300: 3, 1000: 3, 3000: 3, 10000: 3, 26218: 3}
SENS_BUDGETS = (300, 1000, 30161)
BUDGET_SEEDS = {
    100: [101, 102, 103],
    300: [301, 302, 303],
    1000: [1001, 1002, 1003],
    3000: [3001, 3002, 3003],
    10000: [10001, 10002, 10003],
}
CONCEPT_ORDER = (
    "voltage_hypertrophy",
    "rhythm_af_flutter",
    "pacing",
    "conduction_bbb_fasc",
    "infarct_stt",
    "pericarditis_ste",
    "age_sex",
)
STRUCTURAL_LABELS = ("LVWT", "AS", "AR", "PR")
FUNC_HEMO_LABELS = ("LVEF", "TR", "MR", "TRV", "RV", "SHD", "EFF")
FIG3_LABEL_ORDER = STRUCTURAL_LABELS + FUNC_HEMO_LABELS
LABEL_TO_GROUP = {
    **{lab: "structural" for lab in STRUCTURAL_LABELS},
    **{lab: "function_haemodynamic" for lab in FUNC_HEMO_LABELS},
}
SHORT_LABEL_INDEX = {lab: idx for idx, lab in enumerate(SHORT_LABELS)}
CONCEPT_SHORT = {
    "voltage_hypertrophy": "Voltage",
    "rhythm_af_flutter": "Rhythm",
    "pacing": "Pacing",
    "conduction_bbb_fasc": "Conduction",
    "infarct_stt": "Infarct ST-T",
    "pericarditis_ste": "Pericard. STE",
    "age_sex": "Age / sex",
}
PRESPEC_FOCAL: dict[tuple[str, str], dict[str, Any]] = {
    ("voltage_hypertrophy", "LVWT"): {"expected_sign": -1, "box_style": "solid", "category": "voltage"},
    ("voltage_hypertrophy", "AS"): {"expected_sign": -1, "box_style": "dashed", "category": "voltage"},
    ("rhythm_af_flutter", "TR"): {"expected_sign": +1, "box_style": "solid", "category": "rhythm"},
    ("rhythm_af_flutter", "MR"): {"expected_sign": +1, "box_style": "solid", "category": "rhythm"},
    ("rhythm_af_flutter", "TRV"): {"expected_sign": +1, "box_style": "dashed", "category": "rhythm"},
    ("pericarditis_ste", "EFF"): {"expected_sign": +1, "box_style": "dashed", "category": "pericarditis"},
}

CACHE_ROOT = PROJECT_ROOT / "checkpoints" / "locked_test_cache"
DEFAULT_OUT_ROOT = PROJECT_ROOT / "results" / "locked_test_when_what_which"
N_CPU_WORKERS = 36

_RECAL_CTX: dict[str, Any] = {}


def _check_git_tag(tag_name: str) -> bool:
    res = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "rev-parse", "--verify", f"refs/tags/{tag_name}"],
        capture_output=True,
        text=True,
    )
    return res.returncode == 0


def _verify_frozen_gate(tag_name: str) -> dict[str, str]:
    tag = tag_name.strip()
    if not tag:
        raise PermissionError("Pass --confirm-frozen-tag <TAG> after creating the frozen Git tag.")
    if not _check_git_tag(tag):
        raise PermissionError(f"Frozen Git tag '{tag}' does not exist in {PROJECT_ROOT}.")
    return verify_test_locks(get_path("checkpoints", "governance_locks"))


def _logit_clip(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    arr = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(arr / (1.0 - arr))


def _logit_equal_fusion(pa: np.ndarray, pb: np.ndarray) -> np.ndarray:
    z = 0.5 * (_logit_clip(pa) + _logit_clip(pb))
    return (1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))).astype(np.float32)


def _norm_tabular_from_stats(
    raw_tab: np.ndarray,
    stats: dict[str, Any],
    tabular_columns: list[str] | None = None,
) -> np.ndarray:
    tab_med = np.asarray(stats["tabular_median"], dtype=np.float32)
    tab_mean = np.asarray(stats["tabular_mean"], dtype=np.float32)
    tab_std = np.asarray(stats["tabular_std"], dtype=np.float32)
    if tabular_columns is None:
        return ((np.where(np.isnan(raw_tab), tab_med, raw_tab) - tab_mean) / tab_std).astype(np.float32)
    keep = [TABULAR_COLUMNS.index(c) for c in tabular_columns]
    out = np.zeros((len(raw_tab), len(TABULAR_COLUMNS)), dtype=np.float32)
    if keep:
        sub = raw_tab[:, keep]
        imp = np.where(np.isnan(sub), tab_med[keep], sub)
        out[:, keep] = ((imp - tab_mean[keep]) / tab_std[keep]).astype(np.float32)
    return out


def _norm_wave_inplace(raw_wave: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    w = np.array(raw_wave, dtype=np.float32, copy=True)
    w *= np.float32(stats["waveform_scale"])
    w -= np.asarray(stats["waveform_mean"], dtype=np.float32)
    w /= np.asarray(stats["waveform_std"], dtype=np.float32)
    return w


def _try_claim_lock(lock_path: Path) -> bool:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    try:
        os.write(fd, f"{os.getpid()}\n".encode("ascii"))
    finally:
        os.close(fd)
    return True


def _atomic_np_save(target_path: Path, arr: np.ndarray) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.stem}.{os.getpid()}.tmp.npy")
    np.save(tmp_path, arr)
    os.replace(tmp_path, target_path)


def _atomic_write_text(target_path: Path, content: str) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, target_path)


# =============================================================================
# PHASE 1A: GPU FEATURE, AMPLITUDE & CONCEPT STRATA EXTRACTION
# =============================================================================


def phase_gpu_features() -> None:
    import torch
    import torch.nn.functional as F
    from shd.experiments.echonext_budget import make_model
    from shd.protocol.recipes import build_v6_model, get_v6_recipe

    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")

    feat_dir = CACHE_ROOT / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    mimic_splits = get_path("processed", "mimic_iv_ext_shd_splits")
    mimic_manifests = get_path("processed", "mimic_iv_ext_shd_manifests")
    en_data = get_path("processed", "echonext_mini")
    en_runs = get_path("checkpoints", "echonext_mini")

    # 1. MIMIC test 12-lead microvolt amplitudes
    amp_out = feat_dir / "mimic_test_amp12.npz"
    if not amp_out.exists():
        mm_test = np.load(mimic_splits / "MIMIC_SHD_test_waveforms.npy", mmap_mode="r")
        n = int(mm_test.shape[0])
        assert n == 7604, mm_test.shape
        p99_p1 = np.empty((n, 12), dtype=np.float32)
        raw_ptp = np.empty((n, 12), dtype=np.float32)
        for s in range(0, n, 512):
            e = min(s + 512, n)
            w = np.asarray(mm_test[s:e, 0], dtype=np.float32) * np.float32(1000.0)
            w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
            lo, hi = np.percentile(w, [1, 99], axis=1)
            p99_p1[s:e] = (hi - lo).astype(np.float32)
            raw_ptp[s:e] = np.clip(w.max(axis=1) - w.min(axis=1), 0.0, 10000.0).astype(np.float32)
        assert np.isfinite(p99_p1).all() and np.isfinite(raw_ptp).all()
        np.savez(amp_out, test_p99_p1=p99_p1, test_raw_ptp_clip10mV=raw_ptp)
        print(f"[Phase 1A] Saved {amp_out} ({p99_p1.shape})", flush=True)
    else:
        p99_p1 = np.load(amp_out)["test_p99_p1"]

    # 2. MIMIC test 7 independent ECG-concept strata (using frozen T_fusion cutpoints)
    strata_out = feat_dir / "mimic_test_strata_7concepts.parquet"
    if not strata_out.exists():
        meta = json.loads((runs_dir / "core_fig_ade" / "mimic_strata_meta.json").read_text(encoding="utf-8"))
        cut_amp_p67 = float(meta["cut_amp_p67_uV"])
        cut_amp_p33 = float(meta["cut_amp_p33_uV"])
        cut_age_med = float(meta["cut_age_med"])
        cut_age_p67 = float(meta["cut_age_p67"])

        te_map = pd.read_csv(mimic_manifests / "test_row_map.csv")
        assert len(te_map) == 7604
        target_ids = set(te_map["ecg_study_id"].astype(str))
        mm_csv = get_path("raw", "mimic_iv_ecg") / "machine_measurements.csv"
        stmt_map: dict[int, str] = {}
        with mm_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader)
            sid_col = header.index("study_id")
            rep_cols = [i for i, c in enumerate(header) if c.startswith("report_")]
            for row in reader:
                sid = row[sid_col]
                if sid in target_ids:
                    txt = " | ".join(row[i].strip() for i in rep_cols if i < len(row) and row[i].strip())
                    stmt_map[int(sid)] = txt
        assert len(stmt_map) == len(target_ids), f"Matched {len(stmt_map)}/{len(target_ids)} test study_ids"
        te_text = np.array([stmt_map[int(s)].lower() for s in te_map["ecg_study_id"].values], dtype=object)
        te_tab = np.load(mimic_manifests / "test_tabular_raw.npy").astype(np.float32)
        te_amp_mean = p99_p1.mean(axis=1).astype(np.float64)

        sex_i = TABULAR_COLUMNS.index("sex")
        qrs_i = TABULAR_COLUMNS.index("qrs_duration")
        hr_i = TABULAR_COLUMNS.index("ventricular_rate")
        age_i = TABULAR_COLUMNS.index("age_at_ecg")

        def _rx(arr_txt: np.ndarray, pat: str, exclude: str | None = None) -> np.ndarray:
            rc = re.compile(pat, flags=re.IGNORECASE)
            res = np.array([bool(rc.search(s)) for s in arr_txt], dtype=bool)
            if exclude is not None:
                ex = re.compile(exclude, flags=re.IGNORECASE)
                res = res & ~np.array([bool(ex.search(s)) for s in arr_txt], dtype=bool)
            return res

        lvh_stmt = _rx(te_text, r"(?:left|right|bi)?ventricular hypertrophy")
        lowv_stmt = _rx(te_text, r"low voltage")
        volt_high = te_amp_mean >= cut_amp_p67
        volt_low = te_amp_mean <= cut_amp_p33
        pacing = _rx(te_text, r"\b(?:pace|paced|pacing|pacemaker)\b", exclude=r"no (?:electronic )?pacemaker|non-?paced")
        af_fl = _rx(te_text, r"atrial fibrillation|atrial flutter")
        cond_stmt = _rx(te_text, r"bundle branch block|fascicular block|bifascicular|trifascicular|intraventricular conduction|intraventricular block")
        qrs_wide = np.isfinite(te_tab[:, qrs_i]) & (te_tab[:, qrs_i] >= 120.0) & (~pacing)
        infarct_stt = _rx(te_text, r"infarct|ischemi|st-t|st abnormality|t wave abnormality|st depression|t wave inversion|inverted t")
        peri_strict = _rx(te_text, r"pericarditis|st elevation|st elevated|injury pattern|acute .* injury")
        peri_broad = peri_strict | _rx(te_text, r"early repolarization")
        age_high = np.isfinite(te_tab[:, age_i]) & (te_tab[:, age_i] >= cut_age_med)
        age_p67 = np.isfinite(te_tab[:, age_i]) & (te_tab[:, age_i] >= cut_age_p67)
        sex_male = te_tab[:, sex_i] >= 0.5

        df_strata = pd.DataFrame({
            "split": "test",
            "row_index_in_split": te_map["row_index_in_split"].values,
            "mean_amp_uV": te_amp_mean.astype(np.float32),
            "age_at_ecg": te_tab[:, age_i],
            "sex": te_tab[:, sex_i],
            "ventricular_rate": te_tab[:, hr_i],
            "indep_voltage_hypertrophy": (volt_high | lvh_stmt).astype(np.int8),
            "indep_volt_high_only": volt_high.astype(np.int8),
            "indep_volt_low_only": (volt_low | lowv_stmt).astype(np.int8),
            "indep_rhythm_af_flutter": af_fl.astype(np.int8),
            "indep_pacing": pacing.astype(np.int8),
            "indep_conduction_bbb_fasc": (cond_stmt | qrs_wide).astype(np.int8),
            "indep_conduction_stmt_only": cond_stmt.astype(np.int8),
            "indep_infarct_stt": infarct_stt.astype(np.int8),
            "indep_pericarditis_ste": peri_broad.astype(np.int8),
            "indep_pericarditis_ste_strict": peri_strict.astype(np.int8),
            "indep_age_sex": age_high.astype(np.int8),
            "indep_age_p67": age_p67.astype(np.int8),
            "indep_sex_male": sex_male.astype(np.int8),
        })
        df_strata.to_parquet(strata_out, index=False)
        print(f"[Phase 1A] Saved {strata_out} ({len(df_strata)} rows)", flush=True)

    # 3. MIMIC test frozen ECGFounder sequence tokens (bf16 uint16)
    mimic_seq_out = feat_dir / "mimic_test_ecg_seq_bf16_u16.npy"
    if not mimic_seq_out.exists():
        cfg = get_v6_recipe("ECGFounder-Frozen", seed=2026)
        v6_model = build_v6_model(cfg).to(device).eval()
        backbone = v6_model.ecgfounder.eval()
        mimic_stats = json.loads((runs_dir / "manifests" / "normalization_stats.json").read_text(encoding="utf-8"))

        # Val spot-check parity vs existing shared_g_cache/val_ecg_seq_bf16_u16.npy
        val_mm = np.load(mimic_splits / "MIMIC_SHD_val_waveforms.npy", mmap_mode="r")
        val_spot = _norm_wave_inplace(val_mm[:256], mimic_stats)
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            ecg_x = torch.from_numpy(val_spot).to(device).squeeze(1).transpose(1, 2).contiguous()
            mu = ecg_x.mean(dim=(1, 2), keepdim=True)
            sd = ecg_x.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
            spot_seq = backbone.forward_sequence((ecg_x - mu) / sd).to(torch.bfloat16).float().cpu()
        ref_val_u16 = np.load(runs_dir / "shared_g_cache" / "val_ecg_seq_bf16_u16.npy", mmap_mode="r")[:256]
        ref_seq = torch.from_numpy(np.array(ref_val_u16, copy=True)).view(torch.bfloat16).float()
        spot_diff = float((spot_seq - ref_seq).abs().max())
        print(f"[Phase 1A] MIMIC val ecg_seq spot parity max_diff = {spot_diff:.3e}", flush=True)
        assert spot_diff <= 1e-2, f"MIMIC val sequence parity failed: {spot_diff}"

        te_mm = np.load(mimic_splits / "MIMIC_SHD_test_waveforms.npy", mmap_mode="r")
        parts = []
        with torch.no_grad():
            for s in range(0, len(te_mm), 256):
                chunk = _norm_wave_inplace(te_mm[s : s + 256], mimic_stats)
                w = torch.from_numpy(chunk).to(device, non_blocking=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    ecg_x = w.squeeze(1).transpose(1, 2).contiguous()
                    mu = ecg_x.mean(dim=(1, 2), keepdim=True)
                    sd = ecg_x.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
                    seq = backbone.forward_sequence((ecg_x - mu) / sd)
                parts.append(seq.to(torch.bfloat16).view(torch.uint16).cpu().numpy())
        test_u16 = np.concatenate(parts, axis=0)
        assert test_u16.shape == (7604, 20, 1024), test_u16.shape
        np.save(mimic_seq_out, test_u16)
        del v6_model, backbone
        torch.cuda.empty_cache()
        print(f"[Phase 1A] Saved {mimic_seq_out} ({test_u16.shape})", flush=True)

    # 4. EchoNext test frozen ECGFounder sequence tokens (bf16 uint16)
    en_seq_out = feat_dir / "echonext_test_ecg_seq_bf16_u16.npy"
    if not en_seq_out.exists():
        en_cfg = json.loads((en_runs / "configs" / "FROZEN_seed2026.json").read_text(encoding="utf-8"))
        en_cfg["model"]["checkpoint"] = str(get_path("checkpoints", "ecgfounder_pretrained_weights"))
        en_model = make_model(en_cfg).to(device).eval()
        en_backbone = en_model.ecgfounder.eval()
        en_stats = json.loads((en_runs / "manifests" / "normalization_stats.json").read_text(encoding="utf-8"))
        en_wmean = np.asarray(en_stats["waveform_mean"], dtype=np.float32)
        en_wstd = np.asarray(en_stats["waveform_std"], dtype=np.float32)

        def _extract_en_seq(w_arr: np.ndarray) -> np.ndarray:
            out_parts = []
            with torch.no_grad():
                for s in range(0, len(w_arr), 256):
                    en_norm = (np.asarray(w_arr[s : s + 256], dtype=np.float32) - en_wmean) / en_wstd
                    t_w = torch.from_numpy(en_norm).to(device, non_blocking=True)
                    x5000 = F.interpolate(
                        t_w.squeeze(1).transpose(1, 2).contiguous(),
                        size=5000,
                        mode="linear",
                        align_corners=False,
                    )
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        emu = x5000.mean(dim=(1, 2), keepdim=True)
                        esd = x5000.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
                        seq = en_backbone.forward_sequence((x5000 - emu) / esd)
                    out_parts.append(seq.to(torch.bfloat16).view(torch.uint16).cpu().numpy())
            return np.concatenate(out_parts, axis=0)

        # Spot-check parity on first 256 EchoNext val rows
        en_val_mm = np.load(en_data / "EchoNext_val_waveforms.npy", mmap_mode="r")
        en_val_spot = _extract_en_seq(en_val_mm[:256])
        en_ref_val = np.load(runs_dir / "track3_echonext_gen" / "shared_g_cache" / "val_ecg_seq_bf16_u16.npy", mmap_mode="r")[:256]
        en_spot_diff = float(
            (torch.from_numpy(en_val_spot).view(torch.bfloat16).float()
             - torch.from_numpy(np.array(en_ref_val, copy=True)).view(torch.bfloat16).float()).abs().max()
        )
        print(f"[Phase 1A] EchoNext val ecg_seq spot parity max_diff = {en_spot_diff:.3e}", flush=True)
        assert en_spot_diff <= 1e-2, f"EchoNext val sequence parity failed: {en_spot_diff}"

        en_test_w = np.load(en_data / "EchoNext_test_waveforms.npy", allow_pickle=False).astype(np.float32)
        assert len(en_test_w) == 5442, en_test_w.shape
        en_test_u16 = _extract_en_seq(en_test_w)
        assert en_test_u16.shape == (5442, 20, 1024), en_test_u16.shape
        np.save(en_seq_out, en_test_u16)
        del en_model, en_backbone
        torch.cuda.empty_cache()
        print(f"[Phase 1A] Saved {en_seq_out} ({en_test_u16.shape})", flush=True)

    print(f"[Phase 1A] Finished in {time.monotonic()-t0:.1f}s", flush=True)


# =============================================================================
# PHASE 1B & 1C: MIMIC SAVED CHECKPOINTS (88 WHEN + 12 WAVEFORM-ONLY)
# =============================================================================


def phase_gpu_mimic_ckpt(shard: int, num_shards: int) -> None:
    import torch
    from shd.protocol.recipes import DGRNET_ABLATION_COLUMNS, ECGFOUNDER_ABLATION_COLUMNS, build_v6_model

    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")

    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    mimic_splits = get_path("processed", "mimic_iv_ext_shd_splits")
    mimic_manifests = get_path("processed", "mimic_iv_ext_shd_manifests")
    default_stats = runs_dir / "manifests" / "normalization_stats.json"

    jobs: list[dict[str, Any]] = []
    # 88 When strict checkpoints
    for n, nd in MIMIC_BUDGETS.items():
        for d in range(nd):
            if n <= 3000:
                base = runs_dir / "track1_strict_internal" / f"n{n}_draw{d}" / "fold0"
                st_path = base / "strict_stats.json"
            elif n == 10000:
                base = runs_dir / "core_fig_ade" / "strict_runs" / f"n10000_draw{d}" / "fold0"
                st_path = base / "strict_stats.json"
            else:
                base = runs_dir / "core_fig_ade" / "strict_runs" / f"n30161_draw{d}" / "tfusion_es"
                st_path = default_stats
            for mtag in ("S", "S2", "G_echo", "G_FT"):
                jobs.append({
                    "kind": "when_strict",
                    "id": f"n{n}_d{d}_{mtag}",
                    "run_dir": base / mtag,
                    "stats_path": st_path,
                    "val_file": "heldout_val_probs.npy",
                    "check_val": (d == 0),
                    "out_path": CACHE_ROOT / "mimic_strict" / f"n{n}_draw{d}" / f"{mtag}_test_probs.npy",
                    "tab_cols": None,
                })

    # 12 What waveform-only checkpoints
    for cond in ("S-wave", "G-wave", "S-nodemo", "G-nodemo"):
        tcols = list(DGRNET_ABLATION_COLUMNS[cond]) if cond in DGRNET_ABLATION_COLUMNS else list(ECGFOUNDER_ABLATION_COLUMNS[cond])
        for s in SEEDS:
            jobs.append({
                "kind": "waveform_only",
                "id": f"{cond}_seed{s}",
                "run_dir": runs_dir / "knowledge_step2" / f"{cond}_seed{s}",
                "stats_path": default_stats,
                "val_file": "val_probs.npy",
                "check_val": True,
                "out_path": CACHE_ROOT / "mimic_waveform_only" / f"{cond}_seed{s}_test_probs.npy",
                "tab_cols": tcols,
            })

    my_jobs = [j for i, j in enumerate(jobs) if i % num_shards == shard]
    pending = [j for j in my_jobs if not j["out_path"].exists()]
    if not pending:
        print(f"[Phase 1BC shard {shard}] All {len(my_jobs)} cached; skipping.", flush=True)
        return

    print(f"[Phase 1BC shard {shard}] Running {len(pending)}/{len(my_jobs)} checkpoints on {device}...", flush=True)
    raw_test_w = np.load(mimic_splits / "MIMIC_SHD_test_waveforms.npy", allow_pickle=False).astype(np.float32)
    raw_test_t = np.load(mimic_manifests / "test_tabular_raw.npy", allow_pickle=False).astype(np.float32)
    raw_val_w = np.load(mimic_splits / "MIMIC_SHD_val_waveforms.npy", allow_pickle=False).astype(np.float32)
    raw_val_t = np.load(runs_dir / "manifests" / "val_tabular_raw.npy", allow_pickle=False).astype(np.float32)

    @torch.no_grad()
    def _infer(model: torch.nn.Module, w_np: np.ndarray, t_np: np.ndarray, bs: int) -> np.ndarray:
        model.eval()
        parts = []
        use_amp = device.type == "cuda"
        for s in range(0, len(w_np), bs):
            wb = torch.from_numpy(np.ascontiguousarray(w_np[s : s + bs])).to(device, non_blocking=True)
            tb = torch.from_numpy(np.ascontiguousarray(t_np[s : s + bs])).to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model((wb, tb))
                logits = out if isinstance(out, torch.Tensor) else out["logits"]
            parts.append(logits.float().sigmoid().cpu().numpy())
        return np.concatenate(parts, axis=0).astype(np.float32)

    # Group by stats_path to avoid re-normalizing the 1.8 GB waveform array unnecessarily
    by_stats: dict[Path, list[dict[str, Any]]] = {}
    for job in pending:
        by_stats.setdefault(job["stats_path"], []).append(job)

    for st_path, group in by_stats.items():
        stats = json.loads(st_path.read_text(encoding="utf-8"))
        test_w_norm = _norm_wave_inplace(raw_test_w, stats)
        need_val = any(g["check_val"] for g in group)
        val_w_norm = _norm_wave_inplace(raw_val_w, stats) if need_val else None

        for job in group:
            rdir: Path = job["run_dir"]
            cfg = json.loads((rdir / "config.json").read_text(encoding="utf-8"))
            cfg["model"]["checkpoint"] = None
            cfg["model"]["load_pretrained"] = False
            model = build_v6_model(cfg).to(device)
            ckpt = torch.load(rdir / "best_model.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model"], strict=True)
            del ckpt
            model.requires_grad_(False).eval()

            bs = int(cfg["trainer"].get("batch_size", 128))
            if job["check_val"]:
                val_t_norm = _norm_tabular_from_stats(raw_val_t, stats, job["tab_cols"])
                val_pred = _infer(model, val_w_norm, val_t_norm, bs)
                val_ref = np.load(rdir / job["val_file"])
                max_diff = float(np.max(np.abs(val_pred - val_ref)))
                mean_diff = float(np.mean(np.abs(val_pred - val_ref)))
                assert max_diff <= 5e-3 and mean_diff <= 2e-4, (
                    f"Val parity failed for {job['id']}: max_diff={max_diff:.3e}, mean_diff={mean_diff:.3e}"
                )

            test_t_norm = _norm_tabular_from_stats(raw_test_t, stats, job["tab_cols"])
            test_pred = _infer(model, test_w_norm, test_t_norm, bs)
            assert test_pred.shape == (7604, K) and np.isfinite(test_pred).all()
            job["out_path"].parent.mkdir(parents=True, exist_ok=True)
            np.save(job["out_path"], test_pred)
            del model
        del test_w_norm
        if val_w_norm is not None:
            del val_w_norm
        torch.cuda.empty_cache()

    print(f"[Phase 1BC shard {shard}] Completed {len(pending)} models in {time.monotonic()-t0:.1f}s", flush=True)


# =============================================================================
# PHASE 1D: MIMIC Gx2 & 12-LEAD VOLTAGE RESTORATION CACHED HEADS
# =============================================================================


def phase_gpu_mimic_task4(shard: int, num_shards: int) -> None:
    import torch
    from torch.utils.data import DataLoader
    from scripts.what_mechanisms.run_voltage_layernorm_head import (
        CachedSeqDataset,
        _amp_transform,
        _ema_update,
        _head_forward,
        _predict_cached,
        _seed_all,
    )
    from scripts.what_mechanisms.run_voltage_linear_bypass_head import (
        CachedHeadWithDirectAmp,
        CachedSeqTabAmpDataset,
        _predict_direct,
    )
    from shd.protocol.dataset import metrics_v6, v6_objective
    from shd.protocol.recipes import build_v6_model, get_v6_recipe
    from shd.training.trainer import TrainerConfig, _build_optimizer, _ratio_cosine_scheduler

    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")

    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    m_dir = runs_dir / "manifests"
    mimic_manifests = get_path("processed", "mimic_iv_ext_shd_manifests")
    cache_dir = runs_dir / "shared_g_cache"
    t1_mdir = runs_dir / "track1_low_data" / "manifests"
    core_dir = runs_dir / "core_fig_ade"
    feat_dir = CACHE_ROOT / "features"

    # Enumerate all strict cached-head tasks (heaviest first for balanced 4-GPU sharding)
    tasks: list[dict[str, Any]] = []
    for n in sorted(MIMIC_BUDGETS.keys(), reverse=True):
        nd = MIMIC_BUDGETS[n]
        for d in range(nd):
            for kind, tag, seed_base, mode in (
                ("layernorm", "G_echo_base", 2026, "none"),
                ("layernorm", "G_echo2_base", 3026, "none"),
                ("layernorm", "G_echo_amp12_p99p1", 2026, "p99_p1"),
                ("direct", "G_echo_amp12_direct", 2026, "p99_p1"),
            ):
                tasks.append({
                    "n": n, "d": d, "kind": kind, "tag": tag, "seed": seed_base + d, "mode": mode,
                    "out_path": CACHE_ROOT / "mimic_task4_g_amp" / f"n{n}_draw{d}" / f"{tag}_test_probs.npy",
                    "ref_val": core_dir / "task4_g_amp" / "strict" / f"n{n}_draw{d}" / tag / "heldout_val_probs.npy",
                })
            if n in SENS_BUDGETS:
                for kind, tag, mode in (
                    ("layernorm", "G_echo_amp12_logp99p1", "log_p99_p1"),
                    ("layernorm", "G_echo_amp12_rawptp", "raw_ptp_clip10mV"),
                    ("direct", "G_echo_amp12_direct_log", "log_p99_p1"),
                ):
                    tasks.append({
                        "n": n, "d": d, "kind": kind, "tag": tag, "seed": 2026 + d, "mode": mode,
                        "out_path": CACHE_ROOT / "mimic_task4_g_amp" / f"n{n}_draw{d}" / f"{tag}_test_probs.npy",
                        "ref_val": core_dir / "task4_g_amp" / "strict" / f"n{n}_draw{d}" / tag / "heldout_val_probs.npy",
                    })

    my_tasks = [t for i, t in enumerate(tasks) if i % num_shards == shard]
    pending = [t for t in my_tasks if not t["out_path"].exists()]
    if not pending:
        print(f"[Phase 1D shard {shard}] All {len(my_tasks)} cached; skipping.", flush=True)
        return

    print(f"[Phase 1D shard {shard}] Running {len(pending)}/{len(my_tasks)} cached heads on {device}...", flush=True)
    exp_idx = np.load(cache_dir / "expert_indices.npy").astype(np.int64)
    fus_idx = np.load(core_dir / "fusion_indices.npy").astype(np.int64)
    val_idx = np.load(cache_dir / "val_indices.npy").astype(np.int64)
    test_idx = np.arange(7604, dtype=np.int64)

    max_tr_row = max(int(exp_idx.max()), int(fus_idx.max()))
    exp_pos = np.full(max_tr_row + 1, -1, dtype=np.int64)
    exp_pos[exp_idx] = np.arange(len(exp_idx), dtype=np.int64)

    raw_tr_tab = np.load(m_dir / "train_tabular_raw.npy").astype(np.float32)
    tr_labels = np.load(m_dir / "train_labels.npy").astype(np.float32)
    raw_va_tab = np.load(m_dir / "val_tabular_raw.npy").astype(np.float32)
    va_labels = np.load(m_dir / "val_labels.npy").astype(np.float32)
    raw_te_tab = np.load(mimic_manifests / "test_tabular_raw.npy").astype(np.float32)
    te_labels = np.load(mimic_manifests / "test_labels.npy").astype(np.float32)

    exp_seq_mm = np.load(cache_dir / "expert_ecg_seq_bf16_u16.npy", mmap_mode="r")
    fus_seq_u16 = np.load(core_dir / "fusion_ecg_seq_bf16_u16.npy")
    val_seq_u16 = np.load(cache_dir / "val_ecg_seq_bf16_u16.npy")
    test_seq_u16 = np.load(feat_dir / "mimic_test_ecg_seq_bf16_u16.npy")

    amp_trva = np.load(core_dir / "mimic_amp12.npz")
    tr_amp_p99, va_amp_p99 = amp_trva["train_p99_p1"], amp_trva["val_p99_p1"]
    tr_amp_raw, va_amp_raw = amp_trva["train_raw_ptp_clip10mV"], amp_trva["val_raw_ptp_clip10mV"]
    amp_te = np.load(feat_dir / "mimic_test_amp12.npz")
    te_amp_p99, te_amp_raw = amp_te["test_p99_p1"], amp_te["test_raw_ptp_clip10mV"]

    use_amp = device.type == "cuda"

    for tk in pending:
        n, d, kind, tag, seed, amp_mode = tk["n"], tk["d"], tk["kind"], tk["tag"], tk["seed"], tk["mode"]
        if n == 30161:
            tr_rows = exp_idx
            ev_rows = fus_idx
            tr_seq = exp_seq_mm
            ev_seq = fus_seq_u16
            ev_tab_raw = raw_tr_tab[ev_rows]
            ev_y = tr_labels[ev_rows]
            ev_amp_src = (tr_amp_raw if amp_mode == "raw_ptp_clip10mV" else tr_amp_p99)[ev_rows]
        else:
            tr_rows = np.load(t1_mdir / f"n{n}_draw{d}_fold0_train_indices.npy").astype(np.int64)
            ev_rows = np.load(t1_mdir / f"n{n}_draw{d}_fold0_oof_indices.npy").astype(np.int64)
            tr_seq = exp_seq_mm[exp_pos[tr_rows]]
            ev_seq = exp_seq_mm[exp_pos[ev_rows]]
            ev_tab_raw = raw_tr_tab[ev_rows]
            ev_y = tr_labels[ev_rows]
            ev_amp_src = (tr_amp_raw if amp_mode == "raw_ptp_clip10mV" else tr_amp_p99)[ev_rows]

        tr_amp_src = (tr_amp_raw if amp_mode == "raw_ptp_clip10mV" else tr_amp_p99)[tr_rows]
        va_amp_src = va_amp_raw if amp_mode == "raw_ptp_clip10mV" else va_amp_p99
        te_amp_src = te_amp_raw if amp_mode == "raw_ptp_clip10mV" else te_amp_p99

        sub_tab = raw_tr_tab[tr_rows]
        med = np.nanmedian(sub_tab, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        imp_tr = np.where(np.isnan(sub_tab), med, sub_tab)
        mean = imp_tr.mean(axis=0)
        std = np.where(imp_tr.std(axis=0) > 1e-6, imp_tr.std(axis=0), 1.0)

        def _nt(x: np.ndarray) -> np.ndarray:
            return ((np.where(np.isnan(x), med, x) - mean) / std).astype(np.float32)

        nt_tr, nt_ev, nt_va, nt_te = _nt(sub_tab), _nt(ev_tab_raw), _nt(raw_va_tab), _nt(raw_te_tab)
        y_sub = tr_labels[tr_rows]
        pos = np.sum(y_sub > 0.5, axis=0)
        neg = len(y_sub) - pos
        pw = [float(min(100.0, n_neg / max(int(n_pos), 1))) for n_pos, n_neg in zip(pos, neg)]
        pw_t = torch.tensor(pw, dtype=torch.float32, device=device)

        cfg = get_v6_recipe("ECGFounder-Frozen", seed=seed)
        cfg["model"]["checkpoint"] = None
        cfg["model"]["load_pretrained"] = False
        tc = TrainerConfig.from_dict(cfg["trainer"])

        if kind == "layernorm":
            if amp_mode != "none":
                a_tr = _amp_transform(tr_amp_src, amp_mode)
                a_ev = _amp_transform(ev_amp_src, amp_mode)
                a_va = _amp_transform(va_amp_src, amp_mode)
                a_te = _amp_transform(te_amp_src, amp_mode)
                am = a_tr.mean(axis=0)
                as_ = np.where(a_tr.std(axis=0) > 1e-6, a_tr.std(axis=0), 1.0)
                nt_tr = np.concatenate([nt_tr, ((a_tr - am) / as_).astype(np.float32)], axis=1)
                nt_ev = np.concatenate([nt_ev, ((a_ev - am) / as_).astype(np.float32)], axis=1)
                nt_va = np.concatenate([nt_va, ((a_va - am) / as_).astype(np.float32)], axis=1)
                nt_te = np.concatenate([nt_te, ((a_te - am) / as_).astype(np.float32)], axis=1)

            cfg["model"]["num_tabular"] = int(nt_tr.shape[1])
            _seed_all(seed)
            model = build_v6_model(cfg)
            model.ecgfounder = None
            model = model.to(device)
            ema = copy.deepcopy(model).requires_grad_(False).eval() if cfg.get("ema_decay") else None
            optimizer = _build_optimizer(model, tc)
            scheduler = _ratio_cosine_scheduler(optimizer, tc)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            gen = torch.Generator().manual_seed(seed)
            tr_loader = DataLoader(CachedSeqDataset(tr_seq, nt_tr, y_sub, tr_rows), batch_size=int(tc.batch_size), shuffle=True, generator=gen, num_workers=0, pin_memory=True)
            ev_loader = DataLoader(CachedSeqDataset(ev_seq, nt_ev, ev_y, ev_rows), batch_size=256, shuffle=False, num_workers=0, pin_memory=True)
            va_loader = DataLoader(CachedSeqDataset(val_seq_u16, nt_va, va_labels, val_idx), batch_size=256, shuffle=False, num_workers=0, pin_memory=True)
            te_loader = DataLoader(CachedSeqDataset(test_seq_u16, nt_te, te_labels, test_idx), batch_size=256, shuffle=False, num_workers=0, pin_memory=True)

            best_score, bad_epochs, ema_steps, best_state = -math.inf, 0, 0, None
            grad_clip = float(tc.grad_clip_norm)
            for epoch in range(1, int(tc.epochs) + 1):
                model.train()
                for _, seq, yb, tb in tr_loader:
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                        logits = _head_forward(model, seq.to(device, non_blocking=True), tb.to(device, non_blocking=True))
                    loss = v6_objective(logits.float(), yb.to(device, non_blocking=True), cfg["loss_config"], pw_t)
                    scaler.scale(loss).backward()
                    if grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
                    scaler.step(optimizer)
                    scaler.update()
                    ema_steps += 1
                    if ema is not None:
                        _ema_update(ema, model, float(cfg["ema_decay"]), ema_steps)
                eval_net = ema if ema is not None else model
                _, e_y, e_p = _predict_cached(eval_net, ev_loader, device)
                score = float(metrics_v6(e_y, e_p)["balanced_score"])
                if score > best_score:
                    best_score, bad_epochs = score, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in eval_net.state_dict().items()}
                else:
                    bad_epochs += 1
                scheduler.step()
                if epoch >= int(tc.min_epochs) and bad_epochs >= int(tc.patience):
                    break

            assert best_state is not None
            model.load_state_dict(best_state, strict=True)
            model.requires_grad_(False).eval()
            _, _, va_p = _predict_cached(model, va_loader, device)
            _, _, te_p = _predict_cached(model, te_loader, device)
            del model, ema
        else:
            a_tr = _amp_transform(tr_amp_src, amp_mode)
            a_ev = _amp_transform(ev_amp_src, amp_mode)
            a_va = _amp_transform(va_amp_src, amp_mode)
            a_te = _amp_transform(te_amp_src, amp_mode)
            am = a_tr.mean(axis=0)
            as_ = np.where(a_tr.std(axis=0) > 1e-6, a_tr.std(axis=0), 1.0)
            z_tr = np.clip((a_tr - am) / as_, -10.0, 10.0).astype(np.float32)
            z_ev = np.clip((a_ev - am) / as_, -10.0, 10.0).astype(np.float32)
            z_va = np.clip((a_va - am) / as_, -10.0, 10.0).astype(np.float32)
            z_te = np.clip((a_te - am) / as_, -10.0, 10.0).astype(np.float32)

            _seed_all(seed)
            base_model = build_v6_model(cfg)
            base_model.ecgfounder = None
            net = CachedHeadWithDirectAmp(base_model, amp_dim=12, num_labels=K).to(device)
            ema = copy.deepcopy(net).requires_grad_(False).eval() if cfg.get("ema_decay") else None
            params = [p for p in net.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(params, lr=float(tc.task_lr), weight_decay=float(tc.weight_decay))
            scheduler = _ratio_cosine_scheduler(optimizer, tc)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            gen = torch.Generator().manual_seed(seed)
            tr_loader = DataLoader(CachedSeqTabAmpDataset(tr_seq, nt_tr, z_tr, y_sub, tr_rows), batch_size=int(tc.batch_size), shuffle=True, generator=gen, num_workers=0, pin_memory=True)
            ev_loader = DataLoader(CachedSeqTabAmpDataset(ev_seq, nt_ev, z_ev, ev_y, ev_rows), batch_size=256, shuffle=False, num_workers=0, pin_memory=True)
            va_loader = DataLoader(CachedSeqTabAmpDataset(val_seq_u16, nt_va, z_va, va_labels, val_idx), batch_size=256, shuffle=False, num_workers=0, pin_memory=True)
            te_loader = DataLoader(CachedSeqTabAmpDataset(test_seq_u16, nt_te, z_te, te_labels, test_idx), batch_size=256, shuffle=False, num_workers=0, pin_memory=True)

            best_score, bad_epochs, ema_steps, best_state = -math.inf, 0, 0, None
            grad_clip = float(tc.grad_clip_norm)
            for epoch in range(1, int(tc.epochs) + 1):
                net.train()
                for _, seq, yb, tb6, zamp in tr_loader:
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                        logits = net(
                            seq.to(device, non_blocking=True),
                            tb6.to(device, non_blocking=True),
                            zamp.to(device, non_blocking=True),
                        )
                    loss = v6_objective(logits.float(), yb.to(device, non_blocking=True), cfg["loss_config"], pw_t)
                    scaler.scale(loss).backward()
                    if grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(params, grad_clip, error_if_nonfinite=True)
                    scaler.step(optimizer)
                    scaler.update()
                    ema_steps += 1
                    if ema is not None:
                        _ema_update(ema, net, float(cfg["ema_decay"]), ema_steps)
                eval_net = ema if ema is not None else net
                _, e_y, e_p = _predict_direct(eval_net, ev_loader, device)
                score = float(metrics_v6(e_y, e_p)["balanced_score"])
                if score > best_score:
                    best_score, bad_epochs = score, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in eval_net.state_dict().items()}
                else:
                    bad_epochs += 1
                scheduler.step()
                if epoch >= int(tc.min_epochs) and bad_epochs >= int(tc.patience):
                    break

            assert best_state is not None
            net.load_state_dict(best_state, strict=True)
            net.requires_grad_(False).eval()
            _, _, va_p = _predict_direct(net, va_loader, device)
            _, _, te_p = _predict_direct(net, te_loader, device)
            del net, ema

        # Assert validation parity against archived heldout_val_probs.npy
        if tk["ref_val"].exists():
            ref_vp = np.load(tk["ref_val"])
            ap_new = float(metrics_v6(va_labels, va_p)["mean_auprc"])
            ap_ref = float(metrics_v6(va_labels, ref_vp)["mean_auprc"])
            dap = abs(ap_new - ap_ref)
            if dap > 1e-3:
                raise RuntimeError(f"Task4 val parity failed at n={n} d={d} {tag}: new={ap_new:.5f} vs ref={ap_ref:.5f} (|d|={dap:.5f})")

        assert te_p.shape == (7604, K) and np.isfinite(te_p).all()
        _atomic_np_save(tk["out_path"], te_p.astype(np.float32))
        del tr_loader, ev_loader, va_loader, te_loader, tr_seq, ev_seq, best_state, optimizer, scheduler, scaler
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[Phase 1D shard {shard}] Completed {len(pending)} cached heads in {time.monotonic()-t0:.1f}s", flush=True)


# =============================================================================
# PHASE 1E: ECHONEXT-MINI 5-BUDGET SCALING & Gx2 (VAL EARLY-STOPPED -> TEST ONCE)
# =============================================================================


def phase_gpu_echonext_scaling(shard: int, num_shards: int) -> None:
    import torch
    from torch.utils.data import DataLoader
    from echonext_mini_baselines.constants import LABEL_COLUMNS as EN_LABELS
    from echonext_mini_baselines.metrics import compute_metrics as en_compute_metrics, metric_summary as en_metric_summary
    from scripts.which_deployment_and_transfer.run_echonext_mini_scaling_and_lookup import (
        EchoNextCachedSeqDataset,
        EchoNextRowsDataset,
        _ema_update,
        _head_forward,
        _load_en_raw_arrays,
        _make_en_cfg,
        _resample_2500_to_5000_torch,
        _seed_all,
    )
    from shd.experiments.echonext_abcd import BoundedNpy
    from shd.experiments.echonext_budget import make_model
    from shd.protocol.dataset import v6_objective
    from shd.training.losses import extract_logits
    from shd.training.trainer import TrainerConfig, _build_optimizer, _ratio_cosine_scheduler

    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")

    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    en_data = get_path("processed", "echonext_mini")
    en_runs = get_path("checkpoints", "echonext_mini")
    t3_dir = runs_dir / "track3_echonext_gen" / "recipe_runs"
    cache_dir = runs_dir / "track3_echonext_gen" / "shared_g_cache"
    feat_dir = CACHE_ROOT / "features"

    # Heaviest budgets first so all GPU workers balance cleanly via atomic work-stealing
    draw_specs: list[tuple[int, int, int]] = []
    for n in (10000, 3000, 1000, 300, 100):
        for d, sub_seed in enumerate(BUDGET_SEEDS[n]):
            draw_specs.append((n, d, sub_seed))

    model_specs = (
        ("S", "DGRNet", 2026, False),
        ("S2", "DGRNet", 3026, False),
        ("G_echo", "FROZEN", 2026, False),
        ("G_FT", "FT", 2026, False),
        ("G_echo_cached", "FROZEN", 2026, True),
        ("G_echo2_cached", "FROZEN", 3026, True),
    )

    all_pairs: list[tuple[int, int, int, str, str, int, bool, Path, Path]] = []
    for n, d, sub_seed in draw_specs:
        for mname, mtag, seed_base, cached in model_specs:
            out_dir = CACHE_ROOT / "echonext_scaling" / f"n{n}_draw{d}" / mname
            all_pairs.append((n, d, sub_seed, mname, mtag, seed_base + d, cached, out_dir, t3_dir / f"n{n}_draw{d}" / mname / "completed.json"))

    def _pair_done(out_dir: Path) -> bool:
        return (out_dir / "test_probs_12lbl.npy").exists() and (out_dir / "test_probs_11lbl.npy").exists()

    def _all_en_done() -> bool:
        return all(_pair_done(p[7]) for p in all_pairs)

    if _all_en_done():
        print(f"[Phase 1E shard {shard}] All {len(all_pairs)} EchoNext scaling predictions cached; skipping.", flush=True)
        return

    ordered_pairs = all_pairs[shard::num_shards] + [p for i, p in enumerate(all_pairs) if i % num_shards != shard]
    unclaimed_exist = any((not _pair_done(p[7])) and (not (p[7] / ".claim.lock").exists()) for p in ordered_pairs)
    if not unclaimed_exist:
        print(f"[Phase 1E shard {shard}] No unclaimed EchoNext scaling tasks remain; waiting for sibling workers...", flush=True)
        wait_t0 = time.monotonic()
        while not _all_en_done():
            if time.monotonic() - wait_t0 > 1800:
                raise TimeoutError("Timed out waiting for concurrent EchoNext scaling workers to finish.")
            time.sleep(2.0)
        print(f"[Phase 1E shard {shard}] All {len(all_pairs)} EchoNext scaling models ready.", flush=True)
        return

    print(f"[Phase 1E shard {shard}/{num_shards}] Entering work-stealing loop across {len(all_pairs)} EchoNext scaling models on {device}...", flush=True)
    tr_meta, _, tr_y12, va_y12, tr_tab, va_tab, en_stats = _load_en_raw_arrays()
    patients = np.array(sorted(tr_meta["patient_key"].astype(str).unique()), dtype=object)
    assert len(patients) == 26218
    pt_to_pos = {p: i for i, p in enumerate(patients)}
    pt_rows: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(len(patients))]
    for pk, grp in tr_meta.groupby(tr_meta["patient_key"].astype(str), sort=False):
        pt_rows[pt_to_pos[str(pk)]] = np.sort(grp.index.to_numpy(dtype=np.int64))

    en_wmean = np.asarray(en_stats["waveform_mean"], dtype=np.float32)
    en_wstd = np.asarray(en_stats["waveform_std"], dtype=np.float32)
    med = np.asarray(en_stats["tabular_median"], dtype=np.float32)
    tmean = np.asarray(en_stats["tabular_mean"], dtype=np.float32)
    tstd = np.asarray(en_stats["tabular_std"], dtype=np.float32)

    te_y12 = np.load(en_runs / "manifests" / "test_labels.npy").astype(np.float32)
    raw_te_t = np.load(en_runs / "manifests" / "test_tabular_raw.npy").astype(np.float32)
    te_tab = ((np.where(np.isfinite(raw_te_t), raw_te_t, med) - tmean) / tstd).astype(np.float32)
    assert len(te_y12) == 5442

    b_tr = BoundedNpy(en_data / "EchoNext_train_waveforms.npy")
    va_w_norm = ((np.load(en_data / "EchoNext_val_waveforms.npy", allow_pickle=False).astype(np.float32) - en_wmean) / en_wstd).astype(np.float32)
    te_w_norm = ((np.load(en_data / "EchoNext_test_waveforms.npy", allow_pickle=False).astype(np.float32) - en_wmean) / en_wstd).astype(np.float32)
    tr_seq_mm = np.load(cache_dir / "train_ecg_seq_bf16_u16.npy", mmap_mode="r")
    va_seq_u16 = np.load(cache_dir / "val_ecg_seq_bf16_u16.npy")
    te_seq_u16 = np.load(feat_dir / "echonext_test_ecg_seq_bf16_u16.npy")

    use_amp = device.type == "cuda"

    completed_here = 0
    for n, d, sub_seed, mname, mtag, seed, cached, out_dir, ref_comp_path in ordered_pairs:
        if _pair_done(out_dir):
            continue
        lock_p = out_dir / ".claim.lock"
        if not _try_claim_lock(lock_p):
            continue
        try:
            rng = np.random.default_rng(sub_seed)
            chosen_pts = np.sort(rng.choice(len(patients), size=n, replace=False))
            train_rows = np.sort(np.concatenate([pt_rows[p] for p in chosen_pts]))

            cfg = _make_en_cfg(mtag, seed)
            if cached:
                cfg["model"]["load_pretrained"] = False
                cfg["model"]["checkpoint"] = None
            else:
                if mtag in ("FROZEN", "FT"):
                    cfg["model"]["checkpoint"] = str(get_path("checkpoints", "ecgfounder_pretrained_weights"))
            tc = TrainerConfig.from_dict(cfg["trainer"])
            _seed_all(seed)

            model = make_model(cfg)
            if cached:
                model.ecgfounder = None
            model = model.to(device)
            ema = copy.deepcopy(model).requires_grad_(False).eval() if cfg.get("ema_decay") else None
            optimizer = _build_optimizer(model, tc)
            scheduler = _ratio_cosine_scheduler(optimizer, tc)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            if cached:
                ds_tr = EchoNextCachedSeqDataset(tr_seq_mm[train_rows], tr_y12[train_rows], tr_tab[train_rows], train_rows)
                ds_va = EchoNextCachedSeqDataset(va_seq_u16, va_y12, va_tab, np.arange(len(va_y12), dtype=np.int64))
                ds_te = EchoNextCachedSeqDataset(te_seq_u16, te_y12, te_tab, np.arange(len(te_y12), dtype=np.int64))
            else:
                tr_w = ((b_tr.take(train_rows) - en_wmean) / en_wstd).astype(np.float32)
                ds_tr = EchoNextRowsDataset(tr_w, tr_y12[train_rows], tr_tab[train_rows], train_rows)
                ds_va = EchoNextRowsDataset(va_w_norm, va_y12, va_tab, np.arange(len(va_y12), dtype=np.int64))
                ds_te = EchoNextRowsDataset(te_w_norm, te_y12, te_tab, np.arange(len(te_y12), dtype=np.int64))

            gen = torch.Generator().manual_seed(seed)
            tr_loader = DataLoader(ds_tr, batch_size=int(tc.batch_size), shuffle=True, generator=gen, num_workers=0, pin_memory=True)
            va_loader = DataLoader(ds_va, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)
            te_loader = DataLoader(ds_te, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)

            @torch.no_grad()
            def _eval_loader(net: torch.nn.Module, ldr: DataLoader) -> np.ndarray:
                net.eval()
                idx_l, p_l = [], []
                for ids, x_in, _, tb in ldr:
                    x_d = x_in.to(device, non_blocking=True)
                    t_d = tb.to(device, non_blocking=True)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                        if cached:
                            logits = _head_forward(net, x_d, t_d)
                        else:
                            logits = extract_logits(net((_resample_2500_to_5000_torch(x_d), t_d)))
                    idx_l.append(ids.numpy())
                    p_l.append(logits.float().sigmoid().cpu().numpy())
                all_i = np.concatenate(idx_l, 0)
                all_p = np.concatenate(p_l, 0)
                order = np.argsort(all_i)
                return all_p[order].astype(np.float32)

            best_score, best_epoch, bad, ema_steps = -math.inf, 0, 0, 0
            best_state, best_val_p = None, None
            for epoch in range(1, int(tc.epochs) + 1):
                model.train()
                for _, x_in, yb, tb in tr_loader:
                    optimizer.zero_grad(set_to_none=True)
                    x_d = x_in.to(device, non_blocking=True)
                    y_d = yb.to(device, non_blocking=True)
                    t_d = tb.to(device, non_blocking=True)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                        if cached:
                            logits = _head_forward(model, x_d, t_d)
                        else:
                            logits = extract_logits(model((_resample_2500_to_5000_torch(x_d), t_d)))
                    loss = v6_objective(logits.float(), y_d, cfg["loss_config"])
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(tc.grad_clip_norm), error_if_nonfinite=True)
                    scaler.step(optimizer)
                    scaler.update()
                    ema_steps += 1
                    if ema is not None:
                        _ema_update(ema, model, float(cfg["ema_decay"]), ema_steps)

                eval_net = ema if ema is not None else model
                v_p = _eval_loader(eval_net, va_loader)
                vm = en_metric_summary(en_compute_metrics(va_y12, v_p, EN_LABELS), EN_LABELS)
                sc = float(vm["balanced_score"])
                if sc > best_score:
                    best_score, best_epoch, bad = sc, epoch, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in eval_net.state_dict().items()}
                    best_val_p = v_p
                else:
                    bad += 1
                scheduler.step()
                if epoch >= int(tc.min_epochs) and bad >= int(tc.patience):
                    break

            assert best_state is not None and best_val_p is not None
            vm_final = en_metric_summary(en_compute_metrics(va_y12, best_val_p, EN_LABELS), EN_LABELS)
            if ref_comp_path.exists():
                ref_d = json.loads(ref_comp_path.read_text(encoding="utf-8"))
                dap = abs(float(vm_final["mean_auprc"]) - float(ref_d["val_mean_auprc_12"]))
                if dap > 3e-3:
                    raise RuntimeError(
                        f"EchoNext val parity failed at n={n} d={d} {mname}: new={vm_final['mean_auprc']:.5f} vs ref={ref_d['val_mean_auprc_12']:.5f}"
                    )

            model.load_state_dict(best_state, strict=True)
            model.requires_grad_(False).eval()
            te_p12 = _eval_loader(model, te_loader)
            assert te_p12.shape == (5442, 12) and np.isfinite(te_p12).all()

            _atomic_np_save(out_dir / "test_probs_12lbl.npy", te_p12)
            _atomic_np_save(out_dir / "test_probs_11lbl.npy", te_p12[:, EN_TO_11_IDX].astype(np.float32))
            _atomic_write_text(
                out_dir / "completed.json",
                json.dumps({
                    "passed": True, "n": n, "draw": d, "model": mname, "seed": seed, "cached": cached,
                    "best_epoch": int(best_epoch), "val_mean_auprc_12": float(vm_final["mean_auprc"]),
                }, indent=2) + "\n",
            )
            completed_here += 1
            del model, ema, best_state, optimizer, scheduler, scaler, ds_tr, ds_va, ds_te, tr_loader, va_loader, te_loader
            if not cached:
                del tr_w
            gc.collect()
            torch.cuda.empty_cache()
        finally:
            lock_p.unlink(missing_ok=True)

    wait_t0 = time.monotonic()
    while not _all_en_done():
        if time.monotonic() - wait_t0 > 1800:
            raise TimeoutError("Timed out waiting for concurrent EchoNext scaling workers to finish.")
        time.sleep(2.0)

    print(f"[Phase 1E shard {shard}] Completed {completed_here} EchoNext scaling models (all {len(all_pairs)} ready) in {time.monotonic()-t0:.1f}s", flush=True)


# =============================================================================
# PHASE 1F: MIMIC -> ECHONEXT LOCKED TEST PREDICTIONS (TARGET-SITE RECALIBRATION)
# =============================================================================


def phase_gpu_target_recal() -> None:
    import torch
    from scripts.which_deployment_and_transfer.run_target_site_recalibration import (
        _infer_fp32,
        _preprocess_en_for_mimic,
    )
    from shd.protocol.recipes import build_v6_model

    t0 = time.monotonic()
    out_npz = CACHE_ROOT / "echonext_target_recal" / "mimic_on_echonext_test_preds.npz"
    if out_npz.exists():
        print(f"[Phase 1F] Reusing cached {out_npz}", flush=True)
        return
    lock_p = out_npz.with_name(".target_recal.claim.lock")
    if not _try_claim_lock(lock_p):
        wait_t0 = time.monotonic()
        while not out_npz.exists():
            if time.monotonic() - wait_t0 > 600:
                raise TimeoutError("Timed out waiting for concurrent Phase 1F target recalibration worker.")
            time.sleep(1.0)
        print(f"[Phase 1F] Reusing cached {out_npz}", flush=True)
        return

    try:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
        en_data = get_path("processed", "echonext_mini")
        mimic_stats = json.loads((runs_dir / "manifests" / "normalization_stats.json").read_text(encoding="utf-8"))
        author_wav_p = load_echonext_waveform_norm_params()

        en_meta_all = pd.read_csv(en_data / "echonext_metadata_100k.csv")
        en_val_meta = en_meta_all[en_meta_all["split"] == "val"].reset_index(drop=True)
        en_test_meta = en_meta_all[en_meta_all["split"] == "test"].reset_index(drop=True)
        del en_meta_all
        assert len(en_test_meta) == 5442

        en_val_w_raw = np.load(en_data / "EchoNext_val_waveforms.npy", allow_pickle=False).astype(np.float32)
        val_w_m, val_t_m = _preprocess_en_for_mimic(en_val_w_raw, en_val_meta, author_wav_p, mimic_stats)
        del en_val_w_raw

        en_test_w_raw = np.load(en_data / "EchoNext_test_waveforms.npy", allow_pickle=False).astype(np.float32)
        test_w_m, test_t_m = _preprocess_en_for_mimic(en_test_w_raw, en_test_meta, author_wav_p, mimic_stats)
        del en_test_w_raw

        ref_npz = np.load(runs_dir / "track3_echonext_gen" / "track3a_preds.npz")
        p0c = runs_dir / "p0_core"
        save_kw: dict[str, np.ndarray] = {}
        for fam in ("DGRNet", "ECGFounder-Frozen", "ECGFounder-FT"):
            for s in SEEDS:
                rdir = p0c / f"{fam}_seed{s}"
                cfg = json.loads((rdir / "config.json").read_text(encoding="utf-8"))
                cfg["model"]["checkpoint"] = None
                cfg["model"]["load_pretrained"] = False
                model = build_v6_model(cfg)
                ckpt = torch.load(rdir / "best_model.pt", map_location="cpu", weights_only=False)
                model.load_state_dict(ckpt["model"], strict=True)
                del ckpt
                if s == 2026:
                    pv = _infer_fp32(model, val_w_m, val_t_m, device)
                    max_diff = float(np.max(np.abs(pv - ref_npz[f"val_{fam}_{s}"])))
                    print(f"[Phase 1F] EchoNext val parity {fam}_seed{s}: max_diff={max_diff:.3e}", flush=True)
                    assert max_diff <= 1e-4, f"Track3A val parity failed for {fam}: {max_diff}"
                pt = _infer_fp32(model, test_w_m, test_t_m, device)
                assert pt.shape == (5442, K) and np.isfinite(pt).all()
                save_kw[f"test_{fam}_{s}"] = pt.astype(np.float32)
                del model

        out_npz.parent.mkdir(parents=True, exist_ok=True)
        tmp_npz = out_npz.with_name(f".target_recal.{os.getpid()}.tmp.npz")
        np.savez(tmp_npz, **save_kw)
        os.replace(tmp_npz, out_npz)
        print(f"[Phase 1F] Saved {out_npz} in {time.monotonic()-t0:.1f}s", flush=True)
    finally:
        lock_p.unlink(missing_ok=True)


# =============================================================================
# PHASE 2: PURE CPU STATISTICAL ANALYSIS (24 FORK WORKERS, ZERO CUDA)
# =============================================================================


def _pure_draw_t_ci(res_a: dict[str, Any], res_b: dict[str, Any], col: int, n_draws: int, is_distinct_pair_b: bool) -> tuple[float, float]:
    if is_distinct_pair_b or n_draws <= 1 or res_a["member_point"].shape[0] != n_draws or res_b["member_point"].shape[0] != n_draws:
        return float("nan"), float("nan")
    diffs = res_a["member_point"][:, col] - res_b["member_point"][:, col]
    m = float(np.mean(diffs))
    se = float(np.std(diffs, ddof=1)) / math.sqrt(n_draws)
    tc = float(student_t.ppf(0.975, n_draws - 1))
    return m - tc * se, m + tc * se


def _recal_draw_worker(task: tuple[str, int, int, np.ndarray]) -> dict[str, Any]:
    from scripts.which_deployment_and_transfer.run_target_site_recalibration import (
        _eval_array_boot,
        _fit_alpha_shrunk,
        _fit_intercept_recal,
        _fit_platt_shrunk,
    )
    from shd.experiments.echonext_budget import calibrated
    from shd.experiments.echonext_calgrid_bce import equal_patient_weights

    budget_mode, n_cal, draw_idx, orig_r = task
    ctx = _RECAL_CTX
    u_pos = ctx["union_map"][orig_r]
    y_c = ctx["y_train"][orig_r].astype(np.float64)
    pk_c = ctx["en_tr_pk"][orig_r]
    w_c = equal_patient_weights(pk_c)
    preds_cal = ctx["preds_cal"]
    preds_eval = ctx["preds_eval"]
    y_eval = ctx["y_eval"]
    pc_e = ctx["pc_e"]
    gs_params = ctx["gs_params"]
    sx2_params = ctx["sx2_params"]

    member_preds: dict[tuple[str, str], list[np.ndarray]] = {}
    for fam in ("DGRNet", "ECGFounder-Frozen", "ECGFounder-FT"):
        p_int_s, p_pl_s = [], []
        for i in range(3):
            pc_raw = preds_cal[fam][i][u_pos]
            pe_raw = preds_eval[fam][i]
            p_int_s.append(calibrated(pe_raw, _fit_intercept_recal(pc_raw, y_c, w_c)))
            p_pl_s.append(calibrated(pe_raw, _fit_platt_shrunk(pc_raw, y_c, w_c, pk_c)))
        member_preds[(fam, "Recal-Intercept")] = p_int_s
        member_preds[(fam, "Recal-Platt")] = p_pl_s

    gs_int, gs_pl, gs_pa = [], [], []
    for i in range(3):
        par = gs_params[i]
        ga_m = calibrated(preds_cal["ECGFounder-Frozen"][i][u_pos], par["A_calibration"])
        sc_m = calibrated(preds_cal["DGRNet"][i][u_pos], par["C_calibration"])
        ga_e = calibrated(preds_eval["ECGFounder-Frozen"][i], par["A_calibration"])
        sc_e = calibrated(preds_eval["DGRNet"][i], par["C_calibration"])
        al_p = np.asarray(par["alpha"], dtype=np.float64)

        ca_i, cc_i = _fit_intercept_recal(ga_m, y_c, w_c), _fit_intercept_recal(sc_m, y_c, w_c)
        gs_int.append((al_p * calibrated(ga_e, ca_i) + (1.0 - al_p) * calibrated(sc_e, cc_i)).astype(np.float32))

        ca_p, cc_p = _fit_platt_shrunk(ga_m, y_c, w_c, pk_c), _fit_platt_shrunk(sc_m, y_c, w_c, pk_c)
        ea_p, ec_p = calibrated(ga_e, ca_p), calibrated(sc_e, cc_p)
        gs_pl.append((al_p * ea_p + (1.0 - al_p) * ec_p).astype(np.float32))

        al_n = _fit_alpha_shrunk(y_c, calibrated(ga_m, ca_p), calibrated(sc_m, cc_p), w_c, al_p, pk_c)
        gs_pa.append((al_n * ea_p + (1.0 - al_n) * ec_p).astype(np.float32))

    member_preds[("GS_ECG", "Recal-Intercept")] = gs_int
    member_preds[("GS_ECG", "Recal-Platt")] = gs_pl
    member_preds[("GS_ECG", "Recal-Platt+Alpha")] = gs_pa

    x2_int, x2_pl = [], []
    for k, (ia, ib) in enumerate(DGR_PAIRS):
        par = sx2_params[k]
        pa_m = calibrated(preds_cal["DGRNet"][ia][u_pos], par["A_calibration"])
        pb_m = calibrated(preds_cal["DGRNet"][ib][u_pos], par["C_calibration"])
        pa_e = calibrated(preds_eval["DGRNet"][ia], par["A_calibration"])
        pb_e = calibrated(preds_eval["DGRNet"][ib], par["C_calibration"])
        al_p = np.asarray(par["alpha"], dtype=np.float64)
        x2_int.append((al_p * calibrated(pa_e, _fit_intercept_recal(pa_m, y_c, w_c)) + (1.0 - al_p) * calibrated(pb_e, _fit_intercept_recal(pb_m, y_c, w_c))).astype(np.float32))
        x2_pl.append((al_p * calibrated(pa_e, _fit_platt_shrunk(pa_m, y_c, w_c, pk_c)) + (1.0 - al_p) * calibrated(pb_e, _fit_platt_shrunk(pb_m, y_c, w_c, pk_c))).astype(np.float32))
    member_preds[("DGRNet_x2", "Recal-Intercept")] = x2_int
    member_preds[("DGRNet_x2", "Recal-Platt")] = x2_pl

    per_seed_eval = {}
    ens3_probs = {}
    for key, plist in member_preds.items():
        pts, bts, cals = [], [], []
        for p in plist:
            pt, bt, cd = _eval_array_boot(y_eval, p, pc_e)
            pts.append(pt)
            bts.append(bt)
            cals.append(cd)
        per_seed_eval[key] = (np.stack(pts, 0), np.stack(bts, 0), cals)
        ens3_probs[key] = np.mean(plist, axis=0).astype(np.float32)

    return {"budget_mode": budget_mode, "n_cal": n_cal, "draw_idx": draw_idx, "per_seed_eval": per_seed_eval, "ens3_probs": ens3_probs}


def phase_cpu_analyze(out_dir: Path, tag_name: str) -> dict[str, Any]:
    # Pure CPU imports only (never initialize CUDA before fork!)
    import scripts.what_mechanisms.analyze_concept_matrix_11x7 as cm11x7
    import scripts.what_mechanisms.analyze_excess_deviance_and_holm as edh
    import scripts.what_mechanisms.analyze_voltage_and_overlap as av
    edh.N_WORKERS = N_CPU_WORKERS
    if hasattr(av, "N_WORKERS"):
        av.N_WORKERS = N_CPU_WORKERS
    if hasattr(cm11x7, "N_WORKERS"):
        cm11x7.N_WORKERS = N_CPU_WORKERS
    from scripts.what_mechanisms.analyze_excess_deviance_and_holm import (
        _boot_p_two_sided,
        _holm_adjust,
        _run_boot_cache,
        run_logor_vs_sprime,
    )
    from scripts.what_mechanisms.analyze_voltage_and_overlap import (
        _dual_ci_contrast,
        _interpolate_crossover,
        compute_task4_voltage_gap_closure,
        run_panel_e,
    )
    from scripts.which_deployment_and_transfer.run_target_site_recalibration import _ece_binary
    from shd.experiments.echonext_budget import apply_fusion, calibrate, calibrated
    from shd.experiments.echonext_calgrid_bce import equal_patient_weights, grid_alpha
    from shd.experiments.reviewer_multiseed import dependent_pair_metrics, mixed_seed_metrics
    from shd.protocol.metrics_and_bootstrap import (
        DISTINCT_PAIRS,
        calibration_metrics,
        eval_member_bootstrap,
        generate_patient_seed_draws,
        paired_contrast,
        summarize_ci,
    )

    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    mimic_manifests = get_path("processed", "mimic_iv_ext_shd_manifests")
    en_data = get_path("processed", "echonext_mini")
    en_runs = get_path("checkpoints", "echonext_mini")

    # -------------------------------------------------------------------------
    # Load ground-truth test labels
    # -------------------------------------------------------------------------
    mimic_y = np.load(mimic_manifests / "test_labels.npy", allow_pickle=False).astype(np.float32)
    assert mimic_y.shape == (7604, K), mimic_y.shape

    en_meta_all = pd.read_csv(en_data / "echonext_metadata_100k.csv")
    en_train_meta = en_meta_all[en_meta_all["split"] == "train"].reset_index(drop=True)
    en_test_meta = en_meta_all[en_meta_all["split"] == "test"].reset_index(drop=True)
    del en_meta_all
    en_y11 = harmonized_labels_from_echonext_metadata(en_test_meta).astype(np.float32)
    en_y12 = np.load(en_runs / "manifests" / "test_labels.npy", allow_pickle=False).astype(np.float32)
    assert en_y11.shape == (5442, 11) and en_y12.shape == (5442, 12)

    # -------------------------------------------------------------------------
    # Load MIMIC strict test predictions (6 budgets + cached Gx2 + voltage heads)
    # -------------------------------------------------------------------------
    mimic_preds: dict[int, dict[str, list[np.ndarray]]] = {}
    task4_preds: dict[tuple[int, str], list[np.ndarray]] = {}
    for n, nd in MIMIC_BUDGETS.items():
        bm: dict[str, list[np.ndarray]] = {
            m: [] for m in (
                "S", "S2", "G_echo", "G_FT",
                "S_x2_raw_equal", "S_x2_logit_equal",
                "GS_raw_equal", "GS_logit_equal",
                "G_echo_cached_base", "G_echo2_cached_base",
                "G_echo_x2_raw_equal", "G_echo_x2_logit_equal",
                "GS_cached_logit_equal", "GS_cached_raw_equal",
                "G_echo_amp12", "G_echo_amp12_direct",
            )
        }
        for d in range(nd):
            sdir = CACHE_ROOT / "mimic_strict" / f"n{n}_draw{d}"
            t4dir = CACHE_ROOT / "mimic_task4_g_amp" / f"n{n}_draw{d}"
            ps = np.load(sdir / "S_test_probs.npy").astype(np.float32)
            ps2 = np.load(sdir / "S2_test_probs.npy").astype(np.float32)
            pg = np.load(sdir / "G_echo_test_probs.npy").astype(np.float32)
            pft = np.load(sdir / "G_FT_test_probs.npy").astype(np.float32)
            pg_cb = np.load(t4dir / "G_echo_base_test_probs.npy").astype(np.float32)
            pg_cb2 = np.load(t4dir / "G_echo2_base_test_probs.npy").astype(np.float32)
            pg_amp = np.load(t4dir / "G_echo_amp12_p99p1_test_probs.npy").astype(np.float32)
            pg_dir = np.load(t4dir / "G_echo_amp12_direct_test_probs.npy").astype(np.float32)

            bm["S"].append(ps)
            bm["S2"].append(ps2)
            bm["G_echo"].append(pg)
            bm["G_FT"].append(pft)
            bm["S_x2_raw_equal"].append((0.5 * ps + 0.5 * ps2).astype(np.float32))
            bm["S_x2_logit_equal"].append(_logit_equal_fusion(ps, ps2))
            bm["GS_raw_equal"].append((0.5 * pg + 0.5 * ps).astype(np.float32))
            bm["GS_logit_equal"].append(_logit_equal_fusion(pg, ps))
            bm["G_echo_cached_base"].append(pg_cb)
            bm["G_echo2_cached_base"].append(pg_cb2)
            bm["G_echo_x2_raw_equal"].append((0.5 * pg_cb + 0.5 * pg_cb2).astype(np.float32))
            bm["G_echo_x2_logit_equal"].append(_logit_equal_fusion(pg_cb, pg_cb2))
            bm["GS_cached_logit_equal"].append(_logit_equal_fusion(pg_cb, ps))
            bm["GS_cached_raw_equal"].append((0.5 * pg_cb + 0.5 * ps).astype(np.float32))
            bm["G_echo_amp12"].append(pg_amp)
            bm["G_echo_amp12_direct"].append(pg_dir)

            task4_preds.setdefault((n, "G_echo_base"), []).append(pg_cb)
            task4_preds.setdefault((n, "G_echo_amp12_p99p1"), []).append(pg_amp)
            task4_preds.setdefault((n, "G_echo_amp12_direct"), []).append(pg_dir)
            if n in SENS_BUDGETS:
                for st in ("G_echo_amp12_logp99p1", "G_echo_amp12_rawptp", "G_echo_amp12_direct_log"):
                    task4_preds.setdefault((n, st), []).append(np.load(t4dir / f"{st}_test_probs.npy").astype(np.float32))
        if n == 30161:
            bm["S_x2_distinct_raw"] = [(0.5 * bm["S"][a] + 0.5 * bm["S"][b]).astype(np.float32) for a, b in DGR_PAIRS]
            bm["S_x2_distinct_logit"] = [_logit_equal_fusion(bm["S"][a], bm["S"][b]) for a, b in DGR_PAIRS]
        mimic_preds[n] = bm

    # -------------------------------------------------------------------------
    # Load EchoNext test predictions (11 shared & 12 native)
    # -------------------------------------------------------------------------
    def _load_en_test_preds(native12: bool) -> dict[int, dict[str, list[np.ndarray]]]:
        fname = "test_probs_12lbl.npy" if native12 else "test_probs_11lbl.npy"
        sl = slice(None) if native12 else EN_TO_11_IDX
        preds: dict[int, dict[str, list[np.ndarray]]] = {}
        for n, nd in EN_BUDGETS.items():
            bm: dict[str, list[np.ndarray]] = {
                m: [] for m in (
                    "S", "S2", "G_echo", "G_FT",
                    "G_echo_cached_base", "G_echo2_cached_base",
                    "S_x2_raw_equal", "S_x2_logit_equal",
                    "G_echo_x2_raw_equal", "G_echo_x2_logit_equal",
                    "GS_raw_equal", "GS_logit_equal",
                    "GS_cached_raw_equal", "GS_cached_logit_equal",
                )
            }
            for d in range(nd):
                if n < 26218:
                    dd = CACHE_ROOT / "echonext_scaling" / f"n{n}_draw{d}"
                    ps = np.load(dd / "S" / fname).astype(np.float32)
                    ps2 = np.load(dd / "S2" / fname).astype(np.float32)
                    pg = np.load(dd / "G_echo" / fname).astype(np.float32)
                    pft = np.load(dd / "G_FT" / fname).astype(np.float32)
                    pg_cb = np.load(dd / "G_echo_cached" / fname).astype(np.float32)
                    pg_cb2 = np.load(dd / "G_echo2_cached" / fname).astype(np.float32)
                else:
                    s_seed = SEEDS[d]
                    s2_seed = SEEDS[(d + 1) % 3]
                    ps = np.load(en_runs / f"evaluation/DGRNet/seed{s_seed}/test_probs.npy")[:, sl].astype(np.float32)
                    ps2 = np.load(en_runs / f"evaluation/DGRNet/seed{s2_seed}/test_probs.npy")[:, sl].astype(np.float32)
                    pg = np.load(en_runs / f"evaluation/Frozen/seed{s_seed}/test_probs.npy")[:, sl].astype(np.float32)
                    pg2 = np.load(en_runs / f"evaluation/Frozen/seed{s2_seed}/test_probs.npy")[:, sl].astype(np.float32)
                    pft = np.load(en_runs / f"evaluation/FT/seed{s_seed}/test_probs.npy")[:, sl].astype(np.float32)
                    pg_cb, pg_cb2 = pg, pg2
                bm["S"].append(ps)
                bm["S2"].append(ps2)
                bm["G_echo"].append(pg)
                bm["G_FT"].append(pft)
                bm["G_echo_cached_base"].append(pg_cb)
                bm["G_echo2_cached_base"].append(pg_cb2)
                bm["S_x2_raw_equal"].append((0.5 * ps + 0.5 * ps2).astype(np.float32))
                bm["S_x2_logit_equal"].append(_logit_equal_fusion(ps, ps2))
                bm["G_echo_x2_raw_equal"].append((0.5 * pg_cb + 0.5 * pg_cb2).astype(np.float32))
                bm["G_echo_x2_logit_equal"].append(_logit_equal_fusion(pg_cb, pg_cb2))
                bm["GS_raw_equal"].append((0.5 * pg + 0.5 * ps).astype(np.float32))
                bm["GS_logit_equal"].append(_logit_equal_fusion(pg, ps))
                bm["GS_cached_raw_equal"].append((0.5 * pg_cb + 0.5 * ps).astype(np.float32))
                bm["GS_cached_logit_equal"].append(_logit_equal_fusion(pg_cb, ps))
            if n == 26218:
                bm["S_x2_distinct_raw"] = [(0.5 * bm["S"][a] + 0.5 * bm["S"][b]).astype(np.float32) for a, b in DGR_PAIRS]
                bm["S_x2_distinct_logit"] = [_logit_equal_fusion(bm["S"][a], bm["S"][b]) for a, b in DGR_PAIRS]
                bm["G_echo_x2_distinct_logit"] = [_logit_equal_fusion(bm["G_echo"][a], bm["G_echo"][b]) for a, b in DGR_PAIRS]
            preds[n] = bm
        return preds

    en_preds11 = _load_en_test_preds(native12=False)
    en_preds12 = _load_en_test_preds(native12=True)

    # =========================================================================
    # BLOCK 1: WHEN — 6-Budget Scaling Curves, Same-Family Contrasts, Crossovers (B=4000)
    # =========================================================================
    print("[CPU Phase] Block 1: When scaling curves, same-family contrasts & crossovers (B=4000)...", flush=True)
    n_boot = 4000
    methods_eval = (
        "S", "G_echo", "G_FT",
        "S_x2_raw_equal", "S_x2_logit_equal",
        "G_echo_x2_raw_equal", "G_echo_x2_logit_equal",
        "GS_raw_equal", "GS_logit_equal",
        "GS_cached_raw_equal", "GS_cached_logit_equal",
        "S_x2_distinct_raw", "S_x2_distinct_logit", "G_echo_x2_distinct_logit",
    )
    bc_cache_path = CACHE_ROOT / "cpu_block1_boot_cache.pkl"
    if bc_cache_path.exists():
        print(f"[CPU Phase] Reusing cached Block 1 bootstrap results from {bc_cache_path}", flush=True)
        with bc_cache_path.open("rb") as fh:
            mimic_bc, en11_bc, en12_bc = pickle.load(fh)
    else:
        mimic_bc = _run_boot_cache(mimic_y, mimic_preds, MIMIC_BUDGETS, methods_eval, n_boot, 30161)
        en11_bc = _run_boot_cache(en_y11, en_preds11, EN_BUDGETS, methods_eval, n_boot, 26218)
        en12_bc = _run_boot_cache(en_y12, en_preds12, EN_BUDGETS, methods_eval, n_boot, 26218)
        tmp_pkl = bc_cache_path.with_name(f".{bc_cache_path.name}.{os.getpid()}.tmp")
        with tmp_pkl.open("wb") as fh:
            pickle.dump((mimic_bc, en11_bc, en12_bc), fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_pkl, bc_cache_path)

    # 1a. MIMIC scaling curves & contrasts
    mimic_curve_rows, mimic_contrast_rows = [], []
    for n, nd in MIMIC_BUDGETS.items():
        for m in [k for k in methods_eval if (n, k) in mimic_bc]:
            res = mimic_bc[(n, m)]
            ci_ap = summarize_ci(res["boot_combined"][:, 2 * K + 1])
            ci_au = summarize_ci(res["boot_combined"][:, 2 * K])
            ci_shd = summarize_ci(res["boot_combined"][:, 2 * K - 1])
            mimic_curve_rows.append({
                "split": "test", "protocol": "strict", "n_patients": n, "n_draws": nd, "method": m,
                "macro_auprc": float(res["point_mean"][2 * K + 1]),
                "macro_auprc_draw_sd": float(res["point_sd"][2 * K + 1]),
                "macro_auprc_lo": ci_ap["ci95_low"], "macro_auprc_hi": ci_ap["ci95_high"],
                "macro_auroc": float(res["point_mean"][2 * K]),
                "macro_auroc_lo": ci_au["ci95_low"], "macro_auroc_hi": ci_au["ci95_high"],
                "shd_auprc": float(res["point_mean"][2 * K - 1]),
                "shd_auprc_lo": ci_shd["ci95_low"], "shd_auprc_hi": ci_shd["ci95_high"],
                **{f"{lab}_auprc": float(res["point_mean"][K + j]) for j, lab in enumerate(SHORT_LABELS)},
            })

        c_specs = [
            ("GS_logit_equal", "S_x2_raw_equal", False),
            ("GS_logit_equal", "S_x2_logit_equal", False),
            ("GS_cached_logit_equal", "G_echo_x2_logit_equal", False),
            ("GS_logit_equal", "G_echo_x2_logit_equal", False),
            ("GS_logit_equal", "G_echo", False),
            ("GS_logit_equal", "G_FT", False),
            ("GS_logit_equal", "S", False),
            ("S", "G_echo", False),
            ("S", "G_FT", False),
        ]
        if n == 30161:
            c_specs.append(("GS_logit_equal", "S_x2_distinct_logit", True))
        for ma, mb, is_dp in c_specs:
            st_ap = _dual_ci_contrast(mimic_bc[(n, ma)], mimic_bc[(n, mb)], 2 * K + 1, nd, is_distinct_pair_b=is_dp)
            st_au = _dual_ci_contrast(mimic_bc[(n, ma)], mimic_bc[(n, mb)], 2 * K, nd, is_distinct_pair_b=is_dp)
            st_shd = _dual_ci_contrast(mimic_bc[(n, ma)], mimic_bc[(n, mb)], 2 * K - 1, nd, is_distinct_pair_b=is_dp)
            pd_lo, pd_hi = _pure_draw_t_ci(mimic_bc[(n, ma)], mimic_bc[(n, mb)], 2 * K + 1, nd, is_dp)
            mimic_contrast_rows.append({
                "split": "test", "protocol": "strict", "n_patients": n, "n_draws": nd,
                "contrast": f"{ma}_minus_{mb}", "method_a": ma, "method_b": mb,
                "macro_auprc_a": float(mimic_bc[(n, ma)]["point_mean"][2 * K + 1]),
                "macro_auprc_b": float(mimic_bc[(n, mb)]["point_mean"][2 * K + 1]),
                **{f"macro_auprc_{k}": v for k, v in st_ap.items()},
                "macro_auprc_pure_draw_t_lo": pd_lo,
                "macro_auprc_pure_draw_t_hi": pd_hi,
                "macro_auroc_delta": st_au["point_delta"],
                "macro_auroc_boot_lo": st_au["boot_ci95_lo"], "macro_auroc_boot_hi": st_au["boot_ci95_hi"],
                "shd_auprc_delta": st_shd["point_delta"],
                "shd_auprc_boot_lo": st_shd["boot_ci95_lo"], "shd_auprc_boot_hi": st_shd["boot_ci95_hi"],
            })

    df_mimic_curves = pd.DataFrame(mimic_curve_rows)
    df_mimic_contrasts = pd.DataFrame(mimic_contrast_rows)
    df_mimic_curves.to_csv(out_dir / "mimic_iv_ext_shd_test_scaling_curves.csv", index=False)
    df_mimic_contrasts.to_csv(out_dir / "mimic_iv_ext_shd_test_same_family_contrasts.csv", index=False)

    # 1b. EchoNext scaling curves & contrasts (11 shared & 12 native)
    en11_curve_rows, en12_curve_rows, en_contrast_rows = [], [], []
    for tag, bc, k_dim, short_labs, target_rows in (
        ("EchoNext_11shared", en11_bc, 11, SHORT_LABELS, en11_curve_rows),
        ("EchoNext_12native", en12_bc, 12, EN_SHORT_12, en12_curve_rows),
    ):
        for n, nd in EN_BUDGETS.items():
            for m in [k for k in methods_eval if (n, k) in bc]:
                res = bc[(n, m)]
                ci_ap = summarize_ci(res["boot_combined"][:, 2 * k_dim + 1])
                ci_au = summarize_ci(res["boot_combined"][:, 2 * k_dim])
                ci_shd = summarize_ci(res["boot_combined"][:, 2 * k_dim - 1])
                target_rows.append({
                    "split": "test", "label_set": tag, "n_patients": n, "n_draws": nd, "method": m,
                    "macro_auprc": float(res["point_mean"][2 * k_dim + 1]),
                    "macro_auprc_draw_sd": float(res["point_sd"][2 * k_dim + 1]),
                    "macro_auprc_lo": ci_ap["ci95_low"], "macro_auprc_hi": ci_ap["ci95_high"],
                    "macro_auroc": float(res["point_mean"][2 * k_dim]),
                    "macro_auroc_lo": ci_au["ci95_low"], "macro_auroc_hi": ci_au["ci95_high"],
                    "shd_auprc": float(res["point_mean"][2 * k_dim - 1]),
                    "shd_auprc_lo": ci_shd["ci95_low"], "shd_auprc_hi": ci_shd["ci95_high"],
                    **{f"{lab}_auprc": float(res["point_mean"][k_dim + j]) for j, lab in enumerate(short_labs)},
                })

            pairs = [
                ("GS_logit_equal_minus_S_x2_raw_equal", "GS_logit_equal", "S_x2_raw_equal", False),
                ("GS_logit_equal_minus_S_x2_logit_equal", "GS_logit_equal", "S_x2_logit_equal", False),
                ("GS_cached_logit_equal_minus_G_echo_x2_logit_equal", "GS_cached_logit_equal", "G_echo_x2_logit_equal", False),
                ("GS_logit_equal_minus_G_echo_x2_logit_equal", "GS_logit_equal", "G_echo_x2_logit_equal", False),
                ("GS_logit_equal_minus_G_FT", "GS_logit_equal", "G_FT", False),
                ("GS_logit_equal_minus_S", "GS_logit_equal", "S", False),
                ("S_minus_G_echo", "S", "G_echo", False),
                ("S_minus_G_FT", "S", "G_FT", False),
            ]
            if n == 26218:
                pairs.append(("GS_logit_equal_minus_S_x2_distinct_logit", "GS_logit_equal", "S_x2_distinct_logit", True))
                pairs.append(("GS_logit_equal_minus_G_echo_x2_distinct_logit", "GS_logit_equal", "G_echo_x2_distinct_logit", True))
            for cname, ma, mb, is_dp in pairs:
                ra, rb = bc[(n, ma)], bc[(n, mb)]
                st_ap = _dual_ci_contrast(ra, rb, 2 * k_dim + 1, nd, is_distinct_pair_b=is_dp)
                st_au = _dual_ci_contrast(ra, rb, 2 * k_dim, nd, is_distinct_pair_b=is_dp)
                st_shd = _dual_ci_contrast(ra, rb, 2 * k_dim - 1, nd, is_distinct_pair_b=is_dp)
                pd_lo, pd_hi = _pure_draw_t_ci(ra, rb, 2 * k_dim + 1, nd, is_dp)
                en_contrast_rows.append({
                    "split": "test", "label_set": tag, "n_patients": n, "n_draws": nd,
                    "contrast": cname, "method_a": ma, "method_b": mb,
                    "macro_auprc_a": float(ra["point_mean"][2 * k_dim + 1]),
                    "macro_auprc_b": float(rb["point_mean"][2 * k_dim + 1]),
                    **{f"macro_auprc_{k}": v for k, v in st_ap.items()},
                    "macro_auprc_pure_draw_t_lo": pd_lo,
                    "macro_auprc_pure_draw_t_hi": pd_hi,
                    "macro_auroc_delta": st_au["point_delta"],
                    "macro_auroc_boot_lo": st_au["boot_ci95_lo"], "macro_auroc_boot_hi": st_au["boot_ci95_hi"],
                    "shd_auprc_delta": st_shd["point_delta"],
                    "shd_auprc_boot_lo": st_shd["boot_ci95_lo"], "shd_auprc_boot_hi": st_shd["boot_ci95_hi"],
                })

    pd.DataFrame(en11_curve_rows).to_csv(out_dir / "echonext_mini_test_shared11_scaling_curves.csv", index=False)
    pd.DataFrame(en12_curve_rows).to_csv(out_dir / "echonext_mini_test_native12_scaling_curves.csv", index=False)
    df_en_contrasts = pd.DataFrame(en_contrast_rows)
    df_en_contrasts.to_csv(out_dir / "echonext_mini_test_same_family_contrasts.csv", index=False)

    # 1c. Per-finding & macro crossovers n* (MIMIC & EchoNext)
    ns_m = np.array(sorted(MIMIC_BUDGETS.keys()), dtype=np.float64)
    mimic_cross_rows = []
    for ref_m in ("G_echo", "G_FT"):
        for col_idx, lab in [(K + j, lab) for j, lab in enumerate(SHORT_LABELS)] + [(2 * K + 1, "Macro_11")]:
            pt_diffs = np.array([mimic_bc[(int(nv), "S")]["point_mean"][col_idx] - mimic_bc[(int(nv), ref_m)]["point_mean"][col_idx] for nv in ns_m])
            pt_nstar = _interpolate_crossover(ns_m, pt_diffs)
            boot_nstars = np.array([
                _interpolate_crossover(ns_m, np.array([mimic_bc[(int(nv), "S")]["boot_combined"][b, col_idx] - mimic_bc[(int(nv), ref_m)]["boot_combined"][b, col_idx] for nv in ns_m]))
                for b in range(n_boot)
            ], dtype=np.float64)
            enc = np.where(np.isinf(boot_nstars), 1e9, boot_nstars)
            q025, q50, q975 = np.percentile(enc, [2.5, 50.0, 97.5])
            mimic_cross_rows.append({
                "split": "test", "protocol": "strict", "reference": ref_m, "label": lab,
                "n_star_point": None if math.isinf(pt_nstar) else float(pt_nstar),
                "n_star_point_censored": ">30161" if math.isinf(pt_nstar) else ("<=100" if pt_nstar <= 100.0 else f"{pt_nstar:.0f}"),
                "n_star_boot_med": None if q50 >= 1e8 else float(q50),
                "n_star_ci95_lo": None if q025 >= 1e8 else float(q025),
                "n_star_ci95_hi": None if q975 >= 1e8 else float(q975),
                "pct_boot_gt_30161": float(np.mean(np.isinf(boot_nstars))),
                "pct_boot_le_100": float(np.mean(boot_nstars <= 100.0)),
                **{f"S_minus_{ref_m}_n{int(nv)}": float(pt_diffs[idx]) for idx, nv in enumerate(ns_m)},
            })
    df_mimic_cross = pd.DataFrame(mimic_cross_rows)
    df_mimic_cross.to_csv(out_dir / "mimic_iv_ext_shd_test_per_finding_crossovers.csv", index=False)

    ns_e = np.array(sorted(EN_BUDGETS.keys()), dtype=np.float64)
    mimic_map = {(r["reference"], r["label"]): r for _, r in df_mimic_cross.iterrows()}
    en_cross_rows = []
    for ref_m in ("G_echo", "G_FT"):
        specs_11 = [(11 + j, lab, en11_bc) for j, lab in enumerate(SHORT_LABELS)] + [(23, "Macro_11", en11_bc)]
        specs_12 = [(21, "PASP", en12_bc), (25, "Macro_12", en12_bc)]
        for col_idx, lab, bc in specs_11 + specs_12:
            pt_diffs = np.array([bc[(int(nv), "S")]["point_mean"][col_idx] - bc[(int(nv), ref_m)]["point_mean"][col_idx] for nv in ns_e])
            pt_nstar = _interpolate_crossover(ns_e, pt_diffs)
            boot_nstars = np.array([
                _interpolate_crossover(ns_e, np.array([bc[(int(nv), "S")]["boot_combined"][b, col_idx] - bc[(int(nv), ref_m)]["boot_combined"][b, col_idx] for nv in ns_e]))
                for b in range(n_boot)
            ], dtype=np.float64)
            enc = np.where(np.isinf(boot_nstars), 1e9, boot_nstars)
            q025, q50, q975 = np.percentile(enc, [2.5, 50.0, 97.5])
            m_row = mimic_map.get((ref_m, lab))
            en_cross_rows.append({
                "split": "test", "reference": ref_m, "label": lab,
                "en_n_star_point": None if math.isinf(pt_nstar) else float(pt_nstar),
                "en_n_star_censored": ">26218" if math.isinf(pt_nstar) else ("<=100" if pt_nstar <= 100.0 else f"{pt_nstar:.0f}"),
                "en_n_star_boot_med": None if q50 >= 1e8 else float(q50),
                "en_n_star_ci95_lo": None if q025 >= 1e8 else float(q025),
                "en_n_star_ci95_hi": None if q975 >= 1e8 else float(q975),
                "en_pct_boot_gt_26218": float(np.mean(np.isinf(boot_nstars))),
                "en_pct_boot_le_100": float(np.mean(boot_nstars <= 100.0)),
                "mimic_n_star_point": None if m_row is None or pd.isna(m_row["n_star_point"]) else float(m_row["n_star_point"]),
                "mimic_n_star_censored": None if m_row is None else str(m_row["n_star_point_censored"]),
                "mimic_n_star_ci95_lo": None if m_row is None or pd.isna(m_row["n_star_ci95_lo"]) else float(m_row["n_star_ci95_lo"]),
                "mimic_n_star_ci95_hi": None if m_row is None or pd.isna(m_row["n_star_ci95_hi"]) else float(m_row["n_star_ci95_hi"]),
                **{f"en_S_minus_{ref_m}_n{int(nv)}": float(pt_diffs[idx]) for idx, nv in enumerate(ns_e)},
            })
    df_en_cross = pd.DataFrame(en_cross_rows)
    df_en_cross.to_csv(out_dir / "echonext_mini_test_per_finding_crossovers.csv", index=False)

    corr_summary: dict[str, Any] = {}
    for ref_m in ("G_echo", "G_FT"):
        sub11 = df_en_cross[(df_en_cross["reference"] == ref_m) & (df_en_cross["label"].isin(SHORT_LABELS))].copy()
        sub10 = sub11[sub11["label"] != "SHD"].copy()
        for subset_name, sub in (("10_findings", sub10), ("11_outputs", sub11)):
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
                "n_total": int(len(sub)), "n_both_finite": int(both_fin.sum()),
                "spearman_rho_censored": float(rho_all), "spearman_p_censored": float(p_all),
                "spearman_rho_finite": float(rho_fin), "spearman_p_finite": float(p_fin),
            }

    # =========================================================================
    # BLOCK 2: WHAT — Waveform-Only Covariate Removal on MIMIC Locked Test (B=1000)
    # =========================================================================
    print("[CPU Phase] Block 2: MIMIC waveform-only covariate removal on locked test...", flush=True)
    m_dir = runs_dir / "manifests"
    tr_map = pd.read_csv(m_dir / "train_row_map.csv", usecols=["row_index_in_split", "patient_key"], dtype={"patient_key": str})
    fus_idx = np.load(m_dir / "fusion_indices.npy").astype(np.int64)
    y_fus = np.load(m_dir / "train_labels.npy")[fus_idx]
    w_fus = equal_patient_weights(tr_map["patient_key"].to_numpy()[fus_idx])

    wf_branches: dict[str, list[np.ndarray]] = {}
    wf_fus_cal: dict[tuple[str, int], dict[str, Any]] = {}
    for bname, rel_base in (
        ("S", runs_dir / "p0_core" / "DGRNet_seed{s}"),
        ("G", runs_dir / "p0_core" / "ECGFounder-Frozen_seed{s}"),
        ("S-nodemo", runs_dir / "knowledge_step2" / "S-nodemo_seed{s}"),
        ("S-wave", runs_dir / "knowledge_step2" / "S-wave_seed{s}"),
        ("G-nodemo", runs_dir / "knowledge_step2" / "G-nodemo_seed{s}"),
        ("G-wave", runs_dir / "knowledge_step2" / "G-wave_seed{s}"),
    ):
        wf_branches[bname] = []
        for s in SEEDS:
            rdir = Path(str(rel_base).format(s=s))
            p_fit = np.load(rdir / "fusion_probs.npy")
            coef, _ = calibrate(p_fit, y_fus, w_fus)
            if bname in ("S", "G"):
                p_te = np.load(rdir / "test_probs.npy").astype(np.float32)
            else:
                p_te = np.load(CACHE_ROOT / "mimic_waveform_only" / f"{bname}_seed{s}_test_probs.npy").astype(np.float32)
            wf_branches[bname].append(p_te)
            wf_fus_cal[(bname, s)] = {"test": p_te, "cal_fus": calibrated(p_fit, coef), "coef": coef.tolist()}

    def _fit_apply_test_pair(key_a: tuple[str, int], key_c: tuple[str, int]) -> np.ndarray:
        a, c = wf_fus_cal[key_a], wf_fus_cal[key_c]
        alpha, _ = grid_alpha(y_fus, a["cal_fus"], c["cal_fus"], w_fus, penalty=0.01)
        params = {"kind": "probability", "calibration": True, "alpha": alpha.tolist(), "A_calibration": a["coef"], "C_calibration": c["coef"]}
        return apply_fusion(a["test"], c["test"], params).astype(np.float32)

    wf_fusions = {
        "GS_full": [_fit_apply_test_pair(("G", s), ("S", s)) for s in SEEDS],
        "S_x2": [_fit_apply_test_pair(("S", sa), ("S", sb)) for sa, sb in DGR_SEED_PAIRS],
        "S-nodemo_x2": [_fit_apply_test_pair(("S-nodemo", sa), ("S-nodemo", sb)) for sa, sb in DGR_SEED_PAIRS],
        "S-wave_x2": [_fit_apply_test_pair(("S-wave", sa), ("S-wave", sb)) for sa, sb in DGR_SEED_PAIRS],
        "GS-matched-nodemo": [_fit_apply_test_pair(("G-nodemo", s), ("S-nodemo", s)) for s in SEEDS],
        "GS-matched-wave": [_fit_apply_test_pair(("G-wave", s), ("S-wave", s)) for s in SEEDS],
    }
    pc_wf, sc_wf = generate_patient_seed_draws(len(mimic_y), n_boot=1000, n_seeds=3, seed=2026)
    wf_boot = {}
    for kname, plist in {**wf_branches, **wf_fusions}.items():
        wf_boot[kname] = eval_member_bootstrap(mimic_y, plist, pc_wf, sc_wf, is_pair_ensemble=kname.endswith("_x2"))

    wf_rows = []
    wf_pairs = [
        ("S_wave_minus_G_wave", "S-wave", "G-wave"),
        ("S_nodemo_minus_G_nodemo", "S-nodemo", "G-nodemo"),
        ("S_full_minus_G_full", "S", "G"),
        ("S_full_minus_S_wave", "S", "S-wave"),
        ("G_full_minus_G_wave", "G", "G-wave"),
        ("GS_full_minus_S_x2", "GS_full", "S_x2"),
        ("GS_matched_nodemo_minus_S_nodemo_x2", "GS-matched-nodemo", "S-nodemo_x2"),
        ("GS_matched_wave_minus_S_wave_x2", "GS-matched-wave", "S-wave_x2"),
    ]
    for cname, ma, mb in wf_pairs:
        ra, rb = wf_boot[ma], wf_boot[mb]
        for metric_name, col_idx in (("macro_auprc", 2 * K + 1), ("macro_auroc", 2 * K), ("shd_auprc", 2 * K - 1), ("shd_auroc", SHD_LABEL_IDX)):
            diff_b = ra["boot_combined"][:, col_idx] - rb["boot_combined"][:, col_idx]
            ci = summarize_ci(diff_b)
            wf_rows.append({
                "split": "test", "contrast": cname, "metric": metric_name,
                "a_mean": float(ra["point_mean"][col_idx]), "b_mean": float(rb["point_mean"][col_idx]),
                "delta": float(ra["point_mean"][col_idx] - rb["point_mean"][col_idx]),
                "ci95_lo": ci["ci95_low"], "ci95_hi": ci["ci95_high"], "valid_draws": ci["valid_draws"],
            })
    pd.DataFrame(wf_rows).to_csv(out_dir / "mimic_iv_ext_shd_test_waveform_only_contrasts.csv", index=False)

    # =========================================================================
    # BLOCK 3: WHAT — 12-Lead uV Voltage Restoration (B=4000)
    # =========================================================================
    print("[CPU Phase] Block 3: MIMIC 12-lead voltage restoration & LVWT gap closure...", flush=True)
    ln_overall, ln_per_lbl, dir_overall, dir_per_lbl = [], [], [], []
    for n, nd in MIMIC_BUDGETS.items():
        pc_v, sc_v = generate_patient_seed_draws(len(mimic_y), n_boot=1000, n_seeds=nd, seed=2026)
        r_base = eval_member_bootstrap(mimic_y, task4_preds[(n, "G_echo_base")], pc_v, sc_v)
        for tag, target_ov, target_pl, emit_pl in (
            ("G_echo_amp12_p99p1", ln_overall, ln_per_lbl, True),
            ("G_echo_amp12_logp99p1", ln_overall, ln_per_lbl, False),
            ("G_echo_amp12_rawptp", ln_overall, ln_per_lbl, False),
            ("G_echo_amp12_direct", dir_overall, dir_per_lbl, True),
            ("G_echo_amp12_direct_log", dir_overall, dir_per_lbl, False),
        ):
            if (n, tag) not in task4_preds:
                continue
            r_amp = eval_member_bootstrap(mimic_y, task4_preds[(n, tag)], pc_v, sc_v)
            c_mac = paired_contrast(r_amp, r_base, 2 * K + 1)
            c_au = paired_contrast(r_amp, r_base, 2 * K)
            c_lv = paired_contrast(r_amp, r_base, K + 1)
            c_eff = paired_contrast(r_amp, r_base, K + 8)
            c_shd = paired_contrast(r_amp, r_base, K + 10)
            target_ov.append({
                "split": "test", "protocol": "strict", "n_patients": n, "n_draws": nd, "variant": tag,
                "base_macro_auprc": float(r_base["point_mean"][2 * K + 1]),
                "amp_macro_auprc": float(r_amp["point_mean"][2 * K + 1]),
                "delta_macro_auprc": c_mac["delta_abs"], "delta_macro_lo": c_mac["abs_ci95_low"], "delta_macro_hi": c_mac["abs_ci95_high"],
                "delta_macro_auroc": c_au["delta_abs"], "delta_macro_auroc_lo": c_au["abs_ci95_low"], "delta_macro_auroc_hi": c_au["abs_ci95_high"],
                "base_lvwt_auprc": float(r_base["point_mean"][K + 1]), "amp_lvwt_auprc": float(r_amp["point_mean"][K + 1]),
                "delta_lvwt_auprc": c_lv["delta_abs"], "delta_lvwt_lo": c_lv["abs_ci95_low"], "delta_lvwt_hi": c_lv["abs_ci95_high"],
                "base_eff_auprc": float(r_base["point_mean"][K + 8]), "amp_eff_auprc": float(r_amp["point_mean"][K + 8]),
                "delta_eff_auprc": c_eff["delta_abs"], "delta_eff_lo": c_eff["abs_ci95_low"], "delta_eff_hi": c_eff["abs_ci95_high"],
                "base_shd_auprc": float(r_base["point_mean"][K + 10]), "amp_shd_auprc": float(r_amp["point_mean"][K + 10]),
                "delta_shd_auprc": c_shd["delta_abs"], "delta_shd_lo": c_shd["abs_ci95_low"], "delta_shd_hi": c_shd["abs_ci95_high"],
            })
            if emit_pl:
                for j, lab in enumerate(SHORT_LABELS):
                    cj = paired_contrast(r_amp, r_base, K + j)
                    cj_au = paired_contrast(r_amp, r_base, j)
                    target_pl.append({
                        "split": "test", "protocol": "strict", "n_patients": n, "label": lab,
                        "base_auprc": float(r_base["point_mean"][K + j]), "amp_auprc": float(r_amp["point_mean"][K + j]),
                        "delta_auprc": cj["delta_abs"], "delta_auprc_lo": cj["abs_ci95_low"], "delta_auprc_hi": cj["abs_ci95_high"],
                        "base_auroc": float(r_base["point_mean"][j]), "amp_auroc": float(r_amp["point_mean"][j]),
                        "delta_auroc": cj_au["delta_abs"], "delta_auroc_lo": cj_au["abs_ci95_low"], "delta_auroc_hi": cj_au["abs_ci95_high"],
                    })

    pd.DataFrame(ln_overall).to_csv(out_dir / "voltage_restoration_test_layernorm_head_overall.csv", index=False)
    pd.DataFrame(ln_per_lbl).to_csv(out_dir / "voltage_restoration_test_layernorm_head_per_finding.csv", index=False)
    pd.DataFrame(dir_overall).to_csv(out_dir / "voltage_restoration_test_linear_bypass_overall.csv", index=False)
    pd.DataFrame(dir_per_lbl).to_csv(out_dir / "voltage_restoration_test_linear_bypass_per_finding.csv", index=False)

    mimic_te_strata = pd.read_parquet(CACHE_ROOT / "features" / "mimic_test_strata_7concepts.parquet")
    df_gap = compute_task4_voltage_gap_closure(mimic_y, mimic_preds, mimic_te_strata)
    # Also attach log(1+uV) LVWT gap closure at full scale
    lv_log_full = [r for r in ln_overall if r["n_patients"] == 30161 and r["variant"] == "G_echo_amp12_logp99p1"][0]
    gap_full_lvwt = float(df_gap.loc[df_gap["n_patients"] == 30161, "S_minus_Gbase_lvwt"].iloc[0])
    df_gap["lvwt_gap_closed_logp99p1_full_pct"] = np.where(
        df_gap["n_patients"] == 30161,
        100.0 * float(lv_log_full["delta_lvwt_auprc"]) / gap_full_lvwt if gap_full_lvwt > 0.002 else float("nan"),
        float("nan"),
    )
    df_gap.to_csv(out_dir / "voltage_restoration_test_lvwt_gap_closure.csv", index=False)

    # =========================================================================
    # BLOCK 4: WHAT — Spearman Rank Overlap, Conditional log-OR, Excess Deviance & Holm
    # =========================================================================
    print("[CPU Phase] Block 4: Rank overlap, conditional log-OR, excess deviance & Holm contrasts...", flush=True)
    pe_m_lbl, pe_m_mac = run_panel_e("MIMIC_strict_test", mimic_y, mimic_preds, MIMIC_BUDGETS, n_boot=500)
    pe_e_lbl, pe_e_mac = run_panel_e("EchoNext_test", en_y11, en_preds11, EN_BUDGETS, n_boot=500)
    pd.concat([pe_m_mac, pe_e_mac], ignore_index=True).to_csv(out_dir / "rank_overlap_test_macro_spearman.csv", index=False)
    pe_m_lbl.to_csv(out_dir / "mimic_iv_ext_shd_test_rank_overlap_per_finding.csv", index=False)
    pe_e_lbl.to_csv(out_dir / "echonext_mini_test_rank_overlap_per_finding.csv", index=False)

    df_logor_m = run_logor_vs_sprime("MIMIC_strict_test", mimic_y, mimic_preds, [1000, 3000, 30161], MIMIC_BUDGETS, n_boot=2000)
    df_logor_e = run_logor_vs_sprime("EchoNext_test", en_y11, en_preds11, [1000, 3000, 26218], EN_BUDGETS, n_boot=2000)
    df_logor = pd.concat([df_logor_m, df_logor_e], ignore_index=True)
    df_logor.to_csv(out_dir / "conditional_log_or_and_excess_deviance_test.csv", index=False)

    per_lbl_rows = []
    full_diffs_cache: dict[tuple[str, str, str], tuple[float, np.ndarray]] = {}
    for cohort_tag, bc, budgets_map, full_n in (
        ("MIMIC_strict_test", mimic_bc, MIMIC_BUDGETS, 30161),
        ("EchoNext_test", en11_bc, EN_BUDGETS, 26218),
    ):
        for n, nd in budgets_map.items():
            for cname, ma, mb in (
                ("GS_minus_Sx2_raw", "GS_logit_equal", "S_x2_raw_equal"),
                ("GS_minus_Sx2_logit", "GS_logit_equal", "S_x2_logit_equal"),
                ("GS_minus_Gx2_logit", "GS_cached_logit_equal", "G_echo_x2_logit_equal"),
                ("GS_minus_S", "GS_logit_equal", "S"),
            ):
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
                        "split": "test", "cohort": cohort_tag, "n_patients": n, "n_draws": nd,
                        "contrast": cname, "label": lab,
                        "auprc_a": float(ra["point_mean"][col]), "auprc_b": float(rb["point_mean"][col]),
                        "delta": pt_d, "ci95_lo": ci["ci95_low"], "ci95_hi": ci["ci95_high"], "p_raw": p_raw,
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
    df_per_lbl.to_csv(out_dir / "per_finding_holm_contrasts_and_evidence_grades_test.csv", index=False)

    # =========================================================================
    # BLOCK 5: WHAT — 11x7 ECG-Concept Interaction Matrix & S' Null on MIMIC Test (B=2000)
    # =========================================================================
    print("[CPU Phase] Block 5: MIMIC 11x7 ECG-concept interaction matrix vs S' null (B=2000)...", flush=True)
    target_budgets = (300, 1000, 3000, 30161)
    n_boot_cm = 2000
    rng_cm = np.random.default_rng(2026)
    pc_cm = np.empty((n_boot_cm, len(mimic_y)), dtype=np.float64)
    for b in range(n_boot_cm):
        pc_cm[b] = np.bincount(rng_cm.integers(len(mimic_y), size=len(mimic_y)), minlength=len(mimic_y))
    pc_cm_T = np.ascontiguousarray(pc_cm.T)

    sc_cm, flip_cm, s_log, s2_log, g_log = {}, {}, {}, {}, {}
    cm_tasks = []
    for n in target_budgets:
        nd = MIMIC_BUDGETS[n]
        rng_sc = np.random.default_rng(3026 + n)
        sc = np.empty((n_boot_cm, nd), dtype=np.int64)
        for b in range(n_boot_cm):
            sc[b] = np.bincount(rng_sc.integers(nd, size=nd), minlength=nd)
        sc_cm[n] = sc
        rng_fl = np.random.default_rng(9026 + n)
        flip_cm[n] = rng_fl.choice(np.array([-1.0, 1.0]), size=(nd, n_boot_cm))
        s_log[n] = [_logit_clip(p) for p in mimic_preds[n]["S"]]
        s2_log[n] = [_logit_clip(p) for p in mimic_preds[n]["S2"]]
        g_log[n] = [_logit_clip(p) for p in mimic_preds[n]["G_echo"]]
        for c in CONCEPT_ORDER:
            cm_tasks.append((n, c))

    strata_arrays = {c: mimic_te_strata[f"indep_{c}"].to_numpy(dtype=np.int8) for c in CONCEPT_ORDER}
    cm11x7._G_STATE.clear()
    cm11x7._G_STATE.update({
        "val_y": mimic_y, "pc_T": pc_cm_T, "sc_map": sc_cm, "flip_map": flip_cm,
        "s_logits": s_log, "s2_logits": s2_log, "g_logits": g_log, "strata_arrays": strata_arrays,
    })
    ctx = mp.get_context("fork")
    all_cm_rows: list[dict[str, Any]] = []
    boot_by_n: dict[int, dict[tuple[str, str], dict[str, Any]]] = {n: {} for n in target_budgets}
    with ctx.Pool(processes=min(N_CPU_WORKERS, len(cm_tasks))) as pool:
        for n, concept, rows_c, bstore in pool.map(cm11x7._worker_concept, cm_tasks):
            all_cm_rows.extend(rows_c)
            for lab, bdict in bstore.items():
                boot_by_n[n][(concept, lab)] = bdict
    cm11x7._G_STATE.clear()

    df_cm_cells = pd.DataFrame(all_cm_rows)
    df_cm_cells["split"] = "test"
    df_cm_cells.to_csv(out_dir / "concept_matrix_11x7_test_all_budgets_cells.csv", index=False)

    pos_rows = []
    for lab in FIG3_LABEL_ORDER:
        j = SHORT_LABEL_INDEX[lab]
        yj = mimic_y[:, j].astype(np.int8)
        prow: dict[str, Any] = {"label": lab, "test_total_pos": int(yj.sum())}
        for c in CONCEPT_ORDER:
            prow[CONCEPT_SHORT[c]] = int(yj[strata_arrays[c] == 1].sum())
        pos_rows.append(prow)
    pd.DataFrame(pos_rows).to_csv(out_dir / "concept_matrix_11x7_test_positive_counts.csv", index=False)

    block_rows = []
    for n in target_budgets:
        ev_keys = list(boot_by_n[n].keys())
        foc_keys = [k for k in ev_keys if k in PRESPEC_FOCAL]
        unf_keys = [k for k in ev_keys if k not in PRESPEC_FOCAL]
        f_signs = np.array([float(PRESPEC_FOCAL[k]["expected_sign"]) for k in foc_keys], dtype=np.float64)
        f_signs_col = f_signs[:, None]

        pt_g_foc = np.array([boot_by_n[n][k]["iw_g_pt"] for k in foc_keys], dtype=np.float64)
        pt_g_unf = np.array([boot_by_n[n][k]["iw_g_pt"] for k in unf_keys], dtype=np.float64)
        pt_sp_foc = np.array([boot_by_n[n][k]["iw_sp_pt"] for k in foc_keys], dtype=np.float64)
        pt_sp_unf = np.array([boot_by_n[n][k]["iw_sp_pt"] for k in unf_keys], dtype=np.float64)

        G_foc = np.stack([boot_by_n[n][k]["iw_g_boot"] for k in foc_keys], axis=0)
        G_unf = np.stack([boot_by_n[n][k]["iw_g_boot"] for k in unf_keys], axis=0)
        SP_foc = np.stack([boot_by_n[n][k]["iw_sp_boot"] for k in foc_keys], axis=0)
        SP_unf = np.stack([boot_by_n[n][k]["iw_sp_boot"] for k in unf_keys], axis=0)
        SYM_foc = np.stack([boot_by_n[n][k]["iw_sp_sym_boot"] for k in foc_keys], axis=0)
        SYM_unf = np.stack([boot_by_n[n][k]["iw_sp_sym_boot"] for k in unf_keys], axis=0)

        specs = [
            ("direction_aligned", "mean(expected_sign * Iw_linked) - mean(Iw_unlinked)", float(np.mean(pt_g_foc * f_signs)), float(np.mean(pt_g_unf)), float(np.mean(pt_g_foc * f_signs) - np.mean(pt_g_unf)), np.mean(G_foc * f_signs_col, axis=0) - np.mean(G_unf, axis=0), float(np.mean(pt_sp_foc * f_signs) - np.mean(pt_sp_unf)), np.mean(SP_foc * f_signs_col, axis=0) - np.mean(SP_unf, axis=0), np.mean(SYM_foc * f_signs_col, axis=0) - np.mean(SYM_unf, axis=0)),
            ("raw_signed", "mean(Iw_linked) - mean(Iw_unlinked)", float(np.mean(pt_g_foc)), float(np.mean(pt_g_unf)), float(np.mean(pt_g_foc) - np.mean(pt_g_unf)), np.mean(G_foc, axis=0) - np.mean(G_unf, axis=0), float(np.mean(pt_sp_foc) - np.mean(pt_sp_unf)), np.mean(SP_foc, axis=0) - np.mean(SP_unf, axis=0), np.mean(SYM_foc, axis=0) - np.mean(SYM_unf, axis=0)),
            ("abs_magnitude", "mean(|Iw_linked|) - mean(|Iw_unlinked|)", float(np.mean(np.abs(pt_g_foc))), float(np.mean(np.abs(pt_g_unf))), float(np.mean(np.abs(pt_g_foc)) - np.mean(np.abs(pt_g_unf))), np.mean(np.abs(G_foc), axis=0) - np.mean(np.abs(G_unf), axis=0), float(np.mean(np.abs(pt_sp_foc)) - np.mean(np.abs(pt_sp_unf))), np.mean(np.abs(SP_foc), axis=0) - np.mean(np.abs(SP_unf), axis=0), np.mean(np.abs(SYM_foc), axis=0) - np.mean(np.abs(SYM_unf), axis=0)),
        ]
        for cname, formula, g_lk, g_un, g_pt, g_bt, sp_pt, sp_bt, sym_bt in specs:
            cg, csp, csym = summarize_ci(g_bt), summarize_ci(sp_bt), summarize_ci(sym_bt)
            block_rows.append({
                "split": "test", "n_patients": n, "contrast_type": cname, "formula": formula,
                "n_evaluable_total": len(ev_keys), "n_linked_evaluable": len(foc_keys), "n_unlinked_evaluable": len(unf_keys),
                "g_block_point_x100": g_pt * 100.0, "g_block_ci95_lo_x100": float(cg["ci95_low"]) * 100.0, "g_block_ci95_hi_x100": float(cg["ci95_high"]) * 100.0,
                "sprime_direct_point_x100": sp_pt * 100.0, "sprime_direct_ci95_lo_x100": float(csp["ci95_low"]) * 100.0, "sprime_direct_ci95_hi_x100": float(csp["ci95_high"]) * 100.0,
                "sprime_sym_null_q025_x100": float(csym["ci95_low"]) * 100.0, "sprime_sym_null_q975_x100": float(csym["ci95_high"]) * 100.0,
                "p_emp_vs_sym_null_twosided": float((np.sum(np.abs(sym_bt) >= abs(g_pt)) + 1.0) / (n_boot_cm + 1.0)),
            })
    pd.DataFrame(block_rows).to_csv(out_dir / "concept_matrix_11x7_test_block_contrast_summary.csv", index=False)

    # =========================================================================
    # BLOCK 6: WHICH — Between-System Heterogeneity & Validation Lookup Regret on Test
    # =========================================================================
    print("[CPU Phase] Block 6: Between-system heterogeneity & out-of-sample lookup evaluation on test...", flush=True)
    het_rows = []
    for cname in ("GS_minus_Sx2_raw", "GS_minus_Sx2_logit", "GS_minus_Gx2_logit", "GS_minus_S"):
        for lab in SHORT_LABELS:
            dm, bm = full_diffs_cache[("MIMIC_strict_test", cname, lab)]
            de, be = full_diffs_cache[("EchoNext_test", cname, lab)]
            vm = float(np.var(bm[np.isfinite(bm)], ddof=1))
            ve = float(np.var(be[np.isfinite(be)], ddof=1))
            wm, we = 1.0 / max(vm, 1e-18), 1.0 / max(ve, 1e-18)
            mu_fe = (wm * dm + we * de) / (wm + we)
            q_stat = wm * ((dm - mu_fe) ** 2) + we * ((de - mu_fe) ** 2)
            p_het = float(1.0 - chi2.cdf(q_stat, df=1))
            i2 = float(max(0.0, (q_stat - 1.0) / q_stat)) if q_stat > 0 else 0.0
            het_rows.append({
                "split": "test", "contrast": cname, "label": lab,
                "mimic_delta": dm, "echonext_delta": de,
                "same_sign": bool((dm >= 0 and de >= 0) or (dm < 0 and de < 0)),
                "fe_pooled_delta": float(mu_fe), "Q_stat": float(q_stat), "p_het": p_het, "I2": i2,
            })
    pd.DataFrame(het_rows).to_csv(out_dir / "between_system_heterogeneity_test.csv", index=False)

    # Evaluate validation-derived deployment lookup rules out-of-sample on both locked test splits
    rules = json.loads((PROJECT_ROOT / "results" / "which_deployment_and_transfer" / "deployment_lookup_rules.json").read_text(encoding="utf-8"))
    regret_rows = []
    for cohort_name, bc, bmap, full_key in (
        ("MIMIC_test", mimic_bc, MIMIC_BUDGETS, 30161),
        ("EchoNext_test_11shared", en11_bc, EN_BUDGETS, 26218),
    ):
        for n in sorted(bmap.keys()):
            rkey = "30161" if n == full_key else str(n)
            if rkey not in rules["by_budget"]:
                continue
            rule_entry = rules["by_budget"][rkey]
            avail = ["S", "S_x2_raw_equal", "G_echo", "GS_raw_equal", "GS_logit_equal", "G_FT"]
            scores = {m: float(bc[(n, m)]["point_mean"][2 * K + 1]) for m in avail if (n, m) in bc}
            oracle_m = max(scores, key=scores.get)
            oracle_ap = scores[oracle_m]
            for rtype in ("parsimonious_rule", "equivalence_rule_005"):
                picked = rule_entry[rtype]
                mapped = picked if picked in scores else ("GS_logit_equal" if "GS_" in picked else "S_x2_raw_equal")
                picked_ap = scores[mapped]
                regret_rows.append({
                    "cohort": cohort_name, "n_patients": n, "rule_type": rtype,
                    "val_locked_pick": picked, "evaluated_pick": mapped,
                    "test_pick_auprc": picked_ap, "test_oracle_method": oracle_m,
                    "test_oracle_auprc": oracle_ap, "test_regret_auprc": oracle_ap - picked_ap,
                })
    pd.DataFrame(regret_rows).to_csv(out_dir / "deployment_regret_shared11_test.csv", index=False)

    # =========================================================================
    # BLOCK 7: WHICH — Target-Site Zero-Shot & Low-Shot Recalibration on EchoNext Test (n=5,442)
    # =========================================================================
    print("[CPU Phase] Block 7: Target-site zero-shot & low-shot recalibration on EchoNext test (n=5,442)...", flush=True)
    y_en_train = harmonized_labels_from_echonext_metadata(en_train_meta)
    train_pks = sorted(en_train_meta["patient_key"].astype(str).unique())
    pt_to_rows: dict[str, np.ndarray] = {}
    en_tr_pk_col = en_train_meta["patient_key"].astype(str)
    for pk, grp in en_train_meta.groupby(en_tr_pk_col, sort=False):
        pt_to_rows[str(pk)] = grp.index.to_numpy(dtype=np.int64)

    cal_draws: list[dict[str, Any]] = []
    union_rows: set[int] = set()
    for n_cal in (100, 300):
        for d in range(20):
            sd = 5000 + n_cal + d
            rng = np.random.default_rng(sd)
            sel_pks = rng.choice(len(train_pks), size=n_cal, replace=False)
            rows_all = np.sort(np.concatenate([pt_to_rows[train_pks[i]] for i in sel_pks])).astype(np.int64)
            rng_ecg = np.random.default_rng(sd + 10000)
            rows_1ecg = np.sort(np.array([int(rng_ecg.choice(pt_to_rows[train_pks[i]])) for i in sel_pks], dtype=np.int64))
            union_rows.update(rows_all.tolist())
            cal_draws.append({"n_cal": n_cal, "draw": d, "rows_all": rows_all, "rows_1ecg": rows_1ecg})

    union_sorted = np.array(sorted(union_rows), dtype=np.int64)
    union_map = np.full(len(en_train_meta), -1, dtype=np.int64)
    union_map[union_sorted] = np.arange(len(union_sorted), dtype=np.int64)

    z_cal = np.load(runs_dir / "track3_echonext_gen" / "track3a_preds.npz")
    z_te = np.load(CACHE_ROOT / "echonext_target_recal" / "mimic_on_echonext_test_preds.npz")
    preds_cal: dict[str, list[np.ndarray]] = {"DGRNet": [], "ECGFounder-Frozen": [], "ECGFounder-FT": []}
    preds_eval: dict[str, list[np.ndarray]] = {"DGRNet": [], "ECGFounder-Frozen": [], "ECGFounder-FT": []}
    for fam in preds_cal:
        for s in SEEDS:
            preds_cal[fam].append(z_cal[f"cal_{fam}_{s}"])
            preds_eval[fam].append(z_te[f"test_{fam}_{s}"])

    p0f = runs_dir / "p0_fusion"
    gs_params = [json.loads((p0f / "GS_ECG" / f"seed{s}" / "cal_grid" / "model.json").read_text(encoding="utf-8")) for s in SEEDS]
    sx2_params = [json.loads((p0f / "DGRNet_x2" / f"seed{sa}_seed{sb}" / "cal_grid" / "model.json").read_text(encoding="utf-8")) for sa, sb in DGR_SEED_PAIRS]
    preds_eval["GS_ECG"] = [apply_fusion(preds_eval["ECGFounder-Frozen"][i], preds_eval["DGRNet"][i], gs_params[i]) for i in range(3)]
    preds_eval["DGRNet_x2"] = [apply_fusion(preds_eval["DGRNet"][ia], preds_eval["DGRNet"][ib], sx2_params[k]) for k, (ia, ib) in enumerate(DGR_PAIRS)]

    pc_e, sc_e = generate_patient_seed_draws(len(en_y11), n_boot=1000, n_seeds=3, seed=2026)
    pc_20, sc_20 = generate_patient_seed_draws(len(en_y11), n_boot=1000, n_seeds=20, seed=2026)
    sc_1 = generate_patient_seed_draws(len(en_y11), n_boot=1000, n_seeds=1, seed=2026)[1]

    zs_ps_cache, zs_ens_cache = {}, {}
    recal_ps_cache, recal_ens_cache = {}, {}
    recal_rows: list[dict[str, Any]] = []

    def _rec_row(regime: str, bmode: str, n_cal: int, rmethod: str, mname: str, res: dict[str, Any], cal_stats: dict[str, float], ref_res: dict[str, Any] | None = None) -> None:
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
        recal_rows.append({
            "split": "test", "regime": regime, "budget_mode": bmode, "n_cal": n_cal, "recal_method": rmethod, "model": mname,
            "mean_auprc": float(res["point_mean"][2 * K + 1]), "mean_auprc_lo": ci_ap["ci95_low"], "mean_auprc_hi": ci_ap["ci95_high"],
            "mean_auroc": float(res["point_mean"][2 * K]), "mean_auroc_lo": ci_au["ci95_low"], "mean_auroc_hi": ci_au["ci95_high"],
            "shd_auprc": float(res["point_mean"][2 * K - 1]), "shd_auroc": float(res["point_mean"][SHD_LABEL_IDX]),
            **cal_stats,
            "delta_auprc_vs_zs": d_ap, "delta_auprc_vs_zs_lo": d_ap_lo, "delta_auprc_vs_zs_hi": d_ap_hi,
            "delta_auroc_vs_zs": d_au, "delta_auroc_vs_zs_lo": d_au_lo, "delta_auroc_vs_zs_hi": d_au_hi,
        })

    def _sum_plist(regime: str, bmode: str, n_cal: int, rmethod: str, mname: str, plist: list[np.ndarray], pc_u, sc_u, is_pair: bool = False, ref_res: dict | None = None) -> dict[str, Any]:
        res = eval_member_bootstrap(en_y11, plist, pc_u, sc_u, is_pair_ensemble=is_pair)
        cals = [calibration_metrics(en_y11[:, SHD_LABEL_IDX], p[:, SHD_LABEL_IDX]) for p in plist]
        eces = [_ece_binary(en_y11[:, SHD_LABEL_IDX], p[:, SHD_LABEL_IDX]) for p in plist]
        macro_brier = float(np.mean([calibration_metrics(en_y11[:, j], p[:, j])["brier"] for p in plist for j in range(K)]))
        cal_stats = {
            "shd_brier": float(np.mean([c["brier"] for c in cals])),
            "shd_ece": float(np.mean(eces)),
            "shd_cal_slope": float(np.mean([c["cal_slope"] for c in cals])),
            "shd_cal_intercept": float(np.mean([c["cal_intercept"] for c in cals])),
            "macro_brier": macro_brier,
        }
        _rec_row(regime, bmode, n_cal, rmethod, mname, res, cal_stats, ref_res=ref_res)
        return res

    for mname in ("DGRNet", "ECGFounder-Frozen", "ECGFounder-FT", "GS_ECG", "DGRNet_x2"):
        zs_ps_cache[mname] = _sum_plist("zero_shot_per_seed", "zero_shot", 0, "zero_shot", mname, preds_eval[mname], pc_e, sc_e, is_pair=(mname == "DGRNet_x2"))
        zs_ens_cache[mname] = _sum_plist("zero_shot_3seed_avg", "zero_shot", 0, "zero_shot_ens3", mname, [np.mean(preds_eval[mname], axis=0)], pc_20, sc_1)

    _RECAL_CTX.clear()
    _RECAL_CTX.update({
        "union_map": union_map, "y_train": y_en_train, "en_tr_pk": en_tr_pk_col.to_numpy(),
        "preds_cal": preds_cal, "preds_eval": preds_eval, "y_eval": en_y11,
        "pc_e": pc_e, "gs_params": gs_params, "sx2_params": sx2_params,
    })
    recal_tasks = [
        (bmode, cd["n_cal"], cd["draw"], cd[rkey])
        for bmode, rkey in (("1_ecg_per_patient", "rows_1ecg"), ("all_ecgs_per_patient", "rows_all"))
        for cd in cal_draws
    ]
    grouped_rc: dict[tuple[str, int], list[dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=N_CPU_WORKERS, mp_context=mp.get_context("fork")) as pool:
        for res_d in pool.map(_recal_draw_worker, recal_tasks, chunksize=2):
            grouped_rc.setdefault((res_d["budget_mode"], res_d["n_cal"]), []).append(res_d)
    _RECAL_CTX.clear()

    for (bmode, n_cal), items in sorted(grouped_rc.items()):
        for mname, rmethod in list(items[0]["per_seed_eval"].keys()):
            pt_stack = np.stack([it["per_seed_eval"][(mname, rmethod)][0] for it in items], axis=0)
            bt_stack = np.stack([it["per_seed_eval"][(mname, rmethod)][1] for it in items], axis=0)
            cal_flat = [c for it in items for c in it["per_seed_eval"][(mname, rmethod)][2]]
            member_point = np.mean(pt_stack, axis=0)
            member_boot = np.mean(bt_stack, axis=0)
            boot_comb = dependent_pair_metrics(member_boot, DISTINCT_PAIRS, sc_e) if mname == "DGRNet_x2" else mixed_seed_metrics(member_boot, sc_e)
            res_ps = {"member_point": member_point, "point_mean": np.mean(member_point, axis=0), "point_sd": np.std(member_point, axis=0, ddof=1), "boot_combined": boot_comb}
            cal_ps = {k: float(np.mean([c[k] for c in cal_flat])) for k in cal_flat[0]}
            recal_ps_cache[(bmode, n_cal, rmethod, mname)] = res_ps
            _rec_row("recalibrated_per_seed", bmode, n_cal, rmethod, mname, res_ps, cal_ps, ref_res=zs_ps_cache[mname])
            recal_ens_cache[(bmode, n_cal, rmethod, mname)] = _sum_plist("recalibrated_ens3", bmode, n_cal, rmethod, mname, [it["ens3_probs"][(mname, rmethod)] for it in items], pc_20, sc_20, ref_res=zs_ens_cache[mname])

    rc_contrast_rows = []
    mcols = [("macro_auprc", 2 * K + 1), ("macro_auroc", 2 * K), ("shd_auprc", 2 * K - 1), ("shd_auroc", SHD_LABEL_IDX)]
    for ma, mb in (("GS_ECG", "DGRNet_x2"), ("DGRNet", "ECGFounder-FT"), ("DGRNet_x2", "ECGFounder-FT"), ("GS_ECG", "ECGFounder-FT")):
        for reg, bmode, n_cal, rm, ra, rb in [
            ("zero_shot_per_seed", "zero_shot", 0, "zero_shot", zs_ps_cache[ma], zs_ps_cache[mb]),
            ("zero_shot_3seed_avg", "zero_shot", 0, "zero_shot_ens3", zs_ens_cache[ma], zs_ens_cache[mb]),
            *[
                (reg_tag, bmode, n_cal, rm, cache[(bmode, n_cal, rm, ma)], cache[(bmode, n_cal, rm, mb)])
                for bmode in ("1_ecg_per_patient", "all_ecgs_per_patient")
                for n_cal in (100, 300)
                for rm in ("Recal-Intercept", "Recal-Platt")
                for reg_tag, cache in (("recalibrated_per_seed", recal_ps_cache), ("recalibrated_ens3", recal_ens_cache))
            ],
        ]:
            for mcol, cidx in mcols:
                ci = summarize_ci(ra["boot_combined"][:, cidx] - rb["boot_combined"][:, cidx])
                rc_contrast_rows.append({
                    "split": "test", "regime": reg, "budget_mode": bmode, "n_cal": n_cal, "recal_method": rm,
                    "contrast": f"{ma}_minus_{mb}", "metric": mcol,
                    "a_mean": float(ra["point_mean"][cidx]), "b_mean": float(rb["point_mean"][cidx]),
                    "delta": float(ra["point_mean"][cidx] - rb["point_mean"][cidx]),
                    "ci95_low": ci["ci95_low"], "ci95_high": ci["ci95_high"],
                })

    pd.DataFrame(recal_rows).to_csv(out_dir / "target_site_low_shot_recalibration_test.csv", index=False)
    pd.DataFrame(rc_contrast_rows).to_csv(out_dir / "target_site_zeroshot_contrasts_test.csv", index=False)

    # Save scaling summary & master manifest
    scaling_summary = {
        "split": "test",
        "tag": tag_name,
        "mimic_test_n": int(len(mimic_y)),
        "echonext_test_n": int(len(en_y11)),
        "crossover_rank_correlation": corr_summary,
        "elapsed_cpu_sec": round(time.monotonic() - t0, 1),
    }
    (out_dir / "dual_system_test_scaling_summary.json").write_text(json.dumps(scaling_summary, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "split": "test",
        "tag": tag_name,
        "mimic_test_n": int(len(mimic_y)),
        "echonext_test_n": int(len(en_y11)),
        "elapsed_cpu_sec": round(time.monotonic() - t0, 1),
        "outputs": sorted(p.name for p in out_dir.glob("*") if p.is_file()),
    }
    (out_dir / "locked_test_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[CPU Phase] ALL 7 BLOCKS COMPLETED in {time.monotonic()-t0:.1f}s -> {out_dir}", flush=True)
    return manifest


# =============================================================================
# ORCHESTRATOR: RUN ALL PHASES IN CLEAN ISOLATED SUBPROCESSES
# =============================================================================


def _launch_gpu_shards(phase: str, tag_name: str, out_dir: Path, num_gpus: int = 4) -> None:
    procs = []
    for gpu_idx in range(num_gpus):
        env = os.environ.copy()
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        cmd = [
            PYTHON_BIN, "-u", str(Path(__file__).resolve()),
            "--phase", phase,
            "--shard", str(gpu_idx),
            "--num-shards", str(num_gpus),
            "--confirm-frozen-tag", tag_name,
            "--out-dir", str(out_dir),
        ]
        procs.append((gpu_idx, subprocess.Popen(cmd, env=env)))
    failed = []
    for gpu_idx, p in procs:
        rc = p.wait()
        if rc != 0:
            failed.append((gpu_idx, rc))
    if failed:
        raise RuntimeError(f"Phase {phase} failed on GPU shards: {failed}")


def run_all_locked_test_phases(out_dir: Path, tag_name: str, num_gpus: int = 4) -> dict[str, Any]:
    t0 = time.monotonic()
    locks_dir = get_path("checkpoints", "governance_locks")
    lock_info = _verify_frozen_gate(tag_name)

    # Record ONE clean authorized locked-test evaluation session in local checkpoints/governance_locks/TEST_ACCESS_LOG.jsonl
    mimic_manifests = get_path("processed", "mimic_iv_ext_shd_manifests")
    mimic_splits = get_path("processed", "mimic_iv_ext_shd_splits")
    session_caller = f"scripts.evaluate_locked_test_when_what_which[{tag_name}]"
    log_path = locks_dir / "TEST_ACCESS_LOG.jsonl"
    existing_log = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
    if session_caller not in existing_log:
        authorize_test_access(mimic_manifests / "test_labels.npy", caller=session_caller, split="test", locks_dir=locks_dir)
        authorize_test_access(mimic_splits / "MIMIC_SHD_test_waveforms.npy", caller=session_caller, split="test", locks_dir=locks_dir)
    else:
        print(f"=== [Locked Test {tag_name}] Resuming already-authorized session ({session_caller}); reusing cached phases ===", flush=True)

    script_p = str(Path(__file__).resolve())
    print(f"=== [Locked Test {tag_name}] Starting single post-freeze evaluation across {num_gpus} GPUs ===", flush=True)

    # 1A: Features & strata (GPU 0)
    env0 = os.environ.copy()
    env0.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0"})
    subprocess.check_call([PYTHON_BIN, "-u", script_p, "--phase", "gpu-features", "--confirm-frozen-tag", tag_name, "--out-dir", str(out_dir)], env=env0)

    # 1B & 1C: 100 saved MIMIC checkpoints (4 GPUs in parallel)
    _launch_gpu_shards("gpu-mimic-ckpt", tag_name, out_dir, num_gpus=num_gpus)

    # 1D: MIMIC Gx2 & voltage cached heads (4 GPUs in parallel)
    _launch_gpu_shards("gpu-mimic-task4", tag_name, out_dir, num_gpus=num_gpus)

    # 1E: EchoNext 5-budget scaling & Gx2 (4 GPUs in parallel)
    _launch_gpu_shards("gpu-echonext-scaling", tag_name, out_dir, num_gpus=num_gpus)

    # 1F: MIMIC -> EchoNext test zero-shot/recal predictions (GPU 0)
    subprocess.check_call([PYTHON_BIN, "-u", script_p, "--phase", "gpu-target-recal", "--confirm-frozen-tag", tag_name, "--out-dir", str(out_dir)], env=env0)

    # Phase 2: Pure CPU statistical analysis (fresh non-CUDA subprocess, 24 fork workers)
    env_cpu = os.environ.copy()
    env_cpu["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.check_call([PYTHON_BIN, "-u", script_p, "--phase", "cpu-analyze", "--confirm-frozen-tag", tag_name, "--out-dir", str(out_dir)], env=env_cpu)

    manifest = json.loads((out_dir / "locked_test_manifest.json").read_text(encoding="utf-8"))
    manifest["locks_verified"] = lock_info
    manifest["total_elapsed_sec"] = round(time.monotonic() - t0, 1)
    (out_dir / "locked_test_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"=== [Locked Test {tag_name}] ALL PHASES COMPLETED in {manifest['total_elapsed_sec']}s ===", flush=True)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--phase",
        choices=("all", "gpu-features", "gpu-mimic-ckpt", "gpu-mimic-task4", "gpu-echonext-scaling", "gpu-target-recal", "cpu-analyze"),
        default="all",
    )
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--num-gpus", type=int, default=4)
    ap.add_argument("--confirm-frozen-tag", type=str, required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_ROOT)
    args = ap.parse_args()

    _verify_frozen_gate(args.confirm_frozen_tag)
    if args.phase == "all":
        run_all_locked_test_phases(args.out_dir, args.confirm_frozen_tag.strip(), num_gpus=args.num_gpus)
    elif args.phase == "gpu-features":
        phase_gpu_features()
    elif args.phase == "gpu-mimic-ckpt":
        phase_gpu_mimic_ckpt(args.shard, args.num_shards)
    elif args.phase == "gpu-mimic-task4":
        phase_gpu_mimic_task4(args.shard, args.num_shards)
    elif args.phase == "gpu-echonext-scaling":
        phase_gpu_echonext_scaling(args.shard, args.num_shards)
    elif args.phase == "gpu-target-recal":
        phase_gpu_target_recal()
    elif args.phase == "cpu-analyze":
        phase_cpu_analyze(args.out_dir, args.confirm_frozen_tag.strip())


if __name__ == "__main__":
    main()
