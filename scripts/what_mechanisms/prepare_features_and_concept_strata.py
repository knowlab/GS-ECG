#!/usr/bin/env python3
"""Step 1: Prepare MIMIC 12-lead amplitudes, 7 independent & G150 concept strata, and EchoNext val G150 + strata.

Strictly uses train/T_fusion/val splits ONLY; zero test-split access verified before & after.
"""
from __future__ import annotations

import csv
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ECGFounder"))

from net1d import Net1D  # noqa: E402
from scripts.what_mechanisms.common import (  # noqa: E402
    CONCEPT_ORDER,
    MUSE_UV_PER_UNIT,
    REPORTS_ROOT,
    RUNS_ROOT,
    TABULAR_COLUMNS,
    assert_no_test_path,
    assert_test_seal,
    expit_safe,
    pick_available_gpus,
)
from shd.experiments.echonext_abcd import BoundedNpy  # noqa: E402
from shd.experiments.echonext_calgrid_bce import equal_patient_weights  # noqa: E402
from shd.utils.paths import get_path  # noqa: E402

MM_CSV = PROJECT_ROOT / "data" / "raw" / "mimic_iv_ecg" / "machine_measurements.csv"


def _weighted_quantile(values: np.ndarray, q: float, weights: np.ndarray) -> float:
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    v = values[mask]
    w = weights[mask]
    order = np.argsort(v)
    v, w = v[order], w[order]
    cdf = np.cumsum(w) / np.sum(w)
    return float(np.interp(q, cdf, v))


def compute_mimic_amp12() -> Path:
    out_path = RUNS_ROOT / "mimic_amp12.npz"
    if out_path.exists():
        print(f"[Step1] Reusing existing {out_path}", flush=True)
        return out_path

    t0 = time.monotonic()
    s_dir = get_path("processed", "mimic_iv_ext_shd_splits")
    tr_path = s_dir / "MIMIC_SHD_train_waveforms.npy"
    va_path = s_dir / "MIMIC_SHD_val_waveforms.npy"
    assert_no_test_path(tr_path)
    assert_no_test_path(va_path)

    def _extract_split(path: Path) -> tuple[np.ndarray, np.ndarray]:
        mm = np.load(path, mmap_mode="r")
        n = int(mm.shape[0])
        p99_p1 = np.empty((n, 12), dtype=np.float32)
        raw_ptp = np.empty((n, 12), dtype=np.float32)
        chunk = 512
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            # Raw shape: (B, 1, 5000, 12) in mV -> convert to uV
            w = np.asarray(mm[s:e, 0], dtype=np.float32) * np.float32(1000.0)
            w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
            lo, hi = np.percentile(w, [1, 99], axis=1)
            p99_p1[s:e] = (hi - lo).astype(np.float32)
            raw_ptp[s:e] = np.clip(w.max(axis=1) - w.min(axis=1), 0.0, 10000.0).astype(np.float32)
        assert np.isfinite(p99_p1).all() and np.isfinite(raw_ptp).all()
        return p99_p1, raw_ptp

    tr_p99, tr_raw = _extract_split(tr_path)
    va_p99, va_raw = _extract_split(va_path)

    # Parity check against existing knowledge_step1/data/amp.csv
    old_amp = pd.read_csv(PROJECT_ROOT / "runs_v2/knowledge_step1/data/amp.csv")
    val_map = pd.read_csv(PROJECT_ROOT / "manifests_v2/val_row_map.csv")
    old_map = old_amp.set_index("study_id")["amp"].reindex(val_map["ecg_study_id"].values).to_numpy(dtype=np.float64)
    new_mean = va_p99.mean(axis=1).astype(np.float64)
    max_diff = float(np.max(np.abs(old_map - new_mean)))
    print(f"[Step1] MIMIC amp12 extracted: train={tr_p99.shape}, val={va_p99.shape} in {time.monotonic()-t0:.1f}s | parity max_diff vs amp.csv = {max_diff:.6f} uV", flush=True)
    assert max_diff < 1e-2, f"Amplitude parity mismatch: {max_diff}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        train_p99_p1=tr_p99,
        train_raw_ptp_clip10mV=tr_raw,
        val_p99_p1=va_p99,
        val_raw_ptp_clip10mV=va_raw,
    )
    return out_path


def extract_mimic_statements_cache() -> Path:
    cache_path = RUNS_ROOT / "mimic_tfusion_val_mm.parquet"
    if cache_path.exists():
        print(f"[Step1] Reusing cached {cache_path}", flush=True)
        return cache_path
    if not MM_CSV.exists():
        raise FileNotFoundError(f"MIMIC machine_measurements.csv unreachable: {MM_CSV}")

    t0 = time.monotonic()
    tf_ids = set(pd.read_csv(PROJECT_ROOT / "runs_v2/knowledge_step1/data/tfusion_ids.csv")["study_id"].astype(str))
    va_ids = set(pd.read_csv(PROJECT_ROOT / "manifests_v2/val_row_map.csv")["ecg_study_id"].astype(str))
    target_ids = tf_ids | va_ids
    print(f"[Step1] Streaming {MM_CSV} for {len(target_ids)} unique T_fusion+val study_ids...", flush=True)

    rows = []
    with MM_CSV.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        sid_col = header.index("study_id")
        rep_cols = [i for i, c in enumerate(header) if c.startswith("report_")]
        for row in reader:
            sid = row[sid_col]
            if sid in target_ids:
                txt = " | ".join(row[i].strip() for i in rep_cols if i < len(row) and row[i].strip())
                rows.append((int(sid), txt))

    df = pd.DataFrame(rows, columns=["study_id", "report_text"]).drop_duplicates(subset=["study_id"])
    assert len(df) == len(target_ids), f"Matched {len(df)} of {len(target_ids)} study_ids"
    df.to_parquet(cache_path, index=False)
    print(f"[Step1] Cached {len(df)} MIMIC statements -> {cache_path} in {time.monotonic()-t0:.1f}s", flush=True)
    return cache_path


def get_g150_concept_indices(tasks: list[str]) -> dict[str, list[int]]:
    up = [t.upper() for t in tasks]
    mapping = {
        "voltage_hypertrophy": [
            i for i, t in enumerate(up)
            if "HYPERTROPHY" in t
        ],
        "rhythm_af_flutter": [
            i for i, t in enumerate(up)
            if t in ("ATRIAL FIBRILLATION", "ATRIAL FLUTTER")
        ],
        "pacing": [
            i for i, t in enumerate(up)
            if ("PACE" in t or "PACED" in t or "PACING" in t) and "COMPETING JUNCTIONAL PACEMAKER" not in t
        ],
        "conduction_bbb_fasc": [
            i for i, t in enumerate(up)
            if any(k in t for k in (
                "BUNDLE BRANCH BLOCK",
                "FASCICULAR BLOCK",
                "BIFASCICULAR BLOCK",
                "INTRAVENTRICULAR CONDUCTION",
                "INTRAVENTRICULAR BLOCK",
            )) and "MASKED BY FASCICULAR BLOCK" not in t
        ],
        "infarct_stt": [
            i for i, t in enumerate(up)
            if any(k in t for k in (
                "INFARCT",
                "ACUTE MI",
                "NONSPECIFIC ST ABNORMALITY",
                "NONSPECIFIC ST AND T WAVE ABNORMALITY",
                "NONSPECIFIC T WAVE ABNORMALITY",
                "ST NOW DEPRESSED",
                "ST LESS DEPRESSED",
                "ST MORE DEPRESSED",
                "T WAVE INVERSION",
                "INVERTED T WAVES",
            )) and "NO LONGER" not in t and "HAS REPLACED" not in t
        ],
        "pericarditis_ste": [
            i for i, t in enumerate(up)
            if (
                "PERICARDITIS" in t
                or "INJURY PATTERN" in t
                or ("ST" in t and "ELEVAT" in t and "NO LONGER" not in t)
            )
        ],
        "low_voltage": [i for i, t in enumerate(up) if "LOW VOLTAGE" in t],
    }
    for k, idxs in mapping.items():
        assert len(idxs) > 0, f"Empty G150 mapping for {k}"
    return mapping


def build_mimic_strata(amp_path: Path, mm_cache_path: Path) -> tuple[Path, dict[str, Any]]:
    t0 = time.monotonic()
    m_dir = PROJECT_ROOT / "manifests_v2"
    k_dir = PROJECT_ROOT / "runs_v2/knowledge_step1/data"

    amp = np.load(amp_path)
    fidx = np.load(m_dir / "fusion_indices.npy").astype(np.int64)
    vidx = np.load(PROJECT_ROOT / "runs_v2/manifests/val_indices.npy").astype(np.int64)

    tr_map = pd.read_csv(m_dir / "train_row_map.csv")
    va_map = pd.read_csv(m_dir / "val_row_map.csv")
    tf_map = tr_map.iloc[fidx].reset_index(drop=True)
    assert len(tf_map) == 28606 and len(va_map) == 7603

    tr_tab = np.load(m_dir / "train_tabular_raw.npy").astype(np.float32)
    va_tab = np.load(m_dir / "val_tabular_raw.npy").astype(np.float32)
    tf_tab = tr_tab[fidx]

    mm_df = pd.read_parquet(mm_cache_path).set_index("study_id")
    tf_text = mm_df.loc[tf_map["ecg_study_id"].values, "report_text"].fillna("").str.lower().to_numpy()
    va_text = mm_df.loc[va_map["ecg_study_id"].values, "report_text"].fillna("").str.lower().to_numpy()

    tf_amp_mean = amp["train_p99_p1"][fidx].mean(axis=1).astype(np.float64)
    va_amp_mean = amp["val_p99_p1"].mean(axis=1).astype(np.float64)

    w_tf = equal_patient_weights(tf_map["patient_key"].astype(str).to_numpy())
    assert tf_map["patient_key"].nunique() == 5322 and np.isfinite(w_tf).all() and float(w_tf.sum()) > 0

    # Cutpoints computed STRICTLY on T_fusion (patient-weighted)
    sex_i = TABULAR_COLUMNS.index("sex")
    qrs_i = TABULAR_COLUMNS.index("qrs_duration")
    hr_i = TABULAR_COLUMNS.index("ventricular_rate")
    age_i = TABULAR_COLUMNS.index("age_at_ecg")

    cut_amp_p67 = _weighted_quantile(tf_amp_mean, 2.0 / 3.0, w_tf)
    cut_amp_p33 = _weighted_quantile(tf_amp_mean, 1.0 / 3.0, w_tf)
    cut_age_med = _weighted_quantile(tf_tab[:, age_i].astype(np.float64), 0.5, w_tf)
    cut_age_p67 = _weighted_quantile(tf_tab[:, age_i].astype(np.float64), 2.0 / 3.0, w_tf)

    def _rx(arr_txt: np.ndarray, pat: str, exclude: str | None = None) -> np.ndarray:
        rc = re.compile(pat, flags=re.IGNORECASE)
        res = np.array([bool(rc.search(s)) for s in arr_txt], dtype=bool)
        if exclude is not None:
            ex = re.compile(exclude, flags=re.IGNORECASE)
            res = res & ~np.array([bool(ex.search(s)) for s in arr_txt], dtype=bool)
        return res

    def _make_indep_flags(txt: np.ndarray, tab: np.ndarray, amp_m: np.ndarray) -> dict[str, np.ndarray]:
        lvh_stmt = _rx(txt, r"(?:left|right|bi)?ventricular hypertrophy")
        lowv_stmt = _rx(txt, r"low voltage")
        volt_high = amp_m >= cut_amp_p67
        volt_low = amp_m <= cut_amp_p33
        pacing = _rx(txt, r"\b(?:pace|paced|pacing|pacemaker)\b", exclude=r"no (?:electronic )?pacemaker|non-?paced")
        af_fl = _rx(txt, r"atrial fibrillation|atrial flutter")
        cond_stmt = _rx(txt, r"bundle branch block|fascicular block|bifascicular|trifascicular|intraventricular conduction|intraventricular block")
        qrs_wide = np.isfinite(tab[:, qrs_i]) & (tab[:, qrs_i] >= 120.0) & (~pacing)
        infarct_stt = _rx(txt, r"infarct|ischemi|st-t|st abnormality|t wave abnormality|st depression|t wave inversion|inverted t")
        peri_strict = _rx(txt, r"pericarditis|st elevation|st elevated|injury pattern|acute .* injury")
        peri_broad = peri_strict | _rx(txt, r"early repolarization")
        age_high = np.isfinite(tab[:, age_i]) & (tab[:, age_i] >= cut_age_med)
        age_p67 = np.isfinite(tab[:, age_i]) & (tab[:, age_i] >= cut_age_p67)
        sex_male = tab[:, sex_i] >= 0.5
        return {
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
        }

    tf_ind = _make_indep_flags(tf_text, tf_tab, tf_amp_mean)
    va_ind = _make_indep_flags(va_text, va_tab, va_amp_mean)

    # Set B: G150 pretrained statements
    tasks = [ln.strip() for ln in (k_dir / "ecgfounder_150_tasks.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    g150_map = get_g150_concept_indices(tasks)
    g150_tf = expit_safe(np.load(k_dir / "g150_fusion_logits.npy"))
    g150_va = expit_safe(np.load(k_dir / "g150_val_logits.npy"))

    g150_thresholds: dict[str, dict[str, Any]] = {}
    tf_g150_cols: dict[str, np.ndarray] = {}
    va_g150_cols: dict[str, np.ndarray] = {}

    for c in CONCEPT_ORDER:
        if c == "age_sex":
            tf_g150_cols["g150_age_sex"] = tf_ind["indep_age_sex"]
            va_g150_cols["g150_age_sex"] = va_ind["indep_age_sex"]
            continue
        idxs = g150_map[c]
        s_tf = g150_tf[:, idxs].max(axis=1)
        s_va = g150_va[:, idxs].max(axis=1)
        tf_g150_cols[f"g150score_{c}"] = s_tf.astype(np.float32)
        va_g150_cols[f"g150score_{c}"] = s_va.astype(np.float32)

        # Target prevalence from independent MIMIC T_fusion flag (floor 5% for stable cross-center strata)
        ind_prev = float(np.sum(w_tf * tf_ind[f"indep_{c}"]) / np.sum(w_tf))
        target_prev = max(ind_prev, 0.05)
        tau = _weighted_quantile(s_tf, 1.0 - target_prev, w_tf)
        tf_g150_cols[f"g150_{c}"] = (s_tf >= tau).astype(np.int8)
        va_g150_cols[f"g150_{c}"] = (s_va >= tau).astype(np.int8)

        au_tf = float(roc_auc_score(tf_ind[f"indep_{c}"], s_tf))
        au_va = float(roc_auc_score(va_ind[f"indep_{c}"], s_va))
        g150_thresholds[c] = {
            "indices": idxs,
            "task_names": [tasks[i] for i in idxs],
            "tfusion_indep_prev": ind_prev,
            "target_prev_for_tau": target_prev,
            "tau_mimic_tfusion": tau,
            "auroc_vs_indep_tfusion": au_tf,
            "auroc_vs_indep_val": au_va,
            "val_indep_count": int(va_ind[f"indep_{c}"].sum()),
            "val_g150_count": int(va_g150_cols[f"g150_{c}"].sum()),
        }

    # Assemble DataFrames
    def _assemble(split: str, mdf: pd.DataFrame, tab: np.ndarray, amp_m: np.ndarray, ind: dict, g150c: dict) -> pd.DataFrame:
        d: dict[str, Any] = {
            "split": split,
            "row_index_in_split": mdf["row_index_in_split"].values,
            "patient_key": mdf["patient_key"].astype(str).values,
            "ecg_study_id": mdf["ecg_study_id"].values,
            "mean_amp_uV": amp_m.astype(np.float32),
            "age_at_ecg": tab[:, age_i],
            "sex": tab[:, sex_i],
            "ventricular_rate": tab[:, hr_i],
            "qrs_duration": tab[:, qrs_i],
        }
        d.update(ind)
        d.update(g150c)
        return pd.DataFrame(d)

    df_all = pd.concat(
        [
            _assemble("fusion", tf_map, tf_tab, tf_amp_mean, tf_ind, tf_g150_cols),
            _assemble("val", va_map, va_tab, va_amp_mean, va_ind, va_g150_cols),
        ],
        ignore_index=True,
    )
    out_pq = RUNS_ROOT / "mimic_strata_7concepts.parquet"
    df_all.to_parquet(out_pq, index=False)

    meta = {
        "cut_amp_p67_uV": cut_amp_p67,
        "cut_amp_p33_uV": cut_amp_p33,
        "cut_age_med": cut_age_med,
        "cut_age_p67": cut_age_p67,
        "g150_concepts": g150_thresholds,
        "val_counts_indep": {k: int(v.sum()) for k, v in va_ind.items()},
        "val_n": int(len(va_map)),
        "tfusion_n": int(len(tf_map)),
    }
    (RUNS_ROOT / "mimic_strata_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[Step1] Built MIMIC 7-concept strata -> {out_pq} in {time.monotonic()-t0:.1f}s", flush=True)
    for c in CONCEPT_ORDER:
        print(
            f"  MIMIC val [{c:20s}] indep={int(va_ind[f'indep_{c}'].sum()):4d} ({100*va_ind[f'indep_{c}'].mean():5.1f}%) | "
            f"g150={int(va_g150_cols[f'g150_{c}'].sum()):4d} ({100*va_g150_cols[f'g150_{c}'].mean():5.1f}%)"
            + (f" | AUROC(g150 vs indep)={g150_thresholds[c]['auroc_vs_indep_val']:.3f}" if c in g150_thresholds else ""),
            flush=True,
        )
    return out_pq, meta


def extract_echonext_val_g150_and_strata(mimic_meta: dict[str, Any]) -> Path:
    t0 = time.monotonic()
    en_data = get_path("processed", "echonext_mini")
    en_runs = get_path("checkpoints", "echonext_mini")
    author_dir = get_path("checkpoints", "echonext_author_optional")
    tr_w_path = en_data / "EchoNext_train_waveforms.npy"
    va_w_path = en_data / "EchoNext_val_waveforms.npy"
    assert_no_test_path(tr_w_path)
    assert_no_test_path(va_w_path)

    _wp = author_dir / "models/echonext_multilabel_minimodel/waveform_normalization_params.json"
    author_wav_p = json.loads((_wp if _wp.exists() else get_path("manifests", "echonext_mini_waveform_norm_params")).read_text(encoding="utf-8"))
    a_mean = np.asarray(author_wav_p["mean"], dtype=np.float32)
    a_std = np.asarray(author_wav_p["std"], dtype=np.float32)

    g150_va_path = RUNS_ROOT / "echonext_val_g150_logits.npy"
    val_raw = np.load(va_w_path, allow_pickle=False).astype(np.float32)
    assert val_raw.shape == (4626, 1, 2500, 12), val_raw.shape

    # Physical uV on EchoNext val (and 4,096 random EchoNext train rows for physical amplitude cutoff)
    va_uV = (val_raw[:, 0] * a_std + a_mean) * np.float32(MUSE_UV_PER_UNIT)
    lo_v, hi_v = np.percentile(va_uV, [1, 99], axis=1)
    va_amp_mean = (hi_v - lo_v).mean(axis=1).astype(np.float64)

    b_tr = BoundedNpy(tr_w_path)
    rng = np.random.default_rng(2026)
    tr_sample_idx = np.sort(rng.choice(72475, size=4096, replace=False))
    tr_amps = []
    for s in range(0, len(tr_sample_idx), 256):
        chunk = b_tr.take(tr_sample_idx[s : s + 256])[:, 0].astype(np.float32)
        uV = (chunk * a_std + a_mean) * np.float32(MUSE_UV_PER_UNIT)
        lo_t, hi_t = np.percentile(uV, [1, 99], axis=1)
        tr_amps.append((hi_t - lo_t).mean(axis=1))
    tr_amp_sample = np.concatenate(tr_amps)
    en_cut_amp_p67 = float(np.percentile(tr_amp_sample, 200.0 / 3.0))
    en_cut_amp_p33 = float(np.percentile(tr_amp_sample, 100.0 / 3.0))

    if not g150_va_path.exists():
        gpu = pick_available_gpus(min_free_mib=4000, max_gpus=1)[0]
        device = torch.device(f"cuda:{gpu}")
        ckpt_path = get_path("checkpoints", "ecgfounder_pretrained_weights")
        net150 = Net1D(
            in_channels=12, base_filters=64, ratio=1,
            filter_list=[64, 160, 160, 400, 400, 1024, 1024], m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
            kernel_size=16, stride=2, groups_width=16, verbose=False, use_bn=False, use_do=False,
            n_classes=150, return_features=False,
        ).to(device).eval()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        missing, unexpected = net150.load_state_dict(ckpt["state_dict"], strict=True)
        assert not missing and not unexpected
        del ckpt

        out_logits = np.empty((len(val_raw), 150), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(val_raw), 256):
                e = min(s + 256, len(val_raw))
                mv_2500 = ((val_raw[s:e] * a_std + a_mean) * np.float32(MUSE_UV_PER_UNIT / 1000.0)).astype(np.float32)
                x = torch.from_numpy(mv_2500).to(device)
                x5000 = F.interpolate(x.squeeze(1).transpose(1, 2).contiguous(), size=5000, mode="linear", align_corners=False)
                mu = x5000.mean(dim=(1, 2), keepdim=True)
                sd = x5000.std(dim=(1, 2), unbiased=False, keepdim=True).clamp_min(1e-8)
                logits = net150((x5000 - mu) / sd)
                out_logits[s:e] = logits.float().cpu().numpy()
        assert np.isfinite(out_logits).all()
        np.save(g150_va_path, out_logits)
        del net150
        torch.cuda.empty_cache()
        print(f"[Step1] Extracted EchoNext val G150 logits {out_logits.shape} on GPU {gpu} in {time.monotonic()-t0:.1f}s", flush=True)
    else:
        out_logits = np.load(g150_va_path)
        print(f"[Step1] Reusing existing {g150_va_path} {out_logits.shape}", flush=True)

    # Load EchoNext train G150 logits (already cached) for train-only quantile cutpoints
    tr_g150 = expit_safe(np.load(PROJECT_ROOT / "runs_v2/track3_echonext_gen/shared_g_cache/train_g150_logits.npy"))
    va_g150 = expit_safe(out_logits)

    # EchoNext metadata (train & val ONLY, drop test immediately)
    meta_all = pd.read_csv(en_data / "echonext_metadata_100k.csv")
    tr_meta = meta_all[meta_all["split"] == "train"].reset_index(drop=True)
    va_meta = meta_all[meta_all["split"] == "val"].reset_index(drop=True)
    del meta_all
    assert len(tr_meta) == 72475 and len(va_meta) == 4626

    # Raw tabular (age, sex, etc.) from EchoNext manifests
    raw_tr_t = np.load(en_runs / "manifests" / "train_tabular_raw.npy").astype(np.float32)
    raw_va_t = np.load(en_runs / "manifests" / "val_tabular_raw.npy").astype(np.float32)
    # Check EchoNext tabular column order from train_tabular_raw vs metadata
    # In EchoNext tabular_raw: col 0 is sex or age? Verify directly against va_meta!
    sex_va_meta = (va_meta["sex"].astype(str).str.upper().str.startswith("M")).to_numpy(dtype=np.float32) if "sex" in va_meta.columns else None
    age_va_meta = va_meta["age_at_ecg"].to_numpy(dtype=np.float32) if "age_at_ecg" in va_meta.columns else None
    age_tr_meta = tr_meta["age_at_ecg"].to_numpy(dtype=np.float32) if "age_at_ecg" in tr_meta.columns else None
    if age_va_meta is None:
        # Fallback: locate age column in raw_va_t by range (mean ~60) and binary sex column
        age_col = int(np.argmax([np.nanmean(raw_va_t[:, c]) if np.nanmax(raw_va_t[:, c]) <= 120 else -1 for c in range(raw_va_t.shape[1])]))
        sex_col = int(np.argmin([abs(np.nanmax(raw_va_t[:, c]) - 1.0) + abs(np.nanmin(raw_va_t[:, c])) for c in range(raw_va_t.shape[1])]))
        age_va_meta = raw_va_t[:, age_col]
        age_tr_meta = raw_tr_t[:, age_col]
        sex_va_meta = (raw_va_t[:, sex_col] >= 0.5).astype(np.float32)
    en_age_med = float(np.nanmedian(age_tr_meta))
    en_age_p67 = float(np.nanpercentile(age_tr_meta, 200.0 / 3.0))

    w_en_tr = equal_patient_weights(tr_meta["patient_key"].astype(str).to_numpy())

    en_df: dict[str, Any] = {
        "patient_key": va_meta["patient_key"].astype(str).values,
        "mean_amp_uV": va_amp_mean.astype(np.float32),
        "age_at_ecg": age_va_meta.astype(np.float32),
        "sex_male": (sex_va_meta >= 0.5).astype(np.int8),
        "phys_voltage_hypertrophy": (va_amp_mean >= en_cut_amp_p67).astype(np.int8),
        "phys_volt_low": (va_amp_mean <= en_cut_amp_p33).astype(np.int8),
        "phys_age_sex": (age_va_meta >= en_age_med).astype(np.int8),
        "phys_age_p67": (age_va_meta >= en_age_p67).astype(np.int8),
    }

    en_meta_out: dict[str, Any] = {
        "en_cut_amp_p67_uV": en_cut_amp_p67,
        "en_cut_amp_p33_uV": en_cut_amp_p33,
        "en_age_med": en_age_med,
        "en_age_p67": en_age_p67,
        "g150_concepts": {},
    }

    for c in CONCEPT_ORDER:
        if c == "age_sex":
            en_df["g150_age_sex"] = en_df["phys_age_sex"]
            en_df["g150_mimictau_age_sex"] = en_df["phys_age_sex"]
            continue
        c_info = mimic_meta["g150_concepts"][c]
        idxs = c_info["indices"]
        target_prev = float(c_info["target_prev_for_tau"])
        tau_mimic = float(c_info["tau_mimic_tfusion"])

        s_tr = tr_g150[:, idxs].max(axis=1)
        s_va = va_g150[:, idxs].max(axis=1)
        tau_en_tr = _weighted_quantile(s_tr, 1.0 - target_prev, w_en_tr)

        en_df[f"g150score_{c}"] = s_va.astype(np.float32)
        en_df[f"g150_{c}"] = (s_va >= tau_en_tr).astype(np.int8)
        en_df[f"g150_mimictau_{c}"] = (s_va >= tau_mimic).astype(np.int8)
        en_meta_out["g150_concepts"][c] = {
            "target_prev": target_prev,
            "tau_en_train": tau_en_tr,
            "tau_mimic_tfusion": tau_mimic,
            "val_count_en_tau": int(en_df[f"g150_{c}"].sum()),
            "val_count_mimic_tau": int(en_df[f"g150_mimictau_{c}"].sum()),
        }
        print(
            f"  EchoNext val [{c:20s}] g150(en_tr_tau)={int(en_df[f'g150_{c}'].sum()):4d} ({100*en_df[f'g150_{c}'].mean():5.1f}%) | "
            f"g150(mimic_tau)={int(en_df[f'g150_mimictau_{c}'].sum()):4d} ({100*en_df[f'g150_mimictau_{c}'].mean():5.1f}%)",
            flush=True,
        )

    out_pq = RUNS_ROOT / "echonext_strata_7concepts.parquet"
    pd.DataFrame(en_df).to_parquet(out_pq, index=False)
    (RUNS_ROOT / "echonext_strata_meta.json").write_text(json.dumps(en_meta_out, indent=2) + "\n", encoding="utf-8")
    print(f"[Step1] Built EchoNext 7-concept strata -> {out_pq} in {time.monotonic()-t0:.1f}s", flush=True)
    return out_pq


def main() -> None:
    assert_test_seal()
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    REPORTS_ROOT.mkdir(parents=True, exist_ok=True)

    amp_path = compute_mimic_amp12()
    mm_cache = extract_mimic_statements_cache()
    _, mimic_meta = build_mimic_strata(amp_path, mm_cache)
    extract_echonext_val_g150_and_strata(mimic_meta)

    assert_test_seal()
    print("[Step1] ALL COMPLETED & TEST SEAL VERIFIED.", flush=True)


if __name__ == "__main__":
    main()
