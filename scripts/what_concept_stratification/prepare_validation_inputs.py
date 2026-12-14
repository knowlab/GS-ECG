#!/usr/bin/env python3
"""Prepare MIMIC-IV-Ext-SHD v2 validation inputs (val.npz, val_seed2026.npz, labels.json, amp.csv).

Strictly accesses ONLY the validation split (never reads any test split inputs or labels).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
STEP1_DIR = Path(__file__).resolve().parent
if str(STEP1_DIR) not in sys.path:
    sys.path.insert(0, str(STEP1_DIR))

from build_strata_mimic import ptp_amplitude
from shd.constants import LABEL_COLUMNS
from shd.utils.paths import get_path

SEEDS = (2026, 2027, 2028)
PAIRS = ((2026, 2027), (2026, 2028), (2027, 2028))
EXPECTED_LONG_10 = [
    "lvef_lte_45_flag",
    "lvwt_gte_13_flag",
    "aortic_stenosis_moderate_or_greater_flag",
    "aortic_regurgitation_moderate_or_greater_flag",
    "mitral_regurgitation_moderate_or_greater_flag",
    "tricuspid_regurgitation_moderate_or_greater_flag",
    "pulmonary_regurgitation_moderate_or_greater_flag",
    "rv_systolic_dysfunction_moderate_or_greater_flag",
    "pericardial_effusion_moderate_large_flag",
    "tr_max_gte_32_flag",
]
SHORT_LABELS = ["LVEF", "LVWT", "AS", "AR", "MR", "TR", "PR", "RV", "EFF", "TRV"]


def prob_to_logit(p: np.ndarray) -> np.ndarray:
    """Convert probabilities in [0, 1] to log-odds logits safely."""
    pc = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc)).astype(np.float32)


def main() -> None:
    assert LABEL_COLUMNS[:10] == EXPECTED_LONG_10, f"Unexpected LABEL_COLUMNS: {LABEL_COLUMNS[:10]}"

    split_dir = get_path("processed", "mimic_iv_ext_shd_splits")
    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    out_dir = runs_dir / "knowledge_step1" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_parquet(split_dir / "mimic_shd_metadata_v2.parquet")
    val_meta = meta[meta["split"] == "val"].sort_values("row_index_in_split").reset_index(drop=True)
    n_val = len(val_meta)
    assert n_val == 7603, f"Expected 7603 val rows, got {n_val}"
    assert np.array_equal(val_meta["row_index_in_split"].to_numpy(), np.arange(n_val))
    study_id = val_meta["ecg_study_id"].astype(str).to_numpy()
    assert len(np.unique(study_id)) == n_val, "Duplicate ecg_study_id in val"

    val_labels = np.load(split_dir / "MIMIC_SHD_val_labels.npy")
    assert val_labels.shape == (n_val, 11), f"Unexpected val_labels shape {val_labels.shape}"
    y = val_labels[:, :10].astype(np.int64)

    expected_idx = np.arange(n_val)
    p_dgr, p_frz, p_gs, p_x2 = [], [], [], []
    for s in SEEDS:
        for model_name, dest in (("DGRNet", p_dgr), ("ECGFounder-Frozen", p_frz)):
            mdir = runs_dir / "p0_core" / f"{model_name}_seed{s}"
            idx = np.load(mdir / "val_indices.npy")
            assert np.array_equal(idx, expected_idx), f"Index mismatch in {mdir}"
            lbl = np.load(mdir / "val_labels.npy")
            assert np.array_equal(lbl[:, :10], y), f"Label mismatch in {mdir}"
            probs = np.load(mdir / "val_probs.npy")[:, :10]
            assert np.isfinite(probs).all()
            dest.append(probs)

        gdir = runs_dir / "p0_fusion" / "GS_ECG" / f"seed{s}" / "cal_grid"
        assert np.array_equal(np.load(gdir / "val_indices.npy"), expected_idx)
        assert np.array_equal(np.load(gdir / "val_labels.npy")[:, :10], y)
        p_gs.append(np.load(gdir / "val_probs.npy")[:, :10])

    for a, b in PAIRS:
        xdir = runs_dir / "p0_fusion" / "DGRNet_x2" / f"seed{a}_seed{b}" / "cal_grid"
        assert np.array_equal(np.load(xdir / "val_indices.npy"), expected_idx)
        assert np.array_equal(np.load(xdir / "val_labels.npy")[:, :10], y)
        p_x2.append(np.load(xdir / "val_probs.npy")[:, :10])

    # Mean across 3 seeds in logit space for S and G; mean calibrated probabilities for GS-ECG and DGRNet_x2
    s_logits_seeds = [prob_to_logit(p) for p in p_dgr]
    g_logits_seeds = [prob_to_logit(p) for p in p_frz]
    s_mean = np.mean(s_logits_seeds, axis=0).astype(np.float32)
    g_mean = np.mean(g_logits_seeds, axis=0).astype(np.float32)
    pgs_mean = np.mean(p_gs, axis=0).astype(np.float32)
    px2_mean = np.mean(p_x2, axis=0).astype(np.float32)

    np.savez(
        out_dir / "val.npz",
        y=y,
        s=s_mean,
        g=g_mean,
        p_gs=pgs_mean,
        p_x2=px2_mean,
        study_id=study_id,
    )
    np.savez(
        out_dir / "val_seed2026.npz",
        y=y,
        s=s_logits_seeds[0],
        g=g_logits_seeds[0],
        p_gs=p_gs[0].astype(np.float32),
        p_x2=p_x2[0].astype(np.float32),
        study_id=study_id,
    )
    (out_dir / "labels.json").write_text(json.dumps(SHORT_LABELS) + "\n", encoding="utf-8")

    # Compute ptp_amplitude in microvolts (val_waveforms stored as (N, 1, 5000, 12) in mV)
    wf = np.load(split_dir / "MIMIC_SHD_val_waveforms.npy", mmap_mode="r")
    assert wf.shape == (n_val, 1, 5000, 12), f"Unexpected waveform shape {wf.shape}"
    amps = np.empty(n_val, dtype=np.float64)
    chunk = 512
    for start in range(0, n_val, chunk):
        end = min(start + chunk, n_val)
        x_uv = np.transpose(wf[start:end, 0, :, :], (0, 2, 1)).astype(np.float64) * 1000.0
        amps[start:end] = ptp_amplitude(x_uv)
    assert np.isfinite(amps).all() and (amps > 0).all()

    amp_df = pd.DataFrame({"study_id": study_id, "amp": amps})
    amp_df.to_csv(out_dir / "amp.csv", index=False)

    print(
        f"PREPARED_VAL_OK n={n_val} labels={SHORT_LABELS} "
        f"amp_uV[min={amps.min():.1f}, p33={np.percentile(amps, 100/3):.1f}, "
        f"med={np.median(amps):.1f}, p67={np.percentile(amps, 200/3):.1f}, max={amps.max():.1f}]"
    )


if __name__ == "__main__":
    main()
