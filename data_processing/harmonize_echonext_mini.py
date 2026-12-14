#!/usr/bin/env python3
"""EchoNext-Mini <-> MIMIC-IV-Ext-SHD physical unit, sampling-rate, tabular, and label harmonization.

Physical unit convention verified against Columbia EchoNext-Mini v1.1.1:
  - EchoNext published waveforms are baseline-wander-removed (250 Hz dual median filter,
    51- and 151-sample windows), lead-clipped to [0.1%, 99.9%] percentiles, and z-scored
    from GE MUSE ADC counts (4.88 uV per ADC count).
  - MIMIC-IV-Ext-SHD waveforms are stored in millivolts (mV) at 500 Hz (5,000 samples)
    and scaled by 1,000.0 -> microvolts (uV) before lead-wise z-scoring using T_expert stats.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.signal
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shd.constants import LABEL_COLUMNS as MIMIC_LABELS
from shd.utils.paths import get_path

MUSE_UV_PER_UNIT = 4.88
EN_TO_11_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11]  # Drops PASP (index 9 in EchoNext 12-label order)


def load_echonext_waveform_norm_params(path: Path | None = None) -> dict[str, Any]:
    """Load the 12-lead Columbia EchoNext-Mini published waveform normalization parameters."""
    if path is not None and Path(path).exists():
        return json.loads(Path(path).read_text(encoding="utf-8"))
    default_manifest = get_path("manifests", "echonext_mini_waveform_norm_params")
    if default_manifest.exists():
        return json.loads(default_manifest.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        f"EchoNext waveform normalization parameters not found at {default_manifest}."
    )


def baseline_wander_removal_250hz(waves_n_1_2500_12: np.ndarray) -> np.ndarray:
    """Two-stage median filter baseline-wander removal at 250 Hz (windows 51 and 151 samples)."""
    x = waves_n_1_2500_12[:, 0, :, :]
    b1 = scipy.signal.medfilt(x, kernel_size=(1, 51, 1))
    b2 = scipy.signal.medfilt(b1, kernel_size=(1, 151, 1))
    return (x - b2)[:, None, :, :].astype(np.float32)


def upsample_2500_to_5000(waves_n_1_2500_12: np.ndarray) -> np.ndarray:
    """Linearly resample (N, 1, 2500, 12) waveforms from 250 Hz to 500 Hz (5,000 samples)."""
    t = torch.from_numpy(np.ascontiguousarray(waves_n_1_2500_12[:, 0, :, :].transpose(0, 2, 1)))
    up = F.interpolate(t, size=5000, mode="linear", align_corners=False)
    return up.numpy().transpose(0, 2, 1)[:, None, :, :].astype(np.float32)


def echonext_to_mimic_inputs(
    en_waveforms_raw: np.ndarray,
    en_metadata: pd.DataFrame,
    mimic_stats: dict[str, Any],
    en_norm_params: dict[str, Any] | None = None,
    *,
    apply_muse_uv_scale: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform EchoNext-Mini arrays into MIMIC-IV-Ext-SHD source-standardized inputs."""
    params = en_norm_params or load_echonext_waveform_norm_params()
    a_mean = np.asarray(params["mean"], dtype=np.float32)
    a_std = np.asarray(params["std"], dtype=np.float32)

    en_muse = en_waveforms_raw.astype(np.float32) * a_std + a_mean
    en_scaled_2500 = en_muse * np.float32(MUSE_UV_PER_UNIT) if apply_muse_uv_scale else en_muse
    en_scaled_5000 = upsample_2500_to_5000(en_scaled_2500)

    m_wmean = np.asarray(mimic_stats["waveform_mean"], dtype=np.float32)
    m_wstd = np.asarray(mimic_stats["waveform_std"], dtype=np.float32)
    w_out = ((en_scaled_5000 - m_wmean) / m_wstd).astype(np.float32)

    sex_bin = (
        en_metadata["sex"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"male": 1.0, "m": 1.0, "1": 1.0, "female": 0.0, "f": 0.0, "0": 0.0})
        .to_numpy(dtype=np.float32)
    )
    raw_tab6 = np.column_stack([
        sex_bin,
        pd.to_numeric(en_metadata["ventricular_rate"], errors="coerce").to_numpy(dtype=np.float32),
        pd.to_numeric(en_metadata["pr_interval"], errors="coerce").to_numpy(dtype=np.float32),
        pd.to_numeric(en_metadata["qrs_duration"], errors="coerce").to_numpy(dtype=np.float32),
        pd.to_numeric(en_metadata["qt_corrected"], errors="coerce").to_numpy(dtype=np.float32),
        pd.to_numeric(en_metadata["age_at_ecg"], errors="coerce").to_numpy(dtype=np.float32),
    ])
    m_tmed = np.asarray(mimic_stats["tabular_median"], dtype=np.float32)
    m_tmean = np.asarray(mimic_stats["tabular_mean"], dtype=np.float32)
    m_tstd = np.asarray(mimic_stats["tabular_std"], dtype=np.float32)
    t_out = ((np.where(np.isnan(raw_tab6), m_tmed, raw_tab6) - m_tmean) / m_tstd).astype(np.float32)
    return w_out, t_out


def mimic_to_echonext_waveforms(
    mimic_waveforms_mv: np.ndarray,
    en_norm_params: dict[str, Any] | None = None,
) -> np.ndarray:
    """Convert MIMIC 500 Hz millivolt waveforms (N, 1, 5000, 12) to EchoNext-Mini 250 Hz format."""
    params = en_norm_params or load_echonext_waveform_norm_params()
    muse_250 = mimic_waveforms_mv[:, :, ::2, :].astype(np.float32) * np.float32(1000.0 / MUSE_UV_PER_UNIT)
    bw_removed = baseline_wander_removal_250hz(muse_250)
    lo = np.asarray(params["lowerbound"], dtype=np.float32).reshape(1, 1, 1, 12)
    hi = np.asarray(params["upperbound"], dtype=np.float32).reshape(1, 1, 1, 12)
    mean = np.asarray(params["mean"], dtype=np.float32).reshape(1, 1, 1, 12)
    std = np.asarray(params["std"], dtype=np.float32).reshape(1, 1, 1, 12)
    return ((np.clip(bw_removed, lo, hi) - mean) / std).astype(np.float32)


def harmonized_labels_from_echonext_metadata(meta_df: pd.DataFrame) -> np.ndarray:
    """Build harmonized 11-label binary matrix (10 shared findings + OR composite SHD without PASP)."""
    comp10 = MIMIC_LABELS[:-1]
    y10 = meta_df[comp10].to_numpy(dtype=np.float32)
    y_shd = np.max(y10, axis=1, keepdims=True)
    return np.concatenate([y10, y_shd], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify EchoNext-Mini harmonization assets (non-test only).")
    parser.add_argument(
        "--echonext-dir",
        type=Path,
        default=get_path("processed", "echonext_mini"),
        help="Path to processed EchoNext-Mini split directory.",
    )
    parser.add_argument("--split", choices=("train", "val"), default="val")
    args = parser.parse_args()

    params = load_echonext_waveform_norm_params()
    meta_path = args.echonext_dir / "echonext_metadata_100k.csv"
    meta = pd.read_csv(meta_path)
    sub = meta[meta["split"] == args.split].reset_index(drop=True)
    y11 = harmonized_labels_from_echonext_metadata(sub)
    wav_path = args.echonext_dir / f"EchoNext_{args.split}_waveforms.npy"
    wav = np.load(wav_path, mmap_mode="r")
    print(
        f"[EchoNext Harmonization Check] split={args.split} rows={len(sub):,} "
        f"waveforms={wav.shape} harmonized_labels={y11.shape} "
        f"shd_prev={100.0 * float(y11[:, -1].mean()):.2f}% "
        f"norm_leads={len(params['mean'])}"
    )


if __name__ == "__main__":
    main()
