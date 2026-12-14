#!/usr/bin/env python3
"""Read-only validation-split extraction for Reviewer Task 4 tables (ZERO test access).

Reads ONLY MIMIC-IV-Ext-SHD v2 validation labels (n = 7,603, 1 ECG/patient) and saved
val_probs.npy arrays via checkpoints/mimic_shd_v2_runs, then computes B = 4,000 shared
joint patient-by-seed bootstrap CIs and paired contrasts.

Outputs:
  - results/full_scale_benchmark/mimic_iv_ext_shd_validation_per_seed.csv
  - results/full_scale_benchmark/mimic_iv_ext_shd_validation_random_init_contrasts.csv
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shd.constants import LABEL_COLUMNS, SHD_LABEL_IDX
from shd.utils.paths import get_path
from shd.protocol.metrics_and_bootstrap import (
    eval_member_bootstrap,
    generate_patient_seed_draws,
    summarize_ci,
)

SEEDS = (2026, 2027, 2028)
PAIRS = ((2026, 2027), (2026, 2028), (2027, 2028))
K = len(LABEL_COLUMNS)

METRIC_COLS = {
    "mean_auprc": 2 * K + 1,
    "mean_auroc": 2 * K,
    "shd_auprc": K + SHD_LABEL_IDX,
    "shd_auroc": SHD_LABEL_IDX,
}


def _assert_no_test_path(path: Path) -> None:
    if "test" in path.name.lower():
        raise PermissionError(f"STRICT ZERO-TEST GUARD blocked access to: {path}")


def _test_log_seal() -> tuple[int, str]:
    log_path = get_path("checkpoints", "governance_locks") / "TEST_ACCESS_LOG.jsonl"
    raw = log_path.read_bytes()
    return len(raw.decode("utf-8").splitlines()), hashlib.sha256(raw).hexdigest()


def _boot_p_two_sided(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    v = arr[np.isfinite(arr)]
    n = len(v)
    if n == 0:
        return float("nan")
    p_lo = float(np.mean(v <= 0.0))
    p_hi = float(np.mean(v >= 0.0))
    return float(max(1.0 / (n + 1.0), min(1.0, 2.0 * min(p_lo, p_hi))))


def _load_val_probs(path: Path, expected_shape: tuple[int, int]) -> np.ndarray:
    _assert_no_test_path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing validation prediction file: {path}")
    arr = np.load(path, allow_pickle=False).astype(np.float64)
    if arr.shape != expected_shape:
        raise ValueError(f"Unexpected shape for {path}: got {arr.shape}, expected {expected_shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite probabilities in {path}")
    return arr


def _eval_with_member_boot(
    labels: np.ndarray,
    probs_list: list[np.ndarray],
    patient_counts: np.ndarray,
    seed_counts: np.ndarray,
    *,
    is_pair_ensemble: bool = False,
) -> dict[str, Any]:
    """Compute per-member bootstrap matrices AND combined joint patient-by-seed bootstrap."""
    from shd.experiments.reviewer_multiseed import dependent_pair_metrics, mixed_seed_metrics
    from shd.protocol.metrics_and_bootstrap import DISTINCT_PAIRS, prepare_ranks, weighted_rank_metrics

    n_members = len(probs_list)
    n_boot = patient_counts.shape[0]
    ones = np.ones(labels.shape[0], dtype=np.float64)

    member_point = np.full((n_members, 2 * K + 2), np.nan, dtype=np.float64)
    member_boot = np.full((n_members, n_boot, 2 * K + 2), np.nan, dtype=np.float64)

    for m_idx, p in enumerate(probs_list):
        ranks = prepare_ranks(labels, p)
        a0, p0, ma0, mp0 = weighted_rank_metrics(ranks, ones)
        member_point[m_idx] = np.concatenate([a0, p0, [ma0, mp0]])
        for b in range(n_boot):
            ab, pb, mab, mpb = weighted_rank_metrics(ranks, patient_counts[b])
            member_boot[m_idx, b] = np.concatenate([ab, pb, [mab, mpb]])

    if is_pair_ensemble:
        boot_combined = dependent_pair_metrics(member_boot, DISTINCT_PAIRS, seed_counts)
    else:
        boot_combined = mixed_seed_metrics(member_boot, seed_counts)

    point_mean = np.mean(member_point, axis=0)
    point_sd = np.std(member_point, axis=0, ddof=1)
    return {
        "member_point": member_point,
        "member_boot": member_boot,
        "point_mean": point_mean,
        "point_sd": point_sd,
        "boot_combined": boot_combined,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "full_scale_benchmark",
    )
    args = parser.parse_args()

    seal_before = _test_log_seal()

    manifests_dir = get_path("processed", "mimic_iv_ext_shd_manifests")
    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")

    val_labels_path = manifests_dir / "val_labels.npy"
    _assert_no_test_path(val_labels_path)
    val_labels = np.load(val_labels_path, allow_pickle=False).astype(np.float64)
    if val_labels.shape != (7603, K):
        raise ValueError(f"Expected val_labels shape (7603, {K}), got {val_labels.shape}")

    expected_shape = (7603, K)
    p0c = runs_dir / "p0_core"
    p1a = runs_dir / "p1_ablations"
    p0f = runs_dir / "p0_fusion"

    model_specs: list[tuple[str, list[str], list[np.ndarray], bool]] = [
        (
            "DGRNet",
            [f"seed{s}" for s in SEEDS],
            [_load_val_probs(p0c / f"DGRNet_seed{s}" / "val_probs.npy", expected_shape) for s in SEEDS],
            False,
        ),
        (
            "ECGFounder-Frozen",
            [f"seed{s}" for s in SEEDS],
            [_load_val_probs(p0c / f"ECGFounder-Frozen_seed{s}" / "val_probs.npy", expected_shape) for s in SEEDS],
            False,
        ),
        (
            "ECGFounder-FT",
            [f"seed{s}" for s in SEEDS],
            [_load_val_probs(p0c / f"ECGFounder-FT_seed{s}" / "val_probs.npy", expected_shape) for s in SEEDS],
            False,
        ),
        (
            "Net1D-RandomInit",
            [f"seed{s}" for s in SEEDS],
            [_load_val_probs(p1a / f"Net1D-RandomInit_seed{s}" / "val_probs.npy", expected_shape) for s in SEEDS],
            False,
        ),
        (
            "DGRNet_x2",
            [f"seed{a}_seed{b}" for a, b in PAIRS],
            [_load_val_probs(p0f / "DGRNet_x2" / f"seed{a}_seed{b}" / "cal_grid" / "val_probs.npy", expected_shape) for a, b in PAIRS],
            True,
        ),
        (
            "G+S fusion",
            [f"seed{s}" for s in SEEDS],
            [_load_val_probs(p0f / "GS_ECG" / f"seed{s}" / "cal_grid" / "val_probs.npy", expected_shape) for s in SEEDS],
            False,
        ),
    ]

    patient_counts, seed_counts = generate_patient_seed_draws(
        len(val_labels), n_boot=args.n_boot, n_seeds=len(SEEDS), seed=args.seed
    )

    results: dict[str, dict[str, Any]] = {}
    rows_4_1: list[dict[str, Any]] = []

    for model_name, member_names, probs_list, is_pair in model_specs:
        res = _eval_with_member_boot(
            val_labels,
            probs_list,
            patient_counts,
            seed_counts,
            is_pair_ensemble=is_pair,
        )
        results[model_name] = res

        # Per-seed / per-pair rows
        for m_idx, member_id in enumerate(member_names):
            row: dict[str, Any] = {
                "model": model_name,
                "row_type": "per_seed",
                "member": member_id,
                "split": "val",
                "n_val_patients": len(val_labels),
                "n_boot": args.n_boot,
            }
            for m_key, c_idx in METRIC_COLS.items():
                pt = float(res["member_point"][m_idx, c_idx])
                ci = summarize_ci(res["member_boot"][m_idx, :, c_idx])
                row[m_key] = pt
                row[f"{m_key}_sd"] = np.nan
                row[f"{m_key}_mean_pm_sd"] = f"{pt:.5f}"
                row[f"{m_key}_ci95_low"] = ci["ci95_low"]
                row[f"{m_key}_ci95_high"] = ci["ci95_high"]
            rows_4_1.append(row)

        # 3-seed summary row with joint patient-by-seed bootstrap 95% CIs
        s_row: dict[str, Any] = {
            "model": model_name,
            "row_type": "three_seed_summary",
            "member": "3-seed_mean_sd",
            "split": "val",
            "n_val_patients": len(val_labels),
            "n_boot": args.n_boot,
        }
        for m_key, c_idx in METRIC_COLS.items():
            mu = float(res["point_mean"][c_idx])
            sd = float(res["point_sd"][c_idx])
            ci = summarize_ci(res["boot_combined"][:, c_idx])
            s_row[m_key] = mu
            s_row[f"{m_key}_sd"] = sd
            s_row[f"{m_key}_mean_pm_sd"] = f"{mu:.5f} +/- {sd:.5f}"
            s_row[f"{m_key}_ci95_low"] = ci["ci95_low"]
            s_row[f"{m_key}_ci95_high"] = ci["ci95_high"]
        rows_4_1.append(s_row)

    # Table 4.2: Paired contrasts (Net1D-RandomInit vs ECGFounder-FT vs DGRNet)
    contrasts = [
        ("Net1D-RandomInit - ECGFounder-FT", "Net1D-RandomInit", "ECGFounder-FT"),
        ("DGRNet - Net1D-RandomInit", "DGRNet", "Net1D-RandomInit"),
        ("DGRNet - ECGFounder-FT", "DGRNet", "ECGFounder-FT"),
    ]
    rows_4_2: list[dict[str, Any]] = []
    for cname, mod_a, mod_b in contrasts:
        ra, rb = results[mod_a], results[mod_b]
        for m_key, c_idx in METRIC_COLS.items():
            seed_deltas = []
            for s_idx, seed_val in enumerate(SEEDS):
                pa = float(ra["member_point"][s_idx, c_idx])
                pb = float(rb["member_point"][s_idx, c_idx])
                d_pt = pa - pb
                seed_deltas.append(d_pt)
                d_boot = ra["member_boot"][s_idx, :, c_idx] - rb["member_boot"][s_idx, :, c_idx]
                ci = summarize_ci(d_boot)
                p_val = _boot_p_two_sided(d_boot)
                rows_4_2.append({
                    "contrast": cname,
                    "model_a": mod_a,
                    "model_b": mod_b,
                    "metric": m_key,
                    "row_type": "per_seed",
                    "member": f"seed{seed_val}",
                    "split": "val",
                    "n_val_patients": len(val_labels),
                    "n_boot": args.n_boot,
                    "model_a_value": pa,
                    "model_b_value": pb,
                    "delta": d_pt,
                    "delta_sd": np.nan,
                    "ci95_low": ci["ci95_low"],
                    "ci95_high": ci["ci95_high"],
                    "ci90_low": ci["ci90_low"],
                    "ci90_high": ci["ci90_high"],
                    "p_two_sided": p_val,
                    "within_pm0005_ci90": bool(
                        ci["ci90_low"] is not None and ci["ci90_low"] >= -0.005 and ci["ci90_high"] <= 0.005
                    ),
                })

            # 3-seed joint patient-by-seed bootstrap contrast
            pa_mean = float(ra["point_mean"][c_idx])
            pb_mean = float(rb["point_mean"][c_idx])
            d_mean = pa_mean - pb_mean
            d_sd = float(np.std(seed_deltas, ddof=1))
            d_boot_joint = ra["boot_combined"][:, c_idx] - rb["boot_combined"][:, c_idx]
            ci_j = summarize_ci(d_boot_joint)
            p_j = _boot_p_two_sided(d_boot_joint)
            rows_4_2.append({
                "contrast": cname,
                "model_a": mod_a,
                "model_b": mod_b,
                "metric": m_key,
                "row_type": "three_seed_summary",
                "member": "3-seed_joint_bootstrap",
                "split": "val",
                "n_val_patients": len(val_labels),
                "n_boot": args.n_boot,
                "model_a_value": pa_mean,
                "model_b_value": pb_mean,
                "delta": d_mean,
                "delta_sd": d_sd,
                "ci95_low": ci_j["ci95_low"],
                "ci95_high": ci_j["ci95_high"],
                "ci90_low": ci_j["ci90_low"],
                "ci90_high": ci_j["ci90_high"],
                "p_two_sided": p_j,
                "within_pm0005_ci90": bool(
                    ci_j["ci90_low"] is not None and ci_j["ci90_low"] >= -0.005 and ci_j["ci90_high"] <= 0.005
                ),
            })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_4_1 = args.out_dir / "mimic_iv_ext_shd_validation_per_seed.csv"
    out_4_2 = args.out_dir / "mimic_iv_ext_shd_validation_random_init_contrasts.csv"
    pd.DataFrame(rows_4_1).to_csv(out_4_1, index=False)
    pd.DataFrame(rows_4_2).to_csv(out_4_2, index=False)

    seal_after = _test_log_seal()
    if seal_before != seal_after:
        raise RuntimeError(f"TEST_ACCESS_LOG.jsonl changed during val extraction! {seal_before} != {seal_after}")

    print(f"[OK] Wrote {out_4_1} ({len(rows_4_1)} rows)")
    print(f"[OK] Wrote {out_4_2} ({len(rows_4_2)} rows)")
    print(f"[SEAL VERIFIED] TEST_ACCESS_LOG.jsonl unchanged: lines={seal_after[0]}, sha256={seal_after[1]}")


if __name__ == "__main__":
    main()
