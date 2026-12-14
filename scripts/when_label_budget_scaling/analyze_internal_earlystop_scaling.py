#!/usr/bin/env python3
"""Analyze Module C: Strict n-internal validation & early-stopping audit vs external val early-stopping oracle."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.when_label_budget_scaling.analyze_scaling_curves import _logit_equal, _safe_calibrate, _safe_grid_alpha
from shd.constants import LABEL_COLUMNS
from shd.data.test_guard import verify_test_locks
from shd.experiments.echonext_budget import apply_fusion, calibrated
from shd.experiments.echonext_calgrid_bce import equal_patient_weights
from shd.utils.paths import get_path
from shd.protocol.metrics_and_bootstrap import (
    eval_member_bootstrap,
    generate_patient_seed_draws,
    summarize_ci,
)

K = len(LABEL_COLUMNS)
BUDGET_DRAWS_FOLD0 = {100: 5, 300: 5, 1000: 3, 3000: 3}
BUDGET_DRAWS_CV5 = {100: 5, 300: 5, 1000: 3}


def _assemble_strict_oof(draw_dir: Path, tag: str, expected_rows: np.ndarray, expected_y: np.ndarray) -> np.ndarray:
    idx_parts, y_parts, p_parts = [], [], []
    for f in range(5):
        fdir = draw_dir / f"fold{f}" / tag
        idx_parts.append(np.load(fdir / "oof_indices.npy"))
        y_parts.append(np.load(fdir / "oof_labels.npy"))
        p_parts.append(np.load(fdir / "oof_probs.npy"))
    all_idx = np.concatenate(idx_parts, axis=0)
    all_y = np.concatenate(y_parts, axis=0)
    all_p = np.concatenate(p_parts, axis=0)
    order = np.argsort(all_idx)
    all_idx, all_y, all_p = all_idx[order], all_y[order], all_p[order]
    np.testing.assert_array_equal(all_idx, np.sort(expected_rows))
    np.testing.assert_array_equal(all_y, expected_y)
    assert np.isfinite(all_p).all()
    return all_p


def main() -> None:
    locks_dir = get_path("checkpoints", "governance_locks")
    verify_test_locks(locks_dir)

    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    m_dir = runs_dir / "manifests"
    t1_dir = runs_dir / "track1_low_data"
    t1_mdir = t1_dir / "manifests"
    s_root = runs_dir / "track1_strict_internal"
    rep_dir = get_path("results", "root") / "track1_low_data"
    rep_dir.mkdir(parents=True, exist_ok=True)

    train_map = pd.read_csv(m_dir / "train_row_map.csv", usecols=["row_index_in_split", "patient_key"], dtype={"patient_key": str})
    train_labels = np.load(m_dir / "train_labels.npy")
    val_idx = np.load(m_dir / "val_indices.npy")
    val_y = np.load(m_dir / "val_labels.npy")[val_idx]

    metric_rows, gap_rows = [], []

    for n, nd in BUDGET_DRAWS_FOLD0.items():
        pc, sc = generate_patient_seed_draws(len(val_y), n_boot=1000, n_seeds=nd, seed=2026)

        strict_p: dict[str, list[np.ndarray]] = {m: [] for m in ("S", "S2", "G_echo", "G_FT", "S_x2_raw_equal", "GS_raw_equal", "GS_logit_equal")}
        if n in (300, 1000):
            strict_p["S_tiny"] = []
            strict_p["GS_tiny_raw_equal"] = []
        oracle_p: dict[str, list[np.ndarray]] = {k: [] for k in strict_p}
        cv5_p: dict[str, list[np.ndarray]] = {}
        if n in BUDGET_DRAWS_CV5:
            cv5_p = {m: [] for m in ("S_cv5", "G_echo_cv5", "GS_cv5_raw_equal", "GS_cv5_logit_equal", "GS_cv5_cal_grid_oof")}

        for d in range(nd):
            f0 = s_root / f"n{n}_draw{d}" / "fold0"
            o_d = t1_dir / f"n{n}_draw{d}"

            def _hv(p: Path) -> np.ndarray:
                arr = np.load(p)
                assert arr.shape == val_y.shape and np.isfinite(arr).all()
                return arr

            ps = _hv(f0 / "S" / "heldout_val_probs.npy")
            ps2 = _hv(f0 / "S2" / "heldout_val_probs.npy")
            pg = _hv(f0 / "G_echo" / "heldout_val_probs.npy")
            pft = _hv(f0 / "G_FT" / "heldout_val_probs.npy")
            strict_p["S"].append(ps)
            strict_p["S2"].append(ps2)
            strict_p["G_echo"].append(pg)
            strict_p["G_FT"].append(pft)
            strict_p["S_x2_raw_equal"].append((0.5 * ps + 0.5 * ps2).astype(np.float32))
            strict_p["GS_raw_equal"].append((0.5 * pg + 0.5 * ps).astype(np.float32))
            strict_p["GS_logit_equal"].append(_logit_equal(pg, ps))

            ops = _hv(o_d / "S" / "val_probs.npy")
            ops2 = _hv(o_d / "S2" / "val_probs.npy")
            opg = _hv(o_d / "G_echo" / "val_probs.npy")
            opft = _hv(o_d / "G_FT" / "val_probs.npy")
            oracle_p["S"].append(ops)
            oracle_p["S2"].append(ops2)
            oracle_p["G_echo"].append(opg)
            oracle_p["G_FT"].append(opft)
            oracle_p["S_x2_raw_equal"].append((0.5 * ops + 0.5 * ops2).astype(np.float32))
            oracle_p["GS_raw_equal"].append((0.5 * opg + 0.5 * ops).astype(np.float32))
            oracle_p["GS_logit_equal"].append(_logit_equal(opg, ops))

            if n in (300, 1000):
                pst = _hv(f0 / "size_DGRNet-tiny" / "heldout_val_probs.npy")
                strict_p["S_tiny"].append(pst)
                strict_p["GS_tiny_raw_equal"].append((0.5 * pg + 0.5 * pst).astype(np.float32))
                opst = _hv(o_d / "size_DGRNet-tiny" / "val_probs.npy")
                oracle_p["S_tiny"].append(opst)
                oracle_p["GS_tiny_raw_equal"].append((0.5 * opg + 0.5 * opst).astype(np.float32))

            if n in BUDGET_DRAWS_CV5:
                draw_s = s_root / f"n{n}_draw{d}"
                rows = np.sort(np.load(t1_mdir / f"n{n}_draw{d}_indices.npy").astype(np.int64))
                y_oof = train_labels[rows]
                pk_oof = train_map.iloc[rows]["patient_key"].to_numpy()
                w_oof = equal_patient_weights(pk_oof)

                ps_cv5 = np.mean([_hv(draw_s / f"fold{f}" / "S" / "heldout_val_probs.npy") for f in range(5)], axis=0).astype(np.float32)
                pg_cv5 = np.mean([_hv(draw_s / f"fold{f}" / "G_echo" / "heldout_val_probs.npy") for f in range(5)], axis=0).astype(np.float32)

                oof_s = _assemble_strict_oof(draw_s, "S", rows, y_oof)
                oof_g = _assemble_strict_oof(draw_s, "G_echo", rows, y_oof)
                c_g, _ = _safe_calibrate(oof_g, y_oof, w_oof, pk_oof)
                c_s, _ = _safe_calibrate(oof_s, y_oof, w_oof, pk_oof)
                al_gs, _ = _safe_grid_alpha(y_oof, calibrated(oof_g, c_g), calibrated(oof_s, c_s), w_oof, pk_oof)

                cv5_p["S_cv5"].append(ps_cv5)
                cv5_p["G_echo_cv5"].append(pg_cv5)
                cv5_p["GS_cv5_raw_equal"].append((0.5 * pg_cv5 + 0.5 * ps_cv5).astype(np.float32))
                cv5_p["GS_cv5_logit_equal"].append(_logit_equal(pg_cv5, ps_cv5))
                cv5_p["GS_cv5_cal_grid_oof"].append(
                    apply_fusion(pg_cv5, ps_cv5, {"kind": "probability", "calibration": True, "A_calibration": c_g, "C_calibration": c_s, "alpha": al_gs.tolist()})
                )

        res_strict = {}
        for mname, plist in strict_p.items():
            res = eval_member_bootstrap(val_y, plist, pc, sc)
            res_strict[mname] = res
            ci_ap = summarize_ci(res["boot_combined"][:, 2 * K + 1])
            metric_rows.append({
                "n_patients": n, "protocol": "strict_fold0_80_20", "method": mname,
                "mean_auprc": float(res["point_mean"][2 * K + 1]), "mean_auprc_lo": ci_ap["ci95_low"], "mean_auprc_hi": ci_ap["ci95_high"],
                "mean_auroc": float(res["point_mean"][2 * K]), "shd_auprc": float(res["point_mean"][2 * K - 1]), "shd_auroc": float(res["point_mean"][K - 1]),
            })

        for mname, plist in oracle_p.items():
            res_o = eval_member_bootstrap(val_y, plist, pc, sc)
            res_s = res_strict[mname]
            gap_ap = float(res_o["point_mean"][2 * K + 1] - res_s["point_mean"][2 * K + 1])
            ci_g = summarize_ci(res_o["boot_combined"][:, 2 * K + 1] - res_s["boot_combined"][:, 2 * K + 1])
            gap_au = float(res_o["point_mean"][2 * K] - res_s["point_mean"][2 * K])
            gap_rows.append({
                "n_patients": n, "method": mname,
                "oracle_val_stop_auprc": float(res_o["point_mean"][2 * K + 1]),
                "strict_fold0_auprc": float(res_s["point_mean"][2 * K + 1]),
                "optimism_gap_auprc": gap_ap, "gap_lo": ci_g["ci95_low"], "gap_hi": ci_g["ci95_high"],
                "oracle_val_stop_auroc": float(res_o["point_mean"][2 * K]),
                "strict_fold0_auroc": float(res_s["point_mean"][2 * K]),
                "optimism_gap_auroc": gap_au,
            })

        for mname, plist in cv5_p.items():
            res = eval_member_bootstrap(val_y, plist, pc, sc)
            ci_ap = summarize_ci(res["boot_combined"][:, 2 * K + 1])
            metric_rows.append({
                "n_patients": n, "protocol": "strict_cv5_ensemble", "method": mname,
                "mean_auprc": float(res["point_mean"][2 * K + 1]), "mean_auprc_lo": ci_ap["ci95_low"], "mean_auprc_hi": ci_ap["ci95_high"],
                "mean_auroc": float(res["point_mean"][2 * K]), "shd_auprc": float(res["point_mean"][2 * K - 1]), "shd_auroc": float(res["point_mean"][K - 1]),
            })

    df_m = pd.DataFrame(metric_rows)
    df_g = pd.DataFrame(gap_rows)
    df_m.to_csv(rep_dir / "strict_internal_val_metrics.csv", index=False)
    df_g.to_csv(rep_dir / "oracle_vs_strict_earlystop_gap.csv", index=False)

    lines = [
        "# Track 1 Strict Closed-Loop Audit: In-Sample Normalization and Internal 0.2n Early Stopping (Zero External Val Leakage)",
        "",
        "> **Protocol**: Removes global `T_expert` normalization and external 7,603-patient `val` early-stopping oracle; each fold computes normalization strictly on its `0.8n` training patients, monitors early stopping on its internal `0.2n` validation patients, and evaluates once on external `val` (7,603) while keeping `test` sealed.",
        "",
        "## 1. External Validation Early-Stopping Optimism Audit (Oracle val stop - Strict 80/20 internal)",
        "",
        "| n (patients) | Method | Oracle Val Stop AUPRC | Strict 0.2n Stop AUPRC | Optimism Gap Delta [95% CI] |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    for _, r in df_g.iterrows():
        lines.append(
            f"| {int(r['n_patients'])} | `{r['method']}` | {r['oracle_val_stop_auprc']:.5f} | {r['strict_fold0_auprc']:.5f} | "
            f"{r['optimism_gap_auprc']:+.5f} [{r['gap_lo']:+.5f}, {r['gap_hi']:+.5f}] |"
        )

    lines += [
        "",
        "## 2. Leakage-Free 5-Fold Internal Cross-Validation Ensemble (`strict_cv5_ensemble`)",
        "",
        "| n (patients) | Method | Macro AUPRC [95% CI] | Macro AUROC | SHD AUPRC |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    for _, r in df_m[df_m["protocol"] == "strict_cv5_ensemble"].iterrows():
        lines.append(
            f"| {int(r['n_patients'])} | `{r['method']}` | {r['mean_auprc']:.5f} [{r['mean_auprc_lo']:+.5f}, {r['mean_auprc_hi']:+.5f}] | "
            f"{r['mean_auroc']:.5f} | {r['shd_auprc']:.5f} |"
        )

    lines += [
        "",
        f"Full CSVs: [strict_internal_val_metrics.csv](file://{rep_dir / 'strict_internal_val_metrics.csv'}) and [oracle_vs_strict_earlystop_gap.csv](file://{rep_dir / 'oracle_vs_strict_earlystop_gap.csv'}).",
    ]
    (rep_dir / "REPORT_track1_strict_internal_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    verify_test_locks(locks_dir)
    print(f"Completed Strict Internal Audit -> {rep_dir / 'REPORT_track1_strict_internal_audit.md'}", flush=True)


if __name__ == "__main__":
    main()
