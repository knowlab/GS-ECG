#!/usr/bin/env python3
"""Analyze Module D deconfounded Track 2 controls and append Section III to REPORT_track2_label_allocation.md."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.which_deployment_and_transfer.analyze_allocation_results import RARE4_POS
from scripts.which_deployment_and_transfer.prepare_deconfounded_allocation_manifests import DECONFOUNDED_STRATEGIES
from shd.constants import LABEL_COLUMNS, SHD_LABEL_IDX
from shd.data.test_guard import verify_test_locks
from shd.utils.paths import get_path
from shd.protocol.metrics_and_bootstrap import (
    calibration_metrics,
    eval_member_bootstrap,
    generate_patient_seed_draws,
    summarize_ci,
)

K = len(LABEL_COLUMNS)
BUDGET_DRAWS = {300: 5, 1000: 3}
REFS = (
    ("random_all_ecg", "baseline", "random_all_ecg"),
    ("random_1ecg", "prospective_echo_free", "random_1ecg"),
    ("random_upto3ecg", "prospective_echo_free", "random_upto3ecg"),
)


def main() -> None:
    locks_dir = get_path("checkpoints", "governance_locks")
    verify_test_locks(locks_dir)

    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    m_dir = runs_dir / "manifests"
    t1_dir = runs_dir / "track1_low_data"
    t2_dir = runs_dir / "track2_allocation"
    t2d_dir = runs_dir / "track2_deconfounded"
    rep_dir = get_path("results", "root") / "track2_allocation"
    rep_dir.mkdir(parents=True, exist_ok=True)

    val_idx = np.load(m_dir / "val_indices.npy")
    val_y = np.load(m_dir / "val_labels.npy")[val_idx]

    y_old = pd.read_csv(t2_dir / "manifests" / "allocation_cohort_yield_per_draw.csv")
    y_new = pd.read_csv(t2d_dir / "manifests" / "deconfounded_cohort_yield_per_draw.csv")
    yield_all = pd.concat([y_old, y_new], ignore_index=True)

    all_strats = [
        ("random_all_ecg", "baseline", t1_dir),
        ("random_1ecg", "prospective_echo_free", t2_dir),
        ("random_upto3ecg", "prospective_echo_free", t2_dir),
        ("g150_phenotype_stratified", "prospective_echo_free", t2_dir),
        ("g_embed_kmeans_coverage", "prospective_echo_free", t2_dir),
        ("tab6_clinical_all_ecg", "zero_G_tabular_control", t2d_dir),
        ("tab6_kmeans_all_ecg", "zero_G_tabular_control", t2d_dir),
        ("g150_1ecg_strict", "strict_1ecg_deconfounded", t2d_dir),
        ("g_embed_1ecg_strict", "strict_1ecg_deconfounded", t2d_dir),
        ("g150_1ecg_upto3ecg", "upto3ecg_deconfounded", t2d_dir),
        ("g_embed_1ecg_upto3ecg", "upto3ecg_deconfounded", t2d_dir),
    ]

    summary_rows = []
    ap_rare_cols = [K + j for j in RARE4_POS]
    for n, nd in BUDGET_DRAWS.items():
        pc, sc = generate_patient_seed_draws(len(val_y), n_boot=1000, n_seeds=nd, seed=2026)
        res_cache = {}
        cal_cache = {}
        for st, tier, root_d in all_strats:
            ps_l, pg_l, pgs_l = [], [], []
            for d in range(nd):
                base = (root_d / f"n{n}_draw{d}") if st == "random_all_ecg" else (root_d / f"N{n}_{st}_draw{d}")
                ps = np.load(base / "S" / "val_probs.npy")
                pg = np.load(base / "G_echo" / "val_probs.npy")
                assert ps.shape == val_y.shape and np.isfinite(ps).all()
                assert pg.shape == val_y.shape and np.isfinite(pg).all()
                ps_l.append(ps)
                pg_l.append(pg)
                pgs_l.append((0.5 * pg + 0.5 * ps).astype(np.float32))
            for mname, plist in (("S", ps_l), ("G_echo", pg_l), ("GS_raw_equal", pgs_l)):
                res_cache[(st, mname)] = eval_member_bootstrap(val_y, plist, pc, sc)
                cals = [calibration_metrics(val_y[:, SHD_LABEL_IDX], p[:, SHD_LABEL_IDX]) for p in plist]
                cal_cache[(st, mname)] = (
                    float(np.mean([c["brier"] for c in cals])),
                    float(np.mean([c["cal_slope"] for c in cals])),
                )

        # Matched baseline lookup per tier
        for st, tier, _ in all_strats:
            if st in {"g150_1ecg_strict", "g_embed_1ecg_strict"}:
                matched_ref = "random_1ecg"
            elif st in {"g150_1ecg_upto3ecg", "g_embed_1ecg_upto3ecg"}:
                matched_ref = "random_upto3ecg"
            else:
                matched_ref = "random_all_ecg"
            ys = yield_all[(yield_all["N_patients"] == n) & (yield_all["strategy"] == st)]
            mean_ecgs = float(ys["n_ecgs"].mean())
            mean_shd = float(ys["pt_pos_shd_moderate_or_greater_flag"].mean())
            mean_r4 = float(ys["rare4_any_pos_patients"].mean())
            for mname in ("S", "G_echo", "GS_raw_equal"):
                res = res_cache[(st, mname)]
                ref_all = res_cache[("random_all_ecg", mname)]
                ref_match = res_cache[(matched_ref, mname)]
                d_all = float(res["point_mean"][2 * K + 1] - ref_all["point_mean"][2 * K + 1])
                ci_all = summarize_ci(res["boot_combined"][:, 2 * K + 1] - ref_all["boot_combined"][:, 2 * K + 1])
                d_m = float(res["point_mean"][2 * K + 1] - ref_match["point_mean"][2 * K + 1])
                ci_m = summarize_ci(res["boot_combined"][:, 2 * K + 1] - ref_match["boot_combined"][:, 2 * K + 1])
                r4_ap = float(np.mean(res["point_mean"][ap_rare_cols]))
                brier, slope = cal_cache[(st, mname)]
                summary_rows.append({
                    "N_patients": n, "strategy": st, "tier": tier, "matched_ecg_ref": matched_ref, "model": mname,
                    "mean_ecgs": mean_ecgs, "mean_shd_pos_pts": mean_shd, "mean_rare4_pos_pts": mean_r4,
                    "mean_auprc": float(res["point_mean"][2 * K + 1]),
                    "delta_vs_random_all": d_all, "delta_all_lo": ci_all["ci95_low"], "delta_all_hi": ci_all["ci95_high"],
                    "delta_vs_matched_ref": d_m, "delta_matched_lo": ci_m["ci95_low"], "delta_matched_hi": ci_m["ci95_high"],
                    "rare4_auprc": r4_ap, "mean_auroc": float(res["point_mean"][2 * K]),
                    "shd_auprc": float(res["point_mean"][2 * K - 1]), "shd_brier": brier, "shd_cal_slope": slope,
                })

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(rep_dir / "deconfounded_allocation_summary.csv", index=False)
    yield_agg = y_new.groupby(["N_patients", "strategy", "tier"], as_index=False).mean(numeric_only=True)
    yield_agg.to_csv(rep_dir / "deconfounded_cohort_yield.csv", index=False)

    # Update REPORT_track2_label_allocation.md idempotently (preserve Sections 1 & 2, replace/append Section 3)
    rep_path = rep_dir / "REPORT_track2_label_allocation.md"
    orig_text = rep_path.read_text(encoding="utf-8")
    marker = "\n## 3. Deconfounded Controls"
    if marker in orig_text:
        orig_text = orig_text[: orig_text.index(marker)].rstrip() + "\n"

    sec3 = [
        "",
        "## 3. Deconfounded Controls (Clinical-Only Stratification & Baseline Single-ECG Patient Selection)",
        "",
        "> **Control Design**: To separate repeated-ECG confounding from true patient-selection gain and compare against non-DL clinical baselines (`tab6_*`), six symmetric controls compare single-baseline-ECG selection (`*_1ecg_strict`, `*_1ecg_upto3ecg`) against matched-ECG random budgets (`random_1ecg`, `random_upto3ecg`).",
        "",
        "| N | Strategy | Matched Reference | Mean ECGs | `GS_raw_equal` AUPRC | Delta vs Matched Ref [95% CI] | `S` AUPRC (`Delta vs matched`) | SHD Brier / Slope |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    sub_gs = df_sum[(df_sum["model"] == "GS_raw_equal") & (df_sum["strategy"].isin(["random_all_ecg", "random_1ecg", "random_upto3ecg", *DECONFOUNDED_STRATEGIES]))]
    s_lookup = df_sum[df_sum["model"] == "S"].set_index(["N_patients", "strategy"])
    for _, r in sub_gs.iterrows():
        sr = s_lookup.loc[(int(r["N_patients"]), r["strategy"])]
        sec3.append(
            f"| {int(r['N_patients'])} | `{r['strategy']}` | `{r['matched_ecg_ref']}` | {r['mean_ecgs']:.1f} | "
            f"{r['mean_auprc']:.5f} | {r['delta_vs_matched_ref']:+.5f} [{r['delta_matched_lo']:+.5f}, {r['delta_matched_hi']:+.5f}] | "
            f"{sr['mean_auprc']:.5f} ({sr['delta_vs_matched_ref']:+.5f}) | {r['shd_brier']:.4f} / {r['shd_cal_slope']:.3f} |"
        )
    sec3 += [
        "",
        f"Detailed deconfounded CSVs: [deconfounded_allocation_summary.csv](file://{rep_dir / 'deconfounded_allocation_summary.csv'}) and [deconfounded_cohort_yield.csv](file://{rep_dir / 'deconfounded_cohort_yield.csv'}).",
    ]
    rep_path.write_text(orig_text.rstrip() + "\n" + "\n".join(sec3) + "\n", encoding="utf-8")
    verify_test_locks(locks_dir)
    print(f"Completed Track 2 Deconfounded Analysis -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
