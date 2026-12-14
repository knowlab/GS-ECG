#!/usr/bin/env python3
"""Analyze Track 2: Patient-budget label allocation yield, discrimination, rare-4 & calibration."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shd.constants import LABEL_COLUMNS, SHD_LABEL_IDX
from shd.data.test_guard import verify_test_locks
from shd.utils.paths import get_path
from shd.protocol.metrics_and_bootstrap import (
    calibration_metrics,
    eval_member_bootstrap,
    generate_patient_seed_draws,
    summarize_ci,
)

SHORT_LABELS = ("LVEF", "LVWT", "AS", "AR", "MR", "TR", "PR", "RV", "EFF", "TRV", "SHD")
K = len(LABEL_COLUMNS)
RARE4_POS = (3, 6, 7, 8)  # AR, PR, RV, EFF in LABEL_COLUMNS
BUDGET_DRAWS = {300: 5, 1000: 3}
STRATEGIES = (
    ("random_all_ecg", "baseline"),
    ("random_1ecg", "prospective_echo_free"),
    ("random_upto3ecg", "prospective_echo_free"),
    ("g150_phenotype_stratified", "prospective_echo_free"),
    ("g_embed_kmeans_coverage", "prospective_echo_free"),
    ("oracle_shd_stratified", "retrospective_oracle"),
    ("oracle_rare_pos_enriched", "retrospective_oracle"),
)


def main() -> None:
    locks_dir = get_path("checkpoints", "governance_locks")
    verify_test_locks(locks_dir)

    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    m_dir = runs_dir / "manifests"
    t1_dir = runs_dir / "track1_low_data"
    t2_dir = runs_dir / "track2_allocation"
    rep_dir = get_path("results", "root") / "track2_allocation"
    rep_dir.mkdir(parents=True, exist_ok=True)

    val_idx = np.load(m_dir / "val_indices.npy")
    val_y = np.load(m_dir / "val_labels.npy")[val_idx]
    yield_raw = pd.read_csv(t2_dir / "manifests" / "allocation_cohort_yield_per_draw.csv")

    summary_rows, per_label_rows, cal_rows = [], [], []
    for n, nd in BUDGET_DRAWS.items():
        pc, sc = generate_patient_seed_draws(len(val_y), n_boot=1000, n_seeds=nd, seed=2026)
        res_cache = {}
        for st, tier in STRATEGIES:
            p_s_l, p_g_l, p_gs_l = [], [], []
            for d in range(nd):
                base = (t1_dir / f"n{n}_draw{d}") if st == "random_all_ecg" else (t2_dir / f"N{n}_{st}_draw{d}")
                ps = np.load(base / "S" / "val_probs.npy")
                pg = np.load(base / "G_echo" / "val_probs.npy")
                assert ps.shape == val_y.shape and np.isfinite(ps).all()
                assert pg.shape == val_y.shape and np.isfinite(pg).all()
                p_s_l.append(ps)
                p_g_l.append(pg)
                p_gs_l.append((0.5 * pg + 0.5 * ps).astype(np.float32))

            for mname, plist in (("S", p_s_l), ("G_echo", p_g_l), ("GS_raw_equal", p_gs_l)):
                res = eval_member_bootstrap(val_y, plist, pc, sc)
                res_cache[(st, mname)] = res
                cals = [calibration_metrics(val_y[:, SHD_LABEL_IDX], p[:, SHD_LABEL_IDX]) for p in plist]
                macro_brier = float(np.mean([
                    calibration_metrics(val_y[:, j], p[:, j])["brier"]
                    for p in plist for j in range(K)
                ]))
                cal_rows.append({
                    "N_patients": n, "strategy": st, "tier": tier, "model": mname,
                    "shd_brier": float(np.mean([c["brier"] for c in cals])),
                    "shd_cal_slope": float(np.mean([c["cal_slope"] for c in cals])),
                    "shd_cal_intercept": float(np.mean([c["cal_intercept"] for c in cals])),
                    "macro_brier": macro_brier,
                })

        # Compute point metrics & paired deltas vs random_all_ecg
        ap_rare_cols = [K + j for j in RARE4_POS]
        au_rare_cols = list(RARE4_POS)
        for st, tier in STRATEGIES:
            ys = yield_raw[(yield_raw["N_patients"] == n) & (yield_raw["strategy"] == st)]
            mean_ecgs = float(ys["n_ecgs"].mean())
            mean_rare4_pts = float(ys["rare4_any_pos_patients"].mean())
            mean_shd_pts = float(ys["pt_pos_shd_moderate_or_greater_flag"].mean())
            for mname in ("S", "G_echo", "GS_raw_equal"):
                res = res_cache[(st, mname)]
                ref = res_cache[("random_all_ecg", mname)]

                rare4_ap_pt = float(np.mean(res["point_mean"][ap_rare_cols]))
                rare4_ap_boot = np.mean(res["boot_combined"][:, ap_rare_cols], axis=1)
                ref_rare4_ap_pt = float(np.mean(ref["point_mean"][ap_rare_cols]))
                ref_rare4_ap_boot = np.mean(ref["boot_combined"][:, ap_rare_cols], axis=1)

                d_macro_ap = float(res["point_mean"][2 * K + 1] - ref["point_mean"][2 * K + 1])
                ci_d_macro = summarize_ci(res["boot_combined"][:, 2 * K + 1] - ref["boot_combined"][:, 2 * K + 1])
                d_shd_ap = float(res["point_mean"][2 * K - 1] - ref["point_mean"][2 * K - 1])
                ci_d_shd = summarize_ci(res["boot_combined"][:, 2 * K - 1] - ref["boot_combined"][:, 2 * K - 1])
                d_rare4_ap = rare4_ap_pt - ref_rare4_ap_pt
                ci_d_rare4 = summarize_ci(rare4_ap_boot - ref_rare4_ap_boot)
                d_macro_au = float(res["point_mean"][2 * K] - ref["point_mean"][2 * K])
                ci_d_au = summarize_ci(res["boot_combined"][:, 2 * K] - ref["boot_combined"][:, 2 * K])

                summary_rows.append({
                    "N_patients": n, "strategy": st, "tier": tier, "model": mname,
                    "mean_ecgs": mean_ecgs, "mean_shd_pos_pts": mean_shd_pts, "mean_rare4_pos_pts": mean_rare4_pts,
                    "mean_auprc": float(res["point_mean"][2 * K + 1]),
                    "mean_auprc_sd": float(res["point_sd"][2 * K + 1]),
                    "delta_macro_auprc": d_macro_ap, "delta_macro_auprc_lo": ci_d_macro["ci95_low"], "delta_macro_auprc_hi": ci_d_macro["ci95_high"],
                    "mean_auroc": float(res["point_mean"][2 * K]),
                    "delta_macro_auroc": d_macro_au, "delta_macro_auroc_lo": ci_d_au["ci95_low"], "delta_macro_auroc_hi": ci_d_au["ci95_high"],
                    "shd_auprc": float(res["point_mean"][2 * K - 1]),
                    "delta_shd_auprc": d_shd_ap, "delta_shd_auprc_lo": ci_d_shd["ci95_low"], "delta_shd_auprc_hi": ci_d_shd["ci95_high"],
                    "rare4_auprc": rare4_ap_pt,
                    "delta_rare4_auprc": d_rare4_ap, "delta_rare4_auprc_lo": ci_d_rare4["ci95_low"], "delta_rare4_auprc_hi": ci_d_rare4["ci95_high"],
                })
                for j, lbl in enumerate(SHORT_LABELS):
                    per_label_rows.append({
                        "N_patients": n, "strategy": st, "tier": tier, "model": mname, "label": lbl,
                        "auprc": float(res["point_mean"][K + j]),
                        "auroc": float(res["point_mean"][j]),
                        "delta_auprc_vs_random_all": float(res["point_mean"][K + j] - ref["point_mean"][K + j]),
                    })

    df_sum = pd.DataFrame(summary_rows)
    df_lbl = pd.DataFrame(per_label_rows)
    df_cal = pd.DataFrame(cal_rows)
    yield_agg = yield_raw.groupby(["N_patients", "strategy", "tier"], as_index=False).mean(numeric_only=True)

    df_sum.to_csv(rep_dir / "allocation_summary.csv", index=False)
    df_lbl.to_csv(rep_dir / "allocation_per_label.csv", index=False)
    df_cal.to_csv(rep_dir / "allocation_calibration.csv", index=False)
    yield_agg.to_csv(rep_dir / "allocation_cohort_yield.csv", index=False)

    # Render Markdown report
    lines = [
        "# Track 2 Report: Label-Budget Allocation (ECGs per Patient, G Phenotype Coverage, and Label Mix)",
        "",
        "> **Exploratory Note**: All models are trained under fixed patient budgets `N in {300, 1000}` and evaluated on `val` (7,603 patients); prospective echo-free strategies never access echocardiographic labels, retrospective strategies are oracle upper bounds, and the `test` split remains sealed.",
        "",
        "## 1. Selected Cohort Composition and Rare-Positive Capture (Mean)",
        "",
        "| N | Strategy | Tier | Mean ECGs | Captured SHD+ Patients | Captured Rare-4 (AR/PR/RV/EFF) | Captured EFF | Captured AR |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in yield_agg.iterrows():
        lines.append(
            f"| {int(r['N_patients'])} | `{r['strategy']}` | {r['tier']} | {r['n_ecgs']:.1f} | "
            f"{r['pt_pos_shd_moderate_or_greater_flag']:.1f} | {r['rare4_any_pos_patients']:.1f} | "
            f"{r['pt_pos_pericardial_effusion_moderate_large_flag']:.1f} | {r['pt_pos_aortic_regurgitation_moderate_or_greater_flag']:.1f} |"
        )

    lines += [
        "",
        "## 2. Model Performance Under Fixed Patient Budgets (`S`, `G`, `equal-logit G+S`)",
        "",
        "| N | Strategy | Model | Macro AUPRC | Delta vs random_all [95% CI] | Rare-4 AUPRC | Delta Rare-4 [95% CI] | SHD AUPRC | SHD Brier / Slope |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    cal_idx = df_cal.set_index(["N_patients", "strategy", "model"])
    for _, r in df_sum[df_sum["model"].isin(["S", "GS_raw_equal"])].iterrows():
        c = cal_idx.loc[(int(r["N_patients"]), r["strategy"], r["model"])]
        lines.append(
            f"| {int(r['N_patients'])} | `{r['strategy']}` | `{r['model']}` | {r['mean_auprc']:.5f} | "
            f"{r['delta_macro_auprc']:+.5f} [{r['delta_macro_auprc_lo']:+.5f}, {r['delta_macro_auprc_hi']:+.5f}] | "
            f"{r['rare4_auprc']:.5f} | {r['delta_rare4_auprc']:+.5f} [{r['delta_rare4_auprc_lo']:+.5f}, {r['delta_rare4_auprc_hi']:+.5f}] | "
            f"{r['shd_auprc']:.5f} | {c['shd_brier']:.4f} / {c['shd_cal_slope']:.3f} |"
        )

    lines += [
        "",
        f"Full strategy, model, and per-label CSVs: [allocation_summary.csv](file://{rep_dir / 'allocation_summary.csv'}), [allocation_per_label.csv](file://{rep_dir / 'allocation_per_label.csv'}), [allocation_calibration.csv](file://{rep_dir / 'allocation_calibration.csv'}), and [allocation_cohort_yield.csv](file://{rep_dir / 'allocation_cohort_yield.csv'}).",
    ]
    (rep_dir / "REPORT_track2_label_allocation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    verify_test_locks(locks_dir)
    print(f"Completed Track 2 analysis -> {rep_dir / 'REPORT_track2_label_allocation.md'}", flush=True)


if __name__ == "__main__":
    main()
