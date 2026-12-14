#!/usr/bin/env python3
"""Generate publication figures for Main Fig. 2 (benchmark & compute cost), Fig. 5 (transfer & robustness), Fig. 6 (triage), and Supp Fig. S2 (calibration)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "results" / "full_scale_benchmark"
WHICH_DIR = ROOT / "results" / "which_deployment_and_transfer"
TRIAGE_DIR = ROOT / "results" / "referral_triage_and_calibration"
MAIN_DIR = BENCH_DIR
EN_DIR = BENCH_DIR
CC_DIR = BENCH_DIR
CS_DIR = WHICH_DIR
FIG_DIR = ROOT / "results" / "figures_rendered"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.85,
    "xtick.color": "#1e293b",
    "ytick.color": "#1e293b",
    "text.color": "#0f172a",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

PALETTE = {
    "GS_ECG": "#1b9e77",
    "DGRNet_x2": "#7570b3",
    "DGRNet": "#d95f02",
    "ABL": "#b15928",
    "FT": "#1f77b4",
    "RandomInit": "#0891b2",
    "Frozen": "#4daf4a",
    "Official": "#e7298a",
    "Neural": "#64748b",
    "Tabular": "#94a3b8",
}

SHORT_LABELS = {
    "shd_moderate_or_greater_flag": "Composite SHD (≥mod)",
    "shd_moderate_or_greater_flag__state": "Composite SHD (strict 10)",
    "shd_moderate_or_greater_flag__state_core4": "Composite SHD (core 4)",
    "lvef_lte_45_flag": "LVEF ≤45%",
    "lvef_lte_45_flag__state": "LVEF ≤45%",
    "lvwt_gte_13_flag": "LVWT ≥1.3 cm",
    "lvwt_gte_13_flag__state": "LVWT ≥1.3 cm",
    "aortic_stenosis_moderate_or_greater_flag": "Aortic stenosis (≥mod)",
    "aortic_stenosis_moderate_or_greater_flag__state": "Aortic stenosis (raw text)",
    "aortic_stenosis_moderate_or_greater_flag__state_hemo_neg": "Aortic stenosis (+Vmax neg.)",
    "aortic_regurgitation_moderate_or_greater_flag": "Aortic regurg. (≥mod)",
    "aortic_regurgitation_moderate_or_greater_flag__state": "Aortic regurg. (≥mod)",
    "mitral_regurgitation_moderate_or_greater_flag": "Mitral regurg. (≥mod)",
    "mitral_regurgitation_moderate_or_greater_flag__state": "Mitral regurg. (≥mod)",
    "tricuspid_regurgitation_moderate_or_greater_flag": "Tricuspid regurg. (≥mod)",
    "tricuspid_regurgitation_moderate_or_greater_flag__state": "Tricuspid regurg. (≥mod)",
    "pulmonary_regurgitation_moderate_or_greater_flag": "Pulmonary regurg. (≥mod)",
    "pulmonary_regurgitation_moderate_or_greater_flag__state": "Pulmonary regurg. (≥mod)",
    "rv_systolic_dysfunction_moderate_or_greater_flag": "RV dysfunction (≥mod)",
    "rv_systolic_dysfunction_moderate_or_greater_flag__state": "RV dysfunction (≥mod)",
    "pericardial_effusion_moderate_large_flag": "Pericardial eff. (mod/lg)",
    "pericardial_effusion_moderate_large_flag__state": "Pericardial eff. (mod/lg)",
    "tr_max_gte_32_flag": "TR Vmax ≥3.2 m/s",
    "tr_max_gte_32_flag__state": "TR Vmax ≥3.2 m/s",
}


def _clean_ax(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#e2e8f0", linewidth=0.7, alpha=0.9)
    ax.tick_params(labelsize=9.0, length=3.5, width=0.8)


def _save(fig: plt.Figure, stem: str) -> list[Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    outs = []
    for ext in ("png", "pdf"):
        p = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="white")
        outs.append(p)
    plt.close(fig)
    return outs


def plot_core_models_and_contrasts() -> list[Path]:
    df1 = pd.read_csv(MAIN_DIR / "mimic_iv_ext_shd_overall_performance.csv")
    df3 = pd.read_csv(MAIN_DIR / "mimic_iv_ext_shd_paired_contrasts_and_hypotheses.csv")
    en_sum = pd.read_csv(EN_DIR / "echonext_mini_overall_performance.csv").set_index("model")
    en_con = pd.read_csv(EN_DIR / "echonext_mini_paired_contrasts_and_hypotheses.csv")

    keep_models = [
        "ABL-dil", "GS_ECG", "DGRNet_x2", "Net1D-RandomInit", "DGRNet", "ABL-rank",
        "ECGFounder-FT", "ABL-norm", "ECGFounder-Frozen", "EchoNext-Mini",
        "CRNN", "Transformer", "CNN1D", "Tabular-XGBoost", "TabularMLP", "Tabular-LR",
    ]
    sub1 = df1[df1["model"].isin(keep_models)].copy()
    sub1["model"] = pd.Categorical(sub1["model"], categories=keep_models, ordered=True)
    sub1 = sub1.sort_values("mean_auprc", ascending=True).reset_index(drop=True)

    def _color_model(m: str) -> str:
        if m == "GS_ECG":
            return PALETTE["GS_ECG"]
        if m == "DGRNet_x2":
            return PALETTE["DGRNet_x2"]
        if m == "DGRNet":
            return PALETTE["DGRNet"]
        if m.startswith("ABL"):
            return PALETTE["ABL"]
        if m == "ECGFounder-FT":
            return PALETTE["FT"]
        if m == "Net1D-RandomInit":
            return PALETTE["RandomInit"]
        if m == "ECGFounder-Frozen":
            return PALETTE["Frozen"]
        if m == "EchoNext-Mini":
            return PALETTE["Official"]
        if m.startswith("Tabular"):
            return PALETTE["Tabular"]
        return PALETTE["Neural"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 6.8), gridspec_kw={"width_ratios": [1.02, 1.18]})
    fig.subplots_adjust(wspace=0.52, bottom=0.18)

    # Panel A: Ranked MIMIC v2 models
    y1 = np.arange(len(sub1))
    colors1 = [_color_model(str(m)) for m in sub1["model"]]
    for idx, row in sub1.iterrows():
        c = colors1[idx]
        ax1.plot([row["mean_auprc_ci95_low"], row["mean_auprc_ci95_high"]], [idx, idx],
                 color=c, linewidth=2.0, alpha=0.85)
        ax1.scatter(row["mean_auprc"], idx, color=c, s=52, zorder=3, edgecolor="white", linewidth=0.6)
        ax1.text(row["mean_auprc_ci95_high"] + 0.0025, idx, f"{row['mean_auprc']:.4f}",
                 va="center", ha="left", fontsize=8.0, color="#1e293b")

    ax1.set_yticks(y1)
    ax1.set_yticklabels([str(m) for m in sub1["model"]], fontsize=8.8)
    ax1.set_xlim(0.205, 0.395)
    ax1.set_xlabel("Macro AUPRC (11 labels, 95% joint bootstrap CI)", fontsize=9.5)
    ax1.set_title("a  MIMIC-IV-Ext-SHD v2 Model Ranking (n = 7,604)", loc="left", fontsize=11, fontweight="bold", pad=10)
    _clean_ax(ax1, "x")
    legend_handles = [
        Patch(facecolor=PALETTE["GS_ECG"], label="GS-ECG fusion"),
        Patch(facecolor=PALETTE["DGRNet_x2"], label="DGRNet_x2 ensemble"),
        Patch(facecolor=PALETTE["DGRNet"], label="DGRNet / ablations"),
        Patch(facecolor=PALETTE["FT"], label="ECGFounder FT / Frozen"),
        Patch(facecolor=PALETTE["RandomInit"], label="Net1D-RandomInit"),
        Patch(facecolor=PALETTE["Neural"], label="Neural / Tabular baselines"),
    ]
    ax1.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="white",
               edgecolor="#e2e8f0", fontsize=7.6)

    # Panel B: Paired bootstrap contrasts
    m_df3 = df3[df3["metric"] == "mean_auprc"].set_index("id")
    # Build contrast rows in top-to-bottom desired order (reverse at plot time)
    contrast_specs = [
        ("H-A: GS-ECG − DGRNet_x2", m_df3.loc["H-A"], "#1b9e77", "Equiv. (90% & 95% CI)"),
        ("H-B: DGRNet − ECGFounder-FT", m_df3.loc["H-B"], "#d95f02", "Noninf. (L95 > −0.010)"),
        ("Sec-1a: GS-ECG − DGRNet", m_df3.loc["Sec-1a"], "#1b9e77", "Fusion gain (+1.63%)"),
        ("Sec-1b: DGRNet_x2 − DGRNet", m_df3.loc["Sec-1b"], "#7570b3", "Ensemble = 77.9% gain"),
        ("Sec-2: FT − Frozen", m_df3.loc["Sec-2"], "#1f77b4", "FT > Frozen (+8.06%)"),
        ("Sec-3b: FT − Net1D-RandomInit", m_df3.loc["Sec-3b"], "#0891b2", "No pretraining gain"),
        ("Sec-4a: ABL-dil − DGRNet", m_df3.loc["Sec-4a"], "#b15928", "No-dilation best (+2.69%)"),
        ("Sec-4b: ABL-norm − DGRNet", m_df3.loc["Sec-4b"], "#b15928", "Sample z-score hurts"),
        ("Sec-4c: ABL-rank − DGRNet", m_df3.loc["Sec-4c"], "#b15928", "Null on macro AUPRC"),
        ("R3.1: GS cal_grid − cal_equal", m_df3.loc["Sec-6_GS_ECG_cal_equal"], "#475569", "Downweights generalist"),
        ("R3.1: GS cal_grid − nopenalty", m_df3.loc["Sec-6_GS_ECG_cal_grid_nopenalty"], "#475569", "Penalty null effect"),
    ]
    # Also add EchoNext GS_ECG - DGRNet_x2 summary point from en_sum (diff only, no separate CI in addendum contrasts csv)
    rows_b = list(reversed(contrast_specs))

    ax2.axvspan(-0.005, 0.005, color="#cbd5e1", alpha=0.35, label="Equivalence margin (±0.005)")
    ax2.axvline(0.0, color="#0f172a", linewidth=1.0, linestyle="-")
    ax2.axvline(-0.010, color="#dc2626", linewidth=1.1, linestyle="--", label="Noninferiority bound (−0.010)")

    for i, (lbl, r, col, tag) in enumerate(rows_b):
        d = float(r["delta_abs"])
        lo95, hi95 = float(r["abs_ci95_low"]), float(r["abs_ci95_high"])
        ax2.plot([lo95, hi95], [i, i], color=col, linewidth=2.2)
        if lbl.startswith("H-A") and pd.notna(r.get("abs_ci90_low")):
            lo90, hi90 = float(r["abs_ci90_low"]), float(r["abs_ci90_high"])
            ax2.plot([lo90, hi90], [i, i], color="#0f172a", linewidth=3.8, alpha=0.55)
        ax2.scatter(d, i, color=col, s=55, zorder=4, edgecolor="white", linewidth=0.7)
        ax2.text(0.0365, i, f"{d:+.4f} [{lo95:+.4f}, {hi95:+.4f}]", va="center", ha="left",
                 fontsize=7.8, color="#1e293b", family="DejaVu Sans Mono")

    ax2.set_yticks(np.arange(len(rows_b)))
    ax2.set_yticklabels([x[0] for x in rows_b], fontsize=8.5)
    ax2.set_xlim(-0.018, 0.072)
    ax2.set_xlabel("Paired Δ mean AUPRC (95% CI; dark bar on H-A = 90% CI)", fontsize=9.3)
    ax2.set_title("b  Prespecified & Exploratory Paired Contrasts", loc="left", fontsize=11, fontweight="bold", pad=10)
    _clean_ax(ax2, "x")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.12), ncol=2, frameon=False, fontsize=8.3)

    return _save(fig, "fig_core_models_and_contrasts")


def plot_time_windows_and_evaluable() -> list[Path]:
    df1 = pd.read_csv(MAIN_DIR / "mimic_iv_ext_shd_overall_performance.csv")
    df5 = pd.read_csv(WHICH_DIR / "sensitivity_linkage_window_30d_90d.csv")
    df7 = pd.read_csv(WHICH_DIR / "sensitivity_linkage_window_4bins.csv")
    df9 = pd.read_csv(WHICH_DIR / "reference_completeness_3state_test.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.subplots_adjust(wspace=0.45)

    # Panel A: Composite SHD AUPRC across cumulative + disjoint windows
    models = [
        ("GS_ECG", PALETTE["GS_ECG"], "o"),
        ("DGRNet_x2", PALETTE["DGRNet_x2"], "D"),
        ("DGRNet", PALETTE["DGRNet"], "s"),
        ("ECGFounder-FT", PALETTE["FT"], "^"),
        ("ECGFounder-Frozen", PALETTE["Frozen"], "v"),
    ]
    x_cats = [
        ("All test\n(n=7,604)", "full"),
        ("≤90 d\n(n=5,806)", "le_90d"),
        ("≤30 d\n(n=5,258)", "le_30d"),
        ("31–90 d\n(n=548)", "31_90d"),
        ("91–180 d\n(n=363)", "91_180d"),
        ("181–365 d\n(n=516)", "181_365d"),
    ]
    x_pos = np.arange(len(x_cats))

    for mn, col, mk in models:
        vals = []
        for _, key in x_cats:
            if key == "full":
                v = float(df1.loc[df1["model"] == mn, "shd_auprc"].iloc[0])
            elif key in ("le_90d", "le_30d"):
                v = float(df5.loc[(df5["window"] == key) & (df5["model"] == mn), "shd_auprc"].iloc[0])
            else:
                v = float(df7.loc[(df7["bin"] == key) & (df7["model"] == mn), "shd_auprc"].iloc[0])
            vals.append(v)
        # Plot cumulative as solid segment and disjoint bins separately
        ax1.plot(x_pos[:3], vals[:3], marker=mk, color=col, linewidth=2.0, markersize=6, label=mn)
        ax1.plot(x_pos[3:], vals[3:], marker=mk, color=col, linewidth=1.8, linestyle="--", markersize=6)

    ax1.axvline(2.5, color="#94a3b8", linestyle=":", linewidth=1.2)
    ax1.text(1.0, 0.842, "Cumulative sensitivity windows", ha="center", fontsize=8.3, color="#475569")
    ax1.text(4.0, 0.842, "Disjoint >30 d bins", ha="center", fontsize=8.3, color="#475569")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([c[0] for c in x_cats], fontsize=8.3)
    ax1.set_ylim(0.70, 0.855)
    ax1.set_ylabel("Composite SHD AUPRC", fontsize=9.5)
    ax1.set_title("a  ECG–TTE Linkage Window Sensitivity (MIMIC v2 Test)", loc="left", fontsize=11, fontweight="bold", pad=10)
    _clean_ax(ax1, "y")
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.2)

    # Panel B: 3-state reference completeness on MIMIC v2 test (n=7,604)
    sub9 = df9[df9["split"] == "test"].copy()
    order_cols = [
        "shd_moderate_or_greater_flag__state",
        "shd_moderate_or_greater_flag__state_core4",
        "lvef_lte_45_flag__state",
        "lvwt_gte_13_flag__state",
        "mitral_regurgitation_moderate_or_greater_flag__state",
        "tricuspid_regurgitation_moderate_or_greater_flag__state",
        "rv_systolic_dysfunction_moderate_or_greater_flag__state",
        "tr_max_gte_32_flag__state",
        "pulmonary_regurgitation_moderate_or_greater_flag__state",
        "aortic_regurgitation_moderate_or_greater_flag__state",
        "pericardial_effusion_moderate_large_flag__state",
        "aortic_stenosis_moderate_or_greater_flag__state",
        "aortic_stenosis_moderate_or_greater_flag__state_hemo_neg",
    ]
    sub9["column"] = pd.Categorical(sub9["column"], categories=list(reversed(order_cols)), ordered=True)
    sub9 = sub9.sort_values("column").reset_index(drop=True)

    tot = sub9["n_total"].to_numpy(dtype=float)
    pos_pct = 100.0 * sub9["pos"].to_numpy(dtype=float) / tot
    neg_pct = 100.0 * sub9["neg"].to_numpy(dtype=float) / tot
    unk_pct = 100.0 * sub9["unk"].to_numpy(dtype=float) / tot
    b365_pct = 100.0 * sub9["beyond_365d_negative"].to_numpy(dtype=float) / tot

    y2 = np.arange(len(sub9))
    ax2.barh(y2, pos_pct, color="#d95f02", label="Positive (≤365 d)")
    ax2.barh(y2, neg_pct, left=pos_pct, color="#1b9e77", label="Confirmed negative (≤365 d)")
    ax2.barh(y2, unk_pct, left=pos_pct + neg_pct, color="#cbd5e1", label="Unrecorded / ungraded (within 365 d)")
    ax2.barh(y2, b365_pct, left=pos_pct + neg_pct + unk_pct, color="#64748b", label="Beyond-365 d presumed negative (948)")

    for i, u in enumerate(unk_pct):
        if u >= 18.0:
            ax2.text(pos_pct[i] + neg_pct[i] + u / 2.0, i, f"{u:.1f}%", va="center", ha="center",
                     fontsize=7.6, color="#0f172a")

    ax2.set_yticks(y2)
    ax2.set_yticklabels([SHORT_LABELS.get(str(c), str(c)) for c in sub9["column"]], fontsize=8.3)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Share of MIMIC v2 test cohort (%, n = 7,604)", fontsize=9.5)
    ax2.set_title("b  Reference-Field Three-State Ascertainment Completeness", loc="left", fontsize=11, fontweight="bold", pad=10)
    _clean_ax(ax2, "x")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=2, frameon=False, fontsize=8.0)

    return _save(fig, "fig_time_windows_and_evaluable")


def plot_cross_system_generalization() -> list[Path]:
    cs_all = pd.read_csv(CS_DIR / "cross_system_transfer_overall.csv")
    cs_h1 = pd.read_csv(CS_DIR / "cross_system_transfer_equivalence_verdict.csv")
    cs_gap = pd.read_csv(CS_DIR / "cross_system_transfer_loss_gaps.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), gridspec_kw={"width_ratios": [1.20, 0.98]})
    fig.subplots_adjust(wspace=0.58, bottom=0.16)

    # Panel A: Grouped macro AUPRC across settings
    settings = [
        ("Within\nEchoNext\n(n=5,442)", "within_echonext_11"),
        ("MIMIC → EN\nSource norm\n(n=5,442)", "transfer_mimic_to_en_source_norm"),
        ("MIMIC → EN\nTarget restd.\n(n=5,442)", "transfer_mimic_to_en_target_restd"),
        ("Within\nMIMIC v2\n(n=7,604)", "within_mimic_11"),
        ("EN → MIMIC\nSource norm\n(n=7,604)", "transfer_en_to_mimic_source_norm"),
    ]
    models = [
        ("GS_ECG", PALETTE["GS_ECG"]),
        ("DGRNet_x2", PALETTE["DGRNet_x2"]),
        ("DGRNet", PALETTE["DGRNet"]),
        ("ECGFounder-FT", PALETTE["FT"]),
        ("ECGFounder-Frozen", PALETTE["Frozen"]),
    ]

    x = np.arange(len(settings))
    width = 0.155
    for m_idx, (mname, col) in enumerate(models):
        offset = (m_idx - 2.0) * width
        vals, err_lo, err_hi = [], [], []
        for _, skey in settings:
            r = cs_all[(cs_all["setting"] == skey) & (cs_all["model"] == mname)].iloc[0]
            v = float(r["mean_auprc"])
            vals.append(v)
            err_lo.append(v - float(r["mean_auprc_ci95_low"]))
            err_hi.append(float(r["mean_auprc_ci95_high"]) - v)
        ax1.bar(x + offset, vals, width=width * 0.9, color=col, alpha=0.88, label=mname)
        ax1.errorbar(x + offset, vals, yerr=[err_lo, err_hi], fmt="none", ecolor="#0f172a",
                     elinewidth=0.9, capsize=2.0)

    # Add Author Official-EchoNext-Mini -> MIMIC reference dashed line on the last group
    off_row = cs_all[(cs_all["setting"] == "transfer_author_to_mimic") & (cs_all["model"] == "Official-EchoNext-Mini")].iloc[0]
    off_val = float(off_row["mean_auprc"])
    ax1.hlines(off_val, 3.58, 4.38, colors=PALETTE["Official"], linestyles="--", linewidth=2.0,
               label=f"Official EchoNext-Mini→MIMIC ({off_val:.4f})")
    ax1.text(3.98, off_val - 0.008, f"Official→MIMIC\n{off_val:.4f}", ha="center", va="top",
             fontsize=7.6, color=PALETTE["Official"], fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.82))

    ax1.set_xticks(x)
    ax1.set_xticklabels([s[0] for s in settings], fontsize=8.3)
    ax1.set_ylim(0.24, 0.378)
    ax1.set_ylabel("Macro AUPRC (11 harmonized targets)", fontsize=9.5)
    ax1.set_title("a  Bi-Directional Locked Cross-System Performance", loc="left", fontsize=11, fontweight="bold", pad=10)
    _clean_ax(ax1, "y")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), frameon=False, fontsize=7.9, ncol=3)

    # Panel B: H1 Gap Differences + 4.88 uV scaling sensitivity
    ax2.axvline(0.0, color="#0f172a", linewidth=1.0, linestyle="-")
    h1_rows = list(cs_h1.iterrows())
    labels_b = []
    y_b = np.arange(len(h1_rows))
    pretty_dir = {
        "target_EchoNext_primary_MIMIC_to_EN": "MIMIC→EN",
        "target_MIMIC_secondary_EN_to_MIMIC": "EN→MIMIC",
    }
    pretty_id = {
        "H1_FT_vs_DGRNet": "ΔGap(FT − DGRNet)",
        "H1_GS_vs_DGRNet_x2": "ΔGap(GS − DGR×2)",
    }
    for i, (_, r) in enumerate(reversed(h1_rows)):
        d = float(r["gap_diff_a_minus_b"])
        lo, hi = float(r["ci95_low"]), float(r["ci95_high"])
        col = PALETTE["FT"] if "FT" in r["id"] else PALETTE["GS_ECG"]
        ax2.plot([lo, hi], [i, i], color=col, linewidth=2.4)
        ax2.scatter(d, i, color=col, s=62, zorder=4, edgecolor="white", linewidth=0.8)
        ax2.text(d, i + 0.18, f"{d:+.5f} [{lo:+.5f}, {hi:+.5f}]  ({r['verdict']})",
                 ha="center", va="bottom", fontsize=7.8, color="#1e293b")
        labels_b.append(f"{pretty_dir.get(r['target_direction'], r['target_direction'])}\n{pretty_id.get(r['id'], r['id'])}")

    ax2.set_yticks(y_b)
    ax2.set_yticklabels(labels_b, fontsize=8.4)
    ax2.set_ylim(-1.45, len(h1_rows) - 0.25)
    ax2.set_xlim(-0.024, 0.014)
    ax2.set_xlabel("Transfer gap difference ΔGap\n(negative favors generalist; U95 < 0 supports H1)", fontsize=9.0)
    ax2.set_title("b  Hypothesis H1 Verdict & Unit-Scaling Sensitivity", loc="left", fontsize=11, fontweight="bold", pad=10)
    _clean_ax(ax2, "x")

    # Inset box summarizing 4.88 uV sensitivity verified in cross_system_overall.csv
    dgr_ok = float(cs_all.loc[(cs_all["setting"] == "transfer_mimic_to_en_source_norm") & (cs_all["model"] == "DGRNet"), "mean_auprc"].iloc[0])
    dgr_no = float(cs_all.loc[(cs_all["setting"] == "transfer_mimic_to_en_no_4p88_scale") & (cs_all["model"] == "DGRNet"), "mean_auprc"].iloc[0])
    ft_ok = float(cs_all.loc[(cs_all["setting"] == "transfer_mimic_to_en_source_norm") & (cs_all["model"] == "ECGFounder-FT"), "mean_auprc"].iloc[0])
    ft_no = float(cs_all.loc[(cs_all["setting"] == "transfer_mimic_to_en_no_4p88_scale") & (cs_all["model"] == "ECGFounder-FT"), "mean_auprc"].iloc[0])
    note_txt = (
        "Amplitude unit-scaling check (MIMIC → EN):\n"
        f"• DGRNet (4.88 µV/ct vs unscaled): {dgr_ok:.4f} → {dgr_no:.4f} (Δ {dgr_no - dgr_ok:+.4f})\n"
        f"• ECGFounder-FT (sample z-score): {ft_ok:.4f} → {ft_no:.4f} (Δ {ft_no - ft_ok:+.4f})"
    )
    ax2.text(0.02, 0.03, note_txt, transform=ax2.transAxes, fontsize=7.8, va="bottom", ha="left",
             bbox=dict(boxstyle="round,pad=0.42", facecolor="#f8fafc", edgecolor="#cbd5e1"))

    return _save(fig, "fig_cross_system_generalization")


def plot_compute_cost_pareto() -> list[Path]:
    df1 = pd.read_csv(MAIN_DIR / "mimic_iv_ext_shd_overall_performance.csv").set_index("model")
    en1 = pd.read_csv(EN_DIR / "echonext_mini_overall_performance.csv").set_index("model")
    cc = pd.read_csv(CC_DIR / "inference_compute_cost_table.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.subplots_adjust(wspace=0.28)

    mimic_map = {
        "ABL-dil": ("ABL-dil", PALETTE["ABL"], "P", (6, 5)),
        "DGRNet": ("DGRNet", PALETTE["DGRNet"], "s", (6, -11)),
        "DGRNet_x2": ("DGRNet_x2", PALETTE["DGRNet_x2"], "D", (6, 4)),
        "ECGFounder-Frozen": ("ECGFounder-Frozen", PALETTE["Frozen"], "v", (-8, 8)),
        "ECGFounder-FT": ("ECGFounder-FT", PALETTE["FT"], "^", (-112, -4)),
        "Net1D-RandomInit": ("Net1D-RandomInit", PALETTE["RandomInit"], "o", (-118, -3)),
        "G+S fusion": ("GS_ECG", PALETTE["GS_ECG"], "*", (-96, -3)),
    }
    en_map = {
        "DGRNet": ("DGRNet", PALETTE["DGRNet"], "s"),
        "DGRNet_x2": ("DGRNet_x2", PALETTE["DGRNet_x2"], "D"),
        "ECGFounder-Frozen": ("Frozen", PALETTE["Frozen"], "v"),
        "ECGFounder-FT": ("FT", PALETTE["FT"], "^"),
        "G+S fusion": ("GS_ECG", PALETTE["GS_ECG"], "*"),
        "Official-EchoNext-Mini": ("Official", PALETTE["Official"], "X"),
    }

    # Panel A: Total params (M, log scale) vs Macro AUPRC
    for cc_name, (m_key, col, mk, offset) in mimic_map.items():
        r = cc[(cc["dataset"] == "MIMIC_v2") & (cc["model"] == ("GS-ECG" if cc_name == "G+S fusion" else cc_name))].iloc[0]
        params_m = float(r["total_params"]) / 1e6
        auprc = float(df1.loc[m_key, "mean_auprc"])
        sz = 115 if mk == "*" else 62
        ax1.scatter(params_m, auprc, color=col, marker=mk, s=sz, zorder=4, edgecolor="white", linewidth=0.7)
        ax1.annotate(f"{cc_name} ({auprc:.4f})", (params_m, auprc), xytext=offset,
                     textcoords="offset points", fontsize=7.8, color="#0f172a")

    for cc_name, (e_key, col, mk) in en_map.items():
        r = cc[(cc["dataset"] == "EchoNext") & (cc["model"] == ("GS-ECG" if cc_name == "G+S fusion" else cc_name))].iloc[0]
        params_m = float(r["total_params"]) / 1e6
        auprc = float(en1.loc[e_key, "mean_auprc"])
        sz = 105 if mk == "*" else 56
        ax1.scatter(params_m, auprc, facecolors="none", edgecolors=col, marker=mk, s=sz, linewidth=1.6, zorder=3)
        if cc_name == "Official-EchoNext-Mini":
            ax1.annotate(f"Official-EN-Mini ({auprc:.4f})", (params_m, auprc), xytext=(6, -3),
                         textcoords="offset points", fontsize=7.8, color=PALETTE["Official"])

    ax1.set_xscale("log")
    ax1.set_xticks([0.5, 1.0, 2.0, 5.0, 10.0, 32.0])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlim(0.48, 52.0)
    ax1.set_ylim(0.305, 0.358)
    ax1.set_xlabel("Total parameters (millions, log scale)", fontsize=9.5)
    ax1.set_ylabel("Macro AUPRC", fontsize=9.5)
    ax1.set_title("a  Parameter Efficiency vs. Discrimination", loc="left", fontsize=11, fontweight="bold", pad=10)
    _clean_ax(ax1, "both")
    ax1.legend(handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#334155", markersize=7, label="MIMIC-IV-Ext-SHD v2 (filled)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#334155", markersize=7, label="EchoNext-Mini test (hollow)"),
    ], loc="lower left", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.0)

    # Panel B: GPU B=128 latency vs Macro AUPRC (with CPU B=1 noted)
    for cc_name, (m_key, col, mk, _) in mimic_map.items():
        r = cc[(cc["dataset"] == "MIMIC_v2") & (cc["model"] == ("GS-ECG" if cc_name == "G+S fusion" else cc_name))].iloc[0]
        gpu_ms = float(r["gpu_b128_median_ms"])
        cpu_ms = float(r["cpu_b1_median_ms"])
        auprc = float(df1.loc[m_key, "mean_auprc"])
        sz = 115 if mk == "*" else 62
        ax2.scatter(gpu_ms, auprc, color=col, marker=mk, s=sz, zorder=4, edgecolor="white", linewidth=0.7)
        if cc_name == "ABL-dil":
            off2 = (6, 4)
        elif cc_name == "DGRNet":
            off2 = (6, -10)
        elif cc_name == "DGRNet_x2":
            off2 = (6, 3)
        elif cc_name == "G+S fusion":
            off2 = (-78, 7)
        elif cc_name == "Net1D-RandomInit":
            off2 = (-96, 5)
        elif cc_name == "ECGFounder-FT":
            off2 = (-82, -13)
        else:
            off2 = (-55, 7)
        ax2.annotate(f"{cc_name}\n(CPU {cpu_ms:.1f}ms)", (gpu_ms, auprc), xytext=off2,
                     textcoords="offset points", fontsize=7.4, color="#0f172a")

    for cc_name, (e_key, col, mk) in en_map.items():
        r = cc[(cc["dataset"] == "EchoNext") & (cc["model"] == ("GS-ECG" if cc_name == "G+S fusion" else cc_name))].iloc[0]
        gpu_ms = float(r["gpu_b128_median_ms"])
        cpu_ms = float(r["cpu_b1_median_ms"])
        auprc = float(en1.loc[e_key, "mean_auprc"])
        sz = 105 if mk == "*" else 56
        ax2.scatter(gpu_ms, auprc, facecolors="none", edgecolors=col, marker=mk, s=sz, linewidth=1.6, zorder=3)
        if cc_name == "Official-EchoNext-Mini":
            ax2.annotate(f"Official-EN-Mini\n(L=2500, CPU {cpu_ms:.1f}ms)", (gpu_ms, auprc),
                         xytext=(7, -6), textcoords="offset points", fontsize=7.4, color=PALETTE["Official"])

    ax2.set_xlim(0.0, 56.5)
    ax2.set_ylim(0.305, 0.358)
    ax2.set_xlabel("GPU batch=128 median forward latency (ms, RTX 6000 Ada)", fontsize=9.5)
    ax2.set_ylabel("Macro AUPRC", fontsize=9.5)
    ax2.set_title("b  Inference Latency vs. Discrimination", loc="left", fontsize=11, fontweight="bold", pad=10)
    _clean_ax(ax2, "both")

    return _save(fig, "fig_compute_cost_pareto")


def main() -> None:
    generated = []
    generated.extend(plot_core_models_and_contrasts())
    generated.extend(plot_time_windows_and_evaluable())
    generated.extend(plot_cross_system_generalization())
    generated.extend(plot_compute_cost_pareto())
    print("GENERATED_FIGURES:")
    for p in generated:
        sha = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
        print(f"  {p.name} ({p.stat().st_size:,} bytes, sha256={sha})")


if __name__ == "__main__":
    main()
