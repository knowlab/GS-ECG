#!/usr/bin/env python3
"""Step 8: Render unified 2×4 eight-panel measured Fig. 3 (Panels A–H across n = 300, 1k,
3k, full 30k), supplementary 4-budget S′-as-G 11×7 null figure (1×5), and combined
6-page vector figure atlas PDF.

Reads ONLY validation-split summary CSVs in reports_v2/core_fig_ade/.
Strict test-split seal is enforced before and after execution.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.what_mechanisms.common import assert_test_seal  # noqa: E402
WHAT_DIR = PROJECT_ROOT / "results" / "what_mechanisms"
REPORTS_ROOT = PROJECT_ROOT / "results" / "figures_rendered"

TARGET_BUDGETS = (300, 1000, 3000, 30161)
BUDGET_SHORT = {300: "300", 1000: "1k", 3000: "3k", 30161: "30k"}

FIG3_LABEL_ORDER = [
    "LVWT", "AS", "AR", "PR",
    "LVEF", "TR", "MR", "TRV", "RV", "SHD", "EFF",
]

CONCEPT_ORDER = [
    "voltage_hypertrophy",
    "rhythm_af_flutter",
    "pacing",
    "conduction_bbb_fasc",
    "infarct_stt",
    "pericarditis_ste",
    "age_sex",
]

CONCEPT_PLOT_LINES = {
    "voltage_hypertrophy": "Voltage",
    "rhythm_af_flutter": "Rhythm",
    "pacing": "Pacing",
    "conduction_bbb_fasc": "Conduc-\ntion",
    "infarct_stt": "Infarct\nST-T",
    "pericarditis_ste": "Pericard.\nSTE",
    "age_sex": "Age /\nsex",
}

GS_DIV_CMAP = LinearSegmentedColormap.from_list(
    "gs_div",
    ["#1F77B4", "#8CC0DF", "#F8FAFC", "#FDB863", "#E66101"],
    N=256,
)

BLUE_S = "#1F77B4"
ORANGE_G = "#E66101"
PURPLE_OV = "#5E3C99"
GREY_CEIL = "#6B7280"


def _setup_rc() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "axes.titlesize": 9.8,
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "axes.edgecolor": "#4B5563",
        "axes.linewidth": 0.75,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _draw_11x7_matrix(
    ax: plt.Axes,
    df_sub: pd.DataFrame,
    val_col: str,
    disp_col: str | None,
    sig_col: str | None,
    panel_title: str,
    show_group_labels: bool,
    norm: TwoSlopeNorm,
) -> None:
    gap = 0.36
    row_y = [float(r) if r < 4 else float(r) + gap for r in range(len(FIG3_LABEL_ORDER))]
    y_max = row_y[-1] + 0.52

    lookup = {(str(r["concept"]), str(r["label"])): r for _, r in df_sub.iterrows()}

    ax.set_xlim(-0.52, len(CONCEPT_ORDER) - 0.48)
    ax.set_ylim(y_max, -0.52)
    ax.set_xticks(range(len(CONCEPT_ORDER)))
    ax.set_xticklabels([CONCEPT_PLOT_LINES[c] for c in CONCEPT_ORDER], fontsize=7.1, color="#1F2937")
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=3.2)
    ax.set_yticks(row_y)
    ax.set_yticklabels(FIG3_LABEL_ORDER, fontsize=7.6, color="#1F2937")
    ax.tick_params(axis="y", length=0, pad=3.8)
    for sp in ax.spines.values():
        sp.set_visible(False)

    ax.set_title(panel_title, loc="left", fontsize=10.0, fontweight="bold", pad=26, color="#111827")

    for r_idx, lab in enumerate(FIG3_LABEL_ORDER):
        yc = row_y[r_idx]
        for c_idx, concept in enumerate(CONCEPT_ORDER):
            rec = lookup[(concept, lab)]
            is_ev = bool(rec["evaluable_pos_ge30"])
            if is_ev:
                val = float(rec[val_col])
                fc = GS_DIV_CMAP(norm(np.clip(val, -4.0, 4.0)))
                if disp_col is not None and pd.notna(rec[disp_col]):
                    txt = str(rec[disp_col])
                    is_sig = "*" in txt
                else:
                    is_sig = bool(rec[sig_col]) if sig_col is not None else False
                    txt = f"{val:+.1f}{'*' if is_sig else ''}"
                    if txt in ("-0.0", "-0.0*"):
                        txt = txt.replace("-0.0", "+0.0")
                tcol = "#FFFFFF" if abs(val) >= 2.85 else "#111827"
                fw = "bold" if is_sig else "normal"
            else:
                fc = "#E5E7EB"
                txt = "n/a"
                tcol = "#6B7280"
                fw = "normal"

            rect = Rectangle(
                (c_idx - 0.5, yc - 0.5), 1.0, 1.0,
                facecolor=fc, edgecolor="#FFFFFF", linewidth=0.9, zorder=2,
            )
            ax.add_patch(rect)
            ax.text(c_idx, yc, txt, ha="center", va="center", fontsize=6.7, color=tcol, fontweight=fw, zorder=3)

            bstyle = str(rec["focal_box_style"])
            if bstyle in ("solid", "dashed"):
                ls = "-" if bstyle == "solid" else "--"
                lw = 1.45 if bstyle == "solid" else 1.15
                box = Rectangle(
                    (c_idx - 0.482, yc - 0.482), 0.964, 0.964,
                    fill=False, edgecolor="#111827", linewidth=lw, linestyle=ls, zorder=5,
                )
                ax.add_patch(box)

    ax.axhline(3.5 + gap / 2.0, color="#CBD5E1", linewidth=0.95, zorder=4)
    if show_group_labels:
        ax.text(-1.28, 1.5, "structural", rotation=90, ha="center", va="center", fontsize=7.8, color="#4B5563")
        ax.text(-1.28, 7.0 + gap, "function / haemodynamic", rotation=90, ha="center", va="center", fontsize=7.8, color="#4B5563")


def render_fig3_abcdefgh(
    df_cells: pd.DataFrame,
    df_block_sum: pd.DataFrame,
    df_block_boot: pd.DataFrame,
    df_t4: pd.DataFrame,
    df_e_mac: pd.DataFrame,
    df_e_pl: pd.DataFrame,
) -> tuple[Path, Path]:
    _setup_rc()
    fig = plt.figure(figsize=(21.8, 11.6), dpi=300, facecolor="#FFFFFF")
    gs = GridSpec(
        2, 4, figure=fig,
        height_ratios=[1.26, 0.94],
        width_ratios=[1.04, 1.00, 1.00, 1.00],
        left=0.048, right=0.988, top=0.835, bottom=0.058,
        hspace=0.50, wspace=0.22,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[0, 3])

    gs_e = gs[1, 0].subgridspec(1, 2, width_ratios=[1.46, 0.94], wspace=0.07)
    ax_e_traj = fig.add_subplot(gs_e[0, 0])
    ax_e_hist = fig.add_subplot(gs_e[0, 1], sharey=ax_e_traj)

    ax_f = fig.add_subplot(gs[1, 1])
    ax_g = fig.add_subplot(gs[1, 2])
    ax_h = fig.add_subplot(gs[1, 3])

    # Title & Subtitle
    fig.text(
        0.018, 0.974,
        "Fig. 3   What G and S each bring",
        fontsize=14.4, fontweight="bold", color="#111827", ha="left", va="top",
    )
    fig.text(
        0.018, 0.943,
        "All eight panels measured on validation splits under strict protocol (zero val early stopping; MIMIC-IV-Ext-SHD v2 val n = 7,603; "
        "Panel H includes EchoNext val n = 4,626; exploratory; test strictly sealed).\n"
        "Top (A–D): stratum-interaction Iw × 100 = (ΔW₁ − ΔW₀) × 100 across 11 labels × 7 independent ECG concepts at n = 300 (R=5), 1k (R=3), 3k (R=3), "
        "and full 30k (R=3) (pos < 30 marked n/a; boxes = 6 pre-specified pairs; * 95% CI excludes 0, B = 2,000).",
        fontsize=8.1, color="#4B5563", ha="left", va="top", linespacing=1.35,
    )

    norm = TwoSlopeNorm(vmin=-4.0, vcenter=0.0, vmax=4.0)

    # Top Row: Panels A–D (4 budgets: 300, 1k, 3k, full 30k)
    _draw_11x7_matrix(
        ax_a, df_cells[df_cells["n_patients"] == 300],
        val_col="iw_x100", disp_col="iw_display_x100", sig_col="iw_sig95",
        panel_title="A   n = 300", show_group_labels=True, norm=norm,
    )
    _draw_11x7_matrix(
        ax_b, df_cells[df_cells["n_patients"] == 1000],
        val_col="iw_x100", disp_col="iw_display_x100", sig_col="iw_sig95",
        panel_title="B   n = 1k", show_group_labels=False, norm=norm,
    )
    _draw_11x7_matrix(
        ax_c, df_cells[df_cells["n_patients"] == 3000],
        val_col="iw_x100", disp_col="iw_display_x100", sig_col="iw_sig95",
        panel_title="C   n = 3k", show_group_labels=False, norm=norm,
    )
    _draw_11x7_matrix(
        ax_d, df_cells[df_cells["n_patients"] == 30161],
        val_col="iw_x100", disp_col="iw_display_x100", sig_col="iw_sig95",
        panel_title="D   full (30k)", show_group_labels=False, norm=norm,
    )

    # Shared compact colorbar centered beneath A–D in inter-row margin
    pos_a = ax_a.get_position()
    pos_d = ax_d.get_position()
    cbar_w = 0.24
    cbar_x = 0.5 * (pos_a.x0 + pos_d.x1) - cbar_w / 2.0
    cbar_y = pos_a.y0 - 0.036
    cbar_ax = fig.add_axes([cbar_x, cbar_y, cbar_w, 0.0145])
    sm = plt.cm.ScalarMappable(cmap=GS_DIV_CMAP, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal", ticks=[-4, -2, 0, 2, 4])
    cb.ax.set_xticklabels(["−4 (S better)", "−2", "0", "+2", "+4 (G better)"], fontsize=7.5, color="#374151")
    cb.ax.tick_params(length=2.5, pad=2)
    cb.outline.set_linewidth(0.55)
    cb.outline.set_edgecolor("#64748B")
    cb.set_label("Iw × 100  (AUROC percentage points)", fontsize=7.6, color="#374151", labelpad=2)

    # Panel E: Split Panel (Left = 4-budget block contrast trajectory vs S' null 95% band; Right = 30k S' null histogram)
    dir_rows = df_block_sum[df_block_sum["contrast_type"] == "direction_aligned"].set_index("n_patients")
    raw_rows = df_block_sum[df_block_sum["contrast_type"] == "raw_signed"].set_index("n_patients")
    b30 = df_block_boot[df_block_boot["n_patients"] == 30161]

    xs = np.arange(len(TARGET_BUDGETS), dtype=np.float64)
    g_dir = np.array([float(dir_rows.loc[n, "g_block_point_x100"]) for n in TARGET_BUDGETS])
    g_dir_lo = np.array([float(dir_rows.loc[n, "g_block_ci95_lo_x100"]) for n in TARGET_BUDGETS])
    g_dir_hi = np.array([float(dir_rows.loc[n, "g_block_ci95_hi_x100"]) for n in TARGET_BUDGETS])
    g_raw = np.array([float(raw_rows.loc[n, "g_block_point_x100"]) for n in TARGET_BUDGETS])
    sp_direct = np.array([float(dir_rows.loc[n, "sprime_direct_point_x100"]) for n in TARGET_BUDGETS])
    null_lo = np.array([float(dir_rows.loc[n, "sprime_sym_null_q025_x100"]) for n in TARGET_BUDGETS])
    null_hi = np.array([float(dir_rows.loc[n, "sprime_sym_null_q975_x100"]) for n in TARGET_BUDGETS])

    ymin = min(-4.6, float(np.min(g_dir_lo)) - 0.55)
    ymax = max(3.0, float(np.max(g_dir_hi)) + 0.65)

    ax_e_traj.fill_between(xs, null_lo, null_hi, color="#D1D5DB", alpha=0.65, zorder=1, label="S′↔S 95% null")
    ax_e_traj.axhline(0.0, color="#9CA3AF", lw=0.8, ls="--", zorder=2)
    ax_e_traj.plot(xs, sp_direct, color="#6B7280", lw=1.1, ls=":", marker=".", ms=4.0, zorder=3, label="S2−S direct")
    ax_e_traj.errorbar(
        xs, g_dir, yerr=[g_dir - g_dir_lo, g_dir_hi - g_dir],
        color=ORANGE_G, lw=2.0, marker="o", ms=5.0, capsize=3.0, zorder=5,
        label="dir-aligned (95% CI)",
    )
    ax_e_traj.plot(
        xs, g_raw, color="#D97706", lw=1.35, ls="--",
        marker="s", ms=4.2, markerfacecolor="#FFFFFF", markeredgecolor="#D97706", markeredgewidth=1.1,
        zorder=4, label="raw signed Iw",
    )

    for xi, yi in zip(xs, g_dir):
        dx = 0.09 if xi < 2.5 else -0.09
        ha = "left" if xi < 2.5 else "right"
        dy = 0.22 if yi >= 0 else -0.26
        va = "bottom" if yi >= 0 else "top"
        ax_e_traj.text(
            xi + dx, yi + dy, f"{yi:+.2f}",
            fontsize=6.6, color="#B44100", fontweight="bold", ha=ha, va=va,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.82),
            zorder=6,
        )

    ax_e_traj.set_xticks(xs)
    ax_e_traj.set_xticklabels([BUDGET_SHORT[n] for n in TARGET_BUDGETS], fontsize=7.6)
    ax_e_traj.set_xlim(-0.35, 3.38)
    ax_e_traj.set_ylim(ymin, ymax)
    ax_e_traj.set_xlabel("labelled patients (n)", fontsize=8.3, color="#1F2937")
    ax_e_traj.set_ylabel("Block contrast × 100 (linked − unlinked)", fontsize=8.1, color="#1F2937")
    ax_e_traj.set_title(
        "E   Block test across n vs S′-as-G null\n      (5 evaluable focal vs 45 unlinked)",
        loc="left", fontsize=9.4, fontweight="bold", pad=10, color="#111827",
    )
    ax_e_traj.spines["top"].set_visible(False)
    ax_e_traj.spines["right"].set_visible(False)
    ax_e_traj.grid(axis="y", color="#F1F5F9", linewidth=0.7, zorder=0)
    ax_e_traj.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", framealpha=0.92, edgecolor="#E5E7EB", fontsize=6.3)

    # Right sub-panel of E: full (30k) S'-as-G 2,000-draw horizontal null histogram
    null_sym_30 = b30["sprime_sym_null_dir_aligned_x100"].to_numpy(dtype=np.float64)
    null_dir_30 = b30["sprime_direct_dir_aligned_x100"].to_numpy(dtype=np.float64)
    obs_30_dir = float(dir_rows.loc[30161, "g_block_point_x100"])
    obs_30_lo = float(dir_rows.loc[30161, "g_block_ci95_lo_x100"])
    obs_30_hi = float(dir_rows.loc[30161, "g_block_ci95_hi_x100"])
    obs_30_raw = float(raw_rows.loc[30161, "g_block_point_x100"])
    p30_sym = float(dir_rows.loc[30161, "p_emp_vs_sym_null_twosided"])

    bins = np.linspace(ymin + 0.2, ymax - 0.2, 46)
    ax_e_hist.hist(null_sym_30, bins=bins, orientation="horizontal", color="#D1D5DB", edgecolor="#9CA3AF", lw=0.35, alpha=0.92)
    ax_e_hist.hist(null_dir_30, bins=bins, orientation="horizontal", histtype="step", color="#4B5563", lw=1.1, ls=":")
    ax_e_hist.axhline(0.0, color="#9CA3AF", lw=0.8, ls="--", zorder=2)
    ax_e_hist.axhspan(obs_30_lo, obs_30_hi, color=ORANGE_G, alpha=0.11, zorder=1)
    ax_e_hist.axhline(obs_30_dir, color=ORANGE_G, lw=2.0, zorder=5)
    ax_e_hist.axhline(obs_30_raw, color="#D97706", lw=1.2, ls="--", zorder=4)

    hxmax = ax_e_hist.get_xlim()[1] * 1.15
    ax_e_hist.set_xlim(0.0, hxmax)
    ax_e_hist.spines["top"].set_visible(False)
    ax_e_hist.spines["right"].set_visible(False)
    ax_e_hist.tick_params(axis="y", labelleft=False, length=0)
    ax_e_hist.set_xlabel("30k null\n(B = 2,000)", fontsize=7.6, color="#374151")
    ax_e_hist.text(
        hxmax * 0.05, obs_30_dir + 0.16,
        f"full (30k):\n{obs_30_dir:+.2f}\n(p={p30_sym:.3f})",
        fontsize=6.6, color="#B44100", fontweight="bold", ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="none", alpha=0.85),
    )

    # Panel F: Task 4 LVWT AUPRC vs n (S, G, G + 12-lead uV DirectAmpHead)
    t4 = df_t4.sort_values("n_patients")
    x_n = t4["n_patients"].to_numpy(dtype=np.float64)
    y_s = t4["S_lvwt_auprc"].to_numpy(dtype=np.float64)
    y_g = t4["G_base_lvwt_auprc"].to_numpy(dtype=np.float64)
    y_amp = t4["G_amp12_direct_lvwt_auprc"].to_numpy(dtype=np.float64)

    ax_f.plot(x_n, y_s, color=BLUE_S, lw=2.0, marker="o", ms=4.8, label="S", zorder=4)
    ax_f.plot(x_n, y_g, color=ORANGE_G, lw=2.0, marker="o", ms=4.8, label="G", zorder=3)
    ax_f.plot(
        x_n, y_amp, color=ORANGE_G, lw=1.75, ls="--",
        marker="D", ms=4.8, markerfacecolor="#FFFFFF", markeredgecolor=ORANGE_G, markeredgewidth=1.4,
        label="G + 12-lead µV amplitude", zorder=5,
    )
    ax_f.set_xscale("log")
    ax_f.set_xticks([100, 300, 1000, 3000, 10000, 30161])
    ax_f.set_xticklabels(["100", "300", "1k", "3k", "10k", "30k"])
    ax_f.set_xlim(75, 42000)
    ax_f.set_ylim(0.295, 0.482)
    ax_f.set_xlabel("labelled patients (n)", fontsize=8.3, color="#1F2937")
    ax_f.set_ylabel("LVWT AUPRC", fontsize=8.3, color="#1F2937")
    ax_f.set_title(
        "F   Signal: S's LVWT edge is partly absolute voltage,\n      mostly morphology",
        loc="left", fontsize=9.4, fontweight="bold", pad=10, color="#111827",
    )
    ax_f.spines["top"].set_visible(False)
    ax_f.spines["right"].set_visible(False)
    ax_f.grid(True, which="major", color="#F1F5F9", linewidth=0.7)
    ax_f.tick_params(which="minor", length=0)
    ax_f.annotate(
        "amplitude closes\n27–40% of the gap",
        xy=(30161.0, float(y_amp[-1])),
        xytext=(120.0, 0.453),
        fontsize=7.5, color="#374151", ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color="#6B7280", lw=1.0, shrinkA=4, shrinkB=5),
    )
    ax_f.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", framealpha=0.92, edgecolor="#E5E7EB", fontsize=7.4)

    # Panel G: Macro-11 Spearman rho(G, S) vs same-family ceiling rho(S, S')
    em = df_e_mac[df_e_mac["cohort_mode"] == "MIMIC_strict"].sort_values("n_patients")
    xe = em["n_patients"].to_numpy(dtype=np.float64)
    rho_gs = em["rho_G_S"].to_numpy(dtype=np.float64)
    rho_ss = em["rho_S_S2"].to_numpy(dtype=np.float64)

    ax_g.fill_between(xe, rho_gs, rho_ss, color="#DDD6FE", alpha=0.45, zorder=1)
    ax_g.plot(
        xe, rho_ss, color=GREY_CEIL, lw=1.8, ls=":",
        marker="o", ms=4.5, label="ρ(S,S′): same-family ceiling", zorder=3,
    )
    ax_g.plot(
        xe, rho_gs, color=PURPLE_OV, lw=2.1, ls="-",
        marker="o", ms=4.8, label="ρ(G,S)", zorder=4,
    )
    gap_30k = float(rho_ss[-1] - rho_gs[-1])
    ax_g.annotate(
        "", xy=(30161.0, float(rho_ss[-1]) - 0.008), xytext=(30161.0, float(rho_gs[-1]) + 0.008),
        arrowprops=dict(arrowstyle="<->", color=PURPLE_OV, lw=1.0),
    )
    ax_g.text(
        21500.0, 0.5 * (float(rho_ss[-1]) + float(rho_gs[-1])),
        f"gap {gap_30k:.2f}",
        fontsize=7.8, color=PURPLE_OV, fontweight="bold", ha="right", va="center",
    )
    ax_g.set_xscale("log")
    ax_g.set_xticks([100, 300, 1000, 3000, 10000, 30161])
    ax_g.set_xticklabels(["100", "300", "1k", "3k", "10k", "30k"])
    ax_g.set_xlim(75, 42000)
    ax_g.set_ylim(0.30, 1.02)
    ax_g.set_xlabel("labelled patients (n)", fontsize=8.3, color="#1F2937")
    ax_g.set_ylabel("Spearman ρ (macro, 11 labels)", fontsize=8.3, color="#1F2937")
    ax_g.set_title(
        "G   Overlap: G and S agree more as n grows,\n      but not fully",
        loc="left", fontsize=9.4, fontweight="bold", pad=10, color="#111827",
    )
    ax_g.spines["top"].set_visible(False)
    ax_g.spines["right"].set_visible(False)
    ax_g.grid(True, which="major", color="#F1F5F9", linewidth=0.7)
    ax_g.tick_params(which="minor", length=0)
    ax_g.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", framealpha=0.92, edgecolor="#E5E7EB", fontsize=7.4)

    # Panel H: Conditional log-OR(G | S) full-data dumbbell (MIMIC vs EchoNext)
    pl_m = df_e_pl[(df_e_pl["cohort_mode"] == "MIMIC_strict") & (df_e_pl["n_patients"] == 30161)].set_index("label")
    pl_e = df_e_pl[(df_e_pl["cohort_mode"] == "EchoNext") & (df_e_pl["n_patients"] == 26218)].set_index("label")

    gap_h = 0.36
    row_yh = [float(r) if r < 4 else float(r) + gap_h for r in range(len(FIG3_LABEL_ORDER))]
    for idx, lab in enumerate(FIG3_LABEL_ORDER):
        y = row_yh[idx]
        vm = float(pl_m.loc[lab, "cond_logOR_G_given_S"])
        ve = float(pl_e.loc[lab, "cond_logOR_G_given_S"])
        ax_h.plot([vm, ve], [y, y], color="#CBD5E1", lw=2.0, zorder=2)
        ax_h.scatter([vm], [y], color=BLUE_S, marker="o", s=36, zorder=4, label="MIMIC" if idx == 0 else None)
        ax_h.scatter([ve], [y], color=ORANGE_G, marker="s", s=34, zorder=4, label="EchoNext" if idx == 0 else None)

    ax_h.axhline(3.5 + gap_h / 2.0, color="#CBD5E1", linewidth=0.9, zorder=1)
    ax_h.set_yticks(row_yh)
    ax_h.set_yticklabels(FIG3_LABEL_ORDER, fontsize=7.7, color="#1F2937")
    ax_h.set_ylim(row_yh[-1] + 0.65, -0.65)
    ax_h.set_xlim(0.20, 0.96)
    ax_h.set_xlabel("log-OR of G given S (full data)", fontsize=8.3, color="#1F2937")
    ax_h.set_title(
        "H   Question: G's independent signal is\n      largest for LVEF, TR, RV, SHD",
        loc="left", fontsize=9.4, fontweight="bold", pad=10, color="#111827",
    )
    ax_h.spines["top"].set_visible(False)
    ax_h.spines["right"].set_visible(False)
    ax_h.grid(axis="x", color="#F1F5F9", linewidth=0.7, zorder=0)
    ax_h.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", framealpha=0.92, edgecolor="#E5E7EB", fontsize=7.4)

    out_pdf = REPORTS_ROOT / "Figure_Fig3_What_G_and_S_Bring_ABCDEF.pdf"
    out_png = REPORTS_ROOT / "Figure_Fig3_What_G_and_S_Bring_ABCDEF.png"
    REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
    return out_pdf, out_png


def render_supp_sprime_null(df_cells: pd.DataFrame) -> tuple[Path, Path]:
    _setup_rc()
    fig = plt.figure(figsize=(22.2, 6.2), dpi=300, facecolor="#FFFFFF")
    gs = GridSpec(
        1, 5, figure=fig,
        width_ratios=[1.04, 1.00, 1.00, 1.00, 1.12],
        left=0.045, right=0.988, top=0.755, bottom=0.145,
        wspace=0.23,
    )
    ax_m = [fig.add_subplot(gs[0, i]) for i in range(4)]
    ax_e = fig.add_subplot(gs[0, 4])

    fig.text(
        0.018, 0.962,
        "Supplementary Fig.   S′-as-G Same-Family Null Control Across All Four Budgets (11 Labels × 7 Concepts)",
        fontsize=13.2, fontweight="bold", color="#111827", ha="left", va="top",
    )
    fig.text(
        0.018, 0.908,
        "Replacing generalist G with an independent-seed specialist S′ (DGRNet seed S2) across n = 300, 1k, 3k, and full 30k under the identical [−4, +4] color scale "
        "collapses cellwise Iw tightly around zero as n grows, confirming that Fig. 3 A–D patterns reflect cross-family differences rather than seed noise.",
        fontsize=8.1, color="#4B5563", ha="left", va="top",
    )

    norm = TwoSlopeNorm(vmin=-4.0, vcenter=0.0, vmax=4.0)
    titles = ["A   S′-as-G null, n = 300", "B   S′-as-G null, n = 1k", "C   S′-as-G null, n = 3k", "D   S′-as-G null, full (30k)"]
    for idx, (ax, n_pat, title) in enumerate(zip(ax_m, TARGET_BUDGETS, titles)):
        _draw_11x7_matrix(
            ax, df_cells[df_cells["n_patients"] == n_pat],
            val_col="iw_sprime_x100", disp_col=None, sig_col="iw_sprime_sig95",
            panel_title=title, show_group_labels=(idx == 0), norm=norm,
        )

    pos_0 = ax_m[0].get_position()
    pos_3 = ax_m[3].get_position()
    cbar_w = 0.24
    cbar_x = 0.5 * (pos_0.x0 + pos_3.x1) - cbar_w / 2.0
    cbar_ax = fig.add_axes([cbar_x, 0.052, cbar_w, 0.024])
    sm = plt.cm.ScalarMappable(cmap=GS_DIV_CMAP, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal", ticks=[-4, -2, 0, 2, 4])
    cb.ax.set_xticklabels(["−4 (S better)", "−2", "0", "+2", "+4 (S′ better)"], fontsize=7.4, color="#374151")
    cb.outline.set_linewidth(0.55)
    cb.set_label("Iw (S′ vs S) × 100  (same scale as Fig. 3 A–D)", fontsize=7.6, color="#374151", labelpad=2)

    # Panel E: Dispersion of all 50 evaluable cells across all 4 budgets (G vs S paired against S' vs S)
    groups = []
    for n_pat, lbl, col_g in (
        (30161, "30k", ORANGE_G),
        (3000, "3k", "#D97706"),
        (1000, "1k", BLUE_S),
        (300, "300", "#0284C7"),
    ):
        ev = df_cells[(df_cells["n_patients"] == n_pat) & (df_cells["evaluable_pos_ge30"])]
        groups.append((f"G vs S ({lbl})", ev, "iw_x100", col_g))
        groups.append((f"S′ null ({lbl})", ev, "iw_sprime_x100", GREY_CEIL))

    rng = np.random.default_rng(202612)
    y_positions = [7.2, 6.3, 5.1, 4.2, 3.0, 2.1, 0.9, 0.0]
    x_clip_lo, x_clip_hi = -6.8, 6.8

    ax_e.axvline(0.0, color="#94A3B8", lw=0.9, ls="--", zorder=1)
    for y0, (_, sub_df, col, color) in zip(y_positions, groups):
        vals = sub_df[col].to_numpy(dtype=np.float64)
        is_foc = sub_df["is_focal_prespec"].to_numpy(dtype=bool)
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        ax_e.plot([np.clip(q25, x_clip_lo, x_clip_hi), np.clip(q75, x_clip_lo, x_clip_hi)], [y0, y0], color=color, lw=4.5, alpha=0.35, solid_capstyle="round", zorder=2)
        ax_e.scatter([med], [y0], color="#111827", marker="|", s=105, lw=1.8, zorder=5)

        jit = rng.uniform(-0.16, 0.16, size=len(vals))
        in_rng = (vals >= x_clip_lo) & (vals <= x_clip_hi)
        ax_e.scatter(vals[(~is_foc) & in_rng], y0 + jit[(~is_foc) & in_rng], color=color, alpha=0.58, s=14, edgecolor="none", zorder=3)
        ax_e.scatter(
            vals[is_foc & in_rng], y0 + jit[is_foc & in_rng], color=color, s=34,
            edgecolor="#111827", linewidth=0.9, zorder=4,
        )
        if np.any(vals > x_clip_hi):
            ax_e.scatter([x_clip_hi], [y0], marker=">", color=color, edgecolor="#111827", lw=0.6, s=36, zorder=5)
        if np.any(vals < x_clip_lo):
            ax_e.scatter([x_clip_lo], [y0], marker="<", color=color, edgecolor="#111827", lw=0.6, s=36, zorder=5)

        sd_val = float(np.std(vals, ddof=1))
        ax_e.text(10.1, y0, f"SD {sd_val:.2f}", fontsize=6.8, color="#374151", va="center", ha="right")

    ax_e.set_yticks(y_positions)
    ax_e.set_yticklabels([g[0] for g in groups], fontsize=7.4, color="#1F2937")
    ax_e.set_xlim(-7.4, 10.4)
    ax_e.set_xticks([-6, -4, -2, 0, 2, 4, 6])
    ax_e.set_ylim(-1.45, 7.85)
    ax_e.set_xlabel("Cellwise Iw × 100 (50 evaluable cells; triangles = |Iw|>6.8)", fontsize=7.6, color="#1F2937")
    ax_e.set_title("E   Cellwise dispersion across n", loc="left", fontsize=10.0, fontweight="bold", pad=26, color="#111827")
    ax_e.spines["top"].set_visible(False)
    ax_e.spines["right"].set_visible(False)
    ax_e.grid(axis="x", color="#F1F5F9", linewidth=0.7, zorder=0)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#64748B", markeredgecolor="#111827", ms=5.5, lw=0, label="5 evaluable focal pairs"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#94A3B8", alpha=0.65, ms=4.5, lw=0, label="45 unlinked cells"),
        Line2D([0], [0], color="#64748B", lw=4.0, alpha=0.35, label="IQR & median"),
    ]
    ax_e.legend(handles=legend_handles, loc="lower left", ncol=2, frameon=True, facecolor="#FFFFFF", framealpha=0.92, edgecolor="#E5E7EB", fontsize=6.0)

    out_pdf = REPORTS_ROOT / "Figure_Supp_Fig3_Sprime_Null_11x7.pdf"
    out_png = REPORTS_ROOT / "Figure_Supp_Fig3_Sprime_Null_11x7.png"
    REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_pdf, out_png


def build_combined_figure_pack() -> Path:
    pdf_list = [
        REPORTS_ROOT / "Figure_Fig3_What_G_and_S_Bring_ABCDEF.pdf",
        REPORTS_ROOT / "Figure_Supp_Fig3_Sprime_Null_11x7.pdf",
        REPORTS_ROOT / "Figure_Core_GS_Complementarity_ADE.pdf",
        REPORTS_ROOT / "Figure_Supp_PanelD_dW1_vs_Iw_Views.pdf",
        REPORTS_ROOT / "Figure_Supp_Task4_G_VoltageHead.pdf",
        REPORTS_ROOT / "Figure_Supp_EchoNext_DE_and_G150_Bridge.pdf",
    ]
    for p in pdf_list:
        if not p.exists():
            raise FileNotFoundError(f"Missing standalone figure PDF for merge: {p}")

    out_atlas = REPORTS_ROOT / "GS_ECG_combined_figures_atlas.pdf"
    cmd = ["pdfunite", *[str(p) for p in pdf_list], str(out_atlas)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"pdfunite failed (code={res.returncode}): {res.stderr}")
    return out_atlas


def main() -> None:
    assert_test_seal()

    df_cells = pd.read_csv(WHAT_DIR / "concept_matrix_11x7_all_budgets_cells.csv")
    df_block_sum = pd.read_csv(WHAT_DIR / "concept_matrix_11x7_block_contrast_summary.csv")
    df_block_boot = pd.read_csv(WHAT_DIR / "concept_matrix_11x7_block_bootstrap_draws.csv")
    df_t4 = pd.read_csv(WHAT_DIR / "voltage_restoration_lvwt_gap_closure.csv")
    df_e_mac = pd.read_csv(WHAT_DIR / "rank_overlap_macro_spearman.csv")
    df_e_pl = pd.read_csv(WHAT_DIR / "mimic_iv_ext_shd_rank_overlap_per_finding.csv")

    assert len(df_cells) == 308, f"Expected 308 cell rows, got {len(df_cells)}"
    assert len(df_block_sum) == 16, f"Expected 16 block summary rows, got {len(df_block_sum)}"
    assert len(df_block_boot) == 8000, f"Expected 8000 bootstrap rows, got {len(df_block_boot)}"
    assert len(df_t4) == 6, f"Expected 6 Task 4 rows, got {len(df_t4)}"

    fig3_pdf, _ = render_fig3_abcdefgh(df_cells, df_block_sum, df_block_boot, df_t4, df_e_mac, df_e_pl)
    print(f"[Step8] Rendered 8-panel Fig. 3 A-H: {fig3_pdf} ({fig3_pdf.stat().st_size / 1024:.1f} KB)", flush=True)

    supp_pdf, _ = render_supp_sprime_null(df_cells)
    print(f"[Step8] Rendered 4-budget Supp S'-null 11x7: {supp_pdf} ({supp_pdf.stat().st_size / 1024:.1f} KB)", flush=True)

    atlas_pdf = build_combined_figure_pack()
    print(f"[Step8] Rebuilt 6-page vector Figure Atlas PDF: {atlas_pdf} ({atlas_pdf.stat().st_size / 1024:.1f} KB)", flush=True)

    assert_test_seal()
    print("[Step8] TEST SEAL VERIFIED.", flush=True)


if __name__ == "__main__":
    main()
