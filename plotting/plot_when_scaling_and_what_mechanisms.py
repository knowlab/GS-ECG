#!/usr/bin/env python3
"""Step 5: Generate publication-grade vector PDF + 300-DPI PNG figures for Panels A-E, EchoNext bridge, and Task 4."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.what_mechanisms.common import (  # noqa: E402
    CONCEPT_DISPLAY,
    CONCEPT_ORDER,
    assert_test_seal,
)
WHEN_DIR = PROJECT_ROOT / "results" / "when_label_budget_scaling"
WHAT_DIR = PROJECT_ROOT / "results" / "what_mechanisms"
REPORTS_ROOT = PROJECT_ROOT / "results" / "figures_rendered"

# Clean publication rcParams following scientific-figure-making house style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10.5,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "legend.fontsize": 8.4,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.15,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})

COL_S = "#1F6FB2"        # Specialist S (DGRNet) - deep blue
COL_G = "#D95F02"        # Generalist G_echo (frozen) - burnt orange
COL_GFT = "#B87333"      # G_FT (fine-tuned) - bronze/amber
COL_GS = "#6A3D9A"       # equal-logit G+S - royal purple
COL_GE2 = "#2A9D8F"      # G_echo x 2 / DirectAmp - teal
COL_NEUT = "#5C5C5C"     # Neutral gray

N_TICKS = [100, 300, 1000, 3000, 10000, 30161]
N_LABELS = ["100", "300", "1k", "3k", "10k", "30k"]
D_BUDGETS = [300, 1000, 3000, 30161]
D_LABELS = ["n = 300", "1k", "3k", "full (30k)"]


def _save_fig(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.16)
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print(f"[Step5] Saved {stem.with_suffix('.pdf')} & .png", flush=True)


def _add_cbar(fig: plt.Figure, im: Any, cax: plt.Axes, vlim: float) -> None:
    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=8.2, length=2.5)
    cbar.set_ticks([-vlim, 0.0, vlim])
    cbar.set_ticklabels([f"-{vlim:.2f}\n(S > G)", "0\n(equal)", f"+{vlim:.2f}\n(G > S)"])
    cbar.outline.set_visible(False)


def _plot_heatmap_on_ax(
    ax: plt.Axes,
    df_sum: pd.DataFrame,
    cohort_mode: str,
    agg_view: str,
    metric_col: str,
    lo_col: str,
    hi_col: str,
    budgets: list[int],
    xlabels: list[str],
    title: str,
    vlim: float = 0.05,
    show_ylabels: bool = True,
) -> Any:
    sub = df_sum[(df_sum["cohort_mode"] == cohort_mode) & (df_sum["agg_view"] == agg_view)]
    mat = np.full((len(CONCEPT_ORDER), len(budgets)), np.nan, dtype=np.float64)
    sig = np.zeros_like(mat, dtype=bool)
    for r, c in enumerate(CONCEPT_ORDER):
        for col_i, n in enumerate(budgets):
            hit = sub[(sub["concept"] == c) & (sub["n_patients"] == n)]
            if len(hit) == 1:
                row = hit.iloc[0]
                mat[r, col_i] = float(row[metric_col])
                lo, hi = float(row[lo_col]), float(row[hi_col])
                if np.isfinite(lo) and np.isfinite(hi) and ((lo > 0) or (hi < 0)):
                    sig[r, col_i] = True

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="#EFEFEF")
    norm = TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=vlim)
    im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto")

    ax.set_xticks(np.arange(len(budgets)))
    ax.set_xticklabels(xlabels)
    ax.set_yticks(np.arange(len(CONCEPT_ORDER)))
    if show_ylabels:
        ax.set_yticklabels([CONCEPT_DISPLAY[c] for c in CONCEPT_ORDER], fontsize=8.8)
    else:
        ax.set_yticklabels([])

    ax.set_xticks(np.arange(-0.5, len(budgets), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(CONCEPT_ORDER), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    for sp in ax.spines.values():
        sp.set_visible(False)

    for r in range(mat.shape[0]):
        for col_i in range(mat.shape[1]):
            v = mat[r, col_i]
            if not np.isfinite(v):
                ax.text(col_i, r, "n/a", ha="center", va="center", fontsize=8.0, color="#888888")
                continue
            star = "*" if sig[r, col_i] else ""
            txt_col = "white" if abs(v) > 0.62 * vlim else "#1A1A1A"
            weight = "bold" if sig[r, col_i] else "normal"
            ax.text(col_i, r, f"{v:+.3f}{star}", ha="center", va="center", fontsize=8.4, color=txt_col, fontweight=weight)

    ax.set_title(title, loc="left", pad=8)
    return im


def make_core_figure_ade() -> None:
    df_a = pd.read_csv(WHEN_DIR / "mimic_iv_ext_shd_scaling_curves.csv")
    df_b = pd.read_csv(WHEN_DIR / "mimic_iv_ext_shd_same_family_contrasts.csv")
    df_c = pd.read_csv(WHEN_DIR / "mimic_iv_ext_shd_per_finding_crossovers.csv")
    df_d = pd.read_csv(WHAT_DIR / "concept_strata_summary.csv")
    df_e = pd.read_csv(WHAT_DIR / "rank_overlap_macro_spearman.csv")
    df_fk = pd.read_csv(WHAT_DIR / "concept_strata_null_audit.csv")
    max_fake_err = float(df_fk["fake_g_iw_maxabs"].max())

    a_str = df_a[df_a["protocol"] == "strict"]
    b_str = df_b[df_b["protocol"] == "strict"]
    c_str = df_c[(df_c["protocol"] == "strict") & (df_c["reference"] == "G_echo")]
    c_str_ft = df_c[(df_c["protocol"] == "strict") & (df_c["reference"] == "G_FT")]
    e_str = df_e[df_e["cohort_mode"] == "MIMIC_strict"].sort_values("n_patients")

    fig = plt.figure(figsize=(17.2, 10.0))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.0, 1.12], hspace=0.38, figure=fig)
    gs_top = outer[0].subgridspec(1, 3, wspace=0.28)
    # Bottom: Panel D (width 5.6) + thin cbar (0.22) + generous spacer (0.85) + Panel E (4.5)
    gs_bot = outer[1].subgridspec(1, 4, width_ratios=[5.6, 0.22, 0.78, 4.6], wspace=0.08)

    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_c = fig.add_subplot(gs_top[0, 2])
    ax_d = fig.add_subplot(gs_bot[0, 0])
    cax_d = fig.add_subplot(gs_bot[0, 1])
    ax_e = fig.add_subplot(gs_bot[0, 3])

    # --- Panel A: Strict Scaling Curves ---
    for m, label, col, ls, mk, lw in (
        ("S", "S (DGRNet 0.73M)", COL_S, "-", "o", 2.2),
        ("G_echo", "G (frozen, echo head)", COL_G, "-", "s", 2.1),
        ("G_FT", "G fine-tuned", COL_GFT, "--", "^", 1.9),
        ("GS_logit_equal", "equal-logit G+S (equal logit)", COL_GS, "-", "D", 2.4),
    ):
        sub = a_str[a_str["method"] == m].sort_values("n_patients")
        x = sub["n_patients"].to_numpy()
        y = sub["macro_auprc"].to_numpy()
        lo = sub["macro_auprc_lo"].to_numpy()
        hi = sub["macro_auprc_hi"].to_numpy()
        ax_a.plot(x, y, linestyle=ls, marker=mk, color=col, linewidth=lw, markersize=5.2, label=label)
        ax_a.fill_between(x, lo, hi, color=col, alpha=0.13, linewidth=0)

    mac_ge = c_str[c_str["label"] == "Macro_11"].iloc[0]
    mac_ft = c_str_ft[c_str_ft["label"] == "Macro_11"].iloc[0]
    if pd.notna(mac_ge["n_star_point"]):
        nv = float(mac_ge["n_star_point"])
        ax_a.axvline(nv, color="#777777", linestyle=":", linewidth=1.1)
        ax_a.text(nv * 0.90, 0.168, f"S ≥ G\n≈{nv/1000:.1f}k", ha="right", va="bottom", fontsize=8.0, color="#555555")
    if pd.notna(mac_ft["n_star_point"]):
        nv2 = float(mac_ft["n_star_point"])
        ax_a.axvline(nv2, color="#999999", linestyle=":", linewidth=1.1)
        ax_a.text(nv2 * 1.10, 0.168, f"S ≥ G-FT\n≈{nv2/1000:.1f}k", ha="left", va="bottom", fontsize=8.0, color="#666666")

    ax_a.set_xscale("log")
    ax_a.set_xticks(N_TICKS)
    ax_a.set_xticklabels(N_LABELS)
    ax_a.set_ylim(0.162, 0.378)
    ax_a.set_xlabel("Labelled patients (n)")
    ax_a.set_ylabel("Macro AUPRC (11 labels)")
    ax_a.set_title("A  Data size (strict internal early-stop)", loc="left", pad=8)
    ax_a.grid(axis="y", color="#E6E6E6", linewidth=0.7)
    ax_a.legend(loc="upper left", fontsize=8.2)

    # --- Panel B: Paired Gain Trade-off with Uncertainty ---
    ax_b.axhline(0.0, color="#333333", linewidth=0.9, linestyle="-")
    offsets = {
        "GS_logit_equal_minus_S_x2_raw_equal": 0.93,
        "GS_logit_equal_minus_G_echo": 1.0,
        "GS_logit_equal_minus_G_FT": 1.07,
        "GS_cached_logit_equal_minus_G_echo_x2_logit_equal": 1.03,
    }
    for cname, lbl, col, ls, mk in (
        ("GS_logit_equal_minus_S_x2_raw_equal", "GS − S×2 (G added to S)", COL_S, "-", "o"),
        ("GS_logit_equal_minus_G_echo", "GS − G (S added to G)", COL_G, "-", "s"),
        ("GS_logit_equal_minus_G_FT", "GS − G_FT", COL_GFT, "--", "^"),
        ("GS_cached_logit_equal_minus_G_echo_x2_logit_equal", "GS − G×2 (same-family G)", COL_GE2, ":", "v"),
    ):
        sub = b_str[b_str["contrast"] == cname].sort_values("n_patients")
        if len(sub) == 0:
            continue
        x = sub["n_patients"].to_numpy(dtype=float) * offsets[cname]
        y = sub["macro_auprc_point_delta"].to_numpy()
        yerr_lo = np.maximum(0.0, y - sub["macro_auprc_boot_ci95_lo"].to_numpy())
        yerr_hi = np.maximum(0.0, sub["macro_auprc_boot_ci95_hi"].to_numpy() - y)
        ax_b.errorbar(
            x, y, yerr=[yerr_lo, yerr_hi], fmt=mk + ls, color=col, linewidth=2.0,
            markersize=5.0, capsize=2.8, elinewidth=1.1, label=lbl, alpha=0.92,
        )

    ax_b.set_xscale("log")
    ax_b.set_xticks(N_TICKS)
    ax_b.set_xticklabels(N_LABELS)
    ax_b.set_ylim(-0.013, 0.044)
    ax_b.set_xlabel("Labelled patients (n)")
    ax_b.set_ylabel("Δ Macro AUPRC (paired 95% CI)")
    ax_b.set_title("B  Complementary gain trades off with n", loc="left", pad=8)
    ax_b.grid(axis="y", color="#E6E6E6", linewidth=0.7)
    ax_b.legend(loc="upper left", fontsize=7.8, ncol=2, columnspacing=0.8, handletextpad=0.4)

    # --- Panel C: Per-Label Crossover n* (S >= G_echo) with Bootstrap 95% CI ---
    c_labs = c_str[c_str["label"] != "Macro_11"].copy()
    c_labs["sort_key"] = c_labs["n_star_point"].fillna(99999.0)
    c_labs = c_labs.sort_values("sort_key", ascending=False).reset_index(drop=True)  # earliest at top

    y_pos = np.arange(len(c_labs))
    cap_x = 30161.0
    for i, row in c_labs.iterrows():
        pt = row["n_star_point"]
        lo = row["n_star_ci95_lo"]
        hi = row["n_star_ci95_hi"]
        ax_c.axhline(i, color="#F0F0F0", linewidth=0.8, zorder=0)
        lo_plot = 100.0 if pd.isna(lo) else max(100.0, float(lo))
        hi_plot = cap_x if pd.isna(hi) else min(cap_x, float(hi))
        ax_c.plot([lo_plot, hi_plot], [i, i], color=COL_S, linewidth=1.8, alpha=0.50, zorder=2)
        if pd.isna(hi):
            ax_c.plot(cap_x, i, marker=">", color=COL_S, markersize=5.0, zorder=3)
        if pd.notna(pt):
            ax_c.scatter([float(pt)], [i], color=COL_S, s=34, zorder=4)
            txt = f"{float(pt):,.0f}"
            ax_c.text(
                float(pt), i + 0.24, txt, va="bottom", ha="center", fontsize=7.6, color="#1A1A1A",
                bbox=dict(facecolor="white", alpha=0.78, pad=0.35, edgecolor="none"), zorder=5,
            )
        else:
            ax_c.scatter([cap_x], [i], facecolors="white", edgecolors=COL_S, linewidths=1.5, s=34, zorder=4)
            ax_c.text(cap_x * 1.08, i, ">30k", va="center", ha="left", fontsize=7.8, color="#1A1A1A")

    if pd.notna(mac_ge["n_star_point"]):
        nv = float(mac_ge["n_star_point"])
        ax_c.axvline(nv, color="#777777", linestyle=":", linewidth=1.2, zorder=1)
        ax_c.text(nv * 0.90, 0.15, f"Macro\n{nv:,.0f}", fontsize=7.8, color="#555555", ha="right", va="bottom")

    ax_c.set_xscale("log")
    ax_c.set_xlim(85, 42000)
    ax_c.set_ylim(-0.6, len(c_labs) - 0.15)
    ax_c.set_xticks([100, 300, 1000, 3000, 10000, 30161])
    ax_c.set_xticklabels(["100", "300", "1k", "3k", "10k", "30k"])
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(c_labs["label"].tolist(), fontsize=9.0)
    ax_c.set_xlabel("n* where S ≥ G (AUPRC, 95% CI)")
    ax_c.set_title("C  Label crossover order (S catches G)", loc="left", pad=8)

    # --- Panel D: Real Empirical Concept Slice x n Heatmap ---
    sub_d = df_d[(df_d["cohort_mode"] == "MIMIC_strict_indep") & (df_d["agg_view"] == "Macro_evaluable") & (df_d["n_patients"].isin(D_BUDGETS))]
    max_abs_iw = float(np.nanmax(np.abs(sub_d["iw_point"].to_numpy())))
    vlim_d = max(0.04, min(0.06, math.ceil(max_abs_iw * 100.0) / 100.0))
    fk_str = "0" if max_fake_err == 0.0 else f"{max_fake_err:.1e}"
    im_d = _plot_heatmap_on_ax(
        ax_d, df_d,
        cohort_mode="MIMIC_strict_indep",
        agg_view="Macro_evaluable",
        metric_col="iw_point", lo_col="iw_lo", hi_col="iw_hi",
        budgets=D_BUDGETS, xlabels=D_LABELS,
        title=f"D  Concept slice × n: shift-invariant Iw = ΔW₁ − ΔW₀ (MIMIC indep.; fake-G err={fk_str})",
        vlim=vlim_d, show_ylabels=True,
    )
    _add_cbar(fig, im_d, cax_d, vlim_d)
    ax_d.set_xlabel("Labelled patients (n)  |  * 95% CI excludes 0 (exploratory MIMIC val)")

    # --- Panel E: Real Empirical Score Overlap Convergence ---
    xe = e_str["n_patients"].to_numpy()
    ax_e.plot(xe, e_str["rho_G_S"], "-o", color=COL_GS, linewidth=2.3, markersize=5.5, label="Spearman ρ(G_echo, S)")
    ax_e.fill_between(xe, e_str["rho_G_S_lo"], e_str["rho_G_S_hi"], color=COL_GS, alpha=0.14)

    ax_e.plot(xe, e_str["rho_GFT_S"], "--^", color=COL_GFT, linewidth=1.8, markersize=4.8, label="Spearman ρ(G_FT, S)")
    ax_e.fill_between(xe, e_str["rho_GFT_S_lo"], e_str["rho_GFT_S_hi"], color=COL_GFT, alpha=0.10)

    ax_e.plot(xe, e_str["rho_S_S2"], ":s", color=COL_NEUT, linewidth=1.8, markersize=4.5, label="Same-family ceiling ρ(S, S′)")
    ax_e.fill_between(xe, e_str["rho_S_S2_lo"], e_str["rho_S_S2_hi"], color=COL_NEUT, alpha=0.10)

    ax_e.set_xscale("log")
    ax_e.set_xticks(N_TICKS)
    ax_e.set_xticklabels(N_LABELS)
    ax_e.set_ylim(0.24, 1.02)
    ax_e.set_xlabel("Labelled patients (n)")
    ax_e.set_ylabel("Macro-11 Spearman rank correlation ρ")
    ax_e.set_title("E  Score overlap converges toward S–S′ ceiling", loc="left", pad=8)
    ax_e.grid(axis="y", color="#E6E6E6", linewidth=0.7)
    ax_e.legend(loc="lower right", fontsize=8.3)

    r0, r1 = float(e_str["rho_G_S"].iloc[0]), float(e_str["rho_G_S"].iloc[-1])
    b0, b1 = float(e_str["cond_logOR_G_given_S"].iloc[0]), float(e_str["cond_logOR_G_given_S"].iloc[-1])
    ax_e.text(
        0.04, 0.94,
        f"ρ(G, S): {r0:.2f} (n=100) → {r1:.2f} (30k)\nCond. log-OR(G|S): {b0:.2f} → {b1:.2f}",
        transform=ax_e.transAxes, ha="left", va="top", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8F8FA", edgecolor="#D8D8E0"),
    )

    fig.suptitle(
        "Where generalist (G) and specialist (S) ECG models complement each other, and when they converge",
        fontsize=14.0, fontweight="bold", x=0.06, ha="left", y=0.985,
    )
    fig.text(
        0.06, 0.942,
        "Exploratory analyses on MIMIC-IV-Ext-SHD v2 val (n = 7,603, strict zero-val-early-stopping protocol; test splits remain sealed).",
        fontsize=9.8, color="#444444", ha="left",
    )

    _save_fig(fig, REPORTS_ROOT / "Figure_Core_GS_Complementarity_ADE")


def make_supp_panel_d_views_figure() -> None:
    df_d = pd.read_csv(WHAT_DIR / "concept_strata_summary.csv")
    fig = plt.figure(figsize=(16.8, 9.2))
    gs = gridspec.GridSpec(2, 4, width_ratios=[1.0, 1.0, 1.0, 0.065], wspace=0.16, hspace=0.34, figure=fig)

    views = [("Macro_evaluable", "Macro evaluable"), ("SHD", "Composite SHD"), ("Clinical_paired", "Clinically paired")]
    vlim_top = 0.06
    vlim_bot = 0.05

    im_top = im_bot = None
    for col_i, (vkey, vtitle) in enumerate(views):
        ax0 = fig.add_subplot(gs[0, col_i])
        ax1 = fig.add_subplot(gs[1, col_i])
        im_top = _plot_heatmap_on_ax(
            ax0, df_d, "MIMIC_strict_indep", vkey, "dw1_point", "dw1_lo", "dw1_hi",
            D_BUDGETS, ["300", "1k", "3k", "full"],
            f"Raw ΔW₁ — {vtitle}", vlim=vlim_top, show_ylabels=(col_i == 0),
        )
        im_bot = _plot_heatmap_on_ax(
            ax1, df_d, "MIMIC_strict_indep", vkey, "iw_point", "iw_lo", "iw_hi",
            D_BUDGETS, ["300", "1k", "3k", "full"],
            f"Shift-invariant Iw — {vtitle}", vlim=vlim_bot, show_ylabels=(col_i == 0),
        )
    _add_cbar(fig, im_top, fig.add_subplot(gs[0, 3]), vlim_top)
    _add_cbar(fig, im_bot, fig.add_subplot(gs[1, 3]), vlim_bot)

    fig.suptitle("MIMIC Strict Panel D Companion: Raw Within-Stratum ΔW₁ vs Shift-Invariant Iw Across Outcome Views", fontsize=13.0, fontweight="bold", y=0.98)
    _save_fig(fig, REPORTS_ROOT / "Figure_Supp_PanelD_dW1_vs_Iw_Views")


def make_supp_echonext_bridge_figure() -> None:
    df_d = pd.read_csv(WHAT_DIR / "concept_strata_summary.csv")
    df_e = pd.read_csv(WHAT_DIR / "rank_overlap_macro_spearman.csv")

    fig = plt.figure(figsize=(16.8, 9.4))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.25, 1.0], hspace=0.38, figure=fig)
    gs_top = outer[0].subgridspec(1, 4, width_ratios=[1.0, 1.0, 1.0, 0.06], wspace=0.16)
    gs_bot = outer[1].subgridspec(1, 3, wspace=0.26)

    en_budgets = [300, 1000, 3000, 26218]
    en_labels = ["300", "1k", "3k", "full (26k)"]

    vlim_common = 0.045
    im_last = None
    for i, (cmode, bgs, xlbs, ttl) in enumerate((
        ("MIMIC_strict_indep", D_BUDGETS, ["300", "1k", "3k", "full"], "A  MIMIC val — Independent strata (Iw)"),
        ("MIMIC_strict_g150", D_BUDGETS, ["300", "1k", "3k", "full"], "B  MIMIC val — G150 bridge strata (Iw)"),
        ("EchoNext_g150", en_budgets, en_labels, "C  EchoNext val — G150 replication (Iw)"),
    )):
        ax = fig.add_subplot(gs_top[0, i])
        im_last = _plot_heatmap_on_ax(
            ax, df_d, cmode, "Macro_evaluable", "iw_point", "iw_lo", "iw_hi",
            bgs, xlbs, ttl, vlim=vlim_common, show_ylabels=(i == 0),
        )
    _add_cbar(fig, im_last, fig.add_subplot(gs_top[0, 3]), vlim_common)

    m_e = df_e[df_e["cohort_mode"] == "MIMIC_strict"].sort_values("n_patients")
    en_e = df_e[df_e["cohort_mode"] == "EchoNext"].sort_values("n_patients")

    for i, (mcol, title, ylab) in enumerate((
        ("rho_G_S", "D  Spearman rank correlation ρ(G, S)", "Macro-11 Spearman ρ"),
        ("cond_logOR_G_given_S", "E  Conditional log-OR of G given S", "Standardized β_G (per 1 SD)"),
        ("fn_rescue_by_GS", "F  S missed positives rescued by GS (top-K)", "Fraction of S FN rescued"),
    )):
        ax = fig.add_subplot(gs_bot[0, i])
        for df_src, lbl, col, mk, ls in (
            (m_e, "MIMIC val (strict)", COL_S, "o", "-"),
            (en_e, "EchoNext val", COL_G, "s", "--"),
        ):
            x = df_src["n_patients"].to_numpy()
            y = df_src[mcol].to_numpy()
            lo = df_src[f"{mcol}_lo"].to_numpy()
            hi = df_src[f"{mcol}_hi"].to_numpy()
            ax.plot(x, y, marker=mk, linestyle=ls, color=col, linewidth=2.1, markersize=5.2, label=lbl)
            ax.fill_between(x, lo, hi, color=col, alpha=0.14)
        if mcol == "rho_G_S":
            ax.plot(m_e["n_patients"], m_e["rho_S_S2"], ":", color=COL_NEUT, linewidth=1.4, label="MIMIC ρ(S, S′) ceiling")
            ax.plot(en_e["n_patients"], en_e["rho_S_S2"], "-.", color="#999999", linewidth=1.3, label="EchoNext ρ(S, S′) ceiling")
        if mcol == "cond_logOR_G_given_S":
            ax.axhline(0.0, color="#333333", linewidth=0.9)
        ax.set_xscale("log")
        ax.set_xticks([100, 300, 1000, 3000, 10000, 30000])
        ax.set_xticklabels(["100", "300", "1k", "3k", "10k", "full"])
        ax.set_xlabel("Labelled patients (n)")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", pad=7)
        ax.grid(axis="y", color="#E6E6E6", linewidth=0.7)
        ax.legend(fontsize=8.0)

    fig.suptitle("External Cross-System Replication: MIMIC Independent → MIMIC G150 Bridge → EchoNext-Mini (val)", fontsize=13.2, fontweight="bold", y=0.98)
    _save_fig(fig, REPORTS_ROOT / "Figure_Supp_EchoNext_DE_and_G150_Bridge")


def make_supp_task4_voltage_figure() -> None:
    df_cl = pd.read_csv(WHAT_DIR / "voltage_restoration_lvwt_gap_closure.csv").sort_values("n_patients")
    df_pl = pd.read_csv(WHAT_DIR / "voltage_restoration_linear_bypass_per_finding.csv")
    pl_str = df_pl[df_pl["protocol"] == "strict"]

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), gridspec_kw={"wspace": 0.28})

    # Panel A: LVWT AUPRC across n
    ax = axes[0]
    x = df_cl["n_patients"].to_numpy()
    ax.plot(x, df_cl["S_lvwt_auprc"], "-o", color=COL_S, lw=2.2, ms=5.5, label="S (DGRNet, preserves µV)")
    ax.plot(x, df_cl["G_base_lvwt_auprc"], "-s", color=COL_G, lw=2.0, ms=5.0, label="G_echo (base, z-scored)")
    ax.plot(x, df_cl["G_amp12_tabLN_lvwt_auprc"], "--^", color="#888888", lw=1.6, ms=4.5, label="G + 12 µV tabular_proj (LN)")
    ax.plot(x, df_cl["G_amp12_direct_lvwt_auprc"], "-D", color=COL_GE2, lw=2.4, ms=5.5, label="G + 12 µV direct bypass")
    ax.set_xscale("log")
    ax.set_xticks(N_TICKS)
    ax.set_xticklabels(N_LABELS)
    ax.set_ylim(0.295, 0.485)
    ax.set_xlabel("Labelled patients (n)")
    ax.set_ylabel("LVWT AUPRC (MIMIC val, strict)")
    ax.set_title("A  LVWT gap closure via 12-lead µV amplitudes", loc="left", pad=8)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.7)
    ax.legend(loc="upper left", fontsize=7.9)

    # Panel B: Per-label Δ AUPRC (G_amp12_direct - G_base) at n=300, 1k, full
    ax = axes[1]
    labs = pl_str[pl_str["n_patients"] == 30161]["label"].tolist()
    y_pos = np.arange(len(labs))
    ax.axvline(0.0, color="#333333", lw=0.9)
    for off, nval, col, lbl in ((-0.25, 300, "#74A9CF", "n = 300"), (0.0, 1000, "#2B8CBE", "n = 1k"), (0.25, 30161, "#045A8D", "full (30k)")):
        sub = pl_str[pl_str["n_patients"] == nval].set_index("label").reindex(labs)
        vals = sub["delta_auprc"].to_numpy()
        ax.barh(y_pos + off, vals, height=0.24, color=col, label=lbl, edgecolor="none")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labs, fontsize=9.0)
    ax.set_xlabel("Δ AUPRC (G_amp12_direct − G_base)")
    ax.set_title("B  Per-label gain (direct µV bypass)", loc="left", pad=8)
    ax.grid(axis="x", color="#E6E6E6", linewidth=0.7)
    ax.legend(loc="lower right", fontsize=8.2)

    # Panel C: Within-stratum Voltage/hypertrophy ΔW1 & Iw on LVWT
    ax = axes[2]
    ax.axhline(0.0, color="#333333", lw=0.9)
    ax.plot(x, df_cl["volt_stratum_lvwt_dw1_Gbase_minus_S"], "-s", color=COL_G, lw=2.0, ms=5.0, label="G_base − S (LVWT ΔW₁)")
    ax.plot(x, df_cl["volt_stratum_lvwt_dw1_Gamp12_direct_minus_S"], "-D", color=COL_GE2, lw=2.3, ms=5.4, label="G_amp12_direct − S (LVWT ΔW₁)")
    ax.plot(x, df_cl["volt_stratum_lvwt_iw_Gbase_minus_S"], "--s", color=COL_G, lw=1.5, ms=4.2, alpha=0.65, label="G_base − S (LVWT Iw)")
    ax.plot(x, df_cl["volt_stratum_lvwt_iw_Gamp12_direct_minus_S"], "--D", color=COL_GE2, lw=1.5, ms=4.2, alpha=0.65, label="G_amp12_direct − S (LVWT Iw)")
    ax.set_xscale("log")
    ax.set_xticks(N_TICKS)
    ax.set_xticklabels(N_LABELS)
    ax.set_ylim(-0.033, 0.020)
    ax.set_xlabel("Labelled patients (n)")
    ax.set_ylabel("AUROC difference (G − S)")
    ax.set_title("C  Voltage/hypertrophy stratum LVWT AUROC gap", loc="left", pad=8)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.7)
    ax.legend(loc="upper right", fontsize=7.6)

    fig.suptitle("Task 4 Voltage Control: Adding 12 Per-Lead Peak-to-Peak Microvolt Amplitudes to Frozen G's Head", fontsize=12.8, fontweight="bold", y=1.01)
    _save_fig(fig, REPORTS_ROOT / "Figure_Supp_Task4_G_VoltageHead")


def main() -> None:
    assert_test_seal()
    make_core_figure_ade()
    make_supp_panel_d_views_figure()
    make_supp_echonext_bridge_figure()
    make_supp_task4_voltage_figure()
    assert_test_seal()
    print("[Step5] ALL FIGURES GENERATED & TEST SEAL VERIFIED.", flush=True)


if __name__ == "__main__":
    main()
