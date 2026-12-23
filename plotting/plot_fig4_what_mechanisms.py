#!/usr/bin/env python3
"""Rebuild manuscript Figure 4 (gs_ecg_what_mechanisms.png) from archived CSVs.

Reads (read-only):
    GS-ECG_scripts/figure_scripts/data_fig3/panel_a_scaling_curves.csv
    GS-ECG_scripts/figure_scripts/data_fig4/*.csv

Writes:
    GS-ECG/figures/gs_ecg_what_mechanisms.png (2160 x 1980 px at 300 DPI)
"""

from __future__ import annotations

import argparse
import csv
import math
import struct
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch


# ---------------------------------------------------------------------------
# Paths & target canvas dimensions (7.20 x 6.60 in at 300 DPI)
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_LOCKED_DIR = PROJECT_ROOT / "results" / "locked_test_when_what_which"
DATA_FIG3_DIR = DATA_LOCKED_DIR
DATA_FIG4_DIR = DATA_LOCKED_DIR
DEFAULT_OUT = PROJECT_ROOT / "results" / "figures_rendered" / "gs_ecg_what_mechanisms.png"

TARGET_W_PX = 2160
TARGET_H_PX = 1980
DPI = 300
FIG_W_IN = TARGET_W_PX / DPI  # 7.20 in
FIG_H_IN = TARGET_H_PX / DPI  # 6.60 in

# House-style palette (consistent with make_when_scaling.py & make_which_decision.py)
COL_GS = "#1f5c99"       # Navy: MIMIC-IV-Ext-SHD & voltage addition curves
COL_S = "#10865e"        # Emerald: DGRNet (S)
COL_G = "#606a79"        # Slate: Frozen G (cached-token control)
COL_EN = "#cc79a7"       # Reddish purple: EchoNext-Mini
COL_TITLE = "#111827"    # Primary dark ink
COL_SUB = "#5f6875"      # Secondary subtitles & rare labels
COL_SPINE = "#525c68"    # Axes spines & ticks
COL_TICK = "#26303d"     # Tick label text
COL_GRID = "#e8ecf1"     # Subtle gridlines
COL_ZERO = "#374151"     # Reference line & zero label
COL_BAND = "#f4f6fa"     # Subtle alternating row bands in c & d
COL_BOX_BG = "#f8fafc"   # Clean callout / inset background
COL_BOX_ED = "#cbd5e1"   # Subtle callout / inset border

MIMIC_BUDGETS = [100, 300, 1000, 3000, 10000, 30161]
EN_BUDGETS = [100, 300, 1000, 3000, 10000, 26218]

COMMON_ORDER = [
    ("SHD", "Composite SHD"),
    ("TR", "Tricuspid regurgitation"),
    ("MR", "Mitral regurgitation"),
    ("LVEF", "LVEF \u226445%"),
    ("LVWT", "LVWT \u22651.3 cm"),
    ("AS", "Aortic stenosis"),
    ("RV", "RV systolic dysfunction"),
    ("TRV", "TR velocity \u22653.2 m/s"),
]

RARE_ORDER = [
    ("PR", "Pulmonary regurgitation (<3%)"),
    ("AR", "Aortic regurgitation (<3%)"),
    ("EFF", "Pericardial effusion (<3%)"),
]


def configure_fonts(font_dir: Path | None) -> None:
    """Register Arial fonts if available and configure Matplotlib house typography."""
    candidates: list[Path] = []
    if font_dir is not None:
        candidates.append(font_dir)
    for folder in (
        Path("C:/Windows/Fonts"),
        Path("/usr/share/fonts/truetype/msttcorefonts"),
        Path("/usr/share/fonts/truetype/liberation2"),
        Path("/usr/share/fonts/truetype/liberation"),
    ):
        if folder.is_dir():
            candidates.append(folder)

    for folder in candidates:
        for fname in (
            "arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf",
            "Arial.ttf", "Arial_Bold.ttf", "Arial_Italic.ttf", "Arial_Bold_Italic.ttf",
            "LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf",
            "LiberationSans-Italic.ttf", "LiberationSans-BoldItalic.ttf",
        ):
            fpath = folder / fname
            if fpath.is_file():
                fm.fontManager.addfont(str(fpath))

    avail = {f.name for f in fm.fontManager.ttflist}
    primary_font = next(
        (f for f in ("Arial", "Liberation Sans", "Helvetica", "DejaVu Sans") if f in avail),
        "DejaVu Sans",
    )
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
            "font.size": 7.5,
            "mathtext.fontset": "custom",
            "mathtext.rm": primary_font,
            "mathtext.it": f"{primary_font}:italic",
            "mathtext.bf": f"{primary_font}:bold",
            "axes.unicode_minus": True,
            "svg.fonttype": "none",
        }
    )


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def px_rect(x0: float, y_top: float, w: float, h: float) -> list[float]:
    """Convert top-down pixel box on 2160 x 1980 canvas to Matplotlib [l, b, w, h]."""
    return [
        x0 / TARGET_W_PX,
        (TARGET_H_PX - (y_top + h)) / TARGET_H_PX,
        w / TARGET_W_PX,
        h / TARGET_H_PX,
    ]


def style_axes_common(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COL_SPINE)
    ax.spines["bottom"].set_color(COL_SPINE)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=3.5,
        width=0.8,
        colors=COL_SPINE,
        labelcolor=COL_TICK,
        labelsize=7.3,
        pad=3.5,
    )
    ax.set_axisbelow(True)


def read_png_dimensions(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        header = f.read(24)
    assert header[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG file: {path}"
    w, h = struct.unpack(">II", header[16:24])
    return int(w), int(h)


# ---------------------------------------------------------------------------
# Data loading & built-in assertions
# ---------------------------------------------------------------------------
def load_panel_a_data() -> dict:
    s_lvwt: dict[int, float] = {}
    for r in read_csv_rows(DATA_FIG3_DIR / "mimic_iv_ext_shd_test_scaling_curves.csv"):
        if r["protocol"] == "strict" and r["method"] == "S":
            s_lvwt[int(r["n_patients"])] = float(r["LVWT_auprc"])

    g_base: dict[int, float] = {}
    ln_head: dict[int, float] = {}
    other_full: list[tuple[str, float, float, float]] = []
    for r in read_csv_rows(DATA_FIG4_DIR / "voltage_restoration_test_layernorm_head_per_finding.csv"):
        if r["protocol"] != "strict":
            continue
        n = int(r["n_patients"])
        if r["label"] == "LVWT":
            g_base[n] = float(r["base_auprc"])
            ln_head[n] = float(r["amp_auprc"])
        elif n == 30161:
            other_full.append(
                (
                    r["label"],
                    float(r["delta_auprc"]),
                    float(r["delta_auprc_lo"]),
                    float(r["delta_auprc_hi"]),
                )
            )

    bypass: dict[int, float] = {}
    for r in read_csv_rows(DATA_FIG4_DIR / "voltage_restoration_test_linear_bypass_per_finding.csv"):
        if r["protocol"] == "strict" and r["label"] == "LVWT":
            bypass[int(r["n_patients"])] = float(r["amp_auprc"])

    log_full: float | None = None
    for r in read_csv_rows(DATA_FIG4_DIR / "voltage_restoration_test_layernorm_head_overall.csv"):
        if r["protocol"] == "strict" and int(r["n_patients"]) == 30161 and r["variant"] == "G_echo_amp12_logp99p1":
            log_full = float(r["amp_lvwt_auprc"])

    assert log_full is not None, "Missing full-data log(1+uV) row in voltage_restoration_test_layernorm_head_overall.csv"
    for b in MIMIC_BUDGETS:
        assert b in s_lvwt and b in g_base and b in ln_head and b in bypass, f"Missing Panel a budget {b}"

    return {
        "S": s_lvwt,
        "G_base": g_base,
        "LN_head": ln_head,
        "bypass": bypass,
        "log_full": log_full,
        "other_full": other_full,
    }


def load_panel_b_data() -> dict[str, dict[int, dict[str, float]]]:
    out: dict[str, dict[int, dict[str, float]]] = {"MIMIC_strict": {}, "EchoNext": {}}
    mode_map = {"MIMIC_strict_test": "MIMIC_strict", "EchoNext_test": "EchoNext"}
    for r in read_csv_rows(DATA_FIG4_DIR / "rank_overlap_test_macro_spearman.csv"):
        mode = mode_map.get(r["cohort_mode"])
        if mode in out:
            n = int(r["n_patients"])
            out[mode][n] = {
                "rho_gs": float(r["rho_G_S"]),
                "rho_gs_lo": float(r["rho_G_S_lo"]),
                "rho_gs_hi": float(r["rho_G_S_hi"]),
                "rho_ss2": float(r["rho_S_S2"]),
                "rho_ss2_lo": float(r["rho_S_S2_lo"]),
                "rho_ss2_hi": float(r["rho_S_S2_hi"]),
            }
    assert sorted(out["MIMIC_strict"]) == MIMIC_BUDGETS
    assert sorted(out["EchoNext"]) == EN_BUDGETS
    return out


def load_panel_cd_data() -> dict[tuple[str, int, str], dict[str, float]]:
    out: dict[tuple[str, int, str], dict[str, float]] = {}
    coh_map = {"MIMIC_strict_test": "MIMIC_strict", "EchoNext_test": "EchoNext"}
    for r in read_csv_rows(DATA_FIG4_DIR / "conditional_log_or_and_excess_deviance_test.csv"):
        coh = coh_map.get(r["cohort"])
        n = int(r["n_patients"])
        if coh in ("MIMIC_strict", "EchoNext") and n in (1000, 30161, 26218):
            p_raw = r["delta_lr2_G_minus_S2_p_holm_11"] if r["label"] == "SHD" else r["delta_lr2_G_minus_S2_p_holm_10"]
            out[(coh, n, r["label"])] = {
                "logor_gs": float(r["logOR_G_given_S"]),
                "logor_gs_lo": float(r["logOR_G_given_S_lo"]),
                "logor_gs_hi": float(r["logOR_G_given_S_hi"]),
                "logor_s2": float(r["logOR_S2_given_S"]),
                "d2ll": float(r["delta_lr2_G_minus_S2"]),
                "d2ll_lo": float(r["delta_lr2_G_minus_S2_lo"]),
                "d2ll_hi": float(r["delta_lr2_G_minus_S2_hi"]),
                "p_holm": float(p_raw),
            }
    return out


def run_builtin_assertions(pa: dict, pb: dict, pcd: dict) -> None:
    assert round(pa["S"][30161], 4) == 0.4475
    assert round(pa["G_base"][30161], 4) == 0.4083
    assert round(pa["LN_head"][30161], 4) == 0.4189
    assert round(pa["log_full"], 4) == 0.4227
    assert round(pa["bypass"][30161], 4) == 0.4155

    gap_full = pa["S"][30161] - pa["G_base"][30161]
    assert round(100.0 * (pa["LN_head"][30161] - pa["G_base"][30161]) / gap_full, 1) == 27.1
    assert round(100.0 * (pa["log_full"] - pa["G_base"][30161]) / gap_full, 1) == 36.7
    assert round(100.0 * (pa["bypass"][30161] - pa["G_base"][30161]) / gap_full, 1) == 18.5
    assert round(100.0 * (pa["bypass"][3000] - pa["G_base"][3000]) / (pa["S"][3000] - pa["G_base"][3000]), 1) == 34.9
    assert round(100.0 * (pa["bypass"][10000] - pa["G_base"][10000]) / (pa["S"][10000] - pa["G_base"][10000]), 1) == 29.5

    assert len(pa["other_full"]) == 10
    d_min = min(d for _, d, _, _ in pa["other_full"])
    d_max = max(d for _, d, _, _ in pa["other_full"])
    assert round(d_min, 4) == -0.0026 and round(d_max, 4) == +0.0063
    for lbl, _, lo, hi in pa["other_full"]:
        assert lo < 0.0 < hi, f"Unexpected significant non-LVWT output {lbl}: ({lo}, {hi})"

    assert round(pb["MIMIC_strict"][100]["rho_gs"], 4) == 0.3560
    assert round(pb["MIMIC_strict"][30161]["rho_gs"], 4) == 0.8493
    assert round(pb["MIMIC_strict"][30161]["rho_ss2"], 4) == 0.9598
    assert round(pb["EchoNext"][100]["rho_gs"], 4) == 0.4594
    assert round(pb["EchoNext"][26218]["rho_gs"], 4) == 0.8028
    assert round(pb["EchoNext"][26218]["rho_ss2"], 4) == 0.9444

    expected_d2ll = [
        ("SHD", 44.8, True, 34.3, False),
        ("TR", 34.3, False, 8.4, False),
        ("MR", 22.1, False, 33.6, True),
        ("LVEF", 21.9, False, 44.3, True),
        ("LVWT", 0.9, False, 13.0, False),
        ("AS", -0.2, False, -1.0, False),
        ("RV", -0.6, False, 25.4, False),
        ("TRV", -0.6, False, 0.1, False),
    ]
    for lbl, m_v, m_sig, e_v, e_sig in expected_d2ll:
        dm = pcd[("MIMIC_strict", 30161, lbl)]
        de = pcd[("EchoNext", 26218, lbl)]
        assert round(dm["d2ll"], 1) == m_v and (dm["p_holm"] < 0.05) == m_sig
        assert round(de["d2ll"], 1) == e_v and (de["p_holm"] < 0.05) == e_sig

    expected_1k = {
        "SHD": (212, 170),
        "LVEF": (154, 114),
        "TR": (128, 64),
        "MR": (105, 53),
        "RV": (35, 96),
    }
    for lbl, (mv, ev) in expected_1k.items():
        dm = pcd[("MIMIC_strict", 1000, lbl)]
        de = pcd[("EchoNext", 1000, lbl)]
        assert dm["p_holm"] < 0.05 and de["p_holm"] < 0.05
        assert int(round(dm["d2ll"])) == mv and int(round(de["d2ll"])) == ev


# ---------------------------------------------------------------------------
# Panel drawing helpers
# ---------------------------------------------------------------------------
def draw_panel_a(ax: plt.Axes, pa: dict) -> None:
    style_axes_common(ax)
    xs = [math.log10(b) for b in MIMIC_BUDGETS]
    x_min = math.log10(100) - 0.16
    x_max = math.log10(30161) + 0.16
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0.289, 0.483)

    ax.set_xticks(xs, ["100", "300", "1k", "3k", "10k", "30.2k"])
    yticks = [0.30, 0.34, 0.38, 0.42, 0.46]
    ax.set_yticks(yticks, [f"{y:.2f}" for y in yticks])
    ax.set_xlabel("Labelled patients (n, log scale)", fontsize=7.6, fontweight="bold", color=COL_TITLE, labelpad=4)
    ax.set_ylabel("LVWT \u22651.3 cm AUPRC", fontsize=7.6, fontweight="bold", color=COL_TITLE, labelpad=4)

    for xt in xs:
        ax.axvline(xt, color=COL_GRID, linewidth=0.55, zorder=1.0)
    for yt in yticks:
        ax.axhline(yt, color=COL_GRID, linewidth=0.55, zorder=1.0)

    ys_s = [pa["S"][b] for b in MIMIC_BUDGETS]
    ys_g = [pa["G_base"][b] for b in MIMIC_BUDGETS]
    ys_ln = [pa["LN_head"][b] for b in MIMIC_BUDGETS]
    ys_by = [pa["bypass"][b] for b in MIMIC_BUDGETS]
    x_full = xs[-1]

    ax.plot(xs, ys_s, color=COL_S, lw=1.6, marker="o", ms=4.3, mfc=COL_S, mec="white", mew=0.6, zorder=4.2)
    ax.plot(xs, ys_g, color=COL_G, lw=1.45, marker="o", ms=4.1, mfc="white", mec=COL_G, mew=1.15, zorder=3.5)
    ax.plot(xs, ys_by, color=COL_GS, lw=1.35, ls=(0, (3.2, 2.2)), marker="D", ms=4.0, mfc="white", mec=COL_GS, mew=1.05, zorder=3.7)
    ax.plot(xs, ys_ln, color=COL_GS, lw=1.55, marker="D", ms=4.1, mfc=COL_GS, mec="white", mew=0.55, zorder=4.0)
    ax.scatter([x_full], [pa["log_full"]], marker="*", s=58, color=COL_GS, edgecolors="white", linewidths=0.4, zorder=4.5)

    # Frameless legend (Option A #1: explicit cached-token control label)
    handles = [
        Line2D([0], [0], color=COL_S, lw=1.5, marker="o", ms=4.0, mfc=COL_S, mec="white", mew=0.5, label="DGRNet (S)"),
        Line2D([0], [0], color=COL_GS, lw=1.5, marker="D", ms=3.9, mfc=COL_GS, mec="white", mew=0.5, label="G + 12-lead \u03bcV (LN head)"),
        Line2D([0], [0], color=COL_GS, lw=1.3, ls=(0, (3.2, 2.2)), marker="D", ms=3.8, mfc="white", mec=COL_GS, mew=1.0, label="G + 12-lead \u03bcV (bypass)"),
        Line2D([0], [0], color="none", marker="*", ms=6.2, mfc=COL_GS, mec="white", mew=0.3, label="G + log(1+\u03bcV) (full only)"),
        Line2D([0], [0], color=COL_G, lw=1.4, marker="o", ms=3.9, mfc="white", mec=COL_G, mew=1.05, label="Frozen G (cached-token control)"),
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.015, 0.995),
        frameon=False,
        fontsize=6.55,
        handlelength=2.1,
        handletextpad=0.55,
        labelspacing=0.32,
        borderpad=0.2,
    )

    # Brackets for 3k (34.9% closed) and 10k (29.5% closed) between G_base and bypass
    for b, lbl, dx_br in ((3000, "34.9% closed", 0.085), (10000, "29.5% closed", 0.085)):
        xb = math.log10(b) + dx_br
        y0, y1 = pa["G_base"][b], pa["bypass"][b]
        ax.plot([xb - 0.03, xb, xb, xb - 0.03], [y0, y0, y1, y1], color=COL_GS, lw=0.85, zorder=3.9)
        ax.text(xb + 0.035, 0.5 * (y0 + y1) - 0.001, lbl, ha="left", va="center", fontsize=6.4, fontweight="bold", color=COL_GS)

    # Right-side value callouts with subtle leader lines (well-separated vertical targets)
    right_specs = [
        (pa["S"][30161], pa["S"][30161], f"S {pa['S'][30161]:.3f}", COL_S),
        (pa["log_full"], 0.4315, f"log {pa['log_full']:.3f}", COL_GS),
        (pa["LN_head"][30161], 0.4205, f"LN head {pa['LN_head'][30161]:.3f}", COL_GS),
        (pa["bypass"][30161], 0.4095, f"bypass {pa['bypass'][30161]:.3f}", COL_GS),
        (pa["G_base"][30161], 0.3985, f"G {pa['G_base'][30161]:.3f}", COL_G),
    ]
    x_lead_start = x_full + 0.035
    x_lead_end = x_max - 0.015
    x_txt = x_max + 0.012
    for y_pt, y_lbl, txt, col in right_specs:
        ax.plot([x_lead_start, x_lead_end], [y_pt, y_lbl], color=col, lw=0.75, alpha=0.65, clip_on=False)
        ax.text(x_txt, y_lbl, txt, ha="left", va="center", fontsize=6.85, fontweight="bold", color=col, clip_on=False)

    # Panel a callout box is drawn in undistorted pixel coordinates on ax_over in build_figure()


def draw_panel_b(ax: plt.Axes, pb: dict) -> None:
    style_axes_common(ax)
    xs = [math.log10(b) for b in MIMIC_BUDGETS]
    x_min = math.log10(100) - 0.16
    x_max = math.log10(30161) + 0.16
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0.20, 1.02)

    ax.set_xticks(xs, ["100", "300", "1k", "3k", "10k", "Full"])
    yticks = [0.20, 0.40, 0.60, 0.80, 1.00]
    ax.set_yticks(yticks, [f"{y:.2f}" for y in yticks])
    ax.set_xlabel("Labelled patients (n, log scale)", fontsize=7.6, fontweight="bold", color=COL_TITLE, labelpad=4)
    ax.set_ylabel("Spearman \u03c1", fontsize=7.6, fontweight="bold", color=COL_TITLE, labelpad=4)

    for xt in xs:
        ax.axvline(xt, color=COL_GRID, linewidth=0.55, zorder=1.0)
    for yt in yticks[1:]:
        ax.axhline(yt, color=COL_GRID, linewidth=0.55, zorder=1.0)

    for mode, budgets, col, marker in (
        ("MIMIC_strict", MIMIC_BUDGETS, COL_GS, "o"),
        ("EchoNext", EN_BUDGETS, COL_EN, "s"),
    ):
        d = pb[mode]
        # ρ(G, S): solid + 95% CI ribbon
        y_gs = [d[b]["rho_gs"] for b in budgets]
        lo_gs = [d[b]["rho_gs_lo"] for b in budgets]
        hi_gs = [d[b]["rho_gs_hi"] for b in budgets]
        ax.fill_between(xs, lo_gs, hi_gs, color=col, alpha=0.14, linewidth=0.0, zorder=2.2)
        ax.plot(xs, y_gs, color=col, lw=1.65, marker=marker, ms=4.2, mfc=col, mec="white", mew=0.55, zorder=4.0)

        # ρ(S, S') ceiling: dashed + vertical 95% CI bars + open markers
        y_ss = [d[b]["rho_ss2"] for b in budgets]
        lo_ss = [d[b]["rho_ss2_lo"] for b in budgets]
        hi_ss = [d[b]["rho_ss2_hi"] for b in budgets]
        ax.vlines(xs, lo_ss, hi_ss, color=col, lw=0.85, alpha=0.65, zorder=3.0)
        ax.plot(xs, y_ss, color=col, lw=1.3, ls=(0, (3.8, 2.4)), marker=marker, ms=4.0, mfc="white", mec=col, mew=1.05, zorder=3.6)

    # Full-scale endpoint labels and residual gap bracket
    x_last = xs[-1]
    ax.text(x_last + 0.045, 0.968, "0.96", ha="left", va="center", fontsize=6.8, fontweight="bold", color=COL_GS, clip_on=False)
    ax.text(x_last + 0.045, 0.922, "0.94", ha="left", va="center", fontsize=6.8, fontweight="bold", color=COL_EN, clip_on=False)
    ax.text(x_last + 0.045, 0.852, "0.85", ha="left", va="center", fontsize=6.8, fontweight="bold", color=COL_GS, clip_on=False)
    ax.text(x_last + 0.045, 0.794, "0.80", ha="left", va="center", fontsize=6.8, fontweight="bold", color=COL_EN, clip_on=False)

    xb = x_last + 0.345
    ax.plot([xb - 0.025, xb, xb, xb - 0.025], [0.849, 0.849, 0.960, 0.960], color=COL_TITLE, lw=0.85, clip_on=False)
    ax.text(xb + 0.032, 0.904, "residual gap\n0.11\u20130.14", ha="left", va="center", fontsize=6.5, fontweight="bold", color=COL_TITLE, linespacing=1.1, clip_on=False)

    handles = [
        Line2D([0], [0], color=COL_GS, lw=1.3, ls=(0, (3.8, 2.4)), marker="o", ms=3.8, mfc="white", mec=COL_GS, mew=1.0, label="MIMIC-IV-Ext-SHD: \u03c1(S, S\u2032) ceiling"),
        Line2D([0], [0], color=COL_EN, lw=1.3, ls=(0, (3.8, 2.4)), marker="s", ms=3.8, mfc="white", mec=COL_EN, mew=1.0, label="EchoNext-Mini: \u03c1(S, S\u2032) ceiling"),
        Line2D([0], [0], color=COL_GS, lw=1.6, marker="o", ms=4.0, mfc=COL_GS, mec="white", mew=0.5, label="MIMIC-IV-Ext-SHD: \u03c1(G, S)"),
        Line2D([0], [0], color=COL_EN, lw=1.6, marker="s", ms=4.0, mfc=COL_EN, mec="white", mew=0.5, label="EchoNext-Mini: \u03c1(G, S)"),
    ]
    ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(0.99, 0.02),
        frameon=False,
        fontsize=6.45,
        handlelength=2.2,
        handletextpad=0.55,
        labelspacing=0.35,
        borderpad=0.2,
    )


def draw_panel_c(ax: plt.Axes, pcd: dict):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(COL_SPINE)
    ax.spines["bottom"].set_linewidth(0.8)

    all_rows = COMMON_ORDER + RARE_ORDER
    y_coords = [float(i) for i in range(8)] + [8.42, 9.42, 10.42]
    ax.set_ylim(10.95, -0.55)
    ax.set_xlim(-0.60, 1.54)

    xticks = [-0.4, 0.0, 0.4, 0.8, 1.2]
    ax.set_xticks(xticks, ["\u22120.4", "0.0", "+0.4", "+0.8", "+1.2"])
    ax.set_yticks(y_coords, [lbl for _, lbl in all_rows])
    ax.tick_params(axis="x", which="major", direction="out", length=3.5, width=0.8, colors=COL_SPINE, labelcolor=COL_TICK, labelsize=7.3, pad=3.5)
    ax.tick_params(axis="y", which="major", length=0, pad=6.0, labelsize=7.15)
    for idx, tick_lbl in enumerate(ax.get_yticklabels()):
        tick_lbl.set_color(COL_TITLE if idx < 8 else COL_SUB)
    ax.set_xlabel("Conditional log-OR per 1 SD logit (95% CI)", fontsize=7.6, fontweight="bold", color=COL_TITLE, labelpad=4)

    # Subtle alternating bands aligned cleanly to row indices
    for idx, yc in enumerate(y_coords):
        if idx % 2 == 1:
            ax.axhspan(yc - 0.48, yc + 0.48, color=COL_BAND, zorder=0.5)

    for xt in xticks:
        if abs(xt) > 1e-6:
            ax.axvline(xt, color=COL_GRID, lw=0.55, zorder=1.0)
    ax.axvline(0.0, color=COL_ZERO, lw=1.0, zorder=2.0)
    ax.axhline(7.71, color="#94a3b8", ls=(0, (4.0, 2.5)), lw=0.85, zorder=2.0)

    for idx, (code, _) in enumerate(all_rows):
        yc = y_coords[idx]
        # MIMIC-IV-Ext-SHD (upper offset)
        dm = pcd[("MIMIC_strict", 30161, code)]
        ym = yc - 0.14
        ax.plot([dm["logor_gs_lo"], dm["logor_gs_hi"]], [ym, ym], color=COL_GS, lw=1.55, solid_capstyle="round", zorder=3.2)
        ax.scatter([dm["logor_gs"]], [ym], marker="o", s=22, color=COL_GS, edgecolors="white", linewidths=0.4, zorder=3.6)
        ax.scatter([dm["logor_s2"]], [ym], marker="D", s=28, facecolor="white", edgecolor=COL_GS, linewidths=1.05, zorder=4.0)

        # EchoNext-Mini (lower offset)
        de = pcd[("EchoNext", 26218, code)]
        ye = yc + 0.14
        ax.plot([de["logor_gs_lo"], de["logor_gs_hi"]], [ye, ye], color=COL_EN, lw=1.55, solid_capstyle="round", zorder=3.2)
        ax.scatter([de["logor_gs"]], [ye], marker="s", s=20, color=COL_EN, edgecolors="white", linewidths=0.4, zorder=3.6)
        ax.scatter([de["logor_s2"]], [ye], marker="D", s=28, facecolor="white", edgecolor=COL_EN, linewidths=1.05, zorder=4.0)

    # Option A #3: Self-explanatory methodological foil callout inside negative-x zone
    t_foil = ax.text(
        -0.05,
        2.15,
        "Collinear S\u2032\nshares weight\n(S\u2032|S \u2248 G|S)",
        ha="right",
        va="center",
        fontsize=5.8,
        fontstyle="italic",
        color="#475569",
        linespacing=1.22,
        zorder=4.5,
    )
    return t_foil


def draw_panel_d(ax: plt.Axes, pcd: dict):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(COL_SPINE)
    ax.spines["bottom"].set_linewidth(0.8)

    y_coords = [float(i) for i in range(8)]
    ax.set_ylim(7.71, -0.55)
    ax.set_xlim(-28.0, 206.0)

    xticks = [-20, 0, 20, 40, 60, 80, 100, 120, 140, 160]
    xtick_lbls = ["\u221220", "0", "+20", "+40", "+60", "+80", "+100", "+120", "+140", "+160"]
    ax.set_xticks(xticks, xtick_lbls)
    ax.set_yticks(y_coords, [lbl for _, lbl in COMMON_ORDER])
    ax.tick_params(axis="x", which="major", direction="out", length=3.5, width=0.8, colors=COL_SPINE, labelcolor=COL_TICK, labelsize=6.5, pad=3.5)
    ax.tick_params(axis="y", which="major", length=0, pad=6.0, labelsize=7.05, labelcolor=COL_TITLE)
    ax.set_xlabel("Excess deviance gain \u03942\u0394LL (95% CI)", fontsize=7.6, fontweight="bold", color=COL_TITLE, labelpad=4)

    for idx, yc in enumerate(y_coords):
        if idx % 2 == 1:
            ax.axhspan(yc - 0.48, yc + 0.48, color=COL_BAND, zorder=0.5)

    for xt in xticks:
        if xt != 0:
            ax.axvline(xt, color=COL_GRID, lw=0.55, zorder=1.0)
    ax.axvline(0.0, color=COL_ZERO, lw=1.0, zorder=2.0)
    ax.text(3.0, -0.34, "null = S\u2032", ha="left", va="center", fontsize=6.6, fontweight="bold", color=COL_ZERO)

    t_rv_en = None
    for idx, (code, _) in enumerate(COMMON_ORDER):
        yc = y_coords[idx]
        dm = pcd[("MIMIC_strict", 30161, code)]
        ym = yc - 0.14
        ax.plot([dm["d2ll_lo"], dm["d2ll_hi"]], [ym, ym], color=COL_GS, lw=1.6, solid_capstyle="round", zorder=3.2)
        ax.scatter([dm["d2ll"]], [ym], marker="o", s=22, color=COL_GS, edgecolors="white", linewidths=0.4, zorder=3.6)
        m_sig = dm["p_holm"] < 0.05
        m_txt = f"+{dm['d2ll']:.1f}{'*' if m_sig else ''}" if dm["d2ll"] >= 0 else f"{dm['d2ll']:.1f}"
        ax.text(dm["d2ll_hi"] + 2.8, ym, m_txt, ha="left", va="center", fontsize=6.6, fontweight="bold" if m_sig else "normal", color=COL_GS)

        de = pcd[("EchoNext", 26218, code)]
        ye = yc + 0.14
        ax.plot([de["d2ll_lo"], de["d2ll_hi"]], [ye, ye], color=COL_EN, lw=1.6, solid_capstyle="round", zorder=3.2)
        ax.scatter([de["d2ll"]], [ye], marker="s", s=20, color=COL_EN, edgecolors="white", linewidths=0.4, zorder=3.6)
        e_sig = de["p_holm"] < 0.05
        e_txt = f"+{de['d2ll']:.1f}{'*' if e_sig else ''}" if de["d2ll"] >= 0 else f"{de['d2ll']:.1f}"
        t_en = ax.text(de["d2ll_hi"] + 2.8, ye, e_txt, ha="left", va="center", fontsize=6.6, fontweight="bold" if e_sig else "normal", color=COL_EN)
        if code == "RV":
            t_rv_en = t_en

    # Panel d n = 1,000 inset card is drawn in undistorted pixel coordinates on ax_over in build_figure()
    return t_rv_en


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------
def build_figure(out_path: Path = DEFAULT_OUT, font_dir: Path | None = None) -> None:
    configure_fonts(font_dir)
    pa = load_panel_a_data()
    pb = load_panel_b_data()
    pcd = load_panel_cd_data()
    run_builtin_assertions(pa, pb, pcd)

    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=DPI, facecolor="white")
    ax_canvas = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="white")
    ax_canvas.set_xlim(0.0, float(TARGET_W_PX))
    ax_canvas.set_ylim(float(TARGET_H_PX), 0.0)
    ax_canvas.axis("off")

    # Panel letters & titles
    for letter, lx, ly in (("a", 24.0, 42.0), ("b", 1126.0, 42.0), ("c", 24.0, 894.0), ("d", 1126.0, 894.0)):
        ax_canvas.text(lx, ly, letter, ha="left", va="center", fontsize=10.2, fontweight="bold", color=COL_TITLE)

    ax_canvas.text(176.0, 42.0, "Absolute 12-lead voltage (LVWT \u22651.3 cm)", ha="left", va="center", fontsize=8.5, fontweight="bold", color=COL_TITLE)
    ax_canvas.text(176.0, 94.0, "MIMIC-IV-Ext-SHD locked test (n = 7,604)", ha="left", va="center", fontsize=7.2, color=COL_SUB)

    ax_canvas.text(1254.0, 42.0, "Rank convergence \u03c1(G, S)", ha="left", va="center", fontsize=8.5, fontweight="bold", color=COL_TITLE)
    ax_canvas.text(1254.0, 94.0, "Mean of 11 shared outputs", ha="left", va="center", fontsize=7.2, color=COL_SUB)

    ax_canvas.text(176.0, 894.0, "Conditional log-OR(G | S) vs S\u2032", ha="left", va="center", fontsize=8.5, fontweight="bold", color=COL_TITLE)
    ax_canvas.text(1386.0, 894.0, "Excess deviance \u03942\u0394LL beyond S\u2032", ha="left", va="center", fontsize=8.5, fontweight="bold", color=COL_TITLE)
    ax_canvas.text(1386.0, 944.0, "Full data; * Holm p < 0.05", ha="left", va="center", fontsize=7.2, color=COL_SUB)

    # Compact two-row header legend drawn cleanly on canvas with exact row spacing
    ax_leg1 = fig.add_axes(px_rect(176.0, 922.0, 860.0, 38.0), facecolor="none")
    ax_leg1.axis("off")
    leg_row1 = [
        Line2D([0], [0], color=COL_GS, lw=1.6, marker="o", ms=4.2, mfc=COL_GS, mec="white", mew=0.4, label="MIMIC-IV-Ext-SHD"),
        Line2D([0], [0], color=COL_EN, lw=1.6, marker="s", ms=4.0, mfc=COL_EN, mec="white", mew=0.4, label="EchoNext-Mini"),
    ]
    ax_leg1.legend(handles=leg_row1, loc="center left", ncol=2, frameon=False, fontsize=6.9, handlelength=1.8, columnspacing=1.6, handletextpad=0.5, borderaxespad=0.0)

    ax_leg2 = fig.add_axes(px_rect(176.0, 964.0, 860.0, 38.0), facecolor="none")
    ax_leg2.axis("off")
    leg_row2 = [
        Line2D([0], [0], color=COL_TITLE, lw=1.5, marker="o", ms=4.1, mfc=COL_TITLE, mec=COL_TITLE, label="filled = G | S (95% CI)"),
        Line2D([0], [0], color="none", marker="D", ms=4.6, mfc="white", mec=COL_TITLE, mew=1.05, label="open diamond = S\u2032 | S"),
    ]
    ax_leg2.legend(handles=leg_row2, loc="center left", ncol=2, frameon=False, fontsize=6.9, handlelength=1.8, columnspacing=1.5, handletextpad=0.5, borderaxespad=0.0)

    # Four plot axes
    ax_a = fig.add_axes(px_rect(176.0, 148.0, 774.0, 560.0))
    draw_panel_a(ax_a, pa)

    ax_b = fig.add_axes(px_rect(1254.0, 148.0, 640.0, 560.0))
    draw_panel_b(ax_b, pb)

    # Shared row height (72 px per row) aligns rows 0..7 cleanly between c and d
    row_px = 72.0
    y_top_cd = 1024.0
    h_c = 11.50 * row_px
    h_d = 8.26 * row_px

    ax_c = fig.add_axes(px_rect(476.0, y_top_cd, 592.0, h_c))
    t_foil_c = draw_panel_c(ax_c, pcd)

    ax_d = fig.add_axes(px_rect(1386.0, y_top_cd, 748.0, h_d))
    t_rv_en = draw_panel_d(ax_d, pcd)

    # Top-level transparent pixel-coordinate overlay for crisp, undistorted rounded callout boxes
    ax_over = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none")
    ax_over.set_xlim(0.0, float(TARGET_W_PX))
    ax_over.set_ylim(float(TARGET_H_PX), 0.0)
    ax_over.axis("off")

    # Panel a bottom-right callout box (exact pixel coordinates, true circular corners)
    ax0, ay0, aw, ah = 464.0, 582.0, 482.0, 117.0
    ax_over.add_patch(
        FancyBboxPatch(
            (ax0, ay0),
            aw,
            ah,
            boxstyle="round,pad=0.0,rounding_size=7.0",
            mutation_aspect=1.0,
            facecolor=COL_BOX_BG,
            edgecolor=COL_BOX_ED,
            linewidth=0.8,
            zorder=5.0,
        )
    )
    acx = ax0 + 0.5 * aw
    panel_a_box_texts = [
        ax_over.text(acx, 609.0, "Full: 27% LN, 37% log, 18% bypass closed", ha="center", va="center", fontsize=5.6, fontweight="bold", color=COL_TITLE, zorder=5.1),
        ax_over.text(acx, 641.5, "Other 10 outputs: \u22120.003 to +0.006 AUPRC", ha="center", va="center", fontsize=5.6, color=COL_SUB, zorder=5.1),
        ax_over.text(acx, 673.0, "(all 95% CIs cross 0)", ha="center", va="center", fontsize=5.6, color=COL_SUB, zorder=5.1),
    ]

    # Panel d bottom-right n = 1,000 inset card (exact pixel coordinates, right edge aligned to ax_d = 2134.0)
    dx0, dy0, dw, dh = 1742.0, 1326.0, 392.0, 270.0
    ax_over.add_patch(
        FancyBboxPatch(
            (dx0, dy0),
            dw,
            dh,
            boxstyle="round,pad=0.0,rounding_size=8.0",
            mutation_aspect=1.0,
            facecolor="white",
            edgecolor=COL_BOX_ED,
            linewidth=0.85,
            zorder=5.0,
        )
    )
    dcx = dx0 + 0.5 * dw
    panel_d_box_texts = [
        ax_over.text(dcx, 1350.0, "n = 1,000", ha="center", va="center", fontsize=6.85, fontweight="bold", color=COL_TITLE, zorder=5.1),
        ax_over.text(dcx, 1375.0, "(Holm-significant in both)", ha="center", va="center", fontsize=6.15, fontweight="bold", color=COL_TITLE, zorder=5.1),
        ax_over.text(1956.0, 1404.0, "MIMIC", ha="right", va="center", fontsize=6.05, fontweight="bold", color=COL_GS, zorder=5.1),
        ax_over.text(1974.0, 1404.0, "/", ha="center", va="center", fontsize=6.05, color=COL_SUB, zorder=5.1),
        ax_over.text(2114.0, 1404.0, "EchoNext", ha="right", va="center", fontsize=6.05, fontweight="bold", color=COL_EN, zorder=5.1),
    ]
    for i, lbl in enumerate(["SHD", "LVEF", "TR", "MR", "RV"]):
        ry = 1435.0 + i * 33.5
        vm = int(round(pcd[("MIMIC_strict", 1000, lbl)]["d2ll"]))
        ve = int(round(pcd[("EchoNext", 1000, lbl)]["d2ll"]))
        panel_d_box_texts.extend(
            [
                ax_over.text(1766.0, ry, lbl, ha="left", va="center", fontsize=6.25, fontweight="bold", color=COL_TITLE, zorder=5.1),
                ax_over.text(1956.0, ry, f"+{vm}*", ha="right", va="center", fontsize=6.25, fontweight="bold", color=COL_GS, zorder=5.1),
                ax_over.text(1974.0, ry, "/", ha="center", va="center", fontsize=6.1, color=COL_SUB, zorder=5.1),
                ax_over.text(2114.0, ry, f"+{ve}*", ha="right", va="center", fontsize=6.25, fontweight="bold", color=COL_EN, zorder=5.1),
            ]
        )

    # Automated pixel-bounding-box overflow & collision assertions
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for t in panel_a_box_texts:
        bb = t.get_window_extent(renderer=renderer)
        y_top_px = TARGET_H_PX - bb.y1
        y_bot_px = TARGET_H_PX - bb.y0
        assert bb.x0 >= ax0 + 6.0 and bb.x1 <= ax0 + aw - 6.0, (
            f"Panel a box text {t.get_text()!r} x=({bb.x0:.1f}, {bb.x1:.1f}) violates [{ax0 + 6.0:.1f}, {ax0 + aw - 6.0:.1f}]"
        )
        assert y_top_px >= ay0 + 8.0 and y_bot_px <= ay0 + ah - 8.0, (
            f"Panel a box text {t.get_text()!r} y=({y_top_px:.1f}, {y_bot_px:.1f}) violates [{ay0 + 8.0:.1f}, {ay0 + ah - 8.0:.1f}]"
        )

    for t in panel_d_box_texts:
        bb = t.get_window_extent(renderer=renderer)
        y_top_px = TARGET_H_PX - bb.y1
        y_bot_px = TARGET_H_PX - bb.y0
        assert bb.x0 >= dx0 + 12.0 and bb.x1 <= dx0 + dw - 12.0, (
            f"Panel d box text {t.get_text()!r} x=({bb.x0:.1f}, {bb.x1:.1f}) violates [{dx0 + 12.0:.1f}, {dx0 + dw - 12.0:.1f}]"
        )
        assert y_top_px >= dy0 + 10.0 and y_bot_px <= dy0 + dh - 10.0, (
            f"Panel d box text {t.get_text()!r} y=({y_top_px:.1f}, {y_bot_px:.1f}) violates [{dy0 + 10.0:.1f}, {dy0 + dh - 10.0:.1f}]"
        )

    assert t_rv_en is not None
    bb_rv = t_rv_en.get_window_extent(renderer=renderer)
    assert bb_rv.x1 < dx0 - 10.0, (
        f"Panel d RV +25.4 label right edge ({bb_rv.x1:.1f}) collides with n=1,000 box left edge ({dx0:.1f})"
    )

    bb_foil = t_foil_c.get_window_extent(renderer=renderer)
    zero_x_px = ax_c.transData.transform((0.0, 0.0))[0]
    ax_c_left_px = ax_c.transAxes.transform((0.0, 0.0))[0]
    assert bb_foil.x0 >= ax_c_left_px and bb_foil.x1 <= zero_x_px - 8.0, (
        f"Panel c foil text x=({bb_foil.x0:.1f}, {bb_foil.x1:.1f}) violates [{ax_c_left_px:.1f}, {zero_x_px - 8.0:.1f}]"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, facecolor="white")
    plt.close(fig)

    w_px, h_px = read_png_dimensions(out_path)
    assert (w_px, h_px) == (TARGET_W_PX, TARGET_H_PX), (
        f"Output PNG size mismatch: expected ({TARGET_W_PX}, {TARGET_H_PX}), got ({w_px}, {h_px})"
    )
    print(f"All assertions passed. Wrote {out_path} ({w_px} x {h_px} px).")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--font-dir", type=Path, default=None)
    args = parser.parse_args()
    build_figure(args.out, args.font_dir)


if __name__ == "__main__":
    main()
