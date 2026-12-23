#!/usr/bin/env python3
"""Rebuild manuscript Figure 3 (gs_ecg_when_scaling.png) from archived summary CSVs.

Reads (read-only):
    GS-ECG_scripts/figure_scripts/data_fig3/*.csv

Writes:
    GS-ECG/figures/gs_ecg_when_scaling.png (2160 x 2295 px at 300 DPI)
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
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np


# ---------------------------------------------------------------------------
# Paths & target canvas dimensions
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_DIR = PROJECT_ROOT / "results" / "locked_test_when_what_which"
OUT_PATH = PROJECT_ROOT / "results" / "figures_rendered" / "gs_ecg_when_scaling.png"

TARGET_W_PX = 2160
TARGET_H_PX = 2295
DPI = 300
FIG_W_IN = TARGET_W_PX / DPI  # 7.20 in
FIG_H_IN = TARGET_H_PX / DPI  # 7.65 in


# ---------------------------------------------------------------------------
# Typography & global Matplotlib rcParams
# ---------------------------------------------------------------------------
from matplotlib import font_manager as _fm

for _fdir, _fnames in (
    (Path("C:/Windows/Fonts"), ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf")),
    (Path("/usr/share/fonts/truetype/msttcorefonts"), ("Arial.ttf", "Arial_Bold.ttf", "Arial_Italic.ttf", "Arial_Bold_Italic.ttf", "arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf")),
    (Path("/usr/share/fonts/truetype/liberation2"), ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "LiberationSans-Italic.ttf", "LiberationSans-BoldItalic.ttf")),
    (Path("/usr/share/fonts/truetype/liberation"), ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "LiberationSans-Italic.ttf", "LiberationSans-BoldItalic.ttf")),
):
    if _fdir.is_dir():
        for _fn in _fnames:
            if (_fdir / _fn).is_file():
                _fm.fontManager.addfont(str(_fdir / _fn))
_avail_fonts = {f.name for f in _fm.fontManager.ttflist}
_PRIMARY_FONT = next(
    (f for f in ("Arial", "Liberation Sans", "Helvetica", "DejaVu Sans") if f in _avail_fonts),
    "DejaVu Sans",
)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
        "font.size": 7.5,
        "mathtext.fontset": "custom",
        "mathtext.rm": _PRIMARY_FONT,
        "mathtext.it": f"{_PRIMARY_FONT}:italic",
        "mathtext.bf": f"{_PRIMARY_FONT}:bold",
        "axes.unicode_minus": True,
        "svg.fonttype": "none",
    }
)


# ---------------------------------------------------------------------------
# Palette & colormap definitions (harmonized with Figures 1, 2, 4, 5, 6)
# ---------------------------------------------------------------------------
COL_GS = "#1f5c99"        # House academic navy: Equal-logit GS, Fitted G+S & MIMIC badge
COL_S = "#118c62"         # DGRNet (S) crisp emerald
COL_FT = "#c27418"        # ECGFounder-FT warm academic ochre
COL_G = "#606a79"         # ECGFounder-Frozen (G) & GS - Gx2 clean slate
COL_TEAL = "#118c62"      # GS - Sx2 unified crisp emerald
COL_EN = "#cc79a7"        # EchoNext-Mini house reddish-purple badge
COL_G_RIBBON = "#94a3b8"  # Lighter cool-slate for GS - Gx2 CI ribbon

COL_TITLE = "#111827"     # Primary dark ink
COL_CELL_DARK = "#0f172a" # Cell primary ink on light/medium blue
COL_SUB = "#5f6875"       # Subtitles, rare finding labels, captions
COL_SPINE = "#525c68"     # Axes spines & header rules
COL_TICK = "#26303d"      # Axis tick labels
COL_GRID = "#e8ecf1"      # Subtle major gridlines
COL_ZERO = "#374151"      # Zero reference line & censored cell text
COL_SEP = "#7b8594"       # Vertical dashed separator before Locked test
COL_CROSS_SG = "#1f2937"  # Vertical dashed S >= G crossover line
COL_BAND = "#cbd5e1"      # +/-0.005 equivalence band outline & upper divider
COL_RULE_LO = "#94a3b8"   # Lower divider & colorbar border
COL_CENSORED = "#f3f6fa"  # Right-censored (>26.2k) cell fill

# 21-stop calm academic navy-cerulean tint ramp anchored on #1f5c99 (100 to 30.2k)
FIG3_BLUE_STOPS = [
    "#f5f8fc",  # 0.00 (100)
    "#f0f5fb",  # 0.05
    "#ebf2f9",  # 0.10
    "#e6eef8",  # 0.15
    "#e0eaf6",  # 0.20
    "#d9e5f4",  # 0.25 (373)
    "#d2e0f1",  # 0.30
    "#cadaee",  # 0.35 (893)
    "#c1d4eb",  # 0.40
    "#b7cde7",  # 0.45
    "#adc6e3",  # 0.50 (1,719 - 1,968)
    "#a3bedf",  # 0.55 (2,625)
    "#98b6da",  # 0.60 (3,109 - 3,602)
    "#8daed5",  # 0.65 (3,917 - 4,489)
    "#83a6d0",  # 0.70
    "#789eca",  # 0.75 (6,618 - 8,300: calm cerulean, crisp dark ink)
    "#3b72a7",  # 0.80 (> 10,000 threshold: calm academic navy, crisp white ink)
    "#2f669b",  # 0.85 (13,654)
    "#255a8f",  # 0.90 (17,505)
    "#1d4f82",  # 0.95 (19,965)
    "#164474",  # 1.00 (30.2k)
]
CMAP_CROSSOVER = LinearSegmentedColormap.from_list("fig3_crossover_blues", FIG3_BLUE_STOPS, N=512)
NORM_CROSSOVER = Normalize(vmin=math.log10(100.0), vmax=math.log10(30161.0))

MIMIC_BUDGETS = [100, 300, 1000, 3000, 10000, 30161]
EN_BUDGETS = [100, 300, 1000, 3000, 10000, 26218]

# Locked test paired contrasts (90% CI) as specified for panels c and d
LOCKED_TEST_MIMIC = (0.0012, -0.0023, 0.0048, "+0.0012")
LOCKED_TEST_EN = (0.0009, -0.0033, 0.0041, "+0.0009")

PANEL_E_SPEC: list[tuple[str, str, str]] = [
    ("Macro_11", "Mean (11 outputs)", "mean"),
    ("LVWT", "LVWT \u22651.3 cm", "common"),
    ("MR", "Mitral regurgitation", "common"),
    ("RV", "RV systolic dysfunction", "common"),
    ("LVEF", "LVEF \u226445%", "common"),
    ("TRV", "TR velocity \u22653.2 m/s", "common"),
    ("AS", "Aortic stenosis", "common"),
    ("SHD", "Composite SHD", "common"),
    ("TR", "Tricuspid regurgitation", "common"),
    ("EFF", "Pericardial effusion (<3%)", "rare"),
    ("PR", "Pulmonary regurgitation (<3%)", "rare"),
    ("AR", "Aortic regurgitation (<3%)", "rare"),
]


# ---------------------------------------------------------------------------
# CSV loading helpers (using standard-library csv only)
# ---------------------------------------------------------------------------
def read_csv_rows(filename: str) -> list[dict[str, str]]:
    path = DATA_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_scaling_curves() -> tuple[dict[str, dict[int, float]], dict[str, dict[int, float]]]:
    methods = ("GS_logit_equal", "S", "G_FT", "G_echo")
    mimic: dict[str, dict[int, float]] = {m: {} for m in methods}
    for row in read_csv_rows("mimic_iv_ext_shd_test_scaling_curves.csv"):
        if row["protocol"] == "strict" and row["method"] in mimic:
            mimic[row["method"]][int(row["n_patients"])] = float(row["macro_auprc"])

    echonext: dict[str, dict[int, float]] = {m: {} for m in methods}
    for row in read_csv_rows("echonext_mini_test_shared11_scaling_curves.csv"):
        if row["method"] in echonext:
            echonext[row["method"]][int(row["n_patients"])] = float(row["macro_auprc"])

    for m in methods:
        assert sorted(mimic[m]) == MIMIC_BUDGETS, f"MIMIC budgets mismatch for {m}: {sorted(mimic[m])}"
        assert sorted(echonext[m]) == EN_BUDGETS, f"EchoNext budgets mismatch for {m}: {sorted(echonext[m])}"

    return mimic, echonext


def load_paired_contrasts() -> tuple[
    dict[str, dict[int, tuple[float, float, float]]],
    dict[str, dict[int, tuple[float, float, float]]],
]:
    c_s2 = "GS_logit_equal_minus_S_x2_logit_equal"
    c_g2 = "GS_cached_logit_equal_minus_G_echo_x2_logit_equal"
    wanted = (c_s2, c_g2)

    mimic: dict[str, dict[int, tuple[float, float, float]]] = {k: {} for k in wanted}
    for row in read_csv_rows("mimic_iv_ext_shd_test_same_family_contrasts.csv"):
        if row["protocol"] == "strict" and row["contrast"] in mimic:
            n = int(row["n_patients"])
            mimic[row["contrast"]][n] = (
                float(row["macro_auprc_point_delta"]),
                float(row["macro_auprc_t_ci95_lo"]),
                float(row["macro_auprc_t_ci95_hi"]),
            )

    echonext: dict[str, dict[int, tuple[float, float, float]]] = {k: {} for k in wanted}
    for row in read_csv_rows("echonext_mini_test_same_family_contrasts.csv"):
        if row.get("label_set", "EchoNext_11shared") == "EchoNext_11shared" and row["contrast"] in echonext:
            n = int(row["n_patients"])
            echonext[row["contrast"]][n] = (
                float(row["macro_auprc_point_delta"]),
                float(row["macro_auprc_t_ci95_lo"]),
                float(row["macro_auprc_t_ci95_hi"]),
            )

    for k in wanted:
        assert sorted(mimic[k]) == MIMIC_BUDGETS, f"MIMIC contrast budgets mismatch for {k}"
        assert sorted(echonext[k]) == EN_BUDGETS, f"EchoNext contrast budgets mismatch for {k}"

    return mimic, echonext


def format_crossover_display(point_raw: str, censored_raw: str, max_tag: str) -> tuple[str, float | None]:
    """Return (display_value_str, numeric_n_star_for_color_or_None_if_right_censored)."""
    c = censored_raw.strip()
    p = point_raw.strip()
    if c == "<=100":
        return ("\u2264100", 100.0)
    if c.startswith(">"):
        return (max_tag, None)
    assert p != "", f"Expected numeric n_star_point when censored={c!r}"
    val = float(p)
    rounded = int(round(val))
    assert str(rounded) == c, f"Rounded point {rounded} != censored column {c}"
    return (f"{rounded:,}", val)


def format_ci_display(lo_raw: str, hi_raw: str, max_tag: str) -> str:
    """Format 95% bootstrap CI as '(lo\u2013hi)' or '(lo to >30.2k)' / '(lo to >26.2k)'."""
    lo_s = lo_raw.strip()
    hi_s = hi_raw.strip()
    assert lo_s != "", "Missing lower CI bound"
    lo_fmt = f"{int(round(float(lo_s))):,}"
    if hi_s != "":
        hi_fmt = f"{int(round(float(hi_s))):,}"
        return f"({lo_fmt}\u2013{hi_fmt})"
    return f"({lo_fmt} to {max_tag})"


def load_crossovers() -> tuple[dict[tuple[str, str], dict], dict[tuple[str, str], dict]]:
    """Load MIMIC and EchoNext crossover tables keyed by (reference, label)."""
    mimic_xo: dict[tuple[str, str], dict] = {}
    for row in read_csv_rows("mimic_iv_ext_shd_test_per_finding_crossovers.csv"):
        if row["protocol"] == "strict" and row["reference"] in ("G_echo", "G_FT"):
            disp, num = format_crossover_display(
                row["n_star_point"], row["n_star_point_censored"], ">30.2k"
            )
            ci_str = (
                format_ci_display(row["n_star_ci95_lo"], row["n_star_ci95_hi"], ">30.2k")
                if row["reference"] == "G_echo"
                else ""
            )
            mimic_xo[(row["reference"], row["label"])] = {
                "display": disp,
                "n_star": num,
                "ci": ci_str,
            }

    en_xo: dict[tuple[str, str], dict] = {}
    for row in read_csv_rows("echonext_mini_test_per_finding_crossovers.csv"):
        if row["reference"] in ("G_echo", "G_FT"):
            disp, num = format_crossover_display(
                row["en_n_star_point"], row["en_n_star_censored"], ">26.2k"
            )
            ci_str = (
                format_ci_display(row["en_n_star_ci95_lo"], row["en_n_star_ci95_hi"], ">26.2k")
                if row["reference"] == "G_echo"
                else ""
            )
            en_xo[(row["reference"], row["label"])] = {
                "display": disp,
                "n_star": num,
                "ci": ci_str,
            }

    return mimic_xo, en_xo


# ---------------------------------------------------------------------------
# Mandatory built-in data assertions
# ---------------------------------------------------------------------------
def run_builtin_assertions(
    contrasts_m: dict[str, dict[int, tuple[float, float, float]]],
    contrasts_en: dict[str, dict[int, tuple[float, float, float]]],
    mimic_xo: dict[tuple[str, str], dict],
    en_xo: dict[tuple[str, str], dict],
) -> None:
    c_s2 = "GS_logit_equal_minus_S_x2_logit_equal"
    c_g2 = "GS_cached_logit_equal_minus_G_echo_x2_logit_equal"

    expected_s2_mimic = {
        100: +0.0157,
        300: +0.0228,
        1000: +0.0141,
        3000: +0.0081,
        10000: +0.0070,
        30161: -0.0017,
    }
    expected_s2_en = {
        100: +0.0146,
        300: +0.0177,
        1000: +0.0145,
        3000: +0.0189,
        10000: +0.0104,
        26218: +0.0000,
    }
    expected_g2_mimic = {
        100: -0.0014,
        300: -0.0034,
        1000: +0.0036,
        3000: +0.0084,
        10000: +0.0220,
        30161: +0.0281,
    }
    expected_g2_en = {
        100: +0.0044,
        300: +0.0051,
        1000: +0.0065,
        3000: +0.0107,
        10000: +0.0196,
        26218: +0.0262,
    }

    for n, exp in expected_s2_mimic.items():
        got = round(contrasts_m[c_s2][n][0], 4)
        assert got == exp, f"GS - Sx2 (logit) MIMIC n={n}: expected {exp:+.4f}, got {got:+.4f}"

    for n, exp in expected_s2_en.items():
        got = round(contrasts_en[c_s2][n][0], 4)
        assert got == exp, f"GS - Sx2 (logit) EchoNext n={n}: expected {exp:+.4f}, got {got:+.4f}"

    for n, exp in expected_g2_mimic.items():
        got = round(contrasts_m[c_g2][n][0], 4)
        assert got == exp, f"GS - Gx2 MIMIC n={n}: expected {exp:+.4f}, got {got:+.4f}"

    for n, exp in expected_g2_en.items():
        got = round(contrasts_en[c_g2][n][0], 4)
        assert got == exp, f"GS - Gx2 EchoNext n={n}: expected {exp:+.4f}, got {got:+.4f}"

    expected_pe_mimic = {
        "LVWT": "373",
        "TRV": "893",
        "LVEF": "1,719",
        "RV": "1,745",
        "MR": "1,940",
        "AR": "2,625",
        "PR": "3,602",
        "TR": "3,917",
        "AS": "4,024",
        "SHD": "4,489",
        "EFF": "17,505",
        "Macro_11": "1,968",
    }
    expected_pe_en = {
        "LVWT": "\u2264100",
        "MR": "19,965",
        "RV": "8,169",
        "LVEF": "7,255",
        "TRV": "3,481",
        "AS": "3,109",
        "SHD": "11,079",
        "TR": "8,300",
        "EFF": "6,757",
        "PR": "10,783",
        "AR": "13,654",
        "Macro_11": "6,618",
    }

    for lbl, exp in expected_pe_mimic.items():
        got = mimic_xo[("G_echo", lbl)]["display"]
        assert got == exp, f"Panel e MIMIC {lbl}: expected {exp!r}, got {got!r}"

    for lbl, exp in expected_pe_en.items():
        got = en_xo[("G_echo", lbl)]["display"]
        assert got == exp, f"Panel e EchoNext {lbl}: expected {exp!r}, got {got!r}"

    # Verify key primary Welch-Satterthwaite 95% t-CI bounds on locked test
    m_3k_s2 = (round(contrasts_m[c_s2][3000][1], 4), round(contrasts_m[c_s2][3000][2], 4))
    assert m_3k_s2 == (0.0034, 0.0128), f"MIMIC 3k (G+S)-Sx2 t-CI mismatch: {m_3k_s2}"
    m_3k_g2 = (round(contrasts_m[c_g2][3000][1], 4), round(contrasts_m[c_g2][3000][2], 4))
    assert m_3k_g2 == (0.0014, 0.0155), f"MIMIC 3k (G+S)-Gx2 t-CI mismatch: {m_3k_g2}"
    en_1k_g2 = (round(contrasts_en[c_g2][1000][1], 4), round(contrasts_en[c_g2][1000][2], 4))
    assert en_1k_g2 == (0.0012, 0.0119), f"EchoNext 1k (G+S)-Gx2 t-CI mismatch: {en_1k_g2}"

    # Also verify Panel a/b S >= FT crossover annotations
    assert mimic_xo[("G_FT", "Macro_11")]["display"] == "4,137"
    assert en_xo[("G_FT", "Macro_11")]["display"] == "14,629"


def read_png_dimensions(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        header = f.read(24)
    assert header[:8] == b"\x89PNG\r\n\x1a\n", f"Not a valid PNG file: {path}"
    w, h = struct.unpack(">II", header[16:24])
    return int(w), int(h)


# ---------------------------------------------------------------------------
# Axes coordinate & styling helpers
# ---------------------------------------------------------------------------
def px_rect(x0: float, y_top: float, w: float, h: float) -> list[float]:
    """Convert top-down pixel rectangle on 2160 x 2496 canvas to Matplotlib [l, b, w, h]."""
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
        labelsize=7.5,
        pad=4.0,
    )
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Panel drawing routines
# ---------------------------------------------------------------------------
def draw_scaling_panel(
    ax: plt.Axes,
    curves: dict[str, dict[int, float]],
    budgets: list[int],
    last_tick_label: str,
    n_star_g: float,
    n_star_g_disp: str,
    n_star_ft: float,
    n_star_ft_disp: str,
) -> None:
    style_axes_common(ax)

    # Exact log10 mapping matching reference pixel ticks (228.5 px/decade on 646-px axis)
    x_min_log = 2.0 - 46.0 / 228.5
    x_max_log = x_min_log + 646.0 / 228.5
    y_min, y_max = 0.16, 0.16 + 416.0 / 1960.0

    ax.set_xlim(x_min_log, x_max_log)
    ax.set_ylim(y_min, y_max)

    xs_log = [math.log10(b) for b in budgets]
    tick_labels = ["100", "300", "1k", "3k", "10k", last_tick_label]
    ax.set_xticks(xs_log, tick_labels)

    yticks = [0.16, 0.20, 0.24, 0.28, 0.32, 0.36]
    ax.set_yticks(yticks, [f"{v:.2f}" for v in yticks])

    for xt in xs_log:
        ax.axvline(xt, color=COL_GRID, linewidth=0.55, zorder=1.0)
    for yt in yticks[1:]:
        ax.axhline(yt, color=COL_GRID, linewidth=0.55, zorder=1.0)

    # Vertical crossover lines
    xg_log = math.log10(n_star_g)
    xft_log = math.log10(n_star_ft)
    ax.axvline(
        xg_log,
        color=COL_CROSS_SG,
        linestyle=(0, (4.2, 3.0)),
        linewidth=1.1,
        zorder=2.2,
    )
    ax.axvline(
        xft_log,
        color=COL_FT,
        linestyle=(0, (1.4, 2.2)),
        linewidth=1.2,
        zorder=2.2,
    )

    # Crossover labels above the panel
    y_annot = y_max + 0.0055
    if last_tick_label == "30.2k":
        ax.text(
            xg_log - 0.048,
            y_annot,
            f"S \u2265 G: {n_star_g_disp}",
            ha="right",
            va="bottom",
            fontsize=7.1,
            fontweight="bold",
            color=COL_CROSS_SG,
            clip_on=False,
        )
        ax.text(
            xft_log - 0.011,
            y_annot,
            f"S \u2265 FT: {n_star_ft_disp}",
            ha="left",
            va="bottom",
            fontsize=7.1,
            fontweight="bold",
            color=COL_FT,
            clip_on=False,
        )
    else:
        ax.text(
            xg_log - 0.070,
            y_annot,
            f"S \u2265 G: {n_star_g_disp}",
            ha="right",
            va="bottom",
            fontsize=7.1,
            fontweight="bold",
            color=COL_CROSS_SG,
            clip_on=False,
        )
        ax.text(
            xft_log - 0.013,
            y_annot,
            f"S \u2265 FT: {n_star_ft_disp}",
            ha="left",
            va="bottom",
            fontsize=7.1,
            fontweight="bold",
            color=COL_FT,
            clip_on=False,
        )

    # Four learning-curve series
    series_cfg = [
        ("G_echo", COL_G, "D", "white", COL_G, 1.1, 3.8, 3.2),
        ("G_FT", COL_FT, "^", COL_FT, "white", 0.5, 4.4, 3.4),
        ("S", COL_S, "o", COL_S, "white", 0.5, 4.1, 3.6),
        ("GS_logit_equal", COL_GS, "D", COL_GS, "white", 0.5, 4.0, 3.8),
    ]
    for key, lcol, marker, mfc, mec, mew, ms, z in series_cfg:
        ys = [curves[key][b] for b in budgets]
        ax.plot(
            xs_log,
            ys,
            color=lcol,
            linewidth=1.45,
            marker=marker,
            markersize=ms,
            markerfacecolor=mfc,
            markeredgecolor=mec,
            markeredgewidth=mew,
            zorder=z,
        )

    # Right-side series end labels with subtle leader lines
    y_gs_end = curves["GS_logit_equal"][budgets[-1]]
    if last_tick_label == "30.2k":
        label_y_targets = [
            ("GS_logit_equal", "Equal-logit G+S", COL_GS, 0.3650, "center"),
            ("S", "DGRNet (S)", COL_S, 0.3475, "center"),
            ("G_FT", "ECGFounder-FT", COL_FT, 0.3299, "center"),
            ("G_echo", "ECGFounder-\nFrozen (G)", COL_G, 0.2923, "center"),
        ]
    else:
        label_y_targets = [
            ("GS_logit_equal", "Equal-logit G+S", COL_GS, 0.3605, "center"),
            ("S", "DGRNet (S)", COL_S, 0.3427, "center"),
            ("G_FT", "ECGFounder-FT", COL_FT, 0.3253, "center"),
            ("G_echo", "ECGFounder-\nFrozen (G)", COL_G, 0.2878, "center"),
        ]
    _ = y_gs_end

    x_last = xs_log[-1]
    x_lead_end = x_max_log - 0.018
    x_lbl = x_max_log + 0.010

    for key, text, col, y_lbl, va_mode in label_y_targets:
        y0 = curves[key][budgets[-1]]
        # For two-line label, aim leader at top line center
        y_aim = y_lbl + (0.0065 if "\n" in text else 0.0)
        ax.plot(
            [x_last + 0.025, x_lead_end],
            [y0, y_aim],
            color=col,
            linewidth=0.75,
            alpha=0.65,
            clip_on=False,
            zorder=2.5,
        )
        ax.text(
            x_lbl,
            y_lbl,
            text,
            ha="left",
            va=va_mode,
            fontsize=7.2,
            fontweight="bold",
            color=col,
            linespacing=1.08,
            clip_on=False,
        )


def draw_contrast_panel(
    ax: plt.Axes,
    contrasts: dict[str, dict[int, tuple[float, float, float]]],
    budgets: list[int],
    last_tick_label: str,
    fusion_window: tuple[float, float],
    fusion_label: str,
    locked_test: tuple[float, float, float, str],
    pm_above: bool,
    show_legend: bool,
) -> None:
    style_axes_common(ax)

    # Same log10 scale as panels a/b, extended to 907 px total width for Locked test
    x_min_log = 2.0 - 46.0 / 228.5
    x_max_log = x_min_log + 907.0 / 228.5

    # 8125 px per AUPRC unit; y=0 at y_px=1097; spine top at y_px=800 (+0.03655);
    # header band extends up to y_px=752 (+0.04246)
    px_per_unit = 8125.0
    y_min = -(1206.0 - 1097.0) / px_per_unit     # -0.013415
    y_spine_top = (1097.0 - 800.0) / px_per_unit # +0.036554
    y_max = (1097.0 - 752.0) / px_per_unit       # +0.042462

    ax.set_xlim(x_min_log, x_max_log)
    ax.set_ylim(y_min, y_max)
    ax.spines["left"].set_bounds(y_min, y_spine_top)

    xs_log = [math.log10(b) for b in budgets]
    tick_labels = ["100", "300", "1k", "3k", "10k", last_tick_label]
    ax.set_xticks(xs_log, tick_labels)

    yticks = [-0.01, 0.00, 0.01, 0.02, 0.03]
    ytick_labels = ["\u22120.01", "0.00", "+0.01", "+0.02", "+0.03"]
    ax.set_yticks(yticks, ytick_labels)

    # Major gridlines (vertical lines clipped to spine height so header band stays clean)
    y_spine_frac = (y_spine_top - y_min) / (y_max - y_min)
    for xt in xs_log:
        ax.axvline(xt, ymin=0.0, ymax=y_spine_frac, color=COL_GRID, linewidth=0.55, zorder=0.8)
    for yt in yticks:
        if yt != 0.0:
            ax.axhline(yt, color=COL_GRID, linewidth=0.55, zorder=0.8)

    # Light-blue fusion window shading (calm pale academic ice-navy matching Fig 1d / Fig 2c)
    fw_lo_log = math.log10(fusion_window[0])
    fw_hi_log = math.log10(fusion_window[1])
    ax.axvspan(fw_lo_log, fw_hi_log, color="#e6eff8", alpha=0.52, linewidth=0.0, zorder=1.0)

    # +/-0.005 practical equivalence band and zero reference line
    ax.axhspan(-0.005, 0.005, color="#e2e8f0", alpha=0.32, linewidth=0.0, zorder=0.95)
    for y_eq in (-0.005, 0.005):
        ax.axhline(
            y_eq,
            color="#cbd5e1",
            linewidth=0.55,
            linestyle=(0, (3.0, 2.5)),
            zorder=1.15,
        )
    ax.axhline(0.0, color=COL_ZERO, linewidth=1.0, zorder=2.3)

    # +/-0.005 label
    x_pm = x_min_log + 15.0 / 228.5
    if pm_above:
        ax.text(
            x_pm,
            0.0061,
            "\u00b10.005",
            ha="left",
            va="bottom",
            fontsize=6.8,
            color=COL_SUB,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.85),
            zorder=2.6,
        )
    else:
        ax.text(
            x_pm,
            -0.0055,
            "\u00b10.005",
            ha="left",
            va="top",
            fontsize=6.8,
            color=COL_SUB,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.88),
            zorder=2.6,
        )

    # Paired contrast ribbons and curves
    c_s2 = "GS_logit_equal_minus_S_x2_logit_equal"
    c_g2 = "GS_cached_logit_equal_minus_G_echo_x2_logit_equal"

    g2_pts = [contrasts[c_g2][b][0] for b in budgets]
    g2_lo = [contrasts[c_g2][b][1] for b in budgets]
    g2_hi = [contrasts[c_g2][b][2] for b in budgets]

    s2_pts = [contrasts[c_s2][b][0] for b in budgets]
    s2_lo = [contrasts[c_s2][b][1] for b in budgets]
    s2_hi = [contrasts[c_s2][b][2] for b in budgets]

    ax.fill_between(xs_log, g2_lo, g2_hi, color=COL_G_RIBBON, alpha=0.11, linewidth=0.0, zorder=1.8)
    ax.plot(xs_log, g2_lo, color=COL_G_RIBBON, linewidth=0.45, alpha=0.40, zorder=1.85)
    ax.plot(xs_log, g2_hi, color=COL_G_RIBBON, linewidth=0.45, alpha=0.40, zorder=1.85)

    ax.fill_between(xs_log, s2_lo, s2_hi, color=COL_TEAL, alpha=0.13, linewidth=0.0, zorder=1.9)
    ax.plot(xs_log, s2_lo, color=COL_TEAL, linewidth=0.50, alpha=0.35, zorder=1.95)
    ax.plot(xs_log, s2_hi, color=COL_TEAL, linewidth=0.50, alpha=0.35, zorder=1.95)

    ax.plot(
        xs_log,
        g2_pts,
        color=COL_G,
        linewidth=1.45,
        marker="s",
        markersize=3.9,
        markerfacecolor="white",
        markeredgecolor=COL_G,
        markeredgewidth=1.1,
        zorder=3.3,
    )
    ax.plot(
        xs_log,
        s2_pts,
        color=COL_TEAL,
        linewidth=1.45,
        marker="o",
        markersize=4.1,
        markerfacecolor=COL_TEAL,
        markeredgecolor="white",
        markeredgewidth=0.65,
        zorder=3.5,
    )

    # Fusion window header text
    fw_mid_log = 0.5 * (fw_lo_log + fw_hi_log)
    if "\n" in fusion_label:
        ax.text(
            fw_mid_log,
            0.0380,
            fusion_label,
            ha="center",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color=COL_GS,
            linespacing=1.12,
            zorder=4.0,
        )
    else:
        ax.text(
            fw_mid_log,
            0.0397,
            fusion_label,
            ha="center",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color=COL_GS,
            zorder=4.0,
        )

    # Shared frameless legend placed cleanly between the Panel c and d headers
    if show_legend:
        handles = [
            Line2D(
                [0],
                [0],
                color=COL_TEAL,
                linewidth=1.45,
                marker="o",
                markersize=4.1,
                markerfacecolor=COL_TEAL,
                markeredgecolor="white",
                markeredgewidth=0.65,
                label="(G+S) \u2212 S\u00d72",
            ),
            Line2D(
                [0],
                [0],
                color=COL_G,
                linewidth=1.45,
                marker="s",
                markersize=3.9,
                markerfacecolor="white",
                markeredgecolor=COL_G,
                markeredgewidth=1.1,
                label="(G+S) \u2212 G\u00d72",
            ),
        ]
        leg = ax.legend(
            handles=handles,
            loc="center right",
            bbox_to_anchor=(0.985, 1.080),
            ncol=2,
            frameon=False,
            fontsize=7.3,
            handlelength=1.7,
            handletextpad=0.45,
            columnspacing=1.25,
            borderpad=0.0,
            borderaxespad=0.0,
        )
        for txt in leg.get_texts():
            txt.set_color(COL_TITLE)

    # Vertical dashed separator and Locked test column
    x_sep = x_min_log + 658.5 / 228.5
    x_lt = x_min_log + 782.0 / 228.5
    ax.axvline(
        x_sep,
        color=COL_SEP,
        linestyle=(0, (4.2, 3.0)),
        linewidth=1.0,
        zorder=2.4,
    )

    ax.text(
        x_lt,
        0.0373,
        "Fitted G+S\nfusion",
        ha="center",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=COL_GS,
        linespacing=1.12,
        zorder=4.0,
    )

    lt_pt, lt_lo, lt_hi, lt_lbl = locked_test
    ax.plot([x_lt, x_lt], [lt_lo, lt_hi], color=COL_GS, linewidth=1.45, zorder=3.4)
    ax.plot(
        [x_lt],
        [lt_pt],
        marker="o",
        markersize=4.1,
        markerfacecolor=COL_GS,
        markeredgecolor="white",
        markeredgewidth=0.65,
        linestyle="None",
        zorder=3.6,
    )
    ax.text(
        x_lt,
        lt_hi + 0.0028,
        lt_lbl,
        ha="center",
        va="bottom",
        fontsize=7.5,
        fontweight="bold",
        color=COL_GS,
        zorder=4.0,
    )

    # X-axis label centered under the learning-curve portion [100 .. max_n]
    x_curve_mid_frac = (0.5 * (xs_log[0] + xs_log[-1]) - x_min_log) / (x_max_log - x_min_log)
    ax.text(
        x_curve_mid_frac,
        -0.175,
        "Labelled patients (n, log scale)",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.1,
        fontweight="bold",
        color=COL_TITLE,
    )


def draw_panel_e(
    fig: plt.Figure,
    ax_canvas: plt.Axes,
    mimic_xo: dict[tuple[str, str], dict],
    en_xo: dict[tuple[str, str], dict],
) -> None:
    """Draw Panel e table heat map and horizontal log10(n*) colorbar."""
    # Column geometry in top-down pixel coordinates on 2160 x 2496 canvas
    m_x0, m_x1 = 905.0, 1370.0
    en_x0, en_x1 = 1389.0, 1854.0
    cell_w = m_x1 - m_x0  # 465 px
    m_xc = 0.5 * (m_x0 + m_x1)
    en_xc = 0.5 * (en_x0 + en_x1)
    lbl_x = 866.0

    # Column headers with house dual-cohort badges (optically centered over each column)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    badge_gap_px = 20.5
    badge_rad_px = 9.6
    for col_xc, label_text, mk, mk_size, mk_col in (
        (m_xc, "MIMIC-IV-Ext-SHD", "o", 4.6, COL_GS),
        (en_xc, "EchoNext-Mini", "s", 4.4, COL_EN),
    ):
        t_hdr = ax_canvas.text(
            col_xc,
            1284.0,
            label_text,
            ha="left",
            va="center",
            fontsize=8.1,
            fontweight="bold",
            color=COL_TITLE,
        )
        txt_w_px = t_hdr.get_window_extent(renderer=renderer).width
        total_w_px = badge_rad_px + badge_gap_px + txt_w_px
        x_mk = col_xc - 0.5 * total_w_px + badge_rad_px
        x_txt = x_mk + badge_gap_px
        t_hdr.set_position((x_txt, 1284.0))
        ax_canvas.plot(
            [x_mk],
            [1283.5],
            marker=mk,
            markersize=mk_size,
            markerfacecolor=mk_col,
            markeredgecolor="none",
            linestyle="None",
            zorder=4.0,
        )
    ax_canvas.plot([903.0, 1856.0], [1312.5, 1312.5], color=COL_SPINE, linewidth=1.0, zorder=2.0)

    # Compressed row y-tops (~8% shorter height while preserving >=6.5 pt fonts)
    row_y_tops: list[float] = [1322.0]
    for i in range(8):
        row_y_tops.append(1399.5 + i * 63.5)
    for j in range(3):
        row_y_tops.append(1923.5 + j * 63.5)
    cell_h = 57.2

    # Horizontal group rules
    ax_canvas.plot([303.0, 1856.0], [1389.5, 1389.5], color=COL_BAND, linewidth=0.8, zorder=2.0)
    ax_canvas.plot([303.0, 1856.0], [1912.5, 1912.5], color=COL_RULE_LO, linewidth=1.0, zorder=2.0)

    for (code, row_label, group), y_top in zip(PANEL_E_SPEC, row_y_tops):
        y_mid = y_top + 0.5 * cell_h
        lbl_weight = "bold" if group == "mean" else "normal"
        lbl_color = COL_SUB if group == "rare" else COL_TITLE
        ax_canvas.text(
            lbl_x,
            y_mid,
            row_label,
            ha="right",
            va="center",
            fontsize=7.7,
            fontweight=lbl_weight,
            color=lbl_color,
        )

        for x0, xc, cell_info in (
            (m_x0, m_xc, mimic_xo[("G_echo", code)]),
            (en_x0, en_xc, en_xo[("G_echo", code)]),
        ):
            n_val = cell_info["n_star"]
            if n_val is None:
                fill_rgba: str | tuple[float, float, float, float] = COL_CENSORED
                prim_col = COL_ZERO
                ci_col = COL_ZERO
            else:
                log_n = math.log10(max(100.0, min(30161.0, n_val)))
                fill_rgba = CMAP_CROSSOVER(NORM_CROSSOVER(log_n))
                if n_val > 10000.0:
                    prim_col = "#ffffff"
                    ci_col = "#ffffff"
                else:
                    prim_col = COL_CELL_DARK
                    ci_col = COL_CELL_DARK

            patch = FancyBboxPatch(
                (x0, y_top),
                cell_w,
                cell_h,
                boxstyle="round,pad=0,rounding_size=5.0",
                mutation_aspect=1.0,
                facecolor=fill_rgba,
                edgecolor="none",
                linewidth=0.0,
                zorder=2.0,
            )
            ax_canvas.add_patch(patch)

            ax_canvas.text(
                xc,
                y_top + 16.5,
                cell_info["display"],
                ha="center",
                va="center",
                fontsize=7.0,
                fontweight="bold",
                color=prim_col,
                zorder=3.0,
            )
            ax_canvas.text(
                xc,
                y_top + 42.0,
                cell_info["ci"],
                ha="center",
                va="center",
                fontsize=6.5,
                fontweight="normal",
                color=ci_col,
                zorder=3.0,
            )

    # Colorbar below Panel e: x=[765..1395] (630 px), y=[2146.0..2168.0] (22 px)
    ax_cb = fig.add_axes(px_rect(765.0, 2146.0, 630.0, 22.0))
    grad = np.linspace(NORM_CROSSOVER.vmin, NORM_CROSSOVER.vmax, 512).reshape(1, -1)
    ax_cb.imshow(
        grad,
        aspect="auto",
        cmap=CMAP_CROSSOVER,
        norm=NORM_CROSSOVER,
        extent=(NORM_CROSSOVER.vmin, NORM_CROSSOVER.vmax, 0.0, 1.0),
        origin="lower",
    )
    ax_cb.set_yticks([])
    cb_ticks = [math.log10(100.0), math.log10(1000.0), math.log10(10000.0), math.log10(30161.0)]
    ax_cb.set_xticks(cb_ticks, ["100", "1k", "10k", "30.2k"])
    ax_cb.tick_params(
        axis="x",
        direction="out",
        length=3.0,
        width=0.8,
        colors=COL_SPINE,
        labelcolor=COL_SPINE,
        labelsize=7.0,
        pad=3.2,
    )
    for sp in ax_cb.spines.values():
        sp.set_edgecolor(COL_RULE_LO)
        sp.set_linewidth(0.8)

    ax_canvas.text(
        1080.0,
        2242.0,
        "Lighter = specialist overtakes the frozen generalist with fewer labelled patients",
        ha="center",
        va="center",
        fontsize=7.1,
        color=COL_SUB,
    )


# ---------------------------------------------------------------------------
# Main figure builder
# ---------------------------------------------------------------------------
def build_figure(out_path: Path = OUT_PATH) -> None:
    curves_m, curves_en = load_scaling_curves()
    contrasts_m, contrasts_en = load_paired_contrasts()
    mimic_xo, en_xo = load_crossovers()

    # Fail loudly if any required value deviates
    run_builtin_assertions(contrasts_m, contrasts_en, mimic_xo, en_xo)

    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=DPI, facecolor="white")

    # Full-canvas pixel-coordinate background axes for titles, panel letters, y-labels, and Panel e
    ax_canvas = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="white")
    ax_canvas.set_xlim(0.0, float(TARGET_W_PX))
    ax_canvas.set_ylim(float(TARGET_H_PX), 0.0)
    ax_canvas.axis("off")

    # Panel letters a-e
    panel_letters = [
        ("a", 26.0, 42.0),
        ("b", 1136.0, 42.0),
        ("c", 26.0, 612.0),
        ("d", 1136.0, 612.0),
        ("e", 25.0, 1234.0),
    ]
    for letter, lx, ly in panel_letters:
        ax_canvas.text(
            lx,
            ly,
            letter,
            ha="left",
            va="center",
            fontsize=10.0,
            fontweight="bold",
            color=COL_TITLE,
        )

    # Row 1 titles & locked-test cohort sizes (with house dual-cohort badges)
    ax_canvas.plot([200.5], [41.5], marker="o", markersize=4.8, markerfacecolor=COL_GS, markeredgecolor="none", linestyle="None", zorder=4.0)
    ax_canvas.text(221.0, 42.0, "MIMIC-IV-Ext-SHD", ha="left", va="center", fontsize=8.5, fontweight="bold", color=COL_TITLE)
    ax_canvas.text(1046.0, 45.0, "7,604 locked-test patients", ha="right", va="center", fontsize=7.2, color=COL_SUB)
    ax_canvas.plot([1238.5], [41.5], marker="s", markersize=4.6, markerfacecolor=COL_EN, markeredgecolor="none", linestyle="None", zorder=4.0)
    ax_canvas.text(1259.0, 42.0, "EchoNext-Mini", ha="left", va="center", fontsize=8.5, fontweight="bold", color=COL_TITLE)
    ax_canvas.text(2121.0, 45.0, "5,442 locked-test patients", ha="right", va="center", fontsize=7.2, color=COL_SUB)

    # Row 2 titles (grey subtitle dropped to caption for cleaner height)
    ax_canvas.plot([200.5], [611.5], marker="o", markersize=4.8, markerfacecolor=COL_GS, markeredgecolor="none", linestyle="None", zorder=4.0)
    ax_canvas.text(221.0, 612.0, "MIMIC-IV-Ext-SHD", ha="left", va="center", fontsize=8.5, fontweight="bold", color=COL_TITLE)
    ax_canvas.plot([1238.5], [611.5], marker="s", markersize=4.6, markerfacecolor=COL_EN, markeredgecolor="none", linestyle="None", zorder=4.0)
    ax_canvas.text(1259.0, 612.0, "EchoNext-Mini", ha="left", va="center", fontsize=8.5, fontweight="bold", color=COL_TITLE)

    # Panel e title
    ax_canvas.text(
        192.0,
        1234.0,
        "Per-finding crossover n* (DGRNet \u2265 ECGFounder-Frozen)",
        ha="left",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color=COL_TITLE,
    )

    # Shared row Y-axis labels
    ax_canvas.text(
        35.0,
        319.0,
        "Mean AUPRC",
        ha="center",
        va="center",
        rotation=90,
        fontsize=8.0,
        fontweight="bold",
        color=COL_TITLE,
    )
    ax_canvas.text(
        35.0,
        886.0,
        "Paired \u0394 mean AUPRC",
        ha="center",
        va="center",
        rotation=90,
        fontsize=8.0,
        fontweight="bold",
        color=COL_TITLE,
    )

    # Panels a & b (top row)
    ax_a = fig.add_axes(px_rect(192.0, 120.0, 646.0, 398.0))
    draw_scaling_panel(
        ax_a,
        curves=curves_m,
        budgets=MIMIC_BUDGETS,
        last_tick_label="30.2k",
        n_star_g=float(mimic_xo[("G_echo", "Macro_11")]["n_star"]),
        n_star_g_disp=mimic_xo[("G_echo", "Macro_11")]["display"],
        n_star_ft=float(mimic_xo[("G_FT", "Macro_11")]["n_star"]),
        n_star_ft_disp=mimic_xo[("G_FT", "Macro_11")]["display"],
    )

    ax_b = fig.add_axes(px_rect(1230.0, 120.0, 646.0, 398.0))
    draw_scaling_panel(
        ax_b,
        curves=curves_en,
        budgets=EN_BUDGETS,
        last_tick_label="26.2k",
        n_star_g=float(en_xo[("G_echo", "Macro_11")]["n_star"]),
        n_star_g_disp=en_xo[("G_echo", "Macro_11")]["display"],
        n_star_ft=float(en_xo[("G_FT", "Macro_11")]["n_star"]),
        n_star_ft_disp=en_xo[("G_FT", "Macro_11")]["display"],
    )

    # Panels c & d (middle row)
    ax_c = fig.add_axes(px_rect(192.0, 646.0, 907.0, 436.0))
    draw_contrast_panel(
        ax_c,
        contrasts=contrasts_m,
        budgets=MIMIC_BUDGETS,
        last_tick_label="30.2k",
        fusion_window=(1000.0, 10000.0),
        fusion_label="fusion window",
        locked_test=LOCKED_TEST_MIMIC,
        pm_above=True,
        show_legend=True,
    )

    ax_d = fig.add_axes(px_rect(1230.0, 646.0, 907.0, 436.0))
    draw_contrast_panel(
        ax_d,
        contrasts=contrasts_en,
        budgets=EN_BUDGETS,
        last_tick_label="26.2k",
        fusion_window=(1000.0, 10000.0),
        fusion_label="fusion window",
        locked_test=LOCKED_TEST_EN,
        pm_above=False,
        show_legend=False,
    )

    # Panel e (bottom row)
    draw_panel_e(fig, ax_canvas, mimic_xo, en_xo)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, facecolor="white")
    plt.close(fig)

    w_px, h_px = read_png_dimensions(out_path)
    assert (w_px, h_px) == (TARGET_W_PX, TARGET_H_PX), (
        f"Output PNG size mismatch: expected ({TARGET_W_PX}, {TARGET_H_PX}), got ({w_px}, {h_px})"
    )
    print(f"All assertions passed. Wrote {out_path} ({w_px} x {h_px} px).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()
    build_figure(args.out)


if __name__ == "__main__":
    main()
