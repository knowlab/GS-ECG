#!/usr/bin/env python3
"""Generate manuscript Figure 5: per-finding GS-ECG deployment decision guide.

House style:
    - Arial everywhere (including mathtext), 7.2 in wide at 300 dpi (2160 px wide)
    - Printed font sizes: ticks 6.5-7 pt, axis labels 7.5-8 pt bold, headers 8 pt bold
    - Minimal chrome, frameless legend under x-axis, no shorthand codes or footnote boxes

Writes:
    GS-ECG/figures/gs_ecg_which_decision.png
"""

from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path
from typing import Sequence

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


# ---------------------------------------------------------------------------
# Paths & target canvas dimensions (7.20 x 5.25 in at 300 DPI)
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
OUT_PATH = PROJECT_ROOT / "results" / "figures_rendered" / "gs_ecg_which_decision.png"

DPI = 300
FIG_W_IN = 7.20
FIG_H_IN = 5.25
TARGET_W_PX = int(round(FIG_W_IN * DPI))  # 2160
TARGET_H_PX = int(round(FIG_H_IN * DPI))  # 1575


# ---------------------------------------------------------------------------
# Typography & global Matplotlib rcParams (house style)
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
        "hatch.linewidth": 0.65,
        "axes.unicode_minus": True,
        "svg.fonttype": "none",
    }
)


# ---------------------------------------------------------------------------
# House palette & segment styles
# ---------------------------------------------------------------------------
COL_GS = "#1f5c99"         # Navy: GS-ECG / MIMIC-IV-Ext-SHD / Exploratory
COL_S = "#10865e"          # Emerald: DGRNet (S) / Strong
COL_FT = "#b46914"         # Orange: Moderate
COL_G = "#606a79"          # Slate: ECGFounder-Frozen (G)
COL_EN = "#cc79a7"         # Reddish purple: EchoNext-Mini
COL_UNDER = "#8a94a3"      # Muted grey: Underpowered
COL_GOLD = "#d4a017"       # Gold star fill
COL_GOLD_EDGE = "#9e7408"  # Gold star edge

COL_INK = "#111827"        # Primary dark ink
COL_SUB = "#5f6875"        # Secondary grey text
COL_GRID = "#e8ecf1"       # Light grid & row dividers
COL_SPINE = "#525c68"      # Spines & header rules
COL_TICK = "#26303d"       # Axis tick labels

GRADE_COLORS: dict[str, str] = {
    "Strong": COL_S,
    "Moderate": COL_FT,
    "Exploratory": COL_GS,
    "Underpowered": COL_UNDER,
}

SEGMENT_STYLES: dict[str, dict] = {
    "G": {
        "fill": COL_G,
        "edge": COL_G,
        "lw": 0.7,
        "hatch": None,
        "hatch_color": None,
        "text_color": "#ffffff",
        "default_label": "G",
        "halo": None,
    },
    "GS_SOLID": {
        "fill": COL_GS,
        "edge": COL_GS,
        "lw": 0.7,
        "hatch": None,
        "hatch_color": None,
        "text_color": "#ffffff",
        "default_label": "G+S",
        "halo": None,
    },
    "GS_OUTLINE": {
        "fill": "#ffffff",
        "edge": COL_GS,
        "lw": 1.05,
        "hatch": None,
        "hatch_color": None,
        "text_color": COL_GS,
        "default_label": "G+S",
        "halo": None,
    },
    "S": {
        "fill": COL_S,
        "edge": COL_S,
        "lw": 0.7,
        "hatch": None,
        "hatch_color": None,
        "text_color": "#ffffff",
        "default_label": "S",
        "halo": None,
    },
    "EN_HATCH": {
        "fill": COL_S,
        "edge": COL_S,
        "lw": 0.75,
        "hatch": "//////",
        "hatch_color": "#ffffff",
        "text_color": "#ffffff",
        "default_label": "S",
        "halo": COL_S,
    },
    "UNDERPOWERED": {
        "fill": "#eef1f5",
        "edge": "#c8d0da",
        "lw": 0.75,
        "hatch": None,
        "hatch_color": None,
        "text_color": COL_SUB,
        "default_label": "",
        "halo": None,
    },
}


# ---------------------------------------------------------------------------
# Per-finding specification (exact archived boundaries, crossovers, and grades)
# ---------------------------------------------------------------------------
M_END = 30161
EN_END = 26218

ROWS: list[dict] = [
    {
        "name": "LVEF \u226445%",
        "sub": "Test positives 1,042 / 962",
        "M": [
            (100, 1000, "G"),
            (1000, 10000, "GS_SOLID"),
            (10000, M_END, "S"),
        ],
        "EN": [
            (100, 300, "G"),
            (300, 10000, "GS_SOLID"),
            (10000, EN_END, "S"),
        ],
        "m_star": 1719,
        "en_star": 7255,
        "gold_star": None,
        "grades": ("Strong", "Strong"),
    },
    {
        "name": "Composite SHD",
        "sub": "Test positives 3,228 / 2,218",
        "M": [
            (100, 1000, "G"),
            (1000, 10000, "GS_SOLID"),
            (10000, M_END, "S"),
        ],
        "EN": [
            (100, 300, "G"),
            (300, 10000, "GS_SOLID"),
            (10000, EN_END, "S"),
        ],
        "m_star": 4489,
        "en_star": 11079,
        "gold_star": None,
        "grades": ("Strong", "Strong"),
    },
    {
        "name": "Tricuspid regurgitation",
        "sub": "Test positives 693 / 353",
        "M": [
            (100, 1000, "G"),
            (1000, 10000, "GS_SOLID"),
            (10000, M_END, "S"),
        ],
        "EN": [
            (100, 300, "G"),
            (300, 10000, "GS_SOLID"),
            (10000, EN_END, "S"),
        ],
        "m_star": 3917,
        "en_star": 8300,
        "gold_star": None,
        "grades": ("Strong", "Strong"),
    },
    {
        "name": "Mitral regurgitation",
        "sub": "Test positives 620 / 337",
        "M": [
            (100, 1000, "G"),
            (1000, 10000, "GS_SOLID"),
            (10000, M_END, "S"),
        ],
        "EN": [
            (100, 300, "G"),
            (300, 10000, "GS_SOLID"),
            (10000, EN_END, "S"),
        ],
        "m_star": 1940,
        "en_star": 19965,
        "gold_star": None,
        "grades": ("Strong", "Moderate"),
    },
    {
        "name": "RV systolic dysfunction",
        "sub": "Test positives 234 / 419",
        "M": [
            (100, 1000, "G"),
            (1000, 10000, "GS_OUTLINE"),
            (10000, M_END, "S"),
        ],
        "EN": [
            (100, 300, "G"),
            (300, 10000, "GS_SOLID"),
            (10000, EN_END, "S"),
        ],
        "m_star": 1745,
        "en_star": 8169,
        "gold_star": None,
        "grades": ("Moderate", "Strong"),
    },
    {
        "name": "TR velocity \u22653.2 m/s",
        "sub": "Test positives 864 / 375",
        "M": [
            (100, 1000, "G"),
            (1000, 10000, "GS_OUTLINE"),
            (10000, M_END, "S"),
        ],
        "EN": [
            (100, 300, "G"),
            (300, 10000, "GS_OUTLINE"),
            (10000, EN_END, "S"),
        ],
        "m_star": 893,
        "en_star": 3481,
        "gold_star": None,
        "grades": ("Exploratory", "Strong"),
    },
    {
        "name": "Aortic stenosis",
        "sub": "Test positives 401 / 286",
        "M": [
            (100, 1000, "G"),
            (1000, 10000, "GS_OUTLINE"),
            (10000, M_END, "S"),
        ],
        "EN": [
            (100, 300, "G"),
            (300, 10000, "GS_SOLID"),
            (10000, EN_END, "S"),
        ],
        "m_star": 4024,
        "en_star": 3109,
        "gold_star": None,
        "grades": ("Moderate", "Strong"),
    },
    {
        "name": "LV wall thickness \u22651.3 cm",
        "sub": "Test positives 1,581 / 1,061",
        "M": [
            (100, 300, "G"),
            (300, 3000, "GS_OUTLINE"),
            (3000, M_END, "S"),
        ],
        "EN": [
            (100, 3000, "GS_OUTLINE"),
            (3000, EN_END, "S"),
        ],
        "m_star": 373,
        "en_star": 100,
        "gold_star": None,
        "grades": ("Exploratory", "Strong"),
    },
    {
        "name": "Aortic regurgitation, pulmonary regurgitation,\npericardial effusion (<3% prevalence)",
        "sub": "Test positives <150 each",
        "single": (100, M_END, "UNDERPOWERED"),
        "m_star": None,
        "en_star": None,
        "gold_star": None,
        "grades": ("Underpowered",),
    },
]


# ---------------------------------------------------------------------------
# Built-in data assertions
# ---------------------------------------------------------------------------
def run_builtin_assertions() -> None:
    assert len(ROWS) == 9, f"Expected 9 finding rows, got {len(ROWS)}"
    expected_crossovers = [
        ("LVEF \u226445%", 1719, 7255, "1,042 / 962", ("Strong", "Strong")),
        ("Composite SHD", 4489, 11079, "3,228 / 2,218", ("Strong", "Strong")),
        ("Tricuspid regurgitation", 3917, 8300, "693 / 353", ("Strong", "Strong")),
        ("Mitral regurgitation", 1940, 19965, "620 / 337", ("Strong", "Moderate")),
        ("RV systolic dysfunction", 1745, 8169, "234 / 419", ("Moderate", "Strong")),
        ("TR velocity \u22653.2 m/s", 893, 3481, "864 / 375", ("Exploratory", "Strong")),
        ("Aortic stenosis", 4024, 3109, "401 / 286", ("Moderate", "Strong")),
        ("LV wall thickness \u22651.3 cm", 373, 100, "1,581 / 1,061", ("Exploratory", "Strong")),
    ]
    for row, (exp_name, exp_m, exp_en, exp_pos, exp_grades) in zip(ROWS[:8], expected_crossovers):
        assert row["name"] == exp_name, f"Row name mismatch: {row['name']!r} != {exp_name!r}"
        assert row["m_star"] == exp_m, f"MIMIC n* mismatch for {exp_name}: {row['m_star']} != {exp_m}"
        assert row["en_star"] == exp_en, f"EchoNext n* mismatch for {exp_name}: {row['en_star']} != {exp_en}"
        assert row["sub"] == f"Test positives {exp_pos}", f"Positives mismatch for {exp_name}"
        assert row["grades"] == exp_grades, f"Grades mismatch for {exp_name}"
        assert row["M"][0][0] == 100 and row["M"][-1][1] == M_END
        assert row["EN"][0][0] == 100 and row["EN"][-1][1] == EN_END

    assert all(r["gold_star"] is None for r in ROWS)
    assert ROWS[8]["grades"] == ("Underpowered",)


def read_png_dimensions(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        header = f.read(24)
    assert header[:8] == b"\x89PNG\r\n\x1a\n", f"Not a valid PNG file: {path}"
    w, h = struct.unpack(">II", header[16:24])
    return int(w), int(h)


# ---------------------------------------------------------------------------
# Drawing helpers (all coordinates in physical inches on 7.20 x 5.25 canvas)
# ---------------------------------------------------------------------------
def draw_styled_bar(
    ax: plt.Axes,
    x0: float,
    y0: float,
    width: float,
    height: float,
    seg_type: str,
    label: str | None = None,
    rounding: float = 0.024,
    fontsize: float = 6.9,
    zorder: float = 3.0,
) -> None:
    """Draw a rounded segment bar with optional white hatch and short label."""
    st = SEGMENT_STYLES[seg_type]
    text_str = st["default_label"] if label is None else label
    assert text_str in ("", "G", "GS", "G+S", "S"), f"Disallowed in-bar label: {text_str!r}"

    r = min(rounding, height * 0.44, width * 0.30)
    boxstyle = f"round,pad=0,rounding_size={r:.4f}"

    if st["hatch"]:
        base = FancyBboxPatch(
            (x0, y0),
            width,
            height,
            boxstyle=boxstyle,
            facecolor=st["fill"],
            edgecolor=st["hatch_color"],
            hatch=st["hatch"],
            linewidth=0.0,
            zorder=zorder,
        )
        ax.add_patch(base)
        border = FancyBboxPatch(
            (x0, y0),
            width,
            height,
            boxstyle=boxstyle,
            facecolor="none",
            edgecolor=st["edge"],
            linewidth=st["lw"],
            zorder=zorder + 0.1,
        )
        ax.add_patch(border)
    else:
        patch = FancyBboxPatch(
            (x0, y0),
            width,
            height,
            boxstyle=boxstyle,
            facecolor=st["fill"],
            edgecolor=st["edge"],
            linewidth=st["lw"],
            zorder=zorder,
        )
        ax.add_patch(patch)

    if not text_str:
        return

    effects = (
        [pe.withStroke(linewidth=2.3, foreground=st["halo"])]
        if st["halo"]
        else []
    )
    ax.text(
        x0 + width / 2.0,
        y0 + height / 2.0 - 0.002,
        text_str,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=st["text_color"],
        zorder=zorder + 0.3,
        path_effects=effects,
        bbox=(
            dict(boxstyle="round,pad=0.18,rounding_size=0.25", facecolor=st["fill"], edgecolor="none")
            if st["hatch"]
            else None
        ),
    )


def draw_frameless_legend_line(
    ax: plt.Axes,
    renderer,
    y_center: float,
    x_center: float,
    items: Sequence[tuple[str, str, str]],
    fontsize: float = 6.6,
    item_gap: float = 0.14,
) -> None:
    """Center a frameless row of legend items around x_center."""
    icon_pad = 0.045
    swatch_w = 0.175
    swatch_h = 0.098

    measured: list[tuple[str, str, str, float, float]] = []
    probe = ax.text(0, 0, "", fontsize=fontsize, alpha=0.0)
    for kind, style_key, label in items:
        if kind == "swatch":
            iw = swatch_w
        elif kind == "dual_crossover":
            iw = 0.165
        else:
            iw = 0.105
        probe.set_text(label)
        tw = probe.get_window_extent(renderer=renderer).width / DPI
        measured.append((kind, style_key, label, iw, tw))
    probe.remove()

    total_w = sum(iw + icon_pad + tw for _, _, _, iw, tw in measured) + item_gap * max(len(measured) - 1, 0)
    assert total_w <= FIG_W_IN - 0.12, f"Legend row too wide ({total_w:.2f} in > {FIG_W_IN - 0.12:.2f} in)"

    cur_x = x_center - 0.5 * total_w
    for kind, style_key, label, iw, tw in measured:
        if kind == "swatch":
            draw_styled_bar(
                ax,
                cur_x,
                y_center - swatch_h / 2.0,
                iw,
                swatch_h,
                style_key,
                label="",
                rounding=0.020,
                zorder=4.0,
            )
        elif kind == "dual_crossover":
            ax.plot(
                cur_x + 0.040,
                y_center,
                marker="o",
                markersize=4.5,
                markerfacecolor=COL_GS,
                markeredgecolor="#ffffff",
                markeredgewidth=0.6,
                linestyle="None",
                zorder=4.5,
            )
            ax.plot(
                cur_x + 0.125,
                y_center,
                marker="s",
                markersize=4.3,
                markerfacecolor=COL_EN,
                markeredgecolor="#ffffff",
                markeredgewidth=0.6,
                linestyle="None",
                zorder=4.5,
            )
        elif kind == "gold_star":
            ax.plot(
                cur_x + 0.052,
                y_center + 0.003,
                marker="*",
                markersize=7.6,
                markerfacecolor=COL_GOLD,
                markeredgecolor=COL_GOLD_EDGE,
                markeredgewidth=0.45,
                linestyle="None",
                zorder=4.5,
            )

        ax.text(
            cur_x + iw + icon_pad,
            y_center - 0.002,
            label,
            ha="left",
            va="center",
            fontsize=fontsize,
            color=COL_INK,
            zorder=4.5,
        )
        cur_x += iw + icon_pad + tw + item_gap


def build_figure(output_path: Path) -> tuple[int, int]:
    """Construct Figure 5 at exact 7.20 x 5.25 in (300 dpi) in house style."""
    run_builtin_assertions()

    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=DPI, facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="white")
    ax.set_xlim(0.0, FIG_W_IN)
    ax.set_ylim(0.0, FIG_H_IN)
    ax.axis("off")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    # Horizontal geometry (inches)
    x_margin_l = 0.08
    x_margin_r = 7.12
    x_finding = 0.09
    x_lane_id = 2.23

    x_plot_100 = 2.35
    x_plot_30k = 5.51
    log_100 = math.log10(100.0)
    log_30k = math.log10(30000.0)

    def x_of_n(n_val: float) -> float:
        frac = (math.log10(n_val) - log_100) / (log_30k - log_100)
        return x_plot_100 + frac * (x_plot_30k - x_plot_100)

    x_plot_end = x_of_n(M_END)
    x_plot_center = 0.5 * (x_plot_100 + x_plot_end)
    x_evid_center = 6.36

    # 1. Top column headers & rule
    y_hdr_mid = 4.98
    y_hdr_rule = 4.77

    ax.text(
        x_finding,
        y_hdr_mid,
        "Finding",
        ha="left",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color=COL_INK,
    )

    # Compact cohort key centered above the paired lanes
    cohort_key_x0 = x_plot_center - 1.18
    ax.plot(
        cohort_key_x0,
        y_hdr_mid,
        marker="o",
        markersize=4.4,
        markerfacecolor=COL_GS,
        markeredgecolor="none",
        linestyle="None",
        zorder=4.0,
    )
    ax.text(
        cohort_key_x0 + 0.075,
        y_hdr_mid - 0.003,
        "MIMIC-IV-Ext-SHD",
        ha="left",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color=COL_INK,
    )
    cohort_key_x1 = x_plot_center + 0.24
    ax.plot(
        cohort_key_x1,
        y_hdr_mid,
        marker="s",
        markersize=4.2,
        markerfacecolor=COL_EN,
        markeredgecolor="none",
        linestyle="None",
        zorder=4.0,
    )
    ax.text(
        cohort_key_x1 + 0.075,
        y_hdr_mid - 0.003,
        "EchoNext-Mini",
        ha="left",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color=COL_INK,
    )

    ax.text(
        x_evid_center,
        y_hdr_mid,
        "Evidence\n(G at 1,000 / S at full scale)",
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color=COL_INK,
        linespacing=1.15,
    )

    ax.plot(
        [x_margin_l, x_margin_r],
        [y_hdr_rule, y_hdr_rule],
        color=COL_SPINE,
        linewidth=0.9,
        zorder=3.0,
    )

    # 2. Vertical geometry for 8 common rows + 1 thin underpowered row
    row_pitch = 0.424
    under_pitch = 0.368
    top_pad = 0.032
    y_rows_top = y_hdr_rule - top_pad
    y_rows_bottom = y_rows_top - 8 * row_pitch - under_pitch

    ticks = [100, 300, 1000, 3000, 10000, 30000]
    tick_labels = ["100", "300", "1,000", "3,000", "10,000", "30,000"]

    y_axis = y_rows_bottom - 0.015
    for t in ticks:
        xt = x_of_n(t)
        ax.plot(
            [xt, xt],
            [y_axis, y_hdr_rule],
            color=COL_GRID,
            linewidth=0.6,
            zorder=1.0,
        )

    lane_h = 0.120
    lane_gap = 0.030
    seg_gap = 0.022

    y_cursor_top = y_rows_top
    for idx, row in enumerate(ROWS):
        is_single = "single" in row
        cur_h = under_pitch if is_single else row_pitch
        y_top = y_cursor_top
        y_bot = y_top - cur_h
        y_mid = 0.5 * (y_top + y_bot)
        y_cursor_top = y_bot

        if idx > 0:
            ax.plot(
                [x_margin_l, x_margin_r],
                [y_top, y_top],
                color=COL_GRID,
                linewidth=0.65,
                zorder=1.5,
            )

        # Left column: finding name + validation positives
        if is_single:
            t_name = ax.text(
                x_finding,
                y_mid + 0.048,
                row["name"],
                ha="left",
                va="center",
                fontsize=6.8,
                fontweight="bold",
                color=COL_INK,
                linespacing=1.10,
            )
            t_sub = ax.text(
                x_finding,
                y_mid - 0.112,
                row["sub"],
                ha="left",
                va="center",
                fontsize=6.5,
                color=COL_SUB,
            )
        else:
            t_name = ax.text(
                x_finding,
                y_mid + 0.064,
                row["name"],
                ha="left",
                va="center",
                fontsize=7.5,
                fontweight="bold",
                color=COL_INK,
            )
            t_sub = ax.text(
                x_finding,
                y_mid - 0.074,
                row["sub"],
                ha="left",
                va="center",
                fontsize=6.5,
                color=COL_SUB,
            )

        # Ensure left text never collides with lane markers
        for t_obj in (t_name, t_sub):
            bb_r = t_obj.get_window_extent(renderer=renderer).x1 / DPI
            assert bb_r < x_lane_id - 0.05, (
                f"Left text {row['name']!r} extends to {bb_r:.2f} in (lane marker at {x_lane_id:.2f} in)"
            )

        # Centre column: paired lanes or thin underpowered bar
        if is_single:
            n_start, n_end, seg_type = row["single"]
            single_h = 0.115
            x0 = x_of_n(n_start)
            x1 = x_of_n(n_end)
            draw_styled_bar(
                ax,
                x0,
                y_mid - single_h / 2.0,
                x1 - x0,
                single_h,
                seg_type,
                label="",
                rounding=0.024,
            )
        else:
            y_m0 = y_mid + lane_gap / 2.0
            y_en0 = y_mid - lane_gap / 2.0 - lane_h

            # Small cohort markers at lane start (navy circle / purple square)
            ax.plot(
                x_lane_id,
                y_m0 + lane_h / 2.0,
                marker="o",
                markersize=3.8,
                markerfacecolor=COL_GS,
                markeredgecolor="none",
                linestyle="None",
                zorder=3.5,
            )
            ax.plot(
                x_lane_id,
                y_en0 + lane_h / 2.0,
                marker="s",
                markersize=3.6,
                markerfacecolor=COL_EN,
                markeredgecolor="none",
                linestyle="None",
                zorder=3.5,
            )

            # MIMIC-IV-Ext-SHD top lane
            m_segs = row["M"]
            for s_i, (n0, n1, stype) in enumerate(m_segs):
                xs0 = x_of_n(n0) + (0.0 if s_i == 0 else seg_gap / 2.0)
                xs1 = x_of_n(n1) - (0.0 if s_i == len(m_segs) - 1 else seg_gap / 2.0)
                draw_styled_bar(ax, xs0, y_m0, xs1 - xs0, lane_h, stype)

            # EchoNext-Mini bottom lane
            en_segs = row["EN"]
            for s_i, (n0, n1, stype) in enumerate(en_segs):
                xs0 = x_of_n(n0) + (0.0 if s_i == 0 else seg_gap / 2.0)
                xs1 = x_of_n(n1) - (0.0 if s_i == len(en_segs) - 1 else seg_gap / 2.0)
                draw_styled_bar(ax, xs0, y_en0, xs1 - xs0, lane_h, stype)

            # Crossover n* markers placed cleanly tangent to each lane
            if row["m_star"] is not None:
                ax.plot(
                    x_of_n(row["m_star"]),
                    y_m0 + lane_h + 0.026,
                    marker="o",
                    markersize=4.6,
                    markerfacecolor=COL_GS,
                    markeredgecolor="#ffffff",
                    markeredgewidth=0.75,
                    linestyle="None",
                    zorder=5.0,
                )
            if row["en_star"] is not None:
                ax.plot(
                    x_of_n(row["en_star"]),
                    y_en0 - 0.026,
                    marker="s",
                    markersize=4.4,
                    markerfacecolor=COL_EN,
                    markeredgecolor="#ffffff",
                    markeredgewidth=0.75,
                    linestyle="None",
                    zorder=5.0,
                )
            if row["gold_star"] is not None:
                ax.plot(
                    x_of_n(row["gold_star"]),
                    y_m0 + lane_h + 0.036,
                    marker="*",
                    markersize=8.2,
                    markerfacecolor=COL_GOLD,
                    markeredgecolor=COL_GOLD_EDGE,
                    markeredgewidth=0.45,
                    linestyle="None",
                    zorder=5.2,
                )

        # Right column: plain text coloured by grade, no boxes, no sub-notes
        grades = row["grades"]
        if len(grades) == 1:
            g_only = grades[0]
            ax.text(
                x_evid_center,
                y_mid,
                g_only,
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold",
                color=GRADE_COLORS[g_only],
            )
        else:
            g1, g2 = grades
            ax.text(
                x_evid_center - 0.055,
                y_mid,
                g1,
                ha="right",
                va="center",
                fontsize=7.3,
                fontweight="bold",
                color=GRADE_COLORS[g1],
            )
            ax.text(
                x_evid_center,
                y_mid,
                "/",
                ha="center",
                va="center",
                fontsize=7.3,
                color=COL_SUB,
            )
            ax.text(
                x_evid_center + 0.055,
                y_mid,
                g2,
                ha="left",
                va="center",
                fontsize=7.3,
                fontweight="bold",
                color=GRADE_COLORS[g2],
            )

    # 3. X-axis spine, ticks, and title
    x_spine_l = x_plot_100 - 0.05
    x_spine_r = x_plot_end + 0.04
    ax.plot(
        [x_spine_l, x_spine_r],
        [y_axis, y_axis],
        color=COL_SPINE,
        linewidth=0.8,
        zorder=3.0,
    )
    for t, lbl in zip(ticks, tick_labels):
        xt = x_of_n(t)
        ax.plot(
            [xt, xt],
            [y_axis - 0.045, y_axis],
            color=COL_SPINE,
            linewidth=0.8,
            zorder=3.0,
        )
        ax.text(
            xt,
            y_axis - 0.125,
            lbl,
            ha="center",
            va="center",
            fontsize=6.9,
            color=COL_TICK,
        )

    ax.text(
        x_plot_center,
        y_axis - 0.305,
        "Local labelled patients, n (log scale)",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=COL_INK,
    )

    # 4. Frameless legend under the x-axis (two balanced lines at >=6.5 pt)
    legend_line_1 = [
        ("swatch", "G", "Adapt frozen G"),
        ("swatch", "GS_SOLID", "Fuse G + S (G increment significant at 1,000)"),
        ("swatch", "GS_OUTLINE", "Fuse G + S (not significant at 1,000)"),
        ("swatch", "S", "Specialists"),
    ]
    legend_line_2 = [
        ("dual_crossover", "", "crossover n*(S \u2265 G) in MIMIC (circle) / EchoNext (square)"),
    ]

    draw_frameless_legend_line(
        ax,
        renderer,
        y_center=0.355,
        x_center=0.5 * FIG_W_IN,
        items=legend_line_1,
        fontsize=6.6,
        item_gap=0.14,
    )
    draw_frameless_legend_line(
        ax,
        renderer,
        y_center=0.155,
        x_center=0.5 * FIG_W_IN,
        items=legend_line_2,
        fontsize=6.6,
        item_gap=0.14,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=DPI, facecolor="white")
    plt.close(fig)

    w_px, h_px = read_png_dimensions(output_path)
    assert (w_px, h_px) == (TARGET_W_PX, TARGET_H_PX), (
        f"Output PNG size mismatch: expected ({TARGET_W_PX}, {TARGET_H_PX}), got ({w_px}, {h_px})"
    )
    assert h_px <= int(round(5.6 * DPI)), f"Figure height exceeds 5.6 in: {h_px / DPI:.2f} in"
    return w_px, h_px


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()
    w_px, h_px = build_figure(args.out)
    print(f"All assertions passed. Wrote {args.out} ({w_px} x {h_px} px; {w_px / DPI:.2f} x {h_px / DPI:.2f} in).")


if __name__ == "__main__":
    main()
