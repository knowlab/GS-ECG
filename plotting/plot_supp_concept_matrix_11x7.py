#!/usr/bin/env python3
"""Rebuild Supplementary Figure S1 (supp_concept_matrix_11x7.png) on MIMIC-IV-Ext-SHD locked test.

Reads (read-only):
    results/locked_test_when_what_which/concept_matrix_11x7_test_all_budgets_cells.csv

Verifies against Supplementary Table S7 (tab:s-concept):
    - 54 evaluable cells per budget (5 physiologically linked, 49 unlinked; 216 total)

Writes:
    results/figures_rendered/supp_concept_matrix_11x7.png (7.20 x 8.35 in at 300 DPI)
"""

from __future__ import annotations

import argparse
import csv
import struct
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np


# ---------------------------------------------------------------------------
# Paths & target canvas dimensions (portrait 7.20 x 8.35 in <= 8.50 in)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
CSV_PATH = PROJECT_ROOT / "results" / "locked_test_when_what_which" / "concept_matrix_11x7_test_all_budgets_cells.csv"
OUT_PATH = PROJECT_ROOT / "results" / "figures_rendered" / "supp_concept_matrix_11x7.png"

DPI = 300
FIG_W_IN = 7.20
FIG_H_IN = 8.35
TARGET_W_PX = int(round(FIG_W_IN * DPI))  # 2160
TARGET_H_PX = int(round(FIG_H_IN * DPI))  # 2505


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
        "font.size": 7.2,
        "mathtext.fontset": "custom",
        "mathtext.rm": _PRIMARY_FONT,
        "mathtext.it": f"{_PRIMARY_FONT}:italic",
        "mathtext.bf": f"{_PRIMARY_FONT}:bold",
        "axes.unicode_minus": True,
        "svg.fonttype": "none",
    }
)


# ---------------------------------------------------------------------------
# House palette & diverging colour scale [-4, +4]
# ---------------------------------------------------------------------------
COL_INK = "#111827"
COL_SUB = "#5f6875"
COL_TICK = "#26303d"
COL_SPINE = "#525c68"
COL_GRID = "#e8ecf1"

COL_GS_NAVY = "#1f5c99"    # G vs S strip colour in panel e
COL_NULL_SLATE = "#606a79" # S' null strip colour in panel e
COL_NA_FILL = "#eaedf2"    # Masked n/a cell fill
COL_NA_TEXT = "#6b7280"    # Masked n/a cell label

GS_DIV_CMAP = LinearSegmentedColormap.from_list(
    "gs_div",
    ["#1F77B4", "#8CC0DF", "#F8FAFC", "#FDB863", "#E66101"],
    N=256,
)
NORM_IW = TwoSlopeNorm(vmin=-4.0, vcenter=0.0, vmax=4.0)

BUDGETS = (300, 1000, 3000, 30161)

LABEL_ORDER = [
    "LVWT", "AS", "AR", "PR",
    "LVEF", "TR", "MR", "TRV", "RV", "SHD", "EFF",
]

CONCEPT_SPEC = [
    ("voltage_hypertrophy", "Voltage"),
    ("rhythm_af_flutter", "Rhythm"),
    ("pacing", "Pacing"),
    ("conduction_bbb_fasc", "Conduction"),
    ("infarct_stt", "Infarct/ST\u2013T"),
    ("pericarditis_ste", "Pericarditis"),
    ("age_sex", "Age/sex"),
]
CONCEPT_KEYS = [k for k, _ in CONCEPT_SPEC]
CONCEPT_LABELS = [lbl for _, lbl in CONCEPT_SPEC]


# ---------------------------------------------------------------------------
# Data loading & mandatory Table S7 assertions
# ---------------------------------------------------------------------------
def load_cells() -> list[dict[str, str]]:
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"Required CSV not found: {CSV_PATH}")
    with CSV_PATH.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify_against_table_s7(rows: list[dict[str, str]]) -> None:
    """Assert exact agreement with Supplementary Table S7 (tab:s-concept) on locked test."""
    assert len(rows) == 308, f"Expected 308 rows (4 budgets x 77 cells), got {len(rows)}"

    expected_g_sig = {300: 3, 1000: 2, 3000: 1, 30161: 4}
    expected_sp_sig = {300: 1, 1000: 1, 3000: 0, 30161: 1}
    expected_sd_g = {300: 2.79, 1000: 2.90, 3000: 2.54, 30161: 1.68}
    expected_sd_sp = {300: 1.03, 1000: 1.17, 3000: 0.75, 30161: 0.62}

    total_ev = 0
    total_g_sig = 0
    total_sp_sig = 0

    for b in BUDGETS:
        sub = [r for r in rows if int(r["n_patients"]) == b]
        assert len(sub) == 77, f"Budget n={b}: expected 77 cells, got {len(sub)}"

        ev = [r for r in sub if r["evaluable_pos_ge30"] == "True"]
        assert len(ev) == 54, f"Budget n={b}: expected 54 evaluable cells, got {len(ev)}"

        foc_ev = [r for r in ev if r["is_focal_prespec"] == "True"]
        unlinked_ev = [r for r in ev if r["is_focal_prespec"] == "False"]
        assert len(foc_ev) == 5 and len(unlinked_ev) == 49, (
            f"Budget n={b}: expected 5 linked / 49 unlinked evaluable cells, "
            f"got {len(foc_ev)} / {len(unlinked_ev)}"
        )

        g_sig = sum(1 for r in ev if r["iw_sig95"] == "True")
        sp_sig = sum(1 for r in ev if r["iw_sprime_sig95"] == "True")
        assert g_sig == expected_g_sig[b], (
            f"Budget n={b}: G vs S CI-excl-0 expected {expected_g_sig[b]}, got {g_sig}"
        )
        assert sp_sig == expected_sp_sig[b], (
            f"Budget n={b}: S' null CI-excl-0 expected {expected_sp_sig[b]}, got {sp_sig}"
        )

        g_vals = np.array([float(r["iw_x100"]) for r in ev], dtype=np.float64)
        sp_vals = np.array([float(r["iw_sprime_x100"]) for r in ev], dtype=np.float64)
        sd_g = round(float(np.std(g_vals, ddof=1)), 2)
        sd_sp = round(float(np.std(sp_vals, ddof=1)), 2)
        assert sd_g == expected_sd_g[b], f"Budget n={b}: SD(G vs S) expected {expected_sd_g[b]}, got {sd_g}"
        assert sd_sp == expected_sd_sp[b], f"Budget n={b}: SD(S' null) expected {expected_sd_sp[b]}, got {sd_sp}"

        total_ev += len(ev)
        total_g_sig += g_sig
        total_sp_sig += sp_sig

    assert total_ev == 216
    assert total_g_sig == 10
    assert total_sp_sig == 3


def read_png_dimensions(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        header = f.read(24)
    assert header[:8] == b"\x89PNG\r\n\x1a\n", f"Not a valid PNG file: {path}"
    w, h = struct.unpack(">II", header[16:24])
    return int(w), int(h)


# ---------------------------------------------------------------------------
# Panel drawing helpers
# ---------------------------------------------------------------------------
def format_cell_value(val: float, is_sig: bool) -> str:
    s = f"{val:+.1f}"
    if s == "-0.0":
        s = "+0.0"
    s = s.replace("-", "\u2212")
    return f"{s}*" if is_sig else s


def draw_heatmap_panel(
    ax: plt.Axes,
    budget_rows: list[dict[str, str]],
    val_col: str,
    sig_col: str,
    show_group_labels: bool,
) -> None:
    gap = 0.34
    row_y = [float(r) if r < 4 else float(r) + gap for r in range(len(LABEL_ORDER))]
    y_max = row_y[-1] + 0.52

    lookup = {(r["concept"], r["label"]): r for r in budget_rows}

    ax.set_xlim(-0.52, len(CONCEPT_KEYS) - 0.48)
    ax.set_ylim(y_max, -0.52)

    ax.set_xticks(range(len(CONCEPT_KEYS)))
    ax.set_xticklabels(
        CONCEPT_LABELS,
        fontsize=6.6,
        color=COL_TICK,
        rotation=28,
        ha="left",
        rotation_mode="anchor",
    )
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=2.2)

    ax.set_yticks(row_y)
    ax.set_yticklabels(LABEL_ORDER, fontsize=6.8, color=COL_TICK)
    ax.tick_params(axis="y", length=0, pad=3.0)

    for sp in ax.spines.values():
        sp.set_visible(False)

    for r_idx, lab in enumerate(LABEL_ORDER):
        yc = row_y[r_idx]
        for c_idx, concept in enumerate(CONCEPT_KEYS):
            rec = lookup[(concept, lab)]
            is_ev = rec["evaluable_pos_ge30"] == "True"
            if is_ev:
                val = float(rec[val_col])
                is_sig = rec[sig_col] == "True"
                fc = GS_DIV_CMAP(NORM_IW(np.clip(val, -4.0, 4.0)))
                txt = format_cell_value(val, is_sig)
                tcol = "#ffffff" if abs(val) >= 2.85 else COL_INK
                fw = "bold" if is_sig else "normal"
            else:
                fc = COL_NA_FILL
                txt = "n/a"
                tcol = COL_NA_TEXT
                fw = "normal"

            rect = Rectangle(
                (c_idx - 0.5, yc - 0.5),
                1.0,
                1.0,
                facecolor=fc,
                edgecolor="#ffffff",
                linewidth=0.85,
                zorder=2.0,
            )
            ax.add_patch(rect)
            ax.text(
                c_idx,
                yc,
                txt,
                ha="center",
                va="center",
                fontsize=6.4,
                color=tcol,
                fontweight=fw,
                zorder=3.0,
            )

            bstyle = rec["focal_box_style"]
            if bstyle in ("solid", "dashed"):
                ls = "-" if bstyle == "solid" else (0, (2.6, 1.8))
                lw = 1.25 if bstyle == "solid" else 1.05
                box = Rectangle(
                    (c_idx - 0.48, yc - 0.48),
                    0.96,
                    0.96,
                    fill=False,
                    edgecolor=COL_INK,
                    linewidth=lw,
                    linestyle=ls,
                    zorder=5.0,
                )
                ax.add_patch(box)

    ax.axhline(3.5 + gap / 2.0, color="#cbd5e1", linewidth=0.85, zorder=4.0)

    if show_group_labels:
        ax.text(
            -1.46,
            1.5,
            "structural",
            rotation=90,
            ha="center",
            va="center",
            fontsize=6.7,
            color=COL_SUB,
            clip_on=False,
        )
        ax.text(
            -1.46,
            7.0 + gap,
            "functional and\nhaemodynamic",
            rotation=90,
            ha="center",
            va="center",
            fontsize=6.7,
            color=COL_SUB,
            linespacing=1.05,
            clip_on=False,
        )


def draw_dispersion_panel(ax: plt.Axes, rows: list[dict[str, str]]) -> None:
    """Draw Panel e: cellwise dispersion across all 4 budgets (G vs S and S' null)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COL_SPINE)
    ax.spines["bottom"].set_color(COL_SPINE)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    # Top-to-bottom order: n = 300, 1,000, 3,000, 30,161
    # Use inverted y-axis so y=0 is top and y increases downward
    pair_pitch = 1.32
    strip_offset = 0.44

    y_ticks: list[float] = []
    y_labels: list[str] = []
    y_label_colors: list[str] = []

    rng = np.random.default_rng(202612)

    ax.axvline(0.0, color=COL_SPINE, linewidth=0.85, linestyle=(0, (3.6, 2.6)), zorder=1.2)

    for b_idx, b in enumerate(BUDGETS):
        ev = [r for r in rows if int(r["n_patients"]) == b and r["evaluable_pos_ge30"] == "True"]
        y_base = b_idx * pair_pitch
        y_g = y_base
        y_sp = y_base + strip_offset

        if b_idx > 0:
            y_div = y_base - 0.5 * (pair_pitch - strip_offset)
            ax.axhline(y_div, color=COL_GRID, linewidth=0.7, zorder=0.6)

        # Budget group label on far left
        ax.text(
            -13.9,
            0.5 * (y_g + y_sp),
            f"n = {b:,}",
            ha="left",
            va="center",
            fontsize=7.1,
            fontweight="bold",
            color=COL_INK,
            clip_on=False,
        )

        for y0, strip_lbl, col_name, color in (
            (y_g, "G vs S", "iw_x100", COL_GS_NAVY),
            (y_sp, "S\u2032 null", "iw_sprime_x100", COL_NULL_SLATE),
        ):
            y_ticks.append(y0)
            y_labels.append(strip_lbl)
            y_label_colors.append(color)

            vals = np.array([float(r[col_name]) for r in ev], dtype=np.float64)
            is_foc = np.array([r["is_focal_prespec"] == "True" for r in ev], dtype=bool)

            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            ax.plot(
                [q25, q75],
                [y0, y0],
                color=color,
                linewidth=4.2,
                alpha=0.28,
                solid_capstyle="round",
                zorder=2.0,
            )
            ax.scatter(
                [med],
                [y0],
                color=COL_INK,
                marker="|",
                s=68,
                linewidths=1.6,
                zorder=5.0,
            )

            jit = rng.uniform(-0.11, 0.11, size=len(vals))
            ax.scatter(
                vals[~is_foc],
                y0 + jit[~is_foc],
                color=color,
                alpha=0.55,
                s=13,
                edgecolors="none",
                zorder=3.0,
            )
            ax.scatter(
                vals[is_foc],
                y0 + jit[is_foc],
                color=color,
                alpha=0.95,
                s=27,
                edgecolors=COL_INK,
                linewidths=0.85,
                zorder=4.0,
            )

            sd_val = float(np.std(vals, ddof=1))
            ax.text(
                15.05,
                y0,
                f"SD {sd_val:.2f}",
                ha="left",
                va="center",
                fontsize=6.8,
                fontweight="bold" if col_name == "iw_x100" else "normal",
                color=color if col_name == "iw_x100" else COL_SUB,
                clip_on=False,
            )

    ax.set_xlim(-9.6, 14.6)
    ax.set_ylim(3 * pair_pitch + strip_offset + 0.48, -0.48)

    xticks = [-8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14]
    xtick_labels = [
        f"\u2212{abs(t)}" if t < 0 else (f"+{t}" if t > 0 else "0")
        for t in xticks
    ]
    ax.set_xticks(xticks, xtick_labels)
    ax.set_yticks(y_ticks, y_labels)
    ax.tick_params(
        axis="x",
        direction="out",
        length=3.2,
        width=0.8,
        colors=COL_SPINE,
        labelcolor=COL_TICK,
        labelsize=6.8,
        pad=3.0,
    )
    ax.tick_params(axis="y", length=0, pad=4.0, labelsize=6.8)
    for tick_txt, c_txt in zip(ax.get_yticklabels(), y_label_colors):
        tick_txt.set_color(c_txt)
        tick_txt.set_fontweight("bold")

    ax.set_xlabel(
        "Cellwise interaction, Iw \u00d7 100 (AUROC percentage points)",
        fontsize=7.8,
        fontweight="bold",
        color=COL_INK,
        labelpad=5.0,
    )

    # Compact frameless legend in the open lower-right area of Panel e
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor=COL_GS_NAVY,
            markeredgecolor=COL_INK,
            markeredgewidth=0.85,
            markersize=5.0,
            label="Prespecified linked cells (5)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor=COL_GS_NAVY,
            markeredgecolor="none",
            alpha=0.60,
            markersize=4.0,
            label="Unlinked cells (49)",
        ),
        Line2D(
            [0],
            [0],
            color=COL_NULL_SLATE,
            linewidth=3.8,
            alpha=0.38,
            marker="|",
            markersize=7.0,
            markeredgecolor=COL_INK,
            markeredgewidth=1.4,
            label="Median and IQR",
        ),
    ]
    leg = ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(0.995, 0.02),
        frameon=False,
        fontsize=6.7,
        handlelength=1.4,
        handletextpad=0.45,
        labelspacing=0.32,
        borderpad=0.0,
    )
    for txt in leg.get_texts():
        txt.set_color(COL_INK)


def build_figure(out_path: Path = OUT_PATH) -> tuple[int, int]:
    rows = load_cells()
    verify_against_table_s7(rows)

    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=DPI, facecolor="white")

    # Full-canvas axes in top-down inches [0..7.20] x [0..8.35] for panel letters & titles
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="white")
    ax_bg.set_xlim(0.0, FIG_W_IN)
    ax_bg.set_ylim(FIG_H_IN, 0.0)
    ax_bg.axis("off")

    def in_rect(x0: float, y_top: float, w: float, h: float) -> list[float]:
        return [
            x0 / FIG_W_IN,
            (FIG_H_IN - (y_top + h)) / FIG_H_IN,
            w / FIG_W_IN,
            h / FIG_H_IN,
        ]

    # Geometry for 2x2 heatmaps (a, b on Row 1; c, d on Row 2)
    hm_w = 2.74
    hm_h = 1.92
    x_col1 = 0.88
    x_col2 = 4.24

    y_row1_title = 0.22
    y_row1_hm = 0.72

    y_row2_title = 2.86
    y_row2_hm = 3.36

    # Panel letters & sentence-case titles for a-d
    panel_headers = [
        ("a", 0.14, x_col1, y_row1_title, "G vs S (n = 1,000)"),
        ("b", 3.84, x_col2, y_row1_title, "G vs S (n = 30,161)"),
        ("c", 0.14, x_col1, y_row2_title, "Same-family S\u2032 null (n = 1,000)"),
        ("d", 3.84, x_col2, y_row2_title, "Same-family S\u2032 null (n = 30,161)"),
    ]
    for letter, lx, tx, ty, title in panel_headers:
        ax_bg.text(
            lx,
            ty,
            letter,
            ha="left",
            va="center",
            fontsize=9.8,
            fontweight="bold",
            color=COL_INK,
        )
        ax_bg.text(
            tx,
            ty,
            title,
            ha="left",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=COL_INK,
        )

    rows_1000 = [r for r in rows if int(r["n_patients"]) == 1000]
    rows_30161 = [r for r in rows if int(r["n_patients"]) == 30161]

    ax_a = fig.add_axes(in_rect(x_col1, y_row1_hm, hm_w, hm_h))
    draw_heatmap_panel(ax_a, rows_1000, "iw_x100", "iw_sig95", show_group_labels=True)

    ax_b = fig.add_axes(in_rect(x_col2, y_row1_hm, hm_w, hm_h))
    draw_heatmap_panel(ax_b, rows_30161, "iw_x100", "iw_sig95", show_group_labels=False)

    ax_c = fig.add_axes(in_rect(x_col1, y_row2_hm, hm_w, hm_h))
    draw_heatmap_panel(ax_c, rows_1000, "iw_sprime_x100", "iw_sprime_sig95", show_group_labels=True)

    ax_d = fig.add_axes(in_rect(x_col2, y_row2_hm, hm_w, hm_h))
    draw_heatmap_panel(ax_d, rows_30161, "iw_sprime_x100", "iw_sprime_sig95", show_group_labels=False)

    # Shared horizontal diverging colourbar beneath panels c & d
    cb_w = 3.30
    cb_x = 0.5 * (x_col1 + x_col2 + hm_w) - 0.5 * cb_w
    ax_cb = fig.add_axes(in_rect(cb_x, 5.44, cb_w, 0.11))
    sm = plt.cm.ScalarMappable(cmap=GS_DIV_CMAP, norm=NORM_IW)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=ax_cb, orientation="horizontal", ticks=[-4, -2, 0, 2, 4])
    cb.ax.set_xticklabels(
        ["\u22124 (shifts toward S)", "\u22122", "0", "+2", "+4 (shifts toward comparator)"],
        fontsize=6.8,
        color=COL_TICK,
    )
    cb.ax.tick_params(length=2.8, width=0.75, colors=COL_SPINE, pad=2.5)
    cb.outline.set_linewidth(0.75)
    cb.outline.set_edgecolor(COL_SPINE)
    cb.set_label(
        "Cellwise interaction, Iw \u00d7 100 (AUROC percentage points)",
        fontsize=7.5,
        fontweight="bold",
        color=COL_INK,
        labelpad=3.0,
    )

    # Panel e header & dispersion strip plot across all 4 budgets
    y_e_title = 6.12
    ax_bg.text(
        0.14,
        y_e_title,
        "e",
        ha="left",
        va="center",
        fontsize=9.8,
        fontweight="bold",
        color=COL_INK,
    )
    ax_bg.text(
        x_col1,
        y_e_title,
        "Cellwise dispersion across all four budgets (54 evaluable cells per budget)",
        ha="left",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color=COL_INK,
    )

    ax_e = fig.add_axes(in_rect(1.38, 6.32, 5.14, 1.56))
    draw_dispersion_panel(ax_e, rows)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, facecolor="white")
    plt.close(fig)

    w_px, h_px = read_png_dimensions(out_path)
    assert (w_px, h_px) == (TARGET_W_PX, TARGET_H_PX), (
        f"Output PNG size mismatch: expected ({TARGET_W_PX}, {TARGET_H_PX}), got ({w_px}, {h_px})"
    )
    assert h_px <= int(round(8.5 * DPI)), f"Figure height exceeds 8.5 in: {h_px / DPI:.2f} in"
    return w_px, h_px


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()
    w_px, h_px = build_figure(args.out)
    print(f"All assertions passed. Wrote {args.out} ({w_px} x {h_px} px; {w_px / DPI:.2f} x {h_px / DPI:.2f} in).")


if __name__ == "__main__":
    main()
