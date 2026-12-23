#!/usr/bin/env python3
"""Generate Supplementary Figure S2 (composite-SHD reliability diagrams) on locked test splits.

Reads (read-only):
  - results/referral_triage_and_calibration/mimic_iv_ext_shd_calibration_reliability_bins.csv
  - results/referral_triage_and_calibration/echonext_mini_calibration_reliability_bins.csv

Writes:
  - results/figures_rendered/supp_calibration_curves.png (7.20 x 5.25 in at 300 dpi, house palette)
"""

from __future__ import annotations

import argparse
import csv
import struct
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
TRIAGE_DIR = PROJECT_ROOT / "results" / "referral_triage_and_calibration"
OUT_PATH = PROJECT_ROOT / "results" / "figures_rendered" / "supp_calibration_curves.png"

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
        "axes.unicode_minus": True,
        "svg.fonttype": "none",
        "hatch.linewidth": 0.65,
    }
)


# ---------------------------------------------------------------------------
# House palette & series styles
# ---------------------------------------------------------------------------
COL_INK = "#111827"
COL_SUB = "#5f6875"
COL_TICK = "#26303d"
COL_SPINE = "#525c68"
COL_GRID = "#e8ecf1"

# (display_name, color, marker, linestyle, is_open_marker, markersize, zorder,
#  bar_facecolor, bar_edgecolor, bar_hatch, bar_lw)
MODEL_STYLES = [
    ("G+S fusion", "#1f5c99", "o", "-", False, 3.7, 4.6, "#1f5c99", "#164370", None, 0.4),
    ("DGRNet", "#149e6b", "o", "-", False, 4.1, 3.3, "#149e6b", "#0e744e", None, 0.4),
    ("DGRNet\u00d72", "#0b554b", "s", "--", True, 5.4, 4.1, "#e6f4f1", "#0b554b", "////", 0.8),
    ("ECGFounder-FT", "#c87519", "D", "-.", False, 3.8, 3.0, "#c87519", "#965610", None, 0.4),
]

# Three-seed locked-test composite-SHD metrics from Supplementary Table S9
PANEL_LEGEND_STATS = {
    "a": {
        "G+S fusion": "G+S fusion (Brier 0.1585, slope 1.06)",
        "DGRNet": "DGRNet (Brier 0.1609, slope 0.86)",
        "DGRNet\u00d72": "DGRNet\u00d72 (Brier 0.1590, slope 1.01)",
        "ECGFounder-FT": "ECGFounder-FT (Brier 0.1605, slope 0.91)",
    },
    "b": {
        "G+S fusion": "G+S fusion (Brier 0.1591, slope 1.07)",
        "DGRNet": "DGRNet (Brier 0.1625, slope 0.84)",
        "DGRNet\u00d72": "DGRNet\u00d72 (Brier 0.1602, slope 1.01)",
        "ECGFounder-FT": "ECGFounder-FT (Brier 0.1622, slope 0.93)",
    },
}


def read_csv(rel_path: str) -> list[dict[str, str]]:
    path = TRIAGE_DIR / rel_path
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_png_dimensions(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        header = f.read(24)
    assert header[:8] == b"\x89PNG\r\n\x1a\n", f"Not a valid PNG file: {path}"
    w, h = struct.unpack(">II", header[16:24])
    return int(w), int(h)


def load_panel_bins(rows: list[dict[str, str]], key_map: dict[str, str]) -> dict[str, list[dict[str, float]]]:
    grouped: dict[str, list[dict[str, float]]] = {disp: [] for disp, *_ in MODEL_STYLES}
    inv_map = {raw: disp for disp, raw in key_map.items()}
    for r in rows:
        raw_m = r["model"]
        if raw_m not in inv_map:
            continue
        n_val = int(r["n"])
        if n_val <= 0:
            continue
        disp = inv_map[raw_m]
        grouped[disp].append(
            {
                "bin": int(r["bin"]),
                "bin_low": float(r["bin_low"]),
                "bin_high": float(r["bin_high"]),
                "n": n_val,
                "n_pos": int(r["n_pos"]),
                "mean_pred": float(r["mean_pred"]),
                "obs_freq": float(r["obs_freq"]),
                "wilson_low": float(r["obs_wilson_low"]),
                "wilson_high": float(r["obs_wilson_high"]),
            }
        )
    for disp in grouped:
        grouped[disp].sort(key=lambda item: item["bin"])
    return grouped


def run_builtin_assertions(
    mimic_bins: dict[str, list[dict[str, float]]],
    en_bins: dict[str, list[dict[str, float]]],
) -> None:
    for disp, *_ in MODEL_STYLES:
        m_pts = mimic_bins[disp]
        en_pts = en_bins[disp]
        assert len(m_pts) == 10, f"MIMIC {disp}: expected 10 bins, got {len(m_pts)}"
        assert len(en_pts) == 10, f"EchoNext {disp}: expected 10 bins, got {len(en_pts)}"

        m_n = sum(int(p["n"]) for p in m_pts)
        m_pos = sum(int(p["n_pos"]) for p in m_pts)
        assert m_n == 7604 and m_pos == 3228, (
            f"MIMIC {disp}: expected n=7604, pos=3228, got n={m_n}, pos={m_pos}"
        )

        en_n = sum(int(p["n"]) for p in en_pts)
        en_pos = sum(int(p["n_pos"]) for p in en_pts)
        assert en_n == 5442 and en_pos == 2318, (
            f"EchoNext {disp}: expected n=5442, pos=2318, got n={en_n}, pos={en_pos}"
        )


def style_axes(ax: plt.Axes) -> None:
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
        length=3.4,
        width=0.8,
        colors=COL_SPINE,
        labelcolor=COL_TICK,
        labelsize=6.9,
        pad=3.2,
    )
    ax.set_axisbelow(True)


def build_figure(out_path: Path = OUT_PATH) -> None:
    mimic_raw = [
        r for r in read_csv("mimic_iv_ext_shd_calibration_reliability_bins.csv") if r["scope"] == "full_test"
    ]
    en_raw = read_csv("echonext_mini_calibration_reliability_bins.csv")

    mimic_bins = load_panel_bins(
        mimic_raw,
        {
            "G+S fusion": "GS_ECG",
            "DGRNet": "DGRNet",
            "DGRNet\u00d72": "DGRNet_x2",
            "ECGFounder-FT": "ECGFounder-FT",
        },
    )
    en_bins = load_panel_bins(
        en_raw,
        {
            "G+S fusion": "GS_ECG",
            "DGRNet": "DGRNet",
            "DGRNet\u00d72": "DGRNet_x2",
            "ECGFounder-FT": "FT",
        },
    )

    run_builtin_assertions(mimic_bins, en_bins)

    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=DPI, facecolor="white")
    gs = GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[3.65, 1.25],
        hspace=0.11,
        wspace=0.19,
        left=0.095,
        right=0.982,
        top=0.915,
        bottom=0.100,
    )

    panels = [
        ("a", "MIMIC-IV-Ext-SHD (n = 7,604; 42.5% SHD)", mimic_bins, 1800),
        ("b", "EchoNext-Mini Dataset (n = 5,442; 42.6% SHD)", en_bins, 1200),
    ]

    offsets = {
        "G+S fusion": -0.0055,
        "DGRNet\u00d72": 0.0055,
        "DGRNet": -0.0020,
        "ECGFounder-FT": 0.0020,
    }

    for col_idx, (letter, title, data_dict, y_hist_max) in enumerate(panels):
        ax_top = fig.add_subplot(gs[0, col_idx])
        ax_bot = fig.add_subplot(gs[1, col_idx], sharex=ax_top)
        style_axes(ax_top)
        style_axes(ax_bot)

        ax_top.plot(
            [0.0, 1.0],
            [0.0, 1.0],
            linestyle=":",
            linewidth=1.1,
            color=COL_SPINE,
            label="Ideal calibration",
            zorder=1.0,
        )

        bar_width = 0.019
        model_bar_shifts = [-1.5 * bar_width, -0.5 * bar_width, 0.5 * bar_width, 1.5 * bar_width]
        bar_handles = []

        for m_idx, (
            disp,
            color,
            marker,
            ls,
            is_open,
            ms,
            zord,
            bar_fc,
            bar_ec,
            bar_hatch,
            bar_lw,
        ) in enumerate(MODEL_STYLES):
            pts = data_dict[disp]
            xs = np.array([p["mean_pred"] for p in pts])
            ys = np.array([p["obs_freq"] for p in pts])
            y_lo = np.clip(ys - np.array([p["wilson_low"] for p in pts]), 0.0, None)
            y_hi = np.clip(np.array([p["wilson_high"] for p in pts]) - ys, 0.0, None)

            ax_top.plot(
                xs,
                ys,
                linestyle=ls,
                linewidth=1.35,
                color=color,
                marker=marker,
                markersize=ms,
                markerfacecolor="white" if is_open else color,
                markeredgecolor=color if is_open else "white",
                markeredgewidth=1.25 if is_open else 0.45,
                label=PANEL_LEGEND_STATS[letter][disp],
                zorder=zord,
            )
            ax_top.errorbar(
                xs + offsets[disp],
                ys,
                yerr=[y_lo, y_hi],
                fmt="none",
                ecolor=color,
                elinewidth=0.72,
                capsize=1.4,
                capthick=0.72,
                alpha=0.55,
                zorder=zord - 0.3,
            )

            bin_centers = np.array([0.5 * (p["bin_low"] + p["bin_high"]) for p in pts])
            counts = np.array([p["n"] for p in pts])
            bar_alpha = 1.0 if bar_hatch else 0.88
            ax_bot.bar(
                bin_centers + model_bar_shifts[m_idx],
                counts,
                width=bar_width,
                facecolor=bar_fc,
                edgecolor=bar_ec,
                linewidth=bar_lw,
                hatch=bar_hatch,
                alpha=bar_alpha,
                zorder=2.5,
            )
            bar_handles.append(
                Patch(
                    facecolor=bar_fc,
                    edgecolor=bar_ec,
                    linewidth=bar_lw,
                    hatch=bar_hatch,
                    alpha=bar_alpha,
                    label=disp,
                )
            )

        # Separate bold lowercase panel letter + bold sentence-case panel title on identical baseline
        ax_top.text(
            -0.185 if col_idx == 0 else -0.115,
            1.032,
            letter,
            transform=ax_top.transAxes,
            ha="left",
            va="baseline",
            fontsize=9.8,
            fontweight="bold",
            color=COL_INK,
            clip_on=False,
        )
        ax_top.text(
            0.0,
            1.032,
            title,
            transform=ax_top.transAxes,
            ha="left",
            va="baseline",
            fontsize=8.3,
            fontweight="bold",
            color=COL_INK,
            clip_on=False,
        )

        ax_top.set_xlim(-0.02, 1.02)
        ax_top.set_ylim(-0.02, 1.02)
        yticks = np.linspace(0.0, 1.0, 6)
        ax_top.set_yticks(yticks, [f"{v:.1f}" for v in yticks])
        if col_idx == 0:
            ax_top.set_ylabel(
                "Observed composite-SHD frequency",
                fontsize=7.8,
                fontweight="bold",
                color=COL_INK,
                labelpad=5.0,
            )
        ax_top.grid(True, axis="y", linestyle="-", linewidth=0.55, color=COL_GRID, zorder=0.2)
        plt.setp(ax_top.get_xticklabels(), visible=False)

        ax_bot.set_xlim(-0.02, 1.02)
        xticks = np.linspace(0.0, 1.0, 6)
        ax_bot.set_xticks(xticks, [f"{v:.1f}" for v in xticks])
        ax_bot.set_ylim(0, y_hist_max)
        hist_ticks = [0, y_hist_max // 2, y_hist_max]
        ax_bot.set_yticks(hist_ticks, [f"{v:,}" for v in hist_ticks])
        ax_bot.set_xlabel(
            "Predicted composite-SHD probability",
            fontsize=7.8,
            fontweight="bold",
            color=COL_INK,
            labelpad=4.5,
        )
        if col_idx == 0:
            ax_bot.set_ylabel(
                "Patients\nper bin",
                fontsize=7.8,
                fontweight="bold",
                color=COL_INK,
                labelpad=5.0,
            )
        ax_bot.grid(True, axis="y", linestyle="-", linewidth=0.55, color=COL_GRID, zorder=0.2)

        leg = ax_top.legend(
            loc="upper left",
            bbox_to_anchor=(0.015, 0.99),
            frameon=False,
            fontsize=6.35,
            handlelength=1.85,
            handletextpad=0.45,
            labelspacing=0.34,
            borderpad=0.0,
        )
        for txt in leg.get_texts():
            txt.set_color(COL_INK)

        if col_idx == 0:
            leg_bot = ax_bot.legend(
                handles=bar_handles,
                loc="upper right",
                bbox_to_anchor=(0.99, 0.98),
                ncol=2,
                frameon=False,
                fontsize=6.1,
                handlelength=1.15,
                handleheight=0.85,
                handletextpad=0.4,
                columnspacing=0.9,
                labelspacing=0.28,
                borderpad=0.0,
            )
            for txt in leg_bot.get_texts():
                txt.set_color(COL_INK)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, facecolor="white")
    plt.close(fig)

    w_px, h_px = read_png_dimensions(out_path)
    assert (w_px, h_px) == (TARGET_W_PX, TARGET_H_PX), (
        f"Output PNG size mismatch: expected ({TARGET_W_PX}, {TARGET_H_PX}), got ({w_px}, {h_px})"
    )
    print(f"All assertions passed. Wrote {out_path} ({w_px} x {h_px} px; {w_px / DPI:.2f} x {h_px / DPI:.2f} in).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()
    build_figure(args.out)


if __name__ == "__main__":
    main()
