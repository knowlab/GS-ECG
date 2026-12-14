#!/usr/bin/env python3
"""Generate publication schematics for Main Figs. 1, 7, and 8 directly from manifests.

  - Fig. 1: GS-ECG (When / What / Which) framework overview.
  - Fig. 7: MIMIC-IV-Ext-SHD v2 cohort filtering, prosthetic exclusion, and ECG-TTE linkage flow.
  - Fig. 8: Model architecture diagram (frozen ECGFounder G, dilated DGRNet S, G+S fusion, equal-logit G+S).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    *,
    fc: str = "#F8FAFC",
    ec: str = "#334155",
    title_color: str = "#0F172A",
    lw: float = 1.2,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2.0, y + h * 0.70, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color=title_color)
    ax.text(x + w / 2.0, y + h * 0.30, body, ha="center", va="center", fontsize=8.3, color="#334155")


def _arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float, color: str = "#475569") -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, mutation_scale=12),
    )


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
        paths.append(p)
    plt.close(fig)
    return paths


def plot_fig1_framework_overview(out_dir: Path) -> list[Path]:
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.5, 0.94,
        "GS-ECG Framework: When, What, and Which for Generalist-Specialist ECG Screening",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0F172A",
    )

    _box(ax, 0.03, 0.44, 0.27, 0.36, "1. WHEN (Label Regime)", "6-budget scaling (100 to Full)\nCrossover n* & Welch t-CIs\nLow-label: equal-logit G+S\nAbundant: S matches ECGFounder-FT", fc="#EFF6FF", ec="#1F6FB2")
    _box(ax, 0.365, 0.44, 0.27, 0.36, "2. WHAT (Signal Division)", "11 x 7 ECG-concept matrix\nG: rhythm/conduction priors\nS: preserved physical uV amplitude\nOverlap & Delta 2*Delta_LL vs S'", fc="#FFF7ED", ec="#D95F02")
    _box(ax, 0.70, 0.44, 0.27, 0.36, "3. WHICH (Deployment Rule)", "Cross-system transfer (MIMIC <-> EN)\nLow-shot recalibration (n=100-300)\nFixed-capacity triage & calibration\nSingle locked-test governance", fc="#ECFDF5", ec="#1B9E77")

    _arrow(ax, 0.305, 0.62, 0.360, 0.62)
    _arrow(ax, 0.640, 0.62, 0.695, 0.62)

    _box(
        ax, 0.08, 0.08, 0.84, 0.24,
        "Audited Multi-Health-System Cohorts (Patient-Disjoint Splits)",
        "MIMIC-IV-Ext-SHD: 50,690 patients / 273,766 linked ECGs (10 findings + composite SHD)  |  "
        "EchoNext-Mini: 36,286 patients / 82,543 modeled ECGs (11 shared + PASP)",
        fc="#F8FAFC", ec="#64748B",
    )
    return _save(fig, out_dir, "fig1_gs_ecg_framework_overview")


def plot_fig7_cohort_flow(out_dir: Path) -> list[Path]:
    tables_m = json.loads((PROJECT_ROOT / "manifests" / "mimic_iv_ext_shd_tables_manifest.json").read_text(encoding="utf-8"))
    build_m = json.loads((PROJECT_ROOT / "manifests" / "mimic_iv_ext_shd_splits_manifest.json").read_text(encoding="utf-8"))["splits"]

    fig, ax = plt.subplots(figsize=(11.2, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.96, "MIMIC-IV-Ext-SHD Cohort Construction and ECG-TTE Linkage Flow", ha="center", va="center", fontsize=12.0, fontweight="bold")

    raw_ecg = tables_m["ecg_filter_v1_no_waveform_check"]["input_ecg_rows"]
    elig_ecg = tables_m["ecg_v2_eligible"]
    tte_tot = tables_m["tte_total"]
    native_tte = tables_m["native_tte"]
    e2_tte = tables_m["E2"]
    linked_ecgs = tables_m["linked_ecgs"]
    linked_pts = tables_m["linked_patients"]

    _box(ax, 0.05, 0.72, 0.40, 0.16, "MIMIC-IV-ECG Raw Records", f"{raw_ecg:,} ECGs -> {elig_ecg:,} eligible ECGs\n(age>=18, valid intervals, non-paced, 12-lead 500 Hz, 80 QC excl.)", fc="#EFF6FF", ec="#1F6FB2")
    _box(ax, 0.55, 0.72, 0.40, 0.16, "MIMIC-IV-ECHO TTE Records", f"{tte_tot:,} TTEs -> {native_tte:,} native-valve -> {e2_tte:,} eligible\n(2-pass prosthetic/TAVR/repair exclusion + LVEF/wall/valve)", fc="#FFF7ED", ec="#D95F02")
    _box(ax, 0.18, 0.42, 0.64, 0.18, "Forward Nearest-TTE Linkage (MIMIC-IV-Ext-SHD)", f"{linked_ecgs:,} linked ECGs across {linked_pts:,} patients\nWithin 365d: {tables_m['within_365d']:,} ECGs | >365d presumed negative: {tables_m['beyond_365d_negative']:,} ECGs", fc="#ECFDF5", ec="#1B9E77")

    _arrow(ax, 0.25, 0.72, 0.40, 0.60)
    _arrow(ax, 0.75, 0.72, 0.60, 0.60)

    tr = build_m["splits"]["train"]
    va = build_m["splits"]["val"]
    te = build_m["splits"]["test"]
    ex = build_m["expert"]
    fu = build_m["fusion"]

    _box(ax, 0.04, 0.08, 0.38, 0.20, "Train Split (70% Patients, All Linked ECGs)", f"{tr['patients']:,} patients / {tr['ecgs']:,} ECGs\nT_expert (85%): {ex['patients']:,} pts ({ex['ecgs']:,} ECGs)\nT_fusion (15%): {fu['patients']:,} pts ({fu['ecgs']:,} ECGs)", fc="#F8FAFC", ec="#475569")
    _box(ax, 0.46, 0.08, 0.23, 0.20, "Validation (15%)", f"{va['patients']:,} patients\n1 latest ECG / patient\nModel & threshold lock", fc="#F8FAFC", ec="#475569")
    _box(ax, 0.73, 0.08, 0.23, 0.20, "Locked Test (15%)", f"{te['patients']:,} patients\n1 latest ECG / patient\nSingle locked evaluation", fc="#FEF2F2", ec="#B91C1C", title_color="#991B1B")

    _arrow(ax, 0.35, 0.42, 0.23, 0.28)
    _arrow(ax, 0.50, 0.42, 0.575, 0.28)
    _arrow(ax, 0.65, 0.42, 0.845, 0.28)
    return _save(fig, out_dir, "fig7_mimic_iv_ext_shd_cohort_flow")


def plot_fig8_architecture(out_dir: Path) -> list[Path]:
    fig, ax = plt.subplots(figsize=(11.2, 5.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.94, "GS-ECG Model Architecture: Generalist (G), Compact Specialist (S), and Fusion", ha="center", va="center", fontsize=12.0, fontweight="bold")

    _box(ax, 0.03, 0.36, 0.18, 0.34, "12-Lead ECG\n+ 6 Covariates", "500 Hz x 10 s\nPhysical uV scale\n+ age, sex, HR,\nPR, QRS, QTc", fc="#F8FAFC", ec="#334155")
    _box(ax, 0.28, 0.58, 0.30, 0.26, "Generalist G (ECGFounder-Frozen)", "Per-record z-scored waveform\nFrozen 30.7M Net1D backbone\nLightweight readout head (0.80M)", fc="#FFF7ED", ec="#D95F02")
    _box(ax, 0.28, 0.18, 0.30, 0.26, "Specialist S (DGRNet)", "Lead-wise uV normalization (amplitude kept)\nMulti-scale dilated gated ResNet (0.73M)\nDilations [1, 2, 4, 8] + tabular token", fc="#EFF6FF", ec="#1F6FB2")
    _box(ax, 0.66, 0.54, 0.31, 0.28, "G+S fusion (D_fusion-fitted)", "Per-label Platt calibration on T_fusion\nConvex grid weight alpha_j (L2=0.01)\nUsed when D_fusion is available", fc="#ECFDF5", ec="#1B9E77")
    _box(ax, 0.66, 0.16, 0.31, 0.28, "equal-logit G+S (Zero-Parameter)", "sigmoid(0.5*logit(p_G) + 0.5*logit(p_S))\nRequires zero D_fusion holdout\nPreferred in low-label (n=300-3,000)", fc="#F5F3FF", ec="#6A3D9A")

    _arrow(ax, 0.21, 0.60, 0.28, 0.70)
    _arrow(ax, 0.21, 0.44, 0.28, 0.32)
    _arrow(ax, 0.58, 0.71, 0.66, 0.68)
    _arrow(ax, 0.58, 0.31, 0.66, 0.62)
    _arrow(ax, 0.58, 0.65, 0.66, 0.36)
    _arrow(ax, 0.58, 0.29, 0.66, 0.30)
    return _save(fig, out_dir, "fig8_gs_ecg_architecture")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "figures_rendered")
    args = parser.parse_args()
    out = []
    out.extend(plot_fig1_framework_overview(args.out_dir))
    out.extend(plot_fig7_cohort_flow(args.out_dir))
    out.extend(plot_fig8_architecture(args.out_dir))
    for p in out:
        print(f"Saved {p}")


if __name__ == "__main__":
    main()
