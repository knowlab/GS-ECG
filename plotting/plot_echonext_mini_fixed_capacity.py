#!/usr/bin/env python3
"""Plot the audited EchoNext-Mini capacity tables in manuscript Fig. 5/6 style."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

BLUE = "#216a99"
PALE = "#b4d2e4"
ORANGE = "#e28735"
TEAL = "#41968b"
GRID = "#e5edf3"
NAMES = {"SHD": "Composite\nSHD", "AS": "Aortic\nstenosis", "AR": "Aortic\nregurgitation",
         "MR": "Mitral\nregurgitation", "TR": "Tricuspid\nregurgitation", "PR": "Pulmonary\nregurgitation"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def style(ax, letter, title):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_linewidth(.8)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.7)
    ax.tick_params(labelsize=9, length=3, width=.7)
    ax.set_title(title, loc="left", fontsize=11, weight="bold", pad=10)
    ax.text(-.12, 1.065, letter, transform=ax.transAxes, fontsize=12, weight="bold")


def save(fig, out, stem):
    for extension in ("pdf", "svg", "png"):
        fig.savefig(out / f"{stem}.{extension}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=.07)
    plt.close(fig)


def figure5(data, out, endpoints, stem):
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.4))
    fig.subplots_adjust(left=.07, right=.99, top=.91, bottom=.09, hspace=.67, wspace=.23)
    fig.legend(handles=[Patch(facecolor=PALE, label="EchoNext-Mini Model"), Patch(facecolor=BLUE, label="G+S fusion")],
               loc="upper center", frameon=False, ncol=2, fontsize=10, bbox_to_anchor=(.52, .987), handlelength=1.8)
    audit = []
    for ax, letter, capacity in zip(axes.flat, "abcd", (1, 5, 10, 20)):
        rows = data.loc[data.capacity_percent.eq(capacity)].set_index("endpoint").loc[endpoints]
        x = np.arange(len(endpoints))
        maximum = rows[["official_TP", "GS_TP"]].to_numpy().max()
        style(ax, letter, f"{capacity}% capacity ({int(rows.n_referred.iloc[0]):,} patients)")
        for key, offset, color, textcolor in (("official_TP", -.18, PALE, "#234154"), ("GS_TP", .18, BLUE, "white")):
            bars = ax.bar(x + offset, rows[key], width=.35, color=color, zorder=3)
            for bar, value in zip(bars, rows[key]):
                inside = value > maximum * .11
                ax.text(bar.get_x() + bar.get_width() / 2, value - maximum * .022 if inside else value + maximum * .013,
                        str(int(value)), ha="center", va="top" if inside else "bottom", fontsize=9, weight="bold",
                        color=textcolor if inside else "#234154")
        for pos, (_, row) in enumerate(rows.iterrows()):
            delta = int(row.net_extra_cases)
            text = f"{delta:+d}" if delta else "0"
            text += " case" if abs(delta) == 1 else " cases"
            ax.text(pos, max(row.official_TP, row.GS_TP) + maximum * .083, text,
                    ha="center", va="bottom", color="#df7926", fontsize=9, weight="bold")
            audit.append(dict(figure=stem, panel=letter, capacity_percent=capacity, endpoint=row.name,
                              n_referred=int(row.n_referred), official_TP=int(row.official_TP), GS_TP=int(row.GS_TP),
                              net_extra_cases=delta))
        ax.set_xticks(x, [NAMES[key] for key in endpoints], fontsize=9)
        ax.set_ylabel("Positive cases retrieved", fontsize=10)
        ax.set_ylim(0, maximum * 1.30)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    save(fig, out, stem)
    return audit


def figure6(data, out, comparison=True):
    rows = data.loc[data.endpoint.eq("SHD") & data.capacity_percent.isin((10, 20, 30, 40, 50))].sort_values("capacity_percent")
    n = int(rows.n_patients.iloc[0])
    total = int(rows.n_positive.iloc[0])
    prevalence = total / n * 100
    capacity = rows.capacity_percent.to_numpy()
    k = rows.n_referred.to_numpy()
    tp = {"official": rows.official_TP.to_numpy(), "GS": rows.GS_TP.to_numpy()}
    fig, axes = plt.subplots(2, 2, figsize=(11.4 if comparison else 9.2, 7.4))
    fig.subplots_adjust(left=.085, right=.99, top=.93, bottom=.09, hspace=.64, wspace=.34)
    axa, axb, axc, axd = axes.flat
    for ax, letter, title in zip(axes.flat, "abcd", ("Referral composition", "Case capture and specificity", "SHD prevalence after prioritization", "Incremental case capture")):
        style(ax, letter, title)
    methods = ("official", "GS") if comparison else ("GS",)
    # Paired stacked bars keep the original with/without-SHD composition panel.
    for method in methods:
        offset = (-1.8 if method == "official" else 1.8) if comparison else 0
        width = 3.2 if comparison else 4.8
        positive_color = PALE if method == "official" else BLUE
        negative_color = "#f6d1ae" if method == "official" else ORANGE
        axa.bar(capacity + offset, tp[method] * 1000 / n, width=width, color=positive_color,
                edgecolor="white", linewidth=.35, zorder=3)
        axa.bar(capacity + offset, (k - tp[method]) * 1000 / n, bottom=tp[method] * 1000 / n,
                width=width, color=negative_color, edgecolor="white", linewidth=.35, zorder=3)
        for x, num in zip(capacity + offset, k * 1000 / n):
            axa.text(x, num + 6, f"{num:.0f}", ha="center", fontsize=8)
        sensitivity = tp[method] / total * 100
        specificity = (n - total - (k - tp[method])) / (n - total) * 100
        ls = "--" if method == "official" else "-"
        suffix = "EchoNext-Mini" if method == "official" else "GS-ECG"
        axb.plot(capacity, sensitivity, marker="o", ms=4, lw=1.6, ls=ls, color=BLUE, label=f"Sensitivity: {suffix}" if comparison else "Sensitivity")
        axb.plot(capacity, specificity, marker="s", ms=4, lw=1.6, ls=ls, color=TEAL, label=f"Specificity: {suffix}" if comparison else "Specificity")
        ppv = tp[method] / k * 100
        outside = (total - tp[method]) / (n - k) * 100
        axc.plot(capacity, ppv, marker="o", ms=4, lw=1.6, ls=ls, color=BLUE,
                 label=f"Referred (PPV): {suffix}" if comparison else "Referred (PPV)")
        axc.plot(capacity, outside, marker="s", ms=4, lw=1.6, ls=ls, color=ORANGE,
                 label=f"Not referred: {suffix}" if comparison else "Not referred (1 - NPV)")
    axa.set_ylabel("TTE referrals per 1,000 patients", fontsize=10)
    axa.set_ylim(0, 595 if comparison else 560)
    axa.set_xticks(capacity)
    if comparison:
        axa.legend(handles=[Patch(facecolor=PALE, label="EchoNext-Mini: with SHD"), Patch(facecolor="#f6d1ae", label="EchoNext-Mini: without SHD"),
                            Patch(facecolor=BLUE, label="GS-ECG: with SHD"), Patch(facecolor=ORANGE, label="GS-ECG: without SHD")],
                   loc="upper left", fontsize=7.4, frameon=False, ncol=1)
    else:
        axa.legend(handles=[Patch(facecolor=BLUE, label="With composite SHD"), Patch(facecolor=ORANGE, label="Without composite SHD")], frameon=False, fontsize=8)
    axb.axvline(30, color="#bdcbd5", ls="--", lw=.8)
    axb.set_ylabel("Sensitivity or specificity (%)", fontsize=10)
    axb.set_ylim(0, 105)
    axb.legend(frameon=False, fontsize=7.4, loc="lower right")
    axc.axhline(prevalence, color="#8091a6", lw=1, ls="--", label=f"Test set ({prevalence:.1f}%)")
    axc.set_ylabel("Composite SHD prevalence (%)", fontsize=10)
    axc.set_ylim(0, 105)
    if comparison:
        metric_legend = axc.legend(handles=[
            Line2D([], [], color=BLUE, marker="o", ms=4, label="Referred (PPV)"),
            Line2D([], [], color=ORANGE, marker="s", ms=4, label="Not referred (1 - NPV)"),
            Line2D([], [], color="#8091a6", ls="--", label=f"Test set ({prevalence:.1f}%)")],
            frameon=False, fontsize=7.4, loc="lower left")
        axc.add_artist(metric_legend)
        axc.legend(handles=[Line2D([], [], color="#40566a", ls="--", label="EchoNext-Mini"),
                            Line2D([], [], color="#40566a", ls="-", label="G+S fusion")],
                   frameon=False, fontsize=7.4, loc="lower right")
    else:
        axc.legend(frameon=False, fontsize=7.4, loc="lower left")
    x = np.arange(4)
    increments = []
    for method in methods:
        values = np.diff(tp[method]) * 1000 / n
        offset = (-.18 if method == "official" else .18) if comparison else 0
        color = (PALE if method == "official" else BLUE) if comparison else [BLUE, "#528db1", "#80aac4", PALE]
        bars = axd.bar(x + offset, values, width=.34 if comparison else .7, color=color,
                      label="EchoNext-Mini Model" if method == "official" else "GS-ECG", zorder=3)
        for bar, value in zip(bars, values):
            axd.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.0f}", ha="center", fontsize=9)
        for lower, upper, value in zip(capacity[:-1], capacity[1:], values):
            increments.append(dict(model=method, from_capacity_percent=int(lower), to_capacity_percent=int(upper),
                                   additional_positive_per_1000=float(value)))
    axd.set_xticks(x, ["10–20", "20–30", "30–40", "40–50"])
    axd.set_ylim(0, 102)
    axd.set_ylabel("Additional affected patients\nper 1,000 eligible patients", fontsize=10)
    if comparison:
        axd.legend(frameon=False, fontsize=8, loc="upper right")
    for ax in (axa, axb, axc):
        ax.set_xlabel("Referral capacity (%)", fontsize=10)
        ax.set_xticks(capacity)
    axd.set_xlabel("Capacity expansion (%)", fontsize=10)
    stem = "figure6_composite_capacity_comparison" if comparison else "figure6_composite_capacity_GS_ECG"
    save(fig, out, stem)
    if comparison:
        pd.DataFrame(increments).to_csv(out / "figure6_incremental_source_data.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    out = args.results.resolve()
    plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 10, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "svg.fonttype": "none", "axes.linewidth": .8,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    path = out / "label_specific_ranking_all_capacities.csv"
    checksum = digest(path)
    data = pd.read_csv(path)
    assert json.loads((out / "verification.json").read_text())["passed"]
    audit = figure5(data, out, ["SHD", "AS", "MR", "TR"], "figure5_fixed_capacity_SHD_AS_MR_TR")
    pd.DataFrame(audit).to_csv(out / "figure5_source_data.csv", index=False)
    figure6(data, out, comparison=True)
    figure6(data, out, comparison=False)
    shutil.copy2(__file__, out / "plot_echonext_fixed_capacity.py")
    assert digest(path) == checksum
    write = {p.name: digest(p) for p in out.iterdir() if p.is_file() and p.name != "output_manifest_sha256.json"}
    (out / "output_manifest_sha256.json").write_text(json.dumps(write, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"completed": True, "figure5_groups": 4, "source_data_unchanged": True, "figures": sorted(p.name for p in out.glob("*.png"))}))


if __name__ == "__main__":
    main()
