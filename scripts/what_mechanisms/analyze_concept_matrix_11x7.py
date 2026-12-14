#!/usr/bin/env python3
"""Step 7: Compute full 11 labels x 7 independent concepts Iw matrices (n=1k & full 30k),
S'-as-G null control, pre-specified block contrasts with shared 2,000-draw bootstrap distributions,
and measured Panels A-C preview figure.

Strictly uses saved strict-protocol MIMIC-IV-Ext-SHD v2 val predictions ONLY (zero retraining, zero test access).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.what_mechanisms.common import (  # noqa: E402
    CONCEPT_ORDER,
    REPORTS_ROOT,
    RUNS_ROOT,
    SHORT_LABELS,
    assert_test_seal,
    logit_clip,
)
from scripts.what_mechanisms.analyze_voltage_and_overlap import (  # noqa: E402
    _batch_weighted_auc_T,
    _fast_auc,
    _load_mimic_predictions,
)
from shd.protocol.metrics_and_bootstrap import summarize_ci  # noqa: E402

TARGET_BUDGETS = (300, 1000, 3000, 30161)
BUDGET_LABELS = {300: "n = 300", 1000: "n = 1k", 3000: "n = 3k", 30161: "full (30k)"}
N_BOOT = 2000
MIN_POS_EACH_STRATUM = 30

# Exact Fig. 3 row order (structural vs function / haemodynamic)
STRUCTURAL_LABELS = ("LVWT", "AS", "AR", "PR")
FUNC_HEMO_LABELS = ("LVEF", "TR", "MR", "TRV", "RV", "SHD", "EFF")
FIG3_LABEL_ORDER = STRUCTURAL_LABELS + FUNC_HEMO_LABELS
LABEL_TO_GROUP = {
    **{lab: "structural" for lab in STRUCTURAL_LABELS},
    **{lab: "function_haemodynamic" for lab in FUNC_HEMO_LABELS},
}
SHORT_LABEL_INDEX = {lab: idx for idx, lab in enumerate(SHORT_LABELS)}

CONCEPT_SHORT = {
    "voltage_hypertrophy": "Voltage",
    "rhythm_af_flutter": "Rhythm",
    "pacing": "Pacing",
    "conduction_bbb_fasc": "Conduction",
    "infarct_stt": "Infarct ST-T",
    "pericarditis_ste": "Pericard. STE",
    "age_sex": "Age / sex",
}
CONCEPT_PLOT_LINES = {
    "voltage_hypertrophy": "Voltage",
    "rhythm_af_flutter": "Rhythm",
    "pacing": "Pacing",
    "conduction_bbb_fasc": "Conduc-\ntion",
    "infarct_stt": "Infarct\nST-T",
    "pericarditis_ste": "Pericard.\nSTE",
    "age_sex": "Age /\nsex",
}

# Pre-specified focal pairs (fixed a priori before inspecting results):
# expected_sign = -1 where S is hypothesized better inside stratum (Iw < 0 -> -Iw > 0)
# expected_sign = +1 where G is hypothesized better inside stratum (Iw > 0)
PRESPEC_FOCAL: dict[tuple[str, str], dict[str, Any]] = {
    ("voltage_hypertrophy", "LVWT"): {"expected_sign": -1, "box_style": "solid", "category": "voltage"},
    ("voltage_hypertrophy", "AS"): {"expected_sign": -1, "box_style": "dashed", "category": "voltage"},
    ("rhythm_af_flutter", "TR"): {"expected_sign": +1, "box_style": "solid", "category": "rhythm"},
    ("rhythm_af_flutter", "MR"): {"expected_sign": +1, "box_style": "solid", "category": "rhythm"},
    ("rhythm_af_flutter", "TRV"): {"expected_sign": +1, "box_style": "dashed", "category": "rhythm"},
    ("pericarditis_ste", "EFF"): {"expected_sign": +1, "box_style": "dashed", "category": "pericarditis"},
}

_G_STATE: dict[str, Any] = {}


def _batch_weighted_auc_chunked(y: np.ndarray, score: np.ndarray, W_T: np.ndarray, chunk_size: int = 128) -> np.ndarray:
    """L3-cache-friendly chunked exact tie-aware weighted AUROC across B bootstrap columns."""
    n_boot = W_T.shape[1]
    out = np.empty(n_boot, dtype=np.float64)
    order = np.argsort(score, kind="mergesort")
    so = score[order]
    yo = y[order].astype(np.float64)
    diff = np.empty(len(so), dtype=bool)
    diff[0] = True
    diff[1:] = so[1:] != so[:-1]
    has_ties = not bool(np.all(diff))
    starts = np.flatnonzero(diff) if has_ties else None
    inv_yo = 1.0 - yo

    for b0 in range(0, n_boot, chunk_size):
        b1 = min(n_boot, b0 + chunk_size)
        Wo = np.ascontiguousarray(W_T[order, b0:b1])
        pos_w = Wo * yo[:, None]
        neg_w = Wo * inv_yo[:, None]
        if has_ties:
            pos_g = np.add.reduceat(pos_w, starts, axis=0)
            neg_g = np.add.reduceat(neg_w, starts, axis=0)
        else:
            pos_g, neg_g = pos_w, neg_w
        neg_cum = np.cumsum(neg_g, axis=0)
        neg_before = neg_cum - neg_g
        concordant = np.sum(pos_g * (neg_before + 0.5 * neg_g), axis=0)
        denom = pos_g.sum(axis=0) * neg_g.sum(axis=0)
        out[b0:b1] = np.where(denom > 0, concordant / np.maximum(denom, 1e-30), np.nan)
    return out


def _fmt_display_x100(val_x100: float, sig: bool) -> str:
    txt = f"{val_x100:+.1f}"
    if txt == "-0.0":
        txt = "+0.0"
    return f"{txt}*" if sig else txt


def _worker_concept(task: tuple[int, str]) -> tuple[int, str, list[dict[str, Any]], dict[str, dict[str, Any]]]:
    n, concept = task
    val_y = _G_STATE["val_y"]
    n_val = len(val_y)
    pc_T = _G_STATE["pc_T"]
    n_boot = pc_T.shape[1]
    sc = _G_STATE["sc_map"][n]
    flips = _G_STATE["flip_map"][n]  # (nd, B) in {-1, +1}
    s_logits = _G_STATE["s_logits"][n]
    s2_logits = _G_STATE["s2_logits"][n]
    g_logits = _G_STATE["g_logits"][n]
    nd = len(s_logits)

    X = _G_STATE["strata_arrays"][concept]
    m1 = X == 1
    m0 = X == 0
    idx1 = np.flatnonzero(m1)
    idx0 = np.flatnonzero(m0)
    n_in = int(len(idx1))
    n_out = int(len(idx0))
    W1_T = np.ascontiguousarray(pc_T[idx1, :])
    W0_T = np.ascontiguousarray(pc_T[idx0, :])
    w_sc = sc.T.astype(np.float64)  # (nd, B)
    w_sum = np.sum(w_sc, axis=0)    # (B,)

    rows: list[dict[str, Any]] = []
    boot_store: dict[str, dict[str, Any]] = {}

    for lab in FIG3_LABEL_ORDER:
        j = SHORT_LABEL_INDEX[lab]
        yj = val_y[:, j].astype(np.int8)
        y1 = yj[idx1]
        y0 = yj[idx0]
        pos_in = int(y1.sum())
        neg_in = int(n_in - pos_in)
        pos_out = int(y0.sum())
        neg_out = int(n_out - pos_out)
        evaluable = (pos_in >= MIN_POS_EACH_STRATUM) and (pos_out >= MIN_POS_EACH_STRATUM)

        foc = PRESPEC_FOCAL.get((concept, lab))
        base_row: dict[str, Any] = {
            "protocol": "strict",
            "n_patients": n,
            "budget_label": BUDGET_LABELS[n],
            "n_draws": nd,
            "label_group": LABEL_TO_GROUP[lab],
            "label": lab,
            "concept": concept,
            "concept_short": CONCEPT_SHORT[concept],
            "is_focal_prespec": foc is not None,
            "focal_box_style": foc["box_style"] if foc else "none",
            "focal_expected_sign": int(foc["expected_sign"]) if foc else 0,
            "val_n": n_val,
            "n_in": n_in,
            "n_out": n_out,
            "pos_in": pos_in,
            "neg_in": neg_in,
            "pos_out": pos_out,
            "neg_out": neg_out,
            "evaluable_pos_ge30": evaluable,
            "status": "evaluable" if evaluable else "n/a",
        }

        if not evaluable:
            na_fields = (
                "auc_g_in", "auc_s_in", "auc_sprime_in",
                "auc_g_out", "auc_s_out", "auc_sprime_out",
                "dw1_g_minus_s", "dw0_g_minus_s",
                "iw", "iw_ci95_lo", "iw_ci95_hi",
                "iw_x100", "iw_x100_ci95_lo", "iw_x100_ci95_hi",
                "iw_sig95", "iw_display_x100",
                "dw1_sprime_minus_s", "dw0_sprime_minus_s",
                "iw_sprime", "iw_sprime_ci95_lo", "iw_sprime_ci95_hi",
                "iw_sprime_x100", "iw_sprime_x100_ci95_lo", "iw_sprime_x100_ci95_hi",
                "iw_sprime_sig95",
                "fake_g_iw_maxabs",
            )
            for f in na_fields:
                base_row[f] = "n/a"
            rows.append(base_row)
            continue

        auc_g_in_d, auc_s_in_d, auc_sp_in_d = [], [], []
        auc_g_out_d, auc_s_out_d, auc_sp_out_d = [], [], []
        dw1_g_d, dw0_g_d, iw_g_d = [], [], []
        dw1_sp_d, dw0_sp_d, iw_sp_d = [], [], []
        fake_iw_max = 0.0

        iw_g_m = np.empty((nd, n_boot), dtype=np.float64)
        iw_sp_m = np.empty((nd, n_boot), dtype=np.float64)

        for d in range(nd):
            s = s_logits[d][:, j]
            sp = s2_logits[d][:, j]
            g = g_logits[d][:, j]

            a1g, a1s, a1sp = _fast_auc(y1, g[idx1]), _fast_auc(y1, s[idx1]), _fast_auc(y1, sp[idx1])
            a0g, a0s, a0sp = _fast_auc(y0, g[idx0]), _fast_auc(y0, s[idx0]), _fast_auc(y0, sp[idx0])

            auc_g_in_d.append(a1g)
            auc_s_in_d.append(a1s)
            auc_sp_in_d.append(a1sp)
            auc_g_out_d.append(a0g)
            auc_s_out_d.append(a0s)
            auc_sp_out_d.append(a0sp)

            dw1_g_d.append(a1g - a1s)
            dw0_g_d.append(a0g - a0s)
            iw_g_d.append((a1g - a1s) - (a0g - a0s))

            dw1_sp_d.append(a1sp - a1s)
            dw0_sp_d.append(a0sp - a0s)
            iw_sp_d.append((a1sp - a1s) - (a0sp - a0s))

            # Shift-only fake-G invariant check
            Z = np.column_stack([np.ones(n_val), s, X.astype(np.float64)])
            beta = np.linalg.lstsq(Z, g, rcond=None)[0]
            if beta[1] <= 0:
                beta[1] = 1.0
            g_fake = Z @ beta
            f_dw1 = _fast_auc(y1, g_fake[idx1]) - a1s
            f_dw0 = _fast_auc(y0, g_fake[idx0]) - a0s
            fake_iw_max = max(fake_iw_max, abs(f_dw1 - f_dw0))

            # Vectorized chunked bootstrap AUROCs on shared (W1_T, W0_T)
            b1s = _batch_weighted_auc_chunked(y1, s[idx1], W1_T)
            b0s = _batch_weighted_auc_chunked(y0, s[idx0], W0_T)
            b1g = _batch_weighted_auc_chunked(y1, g[idx1], W1_T)
            b0g = _batch_weighted_auc_chunked(y0, g[idx0], W0_T)
            b1sp = _batch_weighted_auc_chunked(y1, sp[idx1], W1_T)
            b0sp = _batch_weighted_auc_chunked(y0, sp[idx0], W0_T)

            iw_g_m[d] = (b1g - b1s) - (b0g - b0s)
            iw_sp_m[d] = (b1sp - b1s) - (b0sp - b0s)

        assert fake_iw_max < 1e-9, f"fake-G check FAILED on n={n}, {concept}, {lab}: {fake_iw_max}"

        iw_g_boot = np.sum(np.where(w_sc > 0, iw_g_m * w_sc, 0.0), axis=0) / w_sum
        iw_sp_boot = np.sum(np.where(w_sc > 0, iw_sp_m * w_sc, 0.0), axis=0) / w_sum
        iw_sp_sym_boot = np.sum(np.where(w_sc > 0, (iw_sp_m * flips) * w_sc, 0.0), axis=0) / w_sum

        ci_g = summarize_ci(iw_g_boot)
        ci_sp = summarize_ci(iw_sp_boot)
        assert ci_g["valid_draws"] == n_boot and ci_sp["valid_draws"] == n_boot

        pt_iw = float(np.mean(iw_g_d))
        pt_iw_sp = float(np.mean(iw_sp_d))
        sig_g = bool((ci_g["ci95_low"] > 0.0) or (ci_g["ci95_high"] < 0.0))
        sig_sp = bool((ci_sp["ci95_low"] > 0.0) or (ci_sp["ci95_high"] < 0.0))

        base_row.update({
            "auc_g_in": float(np.mean(auc_g_in_d)),
            "auc_s_in": float(np.mean(auc_s_in_d)),
            "auc_sprime_in": float(np.mean(auc_sp_in_d)),
            "auc_g_out": float(np.mean(auc_g_out_d)),
            "auc_s_out": float(np.mean(auc_s_out_d)),
            "auc_sprime_out": float(np.mean(auc_sp_out_d)),
            "dw1_g_minus_s": float(np.mean(dw1_g_d)),
            "dw0_g_minus_s": float(np.mean(dw0_g_d)),
            "iw": pt_iw,
            "iw_ci95_lo": float(ci_g["ci95_low"]),
            "iw_ci95_hi": float(ci_g["ci95_high"]),
            "iw_x100": pt_iw * 100.0,
            "iw_x100_ci95_lo": float(ci_g["ci95_low"]) * 100.0,
            "iw_x100_ci95_hi": float(ci_g["ci95_high"]) * 100.0,
            "iw_sig95": sig_g,
            "iw_display_x100": _fmt_display_x100(pt_iw * 100.0, sig_g),
            "dw1_sprime_minus_s": float(np.mean(dw1_sp_d)),
            "dw0_sprime_minus_s": float(np.mean(dw0_sp_d)),
            "iw_sprime": pt_iw_sp,
            "iw_sprime_ci95_lo": float(ci_sp["ci95_low"]),
            "iw_sprime_ci95_hi": float(ci_sp["ci95_high"]),
            "iw_sprime_x100": pt_iw_sp * 100.0,
            "iw_sprime_x100_ci95_lo": float(ci_sp["ci95_low"]) * 100.0,
            "iw_sprime_x100_ci95_hi": float(ci_sp["ci95_high"]) * 100.0,
            "iw_sprime_sig95": sig_sp,
            "fake_g_iw_maxabs": fake_iw_max,
        })
        rows.append(base_row)
        boot_store[lab] = {
            "iw_g_pt": pt_iw,
            "iw_sp_pt": pt_iw_sp,
            "iw_g_boot": iw_g_boot,
            "iw_sp_boot": iw_sp_boot,
            "iw_sp_sym_boot": iw_sp_sym_boot,
        }

    return n, concept, rows, boot_store


def render_preview_figure(
    df_cells: pd.DataFrame,
    df_block_sum: pd.DataFrame,
    df_block_boot: pd.DataFrame,
    out_pdf: Path,
    out_png: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Rectangle

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.edgecolor": "#4B5563",
        "axes.linewidth": 0.7,
    })

    fig = plt.figure(figsize=(21.2, 5.6), dpi=300)
    gs = fig.add_gridspec(1, 5, width_ratios=[1.12, 1.06, 1.06, 1.06, 0.98], wspace=0.22, left=0.045, right=0.985, top=0.79, bottom=0.14)
    ax_list = [fig.add_subplot(gs[0, i]) for i in range(4)]
    ax_c = fig.add_subplot(gs[0, 4])

    fig.suptitle(
        "Fig. 3 Top Section (Measured, 4 Budgets): Label × Concept Interaction Iw and Block Test vs S′-as-G Null",
        fontsize=12.2, fontweight="bold", x=0.045, y=0.965, ha="left", color="#111827",
    )
    fig.text(
        0.045, 0.912,
        "MIMIC-IV-Ext-SHD v2 val (n = 7,603), strict protocol (zero val early stopping), exploratory, test strictly sealed.  "
        "Cells with pos_in < 30 or pos_out < 30 masked n/a (27/77); * 95% bootstrap CI excludes 0 (B = 2,000).",
        fontsize=8.2, color="#4B5563", ha="left",
    )

    # Row coordinates with gap between structural (rows 0..3) and function/haemo (rows 4..10)
    gap = 0.35
    row_y = [float(r) if r < 4 else float(r) + gap for r in range(len(FIG3_LABEL_ORDER))]
    y_max = row_y[-1] + 0.5
    norm = TwoSlopeNorm(vmin=-4.0, vcenter=0.0, vmax=4.0)
    cmap = plt.get_cmap("RdBu_r")

    panel_specs = [
        (ax_list[0], 300, "A   n = 300"),
        (ax_list[1], 1000, "B   n = 1k"),
        (ax_list[2], 3000, "C   n = 3k"),
        (ax_list[3], 30161, "D   full (30k)"),
    ]
    for ax, n_pat, panel_title in panel_specs:
        sub = df_cells[df_cells["n_patients"] == n_pat]
        lookup = {(r["concept"], r["label"]): r for _, r in sub.iterrows()}

        ax.set_xlim(-0.5, len(CONCEPT_ORDER) - 0.5)
        ax.set_ylim(y_max, -0.5)
        ax.set_xticks(range(len(CONCEPT_ORDER)))
        ax.set_xticklabels([CONCEPT_PLOT_LINES[c] for c in CONCEPT_ORDER], fontsize=7.2, color="#1F2937")
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", length=0, pad=4)
        ax.set_yticks(row_y)
        ax.set_yticklabels(FIG3_LABEL_ORDER, fontsize=7.8, color="#1F2937")
        ax.tick_params(axis="y", length=0, pad=4)
        for sp in ax.spines.values():
            sp.set_visible(False)

        ax.set_title(panel_title, loc="left", fontsize=10.2, fontweight="bold", pad=26, color="#111827")

        # Draw cells
        for r_idx, lab in enumerate(FIG3_LABEL_ORDER):
            yc = row_y[r_idx]
            for c_idx, concept in enumerate(CONCEPT_ORDER):
                rec = lookup[(concept, lab)]
                is_ev = bool(rec["evaluable_pos_ge30"])
                if is_ev:
                    val = float(rec["iw_x100"])
                    fc = cmap(norm(np.clip(val, -4.0, 4.0)))
                    txt = str(rec["iw_display_x100"])
                    tcol = "#FFFFFF" if abs(val) >= 2.7 else "#111827"
                    fw = "bold" if "*" in txt else "normal"
                else:
                    fc = "#E5E7EB"
                    txt = "n/a"
                    tcol = "#6B7280"
                    fw = "normal"

                rect = Rectangle((c_idx - 0.5, yc - 0.5), 1.0, 1.0, facecolor=fc, edgecolor="#FFFFFF", linewidth=0.9)
                ax.add_patch(rect)
                ax.text(c_idx, yc, txt, ha="center", va="center", fontsize=6.9, color=tcol, fontweight=fw)

                # Pre-specified focal outlines on top
                bstyle = str(rec["focal_box_style"])
                if bstyle in ("solid", "dashed"):
                    ls = "-" if bstyle == "solid" else "--"
                    lw = 1.45 if bstyle == "solid" else 1.15
                    box = Rectangle(
                        (c_idx - 0.485, yc - 0.485), 0.97, 0.97,
                        fill=False, edgecolor="#111827", linewidth=lw, linestyle=ls, zorder=4,
                    )
                    ax.add_patch(box)

        # Horizontal divider between structural and function/haemo
        ax.axhline(3.5 + gap / 2.0, color="#CBD5E1", linewidth=0.9)
        if ax is ax_list[0]:
            ax.text(-1.28, 1.5, "structural", rotation=90, ha="center", va="center", fontsize=7.8, color="#4B5563")
            ax.text(-1.28, 7.0 + gap, "function / haemodynamic", rotation=90, ha="center", va="center", fontsize=7.8, color="#4B5563")

    # Shared colorbar centered below Panels A–D
    cbar_ax = fig.add_axes([0.30, 0.055, 0.22, 0.024])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal", ticks=[-4, -2, 0, 2, 4])
    cb.ax.set_xticklabels(["−4\n(S better)", "−2", "0", "+2", "+4\n(G better)"], fontsize=7.3)
    cb.outline.set_linewidth(0.5)
    cb.set_label("Iw × 100  (AUROC percentage points)", fontsize=7.6, labelpad=2)

    # Panel E: 4-budget block contrast trajectory vs S'-as-G null 95% band
    dir_rows = df_block_sum[df_block_sum["contrast_type"] == "direction_aligned"].set_index("n_patients")
    raw_rows = df_block_sum[df_block_sum["contrast_type"] == "raw_signed"].set_index("n_patients")
    xs = np.arange(len(TARGET_BUDGETS))
    g_dir = np.array([float(dir_rows.loc[n, "g_block_point_x100"]) for n in TARGET_BUDGETS])
    g_lo = np.array([float(dir_rows.loc[n, "g_block_ci95_lo_x100"]) for n in TARGET_BUDGETS])
    g_hi = np.array([float(dir_rows.loc[n, "g_block_ci95_hi_x100"]) for n in TARGET_BUDGETS])
    g_raw = np.array([float(raw_rows.loc[n, "g_block_point_x100"]) for n in TARGET_BUDGETS])
    null_lo = np.array([float(dir_rows.loc[n, "sprime_sym_null_q025_x100"]) for n in TARGET_BUDGETS])
    null_hi = np.array([float(dir_rows.loc[n, "sprime_sym_null_q975_x100"]) for n in TARGET_BUDGETS])

    ax_c.fill_between(xs, null_lo, null_hi, color="#D1D5DB", alpha=0.65, label="S′↔S 95% null band")
    ax_c.axhline(0.0, color="#9CA3AF", lw=0.8, ls="--")
    ax_c.errorbar(xs, g_dir, yerr=[g_dir - g_lo, g_hi - g_dir], color="#EA580C", lw=2.0, marker="o", ms=5.0, capsize=3, label="dir-aligned (95% CI)")
    ax_c.plot(xs, g_raw, color="#D97706", lw=1.3, ls="--", marker="s", ms=4.0, label="raw signed Iw")
    ax_c.set_xticks(xs)
    ax_c.set_xticklabels(["300", "1k", "3k", "30k"], fontsize=7.8)
    ax_c.set_xlabel("labelled patients (n)", fontsize=8.0)
    ax_c.set_ylabel("Block contrast × 100", fontsize=8.0)
    ax_c.set_title("E   Block contrast across n", loc="left", fontsize=10.2, fontweight="bold", pad=26, color="#111827")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#E5E7EB", fontsize=6.7)

    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.monotonic()
    assert_test_seal()
    REPORTS_ROOT.mkdir(parents=True, exist_ok=True)

    val_y, strict_preds = _load_mimic_predictions("strict")
    assert val_y.shape == (7603, 11)

    st_all = pd.read_parquet(RUNS_ROOT / "mimic_strata_7concepts.parquet")
    strata_val = st_all[st_all["split"] == "val"].reset_index(drop=True)
    assert len(strata_val) == len(val_y)

    # Shared patient bootstrap matrix (B = 2,000) across ALL cells and block contrasts
    n_val = len(val_y)
    rng_pat = np.random.default_rng(2026)
    pc = np.empty((N_BOOT, n_val), dtype=np.float64)
    for b in range(N_BOOT):
        pc[b] = np.bincount(rng_pat.integers(n_val, size=n_val), minlength=n_val)
    pc_T = np.ascontiguousarray(pc.T)

    sc_map, flip_map, s_logits, s2_logits, g_logits = {}, {}, {}, {}, {}
    tasks: list[tuple[int, str]] = []
    for n in TARGET_BUDGETS:
        nd = len(strict_preds[n]["S"])
        assert nd in (3, 5), f"Unexpected draw count nd={nd} for n={n}"
        rng_sc = np.random.default_rng(3026 + n)
        sc = np.empty((N_BOOT, nd), dtype=np.int64)
        for b in range(N_BOOT):
            sc[b] = np.bincount(rng_sc.integers(nd, size=nd), minlength=nd)
        sc_map[n] = sc

        rng_fl = np.random.default_rng(4026 + n)
        flip_map[n] = rng_fl.choice([-1.0, 1.0], size=(nd, N_BOOT))

        s_logits[n] = [logit_clip(p) for p in strict_preds[n]["S"]]
        s2_logits[n] = [logit_clip(p) for p in strict_preds[n]["S2"]]
        g_logits[n] = [logit_clip(p) for p in strict_preds[n]["G_echo"]]

        for c in CONCEPT_ORDER:
            tasks.append((n, c))

    strata_arrays = {c: strata_val[f"indep_{c}"].to_numpy(dtype=np.int8) for c in CONCEPT_ORDER}

    _G_STATE.clear()
    _G_STATE.update({
        "val_y": val_y,
        "pc_T": pc_T,
        "sc_map": sc_map,
        "flip_map": flip_map,
        "s_logits": s_logits,
        "s2_logits": s2_logits,
        "g_logits": g_logits,
        "strata_arrays": strata_arrays,
    })

    ctx = mp.get_context("fork")
    cell_rows_by_key: dict[tuple[int, str], list[dict[str, Any]]] = {}
    boot_by_n: dict[int, dict[tuple[str, str], dict[str, Any]]] = {n: {} for n in TARGET_BUDGETS}

    with ctx.Pool(processes=min(14, len(tasks))) as pool:
        for n, concept, rows, bstore in pool.map(_worker_concept, tasks):
            cell_rows_by_key[(n, concept)] = rows
            for lab, bdict in bstore.items():
                boot_by_n[n][(concept, lab)] = bdict
    _G_STATE.clear()

    # Assemble cell rows in exact Fig. 3 budget -> label -> concept order
    ordered_rows: list[dict[str, Any]] = []
    for n in TARGET_BUDGETS:
        by_pair: dict[tuple[str, str], dict[str, Any]] = {}
        for c in CONCEPT_ORDER:
            for r in cell_rows_by_key[(n, c)]:
                by_pair[(r["concept"], r["label"])] = r
        for lab in FIG3_LABEL_ORDER:
            for c in CONCEPT_ORDER:
                ordered_rows.append(by_pair[(c, lab)])

    df_cells = pd.DataFrame(ordered_rows)
    assert len(df_cells) == len(TARGET_BUDGETS) * 11 * 7

    # Exact parity verification against existing panel_d_concept_strata_detail.csv
    ref_df = pd.read_csv(REPORTS_ROOT / "panel_d_concept_strata_detail.csv")
    ref_sub = ref_df[(ref_df["cohort_mode"] == "MIMIC_strict_indep") & (ref_df["n_patients"].isin(TARGET_BUDGETS))]
    ref_map = {(int(r["n_patients"]), r["concept"], r["label"]): float(r["iw_point"]) for _, r in ref_sub.iterrows()}
    max_parity_err = 0.0
    n_checked = 0
    for _, r in df_cells[df_cells["evaluable_pos_ge30"]].iterrows():
        key = (int(r["n_patients"]), str(r["concept"]), str(r["label"]))
        err = abs(float(r["iw"]) - ref_map[key])
        max_parity_err = max(max_parity_err, err)
        n_checked += 1
    assert n_checked == len(TARGET_BUDGETS) * 50 and max_parity_err < 1e-12, f"Parity check failed: n={n_checked}, max_err={max_parity_err}"
    print(f"[Step7] Parity vs panel_d_concept_strata_detail.csv verified across {n_checked} evaluable cells: max_err={max_parity_err:.2e}", flush=True)

    # Verify exact n/a counts
    for n in TARGET_BUDGETS:
        sub_n = df_cells[df_cells["n_patients"] == n]
        n_ev = int(sub_n["evaluable_pos_ge30"].sum())
        n_na = int((~sub_n["evaluable_pos_ge30"]).sum())
        assert n_ev == 50 and n_na == 27, f"Unexpected evaluable/na counts at n={n}: {n_ev}/{n_na}"
        assert (sub_n.loc[~sub_n["evaluable_pos_ge30"], "iw"] == "n/a").all()
    print("[Step7] Verified 50 evaluable + 27 n/a cells per budget (pos_in >= 30 & pos_out >= 30).", flush=True)

    # Compute Block Contrasts on the EXACT same 2,000 bootstrap resamples
    block_sum_rows: list[dict[str, Any]] = []
    block_boot_rows: list[pd.DataFrame] = []

    for n in TARGET_BUDGETS:
        ev_keys = list(boot_by_n[n].keys())
        foc_keys = [k for k in ev_keys if k in PRESPEC_FOCAL]
        unf_keys = [k for k in ev_keys if k not in PRESPEC_FOCAL]
        assert len(foc_keys) == 5 and len(unf_keys) == 45

        f_signs = np.array([float(PRESPEC_FOCAL[k]["expected_sign"]) for k in foc_keys], dtype=np.float64)
        f_signs_col = f_signs[:, None]

        pt_g_foc = np.array([boot_by_n[n][k]["iw_g_pt"] for k in foc_keys], dtype=np.float64)
        pt_g_unf = np.array([boot_by_n[n][k]["iw_g_pt"] for k in unf_keys], dtype=np.float64)
        pt_sp_foc = np.array([boot_by_n[n][k]["iw_sp_pt"] for k in foc_keys], dtype=np.float64)
        pt_sp_unf = np.array([boot_by_n[n][k]["iw_sp_pt"] for k in unf_keys], dtype=np.float64)

        G_foc = np.stack([boot_by_n[n][k]["iw_g_boot"] for k in foc_keys], axis=0)
        G_unf = np.stack([boot_by_n[n][k]["iw_g_boot"] for k in unf_keys], axis=0)
        SP_foc = np.stack([boot_by_n[n][k]["iw_sp_boot"] for k in foc_keys], axis=0)
        SP_unf = np.stack([boot_by_n[n][k]["iw_sp_boot"] for k in unf_keys], axis=0)
        SYM_foc = np.stack([boot_by_n[n][k]["iw_sp_sym_boot"] for k in foc_keys], axis=0)
        SYM_unf = np.stack([boot_by_n[n][k]["iw_sp_sym_boot"] for k in unf_keys], axis=0)

        specs = [
            (
                "direction_aligned",
                "mean(expected_sign * Iw_linked) - mean(Iw_unlinked)",
                float(np.mean(pt_g_foc * f_signs)),
                float(np.mean(pt_g_unf)),
                float(np.mean(pt_g_foc * f_signs) - np.mean(pt_g_unf)),
                np.mean(G_foc * f_signs_col, axis=0) - np.mean(G_unf, axis=0),
                float(np.mean(pt_sp_foc * f_signs) - np.mean(pt_sp_unf)),
                np.mean(SP_foc * f_signs_col, axis=0) - np.mean(SP_unf, axis=0),
                np.mean(SYM_foc * f_signs_col, axis=0) - np.mean(SYM_unf, axis=0),
            ),
            (
                "raw_signed",
                "mean(Iw_linked) - mean(Iw_unlinked)",
                float(np.mean(pt_g_foc)),
                float(np.mean(pt_g_unf)),
                float(np.mean(pt_g_foc) - np.mean(pt_g_unf)),
                np.mean(G_foc, axis=0) - np.mean(G_unf, axis=0),
                float(np.mean(pt_sp_foc) - np.mean(pt_sp_unf)),
                np.mean(SP_foc, axis=0) - np.mean(SP_unf, axis=0),
                np.mean(SYM_foc, axis=0) - np.mean(SYM_unf, axis=0),
            ),
            (
                "direction_aligned_linked_only",
                "mean(expected_sign * Iw_linked)",
                float(np.mean(pt_g_foc * f_signs)),
                0.0,
                float(np.mean(pt_g_foc * f_signs)),
                np.mean(G_foc * f_signs_col, axis=0),
                float(np.mean(pt_sp_foc * f_signs)),
                np.mean(SP_foc * f_signs_col, axis=0),
                np.mean(SYM_foc * f_signs_col, axis=0),
            ),
            (
                "abs_magnitude",
                "mean(|Iw_linked|) - mean(|Iw_unlinked|)",
                float(np.mean(np.abs(pt_g_foc))),
                float(np.mean(np.abs(pt_g_unf))),
                float(np.mean(np.abs(pt_g_foc)) - np.mean(np.abs(pt_g_unf))),
                np.mean(np.abs(G_foc), axis=0) - np.mean(np.abs(G_unf), axis=0),
                float(np.mean(np.abs(pt_sp_foc)) - np.mean(np.abs(pt_sp_unf))),
                np.mean(np.abs(SP_foc), axis=0) - np.mean(np.abs(SP_unf), axis=0),
                np.mean(np.abs(SYM_foc), axis=0) - np.mean(np.abs(SYM_unf), axis=0),
            ),
        ]

        boot_cols: dict[str, Any] = {
            "n_patients": np.full(N_BOOT, n, dtype=np.int64),
            "budget_label": [BUDGET_LABELS[n]] * N_BOOT,
            "boot_idx": np.arange(N_BOOT, dtype=np.int64),
        }

        for cname, formula, g_lk, g_un, g_pt, g_bt, sp_pt, sp_bt, sym_bt in specs:
            cg = summarize_ci(g_bt)
            csp = summarize_ci(sp_bt)
            cdiff = summarize_ci(g_bt - sp_bt)
            csym = summarize_ci(sym_bt)
            assert cg["valid_draws"] == N_BOOT and csp["valid_draws"] == N_BOOT and csym["valid_draws"] == N_BOOT

            p_two_sym = float((np.sum(np.abs(sym_bt) >= abs(g_pt)) + 1.0) / (N_BOOT + 1.0))
            p_one_sym = float((np.sum(sym_bt >= g_pt) + 1.0) / (N_BOOT + 1.0))
            p_two_dir = float((np.sum(np.abs(sp_bt) >= abs(g_pt)) + 1.0) / (N_BOOT + 1.0))

            block_sum_rows.append({
                "protocol": "strict",
                "n_patients": n,
                "budget_label": BUDGET_LABELS[n],
                "contrast_type": cname,
                "formula": formula,
                "n_linked_prespec": len(PRESPEC_FOCAL),
                "n_linked_evaluable": len(foc_keys),
                "linked_evaluable_pairs": ";".join(f"{c}->{l}" for c, l in foc_keys),
                "linked_na_pairs": ";".join(f"{c}->{l}" for c, l in PRESPEC_FOCAL if (c, l) not in foc_keys),
                "n_unlinked_evaluable": len(unf_keys),
                "n_boot": N_BOOT,
                "g_linked_mean": g_lk,
                "g_unlinked_mean": g_un,
                "g_block_point": g_pt,
                "g_block_ci95_lo": float(cg["ci95_low"]),
                "g_block_ci95_hi": float(cg["ci95_high"]),
                "g_block_point_x100": g_pt * 100.0,
                "g_block_ci95_lo_x100": float(cg["ci95_low"]) * 100.0,
                "g_block_ci95_hi_x100": float(cg["ci95_high"]) * 100.0,
                "sprime_direct_point": sp_pt,
                "sprime_direct_ci95_lo": float(csp["ci95_low"]),
                "sprime_direct_ci95_hi": float(csp["ci95_high"]),
                "sprime_direct_point_x100": sp_pt * 100.0,
                "sprime_direct_ci95_lo_x100": float(csp["ci95_low"]) * 100.0,
                "sprime_direct_ci95_hi_x100": float(csp["ci95_high"]) * 100.0,
                "g_minus_sprime_direct_point": g_pt - sp_pt,
                "g_minus_sprime_direct_ci95_lo": float(cdiff["ci95_low"]),
                "g_minus_sprime_direct_ci95_hi": float(cdiff["ci95_high"]),
                "g_minus_sprime_direct_point_x100": (g_pt - sp_pt) * 100.0,
                "sprime_sym_null_mean": float(np.mean(sym_bt)),
                "sprime_sym_null_sd": float(np.std(sym_bt, ddof=1)),
                "sprime_sym_null_q025": float(csym["ci95_low"]),
                "sprime_sym_null_q975": float(csym["ci95_high"]),
                "sprime_sym_null_q025_x100": float(csym["ci95_low"]) * 100.0,
                "sprime_sym_null_q975_x100": float(csym["ci95_high"]) * 100.0,
                "p_emp_vs_sym_null_twosided": p_two_sym,
                "p_emp_vs_sym_null_onesided": p_one_sym,
                "p_emp_vs_direct_twosided": p_two_dir,
            })

            if cname in ("direction_aligned", "raw_signed", "abs_magnitude"):
                tag = {"direction_aligned": "dir_aligned", "raw_signed": "raw_signed", "abs_magnitude": "abs_mag"}[cname]
                boot_cols[f"g_{tag}"] = g_bt
                boot_cols[f"g_{tag}_x100"] = g_bt * 100.0
                boot_cols[f"sprime_direct_{tag}"] = sp_bt
                boot_cols[f"sprime_direct_{tag}_x100"] = sp_bt * 100.0
                boot_cols[f"sprime_sym_null_{tag}"] = sym_bt
                boot_cols[f"sprime_sym_null_{tag}_x100"] = sym_bt * 100.0

        block_boot_rows.append(pd.DataFrame(boot_cols))

    df_block_sum = pd.DataFrame(block_sum_rows)
    df_block_boot = pd.concat(block_boot_rows, ignore_index=True)

    # Save standalone CSVs
    out_cells = REPORTS_ROOT / "fig3_abc_11x7_iw_cells.csv"
    out_block_sum = REPORTS_ROOT / "fig3_c_block_contrast_summary.csv"
    out_block_boot = REPORTS_ROOT / "fig3_c_block_bootstrap_2000draws.csv"
    out_unified = REPORTS_ROOT / "fig3_abc_unified_cells_and_block.csv"

    df_cells.to_csv(out_cells, index=False)
    df_block_sum.to_csv(out_block_sum, index=False)
    df_block_boot.to_csv(out_block_boot, index=False)

    # Also write a unified single CSV combining the 154 cell rows + 8 block-contrast summary rows
    uni_cells = df_cells.copy()
    uni_cells.insert(0, "row_type", "cell")
    uni_blocks = []
    for _, br in df_block_sum.iterrows():
        uni_blocks.append({
            "row_type": f"block_contrast__{br['contrast_type']}",
            "protocol": br["protocol"],
            "n_patients": br["n_patients"],
            "budget_label": br["budget_label"],
            "n_draws": len(strict_preds[int(br["n_patients"])]["S"]),
            "label_group": "block_summary",
            "label": f"BLOCK_{br['contrast_type']}",
            "concept": "linked_minus_unlinked",
            "concept_short": br["formula"],
            "is_focal_prespec": True,
            "focal_box_style": "summary",
            "focal_expected_sign": 1,
            "val_n": n_val,
            "n_in": br["n_linked_evaluable"],
            "n_out": br["n_unlinked_evaluable"],
            "pos_in": br["n_linked_evaluable"],
            "neg_in": br["n_linked_prespec"] - br["n_linked_evaluable"],
            "pos_out": br["n_unlinked_evaluable"],
            "neg_out": 0,
            "evaluable_pos_ge30": True,
            "status": "evaluable",
            "auc_g_in": "n/a", "auc_s_in": "n/a", "auc_sprime_in": "n/a",
            "auc_g_out": "n/a", "auc_s_out": "n/a", "auc_sprime_out": "n/a",
            "dw1_g_minus_s": br["g_linked_mean"],
            "dw0_g_minus_s": br["g_unlinked_mean"],
            "iw": br["g_block_point"],
            "iw_ci95_lo": br["g_block_ci95_lo"],
            "iw_ci95_hi": br["g_block_ci95_hi"],
            "iw_x100": br["g_block_point_x100"],
            "iw_x100_ci95_lo": br["g_block_ci95_lo_x100"],
            "iw_x100_ci95_hi": br["g_block_ci95_hi_x100"],
            "iw_sig95": bool((br["g_block_ci95_lo"] > 0.0) or (br["g_block_ci95_hi"] < 0.0)),
            "iw_display_x100": _fmt_display_x100(
                float(br["g_block_point_x100"]),
                bool((br["g_block_ci95_lo"] > 0.0) or (br["g_block_ci95_hi"] < 0.0)),
            ),
            "dw1_sprime_minus_s": "n/a",
            "dw0_sprime_minus_s": "n/a",
            "iw_sprime": br["sprime_direct_point"],
            "iw_sprime_ci95_lo": br["sprime_direct_ci95_lo"],
            "iw_sprime_ci95_hi": br["sprime_direct_ci95_hi"],
            "iw_sprime_x100": br["sprime_direct_point_x100"],
            "iw_sprime_x100_ci95_lo": br["sprime_direct_ci95_lo_x100"],
            "iw_sprime_x100_ci95_hi": br["sprime_direct_ci95_hi_x100"],
            "iw_sprime_sig95": bool((br["sprime_direct_ci95_lo"] > 0.0) or (br["sprime_direct_ci95_hi"] < 0.0)),
            "fake_g_iw_maxabs": 0.0,
        })
    pd.concat([uni_cells, pd.DataFrame(uni_blocks)], ignore_index=True).to_csv(out_unified, index=False)

    # Render measured Panels A-C preview figure
    out_pdf = REPORTS_ROOT / "Figure_Fig3_Panels_ABC_Measured.pdf"
    out_png = REPORTS_ROOT / "Figure_Fig3_Panels_ABC_Measured.png"
    render_preview_figure(df_cells, df_block_sum, df_block_boot, out_pdf, out_png)

    assert_test_seal()
    print(f"[Step7] Done in {time.monotonic()-t0:.1f}s. Saved CSVs and {out_png.name}.", flush=True)
    print("\n=== Block Contrast Summary (x100) ===")
    cols_show = [
        "budget_label", "contrast_type", "n_linked_evaluable", "n_unlinked_evaluable",
        "g_block_point_x100", "g_block_ci95_lo_x100", "g_block_ci95_hi_x100",
        "sprime_direct_point_x100", "sprime_direct_ci95_lo_x100", "sprime_direct_ci95_hi_x100",
        "sprime_sym_null_q025_x100", "sprime_sym_null_q975_x100", "p_emp_vs_sym_null_twosided",
    ]
    print(df_block_sum[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
