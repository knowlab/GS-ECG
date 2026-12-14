#!/usr/bin/env python3
"""Stage 4 Part 4: Full MIMIC-IV-Ext-SHD v2 statistical & clinical evaluation suite.

Produces all CSV tables, JSON audit manifests, and publication figures specified in
ANALYSIS_PLAN_v2.md §§3-7, §9, and §10.4 under verified double-lock governance.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shd.constants import LABEL_COLUMNS, NUM_LABELS, SHD_LABEL, SHD_LABEL_IDX
from shd.data.test_guard import authorize_test_access, load_metadata_guarded, verify_test_locks
from shd.experiments.reviewer_multiseed import dependent_pair_metrics, mixed_seed_metrics
from shd.utils.paths import get_path
from shd.protocol.metrics_and_bootstrap import (
    DISTINCT_PAIRS,
    bayes_metrics_from_se_sp,
    calibration_metrics,
    confusion_at_cutoff,
    eval_member_bootstrap,
    generate_patient_seed_draws,
    paired_contrast,
    reclassification_2x2,
    strict_label_and_macro_metrics,
    summarize_ci,
    topk_tp_on_draws,
)

SEEDS = (2026, 2027, 2028)
PAIRS = ((2026, 2027), (2026, 2028), (2027, 2028))
COMP_LABELS = LABEL_COLUMNS[:-1]


def _now() -> str:
    return datetime.now(ZoneInfo("Europe/London")).isoformat()


def _sha(path: Path) -> str:
    d = hashlib.sha256()
    with path.open("rb") as s:
        for c in iter(lambda: s.read(8 * 1024 * 1024), b""):
            d.update(c)
    return d.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _load_model_probs(runs_dir: Path, split: str = "test") -> dict[str, list[np.ndarray]]:
    p0c = runs_dir / "p0_core"
    p0b = runs_dir / "p0_baselines"
    p0f = runs_dir / "p0_fusion"
    p1a = runs_dir / "p1_ablations"
    models: dict[str, list[np.ndarray]] = {
        "GS_ECG": [np.load(p0f / "GS_ECG" / f"seed{s}" / "cal_grid" / f"{split}_probs.npy") for s in SEEDS],
        "DGRNet_x2": [np.load(p0f / "DGRNet_x2" / f"seed{a}_seed{b}" / "cal_grid" / f"{split}_probs.npy") for a, b in PAIRS],
        "DGRNet": [np.load(p0c / f"DGRNet_seed{s}" / f"{split}_probs.npy") for s in SEEDS],
        "ECGFounder-FT": [np.load(p0c / f"ECGFounder-FT_seed{s}" / f"{split}_probs.npy") for s in SEEDS],
        "ECGFounder-Frozen": [np.load(p0c / f"ECGFounder-Frozen_seed{s}" / f"{split}_probs.npy") for s in SEEDS],
        "Net1D-RandomInit": [np.load(p1a / f"Net1D-RandomInit_seed{s}" / f"{split}_probs.npy") for s in SEEDS],
        "ABL-dil": [np.load(p1a / f"ABL-dil_seed{s}" / f"{split}_probs.npy") for s in SEEDS],
        "ABL-norm": [np.load(p1a / f"ABL-norm_seed{s}" / f"{split}_probs.npy") for s in SEEDS],
        "ABL-rank": [np.load(p1a / f"ABL-rank_seed{s}" / f"{split}_probs.npy") for s in SEEDS],
    }
    for base in ("EchoNext-Mini", "CNN1D", "CRNN", "Transformer", "TabularMLP", "Tabular-XGBoost", "Tabular-LR"):
        models[base] = [np.load(p0b / f"{base}_seed{s}" / f"{split}_probs.npy") for s in SEEDS]
    for fam in ("GS_ECG", "DGRNet_x2"):
        tags = [f"seed{s}" for s in SEEDS] if fam == "GS_ECG" else [f"seed{a}_seed{b}" for a, b in PAIRS]
        for var in ("raw_equal", "cal_equal", "cal_grid_nopenalty"):
            models[f"{fam}__{var}"] = [np.load(p0f / fam / t / var / f"{split}_probs.npy") for t in tags]
    return models


def _summarize_model_res(name: str, res: dict[str, Any], n_members: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    def _ci_fields(prefix: str, idx: int) -> dict[str, Any]:
        c = summarize_ci(res["boot_combined"][:, idx])
        return {
            prefix: float(res["point_mean"][idx]),
            f"{prefix}_sd": float(res["point_sd"][idx]) if n_members > 1 else None,
            f"{prefix}_ci95_low": c["ci95_low"],
            f"{prefix}_ci95_high": c["ci95_high"],
            f"{prefix}_valid_draws": c["valid_draws"],
        }

    k = len(LABEL_COLUMNS)
    row: dict[str, Any] = {"model": name, "n_members": n_members}
    row.update(_ci_fields("mean_auprc", 2 * k + 1))
    row.update(_ci_fields("mean_auroc", 2 * k))
    row.update(_ci_fields("shd_auprc", k + SHD_LABEL_IDX))
    row.update(_ci_fields("shd_auroc", SHD_LABEL_IDX))
    for i, m in enumerate(res["member_point"][:, 2 * k + 1]):
        row[f"member{i}_mean_auprc"] = float(m)

    lbl_rows = []
    for j, lbl in enumerate(LABEL_COLUMNS):
        c_auc = summarize_ci(res["boot_combined"][:, j])
        c_ap = summarize_ci(res["boot_combined"][:, k + j])
        lbl_rows.append(
            {
                "model": name,
                "label": lbl,
                "auroc_mean": float(res["point_mean"][j]),
                "auroc_sd": float(res["point_sd"][j]) if n_members > 1 else None,
                "auroc_ci95_low": c_auc["ci95_low"],
                "auroc_ci95_high": c_auc["ci95_high"],
                "auprc_mean": float(res["point_mean"][k + j]),
                "auprc_sd": float(res["point_sd"][k + j]) if n_members > 1 else None,
                "auprc_ci95_low": c_ap["ci95_low"],
                "auprc_ci95_high": c_ap["ci95_high"],
            }
        )
    return row, lbl_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--export-restricted-row-detail",
        action="store_true",
        help="Opt-in export of row-level missed cases detail (disabled by default for PhysioNet DUA safety).",
    )
    args = parser.parse_args()

    locks_dir = get_path("checkpoints", "governance_locks")
    verify_test_locks(locks_dir)
    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    split_dir = get_path("processed", "mimic_iv_ext_shd_splits")
    outputs_dir = get_path("processed", "mimic_iv_ext_shd_tables")
    manifests_dir = get_path("processed", "mimic_iv_ext_shd_manifests")
    reports_root = get_path("results", "root")

    ts = datetime.now(ZoneInfo("Europe/London")).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else (reports_root / f"main_{ts}")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    authorize_test_access(split_dir / "MIMIC_SHD_test_labels.npy", caller="scripts.run_v6_stage4_analysis", split="test")
    test_labels = np.load(split_dir / "MIMIC_SHD_test_labels.npy")
    meta_all = load_metadata_guarded(split_dir / "mimic_shd_metadata_v2.parquet", include_test_labels=True, caller="scripts.run_v6_stage4_analysis.meta")
    meta_test = meta_all[meta_all["split"] == "test"].sort_values("row_index_in_split").reset_index(drop=True)
    meta_train = meta_all[meta_all["split"] == "train"].reset_index(drop=True)
    assert len(meta_test) == len(test_labels) == 7604

    models_test = _load_model_probs(runs_dir, "test")
    thresh_doc = json.loads((runs_dir / "thresholds.json").read_text(encoding="utf-8"))
    thresh_map = {e["id"]: e["rules"] for e in thresh_doc["items"]}

    pc, sc = generate_patient_seed_draws(len(test_labels), n_boot=1000, n_seeds=3, seed=2026)

    # ---- 1 & 2: Overall & per-label performance ----
    boot_cache: dict[str, dict[str, Any]] = {}
    overall_rows, per_label_rows = [], []
    for name, plist in models_test.items():
        res = eval_member_bootstrap(test_labels, plist, pc, sc, is_pair_ensemble=name.startswith("DGRNet_x2"))
        boot_cache[name] = res
        row, lrows = _summarize_model_res(name, res, len(plist))
        overall_rows.append(row)
        per_label_rows.extend(lrows)
    _write_csv(out_dir / "01_model_performance_overall.csv", overall_rows)
    _write_csv(out_dir / "02_per_label_performance.csv", per_label_rows)

    # ---- 3: Preset comparisons H-A, H-B, Sec-1..6 ----
    k = NUM_LABELS
    metric_cols = [("mean_auprc", 2 * k + 1), ("mean_auroc", 2 * k), ("shd_auprc", k + SHD_LABEL_IDX), ("shd_auroc", SHD_LABEL_IDX)]
    preset_specs = [
        ("H-A", "GS_ECG", "DGRNet_x2", "equivalence", 0.005, "Primary equivalence +-0.005 (mean_auprc) + superiority"),
        ("H-B", "DGRNet", "ECGFounder-FT", "noninferiority", -0.010, "Primary noninferiority >-0.010 (mean_auprc)"),
        ("Sec-1a", "GS_ECG", "DGRNet", "standard", None, "Fusion vs single DGRNet"),
        ("Sec-1b", "DGRNet_x2", "DGRNet", "standard", None, "Homogeneous ensemble vs single DGRNet"),
        ("Sec-2", "ECGFounder-FT", "ECGFounder-Frozen", "standard", None, "FT vs Frozen"),
        ("Sec-3a", "Net1D-RandomInit", "ECGFounder-FT", "standard", None, "RandomInit vs FT (each independently tuned on val)"),
        ("Sec-3b", "ECGFounder-FT", "Net1D-RandomInit", "standard", None, "FT vs RandomInit (pretraining effect)"),
        ("Sec-4a", "ABL-dil", "DGRNet", "standard", None, "Ablation dilations=[1,1,1,1]"),
        ("Sec-4b", "ABL-norm", "DGRNet", "standard", None, "Ablation sample_zscore=True"),
        ("Sec-4c", "ABL-rank", "DGRNet", "standard", None, "Ablation BCE+0.1 ranking"),
    ]
    for base in ("EchoNext-Mini", "CNN1D", "CRNN", "Transformer", "TabularMLP", "Tabular-XGBoost", "Tabular-LR"):
        preset_specs.append((f"Sec-5_GS_vs_{base}", "GS_ECG", base, "standard", None, f"GS-ECG vs {base}"))
        preset_specs.append((f"Sec-5_DGR_vs_{base}", "DGRNet", base, "standard", None, f"DGRNet vs {base}"))
    for fam in ("GS_ECG", "DGRNet_x2"):
        for var in ("raw_equal", "cal_equal", "cal_grid_nopenalty"):
            preset_specs.append((f"Sec-6_{fam}_{var}", fam, f"{fam}__{var}", "standard", None, f"R3.1 {fam} cal_grid vs {var}"))

    contrast_rows = []
    for cid, ma, mb, ttype, marg, note in preset_specs:
        for mname, col_ix in metric_cols:
            eff_type = ttype if mname == "mean_auprc" else "standard"
            c = paired_contrast(boot_cache[ma], boot_cache[mb], col_ix, test_type=eff_type, margin=marg if eff_type != "standard" else None)
            contrast_rows.append({"id": cid, "model_a": ma, "model_b": mb, "metric": mname, **c, "note": note})
    _write_csv(out_dir / "03_preset_contrasts_and_hypotheses.csv", contrast_rows)

    # ---- 4: Fusion alphas & calibration params ----
    fusion_param_src = runs_dir / "p0_fusion" / "all_fusion_parameters.csv"
    (out_dir / "04_fusion_weights_and_calibration.csv").write_text(fusion_param_src.read_text(encoding="utf-8"), encoding="utf-8")

    # ---- 5-8: Time window sensitivity (§6.1) ----
    tw_models = ["GS_ECG", "DGRNet_x2", "DGRNet", "ECGFounder-FT", "ECGFounder-Frozen", "Net1D-RandomInit"]
    tw_rows, tw_contrasts = [], []
    within = meta_test["link_type"].eq("within_365d").to_numpy()
    gap = meta_test["gap_days"].to_numpy()
    for wname, wmask in [("le_30d", within & (gap >= 0.0) & (gap <= 30.0)), ("le_90d", within & (gap >= 0.0) & (gap <= 90.0))]:
        idx_w = np.flatnonzero(wmask)
        yw = test_labels[idx_w]
        pc_w, sc_w = generate_patient_seed_draws(len(yw), n_boot=1000, n_seeds=3, seed=2026)
        w_cache = {}
        for mname in tw_models:
            plist = [p[idx_w] for p in models_test[mname]]
            res = eval_member_bootstrap(yw, plist, pc_w, sc_w, is_pair_ensemble=(mname == "DGRNet_x2"))
            w_cache[mname] = res
            row, _ = _summarize_model_res(mname, res, len(plist))
            tw_rows.append({"window": wname, "n": int(len(yw)), "shd_positives": int(yw[:, -1].sum()), **row})
        for cid, ma, mb, ttype, marg in [
            ("H-A", "GS_ECG", "DGRNet_x2", "equivalence", 0.005),
            ("H-B", "DGRNet", "ECGFounder-FT", "noninferiority", -0.010),
            ("Sec-1", "GS_ECG", "DGRNet", "standard", None),
            ("Sec-2", "ECGFounder-FT", "ECGFounder-Frozen", "standard", None),
            ("Sec-3", "Net1D-RandomInit", "ECGFounder-FT", "standard", None),
        ]:
            for mname, col_ix in metric_cols:
                eff = ttype if mname == "mean_auprc" else "standard"
                tw_contrasts.append({"window": wname, "id": cid, "model_a": ma, "model_b": mb, "metric": mname, **paired_contrast(w_cache[ma], w_cache[mb], col_ix, test_type=eff, margin=marg if eff != "standard" else None)})
    _write_csv(out_dir / "05_time_window_sensitivity.csv", tw_rows)
    _write_csv(out_dir / "06_time_window_contrasts.csv", tw_contrasts)

    bin_rows = []
    for bname, lo, hi in [("0_30d", 0.0, 30.0), ("31_90d", 30.0, 90.0), ("91_180d", 90.0, 180.0), ("181_365d", 180.0, 365.0)]:
        bm = within & ((gap >= lo) if lo == 0.0 else (gap > lo)) & (gap <= hi)
        idx_b = np.flatnonzero(bm)
        yb = test_labels[idx_b]
        for mname in tw_models:
            vals = [strict_label_and_macro_metrics(yb, p[idx_b]) for p in models_test[mname]]
            bin_rows.append(
                {
                    "bin": bname,
                    "n": int(len(yb)),
                    "shd_positives": int(yb[:, -1].sum()),
                    "model": mname,
                    "mean_auroc": float(np.mean([v["mean_auroc"] for v in vals])),
                    "mean_auprc": float(np.mean([v["mean_auprc"] for v in vals])),
                    "shd_auroc": float(np.mean([v["shd_auroc"] for v in vals])),
                    "shd_auprc": float(np.mean([v["shd_auprc"] for v in vals])),
                }
            )
    _write_csv(out_dir / "07_time_window_4bins.csv", bin_rows)

    gap_iqr_rows = []
    for j, lbl in enumerate(LABEL_COLUMNS):
        for cohort, cmask in [("all_test", np.ones(len(meta_test), dtype=bool)), ("within_365d_only", within)]:
            for status_val, st_name in [(1, "positive"), (0, "negative")]:
                sel = cmask & (test_labels[:, j] == status_val)
                g_sel = gap[sel]
                gap_iqr_rows.append(
                    {
                        "cohort": cohort,
                        "label": lbl,
                        "status": st_name,
                        "n": int(sel.sum()),
                        "gap_median_days": float(np.median(g_sel)) if len(g_sel) else None,
                        "gap_q25_days": float(np.quantile(g_sel, 0.25)) if len(g_sel) else None,
                        "gap_q75_days": float(np.quantile(g_sel, 0.75)) if len(g_sel) else None,
                    }
                )
    _write_csv(out_dir / "08_per_label_gap_iqr.csv", gap_iqr_rows)

    # ---- 9-11: Evaluable subsets & 3-state completeness (§6.2) ----
    comp_rows = []
    state_cols = [f"{l}__state" for l in LABEL_COLUMNS] + ["shd_moderate_or_greater_flag__state_core4", "aortic_stenosis_moderate_or_greater_flag__state_hemo_neg"]
    for sp_name, df_sp in [("train", meta_train), ("test", meta_test)]:
        for col in state_cols:
            vc = df_sp[col].value_counts().to_dict()
            n_tot = len(df_sp)
            n_bin0 = int(vc.get("neg", 0) + vc.get("unk", 0) + vc.get("beyond_365d_negative", 0))
            comp_rows.append(
                {
                    "split": sp_name,
                    "column": col,
                    "n_total": n_tot,
                    "pos": int(vc.get("pos", 0)),
                    "neg": int(vc.get("neg", 0)),
                    "unk": int(vc.get("unk", 0)),
                    "beyond_365d_negative": int(vc.get("beyond_365d_negative", 0)),
                    "unk_pct_of_binary_zero": float(vc.get("unk", 0) / max(n_bin0, 1)),
                }
            )
    _write_csv(out_dir / "09_reference_completeness_3state.csv", comp_rows)

    eval_models = ["GS_ECG", "DGRNet_x2", "DGRNet", "ECGFounder-FT", "ECGFounder-Frozen"]
    masks_main = np.column_stack([meta_test[f"{l}__state"].isin(["pos", "neg"]).to_numpy() for l in LABEL_COLUMNS])
    masks_core4 = masks_main.copy()
    masks_core4[:, -1] = meta_test["shd_moderate_or_greater_flag__state_core4"].isin(["pos", "neg"]).to_numpy()

    eval_rows, eval_contrasts = [], []
    # 11-label evaluable subsets (main all-10 neg & core4 SHD neg)
    for m_tag, mask_mat in [("evaluable_strict10", masks_main), ("evaluable_core4", masks_core4)]:
        ev_cache = {}
        for mname in eval_models:
            res = eval_member_bootstrap(test_labels, models_test[mname], pc, sc, is_pair_ensemble=(mname == "DGRNet_x2"), label_masks=mask_mat)
            ev_cache[mname] = res
            row, lrows = _summarize_model_res(mname, res, len(models_test[mname]))
            for lr in lrows:
                lj = LABEL_COLUMNS.index(lr["label"])
                n_ev = int(mask_mat[:, lj].sum())
                n_ev_pos = int((test_labels[mask_mat[:, lj], lj] > 0.5).sum())
                eval_rows.append({"subset": m_tag, "n_evaluable": n_ev, "n_pos": n_ev_pos, **lr})
            eval_rows.append({"subset": m_tag, "model": mname, "label": "MACRO_EQUAL_WEIGHT_EVALUABLE", "auroc_mean": row["mean_auroc"], "auroc_ci95_low": row["mean_auroc_ci95_low"], "auroc_ci95_high": row["mean_auroc_ci95_high"], "auprc_mean": row["mean_auprc"], "auprc_ci95_low": row["mean_auprc_ci95_low"], "auprc_ci95_high": row["mean_auprc_ci95_high"]})
        for cid, ma, mb in [("GS_minus_DGR", "GS_ECG", "DGRNet"), ("GS_minus_DGRx2", "GS_ECG", "DGRNet_x2"), ("DGR_minus_FT", "DGRNet", "ECGFounder-FT"), ("FT_minus_Frozen", "ECGFounder-FT", "ECGFounder-Frozen")]:
            for mn, cix in metric_cols:
                eval_contrasts.append({"subset": m_tag, "id": cid, "model_a": ma, "model_b": mb, "metric": mn, **paired_contrast(ev_cache[ma], ev_cache[mb], cix)})

    # AS hemodynamic dual check
    as_idx = LABEL_COLUMNS.index("aortic_stenosis_moderate_or_greater_flag")
    as_hemo_neg_mask = meta_test["aortic_stenosis_moderate_or_greater_flag__state_hemo_neg"].isin(["pos", "neg"]).to_numpy()
    y_as_hemo = meta_test["aortic_stenosis_moderate_or_greater_flag__with_hemo"].to_numpy(dtype=np.float32)
    idx_hn = np.flatnonzero(as_hemo_neg_mask)
    pc_hn, sc_hn = generate_patient_seed_draws(len(idx_hn), n_boot=1000, n_seeds=3, seed=2026)
    for mname in eval_models:
        r_hn = eval_member_bootstrap(test_labels[idx_hn, as_idx : as_idx + 1], [p[idx_hn, as_idx : as_idx + 1] for p in models_test[mname]], pc_hn, sc_hn, is_pair_ensemble=(mname == "DGRNet_x2"))
        r_hw = eval_member_bootstrap(y_as_hemo[:, None], [p[:, as_idx : as_idx + 1] for p in models_test[mname]], pc, sc, is_pair_ensemble=(mname == "DGRNet_x2"))
        for sub_n, r_obj, n_e, np_cnt in [("AS_hemo_neg_evaluable", r_hn, len(idx_hn), int(test_labels[idx_hn, as_idx].sum())), ("AS_with_hemo_full_test", r_hw, len(y_as_hemo), int(y_as_hemo.sum()))]:
            c_auc = summarize_ci(r_obj["boot_combined"][:, 0])
            c_ap = summarize_ci(r_obj["boot_combined"][:, 1])
            eval_rows.append({"subset": sub_n, "model": mname, "label": "aortic_stenosis", "n_evaluable": n_e, "n_pos": np_cnt, "auroc_mean": float(r_obj["point_mean"][0]), "auroc_ci95_low": c_auc["ci95_low"], "auroc_ci95_high": c_auc["ci95_high"], "auprc_mean": float(r_obj["point_mean"][1]), "auprc_ci95_low": c_ap["ci95_low"], "auprc_ci95_high": c_ap["ci95_high"]})
    _write_csv(out_dir / "10_evaluable_subsets.csv", eval_rows)
    _write_csv(out_dir / "11_evaluable_contrasts.csv", eval_contrasts)

    # ---- 12-13: E1-B cohort sensitivity (§6.3) ----
    e1b_dir = runs_dir / "e1b_eval"
    if (e1b_dir / "e1b_metadata.csv").exists():
        e1_meta = pd.read_csv(e1b_dir / "e1b_metadata.csv")
        e1_y = np.load(e1b_dir / "e1b_labels.npy")
        lvwt_idx = LABEL_COLUMNS.index("lvwt_gte_13_flag")
        lvwt_ev_flag = e1_meta["lvwt_evaluable"].to_numpy(dtype=bool)
        e1_subgroups = [
            ("E1B_overall", np.ones(len(e1_y), dtype=bool)),
            ("E1B_a_v2_test_patient", e1_meta["e1b_subgroup"].eq("a_v2_test_patient").to_numpy()),
            ("E1B_b_e1_only_new_patient", e1_meta["e1b_subgroup"].eq("b_e1_only_new_patient").to_numpy()),
        ]
        # Load available core models from e1b_eval/preds
        e1_models: dict[str, list[np.ndarray]] = {}
        preds_root = e1b_dir / "preds"
        for mname, folder_pat in [
            ("GS_ECG", [f"p0_fusion__GS_ECG__seed{s}__cal_grid" for s in SEEDS]),
            ("DGRNet_x2", [f"p0_fusion__DGRNet_x2__seed{a}_seed{b}__cal_grid" for a, b in PAIRS]),
            ("DGRNet", [f"p0_core__DGRNet_seed{s}" for s in SEEDS]),
            ("ECGFounder-FT", [f"p0_core__ECGFounder-FT_seed{s}" for s in SEEDS]),
            ("ECGFounder-Frozen", [f"p0_core__ECGFounder-Frozen_seed{s}" for s in SEEDS]),
            ("Net1D-RandomInit", [f"p1_ablations__Net1D-RandomInit_seed{s}" for s in SEEDS]),
            ("EchoNext-Mini", [f"p0_baselines__EchoNext-Mini_seed{s}" for s in SEEDS]),
        ]:
            if all((preds_root / fp / "e1b_probs.npy").exists() for fp in folder_pat):
                e1_models[mname] = [np.load(preds_root / fp / "e1b_probs.npy") for fp in folder_pat]

        e1_rows, e1_contrasts = [], []
        non_lvwt_idx = [j for j in range(NUM_LABELS) if j != lvwt_idx]
        non_lvwt_names = [LABEL_COLUMNS[j] for j in non_lvwt_idx]
        for sg_name, sg_mask in e1_subgroups:
            ix = np.flatnonzero(sg_mask)
            ys = e1_y[ix]
            pc_e, sc_e = generate_patient_seed_draws(len(ix), n_boot=1000, n_seeds=3, seed=2026)
            lv_sub_mask = lvwt_ev_flag[ix]
            # Evaluate 10 non-LVWT outputs jointly + macro-10, plus LVWT strictly on lv_sub_mask
            e1_cache = {}
            for mname, plist in e1_models.items():
                p_sub = [p[ix][:, non_lvwt_idx] for p in plist]
                r10 = eval_member_bootstrap(ys[:, non_lvwt_idx], p_sub, pc_e, sc_e, is_pair_ensemble=(mname == "DGRNet_x2"))
                e1_cache[mname] = r10
                c_ap10 = summarize_ci(r10["boot_combined"][:, -1])
                c_au10 = summarize_ci(r10["boot_combined"][:, -2])
                e1_rows.append(
                    {
                        "subgroup": sg_name,
                        "n": int(len(ix)),
                        "shd_pos": int(ys[:, -1].sum()),
                        "model": mname,
                        "label": "MACRO_10_EXCL_LVWT",
                        "auroc_mean": float(r10["point_mean"][-2]),
                        "auroc_ci95_low": c_au10["ci95_low"],
                        "auroc_ci95_high": c_au10["ci95_high"],
                        "auprc_mean": float(r10["point_mean"][-1]),
                        "auprc_ci95_low": c_ap10["ci95_low"],
                        "auprc_ci95_high": c_ap10["ci95_high"],
                    }
                )
                for j10, ln10 in enumerate(non_lvwt_names):
                    ca10 = summarize_ci(r10["boot_combined"][:, j10])
                    cp10 = summarize_ci(r10["boot_combined"][:, len(non_lvwt_idx) + j10])
                    e1_rows.append({"subgroup": sg_name, "n": int(len(ix)), "shd_pos": int(ys[:, -1].sum()), "model": mname, "label": ln10, "auroc_mean": float(r10["point_mean"][j10]), "auroc_ci95_low": ca10["ci95_low"], "auroc_ci95_high": ca10["ci95_high"], "auprc_mean": float(r10["point_mean"][len(non_lvwt_idx) + j10]), "auprc_ci95_low": cp10["ci95_low"], "auprc_ci95_high": cp10["ci95_high"]})

                # LVWT strictly on evaluable cases
                if lv_sub_mask.sum() >= 20 and len(np.unique(ys[lv_sub_mask, lvwt_idx])) == 2:
                    lv_ix = np.flatnonzero(lv_sub_mask)
                    pc_lv, sc_lv = generate_patient_seed_draws(len(lv_ix), n_boot=1000, n_seeds=3, seed=2026)
                    rlv = eval_member_bootstrap(ys[lv_ix, lvwt_idx : lvwt_idx + 1], [p[ix][lv_ix, lvwt_idx : lvwt_idx + 1] for p in plist], pc_lv, sc_lv, is_pair_ensemble=(mname == "DGRNet_x2"))
                    ca_l = summarize_ci(rlv["boot_combined"][:, 0])
                    cp_l = summarize_ci(rlv["boot_combined"][:, 1])
                    e1_rows.append({"subgroup": sg_name, "n": int(len(lv_ix)), "shd_pos": int(ys[lv_ix, lvwt_idx].sum()), "model": mname, "label": "lvwt_gte_13_flag_evaluable_only", "auroc_mean": float(rlv["point_mean"][0]), "auroc_ci95_low": ca_l["ci95_low"], "auroc_ci95_high": ca_l["ci95_high"], "auprc_mean": float(rlv["point_mean"][1]), "auprc_ci95_low": cp_l["ci95_low"], "auprc_ci95_high": cp_l["ci95_high"]})
            for cid, ma, mb in [("GS_minus_DGR_10", "GS_ECG", "DGRNet"), ("GS_minus_DGRx2_10", "GS_ECG", "DGRNet_x2"), ("DGR_minus_FT_10", "DGRNet", "ECGFounder-FT")]:
                if ma in e1_cache and mb in e1_cache:
                    e1_contrasts.append({"subgroup": sg_name, "id": cid, "metric": "mean_auprc_10_excl_lvwt", **paired_contrast(e1_cache[ma], e1_cache[mb], -1)})
                    e1_contrasts.append({"subgroup": sg_name, "id": cid, "metric": "shd_auprc", **paired_contrast(e1_cache[ma], e1_cache[mb], 2 * len(non_lvwt_idx) - 1)})
        _write_csv(out_dir / "12_e1b_sensitivity.csv", e1_rows)
        _write_csv(out_dir / "13_e1b_contrasts.csv", e1_contrasts)

    # ---- 14-17: Fixed referral capacity (§7.1) ----
    cap_models = ["GS_ECG", "DGRNet_x2", "DGRNet", "ECGFounder-FT", "ECGFounder-Frozen", "EchoNext-Mini"]
    all_counts = np.vstack([np.ones((1, len(test_labels)), dtype=np.int64), pc.astype(np.int64)])
    cap_targets = [
        ("shd_moderate_or_greater_flag", np.arange(1, 51)),
        ("aortic_stenosis_moderate_or_greater_flag", np.arange(1, 21)),
        ("mitral_regurgitation_moderate_or_greater_flag", np.arange(1, 21)),
        ("tricuspid_regurgitation_moderate_or_greater_flag", np.arange(1, 21)),
    ]
    cap_rows, cap_deltas, single_cov_rows = [], [], []
    cap_store: dict[tuple[str, str], np.ndarray] = {}

    for lbl, pcts in cap_targets:
        j = LABEL_COLUMNS.index(lbl)
        ks = np.ceil(len(test_labels) * pcts / 100.0).astype(np.int64)
        n_pos = int(test_labels[:, j].sum())
        for mname in cap_models:
            runs = np.stack([topk_tp_on_draws(test_labels[:, j], p[:, j], all_counts, ks) for p in models_test[mname]], axis=0)
            pt = runs[:, 0].mean(axis=0)
            bt = dependent_pair_metrics(runs[:, 1:], DISTINCT_PAIRS, sc) if mname == "DGRNet_x2" else mixed_seed_metrics(runs[:, 1:], sc)
            cap_store[(lbl, mname)] = np.vstack([pt[None, :], bt])
            for k_i, pct in enumerate(pcts):
                c = summarize_ci(bt[:, k_i])
                cap_rows.append({"label": lbl, "capacity_pct": int(pct), "n_referred": int(ks[k_i]), "n_pos_total": n_pos, "model": mname, "tp_mean": float(pt[k_i]), "tp_ci95_low": c["ci95_low"], "tp_ci95_high": c["ci95_high"], "ppv": float(pt[k_i] / ks[k_i]), "capture_sens": float(pt[k_i] / n_pos), "random_tp_expected": float(ks[k_i] * n_pos / len(test_labels))})
        for ma, mb in [("GS_ECG", "DGRNet"), ("GS_ECG", "DGRNet_x2"), ("DGRNet", "EchoNext-Mini"), ("GS_ECG", "EchoNext-Mini")]:
            da = cap_store[(lbl, ma)] - cap_store[(lbl, mb)]
            for k_i, pct in enumerate(pcts):
                c = summarize_ci(da[1:, k_i])
                cap_deltas.append({"label": lbl, "capacity_pct": int(pct), "contrast": f"{ma}_minus_{mb}", "delta_tp": float(da[0, k_i]), "ci95_low": c["ci95_low"], "ci95_high": c["ci95_high"]})

    # Single composite-SHD queue coverage (AS, MR, TR, LVEF, LVWT, SHD at f=1..50%)
    pct50 = np.arange(1, 51)
    ks50 = np.ceil(len(test_labels) * pct50 / 100.0).astype(np.int64)
    cov_cols = [
        "shd_moderate_or_greater_flag",
        "aortic_stenosis_moderate_or_greater_flag",
        "mitral_regurgitation_moderate_or_greater_flag",
        "tricuspid_regurgitation_moderate_or_greater_flag",
        "lvef_lte_45_flag",
        "lvwt_gte_13_flag",
    ]
    for lbl in cov_cols:
        j = LABEL_COLUMNS.index(lbl)
        n_pos = int(test_labels[:, j].sum())
        for mname in cap_models:
            runs = np.stack([topk_tp_on_draws(test_labels[:, j], p[:, SHD_LABEL_IDX], all_counts, ks50) for p in models_test[mname]], axis=0)
            pt = runs[:, 0].mean(axis=0)
            bt = dependent_pair_metrics(runs[:, 1:], DISTINCT_PAIRS, sc) if mname == "DGRNet_x2" else mixed_seed_metrics(runs[:, 1:], sc)
            for k_i, pct in enumerate(pct50):
                c = summarize_ci(bt[:, k_i])
                single_cov_rows.append({"queue": "single_composite_SHD", "target_label": lbl, "capacity_pct": int(pct), "n_referred": int(ks50[k_i]), "n_pos_total": n_pos, "model": mname, "tp_mean": float(pt[k_i]), "tp_ci95_low": c["ci95_low"], "tp_ci95_high": c["ci95_high"], "per_1000_eligible_tp": float(pt[k_i] / len(test_labels) * 1000.0)})

    # Incremental yield per 100 referrals across 10%->50% steps for composite SHD
    inc_rows = []
    for mname in cap_models:
        tp_curve = cap_store[("shd_moderate_or_greater_flag", mname)][0]
        for lo_p, hi_p in [(10, 20), (20, 30), (30, 40), (40, 50)]:
            dtp = float(tp_curve[hi_p - 1] - tp_curve[lo_p - 1])
            dref = float(ks50[hi_p - 1] - ks50[lo_p - 1])
            inc_rows.append({"model": mname, "step": f"{lo_p}%->{hi_p}%", "additional_referrals": int(dref), "additional_tp": dtp, "yield_per_100_additional_referrals": float(dtp / dref * 100.0)})

    _write_csv(out_dir / "14_fixed_capacity_referral.csv", cap_rows)
    _write_csv(out_dir / "15_fixed_capacity_deltas.csv", cap_deltas)
    _write_csv(out_dir / "16_single_list_coverage.csv", single_cov_rows)
    _write_csv(out_dir / "17_incremental_yield.csv", inc_rows)

    # ---- 18-20: Operating points, 2x2 reclassification, 3 tiers, Bayes 10%/20% (§7.2, §7.3, §7.6) ----
    op_models = [("GS_ECG", [f"fusion/GS_ECG/seed{s}/cal_grid" for s in SEEDS]),
                 ("DGRNet_x2", [f"fusion/DGRNet_x2/seed{a}_seed{b}/cal_grid" for a, b in PAIRS]),
                 ("DGRNet", [f"DGRNet_seed{s}" for s in SEEDS]),
                 ("ECGFounder-FT", [f"ECGFounder-FT_seed{s}" for s in SEEDS]),
                 ("EchoNext-Mini", [f"EchoNext-Mini_seed{s}" for s in SEEDS])]
    op_bayes_rows, tier_rows, reclass_rows = [], [], []
    yb_shd = test_labels[:, SHD_LABEL_IDX] > 0.5
    n_test = len(test_labels)
    pos_boot_counts = (pc * yb_shd[None, :]).sum(axis=1)
    neg_boot_counts = (pc * (~yb_shd)[None, :]).sum(axis=1)

    cutoffs_locked: dict[str, list[dict[str, float]]] = {}
    for mname, tids in op_models:
        cutoffs_locked[mname] = []
        plist = models_test[mname]
        for tid in tids:
            cutoffs_locked[mname].append({r: rv["threshold"] for r, rv in thresh_map[tid].items() if rv["achieved"]})
        rules_common = ["sens80", "npv90_min_referral", "sens90_max_spec", "youden_max", "capacity30", "ppv90_max_sens"]
        for rname in rules_common:
            if not all(rname in c for c in cutoffs_locked[mname]):
                continue
            cuts = [c[rname] for c in cutoffs_locked[mname]]
            pt_confs = [confusion_at_cutoff(yb_shd, p[:, SHD_LABEL_IDX], cu) for p, cu in zip(plist, cuts)]
            # Bootstrap Se & Sp per member
            se_boot = np.empty((len(plist), len(pc)), dtype=np.float64)
            sp_boot = np.empty((len(plist), len(pc)), dtype=np.float64)
            ref_boot = np.empty((len(plist), len(pc)), dtype=np.float64)
            ppv_boot = np.empty((len(plist), len(pc)), dtype=np.float64)
            npv_boot = np.empty((len(plist), len(pc)), dtype=np.float64)
            for mi, (p, cu) in enumerate(zip(plist, cuts)):
                sel = p[:, SHD_LABEL_IDX] >= cu
                tp_b = (pc * (sel & yb_shd)[None, :]).sum(axis=1)
                fp_b = (pc * (sel & (~yb_shd))[None, :]).sum(axis=1)
                tn_b = neg_boot_counts - fp_b
                fn_b = pos_boot_counts - tp_b
                se_boot[mi] = tp_b / pos_boot_counts
                sp_boot[mi] = tn_b / neg_boot_counts
                ref_boot[mi] = (tp_b + fp_b) / n_test
                ppv_boot[mi] = np.where(tp_b + fp_b > 0, tp_b / np.maximum(tp_b + fp_b, 1), np.nan)
                npv_boot[mi] = np.where(tn_b + fn_b > 0, tn_b / np.maximum(tn_b + fn_b, 1), np.nan)

            def _agg(arr_b: np.ndarray) -> np.ndarray:
                if mname == "DGRNet_x2":
                    return dependent_pair_metrics(arr_b, DISTINCT_PAIRS, sc)
                return mixed_seed_metrics(arr_b[:, :, None], sc)[:, 0]

            se_c, sp_c, ref_c, ppv_c, npv_c = map(_agg, (se_boot, sp_boot, ref_boot, ppv_boot, npv_boot))
            se_m = float(np.mean([c["sensitivity"] for c in pt_confs]))
            sp_m = float(np.mean([c["specificity"] for c in pt_confs]))
            ref_m = float(np.mean([c["referral_rate"] for c in pt_confs]))
            ppv_m = float(np.mean([c["ppv"] for c in pt_confs]))
            npv_m = float(np.mean([c["npv"] for c in pt_confs]))
            nne_m = float(np.mean([c["nne"] for c in pt_confs]))
            ci_se, ci_sp, ci_ref, ci_ppv, ci_npv = map(summarize_ci, (se_c, sp_c, ref_c, ppv_c, npv_c))
            row_base = {
                "model": mname, "rule": rname, "val_cutoff_mean": float(np.mean(cuts)),
                "test_referred_mean": float(np.mean([c["referred"] for c in pt_confs])),
                "test_tp_mean": float(np.mean([c["TP"] for c in pt_confs])),
                "test_fp_mean": float(np.mean([c["FP"] for c in pt_confs])),
                "test_fn_mean": float(np.mean([c["FN"] for c in pt_confs])),
                "test_referral_rate": ref_m, "test_referral_ci95_low": ci_ref["ci95_low"], "test_referral_ci95_high": ci_ref["ci95_high"],
                "test_sensitivity": se_m, "test_sens_ci95_low": ci_se["ci95_low"], "test_sens_ci95_high": ci_se["ci95_high"],
                "test_specificity": sp_m, "test_spec_ci95_low": ci_sp["ci95_low"], "test_spec_ci95_high": ci_sp["ci95_high"],
                "test_ppv": ppv_m, "test_ppv_ci95_low": ci_ppv["ci95_low"], "test_ppv_ci95_high": ci_ppv["ci95_high"],
                "test_npv": npv_m, "test_npv_ci95_low": ci_npv["ci95_low"], "test_npv_ci95_high": ci_npv["ci95_high"],
                "test_nne": nne_m,
            }
            for p_star in (0.10, 0.20):
                b_pt = bayes_metrics_from_se_sp(se_m, sp_m, p_star)
                b_rep = bayes_metrics_from_se_sp(se_c, sp_c, p_star)
                row_base[f"bayes_p{int(p_star*100)}_referral"] = float(b_pt["referral_rate"])
                row_base[f"bayes_p{int(p_star*100)}_ppv"] = float(b_pt["ppv"])
                cb_ppv = summarize_ci(b_rep["ppv"])
                row_base[f"bayes_p{int(p_star*100)}_ppv_ci95_low"] = cb_ppv["ci95_low"]
                row_base[f"bayes_p{int(p_star*100)}_ppv_ci95_high"] = cb_ppv["ci95_high"]
                row_base[f"bayes_p{int(p_star*100)}_npv"] = float(b_pt["npv"])
                cb_npv = summarize_ci(b_rep["npv"])
                row_base[f"bayes_p{int(p_star*100)}_npv_ci95_low"] = cb_npv["ci95_low"]
                row_base[f"bayes_p{int(p_star*100)}_npv_ci95_high"] = cb_npv["ci95_high"]
                row_base[f"bayes_p{int(p_star*100)}_nne"] = float(b_pt["nne"])
                row_base["bayes_assumption"] = "constant_sensitivity_and_specificity_across_prevalence"
            op_bayes_rows.append(row_base)

        # Three risk tiers (Low < T_low, Intermediate, High >= T_high) per member -> seed mean
        if all("npv90_min_referral" in c and "ppv90_max_sens" in c for c in cutoffs_locked[mname]):
            for mi, p in enumerate(plist):
                tl = cutoffs_locked[mname][mi]["npv90_min_referral"]
                th = cutoffs_locked[mname][mi]["ppv90_max_sens"]
                sc_p = p[:, SHD_LABEL_IDX]
                for tname, tmask in [("Low", sc_p < tl), ("Intermediate", (sc_p >= tl) & (sc_p < th)), ("High", sc_p >= th)]:
                    nt = int(tmask.sum())
                    pt_t = int(yb_shd[tmask].sum())
                    tier_rows.append({"model": mname, "seed": SEEDS[mi] if mi < len(SEEDS) else mi, "tier": tname, "t_low": tl, "t_high": th, "n": nt, "pct_of_test": nt / n_test, "shd_pos": pt_t, "shd_prevalence": pt_t / nt if nt else None})

    # Reclassification GS-ECG vs DGRNet at sens80 and sens90_max_spec
    for mi in range(3):
        for rname in ("sens80", "sens90_max_spec"):
            if rname in cutoffs_locked["GS_ECG"][mi] and rname in cutoffs_locked["DGRNet"][mi]:
                rc = reclassification_2x2(yb_shd, models_test["GS_ECG"][mi][:, SHD_LABEL_IDX], cutoffs_locked["GS_ECG"][mi][rname], models_test["DGRNet"][mi][:, SHD_LABEL_IDX], cutoffs_locked["DGRNet"][mi][rname])
                for strat, vals in rc.items():
                    reclass_rows.append({"seed": SEEDS[mi], "rule": rname, "stratum": strat, **vals})
    _write_csv(out_dir / "18_operating_points_and_bayes_scenarios.csv", op_bayes_rows)
    _write_csv(out_dir / "19_reclassification_2x2.csv", reclass_rows)
    _write_csv(out_dir / "20_three_risk_tiers.csv", tier_rows)

    # ---- 21-22: Calibration & Brier (§7.4) ----
    cal_sum_rows, cal_bin_rows = [], []
    cal_models = ["GS_ECG", "DGRNet_x2", "DGRNet", "ECGFounder-FT", "ECGFounder-Frozen", "Net1D-RandomInit", "EchoNext-Mini"]
    for cal_scope, mask_shd in [("full_test", np.ones(n_test, dtype=bool)), ("evaluable_SHD_strict10", masks_main[:, SHD_LABEL_IDX]), ("evaluable_SHD_core4", masks_core4[:, SHD_LABEL_IDX])]:
        for lbl_idx, lbl_name in [(SHD_LABEL_IDX, "shd_moderate_or_greater_flag"), (0, "lvef_lte_45_flag"), (2, "aortic_stenosis_moderate_or_greater_flag")]:
            if cal_scope != "full_test" and lbl_idx != SHD_LABEL_IDX:
                continue
            for mname in cal_models:
                cs = [calibration_metrics(test_labels[mask_shd, lbl_idx], p[mask_shd, lbl_idx]) for p in models_test[mname]]
                cal_sum_rows.append(
                    {
                        "scope": cal_scope, "label": lbl_name, "model": mname, "n": int(mask_shd.sum()),
                        "brier_mean": float(np.mean([c["brier"] for c in cs])),
                        "brier_sd": float(np.std([c["brier"] for c in cs], ddof=1)),
                        "cal_slope_mean": float(np.mean([c["cal_slope"] for c in cs])),
                        "cal_intercept_mean": float(np.mean([c["cal_intercept"] for c in cs])),
                        "cal_intercept_slope1_mean": float(np.mean([c["cal_intercept_slope1"] for c in cs])),
                    }
                )
                if lbl_idx == SHD_LABEL_IDX:
                    for b in cs[0]["bins"]:
                        cal_bin_rows.append({"scope": cal_scope, "model": mname, "member_idx": 0, **b})
    _write_csv(out_dir / "21_calibration_brier_summary.csv", cal_sum_rows)
    _write_csv(out_dir / "22_calibration_bins.csv", cal_bin_rows)

    # ---- 23-24: Low-tier SHD+ missed case traceback (§7.5) ----
    authorize_test_access(outputs_dir / "ecg_tte_link_v2.csv", caller="scripts.run_v6_stage4_analysis.traceback", split="test")
    t_row_map = pd.read_csv(manifests_dir / "test_row_map.csv")
    link_df = pd.read_csv(outputs_dir / "ecg_tte_link_v2.csv")
    tte_df = pd.read_csv(outputs_dir / "tte_v2.csv", low_memory=False)
    t_linked = t_row_map[["subject_id", "ecg_study_id", "row_index_in_split"]].merge(
        link_df[["ecg_study_id", "tte_measurement_id", "link_type", "gap_days"]], on="ecg_study_id", how="left", validate="one_to_one"
    ).merge(tte_df, on="tte_measurement_id", how="left", suffixes=("", "_tte"))
    t_linked = t_linked.sort_values("row_index_in_split").reset_index(drop=True)

    missed_detail_rows, missed_sum_rows = [], []
    raw_echo_cols = ["aortic_stenosis_raw", "aortic_regurg_raw", "mitral_regurg_raw", "tricuspid_regurg_raw", "pulm_regurg_raw", "rv_function_raw", "pericardial_effusion_raw"]
    for mname in ("GS_ECG", "DGRNet"):
        # Seed 2026 primary Low-tier missed (plus verify across seeds)
        tl = cutoffs_locked[mname][0]["npv90_min_referral"]
        sc_p = models_test[mname][0][:, SHD_LABEL_IDX]
        low_pos = np.flatnonzero((sc_p < tl) & yb_shd)
        sub_t = t_linked.iloc[low_pos].copy()
        sub_t["model"] = mname
        sub_t["t_low"] = tl
        sub_t["pred_shd_prob"] = sc_p[low_pos]
        sub_t["n_positive_components"] = test_labels[low_pos][:, :-1].sum(axis=1).astype(int)
        for pos_idx, (_, r) in zip(low_pos, sub_t.iterrows()):
            missed_detail_rows.append(
                {
                    "model": mname, "seed": 2026, "t_low": tl, "pred_shd_prob": float(r["pred_shd_prob"]),
                    "link_type": r["link_type"], "gap_days": r["gap_days"], "n_positive_components": int(r["n_positive_components"]),
                    "lvef_value": r.get("lvef_value"), "lvwt_cm": r.get("lvwt_cm"), "av_vmax": r.get("av_vmax"), "tr_vmax": r.get("tr_vmax"),
                    **{c: r.get(c) for c in raw_echo_cols}, **{l: int(test_labels[pos_idx, li]) for li, l in enumerate(COMP_LABELS)},
                }
            )
        lvef_v = pd.to_numeric(sub_t["lvef_value"], errors="coerce")
        lvwt_v = pd.to_numeric(sub_t["lvwt_cm"], errors="coerce")
        missed_sum_rows.append(
            {
                "model": mname, "seed": 2026, "n_low_shd_pos": int(len(sub_t)),
                "single_component": int((sub_t["n_positive_components"] == 1).sum()),
                "multi_component": int((sub_t["n_positive_components"] >= 2).sum()),
                "lvef_median": float(lvef_v.median()) if lvef_v.notna().any() else None,
                "lvef_q25": float(lvef_v.quantile(0.25)) if lvef_v.notna().any() else None,
                "lvef_q75": float(lvef_v.quantile(0.75)) if lvef_v.notna().any() else None,
                "lvef_min": float(lvef_v.min()) if lvef_v.notna().any() else None,
                "lvef_lt_35": int((lvef_v < 35.0).sum()),
                "lvwt_median": float(lvwt_v.median()) if lvwt_v.notna().any() else None,
                "lvwt_gte_1_6": int((lvwt_v >= 1.6).sum()),
                **{f"cnt_{l}": int(test_labels[low_pos, li].sum()) for li, l in enumerate(COMP_LABELS)},
                "disclosure": "Retrospective high-risk/low-score case characterization; not prospective evidence for safely deferring echocardiography.",
            }
        )
    if args.export_restricted_row_detail:
        _write_csv(out_dir / "23_low_risk_missed_cases_detail.csv", missed_detail_rows)
    _write_csv(out_dir / "24_low_risk_missed_severity_summary.csv", missed_sum_rows)

    # ---- 25-26: P2 scaling curve & H2 (§9) ----
    p2_dir = runs_dir / "p2_scaling"
    p2_cache: dict[tuple[int, str], dict[str, Any]] = {}
    p2_rows, h2_rows = [], []
    if p2_dir.exists():
        for pct in (1, 5, 10, 25):
            for mname in ("ECGFounder-FT", "DGRNet", "ECGFounder-Frozen"):
                plist = [np.load(p2_dir / f"{pct}pct_{mname}_seed{s}" / "test_probs.npy") for s in SEEDS]
                res = eval_member_bootstrap(test_labels, plist, pc, sc)
                p2_cache[(pct, mname)] = res
                row, _ = _summarize_model_res(mname, res, 3)
                p2_rows.append({"fraction_pct": pct, **row})
        for mname in ("ECGFounder-FT", "DGRNet", "ECGFounder-Frozen"):
            p2_cache[(100, mname)] = boot_cache[mname]
            row, _ = _summarize_model_res(mname, boot_cache[mname], 3)
            p2_rows.append({"fraction_pct": 100, **row})

        ap_ix = 2 * NUM_LABELS + 1
        for m_gen in ("ECGFounder-FT", "ECGFounder-Frozen"):
            for pct_lo, kind_t, desc in [(5, "h2_scaling", "PRIMARY H2: delta(5%) - delta(100%), L95 > 0 supports H2"), (1, "standard", "Descriptive 1%: delta(1%) - delta(100%)")]:
                # delta(pct) - delta(100%) = [Gen(pct) - DGR(pct)] - [Gen(100) - DGR(100)]
                d_lo = p2_cache[(pct_lo, m_gen)]["boot_combined"][:, ap_ix] - p2_cache[(pct_lo, "DGRNet")]["boot_combined"][:, ap_ix]
                d_100 = p2_cache[(100, m_gen)]["boot_combined"][:, ap_ix] - p2_cache[(100, "DGRNet")]["boot_combined"][:, ap_ix]
                diff_b = d_lo - d_100
                pt_lo = float(p2_cache[(pct_lo, m_gen)]["point_mean"][ap_ix] - p2_cache[(pct_lo, "DGRNet")]["point_mean"][ap_ix])
                pt_100 = float(p2_cache[(100, m_gen)]["point_mean"][ap_ix] - p2_cache[(100, "DGRNet")]["point_mean"][ap_ix])
                dd_pt = pt_lo - pt_100
                ci_h2 = summarize_ci(diff_b)
                verdict = None
                if kind_t == "h2_scaling" and ci_h2["valid_draws"] > 0:
                    verdict = "supported" if ci_h2["ci95_low"] > 0.0 else "not_supported"
                h2_rows.append({"generalist": m_gen, "pct_low": pct_lo, "pct_high": 100, "delta_pct_low": pt_lo, "delta_100": pt_100, "delta_of_deltas": dd_pt, "ci95_low": ci_h2["ci95_low"], "ci95_high": ci_h2["ci95_high"], "valid_draws": ci_h2["valid_draws"], "verdict": verdict, "note": desc})
    _write_csv(out_dir / "25_p2_scaling_curve.csv", p2_rows)
    _write_csv(out_dir / "26_p2_h2_test.csv", h2_rows)

    # ---- 27: Training conditions comparison table (§10.4) ----
    ft_sel = json.loads((runs_dir / "p0_ft_search" / "ft_selection.json").read_text())["selected"]
    rn_sel = json.loads((runs_dir / "p1_random_init_search" / "random_init_selection.json").read_text())["selected"]
    tc_rows = [
        {"model": "DGRNet", "train_subset": "T_expert (100%)", "loss": "unweighted_bce", "weighting": "none", "ranking_weight": 0.0, "ema_decay": 0.995, "waveform_norm": "T_expert_zscore (sample_zscore=false)", "hp_search": "fixed_v5_final", "selection": "val_balanced_score"},
        {"model": "ABL-dil", "train_subset": "T_expert (100%)", "loss": "unweighted_bce", "weighting": "none", "ranking_weight": 0.0, "ema_decay": 0.995, "waveform_norm": "T_expert_zscore (sample_zscore=false)", "hp_search": "n16_options={width:192, dilations:[1,1,1,1]}", "selection": "val_balanced_score"},
        {"model": "ABL-norm", "train_subset": "T_expert (100%)", "loss": "unweighted_bce", "weighting": "none", "ranking_weight": 0.0, "ema_decay": 0.995, "waveform_norm": "T_expert_zscore + sample_zscore=true (whole record)", "hp_search": "single_factor_ablation", "selection": "val_balanced_score"},
        {"model": "ABL-rank", "train_subset": "T_expert (100%)", "loss": "bce + 0.1*pairwise_rank", "weighting": "none", "ranking_weight": 0.1, "ema_decay": 0.995, "waveform_norm": "T_expert_zscore (sample_zscore=false)", "hp_search": "single_factor_ablation", "selection": "val_balanced_score"},
        {"model": "ECGFounder-Frozen", "train_subset": "T_expert (100%)", "loss": "bce + 0.1*pairwise_rank", "weighting": "none", "ranking_weight": 0.1, "ema_decay": 0.0, "waveform_norm": "T_expert_zscore + sample_zscore=true", "hp_search": "fixed_v5_final", "selection": "val_balanced_score"},
        {"model": "ECGFounder-FT", "train_subset": "T_expert (100%)", "loss": "bce + 0.1*pairwise_rank", "weighting": "none", "ranking_weight": 0.1, "ema_decay": ft_sel["ema_decay"], "waveform_norm": "T_expert_zscore + sample_zscore=true", "hp_search": f"seed2026 lr in {{3e-6,1e-5,3e-5,1e-4}} x ema in {{0,0.995}} -> selected lr={ft_sel['backbone_lr']}, ema={ft_sel['ema_decay']}", "selection": "val_balanced_score"},
        {"model": "Net1D-RandomInit", "train_subset": "T_expert (100%)", "loss": "bce + 0.1*pairwise_rank", "weighting": "none", "ranking_weight": 0.1, "ema_decay": rn_sel["ema_decay"], "waveform_norm": "T_expert_zscore + sample_zscore=true", "hp_search": f"seed2026 independent search lr in {{1e-4,3e-4,1e-3}} x ema in {{0,0.995}} -> selected lr={rn_sel['backbone_lr']}, ema={rn_sel['ema_decay']}", "selection": "val_balanced_score"},
        {"model": "GS_ECG / DGRNet_x2", "train_subset": "T_fusion (100%)", "loss": "patient_weighted_bce_cal + grid_alpha", "weighting": "patient_equal", "ranking_weight": 0.0, "ema_decay": "inherited", "waveform_norm": "inherited", "hp_search": "cal_grid + 3 R3.1 variants", "selection": "T_fusion_only"},
        {"model": "Tabular-LR / Tabular-XGBoost", "train_subset": "T_expert (100%, train_subsample_frac=1.0; differs from v5 0.9/full-train)", "loss": "logistic / binary:logistic", "weighting": "balanced / scale_pos_weight", "ranking_weight": 0.0, "ema_decay": "none", "waveform_norm": "tabular_only (6 features)", "hp_search": "fixed_hyperparameters", "selection": "fixed"},
        {"model": "TabularMLP", "train_subset": "T_expert (100%, tabular_only_reader)", "loss": "weighted_bce (pos_weight clipped 1-100)", "weighting": "T_expert pos_weight", "ranking_weight": 0.0, "ema_decay": 0.0, "waveform_norm": "tabular_only (6 features)", "hp_search": "fixed_YAML", "selection": "val_balanced_score"},
        {"model": "CNN1D / CRNN / Transformer / EchoNext-Mini", "train_subset": "T_expert (100%)", "loss": "weighted_bce (pos_weight clipped 1-100)", "weighting": "T_expert pos_weight", "ranking_weight": 0.0, "ema_decay": 0.0, "waveform_norm": "T_expert_zscore (+sample_zscore for EchoNext-Mini)", "hp_search": "fixed_YAML", "selection": "val_balanced_score"},
    ]
    _write_csv(out_dir / "27_training_conditions_comparison.csv", tc_rows)

    # ---- Figures (publication PDF + PNG) ----
    if p2_rows:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        df_p2 = pd.DataFrame(p2_rows)
        for mn, col, mk in [("ECGFounder-FT", "#1f77b4", "o"), ("DGRNet", "#d62728", "s"), ("ECGFounder-Frozen", "#2ca02c", "^")]:
            sub = df_p2[df_p2["model"] == mn].sort_values("fraction_pct")
            ax.plot(sub["fraction_pct"], sub["mean_auprc"], marker=mk, color=col, linewidth=2, label=mn)
            ax.fill_between(sub["fraction_pct"], sub["mean_auprc_ci95_low"], sub["mean_auprc_ci95_high"], color=col, alpha=0.15)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 25, 100])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("Labeled training patients (% of T_expert, log scale)")
        ax.set_ylabel("Macro AUPRC (11 labels, v2 test)")
        ax.set_title("Annotation Scaling Curve (MIMIC-IV-Ext-SHD v2)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_p2_scaling_curve.png", dpi=300)
        fig.savefig(fig_dir / "fig_p2_scaling_curve.pdf")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    df_cb = pd.DataFrame(cal_bin_rows)
    df_cb = df_cb[(df_cb["scope"] == "full_test") & (df_cb["model"].isin(["GS_ECG", "DGRNet_x2", "DGRNet", "ECGFounder-FT"]))]
    for mn, col in [("GS_ECG", "#1b9e77"), ("DGRNet_x2", "#7570b3"), ("DGRNet", "#d95f02"), ("ECGFounder-FT", "#1f77b4")]:
        sub = df_cb[df_cb["model"] == mn].dropna(subset=["mean_pred", "obs_freq"])
        ax.plot(sub["mean_pred"], sub["obs_freq"], marker="o", linewidth=1.8, color=col, label=mn)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
    ax.set_xlabel("Predicted probability (composite SHD)")
    ax.set_ylabel("Observed composite SHD frequency")
    ax.set_title("Reliability Diagram on MIMIC v2 Test (seed2026)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_calibration_reliability.png", dpi=300)
    fig.savefig(fig_dir / "fig_calibration_reliability.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    df_cap = pd.DataFrame(cap_rows)
    df_cap = df_cap[df_cap["label"] == SHD_LABEL]
    for mn, col in [("GS_ECG", "#1b9e77"), ("DGRNet_x2", "#7570b3"), ("DGRNet", "#d95f02"), ("ECGFounder-FT", "#1f77b4"), ("EchoNext-Mini", "#e7298a")]:
        sub = df_cap[df_cap["model"] == mn].sort_values("capacity_pct")
        ax.plot(sub["capacity_pct"], sub["tp_mean"], linewidth=1.8, color=col, label=mn)
    rand_sub = df_cap[df_cap["model"] == "GS_ECG"].sort_values("capacity_pct")
    ax.plot(rand_sub["capacity_pct"], rand_sub["random_tp_expected"], "k:", linewidth=1.3, label="Random referral")
    ax.set_xlabel("Referral capacity (% of v2 test cohort)")
    ax.set_ylabel("Composite SHD cases detected (TP)")
    ax.set_title("Fixed-Capacity Referral Yield (MIMIC v2 Test)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_fixed_capacity_shd.png", dpi=300)
    fig.savefig(fig_dir / "fig_fixed_capacity_shd.pdf")
    plt.close(fig)

    manifest = {
        "completed_london": _now(),
        "test_rows": int(len(test_labels)),
        "beyond_365d_negative_test_count": int(meta_test["link_type"].eq("beyond_365d_negative").sum()),
        "files_sha256": {str(p.relative_to(out_dir)): _sha(p) for p in sorted(out_dir.rglob("*")) if p.is_file()},
    }
    (out_dir / "analysis_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STAGE4_MAIN_ANALYSIS_OK", json.dumps({"out_dir": str(out_dir), "files": len(manifest["files_sha256"])}), flush=True)


if __name__ == "__main__":
    main()
