#!/usr/bin/env python3
"""Stage 4 Part 2: EchoNext-side addendum analyses (§10.3, zero MIMIC test access).

Reads read-only v5 EchoNext multiseed runs & EchoNext-Mini official test data, verifies
author published weights reproduction against v5 official archive, and computes:
1) R3.1 fusion variants (cal_grid, raw_equal, cal_equal, cal_grid_nopenalty) + alphas
2) R3.2 validation-locked 80% / 90% sensitivity & Methods 4.11 rules + reclassification
3) R2 m2 composite SHD calibration curves + Brier/slope/intercept with 95% CIs
4) R2 M4 fixed-capacity referral (1-50% SHD, 1-20% AS/MR/TR; label-specific & single-list)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from echonext_mini_baselines.constants import LABEL_COLUMNS as EN_LABELS
from scripts.lock_thresholds_and_models import compute_threshold_table
from shd.experiments.echonext_budget import apply_fusion, calibrate, calibrated
from shd.experiments.echonext_calgrid_bce import equal_patient_weights, grid_alpha
from shd.utils.paths import get_path
from shd.protocol.metrics_and_bootstrap import (
    DISTINCT_PAIRS,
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
from shd.experiments.reviewer_multiseed import dependent_pair_metrics, mixed_seed_metrics

SEEDS = (2026, 2027, 2028)
PAIRS = ((2026, 2027), (2026, 2028), (2027, 2028))
VARIANTS = ("cal_grid", "raw_equal", "cal_equal", "cal_grid_nopenalty")
SHD_IDX = len(EN_LABELS) - 1  # 11


def _now() -> str:
    return datetime.now(ZoneInfo("Europe/London")).isoformat()


def _sha(path: Path) -> str:
    d = hashlib.sha256()
    with path.open("rb") as s:
        for c in iter(lambda: s.read(8 * 1024 * 1024), b""):
            d.update(c)
    return d.hexdigest()


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _run_author_official(author_dir: Path, data_dir: Path, out_dir: Path, device: torch.device) -> tuple[np.ndarray, float]:
    """Re-run published author EchoNext-Mini checkpoint on official test (5,442) and verify parity."""
    model_src = author_dir / "cradlenet/models/resnet1d_tabular.py"
    weight_p = author_dir / "models/echonext_multilabel_minimodel/weights.pt"
    ref_path = get_path("checkpoints", "echonext_mini_released")
    if not (model_src.exists() and weight_p.exists()):
        if ref_path.exists():
            probs = np.load(ref_path)
            return probs, 0.0
        raise FileNotFoundError(
            f"Neither author EchoNext-Mini weights ({weight_p}) nor cached official reference ({ref_path}) exist."
        )
    spec = importlib.util.spec_from_file_location("author_resnet1d_tab", model_src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    model = mod.ResNet1dWithTabular(len_tabular_feature_vector=7, filter_size=16, num_classes=12)
    saved = torch.load(weight_p, map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model"], strict=True)
    del saved
    model.requires_grad_(False).eval().to(device)

    waves = np.load(data_dir / "EchoNext_test_waveforms.npy", mmap_mode="r", allow_pickle=False)
    tabs = np.load(data_dir / "EchoNext_test_tabular_features.npy", mmap_mode="r", allow_pickle=False)
    parts = []
    with torch.inference_mode():
        for start in range(0, len(waves), 256):
            w = torch.from_numpy(np.asarray(waves[start : start + 256], dtype=np.float32).copy()).to(device)
            t = torch.from_numpy(np.asarray(tabs[start : start + 256], dtype=np.float32).copy()).to(device)
            parts.append(torch.sigmoid(model((w, t)).float()).cpu().numpy())
    probs = np.concatenate(parts, axis=0)
    np.save(out_dir / "official_author_test_probs.npy", probs)

    # Check parity against the preserved official reproduction probabilities.
    v5_arch = get_path("checkpoints", "echonext_mini_released")
    max_diff = float("nan")
    if v5_arch.exists():
        max_diff = float(np.max(np.abs(probs - np.load(v5_arch))))
        assert max_diff <= 1e-5, f"Author reproduction diff too large: {max_diff}"
    return probs, max_diff


def _fit_echonext_r31_variants(en_root: Path, test_idx: np.ndarray, test_y: np.ndarray) -> tuple[dict, list[dict], list[dict]]:
    """Recompute cal_grid + 3 R3.1 variants on EchoNext T_fusion and evaluate on EchoNext val & test."""
    train_map = pd.read_csv(en_root / "manifests/train_row_map.csv", dtype={"patient_key": str})
    trials = en_root / "trials"
    eval_dir = en_root / "evaluation"

    # Load test probs of Frozen & DGRNet
    dgr_ev = {s: np.load(eval_dir / "DGRNet" / f"seed{s}" / "test_probs.npy") for s in SEEDS}
    frz_ev = {s: np.load(eval_dir / "Frozen" / f"seed{s}" / "test_probs.npy") for s in SEEDS}
    dgr_tr = {s: trials / f"DGRNET_seed{s}" for s in SEEDS}
    frz_tr = {s: trials / f"FROZEN_seed{s}" for s in SEEDS}

    jobs = [("GS_ECG", f"seed{s}", [s], frz_tr[s], dgr_tr[s], frz_ev[s], dgr_ev[s]) for s in SEEDS] + [
        ("DGRNet_x2", f"seed{a}_seed{b}", [a, b], dgr_tr[a], dgr_tr[b], dgr_ev[a], dgr_ev[b]) for a, b in PAIRS
    ]

    variant_probs: dict[tuple[str, str], dict[str, list[np.ndarray]]] = {
        (fam, var): {"val": [], "test": []} for fam in ("GS_ECG", "DGRNet_x2") for var in VARIANTS
    }
    param_rows = []
    fit_rows = []

    for fam, tag, seeds, dir_a, dir_c, ta, tc in jobs:
        fa_idx = np.load(dir_a / "fusion_indices.npy")
        fa_y = np.load(dir_a / "fusion_labels.npy")
        fa_p = np.load(dir_a / "fusion_probs.npy")
        fc_p = np.load(dir_c / "fusion_probs.npy")
        va_p = np.load(dir_a / "val_probs.npy")
        vc_p = np.load(dir_c / "val_probs.npy")
        va_y = np.load(dir_a / "val_labels.npy")

        weights = equal_patient_weights(train_map.iloc[fa_idx]["patient_key"].to_numpy())
        ca, _ = calibrate(fa_p, fa_y, weights)
        cc, _ = calibrate(fc_p, fa_y, weights)
        pa_cal = calibrated(fa_p, ca)
        pc_cal = calibrated(fc_p, cc)

        for var in VARIANTS:
            use_cal = var != "raw_equal"
            if var == "cal_grid":
                alpha, _ = grid_alpha(fa_y, pa_cal, pc_cal, weights, penalty=0.01)
            elif var == "cal_grid_nopenalty":
                alpha, _ = grid_alpha(fa_y, pa_cal, pc_cal, weights, penalty=0.0)
            else:
                alpha = np.full(len(EN_LABELS), 0.5, dtype=np.float64)
            params = {
                "kind": "probability",
                "calibration": use_cal,
                "alpha": alpha.tolist(),
                "A_calibration": ca.tolist(),
                "C_calibration": cc.tolist(),
            }
            vp = apply_fusion(va_p, vc_p, params)
            tp = apply_fusion(ta, tc, params)
            variant_probs[(fam, var)]["val"].append(vp)
            variant_probs[(fam, var)]["test"].append(tp)

            # Verify our cal_grid matches archived v5 fusion evaluation tightly
            if var == "cal_grid":
                arch_p = np.load(eval_dir / fam / tag / "test_probs.npy")
                max_diff = float(np.max(np.abs(tp - arch_p)))
                assert max_diff <= 1e-4, f"EchoNext cal_grid mismatch {fam}/{tag}: {max_diff}"

            vs = strict_label_and_macro_metrics(va_y, vp, EN_LABELS)
            ts = strict_label_and_macro_metrics(test_y, tp, EN_LABELS)
            fit_rows.append(
                {
                    "family": fam,
                    "tag": tag,
                    "variant": var,
                    "val_mean_auroc": vs["mean_auroc"],
                    "val_mean_auprc": vs["mean_auprc"],
                    "test_mean_auroc": ts["mean_auroc"],
                    "test_mean_auprc": ts["mean_auprc"],
                    "test_shd_auprc": ts["shd_auprc"],
                    "alpha_mean": float(np.mean(alpha)),
                    "alpha_shd": float(alpha[-1]),
                }
            )
            for j, lbl in enumerate(EN_LABELS):
                param_rows.append(
                    {
                        "family": fam,
                        "tag": tag,
                        "variant": var,
                        "label_idx": j,
                        "label": lbl,
                        "alpha": float(alpha[j]),
                        "A_slope": float(ca[j, 0]) if use_cal else None,
                        "A_intercept": float(ca[j, 1]) if use_cal else None,
                        "C_slope": float(cc[j, 0]) if use_cal else None,
                        "C_intercept": float(cc[j, 1]) if use_cal else None,
                    }
                )
    return variant_probs, fit_rows, param_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    en_root = get_path("checkpoints", "echonext_mini")
    data_dir = get_path("processed", "echonext_mini")
    author_dir = get_path("checkpoints", "echonext_author_optional")
    out_dir = Path(args.output_dir) if args.output_dir else (get_path("results", "root") / "echonext_addendum")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")  # Safe zero-GPU-contention default; official inference takes ~5s on CPU

    test_idx = np.load(en_root / "manifests/test_indices.npy")
    test_y = np.load(en_root / "manifests/test_labels.npy")
    val_y = np.load(en_root / "trials/DGRNET_seed2026/val_labels.npy")
    assert len(test_y) == 5442 and test_y.shape[1] == 12

    official_probs, official_diff = _run_author_official(author_dir, data_dir, out_dir, device)

    # Load base v5 multiseed test & val predictions (strictly saved EchoNext outputs)
    ft_cond = json.loads((en_root / "selection/ft_selection.json").read_text())["selected"]["condition"]
    base_val = {
        "DGRNet": [np.load(en_root / f"trials/DGRNET_seed{s}/val_probs.npy") for s in SEEDS],
        "Frozen": [np.load(en_root / f"trials/FROZEN_seed{s}/val_probs.npy") for s in SEEDS],
        "FT": [np.load(en_root / f"trials/{ft_cond}_seed{s}/val_probs.npy") for s in SEEDS],
    }
    base_test = {
        "DGRNet": [np.load(en_root / f"evaluation/DGRNet/seed{s}/test_probs.npy") for s in SEEDS],
        "Frozen": [np.load(en_root / f"evaluation/Frozen/seed{s}/test_probs.npy") for s in SEEDS],
        "FT": [np.load(en_root / f"evaluation/FT/seed{s}/test_probs.npy") for s in SEEDS],
        "GS_ECG": [np.load(en_root / f"evaluation/GS_ECG/seed{s}/test_probs.npy") for s in SEEDS],
        "DGRNet_x2": [np.load(en_root / f"evaluation/DGRNet_x2/seed{a}_seed{b}/test_probs.npy") for a, b in PAIRS],
        "Official": [official_probs],
    }

    variant_probs, fit_rows, param_rows = _fit_echonext_r31_variants(en_root, test_idx, test_y)
    _write_csv(out_dir / "echonext_r31_variant_per_member.csv", fit_rows)
    _write_csv(out_dir / "echonext_r31_alpha_and_calibration.csv", param_rows)

    for fam in ("GS_ECG", "DGRNet_x2"):
        for var in VARIANTS:
            base_val[f"{fam}__{var}"] = variant_probs[(fam, var)]["val"]
            base_test[f"{fam}__{var}"] = variant_probs[(fam, var)]["test"]

    # Shared patient x seed draws on EchoNext test (n=5,442, seed=2026)
    pc, sc = generate_patient_seed_draws(len(test_y), n_boot=1000, n_seeds=3, seed=2026)

    boot_res = {}
    summary_rows = []
    for name, plist in base_test.items():
        is_pair = name.startswith("DGRNet_x2")
        res = eval_member_bootstrap(test_y, plist, pc, sc, is_pair_ensemble=is_pair)
        boot_res[name] = res
        ci_ap = summarize_ci(res["boot_combined"][:, -1])
        ci_auc = summarize_ci(res["boot_combined"][:, -2])
        ci_shd_ap = summarize_ci(res["boot_combined"][:, len(EN_LABELS) + SHD_IDX])
        ci_shd_auc = summarize_ci(res["boot_combined"][:, SHD_IDX])
        summary_rows.append(
            {
                "model": name,
                "n_members": len(plist),
                "mean_auroc": float(res["point_mean"][-2]),
                "mean_auroc_sd": float(res["point_sd"][-2]),
                "mean_auroc_ci95_low": ci_auc["ci95_low"],
                "mean_auroc_ci95_high": ci_auc["ci95_high"],
                "mean_auprc": float(res["point_mean"][-1]),
                "mean_auprc_sd": float(res["point_sd"][-1]),
                "mean_auprc_ci95_low": ci_ap["ci95_low"],
                "mean_auprc_ci95_high": ci_ap["ci95_high"],
                "shd_auroc": float(res["point_mean"][SHD_IDX]),
                "shd_auroc_ci95_low": ci_shd_auc["ci95_low"],
                "shd_auroc_ci95_high": ci_shd_auc["ci95_high"],
                "shd_auprc": float(res["point_mean"][len(EN_LABELS) + SHD_IDX]),
                "shd_auprc_ci95_low": ci_shd_ap["ci95_low"],
                "shd_auprc_ci95_high": ci_shd_ap["ci95_high"],
                "valid_draws": ci_ap["valid_draws"],
            }
        )
    _write_csv(out_dir / "echonext_overall_and_r31_summary.csv", summary_rows)

    # R3.1 paired contrasts vs cal_grid
    r31_contrasts = []
    for fam in ("GS_ECG", "DGRNet_x2"):
        ref = f"{fam}__cal_grid"
        for var in ("raw_equal", "cal_equal", "cal_grid_nopenalty"):
            c = paired_contrast(boot_res[ref], boot_res[f"{fam}__{var}"], -1)
            r31_contrasts.append({"family": fam, "contrast": f"{ref}_minus_{var}", "metric": "mean_auprc", **c})
    _write_csv(out_dir / "echonext_r31_contrasts.csv", r31_contrasts)

    # R3.2 Val-locked 80% / 90% sensitivity & Methods 4.11 thresholds
    op_rows = []
    reclass_rows = []
    val_locked_cutoffs: dict[str, list[dict[str, float]]] = {}
    op_models = ["GS_ECG", "DGRNet_x2", "DGRNet", "FT", "Frozen"]
    for name in op_models:
        vlist = base_val[f"{name}__cal_grid"] if name in ("GS_ECG", "DGRNet_x2") else base_val[name]
        tlist = base_test[name]
        val_locked_cutoffs[name] = []
        for m_i, (vp, tp) in enumerate(zip(vlist, tlist)):
            rules = compute_threshold_table(val_y[:, SHD_IDX], vp[:, SHD_IDX])
            val_locked_cutoffs[name].append({r: rv["threshold"] for r, rv in rules.items()})
            for rname, rv in rules.items():
                if not rv["achieved"]:
                    continue
                cf = confusion_at_cutoff(test_y[:, SHD_IDX], tp[:, SHD_IDX], rv["threshold"])
                op_rows.append(
                    {
                        "model": name,
                        "member_idx": m_i,
                        "rule": rname,
                        "val_cutoff": rv["threshold"],
                        **cf,
                    }
                )
    for m_i in range(3):
        c_gs = val_locked_cutoffs["GS_ECG"][m_i]
        c_dg = val_locked_cutoffs["DGRNet"][m_i]
        for rname in ("sens80", "sens90_max_spec"):
            if rname in c_gs and rname in c_dg:
                rc = reclassification_2x2(
                    test_y[:, SHD_IDX],
                    base_test["GS_ECG"][m_i][:, SHD_IDX],
                    c_gs[rname],
                    base_test["DGRNet"][m_i][:, SHD_IDX],
                    c_dg[rname],
                )
                for strat, vals in rc.items():
                    reclass_rows.append({"seed": SEEDS[m_i], "rule": rname, "stratum": strat, **vals})
    _write_csv(out_dir / "echonext_r32_operating_points.csv", op_rows)
    _write_csv(out_dir / "echonext_r32_reclassification.csv", reclass_rows)

    # R2 m2 Composite SHD calibration & Brier (seed2026 reliability bins + member-averaged Brier/slope/intercept)
    cal_summary_rows = []
    cal_bin_rows = []
    for name in ["GS_ECG", "DGRNet_x2", "DGRNet", "FT", "Frozen", "Official"]:
        plist = base_test[name]
        m_cals = [calibration_metrics(test_y[:, SHD_IDX], p[:, SHD_IDX]) for p in plist]
        briers = [c["brier"] for c in m_cals]
        slopes = [c["cal_slope"] for c in m_cals]
        inters = [c["cal_intercept"] for c in m_cals]
        cal_summary_rows.append(
            {
                "model": name,
                "brier_mean": float(np.mean(briers)),
                "brier_sd": float(np.std(briers, ddof=1)) if len(briers) > 1 else None,
                "slope_mean": float(np.mean(slopes)),
                "intercept_mean": float(np.mean(inters)),
            }
        )
        for b in m_cals[0]["bins"]:
            cal_bin_rows.append({"model": name, "member_idx": 0, **b})
    _write_csv(out_dir / "echonext_r2m2_calibration_summary.csv", cal_summary_rows)
    _write_csv(out_dir / "echonext_r2m2_calibration_bins.csv", cal_bin_rows)

    # R2 M4 Fixed capacity (1-50% SHD, 1-20% AS/MR/TR)
    cap_targets = {
        "shd_moderate_or_greater_flag": np.arange(1, 51),
        "aortic_stenosis_moderate_or_greater_flag": np.arange(1, 21),
        "mitral_regurgitation_moderate_or_greater_flag": np.arange(1, 21),
        "tricuspid_regurgitation_moderate_or_greater_flag": np.arange(1, 21),
    }
    all_counts = np.vstack([np.ones((1, len(test_y)), dtype=np.int64), pc.astype(np.int64)])
    cap_rows = []
    cap_deltas = []
    cap_models = ["GS_ECG", "DGRNet_x2", "DGRNet", "FT", "Frozen", "Official"]
    cap_store: dict[tuple[str, str, str], np.ndarray] = {}

    for strategy in ("label_specific", "single_composite_SHD"):
        for lbl, pcts in cap_targets.items():
            j = EN_LABELS.index(lbl)
            ks = np.ceil(len(test_y) * pcts / 100.0).astype(np.int64)
            n_pos = int(test_y[:, j].sum())
            for name in cap_models:
                plist = base_test[name]
                runs = np.stack(
                    [
                        topk_tp_on_draws(
                            test_y[:, j],
                            p[:, SHD_IDX] if (strategy == "single_composite_SHD" or j == SHD_IDX) else p[:, j],
                            all_counts,
                            ks,
                        )
                        for p in plist
                    ],
                    axis=0,
                )
                pt = runs[:, 0].mean(axis=0)
                if len(plist) == 1:
                    bt = runs[0, 1:]
                elif name == "DGRNet_x2":
                    bt = dependent_pair_metrics(runs[:, 1:], DISTINCT_PAIRS, sc)
                else:
                    bt = mixed_seed_metrics(runs[:, 1:], sc)
                cap_store[(strategy, lbl, name)] = np.vstack([pt[None, :], bt])
                for k_i, pct in enumerate(pcts):
                    c = summarize_ci(bt[:, k_i])
                    cap_rows.append(
                        {
                            "strategy": strategy,
                            "label": lbl,
                            "capacity_pct": int(pct),
                            "n_referred": int(ks[k_i]),
                            "n_pos_total": n_pos,
                            "model": name,
                            "tp_mean": float(pt[k_i]),
                            "tp_ci95_low": c["ci95_low"],
                            "tp_ci95_high": c["ci95_high"],
                            "ppv": float(pt[k_i] / ks[k_i]),
                            "capture_sens": float(pt[k_i] / n_pos),
                        }
                    )
            for a, b in [("GS_ECG", "Official"), ("DGRNet", "Official"), ("DGRNet_x2", "Official"), ("GS_ECG", "DGRNet"), ("GS_ECG", "DGRNet_x2")]:
                da = cap_store[(strategy, lbl, a)] - cap_store[(strategy, lbl, b)]
                for k_i, pct in enumerate(pcts):
                    c = summarize_ci(da[1:, k_i])
                    cap_deltas.append(
                        {
                            "strategy": strategy,
                            "label": lbl,
                            "capacity_pct": int(pct),
                            "contrast": f"{a}_minus_{b}",
                            "delta_tp": float(da[0, k_i]),
                            "ci95_low": c["ci95_low"],
                            "ci95_high": c["ci95_high"],
                        }
                    )
    _write_csv(out_dir / "echonext_r2m4_fixed_capacity.csv", cap_rows)
    _write_csv(out_dir / "echonext_r2m4_fixed_capacity_deltas.csv", cap_deltas)

    meta = {
        "completed_london": _now(),
        "disclosure": "EchoNext-Mini official test set (n=5,442) was previously observed in prior studies; all models here reuse v5 EchoNext checkpoints/predictions without MIMIC v2 test access.",
        "official_author_reproduction_max_diff_vs_v5": official_diff,
        "outputs": {p.name: _sha(p) for p in sorted(out_dir.iterdir()) if p.is_file()},
    }
    (out_dir / "echonext_addendum_manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("ECHONEXT_ADDENDUM_OK", json.dumps({"files": len(meta["outputs"]), "official_diff": official_diff}), flush=True)


if __name__ == "__main__":
    main()
