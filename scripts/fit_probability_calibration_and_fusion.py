#!/usr/bin/env python3
"""Fit P0 GS-ECG and DGRNetx2 fusions (primary cal_grid + 3 R3.1 variants) on T_fusion only."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shd.constants import LABEL_COLUMNS
from shd.experiments.echonext_budget import apply_fusion, calibrate, calibrated
from shd.experiments.echonext_calgrid_bce import equal_patient_weights, grid_alpha
from shd.utils.paths import get_path
from shd.protocol.dataset import metrics_v6

SEEDS = (2026, 2027, 2028)
DGR_PAIRS = ((2026, 2027), (2026, 2028), (2027, 2028))
VARIANTS = ("cal_grid", "raw_equal", "cal_equal", "cal_grid_nopenalty")


def _now() -> str:
    return datetime.now(ZoneInfo("Europe/London")).isoformat()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _load_member(folder: Path, split: str) -> dict[str, np.ndarray]:
    return {
        k: np.load(folder / f"{split}_{k}.npy")
        for k in ("indices", "labels", "probs")
    }


def main() -> None:
    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    m_dir = runs_dir / "manifests"
    core_dir = runs_dir / "p0_core"
    fus_root = runs_dir / "p0_fusion"
    fus_root.mkdir(parents=True, exist_ok=True)

    train_map = pd.read_csv(m_dir / "train_row_map.csv", dtype={"patient_key": str})

    jobs = []
    for s in SEEDS:
        jobs.append(
            (
                "GS_ECG",
                f"seed{s}",
                [s],
                core_dir / f"ECGFounder-Frozen_seed{s}",
                core_dir / f"DGRNet_seed{s}",
            )
        )
    for s1, s2 in DGR_PAIRS:
        jobs.append(
            (
                "DGRNet_x2",
                f"seed{s1}_seed{s2}",
                [s1, s2],
                core_dir / f"DGRNet_seed{s1}",
                core_dir / f"DGRNet_seed{s2}",
            )
        )

    summary_rows = []
    param_rows = []

    for family, tag, seeds, dir_a, dir_c in jobs:
        af = _load_member(dir_a, "fusion")
        cf = _load_member(dir_c, "fusion")
        av = _load_member(dir_a, "val")
        cv = _load_member(dir_c, "val")

        np.testing.assert_array_equal(af["indices"], cf["indices"])
        np.testing.assert_array_equal(af["labels"], cf["labels"])
        np.testing.assert_array_equal(av["indices"], cv["indices"])
        np.testing.assert_array_equal(av["labels"], cv["labels"])
        assert len(af["indices"]) == 28606 and len(av["indices"]) == 7603

        done_a = json.loads((dir_a / "completed.json").read_text(encoding="utf-8"))
        done_c = json.loads((dir_c / "completed.json").read_text(encoding="utf-8"))
        assert done_a["passed"] and done_c["passed"]

        weights = equal_patient_weights(train_map.iloc[af["indices"]]["patient_key"].to_numpy())
        ca, audit_a = calibrate(af["probs"], af["labels"], weights)
        cc, audit_c = calibrate(cf["probs"], cf["labels"], weights)
        assert audit_a["converged"] and audit_c["converged"]

        pa_cal = calibrated(af["probs"], ca)
        pc_cal = calibrated(cf["probs"], cc)
        y_fus = af["labels"]

        for variant in VARIANTS:
            out = fus_root / family / tag / variant
            out.mkdir(parents=True, exist_ok=True)
            use_cal = variant != "raw_equal"
            if variant == "cal_grid":
                alpha, grid_audit = grid_alpha(y_fus, pa_cal, pc_cal, weights, penalty=0.01)
                penalty = 0.01
            elif variant == "cal_grid_nopenalty":
                alpha, grid_audit = grid_alpha(y_fus, pa_cal, pc_cal, weights, penalty=0.0)
                penalty = 0.0
            else:
                alpha = np.full(len(LABEL_COLUMNS), 0.5, dtype=np.float64)
                grid_audit = None
                penalty = None

            params = {
                "kind": "probability",
                "family": family,
                "tag": tag,
                "seeds": seeds,
                "variant": variant,
                "calibration": use_cal,
                "penalty": penalty,
                "alpha": alpha.tolist(),
                "A": {
                    "condition": done_a["condition"],
                    "seed": done_a["seed"],
                    "folder": str(dir_a),
                    "checkpoint_sha256": done_a["checkpoint_sha256"],
                },
                "C": {
                    "condition": done_c["condition"],
                    "seed": done_c["seed"],
                    "folder": str(dir_c),
                    "checkpoint_sha256": done_c["checkpoint_sha256"],
                },
                "A_calibration": ca.tolist(),
                "C_calibration": cc.tolist(),
                "calibration_audit": {"A": audit_a, "C": audit_c},
                "grid_audit": grid_audit,
                "fit_subset": "T_fusion",
                "fit_rows": int(len(y_fus)),
                "fit_patients": int(train_map.iloc[af["indices"]]["patient_key"].nunique()),
                "patient_equal_fit_weights": True,
                "validation_used_to_fit_coefficients": False,
                "test_used": False,
                "created_london": _now(),
            }
            model_json = out / "model.json"
            _write_json(model_json, params)

            val_probs = apply_fusion(av["probs"], cv["probs"], params)
            assert np.isfinite(val_probs).all()
            np.save(out / "val_indices.npy", av["indices"])
            np.save(out / "val_labels.npy", av["labels"])
            np.save(out / "val_probs.npy", val_probs)
            val_sum = metrics_v6(av["labels"], val_probs)
            _write_json(out / "val_summary.json", val_sum)

            comp = {
                "passed": True,
                "family": family,
                "tag": tag,
                "seeds": seeds,
                "variant": variant,
                "model_sha256": _sha(model_json),
                "validation_macro_ap": float(val_sum["mean_auprc"]),
                "validation_macro_auroc": float(val_sum["mean_auroc"]),
                "validation_balanced_score": float(val_sum["balanced_score"]),
                "test_evaluated": False,
                "finished_london": _now(),
            }
            _write_json(out / "completed.json", comp)
            summary_rows.append(
                {
                    "family": family,
                    "tag": tag,
                    "variant": variant,
                    "val_macro_ap": val_sum["mean_auprc"],
                    "val_macro_auroc": val_sum["mean_auroc"],
                    "val_balanced_score": val_sum["balanced_score"],
                    "alpha_mean": float(np.mean(alpha)),
                    "alpha_shd": float(alpha[-1]),
                    "model_sha256": comp["model_sha256"],
                }
            )
            for j, lbl in enumerate(LABEL_COLUMNS):
                param_rows.append(
                    {
                        "family": family,
                        "tag": tag,
                        "variant": variant,
                        "label_idx": j,
                        "label": lbl,
                        "alpha": float(alpha[j]),
                        "A_slope": float(ca[j, 0]) if use_cal else None,
                        "A_intercept": float(ca[j, 1]) if use_cal else None,
                        "C_slope": float(cc[j, 0]) if use_cal else None,
                        "C_intercept": float(cc[j, 1]) if use_cal else None,
                    }
                )

    with (fus_root / "fusion_val_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    with (fus_root / "all_fusion_parameters.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(param_rows[0].keys()))
        w.writeheader()
        w.writerows(param_rows)

    print(json.dumps({"fusions_completed": len(summary_rows)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
