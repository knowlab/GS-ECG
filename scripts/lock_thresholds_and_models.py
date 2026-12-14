#!/usr/bin/env python3
"""Stage 3: Select validation-only thresholds & lock all Stage 2 artifacts into MODEL_LOCK.json."""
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

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shd.constants import LABEL_COLUMNS, SHD_LABEL, SHD_LABEL_IDX
from shd.data.test_guard import verify_test_locks
from shd.utils.paths import get_path


def _now_london() -> str:
    return datetime.now(ZoneInfo("Europe/London")).isoformat()


def _sha256_file(path: Path) -> str:
    d = hashlib.sha256()
    with path.open("rb") as s:
        for chunk in iter(lambda: s.read(8 * 1024 * 1024), b""):
            d.update(chunk)
    return d.hexdigest()


def _rel(path: Path) -> str:
    return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))


def compute_threshold_table(y: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """Compute exact metrics across all unique finite probability thresholds."""
    y_b = np.asarray(y > 0.5, dtype=bool)
    p = np.asarray(probs, dtype=np.float64)
    n = len(y_b)
    n_pos = int(y_b.sum())
    n_neg = n - n_pos
    assert n_pos > 0 and n_neg > 0

    order = np.argsort(-p, kind="mergesort")
    p_sorted = p[order]
    y_sorted = y_b[order]

    tp_cum = np.cumsum(y_sorted, dtype=np.int64)
    fp_cum = np.cumsum(~y_sorted, dtype=np.int64)

    # Keep only the last index for each distinct score value so `probs >= t` matches exact counts.
    is_last = np.empty(n, dtype=bool)
    is_last[:-1] = p_sorted[:-1] != p_sorted[1:]
    is_last[-1] = True
    idx = np.flatnonzero(is_last)

    thr = p_sorted[idx]
    tp = tp_cum[idx].astype(np.float64)
    fp = fp_cum[idx].astype(np.float64)
    fn = n_pos - tp
    tn = n_neg - fp
    n_ref = tp + fp
    n_non_ref = tn + fn

    sens = tp / n_pos
    spec = tn / n_neg
    fpr = fp / n_neg
    ref = n_ref / float(n)
    ppv = np.where(n_ref > 0, tp / np.maximum(n_ref, 1.0), np.nan)
    npv = np.where(n_non_ref > 0, tn / np.maximum(n_non_ref, 1.0), np.nan)
    youden = sens + spec - 1.0

    def _entry(i: int, *, achieved: bool = True, note: str | None = None) -> dict[str, Any]:
        return {
            "achieved": bool(achieved),
            "threshold": float(thr[i]),
            "val_sensitivity": float(sens[i]),
            "val_specificity": float(spec[i]),
            "val_referral_fraction": float(ref[i]),
            "val_ppv": None if np.isnan(ppv[i]) else float(ppv[i]),
            "val_npv": None if np.isnan(npv[i]) else float(npv[i]),
            "val_youden": float(youden[i]),
            "note": note,
        }

    rules: dict[str, dict[str, Any]] = {}

    # (0) Sensitivity >= 0.80: highest probability threshold (lowest referral / highest specificity)
    c80 = np.flatnonzero(sens >= 0.80 - 1e-12)
    if len(c80) > 0:
        best = min(c80, key=lambda i: (fpr[i], -thr[i]))
        rules["sens80"] = _entry(int(best))
    else:
        rules["sens80"] = _entry(int(np.argmax(sens)), achieved=False, note="sens80_not_reached")

    # (1) Methods 4.11 Rule 1 (T_low): lowest referral fraction achieving NPV >= 0.90
    c_npv90 = np.flatnonzero(np.isfinite(npv) & (npv >= 0.90 - 1e-12))
    if len(c_npv90) > 0:
        best = min(c_npv90, key=lambda i: (ref[i], -thr[i]))
        rules["npv90_min_referral"] = _entry(int(best))
    else:
        best = int(np.nanargmax(npv))
        rules["npv90_min_referral"] = _entry(best, achieved=False, note="npv90_not_reached")

    # (2) Methods 4.11 Rule 2 (& §7.2): highest specificity achieving sensitivity >= 0.90
    c90 = np.flatnonzero(sens >= 0.90 - 1e-12)
    if len(c90) > 0:
        best = min(c90, key=lambda i: (fpr[i], -thr[i]))
        rules["sens90_max_spec"] = _entry(int(best))
    else:
        rules["sens90_max_spec"] = _entry(int(np.argmax(sens)), achieved=False, note="sens90_not_reached")

    # (3) Methods 4.11 Rule 3: maximum Youden index
    best_y = max(range(len(thr)), key=lambda i: (youden[i], thr[i]))
    rules["youden_max"] = _entry(int(best_y))

    # (4) Methods 4.11 Rule 4: referral fraction closest to 0.30 (lower preferred if equidistant)
    best_c30 = min(range(len(thr)), key=lambda i: (round(abs(ref[i] - 0.30), 12), ref[i] > 0.30, -thr[i]))
    rules["capacity30"] = _entry(int(best_c30))

    # (5) Methods 4.11 Rule 5 (T_high): highest sensitivity achieving PPV >= 0.90
    c_ppv90 = np.flatnonzero(np.isfinite(ppv) & (ppv >= 0.90 - 1e-12))
    if len(c_ppv90) > 0:
        best = max(c_ppv90, key=lambda i: (sens[i], thr[i]))
        rules["ppv90_max_sens"] = _entry(int(best))
    else:
        best = int(np.nanargmax(ppv))
        rules["ppv90_max_sens"] = _entry(best, achieved=False, note="ppv90_not_reached")

    return rules


def _discover_models(runs_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    models: list[dict[str, Any]] = []
    fusions: list[dict[str, Any]] = []

    for sub in ("p0_core", "p0_ft_search", "p0_baselines", "p1_random_init_search", "p1_ablations", "p2_scaling"):
        root = runs_dir / sub
        if not root.exists():
            continue
        for comp in sorted(root.glob("*/completed.json")):
            rdir = comp.parent
            info = json.loads(comp.read_text(encoding="utf-8"))
            if not info.get("passed"):
                raise RuntimeError(f"Incomplete Stage 2 run found: {rdir}")
            ckpt = rdir / ("model.joblib" if (rdir / "model.joblib").exists() else "best_model.pt")
            cfg_p = rdir / "config.json"
            val_p = rdir / "val_probs.npy"
            val_s = rdir / "val_summary.json"
            models.append(
                {
                    "group": sub,
                    "name": rdir.name,
                    "model_type": info["model_type"],
                    "condition": info.get("condition", info["model_type"]),
                    "seed": int(info["seed"]),
                    "run_dir": _rel(rdir),
                    "path": _rel(ckpt),
                    "sha256": _sha256_file(ckpt),
                    "config_path": _rel(cfg_p),
                    "config_sha256": _sha256_file(cfg_p),
                    "val_probs_path": _rel(val_p),
                    "val_probs_sha256": _sha256_file(val_p),
                    "val_summary_path": _rel(val_s),
                }
            )

    fus_root = runs_dir / "p0_fusion"
    for comp in sorted(fus_root.rglob("completed.json")):
        fdir = comp.parent
        info = json.loads(comp.read_text(encoding="utf-8"))
        if not info.get("passed"):
            raise RuntimeError(f"Incomplete Stage 2 fusion found: {fdir}")
        mp = fdir / "model.json"
        vp = fdir / "val_probs.npy"
        fusions.append(
            {
                "name": str(fdir.relative_to(fus_root)),
                "family": info["family"],
                "variant": info["variant"],
                "pair_id": info.get("pair_id", info["tag"]),
                "run_dir": _rel(fdir),
                "path": _rel(mp),
                "sha256": _sha256_file(mp),
                "val_probs_path": _rel(vp),
                "val_probs_sha256": _sha256_file(vp),
            }
        )
    return models, fusions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Compute thresholds without writing MODEL_LOCK.json")
    args = parser.parse_args()

    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    locks_dir = get_path("checkpoints", "governance_locks")
    locks_dir.mkdir(parents=True, exist_ok=True)
    plan_lock_path = locks_dir / "ANALYSIS_PLAN_LOCK.json"
    if not plan_lock_path.exists():
        bundled_plan = PROJECT_ROOT / "manifests" / "analysis_plan_lock.json"
        if bundled_plan.exists():
            plan_lock_path.write_text(bundled_plan.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            raise RuntimeError(f"Missing {plan_lock_path}")
    repro_path = runs_dir / "stage2_reproduction_check.json"
    if not repro_path.exists():
        raise RuntimeError(f"Missing {repro_path}; run verify_v6_stage2_reproduction.py first")
    repro = json.loads(repro_path.read_text(encoding="utf-8"))
    if not repro.get("all_passed"):
        raise RuntimeError("Stage 2 reproduction check did not pass")

    m_dir = runs_dir / "manifests"
    val_labels = np.load(m_dir / "val_labels.npy")
    val_idx = np.load(m_dir / "val_indices.npy")
    y_shd = val_labels[val_idx, SHD_LABEL_IDX]

    models, fusions = _discover_models(runs_dir)

    thresh_entries: list[dict[str, Any]] = []
    thresh_rows: list[dict[str, Any]] = []
    for item in models + fusions:
        vp = PROJECT_ROOT / item["val_probs_path"]
        probs = np.load(vp)
        assert probs.shape == (len(y_shd), len(LABEL_COLUMNS)), f"Bad val_probs shape {probs.shape} at {vp}"
        assert np.isfinite(probs).all(), f"Nonfinite val_probs at {vp}"
        rules = compute_threshold_table(y_shd, probs[:, SHD_LABEL_IDX])
        entry = {
            "category": "fusion" if "family" in item else "model",
            "id": item["name"] if "family" not in item else f"fusion/{item['name']}",
            "group": item.get("group", "p0_fusion"),
            "seed": item.get("seed"),
            "pair_id": item.get("pair_id"),
            "variant": item.get("variant"),
            "rules": rules,
        }
        thresh_entries.append(entry)
        for rname, rvals in rules.items():
            thresh_rows.append(
                {
                    "id": entry["id"],
                    "category": entry["category"],
                    "group": entry["group"],
                    "rule": rname,
                    **rvals,
                }
            )

    thresh_doc = {
        "created_london": _now_london(),
        "selection_split": "val",
        "target_label": SHD_LABEL,
        "val_samples": int(len(y_shd)),
        "val_shd_positives": int((y_shd > 0.5).sum()),
        "test_accessed": False,
        "count": len(thresh_entries),
        "items": thresh_entries,
    }
    thresh_path = runs_dir / "thresholds.json"
    thresh_path.write_text(json.dumps(thresh_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    csv_path = runs_dir / "thresholds_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(thresh_rows[0].keys()))
        w.writeheader()
        w.writerows(thresh_rows)

    print(f"Saved validation-locked thresholds ({len(thresh_entries)} models/fusions) -> {thresh_path}", flush=True)
    if args.dry_run:
        return

    model_lock_path = locks_dir / "MODEL_LOCK.json"
    if model_lock_path.exists():
        raise RuntimeError(f"Refusing to overwrite existing {model_lock_path}")

    plan_doc = json.loads(plan_lock_path.read_text(encoding="utf-8"))
    manifests_to_lock = []
    for fn in ("normalization_stats.json", "SHA256SUMS", "scaling_subsets_summary.json"):
        p = m_dir / fn
        manifests_to_lock.append({"path": _rel(p), "sha256": _sha256_file(p)})

    lock_doc = {
        "locked": True,
        "locked_london": _now_london(),
        "stage": "stage3_model_and_threshold_lock",
        "analysis_plan": plan_doc["analysis_plan"],
        "analysis_plan_lock": {"path": _rel(plan_lock_path), "sha256": _sha256_file(plan_lock_path)},
        "stage2_reproduction_check": {"path": _rel(repro_path), "sha256": _sha256_file(repro_path)},
        "thresholds": [{"path": _rel(thresh_path), "sha256": _sha256_file(thresh_path)}],
        "manifests": manifests_to_lock,
        "checkpoints": models,
        "fusions": fusions,
        "counts": {"models": len(models), "fusions": len(fusions), "threshold_entries": len(thresh_entries)},
    }
    model_lock_path.write_text(json.dumps(lock_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    verified = verify_test_locks(locks_dir)
    print("MODEL_LOCK_CREATED_AND_VERIFIED:", json.dumps(verified), flush=True)


if __name__ == "__main__":
    main()
