#!/usr/bin/env python3
"""Verify end-of-Stage-2 validation reproduction across all checkpoints, joblib, and fusions (tol=1e-6)."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shd.experiments.echonext_budget import apply_fusion
from shd.utils.paths import get_path
from shd.protocol.dataset import V6MimicDataset, V6TabularOnlyDataset, make_v6_loader
from shd.protocol.recipes import build_v6_model


@torch.no_grad()
def _reproduce_torch(run_dir: Path, device: torch.device) -> float:
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    mt = cfg["condition"]
    model = build_v6_model(cfg).to(device)
    ckpt = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    del ckpt
    model.requires_grad_(False).eval()

    is_tab = cfg["model"]["backbone"] == "tabular_mlp"
    ds_val = V6TabularOnlyDataset("val") if is_tab else V6MimicDataset("val")
    bs = int(cfg["trainer"]["batch_size"])
    loader = make_v6_loader(ds_val, batch_size=bs, shuffle=False, seed=int(cfg["trainer"]["seed"]), num_workers=0 if is_tab else 2)
    use_amp = device.type == "cuda" and not is_tab
    parts = []
    for _, wave, _, tab in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model((wave.to(device, non_blocking=True), tab.to(device, non_blocking=True)))
            logits = out if isinstance(out, torch.Tensor) else out["logits"]
        parts.append(logits.float().sigmoid().cpu().numpy())
    repro = np.concatenate(parts, axis=0)
    saved = np.load(run_dir / "val_probs.npy")
    diff = float(np.max(np.abs(repro - saved)))
    np.testing.assert_allclose(repro, saved, rtol=0, atol=1e-6)
    return diff


def _reproduce_tabular(run_dir: Path) -> float:
    loaded = joblib.load(run_dir / "model.joblib")
    ds_val = V6TabularOnlyDataset("val")
    x_val = ds_val._tabular[ds_val.rows]
    prev = loaded["prevalences"]
    cols = []
    for j, est in enumerate(loaded["estimators"]):
        if est is None:
            cols.append(np.full(len(x_val), float(prev[j]), dtype=np.float32))
        else:
            cols.append(est.predict_proba(x_val)[:, 1].astype(np.float32))
    repro = np.column_stack(cols)
    saved = np.load(run_dir / "val_probs.npy")
    diff = float(np.max(np.abs(repro - saved)))
    np.testing.assert_allclose(repro, saved, rtol=0, atol=1e-6)
    return diff


def _reproduce_fusion(run_dir: Path) -> float:
    params = json.loads((run_dir / "model.json").read_text(encoding="utf-8"))
    pa = np.load(Path(params["A"]["folder"]) / "val_probs.npy")
    pc = np.load(Path(params["C"]["folder"]) / "val_probs.npy")
    repro = apply_fusion(pa, pc, params)
    saved = np.load(run_dir / "val_probs.npy")
    diff = float(np.max(np.abs(repro - saved)))
    np.testing.assert_allclose(repro, saved, rtol=0, atol=1e-6)
    return diff


def main() -> None:
    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    results = []
    for sub in ("p0_core", "p0_ft_search", "p0_baselines", "p1_random_init_search", "p1_ablations", "p2_scaling"):
        root = runs_dir / sub
        if not root.exists():
            continue
        for comp in sorted(root.glob("*/completed.json")):
            run_dir = comp.parent
            info = json.loads(comp.read_text(encoding="utf-8"))
            assert info.get("passed"), f"Incomplete run: {run_dir}"
            if (run_dir / "model.joblib").exists():
                diff = _reproduce_tabular(run_dir)
                kind = "joblib"
            else:
                use_dev = torch.device("cpu") if info.get("device") == "cpu" else device
                diff = _reproduce_torch(run_dir, use_dev)
                kind = "torch"
            results.append(
                {
                    "group": sub,
                    "run": run_dir.name,
                    "kind": kind,
                    "max_abs_diff": diff,
                    "passed": diff <= 1e-6,
                }
            )
            print(f"[repro] {sub}/{run_dir.name} ({kind}): max_diff={diff:.3e}", flush=True)

    fus_root = runs_dir / "p0_fusion"
    for comp in sorted(fus_root.rglob("completed.json")):
        run_dir = comp.parent
        diff = _reproduce_fusion(run_dir)
        results.append(
            {
                "group": "p0_fusion",
                "run": str(run_dir.relative_to(fus_root)),
                "kind": "fusion",
                "max_abs_diff": diff,
                "passed": diff <= 1e-6,
            }
        )

    max_overall = max((r["max_abs_diff"] for r in results), default=0.0)
    out = {
        "checked_london": datetime.now(ZoneInfo("Europe/London")).isoformat(),
        "total_checked": len(results),
        "all_passed": all(r["passed"] for r in results),
        "max_abs_diff_overall": max_overall,
        "tolerance": 1e-6,
        "test_accessed": False,
        "items": results,
    }
    (runs_dir / "stage2_reproduction_check.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"all_passed": out["all_passed"], "total_checked": len(results), "max_diff": max_overall}), flush=True)


if __name__ == "__main__":
    main()
