#!/usr/bin/env python3
"""Summarize standalone EchoNext-Mini baseline runs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from echonext_mini_baselines.constants import SHD_LABEL
from shd.utils.paths import get_path


def read_seed_run(run_dir: Path) -> dict | None:
    metrics_path = run_dir / "test_metrics.csv"
    if not metrics_path.exists():
        return None
    metrics = pd.read_csv(metrics_path)
    shd = metrics.loc[metrics["label"] == SHD_LABEL]
    row = {
        "experiment": run_dir.parent.name,
        "seed": int(run_dir.name.replace("seed", "")),
        "run_dir": str(run_dir),
        "test_mean_auroc": metrics["auroc"].mean(),
        "test_mean_auprc": metrics["auprc"].mean(),
        "test_shd_auroc": float(shd["auroc"].iloc[0]) if len(shd) else float("nan"),
        "test_shd_auprc": float(shd["auprc"].iloc[0]) if len(shd) else float("nan"),
    }
    history_path = run_dir / "metrics_history.csv"
    if history_path.exists():
        history = pd.read_csv(history_path)
        if len(history):
            row["epochs_ran"] = int(history["epoch"].max())
            row["best_epoch"] = int(history.loc[history["best_score"].idxmax(), "epoch"])
            row["best_val_mean_auprc"] = float(history["val_mean_auprc"].max())
            row["best_val_shd_auprc"] = float(history[f"val_{SHD_LABEL}_auprc"].max())
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=get_path("checkpoints", "echonext_mini") / "baselines")
    parser.add_argument("--output", type=Path, default=get_path("results", "full_scale_benchmark") / "echonext_mini_baselines_summary.csv")
    args = parser.parse_args()

    rows = []
    if args.run_root.exists():
        for exp_dir in sorted(args.run_root.iterdir()):
            if not exp_dir.is_dir() or exp_dir.name.startswith("_"):
                continue
            for seed_dir in sorted(exp_dir.glob("seed*")):
                row = read_seed_run(seed_dir)
                if row is not None:
                    rows.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        pd.DataFrame().to_csv(args.output, index=False)
        print(f"No completed runs found under {args.run_root}")
        return

    seed_df = pd.DataFrame(rows).sort_values(["experiment", "seed"])
    seed_df.to_csv(args.output.with_name("echonext_mini_baselines_all_labels_seed_metrics.csv"), index=False)

    metric_cols = [
        "test_mean_auroc",
        "test_mean_auprc",
        "test_shd_auroc",
        "test_shd_auprc",
        "epochs_ran",
        "best_epoch",
        "best_val_mean_auprc",
        "best_val_shd_auprc",
    ]
    agg_spec = {
        "n": ("seed", "count"),
        "seeds": ("seed", lambda s: ",".join(str(int(v)) for v in sorted(s))),
    }
    for col in metric_cols:
        if col in seed_df:
            agg_spec[f"{col}_mean"] = (col, "mean")
            agg_spec[f"{col}_sd"] = (col, "std")
    summary = seed_df.groupby("experiment").agg(**agg_spec).reset_index()
    summary = summary.sort_values("test_mean_auprc_mean", ascending=False)
    summary.to_csv(args.output, index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
