"""Metrics for EchoNext-Mini multi-label baselines."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_metrics(labels: np.ndarray, probs: np.ndarray, label_names: list[str]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for i, name in enumerate(label_names):
        y_true = labels[:, i]
        y_score = probs[:, i]
        finite = np.isfinite(y_true) & np.isfinite(y_score)
        y_true = y_true[finite]
        y_score = y_score[finite]
        if len(y_true) < 2 or len(np.unique(y_true)) < 2:
            metrics[f"{name}_auroc"] = float("nan")
            metrics[f"{name}_auprc"] = float("nan")
            continue
        metrics[f"{name}_auroc"] = float(roc_auc_score(y_true, y_score))
        metrics[f"{name}_auprc"] = float(average_precision_score(y_true, y_score))
    return metrics


def metric_summary(metrics: dict[str, float], label_names: list[str]) -> dict[str, float]:
    aurocs = [
        metrics[f"{name}_auroc"]
        for name in label_names
        if not np.isnan(metrics.get(f"{name}_auroc", float("nan")))
    ]
    auprcs = [
        metrics[f"{name}_auprc"]
        for name in label_names
        if not np.isnan(metrics.get(f"{name}_auprc", float("nan")))
    ]
    summary = {
        **metrics,
        "mean_auroc": float(np.mean(aurocs)) if aurocs else float("nan"),
        "mean_auprc": float(np.mean(auprcs)) if auprcs else float("nan"),
    }
    summary["balanced_score"] = 0.5 * (summary["mean_auprc"] + summary["mean_auroc"])
    return summary
