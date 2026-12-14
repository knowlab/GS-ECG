"""Evaluation metric utilities for multi-label MIMIC-SHD experiments."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    label_names: list[str],
) -> dict[str, float]:
    """Per-label AUROC and AUPRC, skipping labels with fewer than 2 unique values."""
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
    """Compute macro-average AUROC/AUPRC across all labels that have valid scores."""
    aurocs = [metrics[f"{n}_auroc"] for n in label_names if not np.isnan(metrics.get(f"{n}_auroc", float("nan")))]
    auprcs = [metrics[f"{n}_auprc"] for n in label_names if not np.isnan(metrics.get(f"{n}_auprc", float("nan")))]
    summary = dict(metrics)
    summary["mean_auroc"] = float(np.mean(aurocs)) if aurocs else float("nan")
    summary["mean_auprc"] = float(np.mean(auprcs)) if auprcs else float("nan")
    summary["balanced_score"] = 0.5 * (summary["mean_auprc"] + summary["mean_auroc"])
    return summary


def checkpoint_score(
    summary: dict[str, float], monitor: str, *, shd_label: str, loss: float | None = None,
) -> float:
    """Return the validation objective shared by checkpointing and early stopping."""
    metric_keys = {
        "val_mean_auroc": "mean_auroc",
        "val_mean_auprc": "mean_auprc",
        "val_shd_auroc": f"{shd_label}_auroc",
        "val_shd_auprc": f"{shd_label}_auprc",
        "val_balanced_score": "balanced_score",
    }
    if monitor == "val_loss":
        if loss is None:
            raise ValueError("val_loss requires a validation loss")
        score = -float(loss)
    elif monitor in metric_keys:
        score = float(summary[metric_keys[monitor]])
    else:
        raise ValueError(f"Unknown validation monitor: {monitor}")
    if not np.isfinite(score):
        raise ValueError(f"Invalid validation selection score for {monitor}: {score}")
    return score


def threshold_metrics_at_0_5(
    labels: np.ndarray,
    probs: np.ndarray,
    label_names: list[str],
) -> dict[str, float]:
    """Threshold-dependent metrics (F1, precision, recall) at p=0.5."""
    from sklearn.metrics import f1_score, precision_score, recall_score

    preds = (probs >= 0.5).astype(np.float32)
    metrics: dict[str, float] = {}
    for i, name in enumerate(label_names):
        y_true = labels[:, i]
        y_pred = preds[:, i]
        finite = np.isfinite(y_true)
        y_true = y_true[finite].astype(int)
        y_pred = y_pred[finite].astype(int)
        if len(y_true) < 2 or len(np.unique(y_true)) < 2:
            for key in ("f1", "precision", "recall"):
                metrics[f"{name}_{key}"] = float("nan")
            continue
        metrics[f"{name}_f1"] = float(f1_score(y_true, y_pred, zero_division=0))
        metrics[f"{name}_precision"] = float(precision_score(y_true, y_pred, zero_division=0))
        metrics[f"{name}_recall"] = float(recall_score(y_true, y_pred, zero_division=0))
    return metrics
