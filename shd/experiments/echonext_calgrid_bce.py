"""Fixed BCE/ranking, cal_grid, and paired-bootstrap primitives for EchoNext."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F


def bce_ranking_loss(logits, labels, config, pos_weight=None):
    if config.get("kind") != "bce" or pos_weight is not None:
        raise ValueError("This campaign permits unweighted BCE only")
    z, y = logits.float(), labels.float()
    known = torch.isfinite(y) & ((y == 0) | (y == 1))
    safe = torch.where(known, y, torch.zeros_like(y))
    if bool(known.all()):
        base = F.binary_cross_entropy_with_logits(z, y)
    elif bool(known.any()):
        base = F.binary_cross_entropy_with_logits(z, safe, reduction="none")[known].mean()
    else:
        return z.sum() * 0
    coefficient = float(config.get("ranking_weight", 0))
    if coefficient == 0:
        return base
    if coefficient < 0:
        raise ValueError("Negative ranking weight")
    terms = []
    # Composite SHD is last. Every component, including PASP, precedes it.
    for j in range(z.shape[1] - 1):
        positive = z[known[:, j] & (safe[:, j] == 1), j]
        negative = z[known[:, j] & (safe[:, j] == 0), j]
        if positive.numel() and negative.numel():
            terms.append(F.softplus(negative[None, :] - positive[:, None]).mean())
    ranking = torch.stack(terms).mean() if terms else z.sum() * 0
    return base + coefficient * ranking


def equal_patient_weights(patient_ids):
    ids = np.asarray(patient_ids)
    if ids.ndim != 1 or not len(ids):
        raise ValueError("Expected nonempty patient vector")
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse].astype(np.float64)
    return weights / weights.sum()


def grid_alpha(labels, generalist, specialist, weights, penalty=0.01):
    y, a, s = [np.asarray(x, np.float64) for x in (labels, generalist, specialist)]
    w = np.asarray(weights, np.float64)
    if y.shape != a.shape or y.shape != s.shape or w.shape != (len(y),):
        raise ValueError("Mismatched fusion arrays")
    if not np.isfinite(a).all() or not np.isfinite(s).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Invalid fusion probabilities or weights")
    grid = np.linspace(0, 1, 11)
    alpha, scores, exceptions = [], [], []
    for j in range(y.shape[1]):
        valid = np.isfinite(y[:, j]) & np.isin(y[:, j], [0, 1]) & (w > 0)
        if len(np.unique(y[valid, j])) < 2:
            alpha.append(0.5)
            scores.append([None] * len(grid))
            exceptions.append(j)
            continue
        values = []
        for value in grid:
            p = value * a[valid, j] + (1 - value) * s[valid, j]
            score = 0.5 * (average_precision_score(y[valid, j], p, sample_weight=w[valid])
                           + roc_auc_score(y[valid, j], p, sample_weight=w[valid]))
            values.append(float(score - penalty * (value - 0.5) ** 2))
        alpha.append(float(grid[np.argmax(values)]))
        scores.append(values)
    return np.asarray(alpha), {"grid": grid.tolist(), "scores": scores,
                               "single_class_fallback_label_indices": exceptions}


def select_main(rows, anchor=("EG04", "ES03"), tolerance=1e-12):
    candidates = [dict(row) for row in rows]
    anchors = [r for r in candidates if (r["generalist"], r["specialist"]) == anchor]
    if len(anchors) != 1:
        raise ValueError("Exactly one native R0 anchor is required")
    reference = anchors[0]
    for row in candidates:
        ap, auc = float(row["validation_macro_ap"]), float(row["validation_macro_auroc"])
        if not np.isfinite([ap, auc]).all():
            raise ValueError("Nonfinite validation metric")
        row["balanced_score"] = 0.5 * (ap + auc)
        row["feasible_both_macro"] = (ap >= reference["validation_macro_ap"] - tolerance
                                       and auc >= reference["validation_macro_auroc"] - tolerance)
    ranking = sorted(candidates, key=lambda r: (not r["feasible_both_macro"], -r["balanced_score"],
                     (r["generalist"], r["specialist"]) != anchor, -r["validation_macro_ap"],
                     r["generalist"], r["specialist"]))
    best = ranking[0]
    base_score = 0.5 * (reference["validation_macro_ap"] + reference["validation_macro_auroc"])
    if best["balanced_score"] <= base_score + tolerance:
        best = next(r for r in ranking if (r["generalist"], r["specialist"]) == anchor)
    return best, ranking


def rank_cache(labels, probabilities):
    y, p = np.asarray(labels), np.asarray(probabilities)
    if y.shape != p.shape or not np.isfinite(p).all():
        raise ValueError("Invalid paired metric inputs")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Bootstrap requires the fixed complete binary cohort")
    cache = []
    for j in range(y.shape[1]):
        order = np.argsort(-p[:, j], kind="stable")
        q = p[order, j]
        ends = np.r_[np.flatnonzero(q[:-1] != q[1:]), len(q) - 1]
        cache.append((order, y[order, j].astype(np.int32), ends))
    return cache


def weighted_label_metrics(cache, counts):
    """Exact AP and AUROC of bootstrap draws, including tied scores and empty classes."""
    weights = np.asarray(counts)
    if weights.ndim == 1:
        weights = weights[None]
    values = []
    for order, target, ends in cache:
        w = weights[:, order]
        tp = np.cumsum(w * target, axis=1, dtype=np.float64)[:, ends]
        total = np.cumsum(w, axis=1, dtype=np.float64)[:, ends]
        positive, negative = tp[:, -1], total[:, -1] - tp[:, -1]
        dp = np.diff(tp, axis=1, prepend=0)
        dn = np.diff(total - tp, axis=1, prepend=0)
        precision = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
        ap = np.divide(np.sum(dp * precision, axis=1), positive,
                       out=np.full(len(weights), np.nan), where=positive > 0)
        auc = np.divide(np.sum(dn * (tp - 0.5 * dp), axis=1), positive * negative,
                        out=np.full(len(weights), np.nan), where=(positive > 0) & (negative > 0))
        values.append(np.stack([auc, ap], axis=-1))
    return np.stack(values, axis=1)


OVERALL_METRICS = ("macro_auroc", "macro_ap", "shd_auroc", "shd_ap",
                   "component11_macro_auroc", "component11_macro_ap")


def summarize_labels(values):
    # Ordinary mean propagates undefined label draws instead of dropping a label.
    a = np.asarray(values)
    return np.concatenate([a.mean(axis=-2), a[..., -1, :], a[..., :-1, :].mean(axis=-2)], axis=-1)
