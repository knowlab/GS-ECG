"""Core evaluation, fixed-denominator macro metrics, joint patient x seed bootstrap,
calibration, operating-point reclassification, Bayes prevalence scenarios, and hypothesis tests.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from shd.constants import LABEL_COLUMNS, SHD_LABEL_IDX
from shd.experiments.reviewer_multiseed import dependent_pair_metrics, mixed_seed_metrics

DISTINCT_PAIRS = ((0, 1), (0, 2), (1, 2))


def strict_label_and_macro_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    label_names: list[str] = LABEL_COLUMNS,
) -> dict[str, Any]:
    """Per-label AUROC/AUPRC with strict fixed-denominator macro averages.

    Per ANALYSIS_PLAN_v2 §3: if any label has fewer than 2 finite classes, that label's metric
    AND the macro average across the fixed denominator are recorded as NaN (never dropped/zero-filled).
    """
    n_labels = len(label_names)
    aurocs = np.full(n_labels, np.nan, dtype=np.float64)
    auprcs = np.full(n_labels, np.nan, dtype=np.float64)
    n_pos = np.zeros(n_labels, dtype=np.int64)
    n_valid = np.zeros(n_labels, dtype=np.int64)
    missing_pos_labels: list[str] = []

    for j, name in enumerate(label_names):
        yt = labels[:, j]
        yp = probs[:, j]
        m = np.isfinite(yt) & np.isfinite(yp)
        yt_v = (yt[m] > 0.5).astype(np.int64)
        yp_v = yp[m]
        n_valid[j] = int(len(yt_v))
        pos = int(yt_v.sum())
        n_pos[j] = pos
        if len(yt_v) < 2 or pos == 0 or pos == len(yt_v):
            missing_pos_labels.append(name)
            continue
        aurocs[j] = float(roc_auc_score(yt_v, yp_v))
        auprcs[j] = float(average_precision_score(yt_v, yp_v))

    mean_auroc = float(np.mean(aurocs)) if np.all(np.isfinite(aurocs)) else float("nan")
    mean_auprc = float(np.mean(auprcs)) if np.all(np.isfinite(auprcs)) else float("nan")
    return {
        "aurocs": aurocs,
        "auprcs": auprcs,
        "mean_auroc": mean_auroc,
        "mean_auprc": mean_auprc,
        "shd_auroc": float(aurocs[-1]),
        "shd_auprc": float(auprcs[-1]),
        "n_valid": n_valid,
        "n_pos": n_pos,
        "missing_class_labels": missing_pos_labels,
    }


def prepare_ranks(
    labels: np.ndarray,
    probs: np.ndarray,
    label_masks: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray] | None]:
    """Pre-sort predictions per label for O(N) weighted bootstrap metric evaluation."""
    n_labels = labels.shape[1]
    ranks: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = []
    for k in range(n_labels):
        m = np.isfinite(labels[:, k]) & np.isfinite(probs[:, k])
        if label_masks is not None:
            m = m & np.asarray(label_masks[:, k], dtype=bool)
        valid = np.flatnonzero(m)
        if len(valid) < 2:
            ranks.append(None)
            continue
        order = valid[np.argsort(-probs[valid, k], kind="mergesort")]
        scores = probs[order, k]
        ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
        targets = (labels[order, k] > 0.5).astype(np.float64)
        ranks.append((order, targets, ends))
    return ranks


def weighted_rank_metrics(
    ranks: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None],
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return (aurocs, auprcs, mean_auroc, mean_auprc) with fixed denominator == len(ranks)."""
    n_labels = len(ranks)
    aurocs = np.full(n_labels, np.nan, dtype=np.float64)
    auprcs = np.full(n_labels, np.nan, dtype=np.float64)
    for k, entry in enumerate(ranks):
        if entry is None:
            continue
        rows, targets, ends = entry
        w = weights[rows]
        tp = np.cumsum(w * targets)[ends]
        all_counts = np.cumsum(w)[ends]
        positives = float(tp[-1])
        negatives = float(all_counts[-1] - positives)
        if positives <= 0.0 or negatives <= 0.0:
            continue
        precision = np.divide(tp, all_counts, out=np.zeros_like(tp, dtype=np.float64), where=all_counts > 0)
        auprcs[k] = float(np.dot(np.diff(np.r_[0.0, tp]), precision) / positives)
        aurocs[k] = float(np.trapezoid(np.r_[0.0, tp / positives], np.r_[0.0, (all_counts - tp) / negatives]))

    mean_auroc = float(np.mean(aurocs)) if np.all(np.isfinite(aurocs)) else float("nan")
    mean_auprc = float(np.mean(auprcs)) if np.all(np.isfinite(auprcs)) else float("nan")
    return aurocs, auprcs, mean_auroc, mean_auprc


def generate_patient_seed_draws(
    n_patients: int,
    *,
    n_boot: int = 1000,
    n_seeds: int = 3,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Shared joint patient x seed paired bootstrap weights (n_boot, n_patients), (n_boot, n_seeds)."""
    rng = np.random.default_rng(seed)
    patient_counts = np.empty((n_boot, n_patients), dtype=np.float64)
    seed_counts = np.empty((n_boot, n_seeds), dtype=np.int64)
    for b in range(n_boot):
        patient_counts[b] = np.bincount(rng.integers(n_patients, size=n_patients), minlength=n_patients)
        seed_counts[b] = np.bincount(rng.integers(n_seeds, size=n_seeds), minlength=n_seeds)
    return patient_counts, seed_counts


def eval_member_bootstrap(
    labels: np.ndarray,
    probs_list: list[np.ndarray],
    patient_counts: np.ndarray,
    seed_counts: np.ndarray,
    *,
    is_pair_ensemble: bool = False,
    label_masks: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute per-member point estimates & combined bootstrap matrix (n_boot, 2*K + 2).

    Metric columns: [aurocs (K), auprcs (K), mean_auroc, mean_auprc].
    """
    n_members = len(probs_list)
    k_labels = labels.shape[1]
    n_boot = patient_counts.shape[0]
    ones = np.ones(labels.shape[0], dtype=np.float64)

    member_point = np.full((n_members, 2 * k_labels + 2), np.nan, dtype=np.float64)
    member_boot = np.full((n_members, n_boot, 2 * k_labels + 2), np.nan, dtype=np.float64)

    for m_idx, p in enumerate(probs_list):
        ranks = prepare_ranks(labels, p, label_masks=label_masks)
        a_0, p_0, ma_0, mp_0 = weighted_rank_metrics(ranks, ones)
        member_point[m_idx] = np.concatenate([a_0, p_0, [ma_0, mp_0]])
        for b in range(n_boot):
            a_b, p_b, ma_b, mp_b = weighted_rank_metrics(ranks, patient_counts[b])
            member_boot[m_idx, b] = np.concatenate([a_b, p_b, [ma_b, mp_b]])

    if n_members == 1:
        boot_combined = member_boot[0]
    elif is_pair_ensemble:
        assert n_members == len(DISTINCT_PAIRS)
        boot_combined = dependent_pair_metrics(member_boot, DISTINCT_PAIRS, seed_counts)
    else:
        boot_combined = mixed_seed_metrics(member_boot, seed_counts)

    point_mean = np.nanmean(member_point, axis=0) if np.all(np.isfinite(member_point)) else np.mean(member_point, axis=0)
    point_sd = (
        np.std(member_point, axis=0, ddof=1)
        if n_members > 1
        else np.full(2 * k_labels + 2, np.nan, dtype=np.float64)
    )
    return {
        "member_point": member_point,
        "point_mean": point_mean,
        "point_sd": point_sd,
        "boot_combined": boot_combined,
    }


def summarize_ci(values: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    valid = arr[np.isfinite(arr)]
    n_total = int(len(arr))
    n_valid = int(len(valid))
    if n_valid == 0:
        return {
            "ci95_low": None,
            "ci95_high": None,
            "ci90_low": None,
            "ci90_high": None,
            "valid_draws": 0,
            "nan_draws": n_total,
        }
    l95, l90, u90, u95 = np.percentile(valid, [2.5, 5.0, 95.0, 97.5])
    return {
        "ci95_low": float(l95),
        "ci95_high": float(u95),
        "ci90_low": float(l90),
        "ci90_high": float(u90),
        "valid_draws": n_valid,
        "nan_draws": n_total - n_valid,
    }


def paired_contrast(
    res_a: dict[str, Any],
    res_b: dict[str, Any],
    col_idx: int,
    *,
    test_type: str = "standard",
    margin: float | None = None,
) -> dict[str, Any]:
    """Compare A - B cleanly with absolute delta, relative % delta, 90/95% CI, and hypothesis verdicts."""
    pa = float(res_a["point_mean"][col_idx])
    pb = float(res_b["point_mean"][col_idx])
    delta = pa - pb
    rel_pct = (delta / pb * 100.0) if (np.isfinite(pb) and pb != 0.0) else float("nan")
    boot_delta = res_a["boot_combined"][:, col_idx] - res_b["boot_combined"][:, col_idx]
    boot_rel = np.where(
        np.isfinite(res_b["boot_combined"][:, col_idx]) & (res_b["boot_combined"][:, col_idx] != 0.0),
        boot_delta / res_b["boot_combined"][:, col_idx] * 100.0,
        np.nan,
    )
    ci_abs = summarize_ci(boot_delta)
    ci_rel = summarize_ci(boot_rel)

    verdict = None
    if ci_abs["valid_draws"] > 0:
        l95, u95 = ci_abs["ci95_low"], ci_abs["ci95_high"]
        l90, u90 = ci_abs["ci90_low"], ci_abs["ci90_high"]
        if test_type == "equivalence":
            m = 0.005 if margin is None else float(margin)
            eq = (l90 >= -m) and (u90 <= m)
            sup = l95 > 0.0
            inf = u95 < 0.0
            verdict = f"equivalent={eq}; superior={sup}; inferior={inf}"
        elif test_type == "noninferiority":
            m = -0.010 if margin is None else float(margin)
            ni = l95 > m
            sup = l95 > 0.0
            verdict = f"noninferior={ni}; superior={sup}"
        elif test_type == "h1_gap_diff":
            # Gap_A - Gap_B: U95 < 0 -> supported, spans 0 -> unsupported, L95 > 0 -> opposite
            if u95 < 0.0:
                verdict = "supported"
            elif l95 > 0.0:
                verdict = "opposite_direction"
            else:
                verdict = "not_supported"
        elif test_type == "h2_scaling":
            # delta(5%) - delta(100%): L95 > 0 -> supported
            verdict = "supported" if l95 > 0.0 else "not_supported"

    return {
        "a_mean": pa,
        "a_sd": float(res_a["point_sd"][col_idx]),
        "b_mean": pb,
        "b_sd": float(res_b["point_sd"][col_idx]),
        "delta_abs": delta,
        "delta_rel_pct": float(rel_pct),
        "abs_ci95_low": ci_abs["ci95_low"],
        "abs_ci95_high": ci_abs["ci95_high"],
        "abs_ci90_low": ci_abs["ci90_low"],
        "abs_ci90_high": ci_abs["ci90_high"],
        "rel_pct_ci95_low": ci_rel["ci95_low"],
        "rel_pct_ci95_high": ci_rel["ci95_high"],
        "valid_draws": ci_abs["valid_draws"],
        "nan_draws": ci_abs["nan_draws"],
        "verdict": verdict,
    }


def _logit(p: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(c / (1.0 - c))


def calibration_metrics(
    y: np.ndarray,
    probs: np.ndarray,
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Brier score, unpenalized logistic calibration intercept & slope, and 10 equal-width bins."""
    yb = np.asarray(y > 0.5, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    brier = float(brier_score_loss(yb, p))

    lp = _logit(p)
    # Fit calibration slope & intercept: logit(y) ~ intercept + slope * logit(p)
    lr = LogisticRegression(C=1e9, max_iter=1000, solver="lbfgs")
    lr.fit(lp[:, None], yb)
    slope = float(lr.coef_[0, 0])
    intercept = float(lr.intercept_[0])

    # Calibration-in-the-large intercept with fixed slope = 1.0 (offset=lp)
    # Optimize scalar c so mean(sigmoid(lp + c)) == mean(y) via Newton steps
    c = 0.0
    y_mean = float(yb.mean())
    for _ in range(30):
        pc = 1.0 / (1.0 + np.exp(-(lp + c)))
        grad = float(pc.mean() - y_mean)
        hess = float((pc * (1.0 - pc)).mean())
        if hess < 1e-12:
            break
        step = grad / hess
        c -= step
        if abs(step) < 1e-10:
            break
    intercept_at_1 = float(c)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        n_bin = int(mask.sum())
        if n_bin > 0:
            y_bin = yb[mask]
            p_bin = p[mask]
            obs = float(y_bin.mean())
            pred = float(p_bin.mean())
            se = float(np.sqrt(obs * (1.0 - obs) / n_bin))
            # Wilson 95% CI
            z = 1.959963984540054
            denom = 1.0 + z * z / n_bin
            center = (obs + z * z / (2.0 * n_bin)) / denom
            half = z * np.sqrt((obs * (1.0 - obs) + z * z / (4.0 * n_bin)) / n_bin) / denom
            ci_lo, ci_hi = float(max(0.0, center - half)), float(min(1.0, center + half))
        else:
            obs, pred, ci_lo, ci_hi, se = None, None, None, None, None
        bins.append(
            {
                "bin": b + 1,
                "bin_low": lo,
                "bin_high": hi,
                "n": n_bin,
                "n_pos": int(yb[mask].sum()) if n_bin > 0 else 0,
                "mean_pred": pred,
                "obs_freq": obs,
                "obs_se": se,
                "obs_wilson_low": ci_lo,
                "obs_wilson_high": ci_hi,
            }
        )
    return {
        "brier": brier,
        "cal_slope": slope,
        "cal_intercept": intercept,
        "cal_intercept_slope1": intercept_at_1,
        "bins": bins,
    }


def confusion_at_cutoff(y: np.ndarray, probs: np.ndarray, cutoff: float) -> dict[str, Any]:
    yb = np.asarray(y > 0.5, dtype=bool)
    sel = np.asarray(probs, dtype=np.float64) >= float(cutoff)
    tp = int((yb & sel).sum())
    fp = int((~yb & sel).sum())
    fn = int((yb & ~sel).sum())
    tn = int((~yb & ~sel).sum())
    n = len(yb)
    n_ref = tp + fp
    n_non_ref = tn + fn
    return {
        "n": n,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "referred": n_ref,
        "referral_rate": n_ref / n,
        "sensitivity": tp / (tp + fn) if (tp + fn) else float("nan"),
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
        "ppv": tp / n_ref if n_ref else float("nan"),
        "npv": tn / n_non_ref if n_non_ref else float("nan"),
        "nne": n_ref / tp if tp else float("nan"),
    }


def bayes_metrics_from_se_sp(se: np.ndarray | float, sp: np.ndarray | float, p_star: float) -> dict[str, Any]:
    """Propagate (Se, Sp) under fixed target prevalence p* assuming invariant Se & Sp."""
    se_a = np.asarray(se, dtype=np.float64)
    sp_a = np.asarray(sp, dtype=np.float64)
    ref = p_star * se_a + (1.0 - p_star) * (1.0 - sp_a)
    ppv = np.divide(p_star * se_a, ref, out=np.full_like(ref, np.nan), where=ref > 0)
    non_ref = 1.0 - ref
    npv = np.divide((1.0 - p_star) * sp_a, non_ref, out=np.full_like(ref, np.nan), where=non_ref > 0)
    nne = np.divide(1.0, ppv, out=np.full_like(ref, np.nan), where=ppv > 0)
    return {"referral_rate": ref, "ppv": ppv, "npv": npv, "nne": nne}


def reclassification_2x2(
    y: np.ndarray,
    probs_a: np.ndarray,
    cut_a: float,
    probs_b: np.ndarray,
    cut_b: float,
) -> dict[str, Any]:
    """Case-level 2x2 reclassification cross-tab within SHD+ and SHD- strata."""
    yb = np.asarray(y > 0.5, dtype=bool)
    ra = np.asarray(probs_a, dtype=np.float64) >= float(cut_a)
    rb = np.asarray(probs_b, dtype=np.float64) >= float(cut_b)
    out: dict[str, Any] = {}
    for stratum, mask in (("all", np.ones_like(yb, dtype=bool)), ("shd_pos", yb), ("shd_neg", ~yb)):
        m = mask
        both = int((ra[m] & rb[m]).sum())
        only_a = int((ra[m] & ~rb[m]).sum())
        only_b = int((~ra[m] & rb[m]).sum())
        neither = int((~ra[m] & ~rb[m]).sum())
        out[stratum] = {
            "n": int(m.sum()),
            "both_referred": both,
            "only_a_referred": only_a,
            "only_b_referred": only_b,
            "neither_referred": neither,
        }
    return out


def topk_tp_on_draws(
    y: np.ndarray,
    probs: np.ndarray,
    patient_counts: np.ndarray,
    ks: np.ndarray,
) -> np.ndarray:
    """Exact top-k true positives at capacities ks across unweighted + bootstrap draws."""
    order = np.argsort(-np.asarray(probs, dtype=np.float64), kind="mergesort")
    yo = np.asarray(y > 0.5, dtype=np.int64)[order]
    tp_parts = []
    for start in range(0, len(patient_counts), 32):
        w = np.asarray(patient_counts[start : start + 32], dtype=np.int64)[:, order]
        cum_w = np.cumsum(w, axis=1)
        cum_tp = np.cumsum(w * yo, axis=1)
        b_idx = np.array([np.searchsorted(row, ks) for row in cum_w])
        draw_ix = np.arange(len(w))[:, None]
        extra = cum_w[draw_ix, b_idx] - ks
        tp_parts.append(cum_tp[draw_ix, b_idx] - extra * yo[b_idx])
    return np.concatenate(tp_parts, axis=0)

