#!/usr/bin/env python3
"""Evaluate frozen ECGFounder pretrained 150-class 12SL logits (G150) over DGRNet (S).

Uses exact float64 Proximal-Newton (IRLS + inner quadratic FISTA with adaptive restart
and Armijo backtracking) parallelized across CPU cores, followed by GPU/CPU batched
tie-exact weighted AUROC/AUPRC bootstrap computation.

Strict read-only policy on splits: ONLY T_fusion ("fusion") and val ("val") are allowed.
Test split is NEVER touched or referenced.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import math
import multiprocessing as mp
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STAGE1_CACHE_PATH = Path(
    str(PROJECT_ROOT / "checkpoints" / "mimic_shd_v2_runs" / "knowledge_step1" / "g150_stage1_cache.pkl")
)
ALLOWED_SPLITS = ("fusion", "val")
LABELS = ["LVEF", "LVWT", "AS", "AR", "MR", "TR", "PR", "RV", "EFF", "TRV", "SHD"]
SEEDS = [2026, 2027, 2028]
MIMIC8_COLS = [
    "AF_FLUTTER",
    "LAE",
    "RAE",
    "LBBB_IVCD",
    "RBBB",
    "INFARCT",
    "LVH",
    "LOW_VOLTAGE_STMT",
]
C_GRID = [1e-4, 5e-4, 2e-3, 1e-2, 5e-2, 2e-1, 1.0]
L1_GRID = [0.2, 0.6, 1.0]
EXPECTED_TEST_LOG_SHA256 = "a430086d2bcd81312a66235732f7f58bc6f679eb8786507bd19f5b424951612f"

# Shared read-only globals populated in main before fork() for zero-copy worker sharing
_G_DATA: Dict[str, object] = {}


class TeeLogger:
    """Duplicate stdout to console.txt with immediate flush."""

    def __init__(self, log_path: Path) -> None:
        self._stdout = sys.stdout
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(log_path, "w", encoding="utf-8")

    def write(self, data: str) -> None:
        self._stdout.write(data)
        self._file.write(data)
        if "\n" in data:
            self._stdout.flush()
            self._file.flush()

    def flush(self) -> None:
        self._stdout.flush()
        self._file.flush()

    def close(self) -> None:
        self._file.flush()
        self._file.close()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def prob_to_logit(p: np.ndarray) -> np.ndarray:
    p64 = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p64 / (1.0 - p64))


def weighted_standardize(
    x_tr: np.ndarray,
    w_tr: np.ndarray,
    *x_others: np.ndarray,
) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray, np.ndarray]:
    """Fit patient-weighted mean/std on x_tr (scale=1.0) and transform all arrays."""
    wn = w_tr / np.sum(w_tr)
    mu = np.sum(wn[:, None] * x_tr, axis=0)
    var = np.sum(wn[:, None] * (x_tr - mu) ** 2, axis=0)
    sd = np.maximum(np.sqrt(var), 1e-8)
    z_tr = (x_tr - mu) / sd
    z_others = [(arr - mu) / sd for arr in x_others]
    return z_tr, z_others, mu, sd


def fit_unpenalized_irls(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    max_iter: int = 50,
    tol: float = 1e-12,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Weighted unpenalized logistic regression via exact Newton-Raphson (IRLS)."""
    n, p = x.shape
    x_aug = np.column_stack([np.ones(n, dtype=np.float64), x.astype(np.float64)])
    p_bar = np.clip(np.sum(w * y) / np.sum(w), 1e-6, 1.0 - 1e-6)
    theta = np.zeros(p + 1, dtype=np.float64)
    theta[0] = math.log(p_bar / (1.0 - p_bar))

    for _ in range(max_iter):
        eta = np.clip(x_aug @ theta, -40.0, 40.0)
        prob = 1.0 / (1.0 + np.exp(-eta))
        grad = x_aug.T @ (w * (prob - y))
        wt = w * np.maximum(prob * (1.0 - prob), 1e-12)
        hess = (x_aug.T * wt[None, :]) @ x_aug + 1e-12 * np.eye(p + 1)
        step = np.linalg.solve(hess, grad)
        theta -= step
        if np.max(np.abs(step)) < tol and np.max(np.abs(grad)) < 1e-9 * np.sum(w):
            break

    eta = np.clip(x_aug @ theta, -40.0, 40.0)
    prob = 1.0 / (1.0 + np.exp(-eta))
    wt = w * np.maximum(prob * (1.0 - prob), 1e-12)
    hess = (x_aug.T * wt[None, :]) @ x_aug + 1e-12 * np.eye(p + 1)
    inv_h = np.linalg.inv(hess)
    return float(theta[0]), theta[1:].copy(), inv_h


def predict_proba_linear(x: np.ndarray, b: float, beta: np.ndarray) -> np.ndarray:
    eta = b + x @ beta
    return 1.0 / (1.0 + np.exp(-np.clip(eta, -50.0, 50.0)))


def weighted_log_loss(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    p_clip = np.clip(p, 1e-15, 1.0 - 1e-15)
    loss_i = -(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip))
    return float(np.sum(w * loss_i) / np.sum(w))


def solve_elasticnet_prox_newton(
    z: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    c_val: float,
    l1_ratio: float,
    pen_mask: np.ndarray,
    tol_kkt: float = 1e-5,
    max_outer: int = 80,
    max_inner: int = 1500,
    b_init: float | None = None,
    beta_init: np.ndarray | None = None,
) -> Tuple[float, np.ndarray, float]:
    """Weighted Logistic ElasticNet via Proximal-Newton (IRLS + quadratic FISTA).

    Minimizes:
      sum_i w_i [log(1 + exp(eta_i)) - y_i * eta_i]
      + (1/C) * sum_j pen_mask[j] * (l1_ratio * |beta_j| + 0.5*(1-l1_ratio)*beta_j^2)
    """
    n, p = z.shape
    z_aug = np.column_stack([np.ones(n, dtype=np.float64), z])
    pm_aug = np.concatenate([[0.0], pen_mask])
    l1 = (l1_ratio / c_val) * pm_aug
    l2 = ((1.0 - l1_ratio) / c_val) * pm_aug

    if b_init is None or beta_init is None:
        pbar = np.clip(np.sum(w * y) / np.sum(w), 1e-6, 1.0 - 1e-6)
        theta = np.zeros(p + 1, dtype=np.float64)
        theta[0] = math.log(pbar / (1.0 - pbar))
    else:
        theta = np.concatenate([[b_init], beta_init]).astype(np.float64)

    is_pen = pm_aug > 0.5
    diag_idx = np.diag_indices(p + 1)

    def _obj(th: np.ndarray) -> Tuple[float, np.ndarray]:
        eta = np.clip(z_aug @ th, -50.0, 50.0)
        loss = np.sum(w * (np.logaddexp(0.0, eta) - y * eta))
        reg = np.sum(l1 * np.abs(th) + 0.5 * l2 * th * th)
        return float(loss + reg), eta

    def _kkt(th: np.ndarray, grad_smooth: np.ndarray) -> float:
        v_pos = np.abs(grad_smooth + l1)
        v_neg = np.abs(grad_smooth - l1)
        v_zero = np.maximum(np.abs(grad_smooth) - l1, 0.0)
        pen_v = np.where(th > 0.0, v_pos, np.where(th < 0.0, v_neg, v_zero))
        return float(np.max(np.where(is_pen, pen_v, np.abs(grad_smooth))))

    obj_cur, eta = _obj(theta)
    kkt = float("inf")
    for _outer in range(max_outer):
        prob = 1.0 / (1.0 + np.exp(-eta))
        grad_loss = z_aug.T @ (w * (prob - y))
        kkt = _kkt(theta, grad_loss + l2 * theta)
        if kkt <= tol_kkt:
            return float(theta[0]), theta[1:].copy(), kkt

        wt = w * np.maximum(prob * (1.0 - prob), 1e-10)
        zw = z_aug * np.sqrt(wt)[:, None]
        h_log = zw.T @ zw
        h_log[diag_idx] += 1e-12
        l_q = float(np.linalg.eigvalsh(h_log)[-1]) * 1.01 + 1e-12
        inv_l = 1.0 / l_q

        d = np.zeros(p + 1, dtype=np.float64)
        dv = np.zeros(p + 1, dtype=np.float64)
        t_m = 1.0
        thr = inv_l * l1
        denom = 1.0 + inv_l * l2
        inner_tol = min(1e-7, max(1e-10, 0.02 * kkt))

        for it_in in range(max_inner):
            gdv_log = h_log @ dv + grad_loss
            cand_th = theta + dv - inv_l * gdv_log
            th_new = np.sign(cand_th) * np.maximum(np.abs(cand_th) - thr, 0.0) / denom
            d_new = th_new - theta
            if it_in % 25 == 24:
                g_sub = h_log @ d_new + grad_loss + l2 * th_new
                if _kkt(th_new, g_sub) <= inner_tol:
                    d = d_new
                    break
            if np.dot(dv - d_new, d_new - d) > 0.0:
                t_m = 1.0
                dv = d_new.copy()
            else:
                t_n = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_m * t_m))
                dv = d_new + ((t_m - 1.0) / t_n) * (d_new - d)
                t_m = t_n
            d = d_new

        alpha_ls = 1.0
        th1 = theta + d
        lin_change = float(
            np.dot(grad_loss + l2 * theta, d) + np.sum(l1 * (np.abs(th1) - np.abs(theta)))
        )
        for _ in range(30):
            th_try = theta + alpha_ls * d
            obj_try, eta_try = _obj(th_try)
            if obj_try <= obj_cur + 1e-4 * alpha_ls * lin_change + 1e-12 * max(1.0, abs(obj_cur)):
                theta = th_try
                obj_cur = obj_try
                eta = eta_try
                break
            alpha_ls *= 0.5
        else:
            theta = theta + alpha_ls * d
            obj_cur, eta = _obj(theta)

    prob = 1.0 / (1.0 + np.exp(-eta))
    kkt = _kkt(theta, z_aug.T @ (w * (prob - y)) + l2 * theta)
    return float(theta[0]), theta[1:].copy(), kkt


def solve_grid_warm(
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    pen_mask: np.ndarray,
    tol_kkt: float = 1e-5,
) -> Tuple[List[Tuple[float, float, float, np.ndarray]], float]:
    """Solve all 21 (C, l1_ratio) models warm-starting along ascending C for each l1_ratio."""
    out: Dict[Tuple[float, float], Tuple[float, np.ndarray]] = {}
    max_kkt = 0.0
    for r_v in L1_GRID:
        b_w: float | None = None
        beta_w: np.ndarray | None = None
        for c_v in C_GRID:
            b_w, beta_w, kkt = solve_elasticnet_prox_newton(
                z_tr,
                y_tr,
                w_tr,
                c_v,
                r_v,
                pen_mask,
                tol_kkt=tol_kkt,
                b_init=b_w,
                beta_init=beta_w,
            )
            max_kkt = max(max_kkt, kkt)
            out[(c_v, r_v)] = (b_w, beta_w)
    ordered = [(c_v, r_v, out[(c_v, r_v)][0], out[(c_v, r_v)][1]) for c_v in C_GRID for r_v in L1_GRID]
    return ordered, max_kkt


def _build_feature_arrays(protocol: str, seed_pair: str, label_idx: int, method: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (x_tf, x_va, pen_mask) from shared global arrays."""
    s_seeds_tf = _G_DATA["s_seeds_tf"]
    s_seeds_va = _G_DATA["s_seeds_va"]
    s_bar_tf = _G_DATA["s_bar_tf"]
    s_bar_va = _G_DATA["s_bar_va"]
    gecho_seeds_tf = _G_DATA["gecho_seeds_tf"]
    gecho_seeds_va = _G_DATA["gecho_seeds_va"]
    gecho_bar_tf = _G_DATA["gecho_bar_tf"]
    gecho_bar_va = _G_DATA["gecho_bar_va"]
    g150_tf = _G_DATA["g150_tf"]
    g150_va = _G_DATA["g150_va"]
    m8_tf = _G_DATA["m8_tf"]
    m8_va = _G_DATA["m8_va"]

    if protocol == "main":
        if method == "S_3seeds":
            return (
                s_seeds_tf[:, :, label_idx].T,
                s_seeds_va[:, :, label_idx].T,
                np.ones(3, dtype=np.float64),
            )
        if method == "S_plus_MIMIC8":
            return (
                np.column_stack([s_bar_tf[:, label_idx], m8_tf]),
                np.column_stack([s_bar_va[:, label_idx], m8_va]),
                np.array([0.0] + [1.0] * len(MIMIC8_COLS), dtype=np.float64),
            )
        if method == "S_plus_G150":
            return (
                np.column_stack([s_bar_tf[:, label_idx], g150_tf]),
                np.column_stack([s_bar_va[:, label_idx], g150_va]),
                np.array([0.0] + [1.0] * 150, dtype=np.float64),
            )
        if method == "S_plus_Gecho":
            return (
                np.column_stack([s_bar_tf[:, label_idx], gecho_bar_tf]),
                np.column_stack([s_bar_va[:, label_idx], gecho_bar_va]),
                np.array([0.0] + [1.0] * len(LABELS), dtype=np.float64),
            )
        raise ValueError(method)

    # paired_seed: seed_pair like "0:1"
    k_str, kp_str = seed_pair.split(":")
    k_idx, kp_idx = int(k_str), int(kp_str)
    sk_tf = s_seeds_tf[k_idx, :, label_idx]
    sk_va = s_seeds_va[k_idx, :, label_idx]
    skp_tf = s_seeds_tf[kp_idx, :, label_idx]
    skp_va = s_seeds_va[kp_idx, :, label_idx]
    gk_tf = gecho_seeds_tf[k_idx]
    gk_va = gecho_seeds_va[k_idx]

    if method == "Sk_plus_Sp":
        return (
            np.column_stack([sk_tf, skp_tf]),
            np.column_stack([sk_va, skp_va]),
            np.ones(2, dtype=np.float64),
        )
    if method == "Sk_plus_MIMIC8":
        return (
            np.column_stack([sk_tf, m8_tf]),
            np.column_stack([sk_va, m8_va]),
            np.array([0.0] + [1.0] * len(MIMIC8_COLS), dtype=np.float64),
        )
    if method == "Sk_plus_G150":
        return (
            np.column_stack([sk_tf, g150_tf]),
            np.column_stack([sk_va, g150_va]),
            np.array([0.0] + [1.0] * 150, dtype=np.float64),
        )
    if method == "Sk_plus_Gecho":
        return (
            np.column_stack([sk_tf, gk_tf]),
            np.column_stack([sk_va, gk_va]),
            np.array([0.0] + [1.0] * len(LABELS), dtype=np.float64),
        )
    raise ValueError(method)


def _worker_run_cv(task: Tuple[str, str, int, str]) -> Dict[str, object]:
    """Worker: run 5-fold patient-grouped CV over 21-point grid + full fit for one spec."""
    protocol, seed_pair, label_idx, method = task
    y_tf = _G_DATA["y_tf"][:, label_idx]
    w_tf = _G_DATA["w_tf"]
    folds = _G_DATA["folds_by_label"][label_idx]
    x_tf, x_va, pm = _build_feature_arrays(protocol, seed_pair, label_idx, method)

    grid = [(c_v, r_v) for c_v in C_GRID for r_v in L1_GRID]
    oof_preds = np.empty((len(grid), len(y_tf)), dtype=np.float64)
    max_kkt = 0.0

    for tr_idx, va_idx in folds:
        z_tr, [z_va], _, _ = weighted_standardize(x_tf[tr_idx], w_tf[tr_idx], x_tf[va_idx])
        solved, fold_kkt = solve_grid_warm(z_tr, y_tf[tr_idx], w_tf[tr_idx], pm, tol_kkt=1e-5)
        max_kkt = max(max_kkt, fold_kkt)
        for g_idx, (_c_v, _r_v, b_g, beta_g) in enumerate(solved):
            oof_preds[g_idx, va_idx] = predict_proba_linear(z_va, b_g, beta_g)

    oof_losses = np.array(
        [weighted_log_loss(y_tf, oof_preds[g], w_tf) for g in range(len(grid))],
        dtype=np.float64,
    )
    best_loss = float(np.min(oof_losses))
    best_idx = int(np.where(oof_losses <= best_loss + 1e-10)[0][0])
    best_c, best_r = grid[best_idx]

    z_full, [z_val], _, _ = weighted_standardize(x_tf, w_tf, x_va)
    b_opt, beta_opt, kkt_full = solve_elasticnet_prox_newton(
        z_full, y_tf, w_tf, best_c, best_r, pm, tol_kkt=1e-6, max_outer=100
    )
    max_kkt = max(max_kkt, kkt_full)
    assert max_kkt <= 1e-4, f"KKT exceeded 1e-4 on {task}: {max_kkt}"

    nnz_penalized = int(np.sum(np.abs(beta_opt[pm > 0.5]) > 1e-12))
    eta_val = b_opt + z_val @ beta_opt
    if pm[0] == 0.0 and nnz_penalized == 0 and beta_opt[0] > 0.0:
        # Exact zero-added-feature baseline ranking without affine/sigmoid ULP tie drift
        eta_val = x_va[:, 0].copy()

    p_val = predict_proba_linear(z_val, b_opt, beta_opt)
    p_tf = predict_proba_linear(z_full, b_opt, beta_opt)

    return {
        "protocol": protocol,
        "seed_pair": seed_pair,
        "label_idx": label_idx,
        "method": method,
        "best_c": best_c,
        "best_l1_ratio": best_r,
        "oof_log_loss": float(oof_losses[best_idx]),
        "tf_log_loss": weighted_log_loss(y_tf, p_tf, w_tf),
        "b_opt": b_opt,
        "beta_opt": beta_opt,
        "eta_val": eta_val,
        "p_val": p_val,
        "n_features_total": int(x_tf.shape[1]),
        "n_added_features": int(np.sum(pm > 0.5)),
        "nnz_penalized": nnz_penalized,
        "max_kkt": max_kkt,
    }


def _worker_run_boot_chunk(task: Tuple[int, int, int, float, float, float, np.ndarray]) -> Tuple[int, np.ndarray, float]:
    """Worker: run a chunk of patient-cluster bootstrap refits for S_bar + G150."""
    label_idx, start_b, end_b, best_c, best_r, b_warm, beta_warm = task
    y_tf = _G_DATA["y_tf"][:, label_idx]
    w_tf = _G_DATA["w_tf"]
    inv_fsubj = _G_DATA["inv_fsubj"]
    n_tf_pat = int(_G_DATA["n_tf_pat"])
    base_seed = int(_G_DATA["boot_seed"])
    s_bar_col = _G_DATA["s_bar_tf"][:, label_idx]
    g150_tf = _G_DATA["g150_tf"]

    x_tf = np.column_stack([s_bar_col, g150_tf])
    z_full, _, _, _ = weighted_standardize(x_tf, w_tf)
    pm = np.array([0.0] + [1.0] * 150, dtype=np.float64)

    betas_out = np.empty((end_b - start_b, 150), dtype=np.float64)
    max_kkt = 0.0
    for offset, b_idx in enumerate(range(start_b, end_b)):
        rng = np.random.default_rng(base_seed + label_idx * 10000 + b_idx)
        draws = rng.integers(0, n_tf_pat, size=n_tf_pat)
        counts = np.bincount(draws, minlength=n_tf_pat).astype(np.float64)
        w_b = w_tf * counts[inv_fsubj]
        _, beta_b, kkt_b = solve_elasticnet_prox_newton(
            z_full,
            y_tf,
            w_b,
            best_c,
            best_r,
            pm,
            tol_kkt=1e-5,
            max_outer=100,
            b_init=b_warm,
            beta_init=beta_warm,
        )
        max_kkt = max(max_kkt, kkt_b)
        betas_out[offset] = beta_b[1:]
    assert max_kkt <= 1e-4, f"Bootstrap KKT exceeded 1e-4: label={label_idx} kkt={max_kkt}"
    return start_b, betas_out, max_kkt


def compute_single_statement_ors(
    s_bar_tf: np.ndarray,
    g150_tf: np.ndarray,
    y_tf: np.ndarray,
    w_tf: np.ndarray,
    subject_ids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit Y ~ S_bar + G_m (weighted standardized) for all 150 statements with cluster sandwich SE."""
    n = len(y_tf)
    m = g150_tf.shape[1]
    z_s, _, _, _ = weighted_standardize(s_bar_tf[:, None], w_tf)
    z_g, _, _, _ = weighted_standardize(g150_tf, w_tf)
    z_s_vec = z_s[:, 0]

    _, inv_subj = np.unique(subject_ids, return_inverse=True)
    n_subj = int(inv_subj.max()) + 1
    df_adj = n_subj / max(n_subj - 1, 1)

    betas = np.zeros(m, dtype=np.float64)
    ors = np.ones(m, dtype=np.float64)
    pvals = np.ones(m, dtype=np.float64)

    for j in range(m):
        x2 = np.column_stack([z_s_vec, z_g[:, j]])
        b, beta, inv_h = fit_unpenalized_irls(x2, y_tf, w_tf)
        prob = predict_proba_linear(x2, b, beta)
        x_aug = np.column_stack([np.ones(n, dtype=np.float64), x2])
        u_i = (w_tf * (y_tf - prob))[:, None] * x_aug
        u_c = np.zeros((n_subj, 3), dtype=np.float64)
        np.add.at(u_c, inv_subj, u_i)
        meat = df_adj * (u_c.T @ u_c)
        vcov = inv_h @ meat @ inv_h
        se_g = math.sqrt(max(float(vcov[2, 2]), 1e-30))
        z_stat = float(beta[1]) / se_g
        pval = float(2.0 * norm.sf(abs(z_stat)))
        betas[j] = float(beta[1])
        ors[j] = math.exp(np.clip(beta[1], -20.0, 20.0))
        pvals[j] = pval

    return betas, ors, pvals


def verify_solver_parity_cpu() -> None:
    """Verify Proximal-Newton solver against sklearn ElasticNet saga and masked KKT."""
    rng = np.random.default_rng(12345)
    n_s, p_s = 1200, 25
    latent = rng.normal(size=(n_s, 3))
    x_s = latent @ rng.normal(size=(3, p_s)) + 0.4 * rng.normal(size=(n_s, p_s))
    x_s = (x_s - x_s.mean(axis=0)) / x_s.std(axis=0)
    w_s = rng.uniform(0.1, 1.0, size=n_s)
    logits_true = -0.7 + 1.2 * x_s[:, 0] - 0.8 * x_s[:, 1] + 0.5 * x_s[:, 4]
    y_s = (rng.uniform(size=n_s) < 1.0 / (1.0 + np.exp(-logits_true))).astype(np.float64)

    pairs = [(1e-3, 0.2), (1e-2, 0.6), (1e-1, 1.0), (1.0, 0.2), (1.0, 0.6), (1.0, 1.0)]
    pm_all = np.ones(p_s, dtype=np.float64)
    pm_masked = np.ones(p_s, dtype=np.float64)
    pm_masked[0] = 0.0

    max_coef_diff = 0.0
    max_int_diff_conv = 0.0
    max_obj_excess = -np.inf
    max_kkt_unmasked = 0.0
    max_kkt_masked = 0.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for c_val, r_val in pairs:
            b_pn, beta_pn, kkt_pn = solve_elasticnet_prox_newton(
                x_s, y_s, w_s, c_val, r_val, pm_all, tol_kkt=1e-8
            )
            _, _, kkt_m = solve_elasticnet_prox_newton(
                x_s, y_s, w_s, c_val, r_val, pm_masked, tol_kkt=1e-8
            )
            max_kkt_unmasked = max(max_kkt_unmasked, kkt_pn)
            max_kkt_masked = max(max_kkt_masked, kkt_m)

            clf = LogisticRegression(
                solver="saga",
                C=c_val,
                l1_ratio=r_val,
                fit_intercept=True,
                tol=1e-8,
                max_iter=15000,
                random_state=0,
            )
            clf.fit(x_s, y_s.astype(int), sample_weight=w_s)
            cdiff = float(np.max(np.abs(beta_pn - clf.coef_[0])))
            idiff = float(abs(b_pn - float(clf.intercept_[0])))
            max_coef_diff = max(max_coef_diff, cdiff)

            def _obj(b_v: float, beta_v: np.ndarray) -> float:
                eta_v = b_v + x_s @ beta_v
                loss_v = np.sum(w_s * (np.logaddexp(0.0, eta_v) - y_s * eta_v))
                reg_v = (1.0 / c_val) * (
                    r_val * np.sum(np.abs(beta_v)) + 0.5 * (1.0 - r_val) * np.sum(beta_v * beta_v)
                )
                return float(loss_v + reg_v)

            max_obj_excess = max(
                max_obj_excess,
                _obj(b_pn, beta_pn) - _obj(float(clf.intercept_[0]), clf.coef_[0]),
            )
            eta_sk = float(clf.intercept_[0]) + x_s @ clf.coef_[0]
            gb_sk = float(np.sum(w_s * (1.0 / (1.0 + np.exp(-eta_sk)) - y_s)))
            if abs(gb_sk) < 1e-4:
                max_int_diff_conv = max(max_int_diff_conv, idiff)

    print(
        f"[Parity] ProxNewton vs sklearn saga: max|dCoef|={max_coef_diff:.3e}, "
        f"max|dInt(sk_conv)|={max_int_diff_conv:.3e}, max(obj_pn-obj_sk)={max_obj_excess:.3e}, "
        f"maxKKT_unmasked={max_kkt_unmasked:.3e}, maxKKT_masked={max_kkt_masked:.3e}"
    )
    assert max_coef_diff < 1e-4, max_coef_diff
    assert max_int_diff_conv < 1e-4, max_int_diff_conv
    assert max_obj_excess < 1e-8, max_obj_excess
    assert max_kkt_unmasked < 1e-6, max_kkt_unmasked
    assert max_kkt_masked < 1e-6, max_kkt_masked


def summarize_boot(pt: float, boot_arr: np.ndarray) -> Tuple[float, float, float]:
    lo, hi = np.percentile(boot_arr, [2.5, 97.5])
    return float(pt), float(lo), float(hi)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=str,
        default="reports_v2/knowledge_step1/OUT4_g150_semantic",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--n_val_boot", type=int, default=2000)
    parser.add_argument("--n_tf_boot", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--n_jobs", type=int, default=24)
    parser.add_argument("--reuse_stage1", action="store_true")
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    tee = TeeLogger(out_dir / "console.txt")
    sys.stdout = tee

    t_start = time.time()
    try:
        test_log_path = PROJECT_ROOT / "locks/TEST_ACCESS_LOG.jsonl"
        sha_before = sha256_file(test_log_path)
        assert sha_before == EXPECTED_TEST_LOG_SHA256, f"Unexpected TEST_ACCESS_LOG sha: {sha_before}"
        print(f"TEST_ACCESS_LOG sha256 at start: {sha_before}")
        print(f"Proximal-Newton CPU workers={args.n_jobs}, scale=1.0, metric device={args.device}")
        print(f"C_GRID={C_GRID}, L1_GRID={L1_GRID} ({len(C_GRID) * len(L1_GRID)} points)")

        verify_solver_parity_cpu()

        # Load aligned indices & patient weights
        tf_df = pd.read_csv(PROJECT_ROOT / "runs_v2/knowledge_step1/data/tfusion_ids.csv")
        assert np.array_equal(tf_df["row"].to_numpy(), np.arange(len(tf_df)))
        fsubj = tf_df["subject_id"].to_numpy()
        f_counts = pd.Series(fsubj).value_counts()
        w_tf = np.array((1.0 / pd.Series(fsubj).map(f_counts)).to_numpy(dtype=np.float64), copy=True)
        _, inv_fsubj = np.unique(fsubj, return_inverse=True)
        n_tf_pat = len(np.unique(fsubj))
        assert np.isclose(np.sum(w_tf), float(n_tf_pat)), (np.sum(w_tf), n_tf_pat)

        val_map = pd.read_csv(PROJECT_ROOT / "manifests_v2/val_row_map.csv")
        assert set(val_map["split"].unique()).issubset(set(ALLOWED_SPLITS))
        assert np.array_equal(val_map["row_index_in_split"].to_numpy(), np.arange(len(val_map)))
        vsubj = val_map["subject_id"].to_numpy()
        n_va_pat = len(np.unique(vsubj))
        print(f"T_fusion: {len(tf_df)} ECGs across {n_tf_pat} unique patients (sum w_tf={np.sum(w_tf):.1f})")
        print(f"val:      {len(val_map)} ECGs across {n_va_pat} unique patients")

        y_tf = np.array(
            np.load(PROJECT_ROOT / "runs_v2/p0_core/DGRNet_seed2026/fusion_labels.npy"),
            dtype=np.float64,
            copy=True,
        )
        y_va = np.array(
            np.load(PROJECT_ROOT / "runs_v2/p0_core/DGRNet_seed2026/val_labels.npy"),
            dtype=np.float64,
            copy=True,
        )
        assert y_tf.shape == (len(tf_df), len(LABELS))
        assert y_va.shape == (len(val_map), len(LABELS))

        s_tf_list, s_va_list = [], []
        g_echo_tf_list, g_echo_va_list = [], []
        for s in SEEDS:
            for split_name in ALLOWED_SPLITS:
                assert split_name in ("fusion", "val")
            d_tf_p = np.load(PROJECT_ROOT / f"runs_v2/p0_core/DGRNet_seed{s}/fusion_probs.npy")
            d_va_p = np.load(PROJECT_ROOT / f"runs_v2/p0_core/DGRNet_seed{s}/val_probs.npy")
            d_tf_y = np.load(PROJECT_ROOT / f"runs_v2/p0_core/DGRNet_seed{s}/fusion_labels.npy")
            d_va_y = np.load(PROJECT_ROOT / f"runs_v2/p0_core/DGRNet_seed{s}/val_labels.npy")
            e_tf_p = np.load(PROJECT_ROOT / f"runs_v2/p0_core/ECGFounder-Frozen_seed{s}/fusion_probs.npy")
            e_va_p = np.load(PROJECT_ROOT / f"runs_v2/p0_core/ECGFounder-Frozen_seed{s}/val_probs.npy")
            e_tf_y = np.load(PROJECT_ROOT / f"runs_v2/p0_core/ECGFounder-Frozen_seed{s}/fusion_labels.npy")
            e_va_y = np.load(PROJECT_ROOT / f"runs_v2/p0_core/ECGFounder-Frozen_seed{s}/val_labels.npy")
            assert np.array_equal(d_tf_y.astype(np.float64), y_tf)
            assert np.array_equal(e_tf_y.astype(np.float64), y_tf)
            assert np.array_equal(d_va_y.astype(np.float64), y_va)
            assert np.array_equal(e_va_y.astype(np.float64), y_va)
            s_tf_list.append(prob_to_logit(d_tf_p))
            s_va_list.append(prob_to_logit(d_va_p))
            g_echo_tf_list.append(prob_to_logit(e_tf_p))
            g_echo_va_list.append(prob_to_logit(e_va_p))

        s_seeds_tf = np.stack(s_tf_list, axis=0)
        s_seeds_va = np.stack(s_va_list, axis=0)
        gecho_seeds_tf = np.stack(g_echo_tf_list, axis=0)
        gecho_seeds_va = np.stack(g_echo_va_list, axis=0)
        s_bar_tf = np.mean(s_seeds_tf, axis=0)
        s_bar_va = np.mean(s_seeds_va, axis=0)
        gecho_bar_tf = np.mean(gecho_seeds_tf, axis=0)
        gecho_bar_va = np.mean(gecho_seeds_va, axis=0)

        g150_tf = np.array(
            np.load(PROJECT_ROOT / "runs_v2/knowledge_step1/data/g150_fusion_logits.npy"),
            dtype=np.float64,
            copy=True,
        )
        g150_va = np.array(
            np.load(PROJECT_ROOT / "runs_v2/knowledge_step1/data/g150_val_logits.npy"),
            dtype=np.float64,
            copy=True,
        )
        assert g150_tf.shape == (len(tf_df), 150) and np.all(np.isfinite(g150_tf))
        assert g150_va.shape == (len(val_map), 150) and np.all(np.isfinite(g150_va))

        with open(PROJECT_ROOT / "runs_v2/knowledge_step1/data/ecgfounder_150_tasks.txt", "r", encoding="utf-8") as f:
            tasks150 = [line.strip() for line in f if line.strip()]
        assert len(tasks150) == 150

        mu_raw, sd_raw = g150_tf.mean(axis=0), g150_tf.std(axis=0)
        _, _, mu_w, sd_w = weighted_standardize(g150_tf, w_tf)
        print(
            f"G150 scaler check: max|mu_w - mu_raw|={np.max(np.abs(mu_w - mu_raw)):.4f}, "
            f"max|sd_w - sd_raw|={np.max(np.abs(sd_w - sd_raw)):.4f}, min_sd_w={np.min(sd_w):.4f}"
        )

        strata = pd.read_csv(PROJECT_ROOT / "runs_v2/knowledge_step1/data/strata_v2_broad.csv").set_index("study_id")
        m8_tf = np.array(strata.loc[tf_df["study_id"].to_numpy(), MIMIC8_COLS].to_numpy(), dtype=np.float64, copy=True)
        m8_va = np.array(strata.loc[val_map["ecg_study_id"].to_numpy(), MIMIC8_COLS].to_numpy(), dtype=np.float64, copy=True)
        assert np.all(np.isfinite(m8_tf)) and np.all(np.isfinite(m8_va))
        prev_tf = {c: float(m8_tf[:, i].mean()) for i, c in enumerate(MIMIC8_COLS)}
        prev_va = {c: float(m8_va[:, i].mean()) for i, c in enumerate(MIMIC8_COLS)}
        print(f"MIMIC8 prevalence T_fusion: { {k: round(v, 4) for k, v in prev_tf.items()} }")
        print(f"MIMIC8 prevalence val:      { {k: round(v, 4) for k, v in prev_va.items()} }")

        # Build 5-fold patient-grouped CV splits per label and verify zero subject overlap
        folds_by_label: List[List[Tuple[np.ndarray, np.ndarray]]] = []
        for j, label in enumerate(LABELS):
            sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
            folds = list(sgkf.split(s_bar_tf[:, [j]], y_tf[:, j].astype(int), groups=fsubj))
            for fi, (tr_idx, va_idx) in enumerate(folds):
                overlap = set(fsubj[tr_idx].tolist()) & set(fsubj[va_idx].tolist())
                assert len(overlap) == 0, f"Patient overlap in label={label} fold={fi}"
            folds_by_label.append(folds)

        # Populate read-only globals BEFORE fork() so workers share memory cleanly
        _G_DATA.update(
            {
                "y_tf": y_tf,
                "w_tf": w_tf,
                "inv_fsubj": inv_fsubj,
                "n_tf_pat": n_tf_pat,
                "boot_seed": args.seed,
                "s_seeds_tf": s_seeds_tf,
                "s_seeds_va": s_seeds_va,
                "s_bar_tf": s_bar_tf,
                "s_bar_va": s_bar_va,
                "gecho_seeds_tf": gecho_seeds_tf,
                "gecho_seeds_va": gecho_seeds_va,
                "gecho_bar_tf": gecho_bar_tf,
                "gecho_bar_va": gecho_bar_va,
                "g150_tf": g150_tf,
                "g150_va": g150_va,
                "m8_tf": m8_tf,
                "m8_va": m8_va,
                "folds_by_label": folds_by_label,
            }
        )

        # Build CV tasks with heavy G150 tasks scheduled FIRST to avoid stragglers
        seed_pairs = [(0, 1), (1, 2), (2, 0)]
        heavy_tasks: List[Tuple[str, str, int, str]] = []
        light_tasks: List[Tuple[str, str, int, str]] = []
        for j in range(len(LABELS)):
            heavy_tasks.append(("main", "S_bar", j, "S_plus_G150"))
            for k_idx, kp_idx in seed_pairs:
                heavy_tasks.append(("paired_seed", f"{k_idx}:{kp_idx}", j, "Sk_plus_G150"))
            for mname in ["S_3seeds", "S_plus_MIMIC8", "S_plus_Gecho"]:
                light_tasks.append(("main", "S_bar", j, mname))
            for k_idx, kp_idx in seed_pairs:
                for pname in ["Sk_plus_Sp", "Sk_plus_MIMIC8", "Sk_plus_Gecho"]:
                    light_tasks.append(("paired_seed", f"{k_idx}:{kp_idx}", j, pname))
        all_cv_tasks = heavy_tasks + light_tasks

        t_cv = time.time()
        cv_results: Dict[Tuple[str, str, int, str], Dict[str, object]] = {}
        top10_rows: List[Dict[str, object]] = []
        hyper_rows: List[Dict[str, object]] = []

        if args.reuse_stage1 and STAGE1_CACHE_PATH.exists():
            with open(STAGE1_CACHE_PATH, "rb") as f_cache:
                cache = pickle.load(f_cache)
            cv_results = cache["cv_results"]
            hyper_rows = cache["hyper_rows"]
            top10_rows = cache["top10_rows"]
            print(f"[Stage 1] Reused cached Stage 1 results from {STAGE1_CACHE_PATH} ({len(cv_results)} CVs)")
        else:
            boot_results: Dict[int, np.ndarray] = {}
            fork_ctx = mp.get_context("fork")

            with concurrent.futures.ProcessPoolExecutor(max_workers=args.n_jobs, mp_context=fork_ctx) as pool:
                for res in pool.map(_worker_run_cv, all_cv_tasks):
                    key = (res["protocol"], res["seed_pair"], res["label_idx"], res["method"])
                    cv_results[key] = res
                print(f"[Stage 1a] Completed all {len(all_cv_tasks)} 5-fold CVs in {time.time() - t_cv:.2f}s")

                # Now launch 500 patient-cluster bootstraps per label (11 * 10 chunks = 110 tasks)
                t_boot = time.time()
                chunk_sz = max(1, math.ceil(args.n_tf_boot / 10))
                boot_tasks = []
                for j in range(len(LABELS)):
                    g150_fit = cv_results[("main", "S_bar", j, "S_plus_G150")]
                    for start_b in range(0, args.n_tf_boot, chunk_sz):
                        end_b = min(start_b + chunk_sz, args.n_tf_boot)
                        boot_tasks.append(
                            (
                                j,
                                start_b,
                                end_b,
                                float(g150_fit["best_c"]),
                                float(g150_fit["best_l1_ratio"]),
                                float(g150_fit["b_opt"]),
                                g150_fit["beta_opt"],
                            )
                        )
                boot_chunks_by_label: Dict[int, np.ndarray] = {
                    j: np.empty((args.n_tf_boot, 150), dtype=np.float64) for j in range(len(LABELS))
                }
                max_boot_kkt = 0.0
                for task, (start_b, arr_chunk, kkt_b) in zip(boot_tasks, pool.map(_worker_run_boot_chunk, boot_tasks)):
                    lbl_j = task[0]
                    boot_chunks_by_label[lbl_j][start_b : start_b + len(arr_chunk)] = arr_chunk
                    max_boot_kkt = max(max_boot_kkt, kkt_b)
                boot_results = boot_chunks_by_label
                print(
                    f"[Stage 1b] Completed {len(LABELS)} x {args.n_tf_boot} T_fusion bootstraps "
                    f"in {time.time() - t_boot:.2f}s (maxKKT={max_boot_kkt:.2e})"
                )

            # Single-statement conditional ORs with patient-cluster sandwich SEs
            t_single = time.time()
            for _key, r in cv_results.items():
                sp_disp = "S_bar" if r["seed_pair"] == "S_bar" else (
                    f"seed{SEEDS[int(r['seed_pair'].split(':')[0])]}+seed{SEEDS[int(r['seed_pair'].split(':')[1])]}"
                )
                hyper_rows.append(
                    {
                        "protocol": r["protocol"],
                        "seed_pair": sp_disp,
                        "label": LABELS[r["label_idx"]],
                        "method": r["method"],
                        "best_C": r["best_c"],
                        "best_l1_ratio": r["best_l1_ratio"],
                        "oof_log_loss": r["oof_log_loss"],
                        "tf_log_loss": r["tf_log_loss"],
                        "n_features_total": r["n_features_total"],
                        "n_added_features": r["n_added_features"],
                        "nnz_added_full": r["nnz_penalized"],
                        "max_kkt_residual": r["max_kkt"],
                    }
                )

            for j, label in enumerate(LABELS):
                g150_fit = cv_results[("main", "S_bar", j, "S_plus_G150")]
                beta_enet_g150 = g150_fit["beta_opt"][1:]
                betas_boot_g150 = boot_results[j]
                b_single_g150, or_single_g150, p_single_g150 = compute_single_statement_ors(
                    s_bar_tf[:, j], g150_tf, y_tf[:, j], w_tf, fsubj
                )
                nz_rate = np.mean(np.abs(betas_boot_g150) > 1e-12, axis=0)
                sort_keys = [
                    (
                        round(abs(float(beta_enet_g150[m])), 12),
                        round(float(nz_rate[m]), 12),
                        abs(float(b_single_g150[m])),
                        -m,
                    )
                    for m in range(150)
                ]
                ranked_idx = sorted(range(150), key=lambda m: sort_keys[m], reverse=True)
                nnz_full_g150 = int(g150_fit["nnz_penalized"])

                for rank_i, m in enumerate(ranked_idx[:10], start=1):
                    be = float(beta_enet_g150[m])
                    or_e = math.exp(np.clip(be, -20.0, 20.0))
                    boot_b_m = betas_boot_g150[:, m]
                    boot_or_m = np.exp(np.clip(boot_b_m, -20.0, 20.0))
                    or_med = float(np.median(boot_or_m))
                    or_lo, or_hi = np.percentile(boot_or_m, [2.5, 97.5])
                    if abs(be) > 1e-12:
                        same_sign_rate = float(np.mean(np.sign(boot_b_m) == np.sign(be)))
                        sign_cons = bool(np.sign(be) == np.sign(b_single_g150[m]))
                    else:
                        same_sign_rate = float(np.mean(np.sign(boot_b_m) == np.sign(b_single_g150[m])))
                        sign_cons = True
                    top10_rows.append(
                        {
                            "label": label,
                            "rank": rank_i,
                            "g150_idx": m,
                            "statement": tasks150[m],
                            "nnz_full": nnz_full_g150,
                            "best_C": g150_fit["best_c"],
                            "best_l1_ratio": g150_fit["best_l1_ratio"],
                            "beta_enet": be,
                            "or_enet": or_e,
                            "or_enet_boot_median": or_med,
                            "or_enet_ci_low": float(or_lo),
                            "or_enet_ci_high": float(or_hi),
                            "boot_nonzero_rate": float(nz_rate[m]),
                            "boot_same_sign_rate": same_sign_rate,
                            "beta_single": float(b_single_g150[m]),
                            "or_single": float(or_single_g150[m]),
                            "p_wald_single": float(p_single_g150[m]),
                            "sign_consistent_enet_vs_single": sign_cons,
                        }
                    )
            print(f"[Stage 1c] Computed single-statement sandwich ORs in {time.time() - t_single:.2f}s")
            STAGE1_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(STAGE1_CACHE_PATH, "wb") as f_cache:
                pickle.dump(
                    {
                        "cv_results": cv_results,
                        "hyper_rows": hyper_rows,
                        "top10_rows": top10_rows,
                    },
                    f_cache,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            print(f"[Stage 1] Saved scratch cache to {STAGE1_CACHE_PATH}")

        # Stage 2: Import torch AFTER fork pool exits and compute batched val bootstrap metrics
        import torch

        def batched_weighted_auc_ap_torch(
            y: np.ndarray,
            scores: np.ndarray,
            boot_weights: torch.Tensor,
            device: torch.device,
        ) -> Tuple[float, float, np.ndarray, np.ndarray]:
            n = len(y)
            order = np.argsort(-scores, kind="mergesort")
            s_sorted = scores[order]
            y_sorted = y[order].astype(np.float64)

            diff_mask = np.empty(n, dtype=bool)
            diff_mask[0] = True
            if n > 1:
                diff_mask[1:] = s_sorted[1:] != s_sorted[:-1]
            group_id = np.cumsum(diff_mask) - 1
            num_groups = int(group_id[-1]) + 1

            w_point = torch.ones((n, 1), dtype=torch.float64, device=device)
            order_t = torch.from_numpy(order).to(device=device, dtype=torch.long)
            w_all = torch.cat([w_point, boot_weights[order_t]], dim=1)

            y_t = torch.from_numpy(y_sorted).to(device=device, dtype=torch.float64)[:, None]
            gid_t = torch.from_numpy(group_id).to(device=device, dtype=torch.long)[:, None].expand(n, w_all.shape[1])

            pos_g = torch.zeros((num_groups, w_all.shape[1]), dtype=torch.float64, device=device)
            neg_g = torch.zeros((num_groups, w_all.shape[1]), dtype=torch.float64, device=device)
            pos_g.scatter_add_(0, gid_t, w_all * y_t)
            neg_g.scatter_add_(0, gid_t, w_all * (1.0 - y_t))

            cum_tp = torch.cumsum(pos_g, dim=0)
            cum_fp = torch.cumsum(neg_g, dim=0)
            tot_pos = cum_tp[-1]
            tot_neg = cum_fp[-1]

            cum_tp_prev = torch.cat(
                [torch.zeros((1, w_all.shape[1]), dtype=torch.float64, device=device), cum_tp[:-1]],
                dim=0,
            )
            auc_num = torch.sum(neg_g * (cum_tp_prev + cum_tp) * 0.5, dim=0)
            auc_all = auc_num / torch.clamp(tot_pos * tot_neg, min=1e-30)

            denom_tp_fp = cum_tp + cum_fp
            prec_g = torch.where(
                denom_tp_fp > 0.0,
                cum_tp / torch.clamp(denom_tp_fp, min=1e-30),
                torch.ones_like(cum_tp),
            )
            ap_all = torch.sum((pos_g / torch.clamp(tot_pos, min=1e-30)) * prec_g, dim=0)
            auc_np = auc_all.detach().cpu().numpy()
            ap_np = ap_all.detach().cpu().numpy()
            return float(auc_np[0]), float(ap_np[0]), auc_np[1:], ap_np[1:]

        device = torch.device(args.device if torch.cuda.is_available() else "cpu")

        # Verify metric parity with ties & sample weights
        rng_m = np.random.default_rng(12345)
        y_m = rng_m.integers(0, 2, size=400)
        s_m = np.round(rng_m.normal(size=400), 1)
        w_m_mat = torch.zeros((400, 20), dtype=torch.float64, device=device)
        for k in range(20):
            cnt = np.bincount(rng_m.integers(0, 400, size=400), minlength=400).astype(np.float64)
            w_m_mat[:, k] = torch.from_numpy(cnt).to(device)
        pt_auc, pt_ap, b_auc_t, b_ap_t = batched_weighted_auc_ap_torch(y_m, s_m, w_m_mat, device)
        max_auc_err = abs(pt_auc - roc_auc_score(y_m, s_m))
        max_ap_err = abs(pt_ap - average_precision_score(y_m, s_m))
        w_m_cpu = w_m_mat.cpu().numpy()
        for k in range(20):
            max_auc_err = max(max_auc_err, abs(b_auc_t[k] - roc_auc_score(y_m, s_m, sample_weight=w_m_cpu[:, k])))
            max_ap_err = max(max_ap_err, abs(b_ap_t[k] - average_precision_score(y_m, s_m, sample_weight=w_m_cpu[:, k])))
        print(f"[Parity] Metric check ({device}, with ties): max|dAUC|={max_auc_err:.3e}, max|dAP|={max_ap_err:.3e}")
        assert max_auc_err < 1e-12 and max_ap_err < 1e-12

        t_val_boot = time.time()
        _, inv_vsubj = np.unique(vsubj, return_inverse=True)
        rng_val = np.random.default_rng(args.seed)
        w_val_boot_np = np.empty((len(val_map), args.n_val_boot), dtype=np.float64)
        for b_idx in range(args.n_val_boot):
            draws = rng_val.integers(0, n_va_pat, size=n_va_pat)
            counts = np.bincount(draws, minlength=n_va_pat).astype(np.float64)
            w_val_boot_np[:, b_idx] = counts[inv_vsubj]
        w_val_boot_t = torch.from_numpy(w_val_boot_np).to(device=device, dtype=torch.float64)

        main_methods = ["S_only", "S_3seeds", "S_plus_MIMIC8", "S_plus_G150", "S_plus_Gecho"]
        paired_methods = ["Sk_only", "Sk_plus_Sp", "Sk_plus_MIMIC8", "Sk_plus_G150", "Sk_plus_Gecho"]
        main_res: Dict[Tuple[str, str], Dict[str, object]] = {}
        paired_res: Dict[Tuple[str, str], Dict[str, object]] = {}

        max_ulp_dauc = 0.0
        max_ulp_dap = 0.0
        for j, label in enumerate(LABELS):
            yj_tf = y_tf[:, j]
            yj_va = y_va[:, j]

            # Unpenalized S_only: verify beta > 0 & tiny ULP diff vs sigmoid, then score exact raw s_bar_va
            b_so, beta_so, _ = fit_unpenalized_irls(s_bar_tf[:, [j]], yj_tf, w_tf)
            assert beta_so[0] > 0.0
            p_so_va = predict_proba_linear(s_bar_va[:, [j]], b_so, beta_so)
            auc_psig, ap_psig, _, _ = batched_weighted_auc_ap_torch(yj_va, p_so_va, w_val_boot_t[:, :1], device)
            auc_so, ap_so, b_auc_so, b_ap_so = batched_weighted_auc_ap_torch(
                yj_va, s_bar_va[:, j], w_val_boot_t, device
            )
            ulp_dauc = abs(auc_psig - auc_so)
            ulp_dap = abs(ap_psig - ap_so)
            max_ulp_dauc = max(max_ulp_dauc, ulp_dauc)
            max_ulp_dap = max(max_ulp_dap, ulp_dap)
            assert ulp_dauc < 1e-5 and ulp_dap < 1e-5, (label, ulp_dauc, ulp_dap)
            main_res[(label, "S_only")] = {"auc": auc_so, "ap": ap_so, "boot_auc": b_auc_so, "boot_ap": b_ap_so}

            for mname in main_methods[1:]:
                eta_va = cv_results[("main", "S_bar", j, mname)]["eta_val"]
                auc_m, ap_m, b_auc_m, b_ap_m = batched_weighted_auc_ap_torch(yj_va, eta_va, w_val_boot_t, device)
                main_res[(label, mname)] = {"auc": auc_m, "ap": ap_m, "boot_auc": b_auc_m, "boot_ap": b_ap_m}

            # Paired seed control
            pair_accum = {pm: {"auc": [], "ap": [], "boot_auc": [], "boot_ap": []} for pm in paired_methods}
            for k_idx, kp_idx in seed_pairs:
                b_sk, beta_sk, _ = fit_unpenalized_irls(s_seeds_tf[k_idx, :, [j]].T, yj_tf, w_tf)
                assert beta_sk[0] > 0.0
                p_sk_va = predict_proba_linear(s_seeds_va[k_idx, :, [j]].T, b_sk, beta_sk)
                auc_sk_p, ap_sk_p, _, _ = batched_weighted_auc_ap_torch(yj_va, p_sk_va, w_val_boot_t[:, :1], device)
                auc_sk, ap_sk, b_auc_sk, b_ap_sk = batched_weighted_auc_ap_torch(
                    yj_va, s_seeds_va[k_idx, :, j], w_val_boot_t, device
                )
                assert abs(auc_sk_p - auc_sk) < 1e-5 and abs(ap_sk_p - ap_sk) < 1e-5
                pair_accum["Sk_only"]["auc"].append(auc_sk)
                pair_accum["Sk_only"]["ap"].append(ap_sk)
                pair_accum["Sk_only"]["boot_auc"].append(b_auc_sk)
                pair_accum["Sk_only"]["boot_ap"].append(b_ap_sk)

                sp_key = f"{k_idx}:{kp_idx}"
                for pname in paired_methods[1:]:
                    eta_va = cv_results[("paired_seed", sp_key, j, pname)]["eta_val"]
                    auc_p, ap_p, b_auc_p, b_ap_p = batched_weighted_auc_ap_torch(yj_va, eta_va, w_val_boot_t, device)
                    pair_accum[pname]["auc"].append(auc_p)
                    pair_accum[pname]["ap"].append(ap_p)
                    pair_accum[pname]["boot_auc"].append(b_auc_p)
                    pair_accum[pname]["boot_ap"].append(b_ap_p)

            for pname in paired_methods:
                paired_res[(label, pname)] = {
                    "auc": float(np.mean(pair_accum[pname]["auc"])),
                    "ap": float(np.mean(pair_accum[pname]["ap"])),
                    "boot_auc": np.mean(np.stack(pair_accum[pname]["boot_auc"], axis=0), axis=0),
                    "boot_ap": np.mean(np.stack(pair_accum[pname]["boot_ap"], axis=0), axis=0),
                }

            g150_fit = cv_results[("main", "S_bar", j, "S_plus_G150")]
            d_ap_g150 = main_res[(label, "S_plus_G150")]["ap"] - main_res[(label, "S_only")]["ap"]
            d_auc_g150 = main_res[(label, "S_plus_G150")]["auc"] - main_res[(label, "S_only")]["auc"]
            d_ap_p = paired_res[(label, "Sk_plus_G150")]["ap"] - paired_res[(label, "Sk_plus_Sp")]["ap"]
            d_auc_p = paired_res[(label, "Sk_plus_G150")]["auc"] - paired_res[(label, "Sk_plus_Sp")]["auc"]
            print(
                f"[{j+1:2d}/11 {label:4s}] Main G150 vs S: dAP={d_ap_g150:+.5f}, dAUC={d_auc_g150:+.5f}, "
                f"bestC={g150_fit['best_c']}, l1={g150_fit['best_l1_ratio']}, "
                f"nnz={g150_fit['nnz_penalized']}, kkt={g150_fit['max_kkt']:.2e} | "
                f"Paired G150 vs S': dAP={d_ap_p:+.5f}, dAUC={d_auc_p:+.5f}"
            )
        print(
            f"[Stage 2] Completed {args.n_val_boot} val bootstraps in {time.time() - t_val_boot:.2f}s "
            f"(max S_only ULP diff: |dAUC|={max_ulp_dauc:.3e}, |dAP|={max_ulp_dap:.3e})"
        )

        def build_summary_df(
            res_dict: Dict[Tuple[str, str], Dict[str, object]],
            methods: Sequence[str],
            base_method: str,
            comp_method_2: str,
            comp_name_2: str,
            comp_method_3: str,
            comp_name_3: str,
        ) -> pd.DataFrame:
            for macro_name, sub_labels in [("Macro_10", LABELS[:10]), ("Macro_11", LABELS)]:
                for m in methods:
                    res_dict[(macro_name, m)] = {
                        "auc": float(np.mean([res_dict[(lb, m)]["auc"] for lb in sub_labels])),
                        "ap": float(np.mean([res_dict[(lb, m)]["ap"] for lb in sub_labels])),
                        "boot_auc": np.mean(
                            np.stack([res_dict[(lb, m)]["boot_auc"] for lb in sub_labels], axis=0), axis=0
                        ),
                        "boot_ap": np.mean(
                            np.stack([res_dict[(lb, m)]["boot_ap"] for lb in sub_labels], axis=0), axis=0
                        ),
                    }

            rows = []
            for lb in LABELS + ["Macro_10", "Macro_11"]:
                base = res_dict[(lb, base_method)]
                c2 = res_dict[(lb, comp_method_2)]
                c3 = res_dict[(lb, comp_method_3)]
                for m in methods:
                    cur = res_dict[(lb, m)]
                    ap, ap_lo, ap_hi = summarize_boot(cur["ap"], cur["boot_ap"])
                    auc, auc_lo, auc_hi = summarize_boot(cur["auc"], cur["boot_auc"])
                    dap1, dap1_lo, dap1_hi = summarize_boot(cur["ap"] - base["ap"], cur["boot_ap"] - base["boot_ap"])
                    dauc1, dauc1_lo, dauc1_hi = summarize_boot(cur["auc"] - base["auc"], cur["boot_auc"] - base["boot_auc"])
                    dap2, dap2_lo, dap2_hi = summarize_boot(cur["ap"] - c2["ap"], cur["boot_ap"] - c2["boot_ap"])
                    dauc2, dauc2_lo, dauc2_hi = summarize_boot(cur["auc"] - c2["auc"], cur["boot_auc"] - c2["boot_auc"])
                    dap3, dap3_lo, dap3_hi = summarize_boot(cur["ap"] - c3["ap"], cur["boot_ap"] - c3["boot_ap"])
                    dauc3, dauc3_lo, dauc3_hi = summarize_boot(cur["auc"] - c3["auc"], cur["boot_auc"] - c3["boot_auc"])
                    rows.append(
                        {
                            "label": lb,
                            "method": m,
                            "auprc": ap,
                            "auprc_ci_low": ap_lo,
                            "auprc_ci_high": ap_hi,
                            "delta_auprc_vs_S": dap1,
                            "delta_auprc_vs_S_ci_low": dap1_lo,
                            "delta_auprc_vs_S_ci_high": dap1_hi,
                            f"delta_auprc_vs_{comp_name_2}": dap2,
                            f"delta_auprc_vs_{comp_name_2}_ci_low": dap2_lo,
                            f"delta_auprc_vs_{comp_name_2}_ci_high": dap2_hi,
                            f"delta_auprc_vs_{comp_name_3}": dap3,
                            f"delta_auprc_vs_{comp_name_3}_ci_low": dap3_lo,
                            f"delta_auprc_vs_{comp_name_3}_ci_high": dap3_hi,
                            "auroc": auc,
                            "auroc_ci_low": auc_lo,
                            "auroc_ci_high": auc_hi,
                            "delta_auroc_vs_S": dauc1,
                            "delta_auroc_vs_S_ci_low": dauc1_lo,
                            "delta_auroc_vs_S_ci_high": dauc1_hi,
                            f"delta_auroc_vs_{comp_name_2}": dauc2,
                            f"delta_auroc_vs_{comp_name_2}_ci_low": dauc2_lo,
                            f"delta_auroc_vs_{comp_name_2}_ci_high": dauc2_hi,
                            f"delta_auroc_vs_{comp_name_3}": dauc3,
                            f"delta_auroc_vs_{comp_name_3}_ci_low": dauc3_lo,
                            f"delta_auroc_vs_{comp_name_3}_ci_high": dauc3_hi,
                        }
                    )
            return pd.DataFrame(rows)

        df_main = build_summary_df(main_res, main_methods, "S_only", "S_3seeds", "S3seeds", "S_plus_MIMIC8", "MIMIC8")
        df_paired = build_summary_df(paired_res, paired_methods, "Sk_only", "Sk_plus_Sp", "Sp", "Sk_plus_MIMIC8", "MIMIC8")
        df_hyper = pd.DataFrame(hyper_rows).sort_values(["protocol", "seed_pair", "label", "method"])
        df_top10 = pd.DataFrame(top10_rows)

        df_main.to_csv(out_dir / "per_label_metrics_main.csv", index=False)
        df_paired.to_csv(out_dir / "per_label_metrics_paired_seed.csv", index=False)
        df_hyper.to_csv(out_dir / "selected_hyperparams.csv", index=False)
        df_top10.to_csv(out_dir / "g150_top10_or.csv", index=False)

        print("\n=== Macro Summary (Main Protocol, S = S_bar) ===")
        print(
            df_main[df_main["label"].isin(["Macro_10", "Macro_11", "SHD"])][
                ["label", "method", "auprc", "delta_auprc_vs_S", "auroc", "delta_auroc_vs_S"]
            ].to_string(index=False)
        )
        print("\n=== Macro Summary (Paired Seed Control, 3-pair mean) ===")
        print(
            df_paired[df_paired["label"].isin(["Macro_10", "Macro_11", "SHD"])][
                ["label", "method", "auprc", "delta_auprc_vs_S", "delta_auprc_vs_Sp", "auroc", "delta_auroc_vs_S", "delta_auroc_vs_Sp"]
            ].to_string(index=False)
        )

        sha_after = sha256_file(test_log_path)
        assert sha_after == EXPECTED_TEST_LOG_SHA256, f"TEST_ACCESS_LOG modified: {sha_after}"
        print(f"\nTEST_ACCESS_LOG sha256 at end:   {sha_after} (UNCHANGED)")
        print(f"All outputs written to {out_dir} in {time.time() - t_start:.2f}s")
    finally:
        sys.stdout = tee._stdout
        tee.close()


if __name__ == "__main__":
    main()
