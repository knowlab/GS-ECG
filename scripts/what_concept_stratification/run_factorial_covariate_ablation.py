#!/usr/bin/env python3
"""Step 1 (2x2 Factorial Redesign, val-only): A=S+S' static, B=S+S' gated, C=S+G static, D=S+G gated.

Also evaluates interaction-only controls B'=S+S' (X*score only, no X main effect) and D'=S+G (X*score only).

Protocol & leak-prevention guarantees:
  - Strictly uses T_fusion (n=28,606 ECGs, 5,322 unique patients) for fitting and val (n=7,603 patients) for evaluation.
  - Refuses test split; never reads any test-split file.
  - Voltage tertile cutpoints (VOLT_LOW / VOLT_HIGH) are computed strictly on T_fusion (patient-weighted quantiles)
    and frozen onto val; text concepts use runs_v2/knowledge_step1/data/strata_v2_broad.csv.
  - Gate models apply ONLY to the 7 v0 labels (LVEF, LVWT, MR, TR, RV, TRV, EFF); AS, AR, PR, SHD remain static
    (B=B'=A, D=D'=C).
  - Main analysis excludes (label, stratum) pairs with <30 unique positive patients in T_fusion; sensitivity analysis
    (sens_all_v0) keeps all 13 v0 pairs.
  - All combiners use patient-level inverse-frequency weights (sum w = 5,322) and fit-split weighted standardization.
    A/C use C=1e6; B/D/B'/D' scale main-effect score columns by 10x (light L2 penalty on main effects) and select C
    via 5-fold patient-grouped CV (StratifiedGroupKFold by subject_id) minimizing patient-weighted log_loss over
    C in 10^-3 .. 10^3.
  - Reports 11-label and 7-label macro AUPRC & AUROC with 2,000 paired patient-level bootstraps (90% CI for ±0.005
    equivalence vs 95% CI), auxiliary per-(label x stratum) table (D vs B within-stratum gain, Iw, S log-OR on X),
    and mandatory shift-only fake-G self-checks.
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_strata_mimic import ptp_amplitude  # noqa: E402

R = "runs_v2/p0_core/"
LABELS = ["LVEF", "LVWT", "AS", "AR", "MR", "TR", "PR", "RV", "EFF", "TRV", "SHD"]
GATED_LABELS = ["LVEF", "LVWT", "MR", "TR", "RV", "TRV", "EFF"]
STATIC_ONLY_LABELS = ["AS", "AR", "PR", "SHD"]
SEEDS = [2026, 2027, 2028]
C_GRID = np.logspace(-3, 3, 13)

V0_PLAN = [
    ("MR", "AF_FLUTTER", +1),
    ("MR", "LAE", +1),
    ("TR", "AF_FLUTTER", +1),
    ("TR", "RAE", +1),
    ("LVEF", "LBBB_IVCD", +1),
    ("LVEF", "INFARCT", +1),
    ("LVEF", "AF_FLUTTER", +1),
    ("RV", "AF_FLUTTER", +1),
    ("RV", "RBBB", +1),
    ("TRV", "AF_FLUTTER", +1),
    ("TRV", "LAE", +1),
    ("LVWT", "VOLT_HIGH", -1),
    ("EFF", "VOLT_LOW", -1),
]


def auc_and_ap_fast(y, f, need_ap=False):
    """Exact AUROC and Average Precision matching scikit-learn (including ties)."""
    n = len(y)
    n1 = int(y.sum())
    n0 = n - n1
    if n1 == 0 or n0 == 0:
        return (np.nan, np.nan) if need_ap else np.nan
    order = np.argsort(-f, kind="mergesort")
    fs = f[order]
    ys = y[order]
    tp = np.cumsum(ys)
    diff = fs[1:] != fs[:-1]
    if diff.all():
        pos_idx = np.nonzero(ys)[0]
        auc_v = float(1.0 - (pos_idx.sum() - n1 * (n1 - 1) / 2.0) / (n1 * n0))
        if not need_ap:
            return auc_v
        ap_v = float(np.sum(tp[pos_idx] / (pos_idx + 1.0)) / n1)
        return auc_v, ap_v
    distinct = np.r_[np.nonzero(diff)[0], n - 1]
    tps = tp[distinct]
    fps = distinct + 1 - tps
    tps0 = np.r_[0.0, tps]
    fps0 = np.r_[0.0, fps]
    auc_v = float(np.sum((fps0[1:] - fps0[:-1]) * (tps0[1:] + tps0[:-1]) * 0.5) / (n1 * n0))
    if not need_ap:
        return auc_v
    dtp = np.r_[tps[0], np.diff(tps)]
    ap_v = float(np.sum(dtp * (tps / (distinct + 1.0))) / n1)
    return auc_v, ap_v


def verify_metric_parity():
    rng = np.random.RandomState(42)
    yt = rng.randint(0, 2, 600)
    ft1 = rng.randn(600)
    ft2 = np.round(ft1, 1)
    for ft in (ft1, ft2):
        a_f, p_f = auc_and_ap_fast(yt, ft, need_ap=True)
        assert abs(a_f - roc_auc_score(yt, ft)) < 1e-12
        assert abs(p_f - average_precision_score(yt, ft)) < 1e-12


def logit(p):
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    k = len(p)
    adj = np.empty(k)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (k - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def weighted_quantiles(vals, weights, qs):
    idx = np.argsort(vals)
    v_s, w_s = vals[idx], weights[idx]
    cdf = np.cumsum(w_s) / np.sum(w_s)
    return np.interp(qs, cdf, v_s)


def load_split(split):
    if split not in ("val", "fusion"):
        raise SystemExit(f"Blocked forbidden split '{split}': only 'val' and 'fusion' are allowed.")
    out = {}
    ref_y = None
    for m in ["DGRNet", "ECGFounder-Frozen"]:
        for s in SEEDS:
            prob_path = f"{R}{m}_seed{s}/{split}_probs.npy"
            lab_path = f"{R}{m}_seed{s}/{split}_labels.npy"
            p = np.load(prob_path)
            y = np.load(lab_path).astype(int)
            assert p.shape[1] == 11 and y.shape[1] == 11
            if ref_y is None:
                ref_y = y
            else:
                assert (y == ref_y).all(), f"Label mismatch in {lab_path}"
            out[m, s] = logit(p)
    return out, ref_y


class WeightedStandardScaler:
    """Patient-weighted feature standardizer with optional scale factor on leading main-effect columns."""

    def __init__(self, n_main=2, main_scale=1.0):
        self.n_main = n_main
        self.main_scale = main_scale
        self.mu = None
        self.sd = None

    def fit_transform(self, X, w):
        wn = w / np.sum(w)
        self.mu = np.sum(wn[:, None] * X, axis=0)
        var = np.sum(wn[:, None] * (X - self.mu) ** 2, axis=0)
        self.sd = np.maximum(np.sqrt(var), 1e-8)
        return self.transform(X)

    def transform(self, X):
        Z = (X - self.mu) / self.sd
        if self.main_scale != 1.0 and self.n_main > 0:
            Z[:, : self.n_main] *= self.main_scale
        return Z


def make_design(u, v, X=None, mode="static"):
    if mode == "static" or X is None or X.shape[1] == 0:
        return np.column_stack([u, v])
    if mode == "full":
        return np.column_stack([u, v, X, X * u[:, None], X * v[:, None]])
    if mode == "intonly":
        return np.column_stack([u, v, X * u[:, None], X * v[:, None]])
    raise ValueError(mode)


def fit_static_combiner(u_f, v_f, y_f, w_f, u_v, v_v):
    Zf = make_design(u_f, v_f, mode="static")
    Zv = make_design(u_v, v_v, mode="static")
    sc = WeightedStandardScaler(n_main=2, main_scale=1.0)
    clf = LogisticRegression(C=1e6, tol=1e-8, max_iter=5000)
    clf.fit(sc.fit_transform(Zf, w_f), y_f, sample_weight=w_f)
    return clf.predict_proba(sc.transform(Zv))[:, 1], clf.decision_function(sc.transform(Zv))


def fit_gated_cv_combiner(u_f, v_f, X_f, y_f, w_f, subj_f, u_v, v_v, X_v, mode):
    """Fit gated combiner on T_fusion with 10x main-effect scaling and 5-fold patient-grouped CV for C."""
    Zf = make_design(u_f, v_f, X_f, mode=mode)
    Zv = make_design(u_v, v_v, X_v, mode=mode)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    folds = list(sgkf.split(Zf, y_f, groups=subj_f))
    for tr_idx, va_idx in folds:
        assert len(set(subj_f[tr_idx]).intersection(set(subj_f[va_idx]))) == 0, "Subject leaked across CV folds!"

    best_c, best_loss = None, np.inf
    for c_val in C_GRID:
        oof_p = np.empty(len(y_f), dtype=np.float64)
        for tr_idx, va_idx in folds:
            sc_f = WeightedStandardScaler(n_main=2, main_scale=10.0)
            Z_tr = sc_f.fit_transform(Zf[tr_idx], w_f[tr_idx])
            Z_va = sc_f.transform(Zf[va_idx])
            clf = LogisticRegression(C=float(c_val), tol=1e-6, max_iter=5000)
            clf.fit(Z_tr, y_f[tr_idx], sample_weight=w_f[tr_idx])
            oof_p[va_idx] = clf.predict_proba(Z_va)[:, 1]
        loss = float(log_loss(y_f, oof_p, sample_weight=w_f))
        if loss < best_loss:
            best_loss = loss
            best_c = float(c_val)

    sc_all = WeightedStandardScaler(n_main=2, main_scale=10.0)
    clf_all = LogisticRegression(C=best_c, tol=1e-8, max_iter=5000)
    clf_all.fit(sc_all.fit_transform(Zf, w_f), y_f, sample_weight=w_f)
    p_v = clf_all.predict_proba(sc_all.transform(Zv))[:, 1]
    d_v = clf_all.decision_function(sc_all.transform(Zv))
    return p_v, d_v, best_c, best_loss


def fit_logit_wald(y, X_mat, sw=None, C=1e6):
    sc = WeightedStandardScaler(n_main=0, main_scale=1.0)
    w_eff = np.ones(len(y), dtype=np.float64) if sw is None else sw
    m = LogisticRegression(C=C, tol=1e-8, max_iter=5000).fit(X_mat, y, sample_weight=sw)
    p = m.predict_proba(X_mat)[:, 1]
    Z = np.column_stack([np.ones(len(y)), X_mat])
    W = p * (1.0 - p) * w_eff
    cov = np.linalg.pinv(Z.T @ (Z * W[:, None]))
    params = np.concatenate([[m.intercept_[0]], m.coef_[0]])
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    pval = 2.0 * (1.0 - norm.cdf(np.abs(params / se)))
    return params, se, pval


def run_self_checks(Sv, yv, Sf, yf, stv, stf, w_pat, active_pairs):
    """Self-checks: (1) within-stratum Iw(fake_G) == 0; (2) C=1e6 single-concept F(S, fake_G, X) vs F(S, X) == 0."""
    rows = []
    for lab, col, _ in active_pairs:
        j = LABELS.index(lab)
        Xv = stv[col].values.astype(int)
        Xf = stf[col].values.astype(int)
        yj, yfj = yv[:, j], yf[:, j]
        min_cell = min(
            int(yj[Xv == 1].sum()),
            int((1 - yj[Xv == 1]).sum()),
            int(yj[Xv == 0].sum()),
            int((1 - yj[Xv == 0]).sum()),
        )
        if min_cell < 30:
            rows.append(dict(label=lab, stratum=col, min_val_cell=min_cell, note="skipped(<30)", check_status="SKIPPED"))
            continue

        iw_errs, auc_errs, shifts = [], [], []
        w_sqrt = np.sqrt(w_pat)
        for k in SEEDS:
            s, g = Sv["DGRNet", k][:, j], Sv["ECGFounder-Frozen", k][:, j]
            sf, gf = Sf["DGRNet", k][:, j], Sf["ECGFounder-Frozen", k][:, j]

            Zf_wls = np.column_stack([np.ones_like(sf), sf, Xf])
            beta = np.linalg.lstsq(Zf_wls * w_sqrt[:, None], gf * w_sqrt, rcond=None)[0]
            fake_v = np.column_stack([np.ones_like(s), s, Xv]) @ beta
            fake_f = Zf_wls @ beta
            shifts.append(float(beta[2]))

            m1, m0 = Xv == 1, Xv == 0
            iw_fake = (auc_and_ap_fast(yj[m1], fake_v[m1]) - auc_and_ap_fast(yj[m1], s[m1])) - (
                auc_and_ap_fast(yj[m0], fake_v[m0]) - auc_and_ap_fast(yj[m0], s[m0])
            )
            iw_errs.append(abs(iw_fake))

            # C=1e6 single-concept gating: F(S, fake_G, X) vs F(S, X)
            Z_s_f = np.column_stack([sf, Xf, Xf * sf])
            Z_s_v = np.column_stack([s, Xv, Xv * s])
            sc_s = WeightedStandardScaler(n_main=1, main_scale=1.0)
            ms = LogisticRegression(C=1e6, tol=1e-10, max_iter=10000).fit(
                sc_s.fit_transform(Z_s_f, w_pat), yfj, sample_weight=w_pat
            )
            ds = ms.decision_function(sc_s.transform(Z_s_v))

            Z_fk_f = np.column_stack([sf, fake_f, Xf, Xf * sf, Xf * fake_f])
            Z_fk_v = np.column_stack([s, fake_v, Xv, Xv * s, Xv * fake_v])
            sc_fk = WeightedStandardScaler(n_main=2, main_scale=1.0)
            mfk = LogisticRegression(C=1e6, tol=1e-10, max_iter=10000).fit(
                sc_fk.fit_transform(Z_fk_f, w_pat), yfj, sample_weight=w_pat
            )
            dfk = mfk.decision_function(sc_fk.transform(Z_fk_v))

            err_x = max(abs(auc_and_ap_fast(yj[Xv == x], dfk[Xv == x]) - auc_and_ap_fast(yj[Xv == x], ds[Xv == x])) for x in (0, 1))
            auc_errs.append(err_x)

        max_iw = float(max(iw_errs))
        max_auc = float(max(auc_errs))
        assert max_iw <= 1e-12, f"Self-check 1 failed for {lab}x{col}: {max_iw}"
        assert max_auc <= 1e-6, f"Self-check 2 failed for {lab}x{col}: {max_auc}"
        rows.append(
            dict(
                label=lab,
                stratum=col,
                min_val_cell=min_cell,
                G_shift_coef_mean=float(np.mean(shifts)),
                check1_Iw_fake_maxabs=max_iw,
                check2_AUCx_Ffake_minus_FS_maxabs=max_auc,
                note="",
                check_status="PASS",
            )
        )
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports_v2/knowledge_step1/OUT3_factorial")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--n_jobs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    verify_metric_parity()

    # 1. Load val & T_fusion model outputs (no test access)
    Sv, yv = load_split("val")
    Sf, yf = load_split("fusion")
    vid = pd.read_csv("manifests_v2/val_row_map.csv").ecg_study_id.values
    tf_df = pd.read_csv("runs_v2/knowledge_step1/data/tfusion_ids.csv")
    fid = tf_df.study_id.values
    fsubj = tf_df.subject_id.values
    subj_counts = pd.Series(fsubj).map(pd.Series(fsubj).value_counts()).values
    w_pat = 1.0 / subj_counts
    assert abs(w_pat.sum() - len(np.unique(fsubj))) < 1e-8

    # 2. Compute leak-free patient-weighted T_fusion voltage tertiles and rebuild VOLT_LOW / VOLT_HIGH
    fidx = np.load("manifests_v2/fusion_indices.npy")
    wf = np.load("split_outputs_v2/MIMIC_SHD_train_waveforms.npy", mmap_mode="r")
    amp_f = np.empty(len(fidx), dtype=np.float64)
    order_f = np.argsort(fidx)
    for s_i in range(0, len(order_f), 512):
        sel = order_f[s_i : s_i + 512]
        x = np.transpose(np.asarray(wf[fidx[sel], 0]), (0, 2, 1)).astype(np.float64) * 1000.0
        amp_f[sel] = ptp_amplitude(x)
    amp_v = pd.read_csv("runs_v2/knowledge_step1/data/amp.csv").set_index("study_id").loc[vid, "amp"].values
    lo_tf, hi_tf = weighted_quantiles(amp_f, w_pat, [1.0 / 3.0, 2.0 / 3.0])

    st_raw = pd.read_csv("runs_v2/knowledge_step1/data/strata_v2_broad.csv").set_index("study_id")
    stv = st_raw.loc[vid].copy()
    stf = st_raw.loc[fid].copy()
    stv["VOLT_LOW"] = (amp_v <= lo_tf).astype(int)
    stv["VOLT_HIGH"] = (amp_v >= hi_tf).astype(int)
    stf["VOLT_LOW"] = (amp_f <= lo_tf).astype(int)
    stf["VOLT_HIGH"] = (amp_f >= hi_tf).astype(int)

    # 3. Inspect T_fusion unique positive patient counts per v0 pair
    pair_meta = []
    for lab, col, sign in V0_PLAN:
        j = LABELS.index(lab)
        xf = stf[col].values == 1
        xv = stv[col].values == 1
        tf_pos_ecgs = int((yf[:, j][xf] == 1).sum())
        tf_pos_pats = int(len(np.unique(fsubj[xf & (yf[:, j] == 1)])))
        val_pos1 = int((yv[:, j][xv] == 1).sum())
        val_neg1 = int((yv[:, j][xv] == 0).sum())
        pair_meta.append(
            dict(
                label=lab,
                stratum=col,
                expected_sign=sign,
                tf_pos_ecgs=tf_pos_ecgs,
                tf_pos_pat=tf_pos_pats,
                val_pos1=val_pos1,
                val_neg1=val_neg1,
                included_in_main=tf_pos_pats >= 30,
            )
        )
    pair_meta_df = pd.DataFrame(pair_meta)

    analyses = {
        "main": [p for p in V0_PLAN if pair_meta_df.set_index(["label", "stratum"]).loc[(p[0], p[1]), "included_in_main"]],
        "sens_all_v0": list(V0_PLAN),
    }

    # 4. Run mandatory shift-only fake-G self-checks
    sc_df = run_self_checks(Sv, yv, Sf, yf, stv, stf, w_pat, V0_PLAN)
    sc_df.to_csv(os.path.join(args.out, "self_check.csv"), index=False)

    # 5. Fit combiners A, B, C, D, B', D' on T_fusion with caching across identical active concept lists
    MODELS = ["A", "B", "C", "D", "B_intonly", "D_intonly"]
    fit_cache = {}
    selected_c_rows = []
    preds = {an: {m: [np.empty((len(vid), len(LABELS)), dtype=np.float64) for _ in range(3)] for m in MODELS} for an in analyses}
    decs = {an: {m: [np.empty((len(vid), len(LABELS)), dtype=np.float64) for _ in range(3)] for m in MODELS} for an in analyses}

    def get_fitted(lab, seed_i, mode, pair_type, cols_tuple):
        key = (lab, seed_i, mode, pair_type, cols_tuple)
        if key in fit_cache:
            return fit_cache[key]
        j = LABELS.index(lab)
        k = SEEDS[seed_i]
        kp = SEEDS[(seed_i + 1) % 3]
        u_v = Sv["DGRNet", k][:, j]
        u_f = Sf["DGRNet", k][:, j]
        if pair_type == "SS":
            v_v = Sv["DGRNet", kp][:, j]
            v_f = Sf["DGRNet", kp][:, j]
        else:
            v_v = Sv["ECGFounder-Frozen", k][:, j]
            v_f = Sf["ECGFounder-Frozen", k][:, j]
        yj_f = yf[:, j]
        if mode == "static" or len(cols_tuple) == 0:
            pv, dv = fit_static_combiner(u_f, v_f, yj_f, w_pat, u_v, v_v)
            res = (pv, dv, 1e6, np.nan)
        else:
            Xf = stf[list(cols_tuple)].values.astype(np.float64)
            Xv = stv[list(cols_tuple)].values.astype(np.float64)
            pv, dv, best_c, best_loss = fit_gated_cv_combiner(u_f, v_f, Xf, yj_f, w_pat, fsubj, u_v, v_v, Xv, mode)
            res = (pv, dv, best_c, best_loss)
        fit_cache[key] = res
        return res

    # Precompute unique fitting tasks in parallel
    tasks = []
    seen_tasks = set()
    for an_name, plan_list in analyses.items():
        cmap = {}
        for lab, col, _ in plan_list:
            cmap.setdefault(lab, []).append(col)
        for j, lab in enumerate(LABELS):
            cols_t = tuple(cmap.get(lab, [])) if lab in GATED_LABELS else ()
            for si in range(3):
                for m_name, ptype, mod_str in [
                    ("A", "SS", "static"),
                    ("C", "SG", "static"),
                    ("B", "SS", "full"),
                    ("D", "SG", "full"),
                    ("B_intonly", "SS", "intonly"),
                    ("D_intonly", "SG", "intonly"),
                ]:
                    eff_cols = () if mod_str == "static" else cols_t
                    eff_mode = "static" if len(eff_cols) == 0 else mod_str
                    k_tup = (lab, si, eff_mode, ptype, eff_cols)
                    if k_tup not in seen_tasks:
                        seen_tasks.add(k_tup)
                        tasks.append(k_tup)

    fit_results = Parallel(n_jobs=args.n_jobs)(delayed(get_fitted)(*t) for t in tasks)
    for t, res in zip(tasks, fit_results):
        fit_cache[t] = res

    for an_name, plan_list in analyses.items():
        cmap = {}
        for lab, col, _ in plan_list:
            cmap.setdefault(lab, []).append(col)
        for j, lab in enumerate(LABELS):
            cols_t = tuple(cmap.get(lab, [])) if lab in GATED_LABELS else ()
            for si in range(3):
                for m_name, ptype, mod_str in [
                    ("A", "SS", "static"),
                    ("C", "SG", "static"),
                    ("B", "SS", "full"),
                    ("D", "SG", "full"),
                    ("B_intonly", "SS", "intonly"),
                    ("D_intonly", "SG", "intonly"),
                ]:
                    eff_cols = () if mod_str == "static" else cols_t
                    eff_mode = "static" if len(eff_cols) == 0 else mod_str
                    pv, dv, best_c, best_loss = fit_cache[(lab, si, eff_mode, ptype, eff_cols)]
                    preds[an_name][m_name][si][:, j] = pv
                    decs[an_name][m_name][si][:, j] = dv
                    if eff_mode != "static":
                        selected_c_rows.append(
                            dict(
                                analysis=an_name,
                                model=m_name,
                                label=lab,
                                seed_k=SEEDS[si],
                                n_concepts=len(eff_cols),
                                concepts=";".join(eff_cols),
                                selected_C=best_c,
                                cv_patient_logloss=best_loss,
                            )
                        )
    selected_c_df = pd.DataFrame(selected_c_rows)
    selected_c_df.to_csv(os.path.join(args.out, "selected_C.csv"), index=False)

    # 6. Paired patient-level bootstraps (N_BOOT = 2000) across unique (prediction vector) jobs to avoid duplicate sorts
    rng = np.random.RandomState(args.seed)
    N_val = len(vid)
    boots = [rng.randint(0, N_val, N_val) for _ in range(args.n_boot)]

    # Build deduplicated list of (j, vec_id) -> 1D array on val
    vec_registry = {}
    model_vec_map = {}  # (an_name, m_name, si, j) -> (j, unique_id)
    for an_name in analyses:
        for m_name in MODELS:
            for si in range(3):
                for j in range(len(LABELS)):
                    arr = preds[an_name][m_name][si][:, j]
                    sig_key = (j, arr.tobytes()[:64], float(arr[0]), float(arr[-1]), float(arr.mean()))
                    # Exact equality check when hash key collides
                    uid = None
                    for cand_uid, (cj, carr) in vec_registry.items():
                        if cj == j and np.array_equal(arr, carr):
                            uid = cand_uid
                            break
                    if uid is None:
                        uid = len(vec_registry)
                        vec_registry[uid] = (j, arr)
                    model_vec_map[(an_name, m_name, si, j)] = uid

    def eval_boot_batch(boot_indices_list):
        out_batch = []
        for ii in boot_indices_list:
            yb = yv[ii]
            res = {}
            for uid, (j, arr) in vec_registry.items():
                res[uid] = auc_and_ap_fast(yb[:, j], arr[ii], need_ap=True)
            out_batch.append(res)
        return out_batch

    # Point estimate on full val
    pt_uid = {uid: auc_and_ap_fast(yv[:, j], arr, need_ap=True) for uid, (j, arr) in vec_registry.items()}

    # Split 2000 bootstraps into worker chunks
    chunk_size = max(1, (args.n_boot + args.n_jobs - 1) // args.n_jobs)
    chunks = [boots[i : i + chunk_size] for i in range(0, args.n_boot, chunk_size)]
    boot_chunks = Parallel(n_jobs=args.n_jobs)(delayed(eval_boot_batch)(ch) for ch in chunks)
    boot_uid = [item for sub in boot_chunks for item in sub]

    gated_idx = [LABELS.index(l) for l in GATED_LABELS]
    all_idx = list(range(len(LABELS)))

    def aggregate_scores(uid_scores, an_name):
        """Returns dict metric_scope_model -> value."""
        out = {}
        for m_name in MODELS:
            ap_lbl = np.array([np.mean([uid_scores[model_vec_map[(an_name, m_name, si, j)]][1] for si in range(3)]) for j in all_idx])
            auc_lbl = np.array([np.mean([uid_scores[model_vec_map[(an_name, m_name, si, j)]][0] for si in range(3)]) for j in all_idx])
            out[("all11", "AUPRC", m_name)] = float(ap_lbl.mean())
            out[("all11", "AUROC", m_name)] = float(auc_lbl.mean())
            out[("gated7", "AUPRC", m_name)] = float(ap_lbl[gated_idx].mean())
            out[("gated7", "AUROC", m_name)] = float(auc_lbl[gated_idx].mean())
        return out

    def compute_contrasts(sc_dict):
        c = {}
        for scope in ("all11", "gated7"):
            for met in ("AUPRC", "AUROC"):
                A = sc_dict[(scope, met, "A")]
                B = sc_dict[(scope, met, "B")]
                C = sc_dict[(scope, met, "C")]
                D = sc_dict[(scope, met, "D")]
                Bp = sc_dict[(scope, met, "B_intonly")]
                Dp = sc_dict[(scope, met, "D_intonly")]
                c[(scope, met, "full", "B - A")] = B - A
                c[(scope, met, "full", "C - A")] = C - A
                c[(scope, met, "full", "D - C")] = D - C
                c[(scope, met, "full", "D - B (primary)")] = D - B
                c[(scope, met, "full", "(D - B) - (C - A)")] = (D - B) - (C - A)
                c[(scope, met, "intonly", "B' - A")] = Bp - A
                c[(scope, met, "intonly", "C - A")] = C - A
                c[(scope, met, "intonly", "D' - C")] = Dp - C
                c[(scope, met, "intonly", "D' - B'")] = Dp - Bp
                c[(scope, met, "intonly", "(D' - B') - (C - A)")] = (Dp - Bp) - (C - A)
        return c

    macro_score_rows = []
    macro_contrast_rows = []
    per_label_rows = []

    for an_name in analyses:
        pt_sc = aggregate_scores(pt_uid, an_name)
        boot_sc_list = [aggregate_scores(bu, an_name) for bu in boot_uid]
        for scope in ("all11", "gated7"):
            for met in ("AUPRC", "AUROC"):
                for m_name in MODELS:
                    vals = np.array([bs[(scope, met, m_name)] for bs in boot_sc_list])
                    lo95, hi95 = np.percentile(vals, [2.5, 97.5])
                    macro_score_rows.append(
                        dict(
                            analysis=an_name,
                            scope=scope,
                            metric=met,
                            model=m_name,
                            estimate=pt_sc[(scope, met, m_name)],
                            ci95_lo=float(lo95),
                            ci95_hi=float(hi95),
                        )
                    )

        pt_c = compute_contrasts(pt_sc)
        boot_c_list = [compute_contrasts(bs) for bs in boot_sc_list]
        for key, pt_val in pt_c.items():
            scope, met, gating_type, cname = key
            arr = np.array([bc[key] for bc in boot_c_list])
            lo90, hi90 = np.percentile(arr, [5.0, 95.0])
            lo95, hi95 = np.percentile(arr, [2.5, 97.5])
            p_boot = float(min(1.0, 2.0 * min((arr <= 0).mean(), (arr >= 0).mean())))
            within_eq = bool(lo90 > -0.005 and hi90 < 0.005)
            macro_contrast_rows.append(
                dict(
                    analysis=an_name,
                    scope=scope,
                    metric=met,
                    gating_type=gating_type,
                    contrast=cname,
                    estimate=float(pt_val),
                    ci90_lo=float(lo90),
                    ci90_hi=float(hi90),
                    ci95_lo=float(lo95),
                    ci95_hi=float(hi95),
                    p_boot=p_boot,
                    within_eq_pm0005_90ci=within_eq,
                )
            )

        # Per-label scores & key contrasts (90% and 95% CI)
        for j, lab in enumerate(LABELS):
            for met_idx, met_name in [(1, "AUPRC"), (0, "AUROC")]:
                def lbl_series(m_name):
                    pt_v = float(np.mean([pt_uid[model_vec_map[(an_name, m_name, si, j)]][met_idx] for si in range(3)]))
                    b_v = np.array(
                        [np.mean([bu[model_vec_map[(an_name, m_name, si, j)]][met_idx] for si in range(3)]) for bu in boot_uid]
                    )
                    return pt_v, b_v

                pA, bA = lbl_series("A")
                pB, bB = lbl_series("B")
                pC, bC = lbl_series("C")
                pD, bD = lbl_series("D")
                pBp, bBp = lbl_series("B_intonly")
                pDp, bDp = lbl_series("D_intonly")
                d_BA, b_BA = pB - pA, bB - bA
                d_CA, b_CA = pC - pA, bC - bA
                d_DC, b_DC = pD - pC, bD - bC
                d_DB, b_DB = pD - pB, bD - bB
                d_int, b_int = d_DB - d_CA, b_DB - b_CA
                d_DpBp, b_DpBp = pDp - pBp, bDp - bBp
                per_label_rows.append(
                    dict(
                        analysis=an_name,
                        label=lab,
                        is_gated=(lab in GATED_LABELS),
                        val_positives=int(yv[:, j].sum()),
                        metric=met_name,
                        A=pA,
                        B=pB,
                        C=pC,
                        D=pD,
                        B_intonly=pBp,
                        D_intonly=pDp,
                        B_minus_A=d_BA,
                        B_minus_A_ci95_lo=float(np.percentile(b_BA, 2.5)),
                        B_minus_A_ci95_hi=float(np.percentile(b_BA, 97.5)),
                        C_minus_A=d_CA,
                        C_minus_A_ci95_lo=float(np.percentile(b_CA, 2.5)),
                        C_minus_A_ci95_hi=float(np.percentile(b_CA, 97.5)),
                        D_minus_C=d_DC,
                        D_minus_C_ci95_lo=float(np.percentile(b_DC, 2.5)),
                        D_minus_C_ci95_hi=float(np.percentile(b_DC, 97.5)),
                        D_minus_B=d_DB,
                        D_minus_B_ci90_lo=float(np.percentile(b_DB, 5.0)),
                        D_minus_B_ci90_hi=float(np.percentile(b_DB, 95.0)),
                        D_minus_B_ci95_lo=float(np.percentile(b_DB, 2.5)),
                        D_minus_B_ci95_hi=float(np.percentile(b_DB, 97.5)),
                        interaction=d_int,
                        interaction_ci95_lo=float(np.percentile(b_int, 2.5)),
                        interaction_ci95_hi=float(np.percentile(b_int, 97.5)),
                        Dp_minus_Bp=d_DpBp,
                        Dp_minus_Bp_ci95_lo=float(np.percentile(b_DpBp, 2.5)),
                        Dp_minus_Bp_ci95_hi=float(np.percentile(b_DpBp, 97.5)),
                    )
                )

    macro_scores_df = pd.DataFrame(macro_score_rows)
    macro_contrasts_df = pd.DataFrame(macro_contrast_rows)
    per_label_df = pd.DataFrame(per_label_rows)
    macro_scores_df.to_csv(os.path.join(args.out, "macro_scores.csv"), index=False)
    macro_contrasts_df.to_csv(os.path.join(args.out, "macro_contrasts.csv"), index=False)
    per_label_df.to_csv(os.path.join(args.out, "per_label_scores.csv"), index=False)

    # 7. Auxiliary per-(label x stratum) table using main B/D & B'/D' models
    def compute_aux_row(meta_row):
        lab = meta_row["label"]
        col = meta_row["stratum"]
        sign = meta_row["expected_sign"]
        j = LABELS.index(lab)
        Xv = stv[col].values.astype(int)
        Xf = stf[col].values.astype(int)
        yj, yfj = yv[:, j], yf[:, j]
        m1, m0 = Xv == 1, Xv == 0
        min_val_cell = min(
            int(yj[m1].sum()),
            int((1 - yj[m1]).sum()),
            int(yj[m0].sum()),
            int((1 - yj[m0]).sum()),
        )

        # Conditional log-OR of X given S (3-seed mean logit of S)
        sv_m = np.mean([Sv["DGRNet", k][:, j] for k in SEEDS], axis=0)
        sf_m = np.mean([Sf["DGRNet", k][:, j] for k in SEEDS], axis=0)
        gf_m = np.mean([Sf["ECGFounder-Frozen", k][:, j] for k in SEEDS], axis=0)
        p_tf, se_tf, pv_tf = fit_logit_wald(yfj, np.c_[sf_m, Xf], sw=w_pat, C=1e6)
        p_val, se_val, pv_val = fit_logit_wald(yj, np.c_[sv_m, Xv], sw=None, C=1e6)

        # G shift coef on T_fusion
        Zf_wls = np.column_stack([np.ones_like(sf_m), sf_m, Xf])
        w_sqrt = np.sqrt(w_pat)
        beta_g = np.linalg.lstsq(Zf_wls * w_sqrt[:, None], gf_m * w_sqrt, rcond=None)[0]

        row = dict(
            label=lab,
            stratum=col,
            expected_sign=sign,
            included_in_main=bool(meta_row["included_in_main"]),
            tf_pos_ecgs=int(meta_row["tf_pos_ecgs"]),
            tf_pos_pat=int(meta_row["tf_pos_pat"]),
            val_pos1=int(meta_row["val_pos1"]),
            val_neg1=int(meta_row["val_neg1"]),
            S_logOR_X_tf=float(p_tf[2]),
            S_logOR_X_tf_se=float(se_tf[2]),
            S_logOR_X_tf_p=float(pv_tf[2]),
            S_logOR_X_val=float(p_val[2]),
            S_logOR_X_val_se=float(se_val[2]),
            S_logOR_X_val_p=float(pv_val[2]),
            G_shift_coef_tf=float(beta_g[2]),
        )
        if min_val_cell < 30:
            row["note"] = "skipped(<30 in val cell)"
            return row

        sc_list = []
        for si, k in enumerate(SEEDS):
            kp = SEEDS[(si + 1) % 3]
            sc_list.append(
                dict(
                    s=Sv["DGRNet", k][:, j],
                    g=Sv["ECGFounder-Frozen", k][:, j],
                    sp=Sv["DGRNet", kp][:, j],
                    B=decs["main"]["B"][si][:, j],
                    D=decs["main"]["D"][si][:, j],
                    Bp=decs["main"]["B_intonly"][si][:, j],
                    Dp=decs["main"]["D_intonly"][si][:, j],
                )
            )

        def eval_stratum(y_sub, X_sub, s_sub):
            mm1, mm0 = X_sub == 1, X_sub == 0
            yy1, yy0 = y_sub[mm1], y_sub[mm0]
            keys = ["Iw", "Iw_null", "Gain1_DB", "Gain0_DB", "Iinc_DB", "Gain1_DBp", "Gain0_DBp", "Iinc_DBp"]
            acc = {kk: [] for kk in keys}
            for d in s_sub:
                a1g, a1s = auc_and_ap_fast(yy1, d["g"][mm1]), auc_and_ap_fast(yy1, d["s"][mm1])
                a0g, a0s = auc_and_ap_fast(yy0, d["g"][mm0]), auc_and_ap_fast(yy0, d["s"][mm0])
                acc["Iw"].append((a1g - a1s) - (a0g - a0s))
                acc["Iw_null"].append((auc_and_ap_fast(yy1, d["sp"][mm1]) - a1s) - (auc_and_ap_fast(yy0, d["sp"][mm0]) - a0s))
                g1 = auc_and_ap_fast(yy1, d["D"][mm1]) - auc_and_ap_fast(yy1, d["B"][mm1])
                g0 = auc_and_ap_fast(yy0, d["D"][mm0]) - auc_and_ap_fast(yy0, d["B"][mm0])
                acc["Gain1_DB"].append(g1)
                acc["Gain0_DB"].append(g0)
                acc["Iinc_DB"].append(g1 - g0)
                g1p = auc_and_ap_fast(yy1, d["Dp"][mm1]) - auc_and_ap_fast(yy1, d["Bp"][mm1])
                g0p = auc_and_ap_fast(yy0, d["Dp"][mm0]) - auc_and_ap_fast(yy0, d["Bp"][mm0])
                acc["Gain1_DBp"].append(g1p)
                acc["Gain0_DBp"].append(g0p)
                acc["Iinc_DBp"].append(g1p - g0p)
            out = {kk: float(np.mean(v)) for kk, v in acc.items()}
            out["Iw_null"] = float(np.sqrt(np.mean(np.square(acc["Iw_null"]))))
            return out

        pt_st = eval_stratum(yj, Xv, sc_list)
        b_st = {kk: np.empty(args.n_boot, dtype=np.float64) for kk in pt_st}
        for bi, ii in enumerate(boots):
            rb = eval_stratum(yj[ii], Xv[ii], [{kk: vv[ii] for kk, vv in d.items()} for d in sc_list])
            for kk in b_st:
                b_st[kk][bi] = rb[kk]

        row.update(pt_st)
        row["Iw_null_rms"] = row.pop("Iw_null")
        for kk in ["Iw", "Gain1_DB", "Gain0_DB", "Iinc_DB", "Gain1_DBp", "Iinc_DBp"]:
            arr = b_st[kk][~np.isnan(b_st[kk])]
            row[kk + "_ci95_lo"], row[kk + "_ci95_hi"] = [float(x) for x in np.percentile(arr, [2.5, 97.5])]
            row[kk + "_p"] = float(min(1.0, 2.0 * min((arr <= 0).mean(), (arr >= 0).mean())))
        row["note"] = ""
        return row

    aux_rows = Parallel(n_jobs=args.n_jobs)(delayed(compute_aux_row)(pair_meta_df.iloc[i]) for i in range(len(pair_meta_df)))
    aux_df = pd.DataFrame(aux_rows)
    done_aux = aux_df["Iw"].notna()
    for kk in ["Iw", "Iinc_DB", "Iinc_DBp"]:
        aux_df.loc[done_aux, kk + "_p_holm"] = holm(aux_df.loc[done_aux, kk + "_p"].values)
        aux_df.loc[done_aux, kk + "_sign_ok"] = np.sign(aux_df.loc[done_aux, kk]) == aux_df.loc[done_aux, "expected_sign"]
    aux_df.to_csv(os.path.join(args.out, "aux_stratum_table.csv"), index=False)

    # 8. Print clean summary report to stdout (also saved as console.txt)
    lines_out = []
    def log_print(s=""):
        print(s)
        lines_out.append(str(s))

    log_print(f"=== OUT3 2x2 FACTORIAL REDESIGN SUMMARY (elapsed {time.time()-t0:.1f}s) ===")
    log_print(f"T_fusion ECGs={len(fid)}, unique patients={len(np.unique(fsubj))}, val patients={N_val} (ZERO test access)")
    log_print(f"T_fusion patient-weighted voltage tertiles: VOLT_LOW <= {lo_tf:.2f} uV, VOLT_HIGH >= {hi_tf:.2f} uV")
    log_print("\n--- 1. Self-Check (Shift-only fake_G) ---")
    log_print(sc_df.to_string(index=False))

    log_print("\n--- 2. Selected L2 Regularization C (5-fold StratifiedGroupKFold on T_fusion, 10x main-effect scaling) ---")
    c_piv = selected_c_df.pivot_table(index=["analysis", "label", "n_concepts"], columns=["model", "seed_k"], values="selected_C")
    log_print(c_piv.to_string())

    for an_name in ("main", "sens_all_v0"):
        log_print(f"\n==================== ANALYSIS: {an_name.upper()} ====================")
        ms = macro_scores_df[(macro_scores_df["analysis"] == an_name)]
        mc = macro_contrasts_df[(macro_contrasts_df["analysis"] == an_name)]
        log_print("\n[Macro Scores (val)]")
        log_print(ms.round(5).to_string(index=False))
        log_print("\n[Macro Contrasts (2,000 paired patient bootstraps; 90% CI for ±0.005 equivalence & 95% CI)]")
        log_print(mc.round(5).to_string(index=False))

    log_print("\n--- 3. Per-Label AUPRC (MAIN analysis) ---")
    pl_ap = per_label_df[(per_label_df["analysis"] == "main") & (per_label_df["metric"] == "AUPRC")][
        ["label", "is_gated", "val_positives", "A", "B", "C", "D", "B_minus_A", "C_minus_A", "D_minus_C", "D_minus_B", "D_minus_B_ci95_lo", "D_minus_B_ci95_hi", "interaction"]
    ]
    log_print(pl_ap.round(5).to_string(index=False))

    log_print("\n--- 4. Auxiliary Per-(Label x Stratum) Table (MAIN models; within-stratum AUROC + S log-OR on X) ---")
    aux_cols = [
        "label", "stratum", "expected_sign", "tf_pos_pat", "val_pos1", "val_neg1",
        "Gain1_DB", "Gain0_DB", "Iinc_DB", "Iinc_DB_ci95_lo", "Iinc_DB_ci95_hi", "Iinc_DB_p_holm",
        "Gain1_DBp", "Iinc_DBp", "Iw", "Iw_ci95_lo", "Iw_ci95_hi", "Iw_p_holm", "Iw_null_rms",
        "S_logOR_X_tf", "S_logOR_X_tf_p", "S_logOR_X_val", "S_logOR_X_val_p", "G_shift_coef_tf", "note"
    ]
    log_print(aux_df[[c for c in aux_cols if c in aux_df]].round(4).to_string(index=False))

    with open(os.path.join(args.out, "console.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines_out) + "\n")


if __name__ == "__main__":
    main()
