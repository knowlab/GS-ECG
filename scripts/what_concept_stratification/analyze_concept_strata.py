#!/usr/bin/env python3
"""Step 1 v2: shift-invariant stratum interactions (val only; combiners fitted on T_fusion).

For each (label, stratum X, expected sign) and each seed pairing k (G_k vs S_k; null S'_k = S_{k+1} vs S_k):
  within-stratum AUC: AUC_x(f) = AUC of f among patients with X = x (positives AND negatives in the stratum).
  Secondary  Iw  = [AUC_1(g) - AUC_1(s)] - [AUC_0(g) - AUC_0(s)].
             Seed-noise reference: Iw' with s' in place of g; its sign is arbitrary and its mean over cyclic pairs
             is identically 0, so we report its magnitude Iw_null_rms = sqrt(mean_k Iw'_k^2).
  Primary    combiners fitted on T_fusion with stratum-specific intercept and weights:
               F_SG  = logit^-1(a + d X + b s + e Xs + c g + f Xg),  F_SS' = same with s'
             Gain_x = AUC_x(F_SG) - AUC_x(F_SS');  Iinc = Gain_1 - Gain_0;  Overall = AUC(F_SG) - AUC(F_SS') on all val.
Seed-pair results are averaged; 95% CIs from a patient-level bootstrap on val (combiners held fixed).
Self-check: a shift-only fake G (g regressed on 1, s, X) must give Iw = 0 and Gain_x(F_S,fake vs F_S) ~ 0.
"""
import argparse, json, os
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from joblib import Parallel, delayed

PLAN = [("MR", "AF_FLUTTER", +1), ("MR", "LAE", +1), ("TR", "AF_FLUTTER", +1), ("TR", "RAE", +1),
        ("LVEF", "LBBB_IVCD", +1), ("LVEF", "INFARCT", +1), ("LVEF", "AF_FLUTTER", +1),
        ("RV", "AF_FLUTTER", +1), ("RV", "RBBB", +1), ("TRV", "AF_FLUTTER", +1), ("TRV", "LAE", +1),
        ("LVWT", "VOLT_HIGH", -1), ("EFF", "VOLT_LOW", -1)]
LABELS = ["LVEF", "LVWT", "AS", "AR", "MR", "TR", "PR", "RV", "EFF", "TRV"]  # = first 10 columns of the run outputs
SEEDS = [2026, 2027, 2028]
R = "runs_v2/p0_core/"


def auc(y, f):
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(f); return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def load(split):
    out = {}
    for m in ["DGRNet", "ECGFounder-Frozen"]:
        for s in SEEDS:
            out[m, s] = logit(np.load(f"{R}{m}_seed{s}/{split}_probs.npy")[:, :10])
    y = np.load(f"{R}DGRNet_seed2026/{split}_labels.npy")[:, :10].astype(int)
    return out, y


def design(X, *scores):
    cols = [X]
    for sc in scores: cols += [sc, X * sc]
    return np.column_stack(cols)


def fit(y, Z):
    m = LogisticRegression(C=1e6, max_iter=5000); m.fit(Z, y); return m


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); k = len(p); adj = np.empty(k); run = 0
    for i, j in enumerate(o): run = max(run, (k - i) * p[j]); adj[j] = min(1, run)
    return adj


def stats_one(y, X, sc):
    """sc: dict name->score (val). returns per-seed-averaged quantities from per-seed score dict list"""
    res = {}
    A = lambda f, m: auc(y[m], f[m])
    m1, m0 = X == 1, X == 0
    vals = {k: [] for k in ["Iw", "Iw_null", "Gain1", "Gain0", "Iinc", "Overall", "AUC1_G", "AUC1_S", "AUC0_G", "AUC0_S"]}
    for d in sc:
        g, s, sp, fsg, fss = d["g"], d["s"], d["sp"], d["fsg"], d["fss"]
        a1g, a1s, a0g, a0s = A(g, m1), A(s, m1), A(g, m0), A(s, m0)
        vals["AUC1_G"].append(a1g); vals["AUC1_S"].append(a1s); vals["AUC0_G"].append(a0g); vals["AUC0_S"].append(a0s)
        vals["Iw"].append((a1g - a1s) - (a0g - a0s))
        vals["Iw_null"].append((A(sp, m1) - a1s) - (A(sp, m0) - a0s))
        g1 = A(fsg, m1) - A(fss, m1); g0 = A(fsg, m0) - A(fss, m0)
        vals["Gain1"].append(g1); vals["Gain0"].append(g0); vals["Iinc"].append(g1 - g0)
        vals["Overall"].append(auc(y, fsg) - auc(y, fss))
    out = {k: float(np.mean(v)) for k, v in vals.items()}
    out["Iw_null"] = float(np.sqrt(np.mean(np.square(vals["Iw_null"]))))
    return out


def run_test(lab, col, sign, Sv, yv, Sf, yf, Xv, Xf, n_boot, min_n, seed):
    j = LABELS.index(lab); yj, yfj = yv[:, j], yf[:, j]
    cnt = dict(pos1=int(yj[Xv == 1].sum()), neg1=int((1 - yj[Xv == 1]).sum()),
               pos0=int(yj[Xv == 0].sum()), neg0=int((1 - yj[Xv == 0]).sum()))
    row = dict(label=lab, stratum=col, expected_sign=sign, **cnt)
    if min(cnt.values()) < min_n:
        row["note"] = f"skipped: <{min_n} positives or negatives in a stratum"; return row, None
    sc, check = [], []
    for i, k in enumerate(SEEDS):
        kp = SEEDS[(i + 1) % 3]
        s, g, sp = Sv["DGRNet", k][:, j], Sv["ECGFounder-Frozen", k][:, j], Sv["DGRNet", kp][:, j]
        sf, gf, spf = Sf["DGRNet", k][:, j], Sf["ECGFounder-Frozen", k][:, j], Sf["DGRNet", kp][:, j]
        msg = fit(yfj, design(Xf, sf, gf)); mss = fit(yfj, design(Xf, sf, spf))
        fsg = msg.decision_function(design(Xv, s, g)); fss = mss.decision_function(design(Xv, s, sp))
        sc.append(dict(g=g, s=s, sp=sp, fsg=fsg, fss=fss))
        # self-check: shift-only fake G (projection of g on 1, s, X fitted on T_fusion)
        Zf = np.column_stack([np.ones_like(sf), sf, Xf]); beta = np.linalg.lstsq(Zf, gf, rcond=None)[0]
        fake = np.column_stack([np.ones_like(s), s, Xv]) @ beta; fakef = Zf @ beta
        A = lambda f, m: auc(yj[m], f[m])
        iw_fake = (A(fake, Xv == 1) - A(s, Xv == 1)) - (A(fake, Xv == 0) - A(s, Xv == 0))
        ms = fit(yfj, design(Xf, sf)); mf = fit(yfj, design(Xf, sf, fakef))
        fs_, ff_ = ms.decision_function(design(Xv, s)), mf.decision_function(design(Xv, s, fake))
        gfake = max(abs(A(ff_, Xv == x) - A(fs_, Xv == x)) for x in (0, 1))
        check.append((iw_fake, gfake, beta[2]))
    point = stats_one(yj, Xv, sc)
    rng = np.random.RandomState(seed); N = len(yj); boots = {k: [] for k in ["Iw", "Iw_null", "Gain1", "Gain0", "Iinc", "Overall"]}
    for _ in range(n_boot):
        ii = rng.randint(0, N, N)
        b = stats_one(yj[ii], Xv[ii], [{k: v[ii] for k, v in d.items()} for d in sc])
        for k in boots: boots[k].append(b[k])
    row.update(point)
    for k, v in boots.items():
        v = np.array(v); v = v[~np.isnan(v)]
        row[k + "_lo"], row[k + "_hi"] = np.percentile(v, [2.5, 97.5])
        row[k + "_p"] = float(min(1, 2 * min((v <= 0).mean(), (v >= 0).mean())))
    row["Iw_null_rms"] = row.pop("Iw_null"); row["Iw_null_rms_q95"] = float(np.percentile(boots["Iw_null"], 95))
    for x in ["Iw_null_lo", "Iw_null_hi", "Iw_null_p"]: row.pop(x)
    row["check_Iw_fake_maxabs"] = max(abs(c[0]) for c in check)
    row["check_gain_fake_maxabs"] = max(c[1] for c in check)
    row["G_shift_coef_mean"] = float(np.mean([c[2] for c in check]))
    return row, boots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strata", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=2000); ap.add_argument("--min_n", type=int, default=30)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    st = pd.read_csv(a.strata).set_index("study_id")
    vid = pd.read_csv("manifests_v2/val_row_map.csv").ecg_study_id.values
    fid = pd.read_csv("runs_v2/knowledge_step1/data/tfusion_ids.csv").study_id.values
    assert (np.load(f"{R}DGRNet_seed2026/fusion_indices.npy") == np.load("manifests_v2/fusion_indices.npy")).all()
    Sv, yv = load("val"); Sf, yf = load("fusion")
    jobs = []
    for lab, col, sign in PLAN:
        Xv = st.loc[vid, col].values.astype(int); Xf = st.loc[fid, col].values.astype(int)
        jobs.append(delayed(run_test)(lab, col, sign, Sv, yv, Sf, yf, Xv, Xf, a.n_boot, a.min_n, 0))
    out = Parallel(n_jobs=13)(jobs)
    df = pd.DataFrame([r for r, _ in out])
    done = df["Iinc"].notna() if "Iinc" in df else pd.Series(False, index=df.index)
    for k in ["Iinc", "Iw"]:
        df.loc[done, k + "_p_holm"] = holm(df.loc[done, k + "_p"].values)
        df.loc[done, k + "_sign_as_predicted"] = np.sign(df.loc[done, k]) == df.loc[done, "expected_sign"]
    df.to_csv(os.path.join(a.out, "strata_results_v2.csv"), index=False)
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 50)
    c1 = ["label", "stratum", "expected_sign", "pos1", "neg1", "Iinc", "Iinc_lo", "Iinc_hi", "Iinc_p_holm", "Gain1", "Gain1_lo", "Gain1_hi", "Gain0", "Overall", "Overall_lo", "Overall_hi"]
    c2 = ["label", "stratum", "Iw", "Iw_lo", "Iw_hi", "Iw_p_holm", "Iw_null_rms", "Iw_null_rms_q95", "AUC1_G", "AUC1_S", "AUC0_G", "AUC0_S"]
    c3 = ["label", "stratum", "check_Iw_fake_maxabs", "check_gain_fake_maxabs", "G_shift_coef_mean", "note"]
    for c in (c1, c2, c3): print(df[[x for x in c if x in df]].round(4).to_string(index=False)); print()
    for k in ["Iinc", "Iw"]:
        d = df[done]
        print(f"{k}: analysed {len(d)} | sign as predicted {int(d[k + '_sign_as_predicted'].sum())} | "
              f"95% CI excludes 0 {int(((d[k + '_lo'] > 0) | (d[k + '_hi'] < 0)).sum())} | Holm<0.05 {int((d[k + '_p_holm'] < 0.05).sum())}")


if __name__ == "__main__":
    main()
