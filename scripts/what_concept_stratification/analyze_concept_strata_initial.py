#!/usr/bin/env python3
"""Step 1: who is better where? G-only vs S-only (and GS-ECG vs DGRNet x2) within patient strata.

Pre-specified plan: for each (label, stratum, expected_sign) the quantity of interest is the interaction
    I = D_present - D_absent ,   D = AUC(G) - AUC(S),
tested with a patient-level bootstrap.
ESTIMAND (important): AUC is the CASE-MIX-SPECIFIC AUC = positives who are in the stratum (or outside it) ranked
against ALL negatives. We do not compute AUC inside a stratum, because stratifying on the very concept that
drives the label leaves almost no signal inside the stratum. D_present answers: "among true positives who have the
ECG concept, does G rank them higher than S does?"; D_absent: the same for positives without it. expected_sign = +1 means "G should gain relative to S when the stratum
is present" (G-key concepts); -1 means the opposite (amplitude strata, where S should gain).
AUC (not AUPRC) is the primary metric because AUPRC depends on prevalence, which differs between strata.
AUROC is invariant to monotone transforms, so no calibration is needed for the G-vs-S comparison.

Inputs (npz, one row per patient, same order as strata.csv rows after the join on study_id):
  y [N,L], s [N,L] (S logits), g [N,L] (G echo-head logits), study_id [N]
  optional: p_gs [N,L], p_x2 [N,L]  (GS-ECG and DGRNet x2 probabilities) -> secondary 'fusion gain' interaction
strata.csv : study_id + 0/1 columns (see build_strata_mimic.py)
Usage: python strata_analysis.py --npz val.npz --strata strata.csv --labels labels.json --out OUT [--allow_test]
The script refuses test.npz unless --allow_test is given.
"""
import argparse, json, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

DEFAULT_PLAN = [  # (label, stratum column, expected sign of I) -- from bridge matrix v0 predictions
    ("MR", "AF_FLUTTER", +1), ("MR", "LAE", +1),
    ("TR", "AF_FLUTTER", +1), ("TR", "RAE", +1),
    ("LVEF", "LBBB_IVCD", +1), ("LVEF", "INFARCT", +1), ("LVEF", "AF_FLUTTER", +1),
    ("RV", "AF_FLUTTER", +1), ("RV", "RBBB", +1),
    ("TRV", "AF_FLUTTER", +1), ("TRV", "LAE", +1),
    ("LVWT", "VOLT_HIGH", -1), ("EFF", "VOLT_LOW", -1),
]


def auc(y, p):
    if y.sum() == 0 or y.sum() == len(y): return np.nan
    return roc_auc_score(y, p)


def case_mask(y, b, val):
    """positives with stratum value `val`, plus ALL negatives (the common reference)."""
    return ((b == val) & (y == 1)) | (y == 0)


def group_D(y, s, g, b):
    """returns D_present, D_absent (AUC_G - AUC_S), case-mix-specific"""
    out = []
    for val in (1, 0):
        mask = case_mask(y, b, val)
        out.append(auc(y[mask], g[mask]) - auc(y[mask], s[mask]))
    return out


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True); ap.add_argument("--strata", required=True)
    ap.add_argument("--labels", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--plan", default=None, help="optional JSON list of [label, stratum, expected_sign]")
    ap.add_argument("--min_pos", type=int, default=30, help="min positives in each of the two groups")
    ap.add_argument("--n_boot", type=int, default=500); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow_test", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if os.path.basename(a.npz).startswith("test") and not a.allow_test:
        raise SystemExit("test split is locked: pass --allow_test only after the plan is frozen")
    labels = json.load(open(a.labels)); Z = np.load(a.npz, allow_pickle=True)
    st = pd.read_csv(a.strata)
    ids = pd.Series(Z["study_id"]).astype(str)
    st["study_id"] = st["study_id"].astype(str)
    st = st.set_index("study_id").reindex(ids.values)
    plan = json.load(open(a.plan)) if a.plan else DEFAULT_PLAN
    y, s, g = Z["y"], Z["s"], Z["g"]
    has_fus = "p_gs" in Z.files and "p_x2" in Z.files
    rng = np.random.RandomState(a.seed); N = len(y); rows = []
    boots = [rng.randint(0, N, N) for _ in range(a.n_boot)]
    for lab, col, sign in plan:
        if lab not in labels or col not in st.columns:
            rows.append(dict(label=lab, stratum=col, note="missing label or stratum column")); continue
        j = labels.index(lab); b = st[col].values; ok = ~pd.isna(b); b = np.where(ok, b, -1)
        m = (b >= 0); yj, sj, gj, bj = y[m, j], s[m, j], g[m, j], b[m].astype(int)
        npos_p, npos_a = int(yj[bj == 1].sum()), int(yj[bj == 0].sum())
        r = dict(label=lab, stratum=col, expected_sign=sign, n_present=int((bj == 1).sum()), n_absent=int((bj == 0).sum()),
                 pos_present=npos_p, pos_absent=npos_a)
        if min(npos_p, npos_a) < a.min_pos:
            r["note"] = "skipped: fewer than %d positives in a group" % a.min_pos; rows.append(r); continue
        Dp, Da = group_D(yj, sj, gj, bj)
        mp, ma = case_mask(yj, bj, 1), case_mask(yj, bj, 0)
        r.update(AUC_S_present=auc(yj[mp], sj[mp]), AUC_G_present=auc(yj[mp], gj[mp]),
                 AUC_S_absent=auc(yj[ma], sj[ma]), AUC_G_absent=auc(yj[ma], gj[ma]),
                 D_present=Dp, D_absent=Da, I=Dp - Da)
        Is = []
        for ii in boots:
            mm = m[ii]; yy, ss, gg, bb = y[ii, j][mm], s[ii, j][mm], g[ii, j][mm], b[ii][mm].astype(int)
            d = group_D(yy, ss, gg, bb); Is.append(d[0] - d[1])
        Is = np.array(Is); Is = Is[~np.isnan(Is)]
        r["I_ci_lo"], r["I_ci_hi"] = np.percentile(Is, [2.5, 97.5])
        r["p_boot"] = float(min(1.0, 2 * min((Is <= 0).mean(), (Is >= 0).mean())))
        r["sign_as_predicted"] = bool(np.sign(r["I"]) == sign)
        if has_fus:
            pg, px = Z["p_gs"][m, j], Z["p_x2"][m, j]
            def gain(mask): return auc(yj[mask], pg[mask]) - auc(yj[mask], px[mask])
            r["fusion_gain_present"] = gain(mp); r["fusion_gain_absent"] = gain(ma)
            r["fusion_gain_I"] = r["fusion_gain_present"] - r["fusion_gain_absent"]
        rows.append(r)
    df = pd.DataFrame(rows)
    if "p_boot" in df:
        mask = df["p_boot"].notna()
        df.loc[mask, "p_holm"] = holm(df.loc[mask, "p_boot"].values)
    df.to_csv(os.path.join(a.out, "strata_results.csv"), index=False)
    pd.set_option("display.width", 250)
    cols = [c for c in ["label", "stratum", "expected_sign", "n_present", "pos_present", "pos_absent", "D_present", "D_absent", "I", "I_ci_lo", "I_ci_hi", "sign_as_predicted", "p_holm", "note"] if c in df]
    print(df[cols].round(3).to_string(index=False))
    if "sign_as_predicted" in df:
        done = df["sign_as_predicted"].notna()
        print("\nanalysed:", int(done.sum()), "of", len(df), "| sign as predicted:", int(df.loc[done, "sign_as_predicted"].sum()),
              "| 95%% CI excludes 0: %d" % int(((df["I_ci_lo"] > 0) | (df["I_ci_hi"] < 0)).sum()))


if __name__ == "__main__":
    main()
