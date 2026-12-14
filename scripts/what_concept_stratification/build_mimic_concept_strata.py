#!/usr/bin/env python3
"""Build strata.csv (study_id + 0/1 columns) for strata_analysis.py.

(a) Concept flags from MIMIC-IV-ECG machine_measurements.csv: Marquette 12SL statements are in the columns
    report_0 ... report_17 (CHECK the column names in your copy; adjust REPORT_PREFIX if needed). A flag is 1 if
    any statement matches the regex. Eyeball ~50 matches per concept before trusting a pattern.
(b) Amplitude strata from a CSV with study_id,amp (see ptp_amplitude below): VOLT_LOW = lowest tertile,
    VOLT_HIGH = highest tertile. Compute amp from the SAME microvolt arrays the models were trained on.

Usage: python build_strata_mimic.py --measurements machine_measurements.csv --amp amp.csv --out strata.csv
"""
import argparse, re
import numpy as np, pandas as pd

REPORT_PREFIX = "report_"
PATTERNS = {
    "AF_FLUTTER": r"atrial fibrillation|atrial flutter",
    "LAE":        r"left atrial (enlargement|abnormality)",
    "RAE":        r"right atrial (enlargement|abnormality)",
    "LBBB_IVCD":  r"left bundle branch block|intraventricular conduction (delay|block)|nonspecific intraventricular",
    "RBBB":       r"right bundle branch block",
    "INFARCT":    r"infarct",
    "LVH":        r"left ventricular hypertrophy",
    "LOW_VOLTAGE_STMT": r"low voltage",
}


def ptp_amplitude(x):
    """x: [N,12,T] microvolt array. Crude voltage proxy: mean over leads of (99th - 1st percentile)."""
    lo, hi = np.percentile(x, [1, 99], axis=2)
    return (hi - lo).mean(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measurements", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--amp", default=None, help="CSV with columns study_id,amp")
    a = ap.parse_args()
    mm = pd.read_csv(a.measurements)
    rc = [c for c in mm.columns if c.startswith(REPORT_PREFIX)]
    if not rc: raise SystemExit("no report_* columns found; check REPORT_PREFIX")
    text = mm[rc].fillna("").astype(str).agg(" | ".join, axis=1).str.lower()
    out = pd.DataFrame({"study_id": mm["study_id"]})
    for k, pat in PATTERNS.items():
        out[k] = text.str.contains(pat, regex=True).astype(int)
        print(k, "prevalence", round(out[k].mean(), 4))
    if a.amp:
        amp = pd.read_csv(a.amp); lo, hi = np.percentile(amp["amp"], [100 / 3, 200 / 3])
        amp["VOLT_LOW"] = (amp["amp"] <= lo).astype(int); amp["VOLT_HIGH"] = (amp["amp"] >= hi).astype(int)
        out = out.merge(amp[["study_id", "VOLT_LOW", "VOLT_HIGH"]], on="study_id", how="left")
    out.to_csv(a.out, index=False); print("wrote", a.out, out.shape)


if __name__ == "__main__":
    main()
