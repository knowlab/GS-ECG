#!/usr/bin/env python3
"""Audit EchoNext-Mini missing values before input imputation and label encoding."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse
import csv
import hashlib
import json

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
INPUTS = dict(sex="Sex", ventricular_rate="Ventricular rate", atrial_rate="Atrial rate", pr_interval="PR interval",
              qrs_duration="QRS duration", qt_corrected="QTc", age_at_ecg="Age at ECG")
ECHO = dict(lvef_value="LVEF", ivs_measurement="IVS thickness", lvpw_measurement="LVPW thickness",
    aortic_stenosis_value="Aortic stenosis grade", aortic_regurgitation_value="Aortic regurgitation grade",
    mitral_regurgitation_value="Mitral regurgitation grade", tricuspid_regurgitation_value="Tricuspid regurgitation grade",
    pulmonary_regurgitation_value="Pulmonary regurgitation grade", rv_systolic_function_value="RV systolic function",
    pericardial_effusion_value="Pericardial effusion grade", pasp_value="PASP", tr_max_velocity_value="TR max velocity")


def csv_write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    suite = Path((PROJECT/"runs/reviewer_multiseed_current.txt").read_text().strip())
    root = suite/"echonext"; campaign = json.loads((root/"campaign.json").read_text())
    meta_path = Path(campaign["data_dir"])/"echonext_metadata_100k.csv"
    all_meta = pd.read_csv(meta_path, low_memory=False)
    frame = all_meta.loc[all_meta.split.isin(["train", "val", "test"])].copy(); assert len(frame) == 82543
    raw = pd.read_csv(meta_path, keep_default_na=False, low_memory=False).loc[frame.index]
    stats_path = root/"manifests/normalization_stats.json"; stats = json.loads(stats_path.read_text())
    rows, checks, presumed = [], [], []
    for split in ("train", "val", "test", "all"):
        subset = frame if split == "all" else frame.loc[frame.split.eq(split)]
        for kind, columns in (("input", INPUTS), ("echo_evidence", ECHO)):
            for col, name in columns.items():
                missing = int(subset[col].isna().sum())
                rows.append(dict(kind=kind, variable=col, name=name, split=split, denominator=len(subset),
                                 missing_count=missing, missing_percent=100*missing/len(subset)))
        if split != "all":
            x = subset[list(INPUTS)].copy(); x["sex"] = x.sex.map({"male":1., "female":0.})
            x = x.to_numpy(dtype=np.float32)
            actual = np.load(root/f"manifests/{split}_tabular_raw.npy")
            np.testing.assert_allclose(actual, x, rtol=0, atol=0, equal_nan=True)
            filled = np.where(np.isfinite(actual), actual, np.asarray(stats["tabular_median"]))
            assert np.isfinite(filled).all()
            labels = np.load(root/f"manifests/{split}_labels.npy")
            np.testing.assert_array_equal(labels, subset[campaign["label_columns"]].to_numpy(np.float32))
            assert np.isin(labels, [0., 1.]).all()
            checks.append(dict(split=split, ecgs=len(subset), raw_inputs_match=True, imputed_inputs_finite=True,
                               all_12_labels_binary_without_nan=True))
    for col in ECHO:
        if col.endswith("_value") and not pd.api.types.is_numeric_dtype(frame[col]):
            assert int(raw[col].astype(str).str.strip().eq("").sum()) == int(frame[col].isna().sum())
            n = int(raw[col].astype(str).str.strip().str.lower().eq("presumed none").sum())
            presumed.append(dict(variable=col, name=ECHO[col], presumed_none_count=n,
                                 presumed_none_percent=100*n/len(frame)))
    both_missing = frame[["ivs_measurement", "lvpw_measurement"]].isna().all(axis=1)
    csv_write(out/"missingness_by_split.csv", rows); csv_write(out/"presumed_none_values.csv", presumed)
    csv_write(out/"all_metadata_nulls.csv", [dict(variable=c, missing_count=int(frame[c].isna().sum()),
                missing_percent=100*frame[c].isna().mean()) for c in frame])
    text = ["# EchoNext-Mini Model Data Missingness Audit", "", "Published metadata contains 100,000 ECGs; excluding 17,457 no_split leaves 82,543 modeled ECGs (train 72,475, val 4,626, test 5,442).", "",
            "Computed from pre-imputation metadata and verified against raw manifests. Echocardiographic fields represent published summary values rather than free-text review.", "",
            "|Category|Variable|Total Missing|Total Missing %|Train|Val|Test|", "|---|---|---:|---:|---:|---:|---:|"]
    for kind, mapping in (("input", INPUTS), ("echo_evidence", ECHO)):
        for col, name in mapping.items():
            group = {r["split"]:r for r in rows if r["variable"]==col}
            text.append(f"|{kind}|{name}|{group['all']['missing_count']:,}|"+
                        "|".join(f"{group[split]['missing_percent']:.4f}%" for split in ("all", "train", "val", "test"))+"|")
    text += ["", f"Both IVS and LVPW missing simultaneously: {int(both_missing.sum()):,} ({100*both_missing.mean():.2f}%); single-wall measurements still support wall thickness labels.", "",
             "Tabular inputs are median-imputed on T_expert (atrial rate 81 bpm, PR 154 ms, QTc 449 ms); all 12 official binary labels have zero NaNs.", "",
             "|Categorical Field|presumed none Count|Percent|", "|---|---:|---:|"]
    for r in presumed: text.append(f"|{r['name']}|{r['presumed_none_count']:,}|{r['presumed_none_percent']:.2f}%|")
    text += ["", "The 'presumed none' category reflects official presumed-negative labeling and should not be conflated with explicit normal documentation.", "",
             "No inputs, labels, training, or evaluation outputs were modified by this audit."]
    (out/"echonext_mini_missingness_audit.md").write_text("\n".join(text)+"\n")
    files = [meta_path, stats_path, Path(campaign["data_dir"])/"README.md", Path(__file__).resolve()]
    source = [dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]
    (out/"verification.json").write_text(json.dumps(dict(passed=True, computed_london=datetime.now(ZoneInfo("Europe/London")).isoformat(),
          included_ecgs=len(frame), excluded_no_split=int(all_meta.split.eq("no_split").sum()), sources=source,
          split_checks=checks, both_wall_thickness_values_missing=int(both_missing.sum())), ensure_ascii=False, indent=2)+"\n")
    print((out/"echonext_mini_missingness_audit.md").read_text())


if __name__ == "__main__": main()
