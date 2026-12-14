#!/usr/bin/env python3
"""Audit raw inputs and existing label-evidence coverage for final MIMIC ECGs."""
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
FEATURES = dict(sex="Sex", ventricular_rate="Ventricular rate", pr_interval="PR interval",
                qrs_duration="QRS duration", qt_corrected="QTc", age_at_ecg="Age at ECG")
LABELS = dict(lvef_lte_45_flag="LVEF", lvwt_gte_13_flag="LV wall thickness",
    aortic_stenosis_moderate_or_greater_flag="Aortic stenosis grade",
    aortic_regurgitation_moderate_or_greater_flag="Aortic regurgitation grade",
    mitral_regurgitation_moderate_or_greater_flag="Mitral regurgitation grade",
    tricuspid_regurgitation_moderate_or_greater_flag="Tricuspid regurgitation grade",
    pulmonary_regurgitation_moderate_or_greater_flag="Pulmonary regurgitation grade",
    rv_systolic_dysfunction_moderate_or_greater_flag="RV systolic function",
    pericardial_effusion_moderate_large_flag="Pericardial effusion grade",
    tr_max_gte_32_flag="TR velocity / gradient proxy")


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evidence-audit", type=Path, default=PROJECT/"reports/tte_label_record_coverage_20261023_170300")
    args = parser.parse_args(); out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    suite = Path((PROJECT/"runs/reviewer_multiseed_current.txt").read_text().strip())
    metadata = PROJECT/"split_outputs/mimic_shd_metadata.parquet"
    frame = pd.read_parquet(metadata); assert len(frame) == 188273
    stats_path = suite/"mimic/manifests/normalization_stats.json"
    stats = json.loads(stats_path.read_text()); median = np.asarray(stats["tabular_median"])
    rows, checks = [], []
    for split in ("train", "val", "test", "all"):
        subset = frame if split == "all" else frame.loc[frame.split.eq(split)].sort_values("row_index_in_split")
        for col, name in FEATURES.items():
            missing = int(subset[col].isna().sum())
            rows.append(dict(variable=col, name=name, split=split, denominator=len(subset), missing_count=missing,
                             missing_percent=100*missing/len(subset)))
        if split != "all":
            raw = np.load(suite/f"mimic/manifests/{split}_tabular_raw.npy")
            np.testing.assert_allclose(raw, subset[list(FEATURES)].to_numpy(), equal_nan=True, rtol=0, atol=0)
            filled = np.where(np.isfinite(raw), raw, median)
            assert np.isfinite(filled).all()
            exported = np.load(PROJECT/f"split_outputs/MIMIC_SHD_{split}_labels.npy")
            assert np.isin(exported, [0, 1]).all()
            np.testing.assert_array_equal(exported, subset[list(LABELS)+["shd_moderate_or_greater_flag"]].to_numpy())
            checks.append(dict(split=split, n=len(subset), raw_inputs_match_metadata=True,
                               finite_after_imputation=True, all_11_labels_binary_without_nan=True))
    save_csv(out/"input_missingness_by_split.csv", rows)
    all_columns = [dict(variable=col, null_count=int(frame[col].isna().sum()),
                        null_percent=100*frame[col].isna().mean()) for col in frame]
    save_csv(out/"all_metadata_columns_nulls.csv", all_columns)
    evidence_path = args.evidence_audit/"final_ecg_label_coverage.csv"
    evidence = pd.read_csv(evidence_path)
    assert all(evidence.loc[evidence.split.eq(split), "total_ecgs"].eq(int(frame.split.eq(split).sum())).all()
               for split in ("train", "val", "test"))
    evidence.to_csv(out/"label_evidence_missingness_by_split.csv", index=False, encoding="utf-8-sig")
    def percent_input(col, split):
        return next(r["missing_percent"] for r in rows if r["variable"] == col and r["split"] == split)
    text = ["# MIMIC Dataset Variable Missingness Audit", "", "Evaluated across exported split metadata and raw feature manifests prior to median imputation.", "",
            "|Model Input|Total Missing|All|Train|Val|Test|", "|---|---:|---:|---:|---:|---:|"]
    for col, name in FEATURES.items():
        n = next(r["missing_count"] for r in rows if r["variable"] == col and r["split"] == "all")
        text.append(f"|{name}|{n:,}|"+"|".join(f"{percent_input(col, split):.2f}%" for split in ("all", "train", "val", "test"))+"|")
    text += ["", f"Structured inputs use T_expert training medians for imputation (PR median = {median[2]:g} ms). All 11 binary targets are encoded as 0/1 with no NaNs.", "",
             "|Label Evidence|ECGs Without Recorded Value|All|Train|Val|Test|", "|---|---:|---:|---:|---:|---:|"]
    for col, name in LABELS.items():
        group = evidence.loc[evidence.label.eq(col)].set_index("split")
        text.append(f"|{name}|{int(group.loc['all','no_recorded_value_in_any_paired_tte']):,}|"+
                    "|".join(f"{group.loc[split,'percentage']:.2f}%" for split in ("all", "train", "val", "test"))+"|")
    text += ["", "Aortic stenosis text grading does not include supplementary hemodynamic Vmax/gradient/AVA confirmation; composite SHD is derived as the logical OR of the 10 component labels.", "",
             "This audit is strictly read-only and modifies no inputs, labels, or models."]
    (out/"dataset_missingness_audit.md").write_text("\n".join(text)+"\n")
    sources = [metadata, stats_path, evidence_path, Path(__file__).resolve()]
    manifest = [dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources]
    (out/"verification.json").write_text(json.dumps(dict(passed=True, computed_london=datetime.now(ZoneInfo("Europe/London")).isoformat(),
          suite=str(suite), sources=manifest, split_checks=checks), ensure_ascii=False, indent=2)+"\n")
    print((out/"dataset_missingness_audit.md").read_text())


if __name__ == "__main__": main()
