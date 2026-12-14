#!/usr/bin/env python3
"""Verify built MIMIC-IV-Ext-SHD dataset counts against specification tables.

Descriptive counts only (no model loading or evaluation). By default, test-split
metadata and arrays are skipped unless --include-test is explicitly passed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shd.utils.paths import get_path

LABELS = [
    "lvef_lte_45_flag",
    "lvwt_gte_13_flag",
    "aortic_stenosis_moderate_or_greater_flag",
    "aortic_regurgitation_moderate_or_greater_flag",
    "mitral_regurgitation_moderate_or_greater_flag",
    "tricuspid_regurgitation_moderate_or_greater_flag",
    "pulmonary_regurgitation_moderate_or_greater_flag",
    "rv_systolic_dysfunction_moderate_or_greater_flag",
    "pericardial_effusion_moderate_large_flag",
    "tr_max_gte_32_flag",
]
SHD = "shd_moderate_or_greater_flag"
AS_HEMO = "aortic_stenosis_moderate_or_greater_flag__with_hemo"
AS_SHN = "aortic_stenosis_moderate_or_greater_flag__state_hemo_neg"
SHORT = {
    "lvef_lte_45_flag": "LVEF <=45%",
    "lvwt_gte_13_flag": "LVWT >=1.3 cm",
    "aortic_stenosis_moderate_or_greater_flag": "AS",
    "aortic_regurgitation_moderate_or_greater_flag": "AR",
    "mitral_regurgitation_moderate_or_greater_flag": "MR",
    "tricuspid_regurgitation_moderate_or_greater_flag": "TR",
    "pulmonary_regurgitation_moderate_or_greater_flag": "PR",
    "rv_systolic_dysfunction_moderate_or_greater_flag": "RV dysfunction",
    "pericardial_effusion_moderate_large_flag": "Pericardial effusion",
    "tr_max_gte_32_flag": "TR Vmax >=3.2 m/s",
    SHD: "Composite SHD",
}


def fmt(x: object) -> str:
    if isinstance(x, (int, np.integer)):
        return f"{x:,}"
    if isinstance(x, (float, np.floating)):
        return f"{x:,.2f}"
    return str(x)


def same(a: object, b: object, tol: float = 0.0) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) <= tol + 1e-9
    except (TypeError, ValueError):
        return str(a) == str(b)


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(fmt(c) for c in r) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify MIMIC-IV-Ext-SHD build manifests and splits.")
    parser.add_argument("--tables-dir", type=Path, default=get_path("processed", "mimic_iv_ext_shd_tables"))
    parser.add_argument("--splits-dir", type=Path, default=get_path("processed", "mimic_iv_ext_shd_splits"))
    parser.add_argument("--manifests-dir", type=Path, default=get_path("processed", "mimic_iv_ext_shd_manifests"))
    parser.add_argument("--spec-tables-dir", type=Path, default=PROJECT_ROOT / "results" / "cohort_tables")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--include-test",
        action="store_true",
        help="Include test-split verification (disabled by default to preserve locked test seal).",
    )
    args = parser.parse_args()

    summary = {"rows": 0, "diff": 0}

    def cmp_rows(items: list[tuple], tol: float = 0.0) -> list[list]:
        rows = []
        for name, spec, built in items:
            ok = same(spec, built, tol)
            summary["rows"] += 1
            summary["diff"] += 0 if ok else 1
            rows.append([name, spec if spec is not None else "-", built, "MATCH" if ok else "MISMATCH"])
        return rows

    tm = json.loads((args.tables_dir / "build_tables_manifest.json").read_text(encoding="utf-8"))
    bm = json.loads((args.manifests_dir / "build_manifest.json").read_text(encoding="utf-8"))["splits"]
    md = ["## MIMIC-IV-Ext-SHD Build Verification", ""]

    t = tm
    items = [
        ("Total TTE records", 179928, t["tte_total"]),
        ("Prosthetic exclusions (v1)", 8696, t["prosthetic_v1"]),
        ("Prosthetic exclusions (round 1)", 4341, t["prosthetic_round1"]),
        ("Prosthetic exclusions (round 2)", 2641, t["prosthetic_round2"]),
        ("Native-valve TTE records", 164250, t["native_tte"]),
        ("E2-eligible TTE records", 146251, t["E2"]),
        ("v1-eligible ECGs (pre-waveform check)", 774601, t["ecg_v1_eligible_before_waveform_check"]),
        ("Machine quality exclusions", 80, t["ecg_quality_excluded"]),
        ("Waveform check exclusions", 0, t["waveform_excluded_ecgs"]),
        ("v2-eligible ECGs", 774521, t["ecg_v2_eligible"]),
        ("Linked ECGs within 365 days", 222332, t["within_365d"]),
        ("Presumed-negative ECGs (>365 days)", 51434, t["beyond_365d_negative"]),
        ("Total linked ECGs", 273766, t["linked_ecgs"]),
        ("Total linked patients", 50690, t["linked_patients"]),
        ("Distinct linked TTEs within 365 days", 72324, t["distinct_linked_ttes_within_365d"]),
        ("Excluded (>365d, patient ever SHD)", 98342, t["excluded_beyond_365d_patient_ever_shd"]),
        ("ECGs with no subsequent eligible TTE", 402413, t["ecg_v2_eligible"] - t["ecgs_with_future_e2_tte"]),
        ("Native TTEs with LVEF", 157819, t["native_has_lvef"]),
        ("Excluded: missing LVEF", 6431, t["native_no_lvef"]),
        ("Excluded: LVEF present, missing wall thickness", 9828, t["native_lvef_no_wall"]),
        ("Excluded: LVEF & wall present, missing valves", 1740, t["native_lvef_wall_no_valve"]),
        ("E1 sensitivity cohort TTEs", 152871, t["native_E1"]),
        ("Raw MIMIC-IV-ECG records", 800035, t["ecg_filter_v1_no_waveform_check"]["input_ecg_rows"]),
        ("Median ECG-to-TTE gap within 365d (days)", 15.9, round(t["gap_days_within_median"], 1)),
    ]
    md += ["### 1. Cohort & Filtering Counts", "", table(["Item", "Spec", "Built", "Status"], cmp_rows(items)), ""]

    splits_to_check = ["train", "val", "test"] if args.include_test else ["train", "val"]
    rows = []
    for s in splits_to_check:
        for k in ["waveforms", "tabular_features", "labels"]:
            a = np.load(args.splits_dir / f"MIMIC_SHD_{s}_{k}.npy", mmap_mode="r")
            rows.append([s, k, str(tuple(a.shape)), str(a.dtype)])
    md += ["### 2. Exported Array Shapes", "", table(["Split", "Array", "Shape", "Dtype"], rows), ""]
    md += [
        f"Train partition: T_expert={bm['expert']['ecgs']:,} ECGs ({bm['expert']['patients']:,} patients), "
        f"T_fusion={bm['fusion']['ecgs']:,} ECGs ({bm['fusion']['patients']:,} patients).",
        f"Checked {summary['rows']} items; mismatches: {summary['diff']}.",
    ]

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "verification_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        (args.out_dir / "verification_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"checked {summary['rows']} items; mismatches {summary['diff']} (splits={splits_to_check})")


if __name__ == "__main__":
    main()
