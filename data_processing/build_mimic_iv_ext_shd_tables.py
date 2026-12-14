#!/usr/bin/env python3
"""Build MIMIC-IV-Ext-SHD tables (spec v2-draft-3).

Steps (spec sections in brackets):
  1. ECG inclusion: v1 rules, waveform-file check, machine-quality exclusions            [s5]
  2. TTE: prosthetic/repair/TAVR exclusion (v1 + round 1 + round 2), E2 eligibility,
     10 component labels (binary + tri-state), composite SHD, AS sensitivity columns     [s4]
  3. ECG-TTE linkage: nearest eligible TTE at/after the ECG; <=365 d labels from that
     TTE; >365 d presumed-negative only if the patient never had composite SHD            [s6]
  4. Outputs to outputs_v2/                                                               [s10]

The ECG/TTE logic matches the audited MIMIC-IV-Ext-SHD specification; pure-Python
WFDB header checks and ECG record loaders are provided by data_processing/wfdb_io.py.
Only descriptive counts are produced; no model is trained or evaluated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wfdb_io as v1  # noqa: E402  (self-contained pure-Python WFDB & ECG I/O helpers)

SPEC_VERSION = "v2-draft-3"
POS, NEG, UNK = "pos", "neg", "unk"
BEYOND = "beyond_365d_negative"

# ----------------------------------------------------------------------------- constants (spec 4.1)
FIELDS = {
    "lvef", "biplane_lvef", "lvef_3d", "rest_lvef", "lvef_upper", "rest_lvef_upper", "lv_function1", "lv_function2",
    "septal_thickness", "inf_lat_thickness", "lv_wall_thickness",
    "aortic_stenosis", "av_pk_vel", "av_mean_grad", "av_pk_grad", "av_area_continuity", "aortic_regurg", "ar_pr_halftime",
    "mitral_regurg", "mr_jet", "tricuspid_regurg", "tr_jet", "tr_shadowing", "pulm_regurg",
    "rv_function", "tapse", "pericardial_effusion", "tr_velocity", "tr_mmhg", "tv_est_pa_press_min",
    "pasp_underestimated_tr",
}
PROSTHETIC_CODES = {
    "avr_structure1", "avr_structure2", "mvr_structure1", "mvr_structure2", "mvr_structure3",
    "pvr_structure1", "pvr_structure2", "tvr_structure1", "tvr_structure2", "tvr_structure3",
}
# v1 rule (baseline prosthetic-valve pattern)
PROSTHETIC_PATTERN_V1 = (
    r"\b(?:prosthe|replacement|repair|annuloplasty|tavr|clip|mechanical|bioprosthetic|"
    r"valve structure|avr valve|mvr valve|pvr valve|tvr valve)\b"
)
# round 1: v1 regex with the word boundary removed from 'prosth' plus the device/ring wording found in the audit
# (Bioprosthesis, Other prosthesis, Annular ring, MitraClip, Trace (NL for prosthesis), ...); same expression as 01b.
PROSTHETIC_PATTERN_ROUND1 = (
    r"prosth|bioprosth|mechanical valve|s/p avr|s/p mvr|tavr|tavi|mitraclip|valve replacement|annuloplasty|ring|valve repair"
)
PROSTHETIC_DESC_ROUND1 = r"prosth"
# round 2: device / valve names in leaflet and jet fields (exact result match)
PROSTHETIC_ROUND2 = {
    "av_leaflets": ["CoreValve", "Evolut", "Sapien 3", "Edwards-Sapien", "AVR homograft", "Lotus",
                    "Single tilting disk", "Ball and Cage"],
    "mv_leaflets": ["Bileaflet", "Ball and cage", "Sapien 3 TMVR", "Edwards-Sapien"],
    "tv_leaflets": ["Triclip"],
    "mr_jet": ["Valvular & paravalvular"],
}

# ----------------------------------------------------------------------------- label maps (spec 4.3)
CAT_MAP = {
    "aortic_stenosis": {
        POS: ["Mod (1.0-1.5cm2)", "Mod to severe (0.8-1.0cm2)", "Severe (<1.0cm2)", "Severe (<0.6cm2/m2)",
              "Very severe (>5m/s;>60mmHg)", "Low flow/low gradient severe"],
        NEG: ["Minimal", "Mild (>1.5cm2)", "None, incr vel high output", "None, incr grad from AR/stroke vol"],
        UNK: ["Present - not quantified", "Cannot exclude"],
    },
    "aortic_regurg": {
        POS: ["Mod [2+]", "Mod-severe [3+]", "Severe [4+]"],
        NEG: ["Trace", "Mild [1+]", "Mild-mod [1-2+]", "Trace (NL for prosthesis)"],
        UNK: ["Present"],
    },
    "mitral_regurg": {
        POS: ["Mod [2+]", "Moderate-severe (3+)", "Severe (4+)"],
        NEG: ["Trivial", "Physiologic", "Mild (1+)", "Mild-moderate (1-2+)"],
        UNK: ["Present, can't qualify", "Incr MV grad from MR"],
    },
    "tricuspid_regurg": {
        POS: ["Mod [2+]", "Mod-severe [3+]", "Severe [4+]", "Torrential [4+++]"],
        NEG: ["Trivial", "Physiologic", "Mild [1+]", "Mild-mod [1-2+]"],
        UNK: ["Present, can't qualify"],
    },
    "pulm_regurg": {
        POS: ["Significant", "Mod/severe", "Severe"],
        NEG: ["Physiologic", "Mild"],
        UNK: ["Increased PI end-diastolic velocity (>1.3m/s)"],
    },
    "rv_function": {
        POS: ["Moderate global RV hypo", "Severe global hypo"],
        NEG: ["Nl RV function", "Low normal function", "Mild global RV hypo", "Hyperdynamic",
              "Apical free wall hypo", "Basal RV hypo (McConnell's sign)"],
        UNK: ["RV not well seen", "Cannot assess RV function", "RV function depressed"],  # decision #5
    },
    "pericardial_effusion": {
        POS: ["Moderate (1.0-2.0cm)", "Moderate-large", "Large (>2.0cm)"],
        NEG: ["Trivial", "Very small (<0.5cm)", "Small (<1.0cm)", "Small-moderate", "Anterior fat pad"],
        UNK: [],
    },
}
LABEL_OF = {
    "aortic_stenosis": "aortic_stenosis_moderate_or_greater_flag",
    "aortic_regurg": "aortic_regurgitation_moderate_or_greater_flag",
    "mitral_regurg": "mitral_regurgitation_moderate_or_greater_flag",
    "tricuspid_regurg": "tricuspid_regurgitation_moderate_or_greater_flag",
    "pulm_regurg": "pulmonary_regurgitation_moderate_or_greater_flag",
    "rv_function": "rv_systolic_dysfunction_moderate_or_greater_flag",
    "pericardial_effusion": "pericardial_effusion_moderate_large_flag",
}
LABELS = ["lvef_lte_45_flag", "lvwt_gte_13_flag"] + [LABEL_OF[k] for k in (
    "aortic_stenosis", "aortic_regurg", "mitral_regurg", "tricuspid_regurg", "pulm_regurg", "rv_function",
    "pericardial_effusion")] + ["tr_max_gte_32_flag"]
assert LABELS == v1.COMPONENT_LABEL_COLUMNS
SHD = "shd_moderate_or_greater_flag"
CORE4 = ["lvef_lte_45_flag", "lvwt_gte_13_flag", "mitral_regurgitation_moderate_or_greater_flag",
         "tricuspid_regurgitation_moderate_or_greater_flag"]
AS_LABEL = "aortic_stenosis_moderate_or_greater_flag"
AS_HEMO = f"{AS_LABEL}__with_hemo"
AS_STATE_HEMO_NEG = f"{AS_LABEL}__state_hemo_neg"
VALVE_GRADES = ["aortic_stenosis", "aortic_regurg", "mitral_regurg", "tricuspid_regurg", "pulm_regurg"]
WINDOW_DAYS = 365.0

# expected numbers (spec) -- recorded in the manifest for the verification report; not enforced here
SPEC_EXPECTED = {
    "tte_total": 179928, "prosthetic_v1": 8696, "prosthetic_round1": 4341, "prosthetic_round2": 2641,
    "native_tte": 164250, "E2": 146251, "ecg_v1_eligible": 774601, "ecg_quality_excluded": 80,
    "ecg_v2_eligible": 774521, "within_365d": 222332, "beyond_365d_negative": 51434, "linked_ecgs": 273766,
    "linked_patients": 50690,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build MIMIC-IV-Ext-SHD tables.")
    p.add_argument("--echo-dir", type=Path, default=PROJECT_DIR / "data" / "raw" / "mimic_iv_echo")
    p.add_argument("--ecg-dir", type=Path, default=PROJECT_DIR / "data" / "raw" / "mimic_iv_ecg")
    p.add_argument("--mimic-hosp-dir", type=Path,
                   default=PROJECT_DIR / "data" / "raw" / "mimic_iv_hosp")
    p.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "data" / "processed" / "mimic_shd_v2" / "tables")
    p.add_argument("--chunksize", type=int, default=2_000_000)
    p.add_argument("--waveform-workers", type=int, default=32)
    return p.parse_args()


# ----------------------------------------------------------------------------- ECG (spec 5)
QUALITY_RULES = {
    "poor_quality": r"poor (?:data )?quality|technically (?:poor|difficult|unsatisfactory)|unsatisfactory tracing",
    "repeat_reversed_leads": r"repeat with reversed leads",
    "no_further_analysis": r"no further analysis",
}
KEPT_RULE = {"suspect_lead_reversal_kept": r"lead reversal"}  # audit only, NOT excluded


def build_ecg(args: argparse.Namespace, stats: dict) -> pd.DataFrame:
    t0 = time.time()
    ecg_all = v1.load_ecg_records(args.ecg_dir, args.mimic_hosp_dir)
    log(f"ECG records loaded: {len(ecg_all):,}")
    ecg_v1, st = v1.filter_valid_ecgs(ecg_all, args.ecg_dir, skip_waveform_check=True)
    stats["ecg_filter_v1_no_waveform_check"] = {k: int(v) for k, v in st.items()}
    stats["ecg_v1_eligible_before_waveform_check"] = len(ecg_v1)
    log(f"v1 eligible (without waveform check): {len(ecg_v1):,}")

    # waveform-file check: .hea/.dat exist, 12 leads, 500 Hz, 5000 samples (v1 has_valid_waveform)
    ok = v1.check_waveforms(args.ecg_dir, ecg_v1["path"], max_workers=args.waveform_workers)
    stats["waveform_checked_ecgs"] = len(ecg_v1)
    stats["waveform_excluded_ecgs"] = int((~ok).sum())
    if (~ok).any():
        ecg_v1.loc[~ok, ["subject_id", "study_id", "ecg_time", "path"]].to_csv(
            args.output_dir / "ecg_waveform_exclusions_v2.csv", index=False)
    ecg_v1 = ecg_v1.loc[ok].copy()
    stats["ecg_v1_eligible"] = len(ecg_v1)
    log(f"waveform check done: excluded {stats['waveform_excluded_ecgs']:,}; kept {len(ecg_v1):,} "
        f"({time.time() - t0:.0f}s)")

    # machine quality warnings
    cols = [f"report_{i}" for i in range(18)]
    mm = pd.read_csv(args.ecg_dir / "machine_measurements.csv", usecols=["subject_id", "study_id", *cols], dtype=str)
    mm["study_id"] = mm["study_id"].astype("int64")
    mm = mm.drop_duplicates("study_id", keep="first")
    mm = mm[mm["study_id"].isin(set(ecg_v1["study_id"].astype("int64")))].reset_index(drop=True)
    txt = mm[cols].fillna("").agg(" | ".join, axis=1).str.lower()
    flags = pd.DataFrame({k: txt.str.contains(p, regex=True) for k, p in {**QUALITY_RULES, **KEPT_RULE}.items()})
    flags["study_id"] = mm["study_id"].to_numpy()
    flags["exclude_quality"] = flags[list(QUALITY_RULES)].any(axis=1)
    stats["ecg_quality_rule_counts_among_eligible"] = {k: int(flags[k].sum()) for k in
                                                       [*QUALITY_RULES, *KEPT_RULE, "exclude_quality"]}
    exc = flags[flags["exclude_quality"]].copy()
    exc["triggered_rules"] = exc[list(QUALITY_RULES)].apply(lambda r: ";".join(k for k in QUALITY_RULES if r[k]), axis=1)
    rep = mm.set_index("study_id").loc[exc["study_id"], cols].fillna("")
    exc["report_text"] = [" | ".join(x for x in row if x) for row in rep.to_numpy()]
    exc = exc.merge(ecg_v1[["study_id", "subject_id", "ecg_time"]], on="study_id", how="left")
    exc = exc[["subject_id", "study_id", "ecg_time", *QUALITY_RULES, "triggered_rules", "report_text"]]
    exc = exc.sort_values("study_id")
    exc.to_csv(args.output_dir / "ecg_quality_exclusions_v2.csv", index=False)
    stats["ecg_quality_excluded"] = len(exc)
    ecg_v2 = ecg_v1[~ecg_v1["study_id"].isin(set(exc["study_id"]))].copy()
    stats["ecg_v2_eligible"] = len(ecg_v2)
    log(f"quality exclusions: {len(exc)}; v2 eligible ECGs: {len(ecg_v2):,}")
    ecg_v2["subject_id"] = ecg_v2["subject_id"].astype("int64")
    ecg_v2["study_id"] = ecg_v2["study_id"].astype("int64")
    ecg_v2["ecg_time"] = pd.to_datetime(ecg_v2["ecg_time"]).astype("datetime64[us]")
    return ecg_v2.reset_index(drop=True)


# ----------------------------------------------------------------------------- TTE (spec 4)
def num(w: pd.DataFrame, col: str, lo: float, hi: float) -> pd.Series:
    v = pd.to_numeric(w[col], errors="coerce") if col in w else pd.Series(np.nan, index=w.index)
    return v.where(v.between(lo, hi))


def tri(series: pd.Series, mapping: dict) -> pd.Series:
    known = set(mapping[POS]) | set(mapping[NEG]) | set(mapping[UNK])
    unmapped = series.notna() & ~series.isin(known)
    if unmapped.any():
        raise ValueError(f"unmapped grade values: {series[unmapped].value_counts().head(10).to_dict()}")
    out = pd.Series(UNK, index=series.index, dtype=object)
    out[series.isin(mapping[POS])] = POS
    out[series.isin(mapping[NEG])] = NEG
    return out


def stream_tte(args: argparse.Namespace, stats: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    path = args.echo_dir / "structured-measurement.csv.gz"
    usecols = ["subject_id", "measurement_id", "measurement_datetime", "test_type", "measurement",
               "measurement_description", "result", "unit"]
    idx_parts, field_parts, round1_hits = [], [], []
    v1_ids: set[str] = set()
    r1_ids: set[str] = set()
    r2_ids: set[str] = set()
    r2_hits = []
    n_rows = 0
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=args.chunksize, dtype=str):
        n_rows += len(chunk)
        chunk = chunk[chunk["test_type"].eq("tte")]
        chunk = chunk[chunk["measurement_id"].notna() & chunk["measurement_datetime"].notna()]
        result = chunk["result"].fillna("")
        rlow = result.str.lower()
        desc = chunk["measurement_description"].fillna("").str.lower()
        has = result.ne("")
        # v1 rule
        pro = chunk["measurement"].isin(PROSTHETIC_CODES) & has
        pro |= rlow.str.contains(PROSTHETIC_PATTERN_V1, regex=True, na=False)
        pro |= has & desc.str.contains(PROSTHETIC_PATTERN_V1, regex=True, na=False)
        v1_ids.update(chunk.loc[pro, "measurement_id"].tolist())
        # round 1 candidates
        r1 = has & rlow.str.contains(PROSTHETIC_PATTERN_ROUND1, regex=True, na=False)
        r1 |= has & desc.str.contains(PROSTHETIC_DESC_ROUND1, regex=True, na=False)
        r1_ids.update(chunk.loc[r1, "measurement_id"].tolist())
        round1_hits.append(chunk.loc[r1, ["measurement_id", "measurement", "result"]])
        # round 2 (exact device / valve names)
        for field, values in PROSTHETIC_ROUND2.items():
            m = chunk["measurement"].eq(field) & result.isin(values)
            if m.any():
                r2_ids.update(chunk.loc[m, "measurement_id"].tolist())
                r2_hits.append(chunk.loc[m, ["measurement_id", "measurement", "result"]])
        idx_parts.append(chunk.groupby("measurement_id", sort=False).agg(
            subject_id=("subject_id", "first"), tte_datetime=("measurement_datetime", "min")).reset_index())
        keep = chunk["measurement"].isin(FIELDS) & has
        field_parts.append(chunk.loc[keep, ["measurement_id", "measurement", "result"]])
        if n_rows % 10_000_000 < args.chunksize:
            log(f"  echo rows read: {n_rows:,}")
    idx = pd.concat(idx_parts).groupby("measurement_id", as_index=False).agg(
        subject_id=("subject_id", "first"), tte_datetime=("tte_datetime", "min"))
    idx["measurement_id"] = idx["measurement_id"].astype("int64")
    idx["subject_id"] = idx["subject_id"].astype("int64")
    idx["tte_datetime"] = pd.to_datetime(idx["tte_datetime"]).astype("datetime64[us]")
    v1_set = {int(x) for x in v1_ids}
    r1_set = {int(x) for x in r1_ids}
    r2_set = {int(x) for x in r2_ids}
    idx["prosthetic_v1"] = idx["measurement_id"].isin(v1_set)
    idx["prosthetic_round1"] = idx["measurement_id"].isin(r1_set) & ~idx["prosthetic_v1"]
    idx["prosthetic_round2"] = (idx["measurement_id"].isin(r2_set) & ~idx["prosthetic_v1"]
                                & ~idx["prosthetic_round1"])
    idx["prosthetic_v2"] = idx["prosthetic_v1"] | idx["prosthetic_round1"] | idx["prosthetic_round2"]
    fields = pd.concat(field_parts, ignore_index=True)
    fields["measurement_id"] = fields["measurement_id"].astype("int64")
    # audit tables: which (field, value) pairs triggered round 1 / round 2 among TTEs not already v1-excluded
    h1 = pd.concat(round1_hits, ignore_index=True)
    h1["measurement_id"] = h1["measurement_id"].astype("int64")
    h1 = h1[~h1["measurement_id"].isin(v1_set)]
    h1.groupby(["measurement", "result"]).measurement_id.nunique().rename("n_tte_not_v1").sort_values(
        ascending=False).to_csv(args.output_dir / "prosthetic_round1_values_v2.csv")
    h2 = pd.concat(r2_hits, ignore_index=True)
    h2["measurement_id"] = h2["measurement_id"].astype("int64")
    h2.groupby(["measurement", "result"]).measurement_id.nunique().rename("n_tte_all").to_csv(
        args.output_dir / "prosthetic_round2_values_v2.csv")
    stats["echo_rows_read"] = n_rows
    return idx, fields, stats


def build_tte(args: argparse.Namespace, stats: dict) -> pd.DataFrame:
    idx, fields, _ = stream_tte(args, stats)
    stats["tte_total"] = len(idx)
    stats["prosthetic_v1"] = int(idx["prosthetic_v1"].sum())
    stats["prosthetic_round1"] = int(idx["prosthetic_round1"].sum())
    stats["prosthetic_round2"] = int(idx["prosthetic_round2"].sum())
    stats["native_tte"] = int((~idx["prosthetic_v2"]).sum())
    log(f"TTEs {stats['tte_total']:,}; prosthetic v1/r1/r2 = {stats['prosthetic_v1']:,}/"
        f"{stats['prosthetic_round1']:,}/{stats['prosthetic_round2']:,}; native {stats['native_tte']:,}")

    dup = fields.duplicated(["measurement_id", "measurement"]).sum()
    if dup:
        raise ValueError(f"{dup} duplicated (measurement_id, measurement) rows; spec s3 says each field appears once")
    w = fields.pivot(index="measurement_id", columns="measurement", values="result").reindex(idx["measurement_id"])
    w.index.name = "measurement_id"
    out = idx.set_index("measurement_id")[["subject_id", "tte_datetime", "prosthetic_v1", "prosthetic_round1",
                                            "prosthetic_round2", "prosthetic_v2"]].copy()

    # LVEF (4.3.1)
    lo, up = num(w, "lvef", 5, 95), num(w, "lvef_upper", 5, 100)
    lvef = pd.Series(np.nan, index=w.index)
    closed = lo.notna() & up.notna() & up.lt(100) & up.ge(lo)
    lvef[closed] = (lo[closed] + up[closed]) / 2
    lvef[lo.notna() & ~closed] = lo[lo.notna() & ~closed]
    src = pd.Series("missing", index=w.index, dtype=object)
    src[closed] = "range_midpoint"
    src[lo.notna() & ~closed & up.eq(100)] = "open_range_lower"
    src[lo.notna() & ~closed & ~up.eq(100)] = "single_value"
    for col in ["biplane_lvef", "lvef_3d"]:
        alt = num(w, col, 5, 95)
        fill = lvef.isna() & alt.notna()
        lvef[fill] = alt[fill]
        src[fill] = col
    out["lvef_value"], out["lvef_source"] = lvef, src
    out["lvef_v1_any_le45"] = (num(w, "lvef", 0, 1e9).le(45) | num(w, "biplane_lvef", 0, 1e9).le(45)
                               | num(w, "lvef_3d", 0, 1e9).le(45))

    # LV wall thickness (4.3.2): mm heuristic from v1 for values in (10, 30]
    def cm(col: str) -> pd.Series:
        v = pd.to_numeric(w[col], errors="coerce")
        v = v.where(~v.between(10, 30, inclusive="right"), v / 10)
        return v.where(v.between(0.4, 3.0))
    out["ivs_cm"], out["lvpw_cm"] = cm("septal_thickness"), cm("inf_lat_thickness")
    out["lvwt_cm"] = np.fmax(out["ivs_cm"], out["lvpw_cm"])

    out["tr_vmax"] = num(w, "tr_velocity", 0.5, 7.0)
    out["tr_grad"] = num(w, "tr_mmhg", 0, 200)
    out["av_vmax"] = num(w, "av_pk_vel", 0.3, 8.0)
    out["av_mean_grad"] = num(w, "av_mean_grad", 0, 150)

    state = pd.DataFrame(index=w.index)
    state["lvef_lte_45_flag"] = np.where(lvef.isna(), UNK, np.where(lvef.le(45), POS, NEG))
    state["lvwt_gte_13_flag"] = np.where(out["lvwt_cm"].isna(), UNK, np.where(out["lvwt_cm"].ge(1.3), POS, NEG))
    for field, label in LABEL_OF.items():
        out[f"{field}_raw"] = w[field]
        state[label] = tri(out[f"{field}_raw"], CAT_MAP[field])  # raises on any unmapped grade value

    # AS haemodynamic sensitivity columns (decision #3); "Cannot exclude" is never re-classified
    as_raw = out["aortic_stenosis_raw"]
    as_eligible = as_raw.isna() | as_raw.eq("Present - not quantified")
    high = out["av_vmax"].ge(3.0) | out["av_mean_grad"].ge(20)
    low = out["av_vmax"].lt(3.0) & ~out["av_mean_grad"].ge(20)
    out["as_hemodynamic_pos"] = as_eligible & high
    out["as_hemodynamic_neg"] = as_eligible & low
    trv = out["tr_vmax"]
    state["tr_max_gte_32_flag"] = np.where(
        trv.notna(), np.where(trv.ge(3.2), POS, NEG),
        np.where(out["tr_grad"].notna(), np.where(out["tr_grad"].ge(40.96), POS, NEG), UNK))
    for label in LABELS:
        out[f"{label}__state"] = state[label].astype(object)
        out[label] = state[label].eq(POS).astype("int8")  # EchoNext convention: unknown -> 0
    out[AS_HEMO] = (out[AS_LABEL].astype(bool) | out["as_hemodynamic_pos"]).astype("int8")
    st_as = out[f"{AS_LABEL}__state"].copy()
    st_as[st_as.eq(UNK) & out["as_hemodynamic_neg"]] = NEG
    out[AS_STATE_HEMO_NEG] = st_as

    # composite SHD (4.3.10)
    out[SHD] = out[LABELS].max(axis=1).astype("int8")
    st_df = out[[f"{l}__state" for l in LABELS]]
    any_pos = st_df.eq(POS).any(axis=1)
    out[f"{SHD}__state"] = np.where(any_pos, POS, np.where(st_df.eq(NEG).all(axis=1), NEG, UNK))
    core = out[[f"{l}__state" for l in CORE4]]
    out[f"{SHD}__state_core4"] = np.where(any_pos, POS, np.where(core.eq(NEG).all(axis=1), NEG, UNK))

    # eligibility (4.2, E2)
    valve_any = pd.concat([w[c].notna() if c in w else pd.Series(False, index=w.index) for c in VALVE_GRADES],
                          axis=1).any(axis=1)
    out["has_lvef"] = lvef.notna()
    out["has_wall"] = out["lvwt_cm"].notna()
    out["has_valve_finding"] = valve_any
    out["eligible_E1"] = out["has_lvef"] & out["has_valve_finding"]
    out["eligible_E2"] = out["eligible_E1"] & out["has_wall"]
    out["included_E2"] = (~out["prosthetic_v2"]) & out["eligible_E2"]
    nat = out[~out["prosthetic_v2"]]
    stats.update({"native_has_lvef": int(nat.has_lvef.sum()), "native_has_wall": int(nat.has_wall.sum()),
                  "native_has_valve_finding": int(nat.has_valve_finding.sum()),
                  "native_E1": int(nat.eligible_E1.sum()), "E2": int(out.included_E2.sum()),
                  "native_no_lvef": int((~nat.has_lvef).sum()),
                  "native_lvef_no_wall": int((nat.has_lvef & ~nat.has_wall).sum()),
                  "native_lvef_wall_no_valve": int((nat.has_lvef & nat.has_wall & ~nat.has_valve_finding).sum())})
    log(f"E2 eligible TTEs: {stats['E2']:,} (E1 {stats['native_E1']:,})")

    tte = out.reset_index().rename(columns={"measurement_id": "tte_measurement_id"})
    tte = tte.sort_values(["subject_id", "tte_datetime", "tte_measurement_id"], kind="mergesort").reset_index(drop=True)
    order = (["subject_id", "tte_measurement_id", "tte_datetime", "prosthetic_v1", "prosthetic_round1",
              "prosthetic_round2", "prosthetic_v2", "has_lvef", "has_wall", "has_valve_finding", "eligible_E1",
              "eligible_E2", "included_E2"]
             + [f"{f}_raw" for f in LABEL_OF]
             + ["lvef_value", "lvef_source", "lvef_v1_any_le45", "ivs_cm", "lvpw_cm", "lvwt_cm", "tr_vmax", "tr_grad",
                "av_vmax", "av_mean_grad", "as_hemodynamic_pos", "as_hemodynamic_neg"]
             + LABELS + [SHD] + [f"{l}__state" for l in LABELS] + [f"{SHD}__state", f"{SHD}__state_core4",
                                                                      AS_HEMO, AS_STATE_HEMO_NEG])
    assert set(order) == set(tte.columns), set(tte.columns) ^ set(order)
    tte = tte[order]
    tte.to_csv(args.output_dir / "tte_v2.csv", index=False)
    return tte


# ----------------------------------------------------------------------------- linkage (spec 6)
def all_pairs(ecg: pd.DataFrame, tte: pd.DataFrame) -> pd.DataFrame:
    """Every (ECG, E2 TTE) pair of the same patient with TTE time >= ECG time."""
    tte = tte.sort_values(["subject_id", "tte_datetime", "tte_measurement_id"], kind="mergesort").reset_index(drop=True)
    t_sub = tte["subject_id"].to_numpy()
    t_time = tte["tte_datetime"].to_numpy().astype("datetime64[us]").astype("int64")
    starts = np.searchsorted(t_sub, np.unique(t_sub), side="left")
    ends = np.searchsorted(t_sub, np.unique(t_sub), side="right")
    span = dict(zip(np.unique(t_sub).tolist(), zip(starts.tolist(), ends.tolist())))
    ecg = ecg.reset_index(drop=True)
    e_time = ecg["ecg_time"].to_numpy().astype("datetime64[us]").astype("int64")
    e_pos_parts, t_pos_parts, first_parts = [], [], []
    for sid, e_idx in ecg.groupby("subject_id").indices.items():
        if sid not in span:
            continue
        a, b = span[sid]
        pos = np.searchsorted(t_time[a:b], e_time[e_idx], side="left")
        cnt = (b - a) - pos
        keep = cnt > 0
        if not keep.any():
            continue
        e_idx, pos, cnt = e_idx[keep], pos[keep], cnt[keep]
        rep = np.repeat(e_idx, cnt)
        offs = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        t_pos = np.repeat(a + pos, cnt) + offs
        e_pos_parts.append(rep)
        t_pos_parts.append(t_pos)
        first_parts.append(offs == 0)
    e_pos, t_pos, first = (np.concatenate(x) for x in (e_pos_parts, t_pos_parts, first_parts))
    pairs = ecg.iloc[e_pos][["subject_id", "study_id", "ecg_time"]].reset_index(drop=True)
    pairs = pairs.rename(columns={"study_id": "ecg_study_id"})
    keep_cols = (["tte_measurement_id", "tte_datetime"] + LABELS + [SHD] + [f"{l}__state" for l in LABELS]
                 + [f"{SHD}__state", AS_HEMO, AS_STATE_HEMO_NEG])
    pairs = pd.concat([pairs, tte.iloc[t_pos][keep_cols].reset_index(drop=True)], axis=1)
    pairs["gap_days"] = (pairs["tte_datetime"] - pairs["ecg_time"]).dt.total_seconds() / 86400.0
    pairs["is_nearest_tte"] = first
    return pairs.sort_values(["subject_id", "ecg_time", "ecg_study_id", "tte_datetime", "tte_measurement_id"],
                             kind="mergesort").reset_index(drop=True)


def link_ecg_tte(ecg: pd.DataFrame, tte_e2: pd.DataFrame, stats: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    tcols = (["subject_id", "tte_measurement_id", "tte_datetime"] + LABELS + [SHD] + [f"{l}__state" for l in LABELS]
             + [f"{SHD}__state", f"{SHD}__state_core4", AS_HEMO, AS_STATE_HEMO_NEG])
    t = tte_e2[tcols].sort_values(["tte_datetime", "tte_measurement_id"], kind="mergesort")
    e = ecg.sort_values(["ecg_time", "study_id"], kind="mergesort")
    m = pd.merge_asof(e, t, left_on="ecg_time", right_on="tte_datetime", by="subject_id", direction="forward",
                      allow_exact_matches=True)
    m = m[m["tte_measurement_id"].notna()].copy()
    m["tte_measurement_id"] = m["tte_measurement_id"].astype("int64")
    m["gap_days"] = (m["tte_datetime"] - m["ecg_time"]).dt.total_seconds() / 86400.0
    ever = tte_e2.groupby("subject_id")[SHD].max()
    m["patient_ever_shd"] = m["subject_id"].map(ever).fillna(0).astype(int)
    within = m["gap_days"].le(WINDOW_DAYS)
    beyond_ok = ~within & m["patient_ever_shd"].eq(0)
    m["link_type"] = np.where(within, "within_365d", np.where(beyond_ok, BEYOND, "excluded"))
    stats["ecgs_with_future_e2_tte"] = len(m)
    stats["excluded_beyond_365d_patient_ever_shd"] = int(m["link_type"].eq("excluded").sum())
    kept = m[m["link_type"].ne("excluded")].copy()
    b = kept["link_type"].eq(BEYOND)
    # presumed negatives: ALL labels 0 (spec s6); keep the tri-state columns distinguishable from within-365d states
    kept.loc[b, LABELS + [SHD, AS_HEMO]] = 0
    state_cols = [f"{l}__state" for l in LABELS] + [f"{SHD}__state", f"{SHD}__state_core4", AS_STATE_HEMO_NEG]
    kept.loc[b, state_cols] = BEYOND
    for c in LABELS + [SHD, AS_HEMO]:
        kept[c] = kept[c].astype("int8")
    kept = kept.rename(columns={"study_id": "ecg_study_id"})
    for c in ("split", "fusion_subset"):
        kept[c] = ""
    kept["exported_in_split"] = False
    cols = (["subject_id", "ecg_study_id", "ecg_time", "file_name", "path", "sex", "age_at_ecg", "ventricular_rate",
             "pr_interval", "qrs_duration", "qt_corrected", "tte_measurement_id", "tte_datetime", "gap_days",
             "link_type", "patient_ever_shd"] + LABELS + [SHD, AS_HEMO] + [f"{l}__state" for l in LABELS]
            + [f"{SHD}__state", f"{SHD}__state_core4", AS_STATE_HEMO_NEG, "split", "fusion_subset",
               "exported_in_split"])
    kept = kept[cols].sort_values(["subject_id", "ecg_time", "ecg_study_id"], kind="mergesort").reset_index(drop=True)
    stats.update({
        "linked_ecgs": len(kept), "linked_patients": int(kept["subject_id"].nunique()),
        "within_365d": int(kept["link_type"].eq("within_365d").sum()),
        "beyond_365d_negative": int(kept["link_type"].eq(BEYOND).sum()),
        "distinct_linked_ttes_within_365d": int(kept.loc[kept.link_type.eq("within_365d"), "tte_measurement_id"].nunique()),
        "gap_days_within_median": float(kept.loc[kept.link_type.eq("within_365d"), "gap_days"].median()),
    })
    return kept, m


def main() -> None:
    t_start = time.time()
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats: dict = {"spec_version": SPEC_VERSION, "spec_expected": SPEC_EXPECTED, "timing_seconds": {}}

    t0 = time.time()
    inputs = {
        "echo_structured_measurement": args.echo_dir / "structured-measurement.csv.gz",
        "ecg_record_list": args.ecg_dir / "record_list.csv",
        "ecg_machine_measurements": args.ecg_dir / "machine_measurements.csv",
        "hosp_patients": args.mimic_hosp_dir / "patients.csv.gz",
    }
    stats["input_sha256"] = {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)}
                             for k, p in inputs.items()}
    stats["timing_seconds"]["input_sha256"] = round(time.time() - t0, 1)
    log("input SHA256: " + json.dumps({k: v["sha256"][:16] for k, v in stats["input_sha256"].items()}))

    t0 = time.time()
    ecg = build_ecg(args, stats)
    stats["timing_seconds"]["ecg"] = round(time.time() - t0, 1)

    t0 = time.time()
    tte = build_tte(args, stats)
    stats["timing_seconds"]["tte"] = round(time.time() - t0, 1)
    tte_e2 = tte[tte["included_E2"]].copy()

    t0 = time.time()
    linked, merged_all = link_ecg_tte(ecg, tte_e2, stats)
    log(f"linked ECGs {stats['linked_ecgs']:,} ({stats['linked_patients']:,} patients): within_365d "
        f"{stats['within_365d']:,}, beyond_365d_negative {stats['beyond_365d_negative']:,}; "
        f"excluded (patient ever SHD) {stats['excluded_beyond_365d_patient_ever_shd']:,}")
    pairs = all_pairs(ecg, tte_e2)
    stats["all_pairs"] = len(pairs)
    # cross-check: merge_asof choice == earliest pair in the all-pairs table
    first = pairs[pairs["is_nearest_tte"]].set_index("ecg_study_id")["tte_measurement_id"]
    chk = merged_all.set_index("study_id")["tte_measurement_id"].astype("int64")
    stats["nearest_tte_mismatch_vs_merge_asof"] = int((first.reindex(chk.index) != chk).sum())
    stats["all_pairs_ecgs"] = int(pairs["ecg_study_id"].nunique())
    log(f"all pairs {len(pairs):,}; nearest-TTE mismatches vs merge_asof: {stats['nearest_tte_mismatch_vs_merge_asof']}")
    linked.to_csv(args.output_dir / "ecg_tte_link_v2.csv", index=False)
    pairs.to_csv(args.output_dir / "ecg_tte_all_pairs_v2.csv", index=False)
    stats["timing_seconds"]["link_and_write"] = round(time.time() - t0, 1)
    stats["timing_seconds"]["total"] = round(time.time() - t_start, 1)
    (args.output_dir / "build_tables_manifest.json").write_text(json.dumps(stats, indent=1, default=str), encoding="utf-8")
    cmp_rows = {k: (stats.get(k), v) for k, v in SPEC_EXPECTED.items()}
    for k, (got, exp) in cmp_rows.items():
        log(f"  {k}: built={got} spec={exp} {'OK' if got == exp else 'DIFF'}")
    log(f"done in {stats['timing_seconds']['total']:.0f}s")


if __name__ == "__main__":
    main()
