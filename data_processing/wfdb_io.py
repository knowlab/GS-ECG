"""Pure-Python/NumPy WFDB format-16 (.hea/.dat) reader and MIMIC-IV-Ext-SHD I/O helpers.

Ported cleanly from the v1/v2 build pipeline so data_processing/ is 100% self-contained
with zero dependency on the external `wfdb` package or deprecated legacy directories.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

SAMPLE_RATE_HZ = 500
TARGET_SAMPLES = 5000

STANDARD_LEAD_ORDER = [
    "I",
    "II",
    "III",
    "aVR",
    "aVL",
    "aVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
]

TABULAR_FEATURES = [
    "sex",
    "ventricular_rate",
    "pr_interval",
    "qrs_duration",
    "qt_corrected",
    "age_at_ecg",
]

SUBLABEL_COLUMNS = [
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
COMPOSITE_LABEL = "shd_moderate_or_greater_flag"
LABEL_COLUMNS = SUBLABEL_COLUMNS + [COMPOSITE_LABEL]
COMPONENT_LABEL_COLUMNS = list(SUBLABEL_COLUMNS)

METADATA_BASE_COLUMNS = [
    "subject_id",
    "ecg_study_id",
    "ecg_time",
    "tte_datetime",
    "ecg_tte_gap_days",
    "file_name",
    "path",
    "split",
    "row_index_in_split",
    "waveform_original_length",
    "waveform_padded_or_truncated",
]
SPLIT_ORDER = ["train", "val", "test"]


def require_file(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    return path


def report_columns() -> list[str]:
    return [f"report_{idx}" for idx in range(18)]


def load_demographics(mimic_hosp_dir: Path) -> pd.DataFrame:
    patients = pd.read_csv(
        require_file(mimic_hosp_dir / "patients.csv.gz"),
        compression="gzip",
        usecols=["subject_id", "gender", "anchor_age", "anchor_year"],
        dtype={"subject_id": "int64", "gender": "string"},
    )
    patients = patients.rename(columns={"gender": "sex"})
    patients["sex"] = patients["sex"].replace({"": pd.NA})
    return patients


def load_machine_measurements(ecg_dir: Path) -> pd.DataFrame:
    report_cols = report_columns()
    numeric_cols = ["rr_interval", "p_onset", "p_end", "qrs_onset", "qrs_end", "t_end"]
    machine = pd.read_csv(
        require_file(ecg_dir / "machine_measurements.csv"),
        usecols=["subject_id", "study_id", *report_cols, *numeric_cols],
        dtype={
            "subject_id": "int64",
            "study_id": "int64",
            **{col: "string" for col in report_cols},
        },
    )
    for col in numeric_cols:
        machine[col] = pd.to_numeric(machine[col], errors="coerce")

    rr_seconds = machine["rr_interval"] / 1000.0
    machine["ventricular_rate"] = 60000.0 / machine["rr_interval"]
    machine["qrs_duration"] = machine["qrs_end"] - machine["qrs_onset"]
    qt_interval = machine["t_end"] - machine["qrs_onset"]
    machine["qt_corrected"] = qt_interval / np.sqrt(rr_seconds)

    pr_interval = machine["qrs_onset"] - machine["p_onset"]
    pr_valid = (
        machine["p_onset"].between(0, 5000)
        & machine["qrs_onset"].between(0, 5000)
        & pr_interval.between(40, 400)
    )
    # Set invalid PR intervals to NaN rather than 0 to preserve missingness
    machine["pr_interval"] = pr_interval.where(pr_valid, np.nan)

    report_text = machine[report_cols].fillna("").agg(" ".join, axis=1).str.lower()
    machine["ventricular_pacing"] = report_text.str.contains(
        "ventricular pac|pacemaker|demand pacing|a-v sequential pac",
        regex=True,
        na=False,
    )
    return machine[
        [
            "subject_id",
            "study_id",
            "rr_interval",
            "ventricular_rate",
            "pr_interval",
            "qrs_duration",
            "qt_corrected",
            "ventricular_pacing",
        ]
    ].drop_duplicates(subset=["subject_id", "study_id"], keep="first")


def load_ecg_records(ecg_dir: Path, mimic_hosp_dir: Path) -> pd.DataFrame:
    ecg = pd.read_csv(require_file(ecg_dir / "record_list.csv"), parse_dates=["ecg_time"])
    demographics = load_demographics(mimic_hosp_dir)
    machine = load_machine_measurements(ecg_dir)
    ecg = ecg.merge(demographics, on="subject_id", how="left", validate="many_to_one")
    ecg = ecg.merge(machine, on=["subject_id", "study_id"], how="left", validate="one_to_one")

    ecg_year = ecg["ecg_time"].dt.year
    ecg["age_at_ecg"] = ecg["anchor_age"] + ecg_year - ecg["anchor_year"]
    ecg["age_at_ecg"] = ecg["age_at_ecg"].clip(upper=90)
    return ecg.drop(columns=["anchor_age", "anchor_year"])


def has_valid_waveform(ecg_dir: Path, relative_path: object) -> bool:
    if not isinstance(relative_path, str) or not relative_path:
        return False
    record_path = ecg_dir / relative_path
    hea_path = record_path.with_suffix(".hea")
    dat_path = record_path.with_suffix(".dat")
    if not hea_path.exists() or not dat_path.exists():
        return False
    try:
        with hea_path.open("r", encoding="utf-8", errors="ignore") as handle:
            first_line = handle.readline()
        parts = first_line.split()
        return (
            len(parts) >= 4
            and int(parts[1]) == 12
            and int(float(parts[2])) == 500
            and int(parts[3]) == 5000
        )
    except Exception:
        return False


def check_waveforms(ecg_dir: Path, paths: pd.Series, max_workers: int = 8) -> pd.Series:
    def _check(item: tuple[int, object]) -> tuple[int, bool]:
        idx, relative_path = item
        return idx, has_valid_waveform(ecg_dir, relative_path)

    items = list(paths.items())
    results = {idx: False for idx, _ in items}
    if not items:
        return pd.Series(dtype=bool)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_check, item): item[0] for item in items}
        for future in as_completed(futures):
            idx, ok = future.result()
            results[idx] = ok
    return pd.Series(results).reindex(paths.index).fillna(False).astype(bool)


def filter_valid_ecgs(
    ecg: pd.DataFrame,
    ecg_dir: Path,
    skip_waveform_check: bool,
) -> tuple[pd.DataFrame, dict[str, int]]:
    age = pd.to_numeric(ecg["age_at_ecg"], errors="coerce")
    valid = ecg["ecg_time"].notna()
    valid &= ecg["sex"].notna() & age.notna() & age.ge(18)

    required = ["rr_interval", "ventricular_rate", "qrs_duration", "qt_corrected"]
    valid &= ecg[required].notna().all(axis=1)
    valid &= ecg["rr_interval"].between(200, 3000)
    valid &= ecg["ventricular_rate"].between(20, 300)
    valid &= ecg["qrs_duration"].between(20, 300)
    valid &= ecg["qt_corrected"].between(200, 800)
    valid &= ~ecg["ventricular_pacing"].fillna(False)

    if skip_waveform_check:
        waveform_valid = pd.Series(True, index=ecg.index)
    else:
        waveform_valid = check_waveforms(ecg_dir, ecg["path"], max_workers=8)
    valid &= waveform_valid

    stats = {
        "input_ecg_rows": len(ecg),
        "kept_ecg_rows": int(valid.sum()),
        "removed_ecg_rows": int((~valid).sum()),
        "missing_time_rows": int(ecg["ecg_time"].isna().sum()),
        "missing_sex_or_age_rows": int((ecg["sex"].isna() | age.isna()).sum()),
        "age_under_18_rows": int(age.lt(18).fillna(False).sum()),
        "missing_or_abnormal_measurement_rows": int(
            (
                ecg[required].isna().any(axis=1)
                | ~ecg["rr_interval"].between(200, 3000).fillna(False)
                | ~ecg["ventricular_rate"].between(20, 300).fillna(False)
                | ~ecg["qrs_duration"].between(20, 300).fillna(False)
                | ~ecg["qt_corrected"].between(200, 800).fillna(False)
            ).sum()
        ),
        "ventricular_pacing_rows": int(ecg["ventricular_pacing"].fillna(False).sum()),
        "missing_or_abnormal_waveform_rows": int((~waveform_valid).sum()),
    }
    filtered = ecg.loc[valid].copy()
    filtered = filtered.drop(columns=["rr_interval", "ventricular_pacing"])
    return filtered, stats


def encode_tabular_features(ecg_df: pd.DataFrame) -> pd.DataFrame:
    df = ecg_df.copy()
    sex_text = df["sex"].astype("string").str.strip().str.upper()
    df["sex"] = np.select(
        [sex_text.isin(["F", "FEMALE", "0"]), sex_text.isin(["M", "MALE", "1"])],
        [0.0, 1.0],
        default=np.nan,
    ).astype("float32")

    for col in TABULAR_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
    for col in LABEL_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
    return df


def resolve_record_base(ecg_root: Path, record_path: str) -> Path:
    path = Path(record_path)
    if not path.is_absolute():
        path = ecg_root / path
    if path.suffix in {".hea", ".dat"}:
        path = path.with_suffix("")
    return path


def parse_gain_baseline(gain_token: str) -> tuple[float, float]:
    match = re.match(
        r"(?P<gain>[-+]?\d+(?:\.\d+)?)(?:\((?P<baseline>[-+]?\d+(?:\.\d+)?)\))?(?:/.*)?$",
        gain_token,
    )
    if not match:
        raise ValueError(f"Could not parse WFDB gain/baseline token: {gain_token}")
    gain = float(match.group("gain"))
    baseline = float(match.group("baseline") or 0.0)
    if gain == 0:
        raise ValueError("WFDB header has zero gain.")
    return gain, baseline


def read_header(record_base: Path) -> dict[str, object]:
    header_path = record_base.with_suffix(".hea")
    require_file(header_path)
    lines = [
        line.strip()
        for line in header_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if not lines:
        raise ValueError(f"Empty WFDB header: {header_path}")

    first = lines[0].split()
    if len(first) < 4:
        raise ValueError(f"Malformed WFDB header first line: {header_path}")
    n_sig = int(first[1])
    fs = float(first[2])
    n_samples = int(first[3])
    if n_sig != len(STANDARD_LEAD_ORDER):
        raise ValueError(f"Expected 12 leads, found {n_sig}: {header_path}")
    if fs != SAMPLE_RATE_HZ:
        raise ValueError(f"Expected {SAMPLE_RATE_HZ} Hz, found {fs}: {header_path}")

    signal_lines = lines[1 : 1 + n_sig]
    if len(signal_lines) != n_sig:
        raise ValueError(f"Expected {n_sig} signal lines in {header_path}")

    dat_files: list[str] = []
    gains: list[float] = []
    baselines: list[float] = []
    leads: list[str] = []
    for line in signal_lines:
        parts = line.split(maxsplit=8)
        if len(parts) < 9:
            raise ValueError(f"Malformed WFDB signal line in {header_path}: {line}")
        dat_file, fmt, gain_token, lead = parts[0], parts[1], parts[2], parts[8].strip()
        fmt_number = re.match(r"\d+", fmt)
        if not fmt_number or fmt_number.group(0) != "16":
            raise ValueError(f"Only WFDB format 16 is supported, found {fmt}: {header_path}")
        gain, baseline = parse_gain_baseline(gain_token)
        dat_files.append(dat_file)
        gains.append(gain)
        baselines.append(baseline)
        leads.append(lead)

    if len(set(dat_files)) != 1:
        raise ValueError(f"Multiple .dat files per record are not supported: {header_path}")

    return {
        "dat_path": record_base.parent / dat_files[0],
        "n_sig": n_sig,
        "fs": fs,
        "n_samples": n_samples,
        "gains": np.asarray(gains, dtype=np.float32),
        "baselines": np.asarray(baselines, dtype=np.float32),
        "leads": leads,
    }


def normalize_lead_name(lead: str) -> str:
    return lead.strip().upper()


def reorder_to_standard_leads(waveform: np.ndarray, leads: Iterable[str]) -> np.ndarray:
    lead_to_index = {normalize_lead_name(lead): idx for idx, lead in enumerate(leads)}
    output = np.empty((waveform.shape[0], len(STANDARD_LEAD_ORDER)), dtype=np.float32)
    for dst_idx, lead in enumerate(STANDARD_LEAD_ORDER):
        source_idx = lead_to_index.get(normalize_lead_name(lead))
        if source_idx is None:
            raise ValueError(f"Missing expected lead {lead}; available leads: {list(leads)}")
        output[:, dst_idx] = waveform[:, source_idx]
    return output


def read_waveform(record_path: str, ecg_root: Path) -> tuple[np.ndarray, int, str]:
    """Read a 12-lead WFDB format-16 ECG record into physical millivolts (5000, 12) float32."""
    record_base = resolve_record_base(ecg_root, record_path)
    header = read_header(record_base)
    dat_path = require_file(header["dat_path"])

    raw = np.fromfile(dat_path, dtype="<i2")
    n_sig = int(header["n_sig"])
    if raw.size % n_sig != 0:
        raise ValueError(f"Raw waveform size is not divisible by {n_sig}: {dat_path}")
    digital = raw.reshape(-1, n_sig).astype(np.float32)
    waveform = (digital - header["baselines"]) / header["gains"]
    waveform = reorder_to_standard_leads(waveform, header["leads"])

    original_length = int(waveform.shape[0])
    if original_length > TARGET_SAMPLES:
        waveform = waveform[:TARGET_SAMPLES]
        status = "truncated"
    elif original_length < TARGET_SAMPLES:
        padded = np.zeros((TARGET_SAMPLES, len(STANDARD_LEAD_ORDER)), dtype=np.float32)
        padded[:original_length] = waveform
        waveform = padded
        status = "padded"
    else:
        status = "none"

    return waveform.astype(np.float32, copy=False), original_length, status


def split_npy_path(output_dir: Path, split: str, array_name: str) -> Path:
    return output_dir / f"MIMIC_SHD_{split}_{array_name}.npy"


def split_npy_paths(output_dir: Path, split: str) -> dict[str, Path]:
    return {
        "waveforms": split_npy_path(output_dir, split, "waveforms"),
        "tabular_features": split_npy_path(output_dir, split, "tabular_features"),
        "labels": split_npy_path(output_dir, split, "labels"),
    }


def assert_subjects_disjoint(metadata: pd.DataFrame) -> None:
    subject_sets = {
        split: set(metadata.loc[metadata["split"].eq(split), "subject_id"].astype("int64"))
        for split in SPLIT_ORDER
    }
    overlaps = {
        ("train", "val"): subject_sets["train"] & subject_sets["val"],
        ("train", "test"): subject_sets["train"] & subject_sets["test"],
        ("val", "test"): subject_sets["val"] & subject_sets["test"],
    }
    bad = {pair: values for pair, values in overlaps.items() if values}
    if bad:
        raise AssertionError(f"Patient-level split overlap detected: {bad}")
    print("Patient-level split disjointness check: OK")


def validate_npy_against_metadata(metadata: pd.DataFrame, output_dir: Path) -> None:
    print("\nNumPy/metadata shape and dtype checks:")
    for split in SPLIT_ORDER:
        subset = metadata[metadata["split"].eq(split)].sort_values("row_index_in_split")
        paths = split_npy_paths(output_dir, split)
        tabular = np.load(paths["tabular_features"], mmap_mode="r")
        waveforms = np.load(paths["waveforms"], mmap_mode="r")
        labels = np.load(paths["labels"], mmap_mode="r")
        expected_n = len(subset)
        if tabular.shape != (expected_n, len(TABULAR_FEATURES)):
            raise AssertionError(f"{split} tabular shape mismatch: {tabular.shape}")
        if labels.shape != (expected_n, len(LABEL_COLUMNS)):
            raise AssertionError(f"{split} label shape mismatch: {labels.shape}")
        if waveforms.shape != (expected_n, 1, TARGET_SAMPLES, len(STANDARD_LEAD_ORDER)):
            raise AssertionError(f"{split} waveform shape mismatch: {waveforms.shape}")
        for name, array in [("tabular", tabular), ("labels", labels), ("waveforms", waveforms)]:
            if array.dtype != np.dtype("float32"):
                raise AssertionError(f"{split} {name} dtype mismatch: {array.dtype}")
        print(
            f"  {split}: tabular={tabular.shape}/{tabular.dtype}, "
            f"labels={labels.shape}/{labels.dtype}, "
            f"waveforms={waveforms.shape}/{waveforms.dtype}"
        )


def random_alignment_check(
    metadata: pd.DataFrame,
    output_dir: Path,
    ecg_root: Path,
    seed: int,
    n: int = 5,
) -> None:
    sample = metadata.sample(n=min(n, len(metadata)), random_state=seed)
    print("\nRandom alignment check:")
    for _, row in sample.iterrows():
        split = row["split"]
        idx = int(row["row_index_in_split"])
        paths = split_npy_paths(output_dir, split)
        split_tabular = np.load(paths["tabular_features"], mmap_mode="r")[idx]
        split_waveform = np.load(paths["waveforms"], mmap_mode="r")[idx, 0]
        expected_tabular = row[TABULAR_FEATURES].to_numpy(dtype=np.float32)
        if not np.allclose(split_tabular, expected_tabular, equal_nan=True):
            raise AssertionError(f"Tabular alignment failed for ecg_study_id={row['ecg_study_id']}")
        expected_waveform, original_length, status = read_waveform(str(row["path"]), ecg_root)
        if not np.allclose(split_waveform, expected_waveform, equal_nan=True):
            raise AssertionError(f"Waveform alignment failed for ecg_study_id={row['ecg_study_id']}")
        if int(row["waveform_original_length"]) != original_length:
            raise AssertionError(f"Waveform length metadata mismatch for ecg_study_id={row['ecg_study_id']}")
        if row["waveform_padded_or_truncated"] != status:
            raise AssertionError(f"Waveform status metadata mismatch for ecg_study_id={row['ecg_study_id']}")
        print(
            f"  OK split={split}, row={idx}, ecg_study_id={int(row['ecg_study_id'])}, "
            f"path={row['path']}"
        )
