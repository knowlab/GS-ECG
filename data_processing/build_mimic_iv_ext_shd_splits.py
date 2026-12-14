#!/usr/bin/env python3
"""Build MIMIC-IV-Ext-SHD train/val/test files (spec v2-draft-3, section 7).

Input : outputs_v2/ecg_tte_link_v2.csv (from build_mimic_iv_ext_shd_tables.py)
Output: split_outputs_v2/ (npy + mimic_shd_metadata_v2.parquet, same layout as v5 split_outputs)
        manifests_v2/    (row maps, labels/tabular_raw, expert/fusion indices, build_manifest.json)
        outputs_v2/ecg_tte_link_v2.csv updated with split / fusion_subset / exported_in_split

Patient-level 70/15/15 split (random_state=2026, stratified by "patient ever had composite SHD", the two
train_test_split calls identical to spec_analysis/scripts/04_link_and_split.py). Train keeps every linked ECG;
val/test keep each patient's latest linked ECG. Expert/fusion = 85:15 patient partition of the train split
(shd.data.patient_subset.multilabel_patient_partition, seed 2026).

Waveform reading, lead reordering, and zero-padding/truncation use pure-Python data_processing/wfdb_io.py.
No model is trained or evaluated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wfdb_io as v1s  # noqa: E402  (self-contained pure-Python WFDB format-16 reader)
from shd.data.patient_subset import multilabel_patient_partition  # noqa: E402

SPEC_VERSION = "v2-draft-3"
SPLITS = v1s.SPLIT_ORDER
TABULAR = v1s.TABULAR_FEATURES
SUBLABELS = v1s.SUBLABEL_COLUMNS
SHD = v1s.COMPOSITE_LABEL
LABELS = v1s.LABEL_COLUMNS
AS_LABEL = "aortic_stenosis_moderate_or_greater_flag"
AS_HEMO = f"{AS_LABEL}__with_hemo"
AS_STATE_HEMO_NEG = f"{AS_LABEL}__state_hemo_neg"
STATE_COLS = [f"{l}__state" for l in SUBLABELS]
NEW_META = ["tte_measurement_id", "gap_days", "link_type", *STATE_COLS, f"{SHD}__state", f"{SHD}__state_core4",
            AS_HEMO, AS_STATE_HEMO_NEG, "fusion_subset"]
METADATA_COLUMNS = v1s.METADATA_BASE_COLUMNS + TABULAR + LABELS + NEW_META


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build MIMIC-IV-Ext-SHD splits and npy files.")
    p.add_argument("--link-table", type=Path, default=PROJECT_DIR / "data" / "processed" / "mimic_shd_v2" / "tables" / "ecg_tte_link_v2.csv")
    p.add_argument("--ecg-dir", type=Path, default=PROJECT_DIR / "data" / "raw" / "mimic_iv_ecg")
    p.add_argument("--split-output-dir", type=Path, default=PROJECT_DIR / "data" / "processed" / "mimic_shd_v2" / "splits")
    p.add_argument("--manifest-dir", type=Path, default=PROJECT_DIR / "data" / "processed" / "mimic_shd_v2" / "manifests")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--fusion-fraction", type=float, default=0.15)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--read-workers", type=int, default=16)
    p.add_argument("--min-free-gb", type=float, default=80.0)
    p.add_argument("--no-hash-inputs", action="store_true", help="skip SHA256 of exported ECG .hea/.dat files")
    return p.parse_args()


# ----------------------------------------------------------------------------- split
def read_link_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["ecg_time", "tte_datetime"],
                     dtype={"split": str, "fusion_subset": str, "link_type": str, "sex": str},
                     keep_default_na=False, na_values={c: [""] for c in
                     ["age_at_ecg", "ventricular_rate", "pr_interval", "qrs_duration", "qt_corrected", "gap_days"]})
    df["split"] = df["split"].fillna("")
    df["fusion_subset"] = df["fusion_subset"].fillna("")
    for c in ("subject_id", "ecg_study_id", "tte_measurement_id"):
        df[c] = df[c].astype("int64")
    assert df["ecg_study_id"].is_unique
    assert df[SHD].isin([0, 1]).all() and df[SUBLABELS].isin([0, 1]).all().all()
    return df


def split_patients(link: pd.DataFrame, seed: int) -> dict[str, set[int]]:
    pts = link.groupby("subject_id", sort=True)[SHD].max().rename("ever").reset_index()
    train, temp = train_test_split(pts, test_size=0.30, random_state=seed, stratify=pts["ever"])
    val, test = train_test_split(temp, test_size=0.50, random_state=seed, stratify=temp["ever"])
    return {"train": set(train["subject_id"]), "val": set(val["subject_id"]), "test": set(test["subject_id"])}


def select_rows(link: pd.DataFrame, subjects: dict[str, set[int]]) -> pd.DataFrame:
    link = link.sort_values(["subject_id", "ecg_time", "ecg_study_id"], kind="mergesort")
    pieces = []
    for split in SPLITS:
        sub = link[link["subject_id"].isin(subjects[split])]
        if split != "train":
            sub = sub.groupby("subject_id", sort=False).tail(1)
        sub = sub.sort_values(["subject_id", "ecg_time", "ecg_study_id"], kind="mergesort").reset_index(drop=True)
        sub["split"] = split
        sub["row_index_in_split"] = np.arange(len(sub), dtype=np.int64)
        pieces.append(sub)
    return pd.concat(pieces, ignore_index=True)


def expert_fusion(train: pd.DataFrame, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    subjects = train["subject_id"].to_numpy(dtype=np.int64)
    patient_ids, inverse = np.unique(subjects, return_inverse=True)
    labels = train[LABELS].to_numpy(dtype=np.float32)
    patient_labels = np.zeros((len(patient_ids), len(LABELS)), dtype=bool)
    np.logical_or.at(patient_labels, inverse, labels == 1.0)
    assignment = multilabel_patient_partition(patient_labels, fraction=fraction, seed=seed)
    expert = np.flatnonzero(assignment[inverse] == 0).astype(np.int64)
    fusion = np.flatnonzero(assignment[inverse] == 1).astype(np.int64)
    assert len(expert) + len(fusion) == len(train)
    assert not np.intersect1d(expert, fusion).size
    assert not np.intersect1d(subjects[expert], subjects[fusion]).size
    for name, rows in (("expert", expert), ("fusion", fusion)):
        pos = (labels[rows] == 1).sum(axis=0)
        neg = (labels[rows] == 0).sum(axis=0)
        assert (pos > 0).all() and (neg > 0).all(), f"{name}: a label lacks positives or negatives"
    return expert, fusion


# ----------------------------------------------------------------------------- npy export
def write_split_npy(split_df: pd.DataFrame, split: str, out_dir: Path, ecg_root: Path, batch_size: int,
                    workers: int) -> pd.DataFrame:
    paths = v1s.split_npy_paths(out_dir, split)
    tmp = {k: v.with_name(f"{v.stem}.tmp.npy") for k, v in paths.items()}
    for t in tmp.values():
        if t.exists():
            t.unlink()
    n = len(split_df)
    split_df = split_df.sort_values("row_index_in_split").reset_index(drop=True)
    assert np.array_equal(split_df["row_index_in_split"].to_numpy(), np.arange(n))
    tab = split_df[TABULAR].to_numpy(dtype=np.float32)
    lab = split_df[LABELS].to_numpy(dtype=np.float32)
    assert np.isfinite(lab).all()
    lengths = np.empty(n, dtype=np.int32)
    status = [""] * n
    log(f"writing {split}: {n:,} ECGs")
    tab_mm = np.lib.format.open_memmap(tmp["tabular_features"], mode="w+", dtype=np.float32, shape=(n, len(TABULAR)))
    lab_mm = np.lib.format.open_memmap(tmp["labels"], mode="w+", dtype=np.float32, shape=(n, len(LABELS)))
    wav_mm = np.lib.format.open_memmap(tmp["waveforms"], mode="w+", dtype=np.float32,
                                       shape=(n, 1, v1s.TARGET_SAMPLES, len(v1s.STANDARD_LEAD_ORDER)))
    tab_mm[:] = tab
    lab_mm[:] = lab
    rec_paths = split_df["path"].astype(str).to_numpy()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            results = list(pool.map(lambda p: v1s.read_waveform(p, ecg_root), rec_paths[start:end]))
            batch = np.stack([r[0] for r in results])[:, None]
            if not np.isfinite(batch).all():
                raise ValueError(f"non-finite waveform values in {split} rows {start}-{end}")
            wav_mm[start:end] = batch
            for j, (_, length, st) in enumerate(results):
                lengths[start + j], status[start + j] = length, st
            if (start // batch_size) % 40 == 0 or end == n:
                log(f"  {split}: {end:,}/{n:,}")
    for mm in (tab_mm, lab_mm, wav_mm):
        mm.flush()
    del tab_mm, lab_mm, wav_mm
    for k, p in paths.items():
        os.replace(tmp[k], p)
    out = split_df.copy()
    out["waveform_original_length"] = lengths
    out["waveform_padded_or_truncated"] = status
    return out


def hash_inputs(meta: pd.DataFrame, ecg_root: Path, workers: int) -> pd.DataFrame:
    def one(path: str):
        base = v1s.resolve_record_base(ecg_root, path)
        return sha256_file(base.with_suffix(".hea")), sha256_file(base.with_suffix(".dat"))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        res = list(pool.map(one, meta["path"].astype(str).tolist()))
    return pd.DataFrame({"ecg_study_id": meta["ecg_study_id"].to_numpy(), "path": meta["path"].to_numpy(),
                         "hea_sha256": [r[0] for r in res], "dat_sha256": [r[1] for r in res]})


def main() -> None:
    t_start = time.time()
    args = parse_args()
    free_gb = shutil.disk_usage(args.split_output_dir.parent).free / 1e9
    log(f"Target filesystem free space: {free_gb:.0f} GB")
    if free_gb < args.min_free_gb:
        raise SystemExit(f"free disk {free_gb:.0f} GB < {args.min_free_gb} GB")
    args.split_output_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_dir.mkdir(parents=True, exist_ok=True)
    timing: dict[str, float] = {}

    link = read_link_table(args.link_table)
    log(f"link table: {len(link):,} ECGs, {link['subject_id'].nunique():,} patients")
    subjects = split_patients(link, args.seed)
    link_sel = select_rows(link, subjects)
    link_sel = v1s.encode_tabular_features(link_sel)
    link_sel["ecg_tte_gap_days"] = link_sel["gap_days"]
    train_df = link_sel[link_sel["split"].eq("train")].reset_index(drop=True)
    expert, fusion = expert_fusion(train_df, args.fusion_fraction, args.seed)
    fusion_subset = np.full(len(train_df), "expert", dtype=object)
    fusion_subset[fusion] = "fusion"
    link_sel["fusion_subset"] = ""
    link_sel.loc[link_sel["split"].eq("train"), "fusion_subset"] = fusion_subset
    log(f"splits (ECGs/patients): " + ", ".join(
        f"{s}={int(link_sel['split'].eq(s).sum()):,}/{link_sel.loc[link_sel['split'].eq(s), 'subject_id'].nunique():,}"
        for s in SPLITS) + f"; expert={len(expert):,}, fusion={len(fusion):,}")

    # val/test: one ECG per patient and it is the patient's latest linked ECG
    latest = link.sort_values(["subject_id", "ecg_time", "ecg_study_id"], kind="mergesort").groupby("subject_id").tail(1)
    latest_ids = set(latest["ecg_study_id"])
    for s in ("val", "test"):
        sub = link_sel[link_sel["split"].eq(s)]
        assert sub["subject_id"].is_unique and set(sub["ecg_study_id"]) <= latest_ids, f"{s}: not latest ECG"

    # write npy
    t0 = time.time()
    written = []
    for s in SPLITS:
        written.append(write_split_npy(link_sel[link_sel["split"].eq(s)].copy(), s, args.split_output_dir,
                                       args.ecg_dir, args.batch_size, args.read_workers))
    timing["npy_export"] = round(time.time() - t0, 1)
    meta = pd.concat(written, ignore_index=True)
    for c in TABULAR + LABELS:
        meta[c] = pd.to_numeric(meta[c], errors="coerce").astype("float32")
    meta = meta[METADATA_COLUMNS]
    meta_path = args.split_output_dir / "mimic_shd_metadata_v2.parquet"
    meta.to_parquet(meta_path.with_suffix(".parquet.tmp"), index=False)
    os.replace(meta_path.with_suffix(".parquet.tmp"), meta_path)
    meta = pd.read_parquet(meta_path)

    # manifests
    man = args.manifest_dir
    np.save(man / "expert_indices.npy", expert)
    np.save(man / "fusion_indices.npy", fusion)
    for s in SPLITS:
        sub = meta[meta["split"].eq(s)].sort_values("row_index_in_split")
        pd.DataFrame({"patient_key": sub["subject_id"].to_numpy(), "ecg_key": sub["ecg_study_id"].to_numpy(),
                      "row_index_in_split": sub["row_index_in_split"].to_numpy(),
                      "subject_id": sub["subject_id"].to_numpy(), "ecg_study_id": sub["ecg_study_id"].to_numpy(),
                      "split": s}).to_csv(man / f"{s}_row_map.csv", index=False)
        np.save(man / f"{s}_labels.npy", sub[LABELS].to_numpy(dtype=np.float32))
        np.save(man / f"{s}_tabular_raw.npy", sub[TABULAR].to_numpy(dtype=np.float32))

    # back-populate the link table (spec s10)
    patient_split = {sid: s for s in SPLITS for sid in subjects[s]}
    link["split"] = link["subject_id"].map(patient_split)
    exported = set(meta["ecg_study_id"])
    link["exported_in_split"] = link["ecg_study_id"].isin(exported)
    fs = meta.set_index("ecg_study_id")["fusion_subset"]
    link["fusion_subset"] = link["ecg_study_id"].map(fs).fillna("")
    link_out = args.link_table
    link.to_csv(link_out.with_suffix(".csv.tmp"), index=False)
    os.replace(link_out.with_suffix(".csv.tmp"), link_out)

    # checks
    log("running consistency checks")
    v1s.assert_subjects_disjoint(meta)
    v1s.validate_npy_against_metadata(meta, args.split_output_dir)
    for s in SPLITS:
        sub = meta[meta["split"].eq(s)].sort_values("row_index_in_split")
        lab = np.load(args.split_output_dir / f"MIMIC_SHD_{s}_labels.npy", mmap_mode="r")
        tab = np.load(args.split_output_dir / f"MIMIC_SHD_{s}_tabular_features.npy", mmap_mode="r")
        assert np.array_equal(np.asarray(lab), sub[LABELS].to_numpy(dtype=np.float32))
        assert np.array_equal(np.asarray(tab), sub[TABULAR].to_numpy(dtype=np.float32), equal_nan=True)
        assert np.isfinite(np.asarray(lab)).all()
        assert sub["row_index_in_split"].is_unique
    tr_p = set(meta.loc[meta.split.eq("train"), "subject_id"])
    assert (meta.loc[meta.split.eq("train"), "fusion_subset"].isin(["expert", "fusion"])).all()
    assert (meta.loc[~meta.split.eq("train"), "fusion_subset"] == "").all()
    ex_p = set(meta.loc[meta.fusion_subset.eq("expert"), "subject_id"])
    fu_p = set(meta.loc[meta.fusion_subset.eq("fusion"), "subject_id"])
    assert not (ex_p & fu_p) and (ex_p | fu_p) == tr_p
    v1s.random_alignment_check(meta, args.split_output_dir, args.ecg_dir, args.seed, n=20)
    rng = np.random.default_rng(args.seed)
    per_split_checked = {}
    for s in SPLITS:  # extra per-split alignment check (bitwise)
        sub = meta[meta["split"].eq(s)]
        pick = sub.iloc[np.sort(rng.choice(len(sub), size=10, replace=False))]
        wav = np.load(args.split_output_dir / f"MIMIC_SHD_{s}_waveforms.npy", mmap_mode="r")
        for _, r in pick.iterrows():
            ref, length, st = v1s.read_waveform(str(r["path"]), args.ecg_dir)
            assert np.array_equal(np.asarray(wav[int(r["row_index_in_split"]), 0]), ref)
            assert length == int(r["waveform_original_length"]) and st == r["waveform_padded_or_truncated"]
        per_split_checked[s] = 10
    log("consistency checks passed")

    # input hashes of exported ECG files
    if not args.no_hash_inputs:
        t0 = time.time()
        h = hash_inputs(meta, args.ecg_dir, args.read_workers)
        h.to_csv(man / "input_ecg_files_sha256.csv", index=False)
        timing["hash_inputs"] = round(time.time() - t0, 1)
        log(f"hashed {len(h):,} ECG .hea/.dat pairs in {timing['hash_inputs']:.0f}s")

    # build manifest
    stats = {"spec_version": SPEC_VERSION, "seed": args.seed, "fusion_fraction": args.fusion_fraction,
             "link_table_sha256_before_backfill": None,
             "splits": {s: {"ecgs": int(meta.split.eq(s).sum()),
                            "patients": int(meta.loc[meta.split.eq(s), "subject_id"].nunique()),
                            "beyond_365d_negative": int(((meta.split == s) & (meta.link_type == "beyond_365d_negative")).sum()),
                            "waveform_padded": int(((meta.split == s) & (meta.waveform_padded_or_truncated == "padded")).sum()),
                            "waveform_truncated": int(((meta.split == s) & (meta.waveform_padded_or_truncated == "truncated")).sum()),
                            "label_positives": {l: int(meta.loc[meta.split == s, l].sum()) for l in LABELS}}
                        for s in SPLITS},
             "expert": {"ecgs": int(len(expert)), "patients": int(meta.loc[meta.fusion_subset.eq("expert"), "subject_id"].nunique())},
             "fusion": {"ecgs": int(len(fusion)), "patients": int(meta.loc[meta.fusion_subset.eq("fusion"), "subject_id"].nunique())},
             "total_linked_patients_split": int(link["subject_id"].nunique()),
             "per_split_extra_alignment_checked_rows": per_split_checked,
             "timing_seconds": {**timing, "splits_total": round(time.time() - t_start, 1)}}
    tables_manifest = args.link_table.parent / "build_tables_manifest.json"
    merged = {"tables": json.loads(tables_manifest.read_text()) if tables_manifest.exists() else None, "splits": stats}
    for p in (man / "build_manifest.json", args.link_table.parent / "build_manifest.json"):
        p.write_text(json.dumps(merged, indent=1, default=str), encoding="utf-8")
    for s in SPLITS:
        st = stats["splits"][s]
        log(f"  {s}: ECGs={st['ecgs']:,} patients={st['patients']:,} beyond_365d={st['beyond_365d_negative']:,} "
            f"SHD+={st['label_positives'][SHD]:,}")
    log(f"done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
