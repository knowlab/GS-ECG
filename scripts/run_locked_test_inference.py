#!/usr/bin/env python3
"""Stage 4 Part 1: Single-pass locked inference on MIMIC v2 test (7,604) & E1-B cohort.

Strictly requires both locks/ANALYSIS_PLAN_LOCK.json and locks/MODEL_LOCK.json to verify.
Re-checks validation parity (atol <= 1e-6) for every model/fusion BEFORE touching test.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "data_processing"))

from shd.constants import LABEL_COLUMNS, NUM_LABELS, SHD_LABEL
from shd.data.test_guard import authorize_test_access, verify_test_locks
from shd.experiments.echonext_budget import apply_fusion
from shd.utils.paths import get_path
from shd.protocol.dataset import V6MimicDataset, V6TabularOnlyDataset, make_v6_loader, metrics_v6
from shd.protocol.recipes import build_v6_model

ECG_DIR = get_path("raw", "mimic_iv_ecg")
HOSP_DIR = get_path("raw", "mimic_iv_hosp")


def _now() -> str:
    return datetime.now(ZoneInfo("Europe/London")).isoformat()


def _sha(path: Path) -> str:
    d = hashlib.sha256()
    with path.open("rb") as s:
        for chunk in iter(lambda: s.read(8 * 1024 * 1024), b""):
            d.update(chunk)
    return d.hexdigest()


def _save_split_outputs(out_dir: Path, split: str, indices: np.ndarray, labels: np.ndarray, probs: np.ndarray) -> dict:
    assert probs.shape == labels.shape and probs.shape[1] == NUM_LABELS
    assert np.isfinite(probs).all()
    np.save(out_dir / f"{split}_indices.npy", np.asarray(indices, dtype=np.int64))
    np.save(out_dir / f"{split}_labels.npy", np.asarray(labels, dtype=np.float32))
    np.save(out_dir / f"{split}_probs.npy", np.asarray(probs, dtype=np.float32))
    summary = metrics_v6(labels, probs)
    clean = {k: (None if (isinstance(v, float) and not np.isfinite(v)) else v) for k, v in summary.items()}
    (out_dir / f"{split}_summary.json").write_text(json.dumps(clean, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (out_dir / f"{split}_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["label", "auroc", "auprc", "n_positive", "prevalence"])
        w.writeheader()
        for j, name in enumerate(LABEL_COLUMNS):
            yj = labels[:, j]
            w.writerow(
                {
                    "label": name,
                    "auroc": clean[f"{name}_auroc"],
                    "auprc": clean[f"{name}_auprc"],
                    "n_positive": int((yj == 1).sum()),
                    "prevalence": float(np.mean(yj == 1)),
                }
            )
    return clean


@torch.no_grad()
def _forward_torch(model: torch.nn.Module, loader: DataLoader, device: torch.device, is_tab: bool) -> np.ndarray:
    use_amp = device.type == "cuda" and not is_tab
    parts = []
    for batch in loader:
        wave, tab = batch[1], batch[3]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model((wave.to(device, non_blocking=True), tab.to(device, non_blocking=True)))
            logits = out if isinstance(out, torch.Tensor) else out["logits"]
        parts.append(logits.float().sigmoid().cpu().numpy())
    return np.concatenate(parts, axis=0)


def _predict_joblib(loaded: dict, x: np.ndarray) -> np.ndarray:
    prev = loaded["prevalences"]
    cols = []
    for j, est in enumerate(loaded["estimators"]):
        if est is None:
            cols.append(np.full(len(x), float(prev[j]), dtype=np.float32))
        else:
            cols.append(est.predict_proba(x)[:, 1].astype(np.float32))
    return np.column_stack(cols)


def _build_e1b_cohort(runs_dir: Path, outputs_dir: Path, manifests_dir: Path) -> dict:
    """Build relaxed-LVWT sensitivity cohort: eligible patients not in train/val, latest ECG."""
    from data_processing import build_mimic_iv_ext_shd_tables as v2t
    from data_processing import wfdb_io as v1s

    v1 = v1s

    authorize_test_access(
        outputs_dir / "tte_v2.csv",
        caller="scripts.run_v6_stage4_test_inference.e1b",
        split="test",
    )

    e1b_dir = runs_dir / "e1b_eval"
    if (e1b_dir / "e1b_manifest.json").exists():
        print(f"Reusing prepared E1-B arrays in {e1b_dir}", flush=True)
        return json.loads((e1b_dir / "e1b_manifest.json").read_text(encoding="utf-8"))
    e1b_dir.mkdir(parents=True, exist_ok=True)

    train_pts = set(pd.read_csv(runs_dir / "manifests" / "train_row_map.csv", usecols=["patient_key"])["patient_key"].astype("int64"))
    val_pts = set(pd.read_csv(runs_dir / "manifests" / "val_row_map.csv", usecols=["patient_key"])["patient_key"].astype("int64"))
    test_pts = set(pd.read_csv(manifests_dir / "test_row_map.csv", usecols=["subject_id"])["subject_id"].astype("int64"))
    assert len(train_pts) == 35483 and len(val_pts) == 7603 and len(test_pts) == 7604

    tte = pd.read_csv(outputs_dir / "tte_v2.csv", parse_dates=["tte_datetime"], low_memory=False)
    tte_e1 = tte[(~tte["prosthetic_v2"].astype(bool)) & (tte["eligible_E1"].astype(bool))].copy()
    tte_e1["subject_id"] = tte_e1["subject_id"].astype("int64")
    tte_e1["tte_measurement_id"] = tte_e1["tte_measurement_id"].astype("int64")
    tte_e1["tte_datetime"] = pd.to_datetime(tte_e1["tte_datetime"]).astype("datetime64[us]")
    assert len(tte_e1) == 152871, f"Expected 152,871 E1 TTEs, got {len(tte_e1)}"

    e1_subjects_non_tv = set(tte_e1["subject_id"].unique()) - train_pts - val_pts

    ecg_all = v1.load_ecg_records(ECG_DIR, HOSP_DIR)
    ecg_v1, _ = v1.filter_valid_ecgs(ecg_all, ECG_DIR, skip_waveform_check=True)
    qual_exc = set(pd.read_csv(outputs_dir / "ecg_quality_exclusions_v2.csv", usecols=["study_id"])["study_id"].astype("int64"))
    cand = ecg_v1[(~ecg_v1["study_id"].isin(qual_exc)) & (ecg_v1["subject_id"].isin(e1_subjects_non_tv))].copy()
    ok = v1.check_waveforms(ECG_DIR, cand["path"], max_workers=16)
    cand = cand.loc[ok].copy()
    cand["subject_id"] = cand["subject_id"].astype("int64")
    cand["study_id"] = cand["study_id"].astype("int64")
    cand["ecg_time"] = pd.to_datetime(cand["ecg_time"]).astype("datetime64[us]")

    stats_tmp: dict = {}
    linked_e1, _ = v2t.link_ecg_tte(cand.reset_index(drop=True), tte_e1, stats_tmp)
    # Keep latest 1 linked ECG per patient (mirrors val/test rule)
    linked_e1 = (
        linked_e1.sort_values(["subject_id", "ecg_time", "ecg_study_id"], kind="mergesort")
        .groupby("subject_id", sort=False)
        .tail(1)
        .sort_values(["subject_id", "ecg_time", "ecg_study_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    linked_e1 = v1s.encode_tabular_features(linked_e1)

    # Attach TTE-level wall-thickness & E2 flags to mark evaluable LVWT accurately
    tte_flags = tte_e1.set_index("tte_measurement_id")[["lvwt_cm", "has_wall", "included_E2"]]
    linked_e1 = linked_e1.join(tte_flags, on="tte_measurement_id")
    linked_e1["e1b_subgroup"] = np.where(
        linked_e1["subject_id"].isin(test_pts), "a_v2_test_patient", "b_e1_only_new_patient"
    )
    linked_e1["lvwt_evaluable"] = (
        linked_e1["link_type"].eq("within_365d")
        & linked_e1["lvwt_gte_13_flag__state"].isin(["pos", "neg"])
        & linked_e1["has_wall"].fillna(False)
    )

    stats = json.loads((runs_dir / "manifests" / "normalization_stats.json").read_text(encoding="utf-8"))
    wav_mean = np.asarray(stats["waveform_mean"], dtype=np.float32)
    wav_std = np.asarray(stats["waveform_std"], dtype=np.float32)
    wav_scale = np.float32(stats["waveform_scale"])
    tab_med = np.asarray(stats["tabular_median"], dtype=np.float32)
    tab_mean = np.asarray(stats["tabular_mean"], dtype=np.float32)
    tab_std = np.asarray(stats["tabular_std"], dtype=np.float32)

    raw_tab = linked_e1[["sex", "ventricular_rate", "pr_interval", "qrs_duration", "qt_corrected", "age_at_ecg"]].to_numpy(dtype=np.float32)
    norm_tab = ((np.where(np.isnan(raw_tab), tab_med, raw_tab) - tab_mean) / tab_std).astype(np.float32)
    labels = linked_e1[LABEL_COLUMNS].to_numpy(dtype=np.float32)

    n = len(linked_e1)
    waves_norm = np.empty((n, 1, 5000, 12), dtype=np.float32)
    for i, rec_path in enumerate(linked_e1["path"].astype(str)):
        w, _, _ = v1s.read_waveform(rec_path, ECG_DIR)
        waves_norm[i, 0] = (w * wav_scale - wav_mean) / wav_std

    np.save(e1b_dir / "e1b_waveforms_norm.npy", waves_norm)
    np.save(e1b_dir / "e1b_tabular_norm.npy", norm_tab)
    np.save(e1b_dir / "e1b_labels.npy", labels)
    linked_e1.assign(row_index=np.arange(n)).to_csv(e1b_dir / "e1b_metadata.csv", index=False)

    e1b_manifest = {
        "created_london": _now(),
        "total_patients": int(linked_e1["subject_id"].nunique()),
        "total_ecgs": int(n),
        "subgroup_counts": linked_e1["e1b_subgroup"].value_counts().to_dict(),
        "lvwt_evaluable_overall": int(linked_e1["lvwt_evaluable"].sum()),
        "lvwt_evaluable_by_subgroup": linked_e1.groupby("e1b_subgroup")["lvwt_evaluable"].sum().to_dict(),
        "beyond_365d_negative_count": int(linked_e1["link_type"].eq("beyond_365d_negative").sum()),
    }
    (e1b_dir / "e1b_manifest.json").write_text(json.dumps(e1b_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Built E1-B cohort:", json.dumps(e1b_manifest), flush=True)
    return e1b_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-e1b", action="store_true")
    args = parser.parse_args()

    locks_dir = get_path("checkpoints", "governance_locks")
    lock_info = verify_test_locks(locks_dir)
    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    outputs_dir = get_path("processed", "mimic_iv_ext_shd_tables")
    manifests_dir = get_path("processed", "mimic_iv_ext_shd_manifests")
    model_lock = json.loads((locks_dir / "MODEL_LOCK.json").read_text(encoding="utf-8"))

    manifest_out = runs_dir / "stage4_test_inference_manifest.json"
    if manifest_out.exists():
        raise RuntimeError(f"Single-pass test inference already completed: {manifest_out}")

    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Pre-load val & test datasets (guarded by MODEL_LOCK + ANALYSIS_PLAN_LOCK)
    ds_val_full = V6MimicDataset("val")
    test_indices_arg = np.arange(
        len(pd.read_csv(manifests_dir / "test_row_map.csv", usecols=["row_index_in_split"])),
        dtype=np.int64,
    )
    test_stats_path = runs_dir / "manifests" / "normalization_stats.json"
    ds_test_full = V6MimicDataset(
        "test",
        manifests_dir=manifests_dir,
        stats_path=test_stats_path,
        indices=test_indices_arg,
    )
    ds_val_tab = V6TabularOnlyDataset("val")
    ds_test_tab = V6TabularOnlyDataset(
        "test",
        manifests_dir=manifests_dir,
        stats_path=test_stats_path,
        indices=test_indices_arg,
    )

    test_indices = ds_test_full.rows
    test_labels = ds_test_full._labels[test_indices]
    assert len(test_indices) == 7604 and test_labels.shape == (7604, NUM_LABELS)

    loader_cache: dict[tuple[bool, int], tuple[DataLoader, DataLoader]] = {}

    def _get_loaders(is_tab: bool, bs: int) -> tuple[DataLoader, DataLoader]:
        key = (is_tab, bs)
        if key not in loader_cache:
            if is_tab:
                lv = make_v6_loader(ds_val_tab, batch_size=bs, shuffle=False, num_workers=0, pin_memory=False)
                lt = make_v6_loader(ds_test_tab, batch_size=bs, shuffle=False, num_workers=0, pin_memory=False)
            else:
                lv = make_v6_loader(ds_val_full, batch_size=bs, shuffle=False, num_workers=2)
                lt = make_v6_loader(ds_test_full, batch_size=bs, shuffle=False, num_workers=2)
            loader_cache[key] = (lv, lt)
        return loader_cache[key]

    e1b_manifest = None
    e1b_loader = None
    e1b_labels = None
    e1b_tab_np = None
    if not args.skip_e1b:
        e1b_manifest = _build_e1b_cohort(runs_dir, outputs_dir, manifests_dir)
        e1b_dir = runs_dir / "e1b_eval"
        w_e1b = torch.from_numpy(np.load(e1b_dir / "e1b_waveforms_norm.npy"))
        t_e1b_np = np.load(e1b_dir / "e1b_tabular_norm.npy")
        e1b_tab_np = t_e1b_np
        t_e1b = torch.from_numpy(t_e1b_np)
        e1b_labels = np.load(e1b_dir / "e1b_labels.npy")
        zeros_idx = torch.zeros(len(w_e1b), dtype=torch.long)
        zeros_y = torch.zeros((len(w_e1b), NUM_LABELS), dtype=torch.float32)
        e1b_loader = DataLoader(
            TensorDataset(zeros_idx, w_e1b, zeros_y, t_e1b),
            batch_size=256,
            shuffle=False,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )

    evaluated_models = []
    for entry in model_lock["checkpoints"]:
        rdir = PROJECT_ROOT / entry["run_dir"]
        cfg = json.loads((rdir / "config.json").read_text(encoding="utf-8"))
        saved_val = np.load(rdir / "val_probs.npy")
        is_joblib = entry["path"].endswith(".joblib")

        if is_joblib:
            loaded = joblib.load(PROJECT_ROOT / entry["path"])
            val_repro = _predict_joblib(loaded, ds_val_tab._tabular[ds_val_tab.rows])
            np.testing.assert_allclose(val_repro, saved_val, rtol=0, atol=1e-6)
            test_probs = _predict_joblib(loaded, ds_test_tab._tabular[ds_test_tab.rows])
            e1b_probs = _predict_joblib(loaded, e1b_tab_np) if e1b_tab_np is not None else None
        else:
            is_tab = cfg["model"]["backbone"] == "tabular_mlp"
            use_dev = torch.device("cpu") if is_tab else device
            bs = int(cfg["trainer"]["batch_size"])
            lv, lt = _get_loaders(is_tab, bs)
            model = build_v6_model(cfg).to(use_dev)
            ckpt = torch.load(PROJECT_ROOT / entry["path"], map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model"], strict=True)
            del ckpt
            model.requires_grad_(False).eval()

            val_repro = _forward_torch(model, lv, use_dev, is_tab)
            np.testing.assert_allclose(val_repro, saved_val, rtol=0, atol=1e-6)
            test_probs = _forward_torch(model, lt, use_dev, is_tab)
            e1b_probs = None
            if e1b_loader is not None and entry["group"] in {"p0_core", "p0_baselines", "p1_ablations"}:
                parts = []
                use_amp = use_dev.type == "cuda" and not is_tab
                with torch.no_grad():
                    for _, bw, _, bt in e1b_loader:
                        w_in = bw[:, :1, :1, :1] if is_tab else bw
                        with torch.autocast(use_dev.type, dtype=torch.bfloat16, enabled=use_amp):
                            out = model((w_in.to(use_dev, non_blocking=True), bt.to(use_dev, non_blocking=True)))
                            logits = out if isinstance(out, torch.Tensor) else out["logits"]
                        parts.append(logits.float().sigmoid().cpu().numpy())
                e1b_probs = np.concatenate(parts, axis=0)
            del model

        tsum = _save_split_outputs(rdir, "test", test_indices, test_labels, test_probs)
        if e1b_probs is not None:
            e1_out = runs_dir / "e1b_eval" / "preds" / f"{entry['group']}__{entry['name']}"
            e1_out.mkdir(parents=True, exist_ok=True)
            np.save(e1_out / "e1b_probs.npy", np.asarray(e1b_probs, dtype=np.float32))
        evaluated_models.append(
            {
                "id": f"{entry['group']}/{entry['name']}",
                "test_probs_sha256": _sha(rdir / "test_probs.npy"),
                "test_shd_auprc": tsum[f"{SHD_LABEL}_auprc"],
                "test_mean_auprc": tsum["mean_auprc"],
                "test_mean_auroc": tsum["mean_auroc"],
            }
        )
        print(f"[test] {entry['group']}/{entry['name']}: mean_ap={tsum['mean_auprc']:.5f} shd_ap={tsum[f'{SHD_LABEL}_auprc']:.5f}", flush=True)

    evaluated_fusions = []
    for entry in model_lock["fusions"]:
        fdir = PROJECT_ROOT / entry["run_dir"]
        params = json.loads((fdir / "model.json").read_text(encoding="utf-8"))
        va = np.load(Path(params["A"]["folder"]) / "val_probs.npy")
        vc = np.load(Path(params["C"]["folder"]) / "val_probs.npy")
        val_repro = apply_fusion(va, vc, params)
        np.testing.assert_allclose(val_repro, np.load(fdir / "val_probs.npy"), rtol=0, atol=1e-6)

        ta = np.load(Path(params["A"]["folder"]) / "test_probs.npy")
        tc = np.load(Path(params["C"]["folder"]) / "test_probs.npy")
        test_probs = apply_fusion(ta, tc, params)
        tsum = _save_split_outputs(fdir, "test", test_indices, test_labels, test_probs)

        if e1b_loader is not None:
            name_a = Path(params["A"]["folder"]).name
            name_c = Path(params["C"]["folder"]).name
            p_a_path = runs_dir / "e1b_eval" / "preds" / f"p0_core__{name_a}" / "e1b_probs.npy"
            p_c_path = runs_dir / "e1b_eval" / "preds" / f"p0_core__{name_c}" / "e1b_probs.npy"
            if p_a_path.exists() and p_c_path.exists():
                e1_f_probs = apply_fusion(np.load(p_a_path), np.load(p_c_path), params)
                e1_out = runs_dir / "e1b_eval" / "preds" / f"p0_fusion__{entry['name'].replace('/', '__')}"
                e1_out.mkdir(parents=True, exist_ok=True)
                np.save(e1_out / "e1b_probs.npy", np.asarray(e1_f_probs, dtype=np.float32))

        evaluated_fusions.append(
            {
                "id": f"fusion/{entry['name']}",
                "test_probs_sha256": _sha(fdir / "test_probs.npy"),
                "test_mean_auprc": tsum["mean_auprc"],
                "test_mean_auroc": tsum["mean_auroc"],
            }
        )
        print(f"[test] fusion/{entry['name']}: mean_ap={tsum['mean_auprc']:.5f}", flush=True)

    manifest = {
        "completed_london": _now(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "single_pass_verified": True,
        "locks": lock_info,
        "test_rows": int(len(test_labels)),
        "models_evaluated": evaluated_models,
        "fusions_evaluated": evaluated_fusions,
        "e1b_cohort": e1b_manifest,
    }
    manifest_out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"single_pass_complete": True, "models": len(evaluated_models), "fusions": len(evaluated_fusions)}), flush=True)


if __name__ == "__main__":
    main()
