#!/usr/bin/env python3
"""Fixed-capacity retrieval from locked GS-ECG and released EchoNext predictions.

No training, calibration, threshold optimization, or model selection is performed.
The six endpoints use their released dataset labels. Bootstrap samples re-rank
the sampled population, with ties resolved by original test-row order.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
GS = ROOT / "runs/echonet/g01_s02_calgrid_bce_seed2026_20261021_163440"
OFFICIAL = ROOT / "reports/echonext_mini_official_reproduction_20261020"
DRAWS = ROOT / "runs/matched_ft_g01_eg06_seed2026_20261022_132706/report/echonext_paired_bootstrap_draws.npz"
PAPER = ROOT / "README.md"
ENDPOINTS = [
    (11, "SHD", "Composite SHD", "Composite structural heart disease"),
    (2, "AS", "Aortic stenosis", "Aortic stenosis"),
    (3, "AR", "Aortic regurgitation", "Aortic regurgitation"),
    (4, "MR", "Mitral regurgitation", "Mitral regurgitation"),
    (5, "TR", "Tricuspid regurgitation", "Tricuspid regurgitation"),
    (6, "PR", "Pulmonary regurgitation", "Pulmonary regurgitation"),
]
CAPACITIES = np.array([*range(1, 21), 30, 40, 50], dtype=int)
DISPLAY = [1, 5, 10, 20, 30, 40, 50]
MODELS = ["EchoNext-Mini released", "GS-ECG"]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def weighted_topk(order, labels, counts, ks):
    """Count positive bootstrap observations among exactly k referred observations.

    Each original patient appears counts[i] times. A multiplicity prefix sum is
    equivalent to expanding these observations and sorting by (-score, row_id).
    The boundary patient's multiplicity is clipped to the remaining capacity.
    """
    weights = counts[order].astype(np.int64)
    cumulative = np.cumsum(weights)
    boundary = np.searchsorted(cumulative, ks, side="left")
    cumulative_positive = np.cumsum(weights[:, None] * labels[order], axis=0)
    excess = cumulative[boundary] - ks
    return cumulative_positive[boundary] - excess[:, None] * labels[order[boundary]]


def check_algorithm():
    """Independent brute-force expansion checks duplicate patients and score ties."""
    rng = np.random.default_rng(19)
    for n in (3, 7, 21):
        for _ in range(20):
            scores = rng.integers(0, 3, size=n)
            labels = rng.integers(0, 2, size=(n, 3))
            draw = rng.integers(0, n, size=n)
            counts = np.bincount(draw, minlength=n)
            ks = np.arange(1, n + 1)
            order = np.argsort(-scores, kind="stable")
            expanded = np.repeat(np.arange(n), counts)
            expanded = expanded[np.lexsort((expanded, -scores[expanded]))]
            expected = np.cumsum(labels[expanded], axis=0)
            np.testing.assert_array_equal(weighted_topk(order, labels, counts, ks), expected)
    return {"brute_force_fixtures": 60, "all_capacities_checked": True, "ties_and_duplicates": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    algorithm = check_algorithm()
    registered = {}

    def register(path, expected=None):
        path = Path(path)
        digest = sha(path)
        if expected is not None and digest != expected:
            raise ValueError(f"Source hash mismatch: {path}")
        registered[str(path)] = {"sha256": digest, "bytes": path.stat().st_size}
        return path

    official_protocol = json.loads(register(OFFICIAL / "protocol.json").read_text())
    official_manifest = json.loads(register(OFFICIAL / "output_manifest_sha256.json").read_text())
    label_names = official_protocol["label_columns"]
    for name in ("test_probs.npy", "test_labels.npy", "test_row_map.csv"):
        register(OFFICIAL / name, official_manifest[name])
    # Recheck the provenance of the original author forward pass, including inputs.
    for name, digest in official_protocol["source_sha256"].items():
        if name.endswith(("weights.pt", "resnet1d_tabular.py", "echonext_metadata_100k.csv",
                          "EchoNext_test_waveforms.npy", "EchoNext_test_tabular_features.npy",
                          "waveform_normalization_params.json", "tabular_transformer.joblib", "SHA256SUMS.txt")):
            register(name, digest)
    lock_path = register(GS / "selection/model_lock.json")
    lock = json.loads(lock_path.read_text())
    input_lock = json.loads(register(GS / "selection/test_input_lock.json").read_text())
    assert sha(lock_path) == input_lock["model_lock_sha256"]
    fusion_path = register(GS / "fusion/EG06_ES03/cal_grid/model.json", lock["selected"]["model_sha256"])
    fusion = json.loads(fusion_path.read_text())
    for branch in ("A", "C"):
        register(fusion[branch]["checkpoint"], fusion[branch]["checkpoint_sha256"])
        register(fusion[branch]["config"])
    assert lock["selected_branch_aliases"] == {"selected_G": "EG06", "selected_S": "ES03"}
    assert lock["test_used_for_selection"] is False
    pred = GS / "evaluation/predictions/selected_fusion"
    # Cross-check GS scores against the independently archived source manifest.
    archived = json.loads(register(ROOT / "reports/echonext_gs_es03_seed2026_ci_check_20261022_151752/verification.json").read_text())
    expected_gs = {item["path"]: item["sha256"] for item in archived["source_files"]}
    for name in ("test_probs.npy", "test_labels.npy", "test_indices.npy"):
        path = pred / name
        register(path, expected_gs.get(str(path)))
    map_path = register(GS / "manifests/test_row_map.csv", input_lock["test_row_map_sha256"])
    register(GS / "manifests/test_labels.npy", input_lock["test_labels_sha256"])
    register(DRAWS)
    register(PAPER)
    register(Path(__file__).resolve())
    maps = pd.read_csv(map_path)
    official_maps = pd.read_csv(OFFICIAL / "test_row_map.csv")
    for column in ("patient_key", "ecg_key", "row_index_in_split"):
        np.testing.assert_array_equal(maps[column], official_maps[column])
    assert maps.patient_key.is_unique and maps.ecg_key.is_unique
    y_all = np.load(OFFICIAL / "test_labels.npy", allow_pickle=False)
    np.testing.assert_array_equal(y_all, np.load(pred / "test_labels.npy", allow_pickle=False))
    np.testing.assert_array_equal(y_all, np.load(GS / "manifests/test_labels.npy", allow_pickle=False))
    np.testing.assert_array_equal(np.load(pred / "test_indices.npy"), np.arange(5442))
    assert y_all.shape == (5442, 12) and np.isin(y_all, [0, 1]).all()
    meta_path = next(Path(p) for p in registered if p.endswith("echonext_metadata_100k.csv"))
    meta = pd.read_csv(meta_path)
    test = meta.loc[meta.split.eq("test")].reset_index(drop=True)
    for col in ("patient_key", "ecg_key"):
        np.testing.assert_array_equal(maps[col], test[col])
    np.testing.assert_array_equal(y_all, test[label_names].to_numpy())
    assert test.most_recent_ecg.eq(1).all()
    patient_sets = {split: set(meta.loc[meta.split.eq(split), "patient_key"]) for split in ("train", "val", "test")}
    assert not (patient_sets["train"] & patient_sets["test"] or patient_sets["val"] & patient_sets["test"] or patient_sets["train"] & patient_sets["val"])
    probs = [np.load(OFFICIAL / "test_probs.npy"), np.load(pred / "test_probs.npy")]
    for p in probs:
        assert p.shape == y_all.shape and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    with np.load(DRAWS, allow_pickle=False) as draws:
        counts = draws["counts"].copy()
        np.testing.assert_array_equal(draws["patient_ids"].astype(str), maps.patient_key.to_numpy().astype(str))
        assert int(draws["seed"]) == 2026 and draws["labels"].tolist() == label_names
    assert counts.shape == (1000, 5442) and np.all(counts.sum(axis=1) == 5442)
    n = len(y_all)
    ks = (n * CAPACITIES + 99) // 100
    y = y_all[:, [entry[0] for entry in ENDPOINTS]].astype(np.int64)
    orders = [[np.argsort(-p[:, j], kind="stable") for j, *_ in ENDPOINTS] for p in probs]
    protocol = {
        "created_london": datetime.now(ZoneInfo("Europe/London")).isoformat(),
        "dataset": "EchoNext-Mini 1.1.1 official test split", "test_patients": n,
        "GS_model": "EG06 + ES03 cal_grid, seed2026 (the manuscript GS-ECG)",
        "baseline": "Author released weights.pt; archived FP32 inference", "new_forward_pass": False,
        "training": False, "model_selection": False, "new_calibration": False,
        "ranking": "descending model probability; ties by original test-row order",
        "n_referred": "ceil(N * capacity_percent / 100), integer arithmetic",
        "capacities_percent": CAPACITIES.tolist(), "figure5_capacities_percent": [1, 5, 10, 20],
        "figure6_capacities_percent": [10, 20, 30, 40, 50],
        "primary_analysis": "Each endpoint ranked by its own probability, separately for each model",
        "secondary_analysis": "One composite-SHD referral list per model, then all six outcomes evaluated within that list",
        "net_extra_cases": "GS TP minus released-model TP; not GS-only positives; do not sum overlapping diagnoses",
        "bootstrap": {"replicates": 1000, "seed": 2026, "unit": "patient", "paired": True,
                      "source": str(DRAWS), "rerank_within_resample": True, "fixed_original_row_tiebreak": True,
                      "CI": "unadjusted percentile 2.5-97.5%; fixed fitted models; not training/selection uncertainty"},
        "evidence_scope": "Post hoc supplementary benchmark analysis on a previously observed test set, not an untouched external validation",
        "test_previously_observed": lock["test_previously_observed"],
        "rare_labels_retained": "AR=66, PR=20; no minimum-positive filter", "source_paper": str(PAPER),
    }
    write_json(out / "protocol.json", protocol)
    write_json(out / "input_manifest_sha256.json", registered)
    # dimensions: analysis, model, endpoint, capacity
    point = np.empty((2, 2, 6, len(ks)), dtype=np.int64)
    bootstrap = np.empty((1000, *point.shape), dtype=np.int64)

    def compute(weights):
        result = np.empty_like(point)
        for model in range(2):
            result[1, model] = weighted_topk(orders[model][0], y, weights, ks).T
            for endpoint in range(6):
                result[0, model, endpoint] = weighted_topk(orders[model][endpoint], y[:, endpoint: endpoint + 1], weights, ks)[:, 0]
        return result

    point[:] = compute(np.ones(n, dtype=int))
    for i, weights in enumerate(counts):
        bootstrap[i] = compute(weights)
        if (i + 1) % 250 == 0:
            print(json.dumps({"phase": "paired bootstrap", "completed": i + 1, "total": 1000}), flush=True)
    # Independently check the real-data point estimates with direct slicing.
    for model in range(2):
        for endpoint in range(6):
            for c, k in enumerate(ks):
                assert point[0, model, endpoint, c] == y[orders[model][endpoint][:k], endpoint].sum()
                assert point[1, model, endpoint, c] == y[orders[model][0][:k], endpoint].sum()
    assert np.array_equal(point[0, :, 0], point[1, :, 0])
    bootstrap_positive = counts.astype(np.int64) @ y
    rows = []
    metrics = []
    for analysis, analysis_name in enumerate(("label_specific_ranking", "single_composite_SHD_ranking")):
        for e, (_, code, display, zh) in enumerate(ENDPOINTS):
            total = int(y[:, e].sum())
            for c, (capacity, k) in enumerate(zip(CAPACITIES, ks)):
                base, gs = point[analysis, :, e, c]
                delta_draw = bootstrap[:, analysis, 1, e, c] - bootstrap[:, analysis, 0, e, c]
                lo, hi = np.percentile(delta_draw, [2.5, 97.5])
                referred = [set(orders[m][e if analysis == 0 else 0][:k]) for m in range(2)]
                positive_sets = [selected & set(np.flatnonzero(y[:, e])) for selected in referred]
                new = len(positive_sets[1] - positive_sets[0])
                missed = len(positive_sets[0] - positive_sets[1])
                assert new - missed == gs - base
                row = dict(analysis=analysis_name, endpoint=code, endpoint_display=display, endpoint_zh=zh,
                           capacity_percent=int(capacity), n_patients=n, n_referred=int(k), actual_capacity_percent=100 * int(k) / n,
                           n_positive=total, prevalence=total / n, official_TP=int(base), GS_TP=int(gs),
                           net_extra_cases=int(gs - base), net_extra_cases_CI_low=float(lo), net_extra_cases_CI_high=float(hi),
                           official_sensitivity=base / total, GS_sensitivity=gs / total,
                           official_PPV=base / k, GS_PPV=gs / k,
                           net_extra_cases_per_1000=(gs - base) * 1000 / n,
                           GS_only_positive_cases=new, official_only_positive_cases=missed,
                           shared_positive_cases=len(positive_sets[0] & positive_sets[1]),
                           referral_list_overlap=len(referred[0] & referred[1]))
                rows.append(row)
                for model, tp in enumerate((base, gs)):
                    fp = k - tp
                    fn = total - tp
                    tn = n - total - fp
                    btp = bootstrap[:, analysis, model, e, c]
                    bp = bootstrap_positive[:, e]
                    bt = n - bp - (k - btp)
                    bp_denominator = np.where(bp > 0, bp, np.nan)
                    bn_denominator = np.where(n > bp, n - bp, np.nan)
                    values = dict(TP=(tp, btp), sensitivity=(tp / total, btp / bp_denominator),
                                  specificity=(tn / (n - total), bt / bn_denominator), PPV=(tp / k, btp / k),
                                  NPV=(tn / (n - k), bt / (n - k)),
                                  not_referred_prevalence=(fn / (n - k), (bp - btp) / (n - k)))
                    for metric, (value, sampled) in values.items():
                        interval = np.nanpercentile(sampled, [2.5, 97.5])
                        metrics.append(dict(analysis=analysis_name, endpoint=code, capacity_percent=int(capacity),
                                            n_referred=int(k), model=MODELS[model], metric=metric, value=float(value),
                                            CI_low=float(interval[0]), CI_high=float(interval[1]), bootstrap_valid=int(np.isfinite(sampled).sum())))
    table = pd.DataFrame(rows)
    for name in table.analysis.unique():
        data = table.loc[table.analysis.eq(name)]
        data.to_csv(out / f"{name}_all_capacities.csv", index=False)
        data.loc[data.capacity_percent.isin(DISPLAY)].to_csv(out / f"{name}_display_capacities.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "model_metrics_paired_bootstrap_CI.csv", index=False)
    np.savez_compressed(out / "paired_bootstrap_TP.npz", counts=counts, positive_counts=bootstrap_positive,
                        TP=bootstrap, capacity_percent=CAPACITIES, endpoint=np.array([e[1] for e in ENDPOINTS]), models=np.array(MODELS))
    audit = maps.copy()
    for e, (index, code, *_rest) in enumerate(ENDPOINTS):
        audit[f"{code}_label"] = y[:, e]
        for model, name in enumerate(("official", "GS")):
            audit[f"{name}_{code}_probability"] = probs[model][:, index]
            ranks = np.empty(n, dtype=int)
            ranks[orders[model][e]] = np.arange(1, n + 1)
            audit[f"{name}_{code}_rank"] = ranks
    audit.to_csv(out / "patient_level_ranks_and_labels.csv", index=False)
    summary_metrics = {}
    for name, p in zip(MODELS, probs):
        summary_metrics[name] = dict(macro_AP12=float(np.mean([average_precision_score(y_all[:, j], p[:, j]) for j in range(12)])),
                                    SHD_AUROC=float(roc_auc_score(y_all[:, -1], p[:, -1])))
    assert abs(summary_metrics["GS-ECG"]["macro_AP12"] - 0.3486575266923116) < 1e-12
    assert abs(summary_metrics["EchoNext-Mini released"]["SHD_AUROC"] - 0.8197110737213302) < 1e-12
    verification = dict(passed=True, patient_order_exact=True, labels_match_source_metadata=True,
                        train_val_test_patient_disjoint=True, one_latest_ECG_per_test_patient=True,
                        source_hashes_verified=True, archived_predictions_match_hashes=True,
                        algorithm_verification=algorithm, independent_direct_topk_check=True,
                        duplicate_aware_bootstrap=True, bootstrap_replicates=1000,
                        same_capacity_both_models=True, net_gain_equals_GS_only_minus_official_only=True,
                        manuscript_metrics_reproduced=summary_metrics, no_model_changes=True,
                        source_count=len(registered))
    # Ensure the analysis did not alter any registered source.
    assert all(sha(p) == item["sha256"] for p, item in registered.items())
    write_json(out / "verification.json", verification)
    shutil.copy2(__file__, out / "evaluate_echonext_fixed_capacity.py")
    write_json(out / "output_manifest_sha256.json", {p.name: sha(p) for p in out.iterdir() if p.is_file() and p.name != "output_manifest_sha256.json"})
    print(table.loc[table.analysis.eq("label_specific_ranking") & table.capacity_percent.isin([1, 5, 10, 20]),
                    ["endpoint", "capacity_percent", "n_referred", "n_positive", "official_TP", "GS_TP", "net_extra_cases", "net_extra_cases_CI_low", "net_extra_cases_CI_high"]].to_string(index=False))
    print(json.dumps({"out": str(out), "verification": verification}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
