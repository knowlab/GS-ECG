#!/usr/bin/env python3
"""Fit the DGRNet input ablation fusions on T_fusion and evaluate on val."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.fit_probability_calibration_and_fusion import DGR_PAIRS, SEEDS
from shd.constants import LABEL_COLUMNS
from shd.experiments.echonext_budget import apply_fusion, calibrate, calibrated
from shd.experiments.echonext_calgrid_bce import equal_patient_weights, grid_alpha
from shd.utils.paths import get_path
from shd.protocol.metrics_and_bootstrap import (
    eval_member_bootstrap,
    generate_patient_seed_draws,
    summarize_ci,
)
from shd.protocol.recipes import DGRNET_ABLATION_COLUMNS

SHORT_LABELS = ("LVEF", "LVWT", "AS", "AR", "MR", "TR", "PR", "RV", "EFF", "TRV", "SHD")
LABELS = (*SHORT_LABELS, "Macro (11)")
BRANCHES = {"S": "DGRNet", "G": "ECGFounder-Frozen", "S-nodemo": "S-nodemo", "S-wave": "S-wave"}
FAMILIES = (("S", "GS", "S×2"), ("S-nodemo", "GS-nodemo", "S-nodemo×2"), ("S-wave", "GS-wave", "S-wave×2"))
MAIN_MODELS = ("S", "S-nodemo", "S-wave", "G", "GS-nodemo", "GS-wave")
AP_COLS = np.r_[len(LABEL_COLUMNS) : 2 * len(LABEL_COLUMNS), 2 * len(LABEL_COLUMNS) + 1]
N_BOOT = 1000
BOOT_SEED = 2026


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def cohort(manifest: Path):
    indices = {split: np.load(manifest / f"{split}_indices.npy") for split in ("expert", "fusion", "val")}
    keys = {}
    for split, n_rows in (("train", 190862), ("val", 7603)):
        frame = pd.read_csv(
            manifest / f"{split}_row_map.csv",
            usecols=["row_index_in_split", "patient_key", "split"],
            dtype={"patient_key": str},
        )
        np.testing.assert_array_equal(frame["row_index_in_split"], np.arange(n_rows))
        assert frame["split"].eq(split).all() and frame["patient_key"].notna().all()
        keys[split] = frame["patient_key"].to_numpy()

    expert = keys["train"][indices["expert"]]
    fusion = keys["train"][indices["fusion"]]
    val = keys["val"][indices["val"]]
    assert (len(expert), len(fusion), len(val)) == (162256, 28606, 7603)
    assert (len(set(expert)), len(set(fusion)), len(set(val))) == (30161, 5322, 7603)
    assert set(expert).isdisjoint(fusion) and set(expert).isdisjoint(val) and set(fusion).isdisjoint(val)
    np.testing.assert_array_equal(indices["val"], np.arange(len(val)))

    labels = {
        "fusion": np.load(manifest / "train_labels.npy")[indices["fusion"]],
        "val": np.load(manifest / "val_labels.npy")[indices["val"]],
    }
    for split, y in labels.items():
        assert y.shape == (len(indices[split]), len(LABEL_COLUMNS)) and np.isin(y, [0, 1]).all()
    return indices, labels, fusion, equal_patient_weights(fusion)


def read_probs(folder: Path, split: str, expected_indices: np.ndarray, expected_labels: np.ndarray):
    np.testing.assert_array_equal(np.load(folder / f"{split}_indices.npy"), expected_indices, err_msg=str(folder))
    np.testing.assert_array_equal(np.load(folder / f"{split}_labels.npy"), expected_labels, err_msg=str(folder))
    probs = np.load(folder / f"{split}_probs.npy")
    assert probs.shape == expected_labels.shape, folder
    assert np.isfinite(probs).all() and (probs >= 0).all() and (probs <= 1).all(), folder
    return probs


def verify_ablated_config(folder: Path, baseline: Path, name: str):
    cfg = read_json(folder / "config.json")
    assert cfg["condition"] == name
    assert cfg["experiment"].pop("tabular_columns") == list(DGRNET_ABLATION_COLUMNS[name])
    cfg["condition"] = "DGRNet"
    assert cfg == read_json(baseline / "config.json"), f"Training recipe drift: {folder}"


def load_branch(folder, model, seed, indices, labels, weights):
    done = read_json(folder / "completed.json")
    assert done["passed"] and done["seed"] == seed and done["condition"] == model, folder
    assert not done["test_evaluated"] and done["train_rows"] == len(indices["expert"]), folder
    if model in DGRNET_ABLATION_COLUMNS:
        assert done["parameters"] == 734307 and done["reproduction_max_diff"] <= 1e-6, folder
        assert sha256(folder / "best_model.pt") == done["checkpoint_sha256"], folder
    elif model == "ECGFounder-Frozen":
        assert done["frozen_backbone_verified"], folder
    p_fit = read_probs(folder, "fusion", indices["fusion"], labels["fusion"])
    p_val = read_probs(folder, "val", indices["val"], labels["val"])
    coef, audit = calibrate(p_fit, labels["fusion"], weights)
    assert audit["converged"], folder
    return {
        "val": p_val,
        "calibrated_fusion": calibrated(p_fit, coef),
        "coef": coef.tolist(),
        "calibration_audit": audit,
        "source": {
            "folder": str(folder), "condition": model, "seed": seed,
            "checkpoint_sha256": done["checkpoint_sha256"],
            "best_epoch": done["best_epoch"], "completed_epoch": done["completed_epoch"],
            "hashes": {name: sha256(folder / name) for name in (
                "config.json", "completed.json", "fusion_probs.npy", "val_probs.npy",
            )},
        },
    }


def fit_pair(a, c, y_fusion, weights, n_fit_patients):
    alpha, grid_audit = grid_alpha(y_fusion, a["calibrated_fusion"], c["calibrated_fusion"], weights, penalty=0.01)
    params = {
        "kind": "probability", "variant": "cal_grid", "calibration": True,
        "alpha": alpha.tolist(), "penalty": 0.01,
        "A_calibration": a["coef"], "C_calibration": c["coef"],
        "A": a["source"], "C": c["source"],
        "calibration_audit": {"A": a["calibration_audit"], "C": c["calibration_audit"]},
        "grid_audit": grid_audit, "fit_subset": "T_fusion",
        "fit_rows": len(y_fusion), "fit_patients": n_fit_patients,
        "patient_equal_fit_weights": True, "validation_used_to_fit_coefficients": False, "test_used": False,
    }
    return apply_fusion(a["val"], c["val"], params), params


def fusion_members(branches, indices, labels, weights, n_fit_patients, runs, out, baseline_only):
    probs, tags, reproduced = {}, {}, {}
    for specialist, gs, x2 in FAMILIES[:1] if baseline_only else FAMILIES:
        specs = (
            (gs, "GS_ECG", [(f"seed{s}", ("G", s), (specialist, s)) for s in SEEDS]),
            (x2, "DGRNet_x2", [(f"seed{a}_seed{b}", (specialist, a), (specialist, b)) for a, b in DGR_PAIRS]),
        )
        for model, original_name, pairs in specs:
            probs[model] = []
            tags[model] = [tag for tag, _, _ in pairs]
            for tag, key_a, key_c in pairs:
                p, params = fit_pair(branches[key_a], branches[key_c], labels["fusion"], weights, n_fit_patients)
                if specialist == "S":
                    folder = runs / "p0_fusion" / original_name / tag / "cal_grid"
                    archived = read_probs(folder, "val", indices["val"], labels["val"])
                    np.testing.assert_array_equal(params["alpha"], read_json(folder / "model.json")["alpha"])
                    np.testing.assert_allclose(p, archived, rtol=0, atol=1e-6, err_msg=str(folder))
                    reproduced[str(folder)] = {"max_abs_probability_diff": float(np.max(np.abs(p - archived))),
                                                "val_probs_sha256": sha256(folder / "val_probs.npy")}
                    p = archived
                else:
                    folder = out / "fusion" / model.replace("×", "_x") / tag / "cal_grid"
                    folder.mkdir(parents=True, exist_ok=True)
                    for key, data in (("indices", indices["val"]), ("labels", labels["val"]), ("probs", p)):
                        np.save(folder / f"val_{key}.npy", data)
                    write_json(folder / "model.json", params)
                probs[model].append(p)
                print(f"{model} {tag}: cal_grid fitted", flush=True)
    return probs, tags, reproduced


def interval_fields(name, point, draws):
    ci = summarize_ci(draws)
    return {name: point, f"{name}_lo": ci["ci95_low"], f"{name}_hi": ci["ci95_high"],
            f"{name}_valid_draws": ci["valid_draws"]}


def result_tables(labels, probs, tags):
    patient_counts, seed_counts = generate_patient_seed_draws(len(labels), n_boot=N_BOOT, seed=BOOT_SEED)
    point, boot, member_rows = {}, {}, []
    for model, members in probs.items():
        result = eval_member_bootstrap(labels, members, patient_counts, seed_counts, is_pair_ensemble=model.endswith("×2"))
        point[model] = result["point_mean"][AP_COLS]
        boot[model] = result["boot_combined"][:, AP_COLS]
        for tag, values in zip(tags[model], result["member_point"][:, AP_COLS], strict=True):
            member_rows.extend({"model": model, "member": tag, "label": label, "auprc": value}
                               for label, value in zip(LABELS, values, strict=True))
        print(f"{model}: val mean AUPRC {point[model][-1]:.6f}", flush=True)

    gain = {gs: point[gs] - point[x2] for _, gs, x2 in FAMILIES}
    gain_draws = {gs: boot[gs] - boot[x2] for _, gs, x2 in FAMILIES}
    main_rows, question_rows = [], []
    positives = list(labels.sum(axis=0).astype(int)) + [None]
    model_cols = (*MAIN_MODELS, "GS", *(x2 for _, _, x2 in FAMILIES))
    for j, label in enumerate(LABELS):
        row = {"label": label, "val_positives": positives[j], **{model: point[model][j] for model in model_cols}}
        for _, gs, _ in FAMILIES:
            row.update(interval_fields(f"{gs}_gain", gain[gs][j], gain_draws[gs][:, j]))
        main_rows.append(row)

        changes = {"label": label}
        for a, b in (("S", "S-nodemo"), ("S-nodemo", "S-wave"), ("G", "S"), ("G", "S-nodemo"), ("G", "S-wave")):
            changes[f"{a}_minus_{b}"] = point[a][j] - point[b][j]
        for a, b in (("GS-nodemo", "GS"), ("GS-wave", "GS-nodemo"), ("GS-wave", "GS")):
            changes.update(interval_fields(f"gain_{a}_minus_{b}", gain[a][j] - gain[b][j],
                                           gain_draws[a][:, j] - gain_draws[b][:, j]))
        question_rows.append(changes)
    return pd.DataFrame(main_rows), pd.DataFrame(question_rows), pd.DataFrame(member_rows)


def markdown_table(headers, values):
    return ["| " + " | ".join(row) + " |" for row in (headers, ["---", *(["---:"] * (len(headers) - 1))], *values)]


def fmt_interval(row, name):
    lo, hi = (row[f"{name}_{side}"] for side in ("lo", "hi"))
    bounds = [f"{value:+.2g}" if 0 < abs(value) < 0.000005 else f"{value:+.5f}" for value in (lo, hi)]
    return f"{row[name]:+.5f} [{bounds[0]}, {bounds[1]}]"


def report(main, changes, report_dir):
    first_rows = []
    for row in main.to_dict("records"):
        first_rows.append([row["label"], str(int(row["val_positives"])) if pd.notna(row["val_positives"]) else "—",
                           *(f"{row[name]:.5f}" for name in MAIN_MODELS),
                           *(fmt_interval(row, f"{gs}_gain") for _, gs, _ in FAMILIES)])
    change_rows = []
    for row in changes.to_dict("records"):
        change_rows.append([row["label"], *(f"{row[col]:+.5f}" for col in changes.columns[1:6]),
                            fmt_interval(row, "gain_GS-nodemo_minus_GS"),
                            fmt_interval(row, "gain_GS-wave_minus_GS-nodemo"),
                            fmt_interval(row, "gain_GS-wave_minus_GS")])
    baseline, nodemo, wave = (main.iloc[-1][f"{gs}_gain"] for _, gs, _ in FAMILIES)
    macro = changes.iloc[-1]
    valid_draws = int(main.iloc[-1]["GS_gain_valid_draws"])
    lines = [
        "# MIMIC-IV-Ext-SHD v2 DGRNet Input Ablation",
        "",
        "Evaluated on validation (`val`, 7,603 patients). AUPRC is averaged across 3 seeds per label; Macro covers 10 findings plus composite SHD.",
        "",
        f"Macro AUPRC drop after removing age/sex: {macro['S_minus_S-nodemo']:+.5f}; additional drop after removing HR/PR/QRS/QTc: {macro['S-nodemo_minus_S-wave']:+.5f}.",
        "",
        f"Macro AUPRC `G - S` gaps: Full {macro['G_minus_S']:+.5f}, nodemo {macro['G_minus_S-nodemo']:+.5f}, wave {macro['G_minus_S-wave']:+.5f}.",
        "",
        f"Fusion gains (`G+S fusion - S x 2`): Full {baseline:+.5f}, nodemo {nodemo:+.5f}, wave {wave:+.5f}. Shift after removing age/sex: {fmt_interval(macro, 'gain_GS-nodemo_minus_GS')}; after removing intervals: {fmt_interval(macro, 'gain_GS-wave_minus_GS-nodemo')}.",
        "",
        "## Per-Label AUPRC and Fusion Gain",
        "",
        *markdown_table(["Label", "Pos", *MAIN_MODELS, *(f"{gs} - {x2} [95% CI]" for _, gs, x2 in FAMILIES)], first_rows),
        "",
        "## Input Ablation Deltas, G-S Gaps, and Fusion Gain Shifts",
        "",
        "Fusion gain shifts use paired patient-by-seed bootstrap draws for 95% CIs.",
        "",
        *markdown_table(["Label", "S - S-nodemo", "S-nodemo - S-wave", "G - S", "G - S-nodemo", "G - S-wave",
                         "Gain Shift Full->nodemo", "Gain Shift nodemo->wave", "Gain Shift Full->wave"], change_rows),
        "",
        "## Protocol Notes",
        "",
        "- `S-nodemo` retains HR, PR, QRS, and QTc; `S-wave` zeroes all 6 structured inputs while preserving waveform uV amplitude standardization.",
        "- `G` reuses archived `ECGFounder-Frozen` predictions (note asymmetric input availability compared with `S-wave`; see matched ablation in `analyze_matched_val.py`).",
        "- Trained on `T_expert` (162,256 ECGs), selected by validation balanced score, calibrated and fused on patient-disjoint `T_fusion` (5,322 patients, 28,606 ECGs).",
        f"- 95% CIs use joint patient x seed paired bootstrap ({N_BOOT:,} draws, seed {BOOT_SEED}; {valid_draws:,} valid distinct-pair draws).",
        "- Validation-only analysis; locked `test` split remains untouched.",
        "",
        f"Per-label point estimates and CIs: [per_label_auprc.csv]({report_dir / 'per_label_auprc.csv'}).",
    ]
    (report_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-check", action="store_true", help="Refit and verify the six archived cal_grid members only")
    args = parser.parse_args()

    runs = get_path("checkpoints", "mimic_iv_ext_shd")
    out = runs / "knowledge_step2"
    manifest = runs / "manifests"
    indices, labels, fusion_keys, weights = cohort(manifest)
    branches = {}
    for name, model in BRANCHES.items():
        is_ablated = model in DGRNET_ABLATION_COLUMNS
        if is_ablated and args.baseline_check:
            continue
        for seed in SEEDS:
            folder = (out if is_ablated else runs / "p0_core") / f"{model}_seed{seed}"
            if is_ablated:
                verify_ablated_config(folder, runs / "p0_core" / f"DGRNet_seed{seed}", model)
            branches[name, seed] = load_branch(folder, model, seed, indices, labels, weights)

    fused, tags, reproduced = fusion_members(branches, indices, labels, weights, len(set(fusion_keys)), runs, out, args.baseline_check)
    print(f"Replayed {len(reproduced)} baseline fusions; max validation probability difference "
          f"{max(row['max_abs_probability_diff'] for row in reproduced.values()):.3g}", flush=True)
    if args.baseline_check:
        return

    probs = {name: [branches[name, seed]["val"] for seed in SEEDS] for name in BRANCHES}
    probs.update(fused)
    tags.update({name: [f"seed{s}" for s in SEEDS] for name in BRANCHES})
    primary, changes, by_member = result_tables(labels["val"], probs, tags)
    report_dir = get_path("results", "root") / "knowledge_step2"
    report_dir.mkdir(parents=True, exist_ok=True)
    primary.to_csv(report_dir / "per_label_auprc.csv", index=False)
    changes.to_csv(report_dir / "changes_and_gaps.csv", index=False)
    by_member.to_csv(report_dir / "per_member_auprc.csv", index=False)
    report(primary, changes, report_dir)
    source_files = [manifest / name for name in (
        "expert_indices.npy", "fusion_indices.npy", "val_indices.npy", "train_labels.npy", "val_labels.npy",
        "train_row_map.csv", "val_row_map.csv", "train_tabular_raw.npy", "val_tabular_raw.npy", "normalization_stats.json",
    )]
    write_json(report_dir / "analysis_manifest.json", {
        "status": "completed", "evaluation_split": "val", "fit_subset": "T_fusion", "test_used": False,
        "seeds": SEEDS, "distinct_seed_pairs": DGR_PAIRS, "bootstrap_replicates": N_BOOT, "bootstrap_seed": BOOT_SEED,
        "label_columns": dict(zip(SHORT_LABELS, LABEL_COLUMNS, strict=True)),
        "retained_tabular_columns": DGRNET_ABLATION_COLUMNS,
        "branches": [value["source"] for value in branches.values()],
        "reproduced_baseline_fusions": reproduced,
        "manifest_hashes": {str(path): sha256(path) for path in source_files},
    })
    print(f"Completed validation report: {report_dir / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
