#!/usr/bin/env python3
"""Evaluate matched G-nodemo/G-wave + S-nodemo/S-wave input ablations on val (exploratory).

Fits cal_grid fusions on T_fusion (28,606 ECGs / 5,322 patients, patient-equal weights)
without touching prior knowledge_step2 artifacts or the sealed test split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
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
from shd.protocol.recipes import DGRNET_ABLATION_COLUMNS, ECGFOUNDER_ABLATION_COLUMNS

SHORT_LABELS = ("LVEF", "LVWT", "AS", "AR", "MR", "TR", "PR", "RV", "EFF", "TRV", "SHD")
LABELS = (*SHORT_LABELS, "Macro (11)")
K = len(LABEL_COLUMNS)
AU_COLS = np.r_[0:K, 2 * K]
AP_COLS = np.r_[K : 2 * K, 2 * K + 1]
N_BOOT = 1000
BOOT_SEED = 2026

BRANCHES = {
    "S": ("DGRNet", True),
    "S-nodemo": ("S-nodemo", False),
    "S-wave": ("S-wave", False),
    "G": ("ECGFounder-Frozen", True),
    "G-nodemo": ("G-nodemo", False),
    "G-wave": ("G-wave", False),
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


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
    for y in labels.values():
        assert np.isin(y, [0, 1]).all()
    return indices, labels, fusion, equal_patient_weights(fusion)


def read_probs(folder: Path, split: str, expected_indices: np.ndarray, expected_labels: np.ndarray):
    np.testing.assert_array_equal(np.load(folder / f"{split}_indices.npy"), expected_indices, err_msg=str(folder))
    np.testing.assert_array_equal(np.load(folder / f"{split}_labels.npy"), expected_labels, err_msg=str(folder))
    probs = np.load(folder / f"{split}_probs.npy")
    assert probs.shape == expected_labels.shape, folder
    assert np.isfinite(probs).all() and (probs >= 0).all() and (probs <= 1).all(), folder
    return probs


def verify_ablated_config(folder: Path, baseline: Path, model: str):
    cfg = read_json(folder / "config.json")
    assert cfg["condition"] == model
    if model in DGRNET_ABLATION_COLUMNS:
        assert cfg["experiment"].pop("tabular_columns") == list(DGRNET_ABLATION_COLUMNS[model])
        cfg["condition"] = "DGRNet"
    elif model in ECGFOUNDER_ABLATION_COLUMNS:
        assert cfg["experiment"].pop("tabular_columns") == list(ECGFOUNDER_ABLATION_COLUMNS[model])
        cfg["condition"] = "ECGFounder-Frozen"
    else:
        raise ValueError(model)
    assert cfg == read_json(baseline / "config.json"), f"Training recipe drift: {folder}"


def load_branch(folder: Path, model: str, seed: int, indices, labels, weights):
    done = read_json(folder / "completed.json")
    assert done["passed"] and done["seed"] == seed and done["condition"] == model, folder
    assert not done["test_evaluated"] and done["train_rows"] == len(indices["expert"]), folder
    assert not done.get("test_evaluated", False)
    assert done["reproduction_max_diff"] <= 1e-6, folder
    assert sha256(folder / "best_model.pt") == done["checkpoint_sha256"], folder
    if model in DGRNET_ABLATION_COLUMNS:
        assert done["parameters"] == 734307, folder
    elif model in ECGFOUNDER_ABLATION_COLUMNS or model == "ECGFounder-Frozen":
        assert done["parameters"] == 31470163, folder
        assert done["frozen_backbone_verified"], folder
        init_audit = read_json(folder / "initialization_audit.json")
        assert init_audit["trainable_parameters"] == 804899, folder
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
            "folder": str(folder),
            "condition": model,
            "seed": seed,
            "checkpoint_sha256": done["checkpoint_sha256"],
            "best_epoch": done["best_epoch"],
            "completed_epoch": done["completed_epoch"],
            "elapsed_seconds": done.get("elapsed_seconds"),
            "hashes": {
                name: sha256(folder / name)
                for name in ("config.json", "completed.json", "fusion_probs.npy", "val_probs.npy")
            },
        },
    }


def fit_pair(a, c, y_fusion, weights, n_fit_patients):
    alpha, grid_audit = grid_alpha(y_fusion, a["calibrated_fusion"], c["calibrated_fusion"], weights, penalty=0.01)
    params = {
        "kind": "probability",
        "variant": "cal_grid",
        "calibration": True,
        "alpha": alpha.tolist(),
        "penalty": 0.01,
        "A_calibration": a["coef"],
        "C_calibration": c["coef"],
        "A": a["source"],
        "C": c["source"],
        "calibration_audit": {"A": a["calibration_audit"], "C": c["calibration_audit"]},
        "grid_audit": grid_audit,
        "fit_subset": "T_fusion",
        "fit_rows": int(len(y_fusion)),
        "fit_patients": int(n_fit_patients),
        "patient_equal_fit_weights": True,
        "validation_used_to_fit_coefficients": False,
        "test_used": False,
    }
    return apply_fusion(a["val"], c["val"], params), params


def build_fusions(branches, indices, labels, weights, n_fit_patients, runs: Path):
    fus_out = runs / "knowledge_step2" / "fusion_matched"
    specs = (
        # Archived Full (verify parity)
        ("GS_full", True, "p0_fusion/GS_ECG", [(f"seed{s}", ("G", s), ("S", s)) for s in SEEDS]),
        ("S_x2", True, "p0_fusion/DGRNet_x2", [(f"seed{a}_seed{b}", ("S", a), ("S", b)) for a, b in DGR_PAIRS]),
        # Prior S×2 ablated (verify parity against runs_v2/knowledge_step2/fusion)
        ("S-nodemo_x2", True, "knowledge_step2/fusion/S-nodemo_x2", [(f"seed{a}_seed{b}", ("S-nodemo", a), ("S-nodemo", b)) for a, b in DGR_PAIRS]),
        ("S-wave_x2", True, "knowledge_step2/fusion/S-wave_x2", [(f"seed{a}_seed{b}", ("S-wave", a), ("S-wave", b)) for a, b in DGR_PAIRS]),
        # Asymmetric prior fusions (verify parity against runs_v2/knowledge_step2/fusion)
        ("GS-asym-nodemo", True, "knowledge_step2/fusion/GS-nodemo", [(f"seed{s}", ("G", s), ("S-nodemo", s)) for s in SEEDS]),
        ("GS-asym-wave", True, "knowledge_step2/fusion/GS-wave", [(f"seed{s}", ("G", s), ("S-wave", s)) for s in SEEDS]),
        # NEW matched G+S fusions
        ("GS-matched-nodemo", False, "GS-matched-nodemo", [(f"seed{s}", ("G-nodemo", s), ("S-nodemo", s)) for s in SEEDS]),
        ("GS-matched-wave", False, "GS-matched-wave", [(f"seed{s}", ("G-wave", s), ("S-wave", s)) for s in SEEDS]),
    )

    probs, tags, reproduced = {}, {}, {}
    for name, has_archived, rel_dir, pairs in specs:
        probs[name] = []
        tags[name] = [tag for tag, _, _ in pairs]
        for tag, key_a, key_c in pairs:
            p, params = fit_pair(branches[key_a], branches[key_c], labels["fusion"], weights, n_fit_patients)
            if has_archived:
                arch_dir = runs / rel_dir / tag / "cal_grid"
                archived = read_probs(arch_dir, "val", indices["val"], labels["val"])
                np.testing.assert_array_equal(params["alpha"], read_json(arch_dir / "model.json")["alpha"])
                diff = float(np.max(np.abs(p - archived)))
                assert diff <= 1e-6, f"Parity drift at {arch_dir}: max_diff={diff}"
                reproduced[str(arch_dir)] = {
                    "max_abs_probability_diff": diff,
                    "val_probs_sha256": sha256(arch_dir / "val_probs.npy"),
                }
                p = archived
            else:
                out_dir = fus_out / rel_dir / tag / "cal_grid"
                out_dir.mkdir(parents=True, exist_ok=True)
                np.save(out_dir / "val_indices.npy", indices["val"])
                np.save(out_dir / "val_labels.npy", labels["val"])
                np.save(out_dir / "val_probs.npy", p)
                write_json(out_dir / "model.json", params)
            probs[name].append(p)
    return probs, tags, reproduced


def ci_dict(name: str, point_val: float, boot_arr: np.ndarray):
    ci = summarize_ci(boot_arr)
    return {
        name: float(point_val),
        f"{name}_lo": ci["ci95_low"],
        f"{name}_hi": ci["ci95_high"],
        f"{name}_valid_draws": ci["valid_draws"],
    }


def fmt_ci(val: float, lo: float | None, hi: float | None) -> str:
    if lo is None or hi is None:
        return f"{val:+.5f} [NA, NA]"
    b = [f"{v:+.2g}" if 0 < abs(v) < 0.000005 else f"{v:+.5f}" for v in (lo, hi)]
    return f"{val:+.5f} [{b[0]}, {b[1]}]"


def md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(r) + " |" for r in (headers, ["---", *(["---:"] * (len(headers) - 1))], *rows)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    runs = get_path("checkpoints", "mimic_iv_ext_shd")
    step2 = runs / "knowledge_step2"
    manifest = runs / "manifests"
    indices, labels, fusion_keys, weights = cohort(manifest)
    n_fit_patients = len(set(fusion_keys))

    branches = {}
    for name, (model, is_core) in BRANCHES.items():
        for s in SEEDS:
            folder = (runs / "p0_core" if is_core else step2) / f"{model}_seed{s}"
            if not is_core:
                base_name = "DGRNet" if model in DGRNET_ABLATION_COLUMNS else "ECGFounder-Frozen"
                verify_ablated_config(folder, runs / "p0_core" / f"{base_name}_seed{s}", model)
            branches[(name, s)] = load_branch(folder, model, s, indices, labels, weights)

    fused, tags, reproduced = build_fusions(branches, indices, labels, weights, n_fit_patients, runs)
    max_repro = max(v["max_abs_probability_diff"] for v in reproduced.values())
    print(f"Replayed {len(reproduced)} archived fusions; max prob diff = {max_repro:.3e}", flush=True)

    probs = {name: [branches[(name, s)]["val"] for s in SEEDS] for name in BRANCHES}
    probs.update(fused)
    tags.update({name: [f"seed{s}" for s in SEEDS] for name in BRANCHES})

    y_val = labels["val"]
    patient_counts, seed_counts = generate_patient_seed_draws(len(y_val), n_boot=N_BOOT, seed=BOOT_SEED)

    point_au, boot_au = {}, {}
    point_ap, boot_ap = {}, {}
    member_rows = []
    for name, plist in probs.items():
        res = eval_member_bootstrap(
            y_val,
            plist,
            patient_counts,
            seed_counts,
            is_pair_ensemble=name.endswith("_x2"),
        )
        point_au[name] = res["point_mean"][AU_COLS]
        boot_au[name] = res["boot_combined"][:, AU_COLS]
        point_ap[name] = res["point_mean"][AP_COLS]
        boot_ap[name] = res["boot_combined"][:, AP_COLS]
        for tag, row_au, row_ap in zip(
            tags[name], res["member_point"][:, AU_COLS], res["member_point"][:, AP_COLS], strict=True
        ):
            for j, lbl in enumerate(LABELS):
                member_rows.append(
                    {"model": name, "member": tag, "label": lbl, "auroc": float(row_au[j]), "auprc": float(row_ap[j])}
                )

    positives = list(y_val.sum(axis=0).astype(int)) + [None]
    model_order = [
        "S", "S-nodemo", "S-wave",
        "G", "G-nodemo", "G-wave",
        "S_x2", "S-nodemo_x2", "S-wave_x2",
        "GS_full", "GS-matched-nodemo", "GS-matched-wave",
        "GS-asym-nodemo", "GS-asym-wave",
    ]

    def build_metric_df(point_m, boot_m):
        rows = []
        for j, lbl in enumerate(LABELS):
            r = {"label": lbl, "val_positives": positives[j]}
            for m in model_order:
                r[m] = float(point_m[m][j])
            r.update(ci_dict("gain_full", point_m["GS_full"][j] - point_m["S_x2"][j], boot_m["GS_full"][:, j] - boot_m["S_x2"][:, j]))
            r.update(ci_dict("gain_matched_nodemo", point_m["GS-matched-nodemo"][j] - point_m["S-nodemo_x2"][j], boot_m["GS-matched-nodemo"][:, j] - boot_m["S-nodemo_x2"][:, j]))
            r.update(ci_dict("gain_matched_wave", point_m["GS-matched-wave"][j] - point_m["S-wave_x2"][j], boot_m["GS-matched-wave"][:, j] - boot_m["S-wave_x2"][:, j]))
            r.update(ci_dict("gain_asym_nodemo", point_m["GS-asym-nodemo"][j] - point_m["S-nodemo_x2"][j], boot_m["GS-asym-nodemo"][:, j] - boot_m["S-nodemo_x2"][:, j]))
            r.update(ci_dict("gain_asym_wave", point_m["GS-asym-wave"][j] - point_m["S-wave_x2"][j], boot_m["GS-asym-wave"][:, j] - boot_m["S-wave_x2"][:, j]))
            rows.append(r)
        return pd.DataFrame(rows)

    df_ap = build_metric_df(point_ap, boot_ap)
    df_au = build_metric_df(point_au, boot_au)

    contrast_specs = [
        ("S_minus_S_nodemo", "S", "S-nodemo"),
        ("S_nodemo_minus_S_wave", "S-nodemo", "S-wave"),
        ("S_minus_S_wave", "S", "S-wave"),
        ("G_minus_G_nodemo", "G", "G-nodemo"),
        ("G_nodemo_minus_G_wave", "G-nodemo", "G-wave"),
        ("G_minus_G_wave", "G", "G-wave"),
        ("G_minus_S_full", "G", "S"),
        ("G_nodemo_minus_S_nodemo", "G-nodemo", "S-nodemo"),
        ("G_wave_minus_S_wave", "G-wave", "S-wave"),
        ("GS_full_minus_S_x2", "GS_full", "S_x2"),
        ("GS_matched_nodemo_minus_S_nodemo_x2", "GS-matched-nodemo", "S-nodemo_x2"),
        ("GS_matched_wave_minus_S_wave_x2", "GS-matched-wave", "S-wave_x2"),
        ("asym_minus_matched_nodemo", "GS-asym-nodemo", "GS-matched-nodemo"),
        ("asym_minus_matched_wave", "GS-asym-wave", "GS-matched-wave"),
    ]
    gain_shift_specs = [
        ("matched_gain_shift_full_to_nodemo", ("GS-matched-nodemo", "S-nodemo_x2"), ("GS_full", "S_x2")),
        ("matched_gain_shift_nodemo_to_wave", ("GS-matched-wave", "S-wave_x2"), ("GS-matched-nodemo", "S-nodemo_x2")),
        ("matched_gain_shift_full_to_wave", ("GS-matched-wave", "S-wave_x2"), ("GS_full", "S_x2")),
    ]

    contrast_rows = []
    for metric_name, point_m, boot_m in (("auprc", point_ap, boot_ap), ("auroc", point_au, boot_au)):
        for j, lbl in enumerate(LABELS):
            row = {"metric": metric_name, "label": lbl}
            for cname, a, b in contrast_specs:
                row.update(ci_dict(cname, point_m[a][j] - point_m[b][j], boot_m[a][:, j] - boot_m[b][:, j]))
            for cname, (a1, b1), (a0, b0) in gain_shift_specs:
                pt = (point_m[a1][j] - point_m[b1][j]) - (point_m[a0][j] - point_m[b0][j])
                dr = (boot_m[a1][:, j] - boot_m[b1][:, j]) - (boot_m[a0][:, j] - boot_m[b0][:, j])
                row.update(ci_dict(cname, pt, dr))
            contrast_rows.append(row)
    df_contrasts = pd.DataFrame(contrast_rows)

    out_dir = get_path("results", "root") / "knowledge_step2" / "matched_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_ap.to_csv(out_dir / "per_label_metrics_auprc.csv", index=False)
    df_au.to_csv(out_dir / "per_label_metrics_auroc.csv", index=False)
    df_contrasts.to_csv(out_dir / "matched_contrasts_and_leakage.csv", index=False)
    pd.DataFrame(member_rows).to_csv(out_dir / "per_member_metrics.csv", index=False)

    # Render Markdown report
    ap_c = df_contrasts[df_contrasts["metric"] == "auprc"].set_index("label")
    au_c = df_contrasts[df_contrasts["metric"] == "auroc"].set_index("label")
    macro_ap = df_ap.set_index("label").loc["Macro (11)"]
    macro_au = df_au.set_index("label").loc["Macro (11)"]
    mc_ap = ap_c.loc["Macro (11)"]
    mc_au = au_c.loc["Macro (11)"]

    def _fci(sr, prefix):
        return fmt_ci(sr[prefix], sr[f"{prefix}_lo"], sr[f"{prefix}_hi"])

    t1_cols = ["S", "S-nodemo", "S-wave", "G", "G-nodemo", "G-wave"]
    t1_rows = []
    for _, r in df_ap.iterrows():
        lbl = r["label"]
        t1_rows.append([
            lbl,
            str(int(r["val_positives"])) if pd.notna(r["val_positives"]) else "—",
            *(f"{r[c]:.5f}" for c in t1_cols),
            fmt_ci(r["gain_full"], r["gain_full_lo"], r["gain_full_hi"]),
            fmt_ci(r["gain_matched_nodemo"], r["gain_matched_nodemo_lo"], r["gain_matched_nodemo_hi"]),
            fmt_ci(r["gain_matched_wave"], r["gain_matched_wave_lo"], r["gain_matched_wave_hi"]),
        ])

    t2_rows = []
    for _, r in df_au.iterrows():
        lbl = r["label"]
        t2_rows.append([
            lbl,
            *(f"{r[c]:.5f}" for c in t1_cols),
            fmt_ci(r["gain_full"], r["gain_full_lo"], r["gain_full_hi"]),
            fmt_ci(r["gain_matched_nodemo"], r["gain_matched_nodemo_lo"], r["gain_matched_nodemo_hi"]),
            fmt_ci(r["gain_matched_wave"], r["gain_matched_wave_lo"], r["gain_matched_wave_hi"]),
        ])

    t3_rows = []
    for _, r in df_ap.iterrows():
        lbl = r["label"]
        cr = ap_c.loc[lbl]
        t3_rows.append([
            lbl,
            _fci(cr, "G_minus_S_full"),
            _fci(cr, "G_nodemo_minus_S_nodemo"),
            _fci(cr, "G_wave_minus_S_wave"),
            _fci(cr, "G_minus_G_nodemo"),
            _fci(cr, "G_nodemo_minus_G_wave"),
            _fci(cr, "matched_gain_shift_full_to_nodemo"),
            _fci(cr, "matched_gain_shift_full_to_wave"),
            f"{r['GS-asym-nodemo'] - r['GS-matched-nodemo']:+.5f}",
            f"{r['GS-asym-wave'] - r['GS-matched-wave']:+.5f}",
        ])

    report_path = get_path("results", "root") / "knowledge_step2" / "REPORT_matched_GS_ablation.md"
    lines = [
        "# MIMIC-IV-Ext-SHD v2 Matched Input-Ablation Report (G vs S)",
        "",
        "> **Exploratory Note**: All models and fusions (`T_fusion`, 5,322 patients) are evaluated on `val` (7,603 patients); the `test` split remains sealed.",
        "",
        "## Executive Summary (Macro 11)",
        "",
        f"- **Dropping `age/sex` (Full -> nodemo)**: `S` Macro AUPRC changes by `{_fci(mc_ap, 'S_minus_S_nodemo')}`, `G` changes by `{_fci(mc_ap, 'G_minus_G_nodemo')}` (AUROC: `{_fci(mc_au, 'S_minus_S_nodemo')}` vs `{_fci(mc_au, 'G_minus_G_nodemo')}`).",
        f"- **Dropping HR/PR/QRS/QTc (nodemo -> wave)**: `S` Macro AUPRC changes by `{_fci(mc_ap, 'S_nodemo_minus_S_wave')}`, `G` changes by `{_fci(mc_ap, 'G_nodemo_minus_G_wave')}`.",
        f"- **Matched standalone gap (`G - S`)**: Full `{_fci(mc_ap, 'G_minus_S_full')}` -> matched nodemo `{_fci(mc_ap, 'G_nodemo_minus_S_nodemo')}` -> waveform-only `{_fci(mc_ap, 'G_wave_minus_S_wave')}` (AUROC: `{_fci(mc_au, 'G_minus_S_full')}`, `{_fci(mc_au, 'G_nodemo_minus_S_nodemo')}`, `{_fci(mc_au, 'G_wave_minus_S_wave')}`).",
        f"- **Matched fusion gain over same-family ensemble (`G+S fusion - S x 2`)**: Full `{macro_ap['gain_full']:+.5f}` (`{_fci(mc_ap, 'GS_full_minus_S_x2')}`) -> matched nodemo `{_fci(mc_ap, 'GS_matched_nodemo_minus_S_nodemo_x2')}` -> waveform-only `{_fci(mc_ap, 'GS_matched_wave_minus_S_wave_x2')}`; shift Full->nodemo `{_fci(mc_ap, 'matched_gain_shift_full_to_nodemo')}`, Full->wave `{_fci(mc_ap, 'matched_gain_shift_full_to_wave')}`.",
        f"- **Asymmetric-input leakage check**: Asymmetric `G + S-wave` yielded `{macro_ap['gain_asym_wave']:+.5f}`, whereas matched waveform-only `G-wave + S-wave` yielded `{macro_ap['gain_matched_wave']:+.5f}` (`Asym - Matched` nodemo `{_fci(mc_ap, 'asym_minus_matched_nodemo')}`, wave `{_fci(mc_ap, 'asym_minus_matched_wave')}`).",
        "",
        "## Per-Label AUPRC and Matched Fusion Excess Gain (`val = 7,603`)",
        "",
        *md_table(
            ["Label", "Pos", *t1_cols, "Full: GS - Sx2 [95% CI]", "Matched nodemo: (G+S)_nodemo - S-nodemo x2 [95% CI]", "Matched wave: (G+S)_wave - S-wave x2 [95% CI]"],
            t1_rows,
        ),
        "",
        "## Per-Label AUROC and Matched Fusion Excess Gain (`val = 7,603`)",
        "",
        *md_table(
            ["Label", *t1_cols, "Full AUROC Gain [95% CI]", "Matched nodemo AUROC Gain [95% CI]", "Matched wave AUROC Gain [95% CI]"],
            t2_rows,
        ),
        "",
        "## Input Ablation Contrasts, Matched Gaps, and Leakage Decomposition (AUPRC)",
        "",
        *md_table(
            ["Label", "G - S (Full)", "G-nodemo - S-nodemo", "G-wave - S-wave", "G - G-nodemo", "G-nodemo - G-wave", "Gain Shift Full->nodemo", "Gain Shift Full->wave", "Asym-Matched (nodemo)", "Asym-Matched (wave)"],
            t3_rows,
        ),
        "",
        "## Methods and Parity Checks",
        "",
        "- `G-nodemo` and `G-wave` retain 4 ECG-interval features and 0 tabular features respectively under identical `ECGFounder-Frozen` training (`31,470,163` total / `804,899` trainable head parameters).",
        f"- Fusion calibration and `cal_grid (penalty=0.01)` are fit on `T_fusion` (5,322 patients, 28,606 ECGs) with equal patient weights; max replay probability diff across 18 archived fusions = `{max_repro:.3e}`.",
        f"- Detailed CSVs: [per_label_metrics_auprc.csv](file://{out_dir / 'per_label_metrics_auprc.csv'}), [per_label_metrics_auroc.csv](file://{out_dir / 'per_label_metrics_auroc.csv'}), and [matched_contrasts_and_leakage.csv](file://{out_dir / 'matched_contrasts_and_leakage.csv'}).",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    source_files = [
        manifest / name
        for name in (
            "expert_indices.npy", "fusion_indices.npy", "val_indices.npy",
            "train_labels.npy", "val_labels.npy", "train_row_map.csv",
            "val_row_map.csv", "train_tabular_raw.npy", "val_tabular_raw.npy", "normalization_stats.json",
        )
    ]
    write_json(
        out_dir / "analysis_manifest.json",
        {
            "status": "completed",
            "exploratory_val_only": True,
            "evaluation_split": "val",
            "fit_subset": "T_fusion",
            "test_used": False,
            "seeds": SEEDS,
            "distinct_seed_pairs": DGR_PAIRS,
            "bootstrap_replicates": N_BOOT,
            "bootstrap_seed": BOOT_SEED,
            "label_columns": dict(zip(SHORT_LABELS, LABEL_COLUMNS, strict=True)),
            "retained_tabular_columns": {**DGRNET_ABLATION_COLUMNS, **ECGFOUNDER_ABLATION_COLUMNS},
            "branches": [v["source"] for v in branches.values()],
            "reproduced_archived_fusions": reproduced,
            "manifest_hashes": {str(p): sha256(p) for p in source_files},
        },
    )
    print(f"Saved Track 4 matched report -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
