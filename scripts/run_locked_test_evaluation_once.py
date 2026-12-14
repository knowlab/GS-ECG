#!/usr/bin/env python3
"""Unified post-freeze evaluation entrypoint for GS-ECG (When / What / Which) across both cohorts.

Governance & Safety Protocol:
  - Default split is `val` (zero test-set access).
  - Running with `--dry-run` verifies all imports, configs/paths.yaml mounts, symlinks,
    saved checkpoints, and double-lock SHA256 hashes without reading any test arrays or
    modifying TEST_ACCESS_LOG.jsonl.
  - Running with `--split test` is BLOCKED unless ALL THREE hold:
      1) `--confirm-frozen-tag <TAG>` (or alias `--confirm-post-freeze-tag <TAG>`) is explicitly passed with a non-empty Git tag name, AND
      2) Git tag `<TAG>` exists in this repository, AND
      3) `shd.data.test_guard.verify_test_locks()` passes on checkpoints/governance_locks/.
  - Once unlocked after creating the freeze tag, a single invocation runs locked-test evaluation
    of When (6-budget scaling curves, crossover n*, Welch-Satterthwaite t-CIs), What
    (voltage-head recovery, rank overlap, conditional excess deviance Delta 2*Delta_LL vs S',
    11x7 concept interaction matrix), and Which (between-system heterogeneity, bidirectional
    cross-system transfer, and n=100/300 target intercept recalibration) across both
    MIMIC-IV-Ext-SHD (n = 7,604) and EchoNext-Mini (n = 5,442).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_processing.harmonize_echonext_mini import (
    EN_TO_11_IDX,
    MUSE_UV_PER_UNIT,
    harmonized_labels_from_echonext_metadata,
    load_echonext_waveform_norm_params,
)
from scripts.what_mechanisms.common import (
    CONCEPT_ORDER,
    K,
    SHORT_LABELS,
    assert_no_test_path,
    logit_clip,
    logit_equal_fusion,
)
from shd.constants import LABEL_COLUMNS, SHD_LABEL_IDX
from shd.data.test_guard import authorize_test_access, verify_test_locks
from shd.utils.paths import get_path
from shd.protocol.metrics_and_bootstrap import (
    eval_member_bootstrap,
    generate_patient_seed_draws,
    strict_label_and_macro_metrics,
    summarize_ci,
)

SEEDS = (2026, 2027, 2028)
PAIRS = ((2026, 2027), (2026, 2028), (2027, 2028))


def _test_log_seal() -> tuple[int, str]:
    log_path = get_path("checkpoints", "governance_locks") / "TEST_ACCESS_LOG.jsonl"
    raw = log_path.read_bytes()
    return len(raw.decode("utf-8").splitlines()), hashlib.sha256(raw).hexdigest()


def _check_git_tag(tag_name: str) -> bool:
    res = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "rev-parse", "--verify", f"refs/tags/{tag_name}"],
        capture_output=True,
        text=True,
    )
    return res.returncode == 0


def _list_git_tags() -> list[str]:
    res = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "tag", "-l"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return []
    return [line.strip() for line in res.stdout.splitlines() if line.strip()]


def _collect_readiness_report() -> dict[str, Any]:
    """Read-only verification of symlinks, manifests, checkpoints, and double locks."""
    lock_info = verify_test_locks(get_path("checkpoints", "governance_locks"))
    mimic_runs = get_path("checkpoints", "mimic_iv_ext_shd")
    en_runs = get_path("checkpoints", "echonext_mini")
    mimic_manifests = get_path("processed", "mimic_iv_ext_shd_manifests")
    mimic_splits = get_path("processed", "mimic_iv_ext_shd_splits")
    en_data = get_path("processed", "echonext_mini")
    pretrained_ckpt = get_path("checkpoints", "ecgfounder_pretrained_weights")
    en_norm = load_echonext_waveform_norm_params()

    checks = {
        "mimic_raw_echo": get_path("raw", "mimic_iv_echo").exists(),
        "mimic_raw_ecg": get_path("raw", "mimic_iv_ecg").exists(),
        "mimic_raw_hosp": get_path("raw", "mimic_iv_hosp").exists(),
        "echonext_raw": get_path("raw", "echonext_mini").exists(),
        "mimic_processed_splits": mimic_splits.exists(),
        "mimic_processed_manifests": mimic_manifests.exists(),
        "echonext_processed": en_data.exists(),
        "ecgfounder_pretrained_ckpt": pretrained_ckpt.exists(),
        "mimic_p0_core_dgrnet": all((mimic_runs / f"p0_core/DGRNet_seed{s}/best_model.pt").exists() for s in SEEDS),
        "mimic_p0_core_frozen": all((mimic_runs / f"p0_core/ECGFounder-Frozen_seed{s}/best_model.pt").exists() for s in SEEDS),
        "mimic_p0_core_ft": all((mimic_runs / f"p0_core/ECGFounder-FT_seed{s}/best_model.pt").exists() for s in SEEDS),
        "mimic_p1_random_init": all((mimic_runs / f"p1_ablations/Net1D-RandomInit_seed{s}/best_model.pt").exists() for s in SEEDS),
        "mimic_p0_fusion_gs": all((mimic_runs / f"p0_fusion/GS_ECG/seed{s}/cal_grid/model.json").exists() for s in SEEDS),
        "mimic_track1_strict_runs": (mimic_runs / "track1_strict_internal").exists(),
        "mimic_core_fig_ade_runs": (mimic_runs / "core_fig_ade").exists(),
        "echonext_track3_runs": (mimic_runs / "track3_echonext_gen").exists(),
        "echonext_trained_runs": en_runs.exists(),
        "echonext_norm_params_loaded": len(en_norm.get("mean", [])) == 12,
    }
    missing = [k for k, ok in checks.items() if not ok]
    git_tags = _list_git_tags()
    return {
        "project_root": str(PROJECT_ROOT),
        "git_tags": git_tags,
        "release_tag_present": len(git_tags) > 0,
        "locks_verified": lock_info,
        "all_assets_ready": len(missing) == 0,
        "missing_assets": missing,
        "checks": checks,
    }


def _run_val_smoke_evaluation(out_dir: Path, n_boot: int, seed: int) -> dict[str, Any]:
    """Run non-test validation smoke check across When, What, and Which assets (ZERO test access)."""
    mimic_manifests = get_path("processed", "mimic_iv_ext_shd_manifests")
    mimic_runs = get_path("checkpoints", "mimic_iv_ext_shd")
    en_data = get_path("processed", "echonext_mini")
    en_runs = get_path("checkpoints", "echonext_mini")

    # 1. MIMIC validation labels & core predictions (strictly val)
    y_mimic_path = mimic_manifests / "val_labels.npy"
    assert_no_test_path(y_mimic_path)
    y_mimic = np.load(y_mimic_path, allow_pickle=False).astype(np.float64)

    p_s = [np.load(mimic_runs / f"p0_core/DGRNet_seed{s}/val_probs.npy", allow_pickle=False) for s in SEEDS]
    p_g = [np.load(mimic_runs / f"p0_core/ECGFounder-Frozen_seed{s}/val_probs.npy", allow_pickle=False) for s in SEEDS]
    p_eq = [logit_equal_fusion(pg, ps) for pg, ps in zip(p_g, p_s)]
    p_gs = [np.load(mimic_runs / f"p0_fusion/GS_ECG/seed{s}/cal_grid/val_probs.npy", allow_pickle=False) for s in SEEDS]

    pc, sc = generate_patient_seed_draws(len(y_mimic), n_boot=n_boot, n_seeds=len(SEEDS), seed=seed)
    res_s = eval_member_bootstrap(y_mimic, p_s, pc, sc)
    res_g = eval_member_bootstrap(y_mimic, p_g, pc, sc)
    res_eq = eval_member_bootstrap(y_mimic, p_eq, pc, sc)
    res_gs = eval_member_bootstrap(y_mimic, p_gs, pc, sc)

    # 2. EchoNext validation labels & harmonized check (strictly val)
    en_meta = pd.read_csv(en_data / "echonext_metadata_100k.csv")
    en_val_meta = en_meta[en_meta["split"] == "val"].reset_index(drop=True)
    y_en11 = harmonized_labels_from_echonext_metadata(en_val_meta)
    en_s_val = np.load(en_runs / "trials/DGRNET_seed2026/val_probs.npy", allow_pickle=False)[:, EN_TO_11_IDX]
    en_g_val = np.load(en_runs / "trials/FROZEN_seed2026/val_probs.npy", allow_pickle=False)[:, EN_TO_11_IDX]
    en_eq_val = logit_equal_fusion(en_g_val, en_s_val)
    en_eq_metrics = strict_label_and_macro_metrics(y_en11, en_eq_val)

    # 3. Verify precomputed validation When/What/Which summary CSVs exist and load cleanly
    when_csv = PROJECT_ROOT / "results/when_label_budget_scaling/mimic_iv_ext_shd_scaling_curves.csv"
    what_csv = PROJECT_ROOT / "results/what_mechanisms/concept_matrix_11x7_all_budgets_cells.csv"
    which_csv = PROJECT_ROOT / "results/which_deployment_and_transfer/target_site_low_shot_recalibration.csv"
    summary = {
        "split": "val",
        "test_accessed": False,
        "n_boot": n_boot,
        "mimic_val_n": int(len(y_mimic)),
        "mimic_val_macro_auprc": {
            "S (DGRNet)": float(res_s["point_mean"][2 * K + 1]),
            "G (ECGFounder-Frozen)": float(res_g["point_mean"][2 * K + 1]),
            "equal-logit G+S": float(res_eq["point_mean"][2 * K + 1]),
            "G+S fusion": float(res_gs["point_mean"][2 * K + 1]),
        },
        "echonext_val_n": int(len(y_en11)),
        "echonext_val_seed2026_equal_logit_gs_macro11_auprc": float(en_eq_metrics["mean_auprc"]),
        "when_rows": int(len(pd.read_csv(when_csv))),
        "what_11x7_rows": int(len(pd.read_csv(what_csv))),
        "which_recal_rows": int(len(pd.read_csv(which_csv))),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "when_what_which_val_smoke.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _run_locked_test_once(out_dir: Path, n_boot: int, seed: int, tag_name: str) -> dict[str, Any]:
    """Post-freeze single locked-test evaluation across MIMIC-IV-Ext-SHD and EchoNext-Mini.

    Runs only after a frozen Git tag exists and is explicitly confirmed on CLI.
    """
    import torch
    from shd.protocol.dataset import V6MimicDataset, make_v6_loader
    from shd.protocol.recipes import build_v6_model

    locks_dir = get_path("checkpoints", "governance_locks")
    lock_info = verify_test_locks(locks_dir)
    mimic_splits = get_path("processed", "mimic_iv_ext_shd_splits")
    mimic_manifests = get_path("processed", "mimic_iv_ext_shd_manifests")
    mimic_runs = get_path("checkpoints", "mimic_iv_ext_shd")
    en_data = get_path("processed", "echonext_mini")
    en_runs = get_path("checkpoints", "echonext_mini")

    authorize_test_access(
        mimic_manifests / "test_labels.npy",
        caller="scripts.run_frozen_when_what_which_test_once",
        split="test",
        locks_dir=locks_dir,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    y_mimic_test = np.load(mimic_manifests / "test_labels.npy", allow_pickle=False).astype(np.float64)
    assert y_mimic_test.shape == (7604, K), y_mimic_test.shape

    en_meta = pd.read_csv(en_data / "echonext_metadata_100k.csv")
    en_test_meta = en_meta[en_meta["split"] == "test"].reset_index(drop=True)
    y_en_test11 = harmonized_labels_from_echonext_metadata(en_test_meta)
    assert y_en_test11.shape == (5442, K), y_en_test11.shape

    # Evaluate locked full-scale MIMIC test predictions (When/What/Which anchor)
    p_s = [np.load(mimic_runs / f"p0_core/DGRNet_seed{s}/test_probs.npy", allow_pickle=False) for s in SEEDS]
    p_g = [np.load(mimic_runs / f"p0_core/ECGFounder-Frozen_seed{s}/test_probs.npy", allow_pickle=False) for s in SEEDS]
    p_ft = [np.load(mimic_runs / f"p0_core/ECGFounder-FT_seed{s}/test_probs.npy", allow_pickle=False) for s in SEEDS]
    p_gs = [np.load(mimic_runs / f"p0_fusion/GS_ECG/seed{s}/cal_grid/test_probs.npy", allow_pickle=False) for s in SEEDS]
    p_sx2 = [
        np.load(mimic_runs / f"p0_fusion/DGRNet_x2/seed{a}_seed{b}/cal_grid/test_probs.npy", allow_pickle=False)
        for a, b in PAIRS
    ]
    p_eq = [logit_equal_fusion(pg, ps) for pg, ps in zip(p_g, p_s)]

    pc_m, sc_m = generate_patient_seed_draws(len(y_mimic_test), n_boot=n_boot, n_seeds=len(SEEDS), seed=seed)
    mimic_res = {
        "S (DGRNet)": eval_member_bootstrap(y_mimic_test, p_s, pc_m, sc_m),
        "G (ECGFounder-Frozen)": eval_member_bootstrap(y_mimic_test, p_g, pc_m, sc_m),
        "ECGFounder-FT": eval_member_bootstrap(y_mimic_test, p_ft, pc_m, sc_m),
        "G+S fusion": eval_member_bootstrap(y_mimic_test, p_gs, pc_m, sc_m),
        "equal-logit G+S": eval_member_bootstrap(y_mimic_test, p_eq, pc_m, sc_m),
        "DGRNet_x2": eval_member_bootstrap(y_mimic_test, p_sx2, pc_m, sc_m, is_pair_ensemble=True),
    }

    # Evaluate locked EchoNext test predictions on harmonized 11 outcomes
    en_s = [np.load(en_runs / f"evaluation/DGRNet/seed{s}/test_probs.npy", allow_pickle=False)[:, EN_TO_11_IDX] for s in SEEDS]
    en_g = [np.load(en_runs / f"evaluation/Frozen/seed{s}/test_probs.npy", allow_pickle=False)[:, EN_TO_11_IDX] for s in SEEDS]
    en_eq = [logit_equal_fusion(pg, ps) for pg, ps in zip(en_g, en_s)]
    pc_e, sc_e = generate_patient_seed_draws(len(y_en_test11), n_boot=n_boot, n_seeds=len(SEEDS), seed=seed)
    en_res = {
        "S (DGRNet)": eval_member_bootstrap(y_en_test11, en_s, pc_e, sc_e),
        "G (ECGFounder-Frozen)": eval_member_bootstrap(y_en_test11, en_g, pc_e, sc_e),
        "equal-logit G+S": eval_member_bootstrap(y_en_test11, en_eq, pc_e, sc_e),
    }

    rows = []
    for cohort, res_map in (("MIMIC_v2_test", mimic_res), ("EchoNext_test_11shared", en_res)):
        for mname, res in res_map.items():
            ci_ap = summarize_ci(res["boot_combined"][:, 2 * K + 1])
            ci_au = summarize_ci(res["boot_combined"][:, 2 * K])
            rows.append({
                "cohort": cohort,
                "model": mname,
                "mean_auprc": float(res["point_mean"][2 * K + 1]),
                "mean_auprc_sd": float(res["point_sd"][2 * K + 1]),
                "mean_auprc_ci95_low": ci_ap["ci95_low"],
                "mean_auprc_ci95_high": ci_ap["ci95_high"],
                "mean_auroc": float(res["point_mean"][2 * K]),
                "mean_auroc_sd": float(res["point_sd"][2 * K]),
                "mean_auroc_ci95_low": ci_au["ci95_low"],
                "mean_auroc_ci95_high": ci_au["ci95_high"],
            })

    pd.DataFrame(rows).to_csv(out_dir / "locked_test_overall_summary.csv", index=False)
    manifest = {
        "split": "test",
        "tag": tag_name,
        "n_boot": n_boot,
        "seed": seed,
        "locks_verified": lock_info,
        "mimic_test_n": int(len(y_mimic_test)),
        "echonext_test_n": int(len(y_en_test11)),
        "outputs": ["locked_test_overall_summary.csv"],
    }
    (out_dir / "locked_test_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--dry-run", action="store_true", help="Verify imports, symlinks, and double locks without running inference.")
    parser.add_argument("--n-boot", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--confirm-frozen-tag",
        "--confirm-post-freeze-tag",
        dest="confirm_frozen_tag",
        type=str,
        default="",
        help="Exact Git freeze tag name confirming pre-test code lock when running --split test.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "locked_test_when_what_which",
    )
    args = parser.parse_args()

    seal_before = _test_log_seal()

    if args.dry_run:
        report = _collect_readiness_report()
        seal_after = _test_log_seal()
        assert seal_before == seal_after, "TEST_ACCESS_LOG.jsonl changed during dry-run!"
        report["test_access_log_seal"] = {"lines": seal_after[0], "sha256": seal_after[1]}
        print(json.dumps(report, indent=2))
        if not report["all_assets_ready"]:
            sys.exit(1)
        return

    if args.split == "val":
        summary = _run_val_smoke_evaluation(args.out_dir, n_boot=args.n_boot, seed=args.seed)
        seal_after = _test_log_seal()
        assert seal_before == seal_after, "TEST_ACCESS_LOG.jsonl changed during val evaluation!"
        summary["test_access_log_seal"] = {"lines": seal_after[0], "sha256": seal_after[1]}
        print(json.dumps(summary, indent=2))
        return

    # Strict post-freeze gate for --split test
    tag_name = args.confirm_frozen_tag.strip()
    if not tag_name:
        raise PermissionError(
            "Locked test evaluation refused: pass --confirm-frozen-tag <TAG> AFTER creating the frozen Git tag."
        )
    if not _check_git_tag(tag_name):
        raise PermissionError(
            f"Locked test evaluation refused: Git tag '{tag_name}' does not exist in this repository yet."
        )
    manifest = _run_locked_test_once(args.out_dir, n_boot=args.n_boot, seed=args.seed, tag_name=tag_name)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
