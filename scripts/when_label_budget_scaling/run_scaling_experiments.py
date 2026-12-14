#!/usr/bin/env python3
"""Run Track 1 GPU/cached experiments on a designated GPU without touching test."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shd.data.test_guard import verify_test_locks
from shd.utils.paths import get_path

PYTHON_BIN = sys.executable
BUDGET_DRAWS = {100: 5, 300: 5, 1000: 3, 3000: 3, 10000: 3}
S_SIZE_BUDGETS = {300: 5, 1000: 3}
EXTRA_SIZES = ("DGRNet-tiny", "DGRNet-small", "DGRNet-xlarge")


def _run_cmd(cmd: list[str], gpu: str, log_path: Path) -> tuple[bool, str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": gpu,
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n=== CMD: {' '.join(cmd)} ===\n")
        lf.flush()
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    return proc.returncode == 0, str(log_path)


def _is_done(out_dir: Path, need_oof: bool = False) -> bool:
    comp = out_dir / "completed.json"
    if not comp.exists():
        return False
    try:
        ok = bool(json.loads(comp.read_text(encoding="utf-8")).get("passed"))
    except Exception:
        return False
    if need_oof and not (out_dir / "oof_probs.npy").exists():
        return False
    return ok


def _run_batch(jobs: list[tuple[str, list[str], Path, Path, bool]], gpu: str, max_workers: int) -> None:
    pending = [j for j in jobs if not _is_done(j[2], need_oof=j[4])]
    print(f"[batch] total={len(jobs)}, pending={len(pending)}, max_workers={max_workers}, gpu={gpu}", flush=True)
    if not pending:
        return
    t0 = time.monotonic()
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_run_cmd, cmd, gpu, log_p): (jid, out_d) for jid, cmd, out_d, log_p, _ in pending}
        for fut in as_completed(futs):
            jid, out_d = futs[fut]
            ok, log_s = fut.result()
            done_cnt += 1
            if not ok:
                raise RuntimeError(f"Job {jid} failed! Check {log_s}")
            if done_cnt % 8 == 0 or done_cnt == len(pending):
                print(f"[batch] finished {done_cnt}/{len(pending)} ({jid}) in {time.monotonic() - t0:.1f}s", flush=True)


def run_parity_check(runs_dir: Path, gpu: str) -> None:
    t1_dir = runs_dir / "track1_low_data"
    idx_file = t1_dir / "manifests" / "n300_draw0_indices.npy"
    e2e_dir = t1_dir / "parity_e2e_n300_draw0"
    cac_dir = t1_dir / "parity_cached_n300_draw0"

    jobs = [
        (
            "parity_e2e",
            [
                PYTHON_BIN, "-u", str(PROJECT_ROOT / "scripts/train_predictor_worker.py"),
                "--model-type", "ECGFounder-Frozen", "--seed", "2026",
                "--indices-file", str(idx_file), "--skip-fusion-export",
                "--num-workers", "2", "--output-dir", str(e2e_dir),
            ],
            e2e_dir,
            e2e_dir / "train.log",
            False,
        ),
        (
            "parity_cached",
            [
                PYTHON_BIN, "-u", str(PROJECT_ROOT / "scripts/when_label_budget_scaling/train_cached_generalist_head.py"),
                "--seed", "2026", "--indices-file", str(idx_file), "--output-dir", str(cac_dir),
            ],
            cac_dir,
            cac_dir / "train.log",
            False,
        ),
    ]
    _run_batch(jobs, gpu, max_workers=2)
    d_e2e = json.loads((e2e_dir / "completed.json").read_text(encoding="utf-8"))
    d_cac = json.loads((cac_dir / "completed.json").read_text(encoding="utf-8"))
    dap = abs(d_e2e["best_validation_mean_auprc"] - d_cac["best_validation_mean_auprc"])
    dau = abs(d_e2e["best_validation_mean_auroc"] - d_cac["best_validation_mean_auroc"])
    print(f"[PARITY CHECK] e2e vs cached head on n300 draw0: |dAUPRC|={dap:.6f}, |dAUROC|={dau:.6f}", flush=True)
    if dap > 0.002 or dau > 0.002:
        raise RuntimeError(f"Cached head parity failed: |dAUPRC|={dap}, |dAUROC|={dau}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", type=str, default="1")
    ap.add_argument("--phase", choices=("all", "cache", "parity", "main", "oof", "sizes"), default="all")
    ap.add_argument("--budgets", type=int, nargs="*", default=None, help="Optional subset of n_patients budgets to run")
    args = ap.parse_args()
    sel_budgets = set(args.budgets) if args.budgets else set(BUDGET_DRAWS)

    locks_dir = get_path("checkpoints", "governance_locks")
    verify_test_locks(locks_dir)
    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    t1_dir = runs_dir / "track1_low_data"
    m_dir = t1_dir / "manifests"

    if args.phase in ("all", "cache"):
        cache_manifest = runs_dir / "shared_g_cache" / "cache_manifest.json"
        if not cache_manifest.exists():
            ok, log_s = _run_cmd(
                [PYTHON_BIN, "-u", str(PROJECT_ROOT / "scripts/lowdata/extract_expert_g_cache.py")],
                args.gpu,
                runs_dir / "shared_g_cache" / "extract.log",
            )
            if not ok:
                raise RuntimeError(f"Cache extraction failed: {log_s}")

    if args.phase in ("all", "parity"):
        run_parity_check(runs_dir, args.gpu)

    if args.phase in ("all", "main"):
        # 1) End-to-end ECGFounder-Frozen (G_echo), DGRNet (S, S2), ECGFounder-FT (G_FT)
        for n_group, mw in (([100, 300, 1000], 4), ([3000], 3), ([10000], 2)):
            active_n = [n for n in n_group if n in sel_budgets]
            if not active_n:
                continue
            jobs = []
            for n in active_n:
                for d in range(BUDGET_DRAWS[n]):
                    idx_f = m_dir / f"n{n}_draw{d}_indices.npy"
                    for tag, mtype, sd in (
                        ("G_echo", "ECGFounder-Frozen", 2026 + d),
                        ("S", "DGRNet", 2026 + d),
                        ("S2", "DGRNet", 3026 + d),
                        ("G_FT", "ECGFounder-FT", 2026 + d),
                    ):
                        out_d = t1_dir / f"n{n}_draw{d}" / tag
                        cmd = [
                            PYTHON_BIN, "-u", str(PROJECT_ROOT / "scripts/train_predictor_worker.py"),
                            "--model-type", mtype, "--seed", str(sd),
                            "--indices-file", str(idx_f), "--skip-fusion-export",
                            "--num-workers", "2", "--output-dir", str(out_d),
                        ]
                        if mtype == "ECGFounder-FT":
                            cmd += ["--ecgfounder-lr", "1e-4", "--ema-decay", "0.995"]
                        jobs.append((f"{tag}_n{n}_d{d}", cmd, out_d, out_d / "train.log", False))
            _run_batch(jobs, args.gpu, max_workers=mw)

    if args.phase in ("all", "oof"):
        # 1) Cached G_echo OOF (strictly inside n)
        g_oof_jobs = []
        for n, nd in BUDGET_DRAWS.items():
            if n not in sel_budgets:
                continue
            for d in range(nd):
                for f in range(5):
                    out_d = t1_dir / f"n{n}_draw{d}" / "oof_G_echo" / f"fold{f}"
                    tr_f = m_dir / f"n{n}_draw{d}_fold{f}_train_indices.npy"
                    ev_f = m_dir / f"n{n}_draw{d}_fold{f}_oof_indices.npy"
                    g_oof_jobs.append((
                        f"oof_G_n{n}_d{d}_f{f}",
                        [PYTHON_BIN, "-u", str(PROJECT_ROOT / "scripts/when_label_budget_scaling/train_cached_generalist_head.py"),
                         "--seed", str(2026 + d), "--indices-file", str(tr_f),
                         "--eval-indices-file", str(ev_f), "--eval-name", "oof",
                         "--skip-val-export", "--output-dir", str(out_d)],
                        out_d, out_d / "train.log", True,
                    ))
        _run_batch(g_oof_jobs, args.gpu, max_workers=4)

        # 2) Exact end-to-end OOF for S only (S2 uses i.i.d. symmetry of S calibration)
        for n_group, mw in (([100, 300, 1000], 4), ([3000], 3), ([10000], 2)):
            active_n = [n for n in n_group if n in sel_budgets]
            if not active_n:
                continue
            oof_jobs = []
            for n in active_n:
                for d in range(BUDGET_DRAWS[n]):
                    for f in range(5):
                        tr_f = m_dir / f"n{n}_draw{d}_fold{f}_train_indices.npy"
                        ev_f = m_dir / f"n{n}_draw{d}_fold{f}_oof_indices.npy"
                        out_d = t1_dir / f"n{n}_draw{d}" / "oof_S" / f"fold{f}"
                        oof_jobs.append((
                            f"oof_S_n{n}_d{d}_f{f}",
                            [PYTHON_BIN, "-u", str(PROJECT_ROOT / "scripts/train_predictor_worker.py"),
                             "--model-type", "DGRNet", "--seed", str(2026 + d),
                             "--indices-file", str(tr_f), "--eval-indices-file", str(ev_f),
                             "--eval-name", "oof", "--skip-fusion-export",
                             "--num-workers", "2", "--output-dir", str(out_d)],
                            out_d, out_d / "train.log", True,
                        ))
            _run_batch(oof_jobs, args.gpu, max_workers=mw)

    if args.phase in ("all", "sizes"):
        # 24 main S-size runs at n=300 (5 draws) and n=1000 (3 draws)
        sz_jobs = []
        for n, nd in S_SIZE_BUDGETS.items():
            if n not in sel_budgets:
                continue
            for d in range(nd):
                idx_f = m_dir / f"n{n}_draw{d}_indices.npy"
                for mtype in EXTRA_SIZES:
                    out_d = t1_dir / f"n{n}_draw{d}" / f"size_{mtype}"
                    sz_jobs.append((
                        f"{mtype}_n{n}_d{d}",
                        [PYTHON_BIN, "-u", str(PROJECT_ROOT / "scripts/train_predictor_worker.py"),
                         "--model-type", mtype, "--seed", str(2026 + d),
                         "--indices-file", str(idx_f), "--skip-fusion-export",
                         "--num-workers", "2", "--output-dir", str(out_d)],
                        out_d, out_d / "train.log", False,
                    ))
        _run_batch(sz_jobs, args.gpu, max_workers=4)

    verify_test_locks(locks_dir)
    print(f"Track 1 phase '{args.phase}' completed cleanly.", flush=True)


if __name__ == "__main__":
    main()
