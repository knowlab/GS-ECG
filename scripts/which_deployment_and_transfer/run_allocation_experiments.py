#!/usr/bin/env python3
"""Run Track 2 patient-budget label allocation experiments (S + cached G_echo)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shd.data.test_guard import verify_test_locks
from shd.utils.paths import get_path

PYTHON_BIN = sys.executable
BUDGET_DRAWS = {300: 5, 1000: 3}
NEW_STRATEGIES = (
    "random_1ecg",
    "random_upto3ecg",
    "g150_phenotype_stratified",
    "g_embed_kmeans_coverage",
    "oracle_shd_stratified",
    "oracle_rare_pos_enriched",
)


def _is_done(out_dir: Path) -> bool:
    comp = out_dir / "completed.json"
    if not comp.exists():
        return False
    try:
        return bool(json.loads(comp.read_text(encoding="utf-8")).get("passed"))
    except Exception:
        return False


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", type=str, default="1")
    args = ap.parse_args()

    locks_dir = get_path("checkpoints", "governance_locks")
    verify_test_locks(locks_dir)
    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    t2_dir = runs_dir / "track2_allocation"
    m_dir = t2_dir / "manifests"

    g_jobs, s_jobs = [], []
    for n, nd in BUDGET_DRAWS.items():
        for st in NEW_STRATEGIES:
            for d in range(nd):
                idx_f = m_dir / f"N{n}_{st}_draw{d}_indices.npy"
                base = t2_dir / f"N{n}_{st}_draw{d}"
                gd = base / "G_echo"
                g_jobs.append((
                    f"G_N{n}_{st}_d{d}",
                    [PYTHON_BIN, "-u", str(PROJECT_ROOT / "scripts/train_predictor_worker.py"),
                     "--model-type", "ECGFounder-Frozen", "--seed", str(2026 + d),
                     "--indices-file", str(idx_f), "--skip-fusion-export",
                     "--num-workers", "2", "--output-dir", str(gd)],
                    gd, gd / "train.log",
                ))
                sd = base / "S"
                s_jobs.append((
                    f"S_N{n}_{st}_d{d}",
                    [PYTHON_BIN, "-u", str(PROJECT_ROOT / "scripts/train_predictor_worker.py"),
                     "--model-type", "DGRNet", "--seed", str(2026 + d),
                     "--indices-file", str(idx_f), "--skip-fusion-export",
                     "--num-workers", "2", "--output-dir", str(sd)],
                    sd, sd / "train.log",
                ))

    for label, jobs in (("G_echo", g_jobs), ("S", s_jobs)):
        pending = [j for j in jobs if not _is_done(j[2])]
        print(f"[Track2 {label}] total={len(jobs)}, pending={len(pending)}, gpu={args.gpu}", flush=True)
        if not pending:
            continue
        t0 = time.monotonic()
        done_cnt = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = {pool.submit(_run_cmd, cmd, args.gpu, lp): jid for jid, cmd, _, lp in pending}
            for fut in as_completed(futs):
                jid = futs[fut]
                ok, log_s = fut.result()
                done_cnt += 1
                if not ok:
                    raise RuntimeError(f"Track2 job {jid} failed! See {log_s}")
                if done_cnt % 8 == 0 or done_cnt == len(pending):
                    print(f"[Track2 {label}] finished {done_cnt}/{len(pending)} ({jid}) in {time.monotonic() - t0:.1f}s", flush=True)

    verify_test_locks(locks_dir)
    print("Completed all Track 2 allocation training runs cleanly.", flush=True)


if __name__ == "__main__":
    main()
