#!/usr/bin/env python3
"""Step 3 (Task 6): Train strict zero-val-leakage models for n=10,000 (fold0 0.8n/0.2n) and full=30,161 (T_fusion early-stop).

Reuses unmodified scripts/train_predictor_worker.py with --export-heldout-val --skip-fusion-export.
Distributes jobs safely across available GPUs (at most 1 worker per GPU, min_free >= 14 GiB).
Never accesses test split; verifies TEST_ACCESS_LOG.jsonl SHA-256 before and after.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.what_mechanisms.common import (  # noqa: E402
    PYTHON_BIN,
    RUNS_ROOT,
    assert_test_seal,
    pick_available_gpus,
)
from scripts.when_label_budget_scaling.run_internal_earlystop_scaling import _write_strict_stats  # noqa: E402
from shd.utils.paths import get_path  # noqa: E402


def _is_done(out_dir: Path) -> bool:
    comp = out_dir / "completed.json"
    if not comp.exists():
        return False
    try:
        ok = bool(json.loads(comp.read_text(encoding="utf-8")).get("passed"))
    except Exception:
        return False
    return ok and (out_dir / "heldout_val_probs.npy").exists()


def _run_job_on_gpu(jid: str, cmd: list[str], gpu: str, log_path: Path) -> tuple[bool, float]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": gpu,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    t0 = time.monotonic()
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n=== [{jid}] GPU={gpu} CMD: {' '.join(cmd)} ===\n")
        lf.flush()
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    return proc.returncode == 0, time.monotonic() - t0


def _dispatch_queue(label: str, jobs: list[tuple[str, list[str], Path, Path]], gpus: list[str]) -> None:
    pending = [j for j in jobs if not _is_done(j[2])]
    print(f"[Step3 {label}] total={len(jobs)}, pending={len(pending)}, gpus={gpus}", flush=True)
    if not pending:
        return

    q: queue.Queue = queue.Queue()
    for item in pending:
        q.put(item)

    errors: list[str] = []
    lock = threading.Lock()
    done_cnt = [0]
    t0 = time.monotonic()

    def _worker(gpu: str) -> None:
        while True:
            try:
                jid, cmd, out_dir, log_p = q.get_nowait()
            except queue.Empty:
                return
            print(f"  [START] {jid} on GPU {gpu}", flush=True)
            ok, dt = _run_job_on_gpu(jid, cmd, gpu, log_p)
            with lock:
                done_cnt[0] += 1
                if not ok or not _is_done(out_dir):
                    errors.append(f"{jid} FAILED on GPU {gpu} ({dt:.1f}s) -> see {log_p}")
                    print(f"  [FAIL]  {jid} on GPU {gpu} in {dt:.1f}s", flush=True)
                else:
                    print(f"  [DONE]  {jid} on GPU {gpu} in {dt:.1f}s ({done_cnt[0]}/{len(pending)}, elapsed {time.monotonic()-t0:.1f}s)", flush=True)
            q.task_done()

    threads = [threading.Thread(target=_worker, args=(g,), daemon=False) for g in gpus]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    if errors:
        raise RuntimeError("Step3 encountered failures:\n" + "\n".join(errors))


def main() -> None:
    assert_test_seal()
    t0 = time.monotonic()

    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    m_dir = runs_dir / "manifests"
    t1_mdir = runs_dir / "track1_low_data" / "manifests"
    strict_root = RUNS_ROOT / "strict_runs"
    strict_root.mkdir(parents=True, exist_ok=True)

    raw_tr_tab = np.load(m_dir / "train_tabular_raw.npy").astype(np.float32)
    tr_labels = np.load(m_dir / "train_labels.npy").astype(np.float32)
    w_path = get_path("processed", "mimic_iv_ext_shd_splits") / "MIMIC_SHD_train_waveforms.npy"
    wave_mmap = np.load(w_path, mmap_mode="r")

    non_ft_jobs: list[tuple[str, list[str], Path, Path]] = []
    ft_jobs: list[tuple[str, list[str], Path, Path]] = []

    def _worker_cmd(mtype: str, sd: int, tr_f: Path, va_f: Path, st_f: Path, out_d: Path, extra: list[str] | None = None) -> list[str]:
        cmd = [
            PYTHON_BIN, "-u", str(PROJECT_ROOT / "scripts/train_predictor_worker.py"),
            "--model-type", mtype,
            "--seed", str(sd),
            "--indices-file", str(tr_f),
            "--val-indices-file", str(va_f),
            "--stats-path", str(st_f),
            "--export-heldout-val",
            "--skip-fusion-export",
            "--num-workers", "2",
            "--output-dir", str(out_d),
        ]
        if extra:
            cmd.extend(extra)
        return cmd

    # 1. Strict n = 10,000 (draw 0..2, fold0: 8,000 train / 2,000 internal early-stop)
    for d in range(3):
        tr_f = t1_mdir / f"n10000_draw{d}_fold0_train_indices.npy"
        va_f = t1_mdir / f"n10000_draw{d}_fold0_oof_indices.npy"
        f0_dir = strict_root / f"n10000_draw{d}" / "fold0"
        st_f = f0_dir / "strict_stats.json"
        _write_strict_stats(np.load(tr_f).astype(np.int64), raw_tr_tab, tr_labels, wave_mmap, st_f)

        for tag, mtype, sd in (
            ("S", "DGRNet", 2026 + d),
            ("S2", "DGRNet", 3026 + d),
            ("G_echo", "ECGFounder-Frozen", 2026 + d),
        ):
            od = f0_dir / tag
            non_ft_jobs.append((f"n10k_d{d}_{tag}", _worker_cmd(mtype, sd, tr_f, va_f, st_f, od), od, od / "train.log"))

        od_ft = f0_dir / "G_FT"
        ft_jobs.append((
            f"n10k_d{d}_G_FT",
            _worker_cmd("ECGFounder-FT", 2026 + d, tr_f, va_f, st_f, od_ft, ["--ecgfounder-lr", "1e-4", "--ema-decay", "0.995"]),
            od_ft,
            od_ft / "train.log",
        ))

    # 2. Strict full n = 30,161 (T_expert train / T_fusion early-stop -> zero val leakage!)
    exp_f = PROJECT_ROOT / "manifests_v2/expert_indices.npy"
    fus_f = PROJECT_ROOT / "manifests_v2/fusion_indices.npy"
    exp_st_f = m_dir / "normalization_stats.json"

    for d in range(3):
        f_dir = strict_root / f"n30161_draw{d}" / "tfusion_es"
        for tag, mtype, sd in (
            ("S", "DGRNet", 2026 + d),
            ("S2", "DGRNet", 3026 + d),
            ("G_echo", "ECGFounder-Frozen", 2026 + d),
        ):
            od = f_dir / tag
            non_ft_jobs.append((f"full_d{d}_{tag}", _worker_cmd(mtype, sd, exp_f, fus_f, exp_st_f, od), od, od / "train.log"))

        od_ft = f_dir / "G_FT"
        ft_jobs.append((
            f"full_d{d}_G_FT",
            _worker_cmd("ECGFounder-FT", 2026 + d, exp_f, fus_f, exp_st_f, od_ft, ["--ecgfounder-lr", "1e-4", "--ema-decay", "0.995"]),
            od_ft,
            od_ft / "train.log",
        ))

    gpus = pick_available_gpus(min_free_mib=14000, max_gpus=2)
    print(f"[Step3] Selected GPUs (max 1 worker/GPU): {gpus}", flush=True)

    _dispatch_queue("nonFT_10k_and_full", non_ft_jobs, gpus)
    assert_test_seal()

    # Re-query GPUs before heavy G_FT batch
    gpus_ft = pick_available_gpus(min_free_mib=14000, max_gpus=2)
    _dispatch_queue("G_FT_10k_and_full", ft_jobs, gpus_ft)
    assert_test_seal()
    print(f"[Step3] ALL STRICT 10k + FULL TRAINING COMPLETED in {time.monotonic()-t0:.1f}s & TEST SEAL VERIFIED.", flush=True)


if __name__ == "__main__":
    main()
