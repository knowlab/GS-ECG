#!/usr/bin/env python3
"""Module C: Strict n-internal normalization & internal 0.2n early-stopping audit (zero external val leakage)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shd.data.test_guard import authorize_test_access, verify_test_locks
from shd.utils.paths import get_path

PYTHON_BIN = sys.executable
BUDGET_DRAWS_FOLD0 = {100: 5, 300: 5, 1000: 3, 3000: 3}
BUDGET_DRAWS_CV5 = {100: 5, 300: 5, 1000: 3}


def _is_done(out_dir: Path) -> bool:
    comp = out_dir / "completed.json"
    if not comp.exists():
        return False
    try:
        ok = bool(json.loads(comp.read_text(encoding="utf-8")).get("passed"))
    except Exception:
        return False
    return ok and (out_dir / "oof_probs.npy").exists() and (out_dir / "heldout_val_probs.npy").exists()


def _write_strict_stats(
    tr_rows: np.ndarray,
    raw_tr_tab: np.ndarray,
    tr_labels: np.ndarray,
    wave_mmap: np.ndarray,
    out_json: Path,
) -> None:
    if out_json.exists():
        return
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tr_rows = np.sort(np.asarray(tr_rows, dtype=np.int64))

    tab_sub = raw_tr_tab[tr_rows]
    tab_med = np.nanmedian(tab_sub, axis=0)
    tab_med = np.where(np.isfinite(tab_med), tab_med, 0.0)
    tab_imp = np.where(np.isnan(tab_sub), tab_med, tab_sub)
    tab_mean = np.mean(tab_imp, axis=0)
    tab_std = np.std(tab_imp, axis=0)
    tab_std = np.where(tab_std > 1e-6, tab_std, 1.0)

    y_sub = tr_labels[tr_rows]
    pos = np.sum(y_sub > 0.5, axis=0)
    neg = len(y_sub) - pos
    pos_weight = [float(min(100.0, n / max(int(p), 1))) for p, n in zip(pos, neg)]

    if len(tr_rows) <= 4096:
        sample_rows = tr_rows
    else:
        rng = np.random.default_rng(2026)
        sample_rows = np.sort(rng.choice(tr_rows, size=4096, replace=False))

    wav_scale = 1000.0
    lead_sum = np.zeros(12, dtype=np.float64)
    lead_sq = np.zeros(12, dtype=np.float64)
    count_pts = 0
    for s in range(0, len(sample_rows), 256):
        sl = sample_rows[s : s + 256]
        w = np.asarray(wave_mmap[sl], dtype=np.float64) * wav_scale
        lead_sum += w.sum(axis=(0, 1, 2))
        lead_sq += np.square(w).sum(axis=(0, 1, 2))
        count_pts += int(w.shape[0] * w.shape[1] * w.shape[2])
    wav_mean = lead_sum / max(count_pts, 1)
    wav_var = np.maximum(lead_sq / max(count_pts, 1) - np.square(wav_mean), 1e-12)
    wav_std = np.sqrt(wav_var)

    payload = {
        "tabular_median": [float(x) for x in tab_med],
        "tabular_mean": [float(x) for x in tab_mean],
        "tabular_std": [float(x) for x in tab_std],
        "waveform_mean": [float(x) for x in wav_mean],
        "waveform_std": [float(x) for x in wav_std],
        "waveform_scale": wav_scale,
        "pos_weight": pos_weight,
        "computed_on": "strict_internal_fold_train",
        "train_ecgs": int(len(tr_rows)),
        "waveform_stats_samples": int(len(sample_rows)),
    }
    tmp = out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_json)


def _run_cmd(cmd: list[str], gpu: str, log_path: Path) -> tuple[bool, str]:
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
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n=== CMD: {' '.join(cmd)} ===\n")
        lf.flush()
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    return proc.returncode == 0, str(log_path)


def _run_batch(label: str, jobs: list[tuple[str, list[str], Path, Path]], gpu: str, max_workers: int) -> None:
    pending = [j for j in jobs if not _is_done(j[2])]
    print(f"[Track1-Strict {label}] total={len(jobs)}, pending={len(pending)}, max_workers={max_workers}, gpu={gpu}", flush=True)
    if not pending:
        return
    t0 = time.monotonic()
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_run_cmd, cmd, gpu, lp): jid for jid, cmd, _, lp in pending}
        for fut in as_completed(futs):
            jid = futs[fut]
            ok, log_s = fut.result()
            done_cnt += 1
            if not ok:
                raise RuntimeError(f"Track1-Strict job {jid} failed! Check {log_s}")
            if done_cnt % 8 == 0 or done_cnt == len(pending):
                print(f"[Track1-Strict {label}] finished {done_cnt}/{len(pending)} ({jid}) in {time.monotonic() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", type=str, default="2")
    args = ap.parse_args()

    locks_dir = get_path("checkpoints", "governance_locks")
    verify_test_locks(locks_dir)

    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    m_dir = runs_dir / "manifests"
    t1_mdir = runs_dir / "track1_low_data" / "manifests"
    s_root = runs_dir / "track1_strict_internal"
    s_root.mkdir(parents=True, exist_ok=True)

    raw_tr_tab = np.load(m_dir / "train_tabular_raw.npy").astype(np.float32)
    tr_labels = np.load(m_dir / "train_labels.npy").astype(np.float32)
    w_path = get_path("processed", "mimic_iv_ext_shd_splits") / "MIMIC_SHD_train_waveforms.npy"
    authorize_test_access(w_path, caller="scripts.when_label_budget_scaling.run_internal_earlystop_scaling", split="expert")
    wave_mmap = np.load(w_path, mmap_mode="r")

    non_ft_jobs, ft_jobs, cv5_jobs = [], [], []
    # Prepare strict normalization stats per (n, draw, fold)
    for n, nd in BUDGET_DRAWS_FOLD0.items():
        folds = range(5) if n in BUDGET_DRAWS_CV5 else (0,)
        for d in range(nd):
            for f in folds:
                tr_f = t1_mdir / f"n{n}_draw{d}_fold{f}_train_indices.npy"
                va_f = t1_mdir / f"n{n}_draw{d}_fold{f}_oof_indices.npy"
                tr_rows = np.load(tr_f).astype(np.int64)
                st_f = s_root / f"n{n}_draw{d}" / f"fold{f}" / "strict_stats.json"
                _write_strict_stats(tr_rows, raw_tr_tab, tr_labels, wave_mmap, st_f)

                base_cmd = lambda mtype, sd, out_d, _tr=tr_f, _va=va_f, _st=st_f: [
                    PYTHON_BIN, "-u", str(PROJECT_ROOT / "scripts/train_predictor_worker.py"),
                    "--model-type", mtype, "--seed", str(sd),
                    "--indices-file", str(_tr), "--val-indices-file", str(_va),
                    "--stats-path", str(_st), "--eval-indices-file", str(_va),
                    "--eval-name", "oof", "--export-heldout-val",
                    "--skip-fusion-export", "--num-workers", "2", "--output-dir", str(out_d),
                ]

                if f == 0:
                    f0_dir = s_root / f"n{n}_draw{d}" / "fold0"
                    for tag, mtype, sd in (("S", "DGRNet", 2026 + d), ("S2", "DGRNet", 3026 + d), ("G_echo", "ECGFounder-Frozen", 2026 + d)):
                        od = f0_dir / tag
                        non_ft_jobs.append((f"{tag}_f0_n{n}_d{d}", base_cmd(mtype, sd, od), od, od / "train.log"))
                    if n in (300, 1000):
                        od_t = f0_dir / "size_DGRNet-tiny"
                        non_ft_jobs.append((f"tiny_f0_n{n}_d{d}", base_cmd("DGRNet-tiny", 2026 + d, od_t), od_t, od_t / "train.log"))
                    od_ft = f0_dir / "G_FT"
                    ft_jobs.append((
                        f"G_FT_f0_n{n}_d{d}",
                        base_cmd("ECGFounder-FT", 2026 + d, od_ft) + ["--ecgfounder-lr", "1e-4", "--ema-decay", "0.995"],
                        od_ft, od_ft / "train.log",
                    ))
                else:
                    fk_dir = s_root / f"n{n}_draw{d}" / f"fold{f}"
                    for tag, mtype, sd in (("S", "DGRNet", 2026 + d), ("G_echo", "ECGFounder-Frozen", 2026 + d)):
                        od = fk_dir / tag
                        cv5_jobs.append((f"{tag}_f{f}_n{n}_d{d}", base_cmd(mtype, sd, od), od, od / "train.log"))

    _run_batch("fold0_nonFT", non_ft_jobs, args.gpu, max_workers=3)
    _run_batch("fold0_G_FT", ft_jobs, args.gpu, max_workers=2)
    _run_batch("folds1to4_cv5", cv5_jobs, args.gpu, max_workers=3)

    verify_test_locks(locks_dir)
    print("Completed all Track 1 Strict Internal Validation runs cleanly.", flush=True)


if __name__ == "__main__":
    main()
