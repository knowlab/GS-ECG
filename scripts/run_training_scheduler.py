#!/usr/bin/env python3
"""Unified multi-GPU concurrent scheduler for Stage 2 (P0 -> P1 -> P2)."""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shd.experiments.reviewer_multiseed import select_ft
from shd.utils.paths import get_path
from shd.protocol.recipes import EMA_VALUES, FT_RATES, RAND_RATES, ft_id, rand_id

SEEDS = (2026, 2027, 2028)
GPUS = (0, 1, 2, 3)
POLL_SECONDS = 30.0
SAFETY_MARGIN_GIB = 2.0
MIN_HOST_RAM_GIB = 16.0
MIN_DISK_FREE_GIB = 20.0
MAX_CPU_THREADS = 48
SLOWDOWN_THRESHOLD = 2.5
MAX_GPU_SLOT_LOAD = 1.0
RETRY_DELAY_SECONDS = 120.0
MAX_RETRIES = 3


def _now() -> str:
    return datetime.now(ZoneInfo("Europe/London")).isoformat()


def _mem_available_gib() -> float:
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return float(line.split()[1]) / (1024.0 * 1024.0)
    return -1.0


def _disk_free_gib(path: Path) -> float:
    st = os.statvfs(str(path))
    return (st.f_bavail * st.f_frsize) / (1024.0**3)


def _gpu_free_gib() -> dict[int, float]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    res: dict[int, float] = {}
    for line in out.strip().splitlines():
        idx, mib = [x.strip() for x in line.split(",")]
        res[int(idx)] = float(mib) / 1024.0
    return res


def _gpu_pid_used_gib() -> dict[int, float]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        text=True,
    )
    res: dict[int, float] = {}
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
            mib = float(parts[1])
        except ValueError:
            continue
        res[pid] = res.get(pid, 0.0) + mib / 1024.0
    return res


def _check_locks_before_stage2() -> None:
    locks_dir = get_path("checkpoints", "governance_locks")
    plan_lock = locks_dir / "ANALYSIS_PLAN_LOCK.json"
    model_lock = locks_dir / "MODEL_LOCK.json"
    if not plan_lock.exists():
        raise RuntimeError(f"Missing {plan_lock}; Stage 2 cannot start before analysis plan lock")
    if model_lock.exists():
        raise RuntimeError(f"Unexpected {model_lock} exists during Stage 2")


def _select_search_winner(search_root: Path, cond_ids: list[tuple[str, float, float]], out_prefix: str) -> dict[str, Any]:
    rows = []
    for ident, lr, ema in cond_ids:
        trial_dir = search_root / f"{ident}_seed2026"
        done = json.loads((trial_dir / "completed.json").read_text(encoding="utf-8"))
        summary = json.loads((trial_dir / "val_summary.json").read_text(encoding="utf-8"))
        rows.append(
            {
                "condition": ident,
                "passed": bool(done["passed"]),
                "backbone_lr": float(lr),
                "ema_decay": float(ema),
                "score": float(summary["balanced_score"]),
                "validation_ap": float(summary["mean_auprc"]),
                "validation_auroc": float(summary["mean_auroc"]),
                "checkpoint_sha256": done["checkpoint_sha256"],
                "best_epoch": int(done["best_epoch"]),
                "seed": 2026,
            }
        )
    expected_n = len(cond_ids)
    if len(rows) != expected_n or not all(r["passed"] for r in rows):
        raise ValueError(f"Expected {expected_n} passed candidates for {out_prefix}, got {len(rows)}")
    ranked = sorted(
        rows,
        key=lambda r: (-r["score"], -r["validation_ap"], r["backbone_lr"], r["ema_decay"]),
    )
    with (search_root / f"{out_prefix}_validation_ranking.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ranked[0].keys()))
        w.writeheader()
        w.writerows(ranked)
    sel = {
        "passed": True,
        "selected": ranked[0],
        "candidates": ranked,
        "selection_rule": "max val 0.5*(macro AP + macro AUROC); tie: higher AP, lower LR, EMA off",
        "locked_london": _now(),
        "test_used": False,
    }
    (search_root / f"{out_prefix}_selection.json").write_text(json.dumps(sel, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return sel


@dataclass
class Job:
    job_id: str
    tier: int  # 0=P0, 1=P1, 2=P2
    model_type: str
    budget_key: str
    seed: int
    output_dir: Path
    use_cpu: bool = False
    ecgfounder_lr: float = 1e-4
    ema_decay: float | None = None
    indices_file: Path | None = None
    cpu_threads: int = 4
    solo_epoch_seconds: float = 90.0
    attempts: int = 0
    eligible_at: float = 0.0
    status: str = "pending"  # pending, running, done, failed
    gpu: int | None = None
    proc: subprocess.Popen | None = field(default=None, repr=False)
    started_at: float = 0.0
    slot_weight: float = -1.0

    def __post_init__(self) -> None:
        if self.slot_weight < 0.0:
            if (
                not self.use_cpu
                and self.model_type in {"CRNN", "ECGFounder-FT", "Net1D-RandomInit"}
                and self.indices_file is None
            ):
                self.slot_weight = 1.0
            else:
                self.slot_weight = 0.5


class Scheduler:
    def __init__(self) -> None:
        self.runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
        self.sched_dir = self.runs_dir / "scheduler"
        self.sched_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.sched_dir / "scheduler_log.jsonl"
        self.budget_path = self.sched_dir / "memory_budget.json"
        self.budget_doc = json.loads(self.budget_path.read_text(encoding="utf-8"))
        self.budgets: dict[str, float] = {
            k: float(v["budget_gib"]) for k, v in self.budget_doc["models"].items()
        }
        bench = json.loads((self.sched_dir / "stage0_benchmark.json").read_text(encoding="utf-8"))
        self.solo_epochs: dict[str, float] = {}
        for k, v in bench["solo_epochs"].items():
            if isinstance(v, dict) and "epoch_seconds_est" in v:
                self.solo_epochs[k] = float(v["epoch_seconds_est"])
        for abl in ("ABL-dil", "ABL-norm", "ABL-rank"):
            self.solo_epochs[abl] = self.solo_epochs["DGRNet"]
        self.solo_epochs["Net1D-RandomInit"] = self.solo_epochs["ECGFounder-FT"]

        self.jobs: list[Job] = []
        self.last_gpu_launch_at: dict[int, float] = {g: 0.0 for g in GPUS}
        self.ft_selected: dict[str, Any] | None = None
        self.rand_selected: dict[str, Any] | None = None
        self.fusions_done = False
        self.p2_enqueued = False
        self.last_wait_log_at = 0.0
        self._build_initial_queues()

    def log(self, event: str, **kwargs: Any) -> None:
        rec = {"time_london": _now(), "event": event, **kwargs}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    def _add_job(self, job: Job) -> None:
        comp = job.output_dir / "completed.json"
        if comp.exists():
            try:
                if json.loads(comp.read_text(encoding="utf-8")).get("passed"):
                    job.status = "done"
            except Exception:
                pass
        self.jobs.append(job)

    def _build_initial_queues(self) -> None:
        m_dir = self.runs_dir / "manifests"
        # --- P0 ---
        for mt in ("DGRNet", "ECGFounder-Frozen"):
            for s in SEEDS:
                self._add_job(
                    Job(
                        job_id=f"P0_{mt}_seed{s}",
                        tier=0,
                        model_type=mt,
                        budget_key=mt,
                        seed=s,
                        output_dir=self.runs_dir / "p0_core" / f"{mt}_seed{s}",
                        cpu_threads=4,
                        solo_epoch_seconds=self.solo_epochs[mt],
                    )
                )
        for lr in FT_RATES:
            for ema in EMA_VALUES:
                ident = ft_id(lr, ema)
                self._add_job(
                    Job(
                        job_id=f"P0_FT_SEARCH_{ident}_seed2026",
                        tier=0,
                        model_type="ECGFounder-FT",
                        budget_key="ECGFounder-FT",
                        seed=2026,
                        ecgfounder_lr=lr,
                        ema_decay=ema,
                        output_dir=self.runs_dir / "p0_ft_search" / f"{ident}_seed2026",
                        cpu_threads=4,
                        solo_epoch_seconds=self.solo_epochs["ECGFounder-FT"],
                    )
                )
        for mt in ("CRNN", "CNN1D", "EchoNext-Mini", "Transformer"):
            for s in SEEDS:
                self._add_job(
                    Job(
                        job_id=f"P0_BASE_{mt}_seed{s}",
                        tier=0,
                        model_type=mt,
                        budget_key=mt,
                        seed=s,
                        output_dir=self.runs_dir / "p0_baselines" / f"{mt}_seed{s}",
                        cpu_threads=4,
                        solo_epoch_seconds=self.solo_epochs[mt],
                    )
                )
        for s in SEEDS:
            self._add_job(
                Job(
                    job_id=f"P0_BASE_TabularMLP_seed{s}",
                    tier=0,
                    model_type="TabularMLP",
                    budget_key="TabularMLP",
                    seed=s,
                    use_cpu=True,
                    output_dir=self.runs_dir / "p0_baselines" / f"TabularMLP_seed{s}",
                    cpu_threads=4,
                    solo_epoch_seconds=5.0,
                )
            )
            self._add_job(
                Job(
                    job_id=f"P0_BASE_Tabular-XGBoost_seed{s}",
                    tier=0,
                    model_type="Tabular-XGBoost",
                    budget_key="Tabular-XGBoost",
                    seed=s,
                    use_cpu=True,
                    output_dir=self.runs_dir / "p0_baselines" / f"Tabular-XGBoost_seed{s}",
                    cpu_threads=8,
                    solo_epoch_seconds=10.0,
                )
            )
            self._add_job(
                Job(
                    job_id=f"P0_BASE_Tabular-LR_seed{s}",
                    tier=0,
                    model_type="Tabular-LR",
                    budget_key="Tabular-LR",
                    seed=s,
                    use_cpu=True,
                    output_dir=self.runs_dir / "p0_baselines" / f"Tabular-LR_seed{s}",
                    cpu_threads=4,
                    solo_epoch_seconds=2.0,
                )
            )

        # --- P1 ---
        for lr in RAND_RATES:
            for ema in EMA_VALUES:
                ident = rand_id(lr, ema)
                self._add_job(
                    Job(
                        job_id=f"P1_RAND_SEARCH_{ident}_seed2026",
                        tier=1,
                        model_type="Net1D-RandomInit",
                        budget_key="Net1D-RandomInit",
                        seed=2026,
                        ecgfounder_lr=lr,
                        ema_decay=ema,
                        output_dir=self.runs_dir / "p1_random_init_search" / f"{ident}_seed2026",
                        cpu_threads=4,
                        solo_epoch_seconds=self.solo_epochs["Net1D-RandomInit"],
                    )
                )
        for mt in ("ABL-dil", "ABL-norm", "ABL-rank"):
            for s in SEEDS:
                self._add_job(
                    Job(
                        job_id=f"P1_{mt}_seed{s}",
                        tier=1,
                        model_type=mt,
                        budget_key=mt,
                        seed=s,
                        output_dir=self.runs_dir / "p1_ablations" / f"{mt}_seed{s}",
                        cpu_threads=4,
                        solo_epoch_seconds=self.solo_epochs[mt],
                    )
                )

    def _enqueue_p2(self, ft_lr: float, ft_ema: float) -> None:
        m_dir = self.runs_dir / "manifests"
        for pct in (25, 10, 5, 1):
            idx_file = m_dir / f"scaling_{pct}pct_indices.npy"
            for mt in ("ECGFounder-FT", "DGRNet", "ECGFounder-Frozen"):
                lr = ft_lr if mt == "ECGFounder-FT" else 1e-4
                ema = ft_ema if mt == "ECGFounder-FT" else None
                for s in SEEDS:
                    self._add_job(
                        Job(
                            job_id=f"P2_{pct}pct_{mt}_seed{s}",
                            tier=2,
                            model_type=mt,
                            budget_key=mt,
                            seed=s,
                            ecgfounder_lr=lr,
                            ema_decay=ema,
                            indices_file=idx_file,
                            output_dir=self.runs_dir / "p2_scaling" / f"{pct}pct_{mt}_seed{s}",
                            cpu_threads=4,
                            solo_epoch_seconds=self.solo_epochs[mt],
                        )
                    )

    def _is_oom(self, job: Job) -> bool:
        log_file = job.output_dir / "train.log"
        if not log_file.exists():
            return False
        txt = log_file.read_text(encoding="utf-8", errors="ignore").lower()
        return any(
            k in txt
            for k in (
                "outofmemoryerror",
                "cuda out of memory",
                "cudnn_status_alloc_failed",
                "cublas_status_alloc_failed",
            )
        )

    def _check_phase_progress(self) -> None:
        # 1) Check FT search completion -> promote + enqueue seed 2027/2028
        ft_search_jobs = [j for j in self.jobs if j.job_id.startswith("P0_FT_SEARCH_")]
        if self.ft_selected is None and all(j.status == "done" for j in ft_search_jobs):
            search_root = self.runs_dir / "p0_ft_search"
            conds = [(ft_id(lr, ema), lr, ema) for lr in FT_RATES for ema in EMA_VALUES]
            sel = _select_search_winner(search_root, conds, "ft")
            self.ft_selected = sel["selected"]
            win_id = self.ft_selected["condition"]
            win_lr = float(self.ft_selected["backbone_lr"])
            win_ema = float(self.ft_selected["ema_decay"])
            src = search_root / f"{win_id}_seed2026"
            dst2026 = self.runs_dir / "p0_core" / "ECGFounder-FT_seed2026"
            if not (dst2026 / "completed.json").exists():
                if dst2026.exists():
                    shutil.rmtree(dst2026)
                shutil.copytree(src, dst2026)
            for s in (2027, 2028):
                self._add_job(
                    Job(
                        job_id=f"P0_ECGFounder-FT_seed{s}",
                        tier=0,
                        model_type="ECGFounder-FT",
                        budget_key="ECGFounder-FT",
                        seed=s,
                        ecgfounder_lr=win_lr,
                        ema_decay=win_ema,
                        output_dir=self.runs_dir / "p0_core" / f"ECGFounder-FT_seed{s}",
                        cpu_threads=4,
                        solo_epoch_seconds=self.solo_epochs["ECGFounder-FT"],
                    )
                )
            self.log("ft_search_selected", winner=self.ft_selected)
            if not self.p2_enqueued:
                self._enqueue_p2(win_lr, win_ema)
                self.p2_enqueued = True
                self.log("tier_enqueued", tier="P2")

        # 2) Check DGRNet & Frozen completion -> fit fusions
        core_df = [
            j
            for j in self.jobs
            if j.model_type in {"DGRNet", "ECGFounder-Frozen"} and j.tier == 0
        ]
        if not self.fusions_done and core_df and all(j.status == "done" for j in core_df):
            self.log("fusion_fit_started")
            subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts/fit_v6_fusions.py")], check=True)
            self.fusions_done = True
            self.log("fusion_fit_completed")

        # 3) Check Net1D-RandomInit search completion -> promote + enqueue seed 2027/2028
        rand_search_jobs = [j for j in self.jobs if j.job_id.startswith("P1_RAND_SEARCH_")]
        if self.rand_selected is None and all(j.status == "done" for j in rand_search_jobs):
            search_root = self.runs_dir / "p1_random_init_search"
            conds = [(rand_id(lr, ema), lr, ema) for lr in RAND_RATES for ema in EMA_VALUES]
            sel = _select_search_winner(search_root, conds, "random_init")
            self.rand_selected = sel["selected"]
            win_id = self.rand_selected["condition"]
            win_lr = float(self.rand_selected["backbone_lr"])
            win_ema = float(self.rand_selected["ema_decay"])
            src = search_root / f"{win_id}_seed2026"
            dst2026 = self.runs_dir / "p1_ablations" / "Net1D-RandomInit_seed2026"
            if not (dst2026 / "completed.json").exists():
                if dst2026.exists():
                    shutil.rmtree(dst2026)
                shutil.copytree(src, dst2026)
            for s in (2027, 2028):
                self._add_job(
                    Job(
                        job_id=f"P1_Net1D-RandomInit_seed{s}",
                        tier=1,
                        model_type="Net1D-RandomInit",
                        budget_key="Net1D-RandomInit",
                        seed=s,
                        ecgfounder_lr=win_lr,
                        ema_decay=win_ema,
                        output_dir=self.runs_dir / "p1_ablations" / f"Net1D-RandomInit_seed{s}",
                        cpu_threads=4,
                        solo_epoch_seconds=self.solo_epochs["Net1D-RandomInit"],
                    )
                )
            self.log("random_init_search_selected", winner=self.rand_selected)

    def _active_cpu_threads(self) -> int:
        return sum(j.cpu_threads for j in self.jobs if j.status == "running")

    def _gpu_slowdown_paused(self, gpu: int) -> bool:
        for j in self.jobs:
            if j.status != "running" or j.gpu != gpu:
                continue
            prog = j.output_dir / "progress.json"
            if not prog.exists():
                continue
            try:
                data = json.loads(prog.read_text(encoding="utf-8"))
                ep_sec = data.get("epoch_seconds")
                if ep_sec is not None and float(ep_sec) >= SLOWDOWN_THRESHOLD * j.solo_epoch_seconds:
                    return True
            except Exception:
                continue
        return False

    def _launch(self, job: Job, *, gpu: int | None, free_gib: float | None = None) -> None:
        job.output_dir.mkdir(parents=True, exist_ok=True)
        job.attempts += 1
        job.status = "running"
        job.gpu = gpu
        job.started_at = time.monotonic()
        env = os.environ.copy()
        omp = 8 if job.model_type == "Tabular-XGBoost" else (4 if job.use_cpu else 2)
        env.update(
            {
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONUNBUFFERED": "1",
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "CUDA_VISIBLE_DEVICES": "" if gpu is None else str(gpu),
                "OMP_NUM_THREADS": str(omp),
                "OPENBLAS_NUM_THREADS": str(omp),
                "MKL_NUM_THREADS": str(omp),
            }
        )
        cmd = [
            sys.executable,
            "-u",
            str(PROJECT_ROOT / "scripts/train_predictor_worker.py"),
            "--model-type",
            job.model_type,
            "--seed",
            str(job.seed),
            "--output-dir",
            str(job.output_dir),
            "--ecgfounder-lr",
            str(job.ecgfounder_lr),
            "--num-workers",
            "0" if job.use_cpu else "2",
            "--xgb-n-jobs",
            "8",
        ]
        if job.ema_decay is not None:
            cmd += ["--ema-decay", str(job.ema_decay)]
        if job.indices_file is not None:
            cmd += ["--indices-file", str(job.indices_file)]
        if job.use_cpu:
            cmd.append("--cpu")
        log_f = (job.output_dir / "train.log").open("a", encoding="utf-8")
        log_f.write(f"\n=== START attempt={job.attempts} time={_now()} gpu={gpu} ===\n")
        log_f.flush()
        job.proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), env=env, stdout=log_f, stderr=subprocess.STDOUT)
        log_f.close()
        if gpu is not None:
            self.last_gpu_launch_at[gpu] = time.monotonic()
        self.log(
            "job_started",
            job_id=job.job_id,
            tier=job.tier,
            model_type=job.model_type,
            seed=job.seed,
            gpu=gpu,
            budget_gib=self.budgets[job.budget_key],
            gpu_memory_free_gib=None if free_gib is None else round(free_gib, 2),
            attempt=job.attempts,
            pid=job.proc.pid,
        )

    def _reap_finished(self) -> None:
        for j in self.jobs:
            if j.status != "running" or j.proc is None:
                continue
            rc = j.proc.poll()
            if rc is None:
                continue
            dur = round(time.monotonic() - j.started_at, 2)
            comp = j.output_dir / "completed.json"
            passed = False
            if rc == 0 and comp.exists():
                try:
                    passed = bool(json.loads(comp.read_text(encoding="utf-8")).get("passed"))
                except Exception:
                    passed = False
            if passed:
                j.status = "done"
                self.log("job_completed", job_id=j.job_id, gpu=j.gpu, duration_seconds=dur, attempt=j.attempts)
                j.gpu = None
                j.proc = None
                continue

            is_oom = self._is_oom(j)
            old_gpu = j.gpu
            j.gpu = None
            j.proc = None
            if is_oom:
                old_b = self.budgets[j.budget_key]
                new_b = round(old_b * 1.3, 2)
                self.budgets[j.budget_key] = new_b
                if j.budget_key in self.budget_doc["models"]:
                    self.budget_doc["models"][j.budget_key]["budget_gib"] = new_b
                self.budget_path.write_text(json.dumps(self.budget_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

            if j.attempts <= MAX_RETRIES:
                j.status = "pending"
                j.eligible_at = time.monotonic() + RETRY_DELAY_SECONDS
                self.log(
                    "job_failed_retry_scheduled",
                    job_id=j.job_id,
                    gpu=old_gpu,
                    rc=rc,
                    oom=is_oom,
                    attempt=j.attempts,
                    new_budget_gib=self.budgets[j.budget_key],
                    retry_in_seconds=RETRY_DELAY_SECONDS,
                )
            else:
                j.status = "failed"
                self.log("job_failed_permanent", job_id=j.job_id, gpu=old_gpu, rc=rc, oom=is_oom, attempts=j.attempts)
                raise RuntimeError(f"Job {j.job_id} failed permanently after {j.attempts} attempts (rc={rc}, oom={is_oom})")

    def run(self) -> None:
        _check_locks_before_stage2()
        t_start = time.monotonic()
        self.log("scheduler_started", initial_jobs=len(self.jobs), max_cpu_threads=MAX_CPU_THREADS)

        while True:
            self._reap_finished()
            self._check_phase_progress()

            running = [j for j in self.jobs if j.status == "running"]
            pending = [j for j in self.jobs if j.status == "pending"]
            if (
                not running
                and not pending
                and self.fusions_done
                and self.ft_selected is not None
                and self.rand_selected is not None
                and self.p2_enqueued
            ):
                break

            now_mono = time.monotonic()
            mem_avail = _mem_available_gib()
            disk_free = _disk_free_gib(self.runs_dir)
            launched_any = False

            if mem_avail >= MIN_HOST_RAM_GIB and disk_free >= MIN_DISK_FREE_GIB:
                # 1) Schedule CPU jobs across all tiers sorted by (tier, job_id)
                cpu_ready = sorted(
                    [j for j in pending if j.use_cpu and j.eligible_at <= now_mono],
                    key=lambda j: (j.tier, j.job_id),
                )
                for j in cpu_ready:
                    if self._active_cpu_threads() + j.cpu_threads <= MAX_CPU_THREADS:
                        self._launch(j, gpu=None, free_gib=None)
                        launched_any = True

                # 2) Schedule GPU jobs across all tiers with dependency-aware priority + VRAM reservation
                gpu_free = _gpu_free_gib()
                pid_used = _gpu_pid_used_gib()
                eff_free: dict[int, float] = {}
                gpu_load: dict[int, float] = {
                    g: sum(r.slot_weight for r in running if r.gpu == g) for g in GPUS
                }
                for g in GPUS:
                    reserve = sum(
                        max(0.0, self.budgets[r.budget_key] - pid_used.get(r.proc.pid, 0.0))
                        for r in running
                        if r.gpu == g and r.proc is not None
                    )
                    eff_free[g] = gpu_free.get(g, 0.0) - reserve

                gpu_ready = sorted(
                    [j for j in pending if not j.use_cpu and j.eligible_at <= now_mono],
                    key=lambda j: (j.tier, -self.budgets[j.budget_key], j.job_id),
                )
                for j in gpu_ready:
                    if self._active_cpu_threads() + j.cpu_threads > MAX_CPU_THREADS:
                        break
                    need = self.budgets[j.budget_key] + SAFETY_MARGIN_GIB
                    candidates = [
                        g for g in GPUS
                        if (now_mono - self.last_gpu_launch_at[g] >= 25.0)
                        and gpu_free.get(g, 0.0) >= need
                        and eff_free.get(g, 0.0) >= need
                        and (gpu_load[g] + j.slot_weight <= MAX_GPU_SLOT_LOAD + 1e-9)
                        and not self._gpu_slowdown_paused(g)
                    ]
                    if not candidates:
                        continue
                    best_gpu = max(candidates, key=lambda g: (-gpu_load[g], eff_free[g]))
                    self._launch(j, gpu=best_gpu, free_gib=gpu_free[best_gpu])
                    launched_any = True
                    gpu_free[best_gpu] -= self.budgets[j.budget_key]
                    eff_free[best_gpu] -= self.budgets[j.budget_key]
                    gpu_load[best_gpu] += j.slot_weight

                if not any(j.status == "running" for j in self.jobs) and pending and not launched_any:
                    if now_mono - self.last_wait_log_at >= 600.0:
                        self.last_wait_log_at = now_mono
                        self.log(
                            "waiting_for_vram",
                            done_jobs=sum(1 for j in self.jobs if j.status == "done"),
                            total_jobs=len(self.jobs),
                            pending_count=len(pending),
                            pending_jobs=[
                                {
                                    "job_id": j.job_id,
                                    "need_gib": round(self.budgets[j.budget_key] + SAFETY_MARGIN_GIB, 2),
                                }
                                for j in pending
                            ],
                            gpu_free_gib={g: round(gpu_free.get(g, 0.0), 2) for g in GPUS},
                        )
            else:
                self.log("host_guard_pause", mem_avail_gib=round(mem_avail, 2), disk_free_gib=round(disk_free, 2))

            time.sleep(POLL_SECONDS)

        elapsed_h = round((time.monotonic() - t_start) / 3600.0, 3)
        summary = {
            "completed_london": _now(),
            "elapsed_hours": elapsed_h,
            "total_jobs_done": sum(1 for j in self.jobs if j.status == "done"),
            "ft_selected": self.ft_selected,
            "rand_selected": self.rand_selected,
            "fusions_done": self.fusions_done,
            "p2_enqueued": self.p2_enqueued,
        }
        (self.sched_dir / "stage2_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        self.log("scheduler_finished", **summary)


def main() -> None:
    Scheduler().run()


if __name__ == "__main__":
    main()
