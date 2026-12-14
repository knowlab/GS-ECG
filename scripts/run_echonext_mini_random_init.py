#!/usr/bin/env python3
"""3-seed Net1D-RandomInit experiment on EchoNext-Mini (safe co-location on shared GPUs).

Protocol parity with MIMIC-IV-Ext-SHD v2 (ANALYSIS_PLAN_LOCK.json Supplement A) and
EchoNext-Mini ECGFounder-FT (external/echonext_v5/trained_runs/selection/ft_selection.json):
  1) Preflight: verify patient-disjoint splits, random-init audit (31,471,704 params,
     load_pretrained=False), and bit-level reproduction (<= 2e-6) of archived EchoNext
     FT_lr1e-4_ema0995_seed2026 val_probs.npy.
  2) Search & 3-seed training (ZERO test access):
     - 6-candidate validation search on seed=2026:
       ecgfounder_lr in {1e-4, 3e-4, 1e-3} x ema_decay in {0.0, 0.995}
     - Select strictly on EchoNext val (n=4,626) via max 0.5*(mean_auprc + mean_auroc),
       tie-break (-score, -mean_auprc, backbone_lr, ema_decay).
     - Promote winning seed=2026 and train confirmation seeds 2027 & 2028 on T_expert.
     - Lock all 3 checkpoints by SHA-256 before any test evaluation.
  3) Locked single-pass evaluation & paired patient x seed bootstrap:
     - Verify lock SHA-256s and val reproduction (<= 2e-6, 0 optimizer steps).
     - Run single-pass inference on EchoNext official test (n=5,442).
     - Compute 1,000-draw (and 4,000-draw sensitivity) paired patient x seed bootstrap
       comparisons vs FT, DGRNet, Frozen, GS_ECG, DGRNet_x2, and Official across
       12 native EchoNext labels and 11 harmonized shared labels on both val and test.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from echonext_mini_baselines.constants import LABEL_COLUMNS as EN_LABELS  # noqa: E402
from echonext_mini_baselines.metrics import (  # noqa: E402
    compute_metrics as en_compute_metrics,
    metric_summary as en_metric_summary,
)
from shd.constants import LABEL_COLUMNS as MIMIC_LABELS  # noqa: E402
from shd.data.test_guard import verify_test_locks  # noqa: E402
from shd.experiments.echonext_abcd import BoundedNpy  # noqa: E402
from shd.experiments.echonext_calgrid_bce import bce_ranking_loss  # noqa: E402
from shd.models import ModelConfig  # noqa: E402
from shd.models.specialist_next import build_next_model  # noqa: E402
from shd.training.audit import parameter_count, state_digest  # noqa: E402
from shd.training.losses import extract_logits  # noqa: E402
from shd.training.trainer import TrainerConfig, _build_optimizer, _ratio_cosine_scheduler  # noqa: E402
from shd.utils.paths import get_path  # noqa: E402
from shd.protocol.metrics_and_bootstrap import (  # noqa: E402
    eval_member_bootstrap,
    generate_patient_seed_draws,
    paired_contrast,
    summarize_ci,
)
from shd.protocol.recipes import EMA_VALUES, RAND_RATES, rand_id  # noqa: E402

PYTHON_BIN = str(get_path("python_bin"))
SEEDS = (2026, 2027, 2028)
PAIRS = ((2026, 2027), (2026, 2028), (2027, 2028))
EN_TO_11_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11]
EN_10_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]
EN_SHORT_12 = ("LVEF", "LVWT", "AS", "AR", "MR", "TR", "PR", "RV", "EFF", "PASP", "TRV", "SHD")
SHARED_SHORT_11 = ("LVEF", "LVWT", "AS", "AR", "MR", "TR", "PR", "RV", "EFF", "TRV", "SHD")
EXPECTED_PARAMS = 31471704

RUNS_ROOT = get_path("checkpoints", "mimic_iv_ext_shd") / "echonext_random_init"
REPORTS_ROOT = get_path("results", "root") / "echonext_random_init"
EN_RUNS = get_path("checkpoints", "echonext_mini")
EN_DATA = get_path("processed", "echonext_mini")

PREFERRED_GPUS = (3, 2, 0, 1)
MIN_FREE_MIB_TRAIN = 5000
MIN_FREE_MIB_EVAL = 2500
GPU_STAGGER_SEC = 5.0
OOM_RETRY_DELAY_SEC = 60.0
MAX_OOM_RETRIES = 3


def _now_london() -> str:
    return datetime.now(ZoneInfo("Europe/London")).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _fingerprint(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(dict.fromkeys(k for r in rows for k in r))
    tmp = p.with_suffix(p.suffix + f".{os.getpid()}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, p)


def _save_torch_atomic(path: Path, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".{os.getpid()}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, p)


def _assert_no_test_path(path: Path | str) -> None:
    p = Path(path)
    if "test" in p.name.lower():
        raise PermissionError(f"STRICT DEV GUARD BLOCKED test file access: {p}")


def _snapshot_mimic_test_seal() -> tuple[int, str]:
    locks_dir = get_path("checkpoints", "governance_locks")
    verify_test_locks(locks_dir)
    log_path = locks_dir / "TEST_ACCESS_LOG.jsonl"
    raw = log_path.read_bytes()
    n_lines = len(raw.decode("utf-8").splitlines())
    sha = hashlib.sha256(raw).hexdigest()
    return n_lines, sha


def _assert_mimic_test_seal(expected: tuple[int, str]) -> None:
    cur = _snapshot_mimic_test_seal()
    if cur != expected:
        raise RuntimeError(
            f"MIMIC TEST_ACCESS_LOG.jsonl changed unexpectedly! expected={expected}, got={cur}"
        )


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def _ema_update(ema: torch.nn.Module, model: torch.nn.Module, decay: float, step: int) -> None:
    eff = min(decay, (1 + step) / (10 + step))
    for p, q in zip(ema.parameters(), model.parameters()):
        p.lerp_(q.detach(), 1.0 - eff)
    for p, q in zip(ema.buffers(), model.buffers()):
        p.copy_(q)


def _query_gpu_memory_mib() -> dict[int, tuple[float, float]]:
    """Return {gpu_idx: (free_mib, total_mib)} via nvidia-smi."""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    info: dict[int, tuple[float, float]] = {}
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3:
            info[int(parts[0])] = (float(parts[1]), float(parts[2]))
    return info


def _configure_worker_cuda_cap(min_free_mib: float = MIN_FREE_MIB_TRAIN) -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for GPU worker")
    torch.set_num_threads(2)
    free_b, total_b = torch.cuda.mem_get_info(0)
    free_mib = free_b / (1024.0**2)
    total_mib = total_b / (1024.0**2)
    if free_mib < min_free_mib:
        raise RuntimeError(
            f"Insufficient free VRAM on visible cuda:0: {free_mib:.1f} MiB < {min_free_mib:.1f} MiB"
        )
    frac = min(0.106, max(0.090, (free_mib - 600.0) / total_mib))
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    print(
        f"[GPU Safety] visible cuda:0 free={free_mib:.1f}/{total_mib:.1f} MiB | "
        f"per_process_memory_fraction={frac:.4f} (~{frac * total_mib:.0f} MiB cap)",
        flush=True,
    )
    return torch.device("cuda:0")


def _resample_2500_to_5000(wave: torch.Tensor, device: torch.device) -> torch.Tensor:
    x = wave.to(device, non_blocking=True)
    if x.shape[1:] != (1, 2500, 12):
        raise ValueError(f"Unexpected EchoNext waveform shape: {tuple(x.shape)}")
    x = F.interpolate(
        x.squeeze(1).transpose(1, 2).contiguous(),
        size=5000,
        mode="linear",
        align_corners=False,
    )
    return x.transpose(1, 2).unsqueeze(1).contiguous()


class EchoNextV6Subset(Dataset):
    """Exact replica of echonext_abcd.EchoSubset using canonical v6 external paths."""

    def __init__(self, split: str, *, allow_test: bool = False) -> None:
        if split not in {"expert", "fusion", "val", "test"}:
            raise ValueError(f"Unsupported split: {split!r}")
        if split == "test" and not allow_test:
            raise PermissionError("Test waveform access requires locked evaluation phase")
        self.split = split
        original = "train" if split in {"expert", "fusion"} else split

        wave_path = EN_DATA / f"EchoNext_{original}_waveforms.npy"
        idx_path = EN_RUNS / "manifests" / f"{split}_indices.npy"
        lbl_path = EN_RUNS / "manifests" / f"{original}_labels.npy"
        tab_path = EN_RUNS / "manifests" / f"{original}_tabular_raw.npy"
        stats_path = EN_RUNS / "manifests" / "normalization_stats.json"

        if not allow_test:
            for p in (wave_path, idx_path, lbl_path, tab_path, stats_path):
                _assert_no_test_path(p)

        self.waveforms = BoundedNpy(wave_path)
        self.rows = np.asarray(np.load(idx_path), dtype=np.int64)
        self.labels = np.asarray(np.load(lbl_path), dtype=np.float32)
        raw_tab = np.asarray(np.load(tab_path), dtype=np.float32)

        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        self.wav_mean = np.asarray(stats["waveform_mean"], dtype=np.float32)
        self.wav_std = np.asarray(stats["waveform_std"], dtype=np.float32)
        tab_med = np.asarray(stats["tabular_median"], dtype=np.float32)
        tab_mean = np.asarray(stats["tabular_mean"], dtype=np.float32)
        tab_std = np.asarray(stats["tabular_std"], dtype=np.float32)
        self.tabular = ((np.where(np.isfinite(raw_tab), raw_tab, tab_med) - tab_mean) / tab_std).astype(
            np.float32
        )

    def __len__(self) -> int:
        return int(len(self.rows))

    def __getitem__(self, index: int):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: list[int]):
        rows = self.rows[np.asarray(indices, dtype=np.int64)]
        waves = self.waveforms.take(rows)
        if not np.isfinite(waves).all():
            raise ValueError(f"Non-finite EchoNext waveform encountered in split={self.split}")
        waves = (waves - self.wav_mean) / self.wav_std
        return [
            (
                torch.tensor(int(r), dtype=torch.long),
                torch.from_numpy(waves[i]),
                torch.from_numpy(self.labels[r].copy()),
                torch.from_numpy(self.tabular[r].copy()),
            )
            for i, r in enumerate(rows)
        ]


def _make_loader(
    split: str,
    seed: int,
    *,
    split_offset: int = 0,
    batch_size: int = 128,
    allow_test: bool = False,
    num_workers: int = 1,
) -> DataLoader:
    ds = EchoNextV6Subset(split, allow_test=allow_test)
    gen = torch.Generator().manual_seed(seed + split_offset * 10000)
    kwargs: dict[str, Any] = {}
    if num_workers > 0:
        kwargs["prefetch_factor"] = 1
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=(split == "expert"),
        generator=gen,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
        drop_last=False,
        **kwargs,
    )


def _make_random_init_cfg(backbone_lr: float, ema_decay: float, seed: int) -> dict[str, Any]:
    tmpl_path = EN_RUNS / "configs" / "FT_lr1e-4_ema0995_seed2026.json"
    cfg = json.loads(tmpl_path.read_text(encoding="utf-8"))
    ident = rand_id(backbone_lr, ema_decay)
    cfg["condition"] = ident
    cfg["description"] = "Random-init Net1D matching EchoNext FT settings with independent LR/EMA search"
    cfg["group"] = "B_RAND"
    cfg["model"]["checkpoint"] = None
    cfg["model"]["load_pretrained"] = False
    cfg["model"]["freeze_backbone"] = False
    cfg["model"]["initialization_seed"] = int(seed)
    cfg["trainer"]["seed"] = int(seed)
    cfg["trainer"]["ecgfounder_lr"] = float(backbone_lr)
    cfg["trainer"]["evaluate_test"] = False
    cfg["ema_decay"] = float(ema_decay)
    return cfg


def _build_and_audit_model(cfg: dict[str, Any], *, expect_random_init: bool = True) -> torch.nn.Module:
    model = build_next_model(ModelConfig.from_dict(cfg["model"]))
    assert model.ecgfounder is not None, "Expected ECGFounder Net1D backbone"
    assert not model.ecgfounder.permanently_frozen, "Backbone must not be frozen"
    assert all(p.requires_grad for p in model.ecgfounder.parameters()), "All Net1D params must be trainable"
    n_total = parameter_count(model, False)
    n_train = parameter_count(model, True)
    assert n_total == EXPECTED_PARAMS, f"Unexpected total params: {n_total} != {EXPECTED_PARAMS}"
    assert n_train == EXPECTED_PARAMS, f"Unexpected trainable params: {n_train} != {EXPECTED_PARAMS}"
    report = getattr(model.ecgfounder, "pretrained_load_report", None)
    if expect_random_init:
        assert isinstance(report, dict) and report.get("mode") == "random_init", (
            f"Expected random_init load report, got: {report}"
        )
        assert report.get("checkpoint") is None, f"Unexpected checkpoint in random_init: {report}"
    return model


@torch.no_grad()
def _predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, np.ndarray]:
    model.eval()
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ("indices", "labels", "logits", "probs")}
    use_amp = device.type == "cuda"
    for ids, wave, labels, tab in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = extract_logits(model((_resample_2500_to_5000(wave, device), tab.to(device, non_blocking=True))))
        logits_f = logits.float()
        probs_f = logits_f.sigmoid()
        assert torch.isfinite(probs_f).all(), "Non-finite prediction encountered"
        parts["indices"].append(ids.numpy())
        parts["labels"].append(labels.numpy())
        parts["logits"].append(logits_f.cpu().numpy())
        parts["probs"].append(probs_f.cpu().numpy())
    res = {k: np.concatenate(v, axis=0) for k, v in parts.items()}
    order = np.argsort(res["indices"])
    assert len(np.unique(res["indices"])) == len(order), "Duplicate indices in prediction"
    return {k: v[order] for k, v in res.items()}


def _save_split_predictions(out_dir: Path, split: str, pred: dict[str, np.ndarray]) -> dict[str, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, v in pred.items():
        dtype = np.int64 if k == "indices" else np.float32
        np.save(out_dir / f"{split}_{k}.npy", np.asarray(v, dtype=dtype))
    metrics = en_metric_summary(en_compute_metrics(pred["labels"], pred["probs"], EN_LABELS), EN_LABELS)
    if not all(math.isfinite(x) for x in metrics.values()):
        raise ValueError(f"Non-finite metric in split={split}: {metrics}")
    _write_json(out_dir / f"{split}_summary.json", metrics)
    rows = [
        {
            "label": lbl,
            "n_positive": int((pred["labels"][:, j] > 0.5).sum()),
            "prevalence": float(np.mean(pred["labels"][:, j] > 0.5)),
            "auroc": float(metrics[f"{lbl}_auroc"]),
            "auprc": float(metrics[f"{lbl}_auprc"]),
        }
        for j, lbl in enumerate(EN_LABELS)
    ]
    _write_csv(out_dir / f"{split}_metrics.csv", rows)
    return metrics


def _rng_state(expert_loader: DataLoader) -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "expert_gen": expert_loader.generator.get_state(),
    }


def _restore_rng(state: dict[str, Any], expert_loader: DataLoader) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state.get("cuda"):
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])
    expert_loader.generator.set_state(state["expert_gen"].cpu())


def _gradient_audit_random_init(model: torch.nn.Module) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for name in ("ecgfounder", "ecg_proj", "global_proj", "tabular_proj", "head"):
        mod = getattr(model, name, None)
        if mod is not None:
            grads = [p.grad for p in mod.parameters() if p.grad is not None]
            norm = math.sqrt(sum(float(g.float().square().sum()) for g in grads))
            assert math.isfinite(norm), f"Non-finite gradient norm in {name}"
            res[name] = {"gradient_tensors": len(grads), "gradient_norm": norm}
    assert res["ecgfounder"]["gradient_norm"] > 0.0, "Net1D backbone received zero gradient"
    assert res["head"]["gradient_norm"] > 0.0, "Classifier head received zero gradient"
    return res


def run_worker(cfg_path: Path, out_dir: Path) -> None:
    """Train a single EchoNext Net1D-RandomInit trial on visible cuda:0."""
    seal = _snapshot_mimic_test_seal()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    comp_path = out_dir / "completed.json"
    if comp_path.exists():
        try:
            done = json.loads(comp_path.read_text(encoding="utf-8"))
            if done.get("passed"):
                print(f"[Worker] Already completed: {out_dir}", flush=True)
                return
        except Exception:
            pass

    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    seed = int(cfg["trainer"]["seed"])
    condition = str(cfg["condition"])
    sig = _fingerprint(cfg)

    t_total0 = time.monotonic()
    device = _configure_worker_cuda_cap(MIN_FREE_MIB_TRAIN)
    _seed_all(seed)

    model = _build_and_audit_model(cfg, expect_random_init=True).to(device)
    ema_decay = float(cfg.get("ema_decay") or 0.0)
    ema = copy.deepcopy(model).requires_grad_(False).eval() if ema_decay > 0.0 else None

    tc = TrainerConfig.from_dict(cfg["trainer"])
    optimizer = _build_optimizer(model, tc)
    scheduler = _ratio_cosine_scheduler(optimizer, tc)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    expert_loader = _make_loader("expert", seed, split_offset=0, batch_size=int(tc.batch_size), allow_test=False)
    val_loader = _make_loader("val", seed, split_offset=1, batch_size=int(tc.batch_size), allow_test=False)

    initial_founder = state_digest(model.ecgfounder.state_dict())
    last_path = out_dir / "last_model.pt"
    best_path = out_dir / "best_model.pt"

    history: list[dict[str, Any]] = []
    start_epoch = 1
    best_score = -math.inf
    best_epoch = 0
    bad_epochs = 0
    ema_steps = 0

    def _bundle(epoch_num: int, *, selected: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": (ema if (selected and ema is not None) else model).state_dict(),
            "epoch": epoch_num,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "config_fingerprint": sig,
            "initial_founder_state": initial_founder,
            "label_columns": list(EN_LABELS),
            "loss_config": cfg["loss_config"],
        }
        if not selected:
            payload.update(
                {
                    "ema": None if ema is None else ema.state_dict(),
                    "ema_steps": ema_steps,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "bad_epochs": bad_epochs,
                    "rng_state": _rng_state(expert_loader),
                    "history": history,
                }
            )
        return payload

    if last_path.exists():
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        assert saved["config_fingerprint"] == sig, f"Config fingerprint mismatch on resume: {out_dir}"
        model.load_state_dict(saved["model"], strict=True)
        if ema is not None and saved.get("ema") is not None:
            ema.load_state_dict(saved["ema"], strict=True)
        ema_steps = int(saved.get("ema_steps", 0))
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        start_epoch = int(saved["epoch"]) + 1
        best_score = float(saved["best_score"])
        best_epoch = int(saved["best_epoch"])
        bad_epochs = int(saved["bad_epochs"])
        history = list(saved["history"])
        initial_founder = str(saved["initial_founder_state"])
        _restore_rng(saved["rng_state"], expert_loader)
        del saved
        print(f"[Worker] Resuming {condition} seed={seed} from epoch {start_epoch} (best={best_score:.5f} @ ep {best_epoch})", flush=True)
    else:
        _write_json(out_dir / "resolved_config.json", cfg)
        _write_json(
            out_dir / "initialization_audit.json",
            {
                "group": cfg["group"],
                "condition": condition,
                "seed": seed,
                "train_rows": int(len(expert_loader.dataset)),
                "parameters": parameter_count(model, False),
                "trainable_parameters": parameter_count(model, True),
                "initial_founder_state": initial_founder,
                "pretrained_load_report": getattr(model.ecgfounder, "pretrained_load_report", None),
                "ema_decay": ema_decay,
                "optimizer_groups": [{k: v for k, v in g.items() if k != "params"} for g in optimizer.param_groups],
                "created_london": _now_london(),
            },
        )

    epoch = start_epoch - 1
    early_stopped = False
    if not (epoch >= int(tc.min_epochs) and bad_epochs >= int(tc.patience)):
        for epoch in range(start_epoch, int(tc.epochs) + 1):
            model.train()
            t0 = time.monotonic()
            total_loss = 0.0
            total_n = 0
            rates = {f"lr_{g['name']}": float(g["lr"]) for g in optimizer.param_groups}

            for batch_idx, (_, wave, labels, tab) in enumerate(expert_loader, 1):
                optimizer.zero_grad(set_to_none=True)
                x = _resample_2500_to_5000(wave, device)
                aux = tab.to(device, non_blocking=True)
                target = labels.to(device, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = extract_logits(model((x, aux)))
                loss = bce_ranking_loss(logits.float(), target, cfg["loss_config"])
                assert torch.isfinite(loss), f"Non-finite loss at epoch={epoch} batch={batch_idx}"
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if batch_idx == 1:
                    _write_json(
                        out_dir / "latest_gradient_audit.json",
                        {"epoch": epoch, "passed": True, **_gradient_audit_random_init(model)},
                    )
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tc.grad_clip_norm), error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                ema_steps += 1
                if ema is not None:
                    _ema_update(ema, model, ema_decay, ema_steps)

                bsz = int(len(wave))
                total_loss += float(loss.detach()) * bsz
                total_n += bsz
                if batch_idx == 1 or batch_idx % 120 == 0:
                    prog = {
                        "status": "training",
                        "condition": condition,
                        "seed": seed,
                        "epoch": epoch,
                        "batch": batch_idx,
                        "batches": len(expert_loader),
                        "train_loss": total_loss / max(total_n, 1),
                        "time_london": _now_london(),
                    }
                    _write_json(out_dir / "progress.json", prog)
                    print(json.dumps(prog, ensure_ascii=False), flush=True)

            train_sec = time.monotonic() - t0
            gc.collect()
            torch.cuda.empty_cache()

            eval_net = ema if ema is not None else model
            val_pred = _predict(eval_net, val_loader, device)
            val_metrics = en_metric_summary(en_compute_metrics(val_pred["labels"], val_pred["probs"], EN_LABELS), EN_LABELS)
            val_loss = float(
                bce_ranking_loss(
                    torch.from_numpy(val_pred["logits"]).to(device),
                    torch.from_numpy(val_pred["labels"]).to(device),
                    cfg["loss_config"],
                ).detach().cpu()
            )
            sel_score = float(val_metrics["balanced_score"])
            improved = sel_score > best_score
            if improved:
                best_score = sel_score
                best_epoch = epoch
                bad_epochs = 0
            else:
                bad_epochs += 1

            scheduler.step()
            rec = {
                "epoch": epoch,
                "train_loss": total_loss / max(total_n, 1),
                "val_loss": val_loss,
                "val_mean_auprc": float(val_metrics["mean_auprc"]),
                "val_mean_auroc": float(val_metrics["mean_auroc"]),
                "val_shd_auprc": float(val_metrics["shd_moderate_or_greater_flag_auprc"]),
                "val_shd_auroc": float(val_metrics["shd_moderate_or_greater_flag_auroc"]),
                "best_score": best_score,
                "best_epoch": best_epoch,
                "bad_epochs": bad_epochs,
                "selection_metric": "balanced_score",
                "selection_score": sel_score,
                "train_seconds": round(train_sec, 2),
                "epoch_seconds": round(time.monotonic() - t0, 2),
                **rates,
            }
            history.append(rec)
            if improved:
                _save_torch_atomic(best_path, _bundle(epoch, selected=True))
                _save_split_predictions(out_dir, "val", val_pred)
            _save_torch_atomic(last_path, _bundle(epoch, selected=False))
            _write_csv(out_dir / "history.csv", history)
            _write_json(out_dir / "progress.json", {"status": "epoch_completed", "time_london": _now_london(), **rec})
            print(json.dumps({"condition": condition, "seed": seed, **rec}, ensure_ascii=False), flush=True)

            if epoch >= int(tc.min_epochs) and bad_epochs >= int(tc.patience):
                early_stopped = True
                break
    else:
        early_stopped = True

    # Reload best checkpoint, verify exact val reproduction, and export fusion predictions
    assert best_path.exists(), f"Missing best_model.pt at {best_path}"
    gc.collect()
    torch.cuda.empty_cache()

    saved_best = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(saved_best["model"], strict=True)
    del saved_best
    model.requires_grad_(False).eval()

    final_state_hash = state_digest(model.state_dict())
    final_founder_hash = state_digest(model.ecgfounder.state_dict())
    assert final_founder_hash != initial_founder, "Net1D-RandomInit backbone weights did not change during training"

    val_reload = _predict(model, val_loader, device)
    saved_val_probs = np.load(out_dir / "val_probs.npy")
    repro_diff = float(np.max(np.abs(val_reload["probs"] - saved_val_probs)))
    assert repro_diff <= 2e-6, f"Validation reproduction diff exceeded 2e-6: {repro_diff}"
    val_summary = _save_split_predictions(out_dir, "val", val_reload)

    fusion_loader = _make_loader("fusion", seed, split_offset=2, batch_size=int(tc.batch_size), allow_test=False)
    fusion_pred = _predict(model, fusion_loader, device)
    _save_split_predictions(out_dir, "fusion", fusion_pred)

    assert state_digest(model.state_dict()) == final_state_hash, "Model mutated during inference"

    done = {
        "passed": True,
        "model_type": "Net1D-RandomInit",
        "group": cfg["group"],
        "condition": condition,
        "seed": seed,
        "train_rows": int(len(expert_loader.dataset)),
        "completed_epoch": int(epoch),
        "max_epochs": int(tc.epochs),
        "early_stopped": bool(early_stopped),
        "best_epoch": int(best_epoch),
        "best_validation_mean_auprc": float(val_summary["mean_auprc"]),
        "best_validation_mean_auroc": float(val_summary["mean_auroc"]),
        "best_validation_score": float(val_summary["balanced_score"]),
        "selection_metric": "balanced_score",
        "reproduction_max_diff": repro_diff,
        "parameters": EXPECTED_PARAMS,
        "checkpoint": str(best_path.resolve()),
        "checkpoint_sha256": _sha256_file(best_path),
        "model_state_sha256": final_state_hash,
        "backbone_state_sha256": final_founder_hash,
        "initial_founder_state": initial_founder,
        "ema_decay": ema_decay,
        "backbone_lr": float(cfg["trainer"]["ecgfounder_lr"]),
        "elapsed_seconds": round(time.monotonic() - t_total0, 2),
        "test_evaluated": False,
        "finished_london": _now_london(),
    }
    _write_json(comp_path, done)
    if last_path.exists():
        last_path.unlink()
    _assert_mimic_test_seal(seal)
    print(f"[Worker] COMPLETED {condition} seed={seed}: val_AP={done['best_validation_mean_auprc']:.5f}, "
          f"val_AUC={done['best_validation_mean_auroc']:.5f}, score={done['best_validation_score']:.5f} "
          f"(best_ep={best_epoch}, elapsed={done['elapsed_seconds']}s)", flush=True)


def run_preflight() -> None:
    """Verify data splits, random-init weights, and archived FT_lr1e-4_ema0995_seed2026 val parity."""
    seal = _snapshot_mimic_test_seal()
    print("[Preflight] Checking MIMIC test seal & EchoNext patient splits...", flush=True)
    train_map = pd.read_csv(EN_RUNS / "manifests/train_row_map.csv", dtype={"patient_key": str})
    val_map = pd.read_csv(EN_RUNS / "manifests/val_row_map.csv", dtype={"patient_key": str})
    ex_idx = np.load(EN_RUNS / "manifests/expert_indices.npy")
    fu_idx = np.load(EN_RUNS / "manifests/fusion_indices.npy")
    va_idx = np.load(EN_RUNS / "manifests/val_indices.npy")

    ep = set(train_map.iloc[ex_idx]["patient_key"])
    fp = set(train_map.iloc[fu_idx]["patient_key"])
    vp = set(val_map["patient_key"])
    assert not (ep & fp or ep & vp or fp & vp), "Patient overlap detected between expert/fusion/val!"
    assert (len(ex_idx), len(fu_idx), len(va_idx)) == (61431, 11044, 4626), (
        f"Unexpected split lengths: {(len(ex_idx), len(fu_idx), len(va_idx))}"
    )
    assert (len(ep), len(fp), len(vp)) == (22285, 3933, 4626), (
        f"Unexpected patient counts: {(len(ep), len(fp), len(vp))}"
    )
    print(f"[Preflight] Patient disjointness OK: rows=(61431, 11044, 4626), patients=(22285, 3933, 4626)", flush=True)

    # Check random-init differs from archived pretrained FT initial weights & across seeds
    _seed_all(2026)
    cfg_rand = _make_random_init_cfg(1e-3, 0.995, 2026)
    m_rand = _build_and_audit_model(cfg_rand, expect_random_init=True)
    h_rand = state_digest(m_rand.ecgfounder.state_dict())
    del m_rand

    _seed_all(2027)
    cfg_rand2 = _make_random_init_cfg(1e-3, 0.995, 2027)
    m_rand2 = _build_and_audit_model(cfg_rand2, expect_random_init=True)
    h_rand2 = state_digest(m_rand2.ecgfounder.state_dict())
    del m_rand2

    ft_audit = json.loads((EN_RUNS / "trials/FT_lr1e-4_ema0995_seed2026/initialization_audit.json").read_text(encoding="utf-8"))
    h_ft = str(ft_audit["initial_founder_state"])
    assert h_rand != h_ft, "RandomInit backbone state matched pretrained ECGFounder!"
    assert h_rand != h_rand2, "RandomInit seed2026 and seed2027 produced identical initial weights!"
    print(f"[Preflight] RandomInit audit OK: 31,471,704 trainable params, mode='random_init', "
          f"digest(rand2026)={h_rand[:12]} != digest(rand2027)={h_rand2[:12]} != digest(pretrained)={h_ft[:12]}", flush=True)

    # Check live GPU availability and reproduce archived FT_lr1e-4_ema0995_seed2026 val_probs.npy
    gpu_info = _query_gpu_memory_mib()
    print(f"[Preflight] Live GPU free/total MiB: {gpu_info}", flush=True)
    eligible = [g for g in PREFERRED_GPUS if g in gpu_info and gpu_info[g][0] >= MIN_FREE_MIB_TRAIN]
    assert eligible, f"No GPU meets MIN_FREE_MIB_TRAIN={MIN_FREE_MIB_TRAIN}: {gpu_info}"
    chosen_gpu = eligible[0]

    # Run parity evaluation in a clean subprocess on chosen_gpu with memory cap
    parity_code = f"""
import json, sys, torch, numpy as np
from pathlib import Path
sys.path.insert(0, {str(PROJECT_ROOT)!r})
from scripts.run_echonext_mini_random_init import (
    EN_RUNS, _configure_worker_cuda_cap, _build_and_audit_model, _make_loader, _predict, MIN_FREE_MIB_EVAL
)
device = _configure_worker_cuda_cap(MIN_FREE_MIB_EVAL)
cfg = json.loads((EN_RUNS / "configs/FT_lr1e-4_ema0995_seed2026.json").read_text())
cfg["model"]["checkpoint"] = None
cfg["model"]["load_pretrained"] = False
model = _build_and_audit_model(cfg, expect_random_init=True)
saved = torch.load(EN_RUNS / "trials/FT_lr1e-4_ema0995_seed2026/best_model.pt", map_location="cpu", weights_only=False)
model.load_state_dict(saved["model"], strict=True)
del saved
model = model.to(device).requires_grad_(False).eval()
loader = _make_loader("val", 2026, split_offset=1, batch_size=128, allow_test=False)
pred = _predict(model, loader, device)
arch = np.load(EN_RUNS / "trials/FT_lr1e-4_ema0995_seed2026/val_probs.npy")
max_diff = float(np.max(np.abs(pred["probs"] - arch)))
print(f"PREFLIGHT_VAL_PARITY max_diff={{max_diff:.3e}}")
assert max_diff <= 2e-6, f"Val parity failed: {{max_diff}}"
"""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(chosen_gpu)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    subprocess.check_call([PYTHON_BIN, "-c", parity_code], env=env)

    _assert_mimic_test_seal(seal)
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    _write_json(
        RUNS_ROOT / "preflight_verification.json",
        {
            "passed": True,
            "finished_london": _now_london(),
            "patients_disjoint": True,
            "rows": {"expert": 61431, "fusion": 11044, "val": 4626},
            "patients": {"expert": 22285, "fusion": 3933, "val": 4626},
            "random_init_params": EXPECTED_PARAMS,
            "random_init_digest_differs_from_pretrained": True,
            "ft_val_parity_passed_le_2e6": True,
            "gpu_info_mib": {str(k): {"free": v[0], "total": v[1]} for k, v in gpu_info.items()},
            "mimic_test_seal": {"lines": seal[0], "sha256": seal[1]},
        },
    )
    print(f"[Preflight] ALL CHECKS PASSED (MIMIC test seal intact: {seal[0]} lines).", flush=True)


@dataclass
class _JobSpec:
    job_id: str
    cfg_path: Path
    out_dir: Path
    attempts: int = 0
    eligible_at: float = 0.0
    status: str = "pending"  # pending, running, done, failed
    gpu: int | None = None
    proc: subprocess.Popen | None = None
    log_fp: Any = None


def _is_oom_log(log_path: Path) -> bool:
    if not log_path.exists():
        return False
    txt = log_path.read_text(encoding="utf-8", errors="ignore").lower()
    return any(
        k in txt
        for k in (
            "outofmemoryerror",
            "cuda out of memory",
            "cudnn_status_alloc_failed",
            "cublas_status_alloc_failed",
        )
    )


def _run_gpu_queue(jobs: list[_JobSpec], queue_name: str) -> None:
    """Dispatch training workers across shared GPUs (max 1 worker/GPU, free_mib >= 5000)."""
    for j in jobs:
        comp = j.out_dir / "completed.json"
        if comp.exists():
            try:
                if json.loads(comp.read_text(encoding="utf-8")).get("passed"):
                    j.status = "done"
            except Exception:
                pass

    last_launch_ts = 0.0
    script_path = str(Path(__file__).resolve())
    print(
        f"[Queue:{queue_name}] Total={len(jobs)}, already_done={sum(j.status == 'done' for j in jobs)}",
        flush=True,
    )

    while True:
        # 1) Poll running jobs
        for j in jobs:
            if j.status == "running" and j.proc is not None:
                rc = j.proc.poll()
                if rc is not None:
                    if j.log_fp is not None:
                        j.log_fp.close()
                        j.log_fp = None
                    comp = j.out_dir / "completed.json"
                    ok = rc == 0 and comp.exists() and json.loads(comp.read_text(encoding="utf-8")).get("passed")
                    gpu_used = j.gpu
                    j.proc = None
                    j.gpu = None
                    if ok:
                        j.status = "done"
                        print(f"[Queue:{queue_name}] DONE {j.job_id} (GPU {gpu_used})", flush=True)
                    else:
                        if _is_oom_log(j.out_dir / "train.log") and j.attempts < MAX_OOM_RETRIES:
                            j.status = "pending"
                            j.eligible_at = time.monotonic() + OOM_RETRY_DELAY_SEC
                            print(
                                f"[Queue:{queue_name}] Transient CUDA OOM on {j.job_id} (GPU {gpu_used}, "
                                f"attempt {j.attempts}/{MAX_OOM_RETRIES}); retrying after {OOM_RETRY_DELAY_SEC}s",
                                flush=True,
                            )
                        else:
                            j.status = "failed"
                            tail = ""
                            lp = j.out_dir / "train.log"
                            if lp.exists():
                                tail = "\n".join(lp.read_text(encoding="utf-8", errors="ignore").splitlines()[-25:])
                            raise RuntimeError(
                                f"[Queue:{queue_name}] Job {j.job_id} FAILED (rc={rc}, gpu={gpu_used}).\n"
                                f"Log tail ({lp}):\n{tail}"
                            )

        if all(j.status == "done" for j in jobs):
            print(f"[Queue:{queue_name}] All {len(jobs)} jobs completed successfully.", flush=True)
            return

        # 2) Launch pending jobs onto idle GPUs with >= MIN_FREE_MIB_TRAIN
        busy_gpus = {j.gpu for j in jobs if j.status == "running" and j.gpu is not None}
        now_t = time.monotonic()
        pending = [j for j in jobs if j.status == "pending" and now_t >= j.eligible_at]
        if pending:
            gpu_info = _query_gpu_memory_mib()
            free_gpus = [
                g
                for g in PREFERRED_GPUS
                if g not in busy_gpus and g in gpu_info and gpu_info[g][0] >= MIN_FREE_MIB_TRAIN
            ]
            # Sort eligible GPUs by descending free MiB
            free_gpus.sort(key=lambda g: -gpu_info[g][0])
            for g in free_gpus:
                if not pending:
                    break
                wait_s = GPU_STAGGER_SEC - (time.monotonic() - last_launch_ts)
                if wait_s > 0:
                    time.sleep(wait_s)
                # Re-check free VRAM right before launching
                g_free = _query_gpu_memory_mib().get(g, (0.0, 0.0))[0]
                if g_free < MIN_FREE_MIB_TRAIN:
                    continue
                j = pending.pop(0)
                j.out_dir.mkdir(parents=True, exist_ok=True)
                log_fp = (j.out_dir / "train.log").open("a", encoding="utf-8")
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(g)
                env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
                env["OMP_NUM_THREADS"] = "2"
                env["MKL_NUM_THREADS"] = "2"
                env["OPENBLAS_NUM_THREADS"] = "2"
                cmd = [
                    PYTHON_BIN,
                    script_path,
                    "--phase",
                    "worker",
                    "--config",
                    str(j.cfg_path),
                    "--out-dir",
                    str(j.out_dir),
                ]
                j.proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT, env=env)
                j.log_fp = log_fp
                j.gpu = g
                j.status = "running"
                j.attempts += 1
                last_launch_ts = time.monotonic()
                print(
                    f"[Queue:{queue_name}] LAUNCH {j.job_id} on GPU {g} (free={g_free:.0f} MiB, pid={j.proc.pid})",
                    flush=True,
                )

        time.sleep(10.0)


def run_search_and_train() -> None:
    """Run 6-point seed=2026 search, select winner on val, train seeds 2027 & 2028, and lock."""
    seal = _snapshot_mimic_test_seal()
    cfg_dir = RUNS_ROOT / "configs"
    search_dir = RUNS_ROOT / "search"
    sel_dir = RUNS_ROOT / "selection"
    seeds_dir = RUNS_ROOT / "selected_3seeds"
    for d in (cfg_dir, search_dir, sel_dir, seeds_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1) Build 6 search configs on seed=2026 (EMA=0.995 first, then EMA=0.0; descending LR)
    grid_specs: list[tuple[str, float, float]] = []
    for ema in (0.995, 0.0):
        for lr in (1e-3, 3e-4, 1e-4):
            assert lr in RAND_RATES and ema in EMA_VALUES
            grid_specs.append((rand_id(lr, ema), lr, ema))

    search_jobs: list[_JobSpec] = []
    for ident, lr, ema in grid_specs:
        cfg = _make_random_init_cfg(lr, ema, 2026)
        cpath = cfg_dir / f"{ident}_seed2026.json"
        _write_json(cpath, cfg)
        search_jobs.append(_JobSpec(job_id=f"SEARCH_{ident}_seed2026", cfg_path=cpath, out_dir=search_dir / f"{ident}_seed2026"))

    _run_gpu_queue(search_jobs, "search_6grid")

    # 2) Rank all 6 candidates strictly on EchoNext val (same rule as FT & MIMIC RandomInit)
    cand_rows: list[dict[str, Any]] = []
    for ident, lr, ema in grid_specs:
        tdir = search_dir / f"{ident}_seed2026"
        done = json.loads((tdir / "completed.json").read_text(encoding="utf-8"))
        vs = json.loads((tdir / "val_summary.json").read_text(encoding="utf-8"))
        assert done["passed"] and done["seed"] == 2026
        cand_rows.append(
            {
                "condition": ident,
                "passed": True,
                "backbone_lr": float(lr),
                "ema_decay": float(ema),
                "score": float(vs["balanced_score"]),
                "validation_ap": float(vs["mean_auprc"]),
                "validation_auroc": float(vs["mean_auroc"]),
                "validation_shd_ap": float(vs["shd_moderate_or_greater_flag_auprc"]),
                "validation_shd_auroc": float(vs["shd_moderate_or_greater_flag_auroc"]),
                "best_epoch": int(done["best_epoch"]),
                "checkpoint_sha256": str(done["checkpoint_sha256"]),
                "seed": 2026,
            }
        )

    ranked = sorted(
        cand_rows,
        key=lambda r: (-r["score"], -r["validation_ap"], r["backbone_lr"], r["ema_decay"]),
    )
    winner = ranked[0]
    _write_csv(sel_dir / "random_init_validation_ranking.csv", ranked)
    sel_doc = {
        "passed": True,
        "selected": winner,
        "candidates": ranked,
        "selection_rule": "max val 0.5*(macro AP + macro AUROC); tie: higher AP, lower LR, EMA off",
        "locked_london": _now_london(),
        "test_used": False,
    }
    _write_json(sel_dir / "random_init_selection.json", sel_doc)
    print(
        f"[Selection] Winner: {winner['condition']} | val_AP={winner['validation_ap']:.5f}, "
        f"val_AUC={winner['validation_auroc']:.5f}, score={winner['score']:.5f}",
        flush=True,
    )

    # 3) Promote winning seed=2026 artifacts to selected_3seeds/Net1D-RandomInit_seed2026
    win_src = search_dir / f"{winner['condition']}_seed2026"
    win_dst = seeds_dir / "Net1D-RandomInit_seed2026"
    win_dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(win_src.iterdir()):
        if p.is_file() and p.name != "last_model.pt":
            dst_p = win_dst / p.name
            if not dst_p.exists() or _sha256_file(dst_p) != _sha256_file(p):
                shutil.copy2(p, dst_p)
    assert _sha256_file(win_dst / "best_model.pt") == winner["checkpoint_sha256"]

    # 4) Train confirmation seeds 2027 & 2028 with the locked winning (lr, ema)
    confirm_jobs: list[_JobSpec] = []
    for seed in (2027, 2028):
        cfg = _make_random_init_cfg(winner["backbone_lr"], winner["ema_decay"], seed)
        cpath = cfg_dir / f"Net1D-RandomInit_seed{seed}.json"
        _write_json(cpath, cfg)
        confirm_jobs.append(
            _JobSpec(job_id=f"CONFIRM_Net1D-RandomInit_seed{seed}", cfg_path=cpath, out_dir=seeds_dir / f"Net1D-RandomInit_seed{seed}")
        )
    # Also save a copy of seed=2026 config under the unified name
    shutil.copy2(cfg_dir / f"{winner['condition']}_seed2026.json", cfg_dir / "Net1D-RandomInit_seed2026.json")

    _run_gpu_queue(confirm_jobs, "confirm_seeds_2027_2028")

    # 5) Create SHA-256 model lock before any EchoNext test access
    locked_models = []
    for seed in SEEDS:
        tdir = seeds_dir / f"Net1D-RandomInit_seed{seed}"
        done = json.loads((tdir / "completed.json").read_text(encoding="utf-8"))
        ckpt = tdir / "best_model.pt"
        actual_sha = _sha256_file(ckpt)
        assert done["passed"] and actual_sha == done["checkpoint_sha256"], f"SHA mismatch for seed={seed}"
        locked_models.append(
            {
                "seed": seed,
                "condition": done["condition"],
                "folder": str(tdir.resolve()),
                "config": str((cfg_dir / f"Net1D-RandomInit_seed{seed}.json").resolve()),
                "config_sha256": _sha256_file(cfg_dir / f"Net1D-RandomInit_seed{seed}.json"),
                "checkpoint": str(ckpt.resolve()),
                "checkpoint_sha256": actual_sha,
                "val_probs_sha256": _sha256_file(tdir / "val_probs.npy"),
                "best_epoch": int(done["best_epoch"]),
                "val_mean_auprc": float(done["best_validation_mean_auprc"]),
                "val_mean_auroc": float(done["best_validation_mean_auroc"]),
                "val_balanced_score": float(done["best_validation_score"]),
            }
        )

    lock_doc = {
        "locked": True,
        "locked_london": _now_london(),
        "test_used_for_selection": False,
        "selection_file": str((sel_dir / "random_init_selection.json").resolve()),
        "selection_sha256": _sha256_file(sel_dir / "random_init_selection.json"),
        "selected_condition": winner["condition"],
        "backbone_lr": float(winner["backbone_lr"]),
        "ema_decay": float(winner["ema_decay"]),
        "models": locked_models,
    }
    _write_json(sel_dir / "model_lock_echonext_random_init.json", lock_doc)
    _assert_mimic_test_seal(seal)
    print(f"[Lock] Locked 3 EchoNext Net1D-RandomInit seeds cleanly at {sel_dir / 'model_lock_echonext_random_init.json'}", flush=True)


def _holm_adjust(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    finite = np.isfinite(p)
    if not np.any(finite):
        return out
    pf = p[finite]
    m = len(pf)
    order = np.argsort(pf)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, pf[idx] * (m - rank)))
        adj[idx] = running
    out[finite] = adj
    return out


def _boot_p_two_sided(diff_arr: np.ndarray) -> float:
    v = diff_arr[np.isfinite(diff_arr)]
    n = len(v)
    if n == 0:
        return float("nan")
    p_raw = 2.0 * min(float(np.mean(v <= 0.0)), float(np.mean(v >= 0.0)))
    return float(max(1.0 / (n + 1.0), min(1.0, p_raw)))


def _logit_clip(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    arr = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(arr / (1.0 - arr))


def _logit_equal_fusion(p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray:
    z = np.clip(0.5 * _logit_clip(p_a) + 0.5 * _logit_clip(p_b), -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def _to_11_shared_labels(y12: np.ndarray) -> np.ndarray:
    y10 = y12[:, EN_10_IDX].astype(np.float32)
    y_shd = np.max(y10, axis=1, keepdims=True)
    return np.concatenate([y10, y_shd], axis=1)


def run_evaluate_and_analyze() -> None:
    """Single-pass locked EchoNext test evaluation + paired patient x seed bootstrap comparison."""
    seal = _snapshot_mimic_test_seal()
    sel_dir = RUNS_ROOT / "selection"
    eval_root = RUNS_ROOT / "evaluation" / "Net1D-RandomInit"
    eval_root.mkdir(parents=True, exist_ok=True)
    REPORTS_ROOT.mkdir(parents=True, exist_ok=True)

    lock_path = sel_dir / "model_lock_echonext_random_init.json"
    lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
    assert lock_doc.get("locked") is True, "Model lock is not locked=True"
    assert _sha256_file(Path(lock_doc["selection_file"])) == lock_doc["selection_sha256"]
    lock_sha = _sha256_file(lock_path)

    # Verify EchoNext test patient disjointness before inference
    test_map = pd.read_csv(EN_RUNS / "manifests/test_row_map.csv", dtype={"patient_key": str})
    train_map = pd.read_csv(EN_RUNS / "manifests/train_row_map.csv", dtype={"patient_key": str})
    val_map = pd.read_csv(EN_RUNS / "manifests/val_row_map.csv", dtype={"patient_key": str})
    assert len(test_map) == 5442 and test_map["patient_key"].nunique() == 5442
    assert not (set(test_map["patient_key"]) & set(train_map["patient_key"]))
    assert not (set(test_map["patient_key"]) & set(val_map["patient_key"]))

    # Single-pass test inference per locked seed in an isolated GPU subprocess
    gpu_info = _query_gpu_memory_mib()
    eligible = [g for g in PREFERRED_GPUS if g in gpu_info and gpu_info[g][0] >= MIN_FREE_MIB_EVAL]
    assert eligible, f"No GPU meets MIN_FREE_MIB_EVAL={MIN_FREE_MIB_EVAL}: {gpu_info}"
    eval_gpu = max(eligible, key=lambda g: gpu_info[g][0])

    for entry in lock_doc["models"]:
        seed = int(entry["seed"])
        out_dir = eval_root / f"seed{seed}"
        comp_p = out_dir / "completed.json"
        if comp_p.exists() and json.loads(comp_p.read_text(encoding="utf-8")).get("passed"):
            if json.loads(comp_p.read_text(encoding="utf-8")).get("checkpoint_sha256") == entry["checkpoint_sha256"]:
                print(f"[Eval] Reusing verified locked test eval for seed={seed}", flush=True)
                continue

        assert _sha256_file(Path(entry["checkpoint"])) == entry["checkpoint_sha256"], f"Locked ckpt changed for seed={seed}"
        assert _sha256_file(Path(entry["val_probs_sha256"] if False else Path(entry["folder"]) / "val_probs.npy")) == entry["val_probs_sha256"]

        eval_code = f"""
import json, sys, torch, numpy as np
from pathlib import Path
sys.path.insert(0, {str(PROJECT_ROOT)!r})
from shd.training.audit import state_digest
from scripts.run_echonext_mini_random_init import (
    EN_RUNS, MIN_FREE_MIB_EVAL, _build_and_audit_model, _configure_worker_cuda_cap,
    _make_loader, _now_london, _predict, _save_split_predictions, _write_json,
)
device = _configure_worker_cuda_cap(MIN_FREE_MIB_EVAL)
cfg = json.loads(Path({entry['config']!r}).read_text())
model = _build_and_audit_model(cfg, expect_random_init=True)
saved = torch.load({entry['checkpoint']!r}, map_location="cpu", weights_only=False)
model.load_state_dict(saved["model"], strict=True)
del saved
model = model.to(device).requires_grad_(False).eval()
before = state_digest(model.state_dict())

val_loader = _make_loader("val", {seed}, split_offset=1, batch_size=128, allow_test=False)
val_pred = _predict(model, val_loader, device)
prior_val = np.load(Path({entry['folder']!r}) / "val_probs.npy")
val_err = float(np.max(np.abs(val_pred["probs"] - prior_val)))
assert val_err <= 2e-6, f"Val reproduction failed before test inference: {{val_err}}"

test_loader = _make_loader("test", {seed}, split_offset=3, batch_size=128, allow_test=True)
test_pred = _predict(model, test_loader, device)
np.testing.assert_array_equal(test_pred["labels"], np.load(EN_RUNS / "manifests/test_labels.npy"))
np.testing.assert_array_equal(test_pred["indices"], np.arange(5442))
assert state_digest(model.state_dict()) == before, "Model state mutated during test inference!"

out_dir = Path({str(out_dir)!r})
ts = _save_split_predictions(out_dir, "test", test_pred)
_write_json(out_dir / "completed.json", {{
    "passed": True,
    "seed": {seed},
    "condition": {entry['condition']!r},
    "checkpoint_sha256": {entry['checkpoint_sha256']!r},
    "selection_lock_sha256": {lock_sha!r},
    "validation_max_error": val_err,
    "optimizer_steps": 0,
    "model_state_unchanged": True,
    "test_mean_auprc": float(ts["mean_auprc"]),
    "test_mean_auroc": float(ts["mean_auroc"]),
    "test_shd_auprc": float(ts["shd_moderate_or_greater_flag_auprc"]),
    "test_shd_auroc": float(ts["shd_moderate_or_greater_flag_auroc"]),
    "finished_london": _now_london(),
}})
print(f"[Eval] seed={seed} test_AP={{ts['mean_auprc']:.5f}} test_AUC={{ts['mean_auroc']:.5f}} val_err={{val_err:.2e}}", flush=True)
"""
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(eval_gpu)
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["OPENBLAS_NUM_THREADS"] = "2"
        subprocess.check_call([PYTHON_BIN, "-c", eval_code], env=env)

    # Load all comparison predictions on EchoNext val (4,626) and test (5,442)
    val_y12 = np.load(EN_RUNS / "manifests/val_labels.npy").astype(np.float32)
    test_y12 = np.load(EN_RUNS / "manifests/test_labels.npy").astype(np.float32)
    assert val_y12.shape == (4626, 12) and test_y12.shape == (5442, 12)

    val_y11 = _to_11_shared_labels(val_y12)
    test_y11 = _to_11_shared_labels(test_y12)

    ft_cond = json.loads((EN_RUNS / "selection/ft_selection.json").read_text(encoding="utf-8"))["selected"]["condition"]
    official_p = get_path("results", "root") / "echonext_addendum" / "official_author_test_probs.npy"
    if not official_p.exists():
        official_p = get_path("checkpoints", "echonext_mini_released")
    official_test = np.load(official_p).astype(np.float32)

    val_models_12: dict[str, list[np.ndarray]] = {
        "Net1D-RandomInit": [np.load(RUNS_ROOT / f"selected_3seeds/Net1D-RandomInit_seed{s}/val_probs.npy") for s in SEEDS],
        "FT": [np.load(EN_RUNS / f"trials/{ft_cond}_seed{s}/val_probs.npy") for s in SEEDS],
        "DGRNet": [np.load(EN_RUNS / f"trials/DGRNET_seed{s}/val_probs.npy") for s in SEEDS],
        "Frozen": [np.load(EN_RUNS / f"trials/FROZEN_seed{s}/val_probs.npy") for s in SEEDS],
        "GS_ECG": [np.load(EN_RUNS / f"fusion/GS_ECG/seed{s}/val_probs.npy") for s in SEEDS],
        "DGRNet_x2": [np.load(EN_RUNS / f"fusion/DGRNet_x2/seed{a}_seed{b}/val_probs.npy") for a, b in PAIRS],
    }
    val_models_12["GS_ECG__logit_equal"] = [
        _logit_equal_fusion(val_models_12["Frozen"][i], val_models_12["DGRNet"][i]) for i in range(3)
    ]
    val_models_12["DGRNet_x2__raw_equal"] = [
        (0.5 * val_models_12["DGRNet"][a] + 0.5 * val_models_12["DGRNet"][b]).astype(np.float32)
        for a, b in ((0, 1), (0, 2), (1, 2))
    ]

    test_models_12: dict[str, list[np.ndarray]] = {
        "Net1D-RandomInit": [np.load(eval_root / f"seed{s}/test_probs.npy") for s in SEEDS],
        "FT": [np.load(EN_RUNS / f"evaluation/FT/seed{s}/test_probs.npy") for s in SEEDS],
        "DGRNet": [np.load(EN_RUNS / f"evaluation/DGRNet/seed{s}/test_probs.npy") for s in SEEDS],
        "Frozen": [np.load(EN_RUNS / f"evaluation/Frozen/seed{s}/test_probs.npy") for s in SEEDS],
        "GS_ECG": [np.load(EN_RUNS / f"evaluation/GS_ECG/seed{s}/test_probs.npy") for s in SEEDS],
        "DGRNet_x2": [np.load(EN_RUNS / f"evaluation/DGRNet_x2/seed{a}_seed{b}/test_probs.npy") for a, b in PAIRS],
        "Official": [official_test],
    }
    test_models_12["GS_ECG__logit_equal"] = [
        _logit_equal_fusion(test_models_12["Frozen"][i], test_models_12["DGRNet"][i]) for i in range(3)
    ]
    test_models_12["DGRNet_x2__raw_equal"] = [
        (0.5 * test_models_12["DGRNet"][a] + 0.5 * test_models_12["DGRNet"][b]).astype(np.float32)
        for a, b in ((0, 1), (0, 2), (1, 2))
    ]

    # Paired bootstrap across (val, test) x (12native, 11shared) x (n_boot=1000 primary, n_boot=4000 sensitivity)
    summary_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    per_label_rows: list[dict[str, Any]] = []

    contrast_pairs = [
        ("Net1D-RandomInit", "FT", "standard"),
        ("DGRNet", "Net1D-RandomInit", "noninferiority"),
        ("Net1D-RandomInit", "Frozen", "standard"),
        ("GS_ECG", "Net1D-RandomInit", "standard"),
        ("DGRNet_x2", "Net1D-RandomInit", "standard"),
        ("DGRNet", "FT", "noninferiority"),
        ("GS_ECG", "DGRNet_x2", "equivalence"),
    ]

    for split_name, y12, y11, m12 in (
        ("val", val_y12, val_y11, val_models_12),
        ("test", test_y12, test_y11, test_models_12),
    ):
        for n_boot in (1000, 4000):
            pc, sc = generate_patient_seed_draws(len(y12), n_boot=n_boot, n_seeds=3, seed=2026)
            for label_set, y_cur, idx_slice, lbl_names, short_names in (
                ("EchoNext_12native", y12, slice(None), list(EN_LABELS), list(EN_SHORT_12)),
                ("EchoNext_11shared", y11, EN_TO_11_IDX, list(MIMIC_LABELS), list(SHARED_SHORT_11)),
            ):
                k_dim = len(lbl_names)
                shd_idx = k_dim - 1
                boot_res: dict[str, dict[str, Any]] = {}
                for mname, plist12 in m12.items():
                    plist = [p[:, idx_slice] for p in plist12]
                    is_pair = mname.startswith("DGRNet_x2")
                    res = eval_member_bootstrap(y_cur, plist, pc, sc, is_pair_ensemble=is_pair)
                    boot_res[mname] = res
                    ci_auc = summarize_ci(res["boot_combined"][:, -2])
                    ci_ap = summarize_ci(res["boot_combined"][:, -1])
                    ci_shd_auc = summarize_ci(res["boot_combined"][:, shd_idx])
                    ci_shd_ap = summarize_ci(res["boot_combined"][:, k_dim + shd_idx])
                    per_seed_ap = [float(res["member_point"][i, -1]) for i in range(len(plist))]
                    per_seed_auc = [float(res["member_point"][i, -2]) for i in range(len(plist))]
                    summary_rows.append(
                        {
                            "split": split_name,
                            "label_set": label_set,
                            "n_boot": n_boot,
                            "model": mname,
                            "n_members": len(plist),
                            "mean_auroc": float(res["point_mean"][-2]),
                            "mean_auroc_sd": float(res["point_sd"][-2]),
                            "mean_auroc_ci95_low": ci_auc["ci95_low"],
                            "mean_auroc_ci95_high": ci_auc["ci95_high"],
                            "mean_auprc": float(res["point_mean"][-1]),
                            "mean_auprc_sd": float(res["point_sd"][-1]),
                            "mean_auprc_ci95_low": ci_ap["ci95_low"],
                            "mean_auprc_ci95_high": ci_ap["ci95_high"],
                            "shd_auroc": float(res["point_mean"][shd_idx]),
                            "shd_auroc_ci95_low": ci_shd_auc["ci95_low"],
                            "shd_auroc_ci95_high": ci_shd_auc["ci95_high"],
                            "shd_auprc": float(res["point_mean"][k_dim + shd_idx]),
                            "shd_auprc_ci95_low": ci_shd_ap["ci95_low"],
                            "shd_auprc_ci95_high": ci_shd_ap["ci95_high"],
                            "seed0_auprc": per_seed_ap[0] if len(per_seed_ap) > 0 else None,
                            "seed1_auprc": per_seed_ap[1] if len(per_seed_ap) > 1 else None,
                            "seed2_auprc": per_seed_ap[2] if len(per_seed_ap) > 2 else None,
                            "seed0_auroc": per_seed_auc[0] if len(per_seed_auc) > 0 else None,
                            "seed1_auroc": per_seed_auc[1] if len(per_seed_auc) > 1 else None,
                            "seed2_auroc": per_seed_auc[2] if len(per_seed_auc) > 2 else None,
                            "valid_draws": ci_ap["valid_draws"],
                        }
                    )

                for ma, mb, ttype in contrast_pairs:
                    for metric_name, col_idx in (
                        ("mean_auprc", -1),
                        ("mean_auroc", -2),
                        ("shd_auprc", k_dim + shd_idx),
                        ("shd_auroc", shd_idx),
                    ):
                        c = paired_contrast(boot_res[ma], boot_res[mb], col_idx, test_type=ttype)
                        bdiff = boot_res[ma]["boot_combined"][:, col_idx] - boot_res[mb]["boot_combined"][:, col_idx]
                        p_two = _boot_p_two_sided(bdiff)
                        s_deltas = [
                            float(boot_res[ma]["member_point"][i, col_idx] - boot_res[mb]["member_point"][i, col_idx])
                            for i in range(3)
                        ]
                        contrast_rows.append(
                            {
                                "split": split_name,
                                "label_set": label_set,
                                "n_boot": n_boot,
                                "contrast": f"{ma}_minus_{mb}",
                                "metric": metric_name,
                                "seed2026_delta": s_deltas[0],
                                "seed2027_delta": s_deltas[1],
                                "seed2028_delta": s_deltas[2],
                                "p_two_sided": p_two,
                                **c,
                            }
                        )

                # Per-label table for 12 native labels at n_boot=1000
                if label_set == "EchoNext_12native" and n_boot == 1000:
                    for ma, mb in (("Net1D-RandomInit", "FT"), ("DGRNet", "Net1D-RandomInit")):
                        block = []
                        for j, (full_lbl, short_lbl) in enumerate(zip(lbl_names, short_names)):
                            col_ap = k_dim + j
                            col_au = j
                            ra, rb = boot_res[ma], boot_res[mb]
                            c_ap = paired_contrast(ra, rb, col_ap)
                            c_au = paired_contrast(ra, rb, col_au)
                            bdiff_ap = ra["boot_combined"][:, col_ap] - rb["boot_combined"][:, col_ap]
                            bdiff_au = ra["boot_combined"][:, col_au] - rb["boot_combined"][:, col_au]
                            ci_a_ap = summarize_ci(ra["boot_combined"][:, col_ap])
                            ci_b_ap = summarize_ci(rb["boot_combined"][:, col_ap])
                            block.append(
                                {
                                    "split": split_name,
                                    "contrast": f"{ma}_minus_{mb}",
                                    "label": full_lbl,
                                    "short_label": short_lbl,
                                    "n_positive": int((y_cur[:, j] > 0.5).sum()),
                                    "auprc_a": c_ap["a_mean"],
                                    "auprc_a_ci95_low": ci_a_ap["ci95_low"],
                                    "auprc_a_ci95_high": ci_a_ap["ci95_high"],
                                    "auprc_b": c_ap["b_mean"],
                                    "auprc_b_ci95_low": ci_b_ap["ci95_low"],
                                    "auprc_b_ci95_high": ci_b_ap["ci95_high"],
                                    "delta_auprc": c_ap["delta_abs"],
                                    "delta_auprc_ci95_low": c_ap["abs_ci95_low"],
                                    "delta_auprc_ci95_high": c_ap["abs_ci95_high"],
                                    "p_raw_auprc": _boot_p_two_sided(bdiff_ap),
                                    "auroc_a": c_au["a_mean"],
                                    "auroc_b": c_au["b_mean"],
                                    "delta_auroc": c_au["delta_abs"],
                                    "delta_auroc_ci95_low": c_au["abs_ci95_low"],
                                    "delta_auroc_ci95_high": c_au["abs_ci95_high"],
                                    "p_raw_auroc": _boot_p_two_sided(bdiff_au),
                                }
                            )
                        p12_ap = _holm_adjust(np.array([r["p_raw_auprc"] for r in block]))
                        p11_ap = _holm_adjust(np.array([r["p_raw_auprc"] for r in block[:-1]]))
                        p12_au = _holm_adjust(np.array([r["p_raw_auroc"] for r in block]))
                        for idx_r, r in enumerate(block):
                            r["p_holm_12_auprc"] = float(p12_ap[idx_r])
                            r["p_holm_11_findings_auprc"] = float(p11_ap[idx_r]) if idx_r < 11 else None
                            r["p_holm_12_auroc"] = float(p12_au[idx_r])
                            per_label_rows.append(r)

    # Parity check against reports_v2/echonext_addendum/echonext_overall_and_r31_summary.csv
    arch_sum_path = get_path("results", "root") / "echonext_addendum" / "echonext_overall_and_r31_summary.csv"
    df_sum = pd.DataFrame(summary_rows)
    if arch_sum_path.exists():
        df_arch = pd.read_csv(arch_sum_path).set_index("model")
        df_cur = df_sum[
            (df_sum["split"] == "test") & (df_sum["label_set"] == "EchoNext_12native") & (df_sum["n_boot"] == 1000)
        ].set_index("model")
        for mname in ("DGRNet", "FT", "Frozen", "GS_ECG", "DGRNet_x2"):
            diff = abs(float(df_cur.loc[mname, "mean_auprc"]) - float(df_arch.loc[mname, "mean_auprc"]))
            assert diff < 1e-9, f"Archived EchoNext parity mismatch for {mname}: {diff}"
        print("[Parity] Exact (<1e-9) reproduction of archived EchoNext test summary verified!", flush=True)

    # Export search ranking side-by-side with EchoNext FT search
    rand_rank = pd.read_csv(sel_dir / "random_init_validation_ranking.csv")
    rand_rank.insert(0, "family", "Net1D-RandomInit")
    ft_rank = pd.read_csv(EN_RUNS / "selection/ft_validation_ranking.csv")
    ft_rank.insert(0, "family", "ECGFounder-FT")
    combined_rank = pd.concat([rand_rank, ft_rank], ignore_index=True)

    _write_csv(REPORTS_ROOT / "echonext_random_init_search_ranking.csv", combined_rank.to_dict(orient="records"))
    _write_csv(REPORTS_ROOT / "echonext_random_init_overall_summary.csv", summary_rows)
    _write_csv(REPORTS_ROOT / "echonext_random_init_paired_contrasts.csv", contrast_rows)
    _write_csv(REPORTS_ROOT / "echonext_random_init_per_label.csv", per_label_rows)

    # Write concise Chinese + English summary markdown
    df_con = pd.DataFrame(contrast_rows)
    t12 = df_sum[(df_sum["split"] == "test") & (df_sum["label_set"] == "EchoNext_12native") & (df_sum["n_boot"] == 1000)].set_index("model")
    v12 = df_sum[(df_sum["split"] == "val") & (df_sum["label_set"] == "EchoNext_12native") & (df_sum["n_boot"] == 1000)].set_index("model")
    c_t12 = df_con[(df_con["split"] == "test") & (df_con["label_set"] == "EchoNext_12native") & (df_con["n_boot"] == 1000)]

    def _fmt_row(df_m: pd.DataFrame, m: str) -> str:
        r = df_m.loc[m]
        sd_ap = f" ± {r['mean_auprc_sd']:.4f}" if pd.notna(r["mean_auprc_sd"]) else ""
        sd_au = f" ± {r['mean_auroc_sd']:.4f}" if pd.notna(r["mean_auroc_sd"]) else ""
        return (
            f"| `{m}` | `{r['mean_auprc']:.5f}`{sd_ap} `[{r['mean_auprc_ci95_low']:.4f}, {r['mean_auprc_ci95_high']:.4f}]` "
            f"| `{r['mean_auroc']:.5f}`{sd_au} `[{r['mean_auroc_ci95_low']:.4f}, {r['mean_auroc_ci95_high']:.4f}]` "
            f"| `{r['shd_auprc']:.5f}` | `{r['shd_auroc']:.5f}` |"
        )

    md_lines = [
        "# EchoNext-Mini 3-Seed `Net1D-RandomInit` Experiment Summary",
        "",
        f"> **Completed (London)**: `{_now_london()}`",
        f"> **Locked Recipe**: `{lock_doc['selected_condition']}` (`backbone_lr = {lock_doc['backbone_lr']}`, `ema_decay = {lock_doc['ema_decay']}`, selected via 6-point seed=2026 validation grid search)",
        "> **Training Subset**: EchoNext `T_expert` (`61,431` ECGs / `22,285` patients); identical architecture (`31,471,704` params), preprocessing, loss (BCE + `0.1` pairwise ranking), and schedule to `ECGFounder-FT`, with `checkpoint=None, load_pretrained=False`.",
        "> **Scope**: Second-health-system control evaluation on EchoNext-Mini; MIMIC v2 `checkpoints/locks/TEST_ACCESS_LOG.jsonl` untouched.",
        "",
        "## 1. `seed=2026` 6-Point Independent Grid Search Ranking (EchoNext `val`, `n = 4,626`)",
        "",
        "| Rank | Condition | `backbone_lr` | `ema_decay` | `val` Macro AUPRC | `val` Macro AUROC | `balanced_score` | `best_epoch` |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rank_i, (_, rr) in enumerate(rand_rank.iterrows(), 1):
        md_lines.append(
            f"| {rank_i} | `{rr['condition']}` | `{rr['backbone_lr']:.0e}` | `{rr['ema_decay']}` | "
            f"`{rr['validation_ap']:.5f}` | `{rr['validation_auroc']:.5f}` | **`{rr['score']:.5f}`** | {int(rr['best_epoch'])} |"
        )

    md_lines += [
        "",
        "## 2. EchoNext Official Test (`n = 5,442`, 12 Native Outcomes, 3-Seed Joint `patient x seed` Bootstrap)",
        "",
        "| Model | Macro AUPRC +/- SD [95% CI] | Macro AUROC +/- SD [95% CI] | Composite SHD AUPRC | Composite SHD AUROC |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for m in ("Net1D-RandomInit", "FT", "DGRNet", "Frozen", "GS_ECG", "DGRNet_x2", "Official"):
        if m in t12.index:
            md_lines.append(_fmt_row(t12, m))

    md_lines += [
        "",
        "## 3. Primary Paired Contrasts (EchoNext Official Test, 12 Native Outcomes)",
        "",
        "| Contrast (`A - B`) | Metric | `Delta_abs` [95% CI] | `Delta_rel (%)` | Per-Seed Deltas (`2026 / 2027 / 2028`) | Two-Sided `p` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cname in (
        "Net1D-RandomInit_minus_FT",
        "DGRNet_minus_Net1D-RandomInit",
        "Net1D-RandomInit_minus_Frozen",
        "GS_ECG_minus_Net1D-RandomInit",
        "DGRNet_x2_minus_Net1D-RandomInit",
    ):
        for met in ("mean_auprc", "mean_auroc", "shd_auprc", "shd_auroc"):
            sub = c_t12[(c_t12["contrast"] == cname) & (c_t12["metric"] == met)]
            if len(sub) == 1:
                r = sub.iloc[0]
                md_lines.append(
                    f"| `{cname}` | `{met}` | `{r['delta_abs']:+.5f}` `[{r['abs_ci95_low']:+.5f}, {r['abs_ci95_high']:+.5f}]` | "
                    f"`{r['delta_rel_pct']:+.2f}%` | `{r['seed2026_delta']:+.4f} / {r['seed2027_delta']:+.4f} / {r['seed2028_delta']:+.4f}` | "
                    f"`{r['p_two_sided']:.4f}` |"
                )

    md_lines += [
        "",
        "## 4. EchoNext Validation (`n = 4,626`, 12 Native Outcomes) Reference Summary",
        "",
        "| Model | Macro AUPRC +/- SD [95% CI] | Macro AUROC +/- SD [95% CI] | Composite SHD AUPRC | Composite SHD AUROC |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for m in ("Net1D-RandomInit", "FT", "DGRNet", "Frozen", "GS_ECG", "DGRNet_x2"):
        if m in v12.index:
            md_lines.append(_fmt_row(v12, m))

    (REPORTS_ROOT / "echonext_random_init_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    _assert_mimic_test_seal(seal)
    print(f"[Analyze] All tables and summary written to {REPORTS_ROOT}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--phase",
        choices=("all", "preflight", "search_and_train", "evaluate_and_analyze", "worker"),
        default="all",
    )
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    if args.phase == "worker":
        assert args.config is not None and args.out_dir is not None, "--config and --out-dir required for worker"
        run_worker(args.config, args.out_dir)
    elif args.phase == "preflight":
        run_preflight()
    elif args.phase == "search_and_train":
        run_search_and_train()
    elif args.phase == "evaluate_and_analyze":
        run_evaluate_and_analyze()
    elif args.phase == "all":
        run_preflight()
        run_search_and_train()
        run_evaluate_and_analyze()


if __name__ == "__main__":
    main()
