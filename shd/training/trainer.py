"""Unified training loop for all MIMIC-SHD model variants.

Supports single-GPU and DistributedDataParallel (DDP). All experiments go
through ``Trainer.run()``. The caller is responsible for building the model
(via ``shd.models.build_model``), datasets, and dataloaders.
"""

from __future__ import annotations

import csv
import math
import os
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler

from shd.constants import LABEL_COLUMNS, SHD_LABEL_IDX
from shd.training.losses import AdvancedMultilabelLoss, LossOutput, extract_logits
from shd.training.metrics import checkpoint_score, compute_metrics, metric_summary
from shd.utils.io import append_history, save_checkpoint
from shd.training.audit import RunAudit, parameter_count, set_training_phase, write_json


@dataclass
class TrainerConfig:
    # Paths
    output_dir: Path = Path("runs/default")
    data_dir: Path = Path("data/split_outputs")
    train_fraction: float = 1.0
    evaluate_test: bool = True
    audit_run: bool = False
    audit_gradient_batches: int = 1

    # Training loop
    epochs: int = 50
    batch_size: int = 64
    lr: float = 1e-4
    weight_decay: float = 1e-3
    patience: int = 10
    min_epochs: int = 5
    monitor: Literal["val_mean_auroc", "val_mean_auprc", "val_shd_auroc", "val_shd_auprc", "val_balanced_score", "val_loss"] = "val_mean_auroc"

    # Optimization
    amp: bool = True
    compile: bool = False
    num_workers: int = 8
    prefetch_factor: int = 2
    shuffle_train: bool = True
    log_every: int = 50
    limit_train_batches: int = 0
    limit_eval_batches: int = 0

    # Temporal weighting
    use_temporal_weights: bool = False
    temporal_weight_tau_days: float = 45.0
    temporal_weight_min: float = 0.15
    temporal_weight_normalize: Literal["none", "group_mean"] = "group_mean"
    temporal_weight_max: float = 0.0

    # Mixup and unfreezing
    mixup_alpha: float = 0.0
    progressive_unfreeze_epochs: int = 0
    branch_warmup_epochs: int = 0
    aux_generalist_weight: float = 0.0
    aux_specialist_weight: float = 0.0
    grad_clip_norm: float = 0.0

    # Loss config (mirrors AdvancedMultilabelLoss)
    loss: str = "asl"
    bce_weight: float = 0.5
    asl_gamma_pos: float = 0.0
    asl_gamma_neg: float = 4.0
    asl_clip: float = 0.05
    hierarchy_constraint_weight: float = 0.0
    hierarchy_parent_idx: int = SHD_LABEL_IDX
    gate_balance_weight: float = 0.0
    gate_balance_target: float = 0.5

    # Layer-wise learning rate (set <1.0 to use smaller lr for pretrained backbone)
    backbone_lr_scale: float = 1.0   # ECGFounder lr = lr * backbone_lr_scale
    ecgfounder_lr: float | None = None
    specialist_lr: float | None = None
    task_lr: float | None = None
    generalist_head_lr: float | None = None
    specialist_head_lr: float | None = None
    fusion_lr: float | None = None

    # Optimizer type: "adamw" (default) or "adam" (matches EchoNext-Mini reference)
    optimizer_type: str = "adamw"

    # LR scheduler: "none" or "cosine" (CosineAnnealingLR) or "warmup_cosine"
    lr_scheduler: str = "none"
    lr_scheduler_T_max: int = 15  # cosine half-period in epochs
    warmup_epochs: int = 2
    min_lr_ratio: float = 0.01

    # Training augmentation: "none", "light", "medium", "full"
    augment: str = "none"

    # Misc
    seed: int = 2026
    resume: Path | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TrainerConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in d.items() if k in valid}
        for key in ("output_dir", "data_dir", "resume"):
            if key in filtered and filtered[key] is not None:
                filtered[key] = Path(filtered[key])
        return cls(**filtered)


def _unwrap(model: nn.Module) -> nn.Module:
    m = model
    if hasattr(m, "_orig_mod"):
        m = m._orig_mod  # type: ignore[attr-defined]
    if isinstance(m, nn.parallel.DistributedDataParallel):
        m = m.module
    return m


def _build_optimizer(model: nn.Module, cfg: "TrainerConfig") -> torch.optim.Optimizer:
    """Build optimizer with optional layer-wise lr for ECGFounder backbone.

    optimizer_type="adamw" (default): AdamW — used for all ECGFounder experiments.
    optimizer_type="adam": Adam — matches EchoNext-Mini reference implementation.
    """
    use_adam = getattr(cfg, "optimizer_type", "adamw").lower() == "adam"
    opt_cls = torch.optim.Adam if use_adam else torch.optim.AdamW

    founder = getattr(model, "ecgfounder", None)
    local = getattr(model, "local_branch", None)
    founder_ids = {id(p) for p in founder.parameters()} if founder is not None else set()
    local_ids = {id(p) for p in local.parameters()} if local is not None else set()
    permanent = getattr(founder, "permanently_frozen", False)
    separate_heads = bool(getattr(model, "branch_heads", False)) or any(
        value is not None for value in (cfg.generalist_head_lr, cfg.specialist_head_lr, cfg.fusion_lr)
    )
    head_modules = {
        "generalist_head": ("ecg_proj", "generalist_head", "generalist_norm"),
        "specialist_head": ("resnet_proj", "specialist_head", "specialist_norm"),
        "fusion": ("gate", "gate_ecg", "gate_res", "concat_proj", "fusion_norm", "global_proj", "head", "prediction_gate", "post_fusion_transformer"),
    }
    head_ids = {
        group: {id(p) for name in names if getattr(model, name, None) is not None
                for p in getattr(model, name).parameters()}
        for group, names in head_modules.items()
    } if separate_heads else {}
    grouped = {name: [] for name in ("ecgfounder", "specialist", *head_ids, "task")}
    parameter_names = {name: [] for name in grouped}
    enrolled_ids = set()
    for param_name, param in model.named_parameters():
        group_name = None
        if id(param) in founder_ids:
            if not permanent:
                # Keep E's future trainable weights enrolled during warmup.
                group_name = "ecgfounder"
        elif param.requires_grad:
            matching = [name for name, ids in head_ids.items() if id(param) in ids]
            if len(matching) > 1:
                raise ValueError(f"Overlapping optimizer groups for {param_name}: {matching}")
            group_name = "specialist" if id(param) in local_ids else (matching[0] if matching else "task")
        if group_name is not None:
            if id(param) in enrolled_ids:
                raise ValueError(f"Duplicate optimizer parameter: {param_name}")
            enrolled_ids.add(id(param))
            grouped[group_name].append(param)
            parameter_names[group_name].append(param_name)
    expected_ids = {id(p) for p in model.parameters() if p.requires_grad}
    if not expected_ids.issubset(enrolled_ids):
        raise ValueError("Optimizer omitted trainable parameters")
    task_rate = cfg.task_lr if cfg.task_lr is not None else cfg.lr
    rates = {
        "ecgfounder": cfg.ecgfounder_lr if cfg.ecgfounder_lr is not None else cfg.lr * cfg.backbone_lr_scale,
        "specialist": cfg.specialist_lr if cfg.specialist_lr is not None else cfg.lr,
        "task": task_rate,
        "generalist_head": cfg.generalist_head_lr if cfg.generalist_head_lr is not None else task_rate,
        "specialist_head": cfg.specialist_head_lr if cfg.specialist_head_lr is not None else task_rate,
        "fusion": cfg.fusion_lr if cfg.fusion_lr is not None else task_rate,
    }
    groups = [{"name": name, "params": params, "param_names": parameter_names[name], "lr": rates[name]} for name, params in grouped.items() if params]
    if any(not math.isfinite(group["lr"]) or group["lr"] <= 0 for group in groups):
        raise ValueError("Every enrolled optimizer group requires a finite positive learning rate")
    for group in groups:
        print(f"[optimizer] {group['name']} lr={group['lr']:.6g} parameters={sum(p.numel() for p in group['params'])}", flush=True)
    return opt_cls(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)


def _ratio_cosine_scheduler(optimizer, cfg: TrainerConfig):
    """Preserve LR ratios and finish at each group's own minimum without rebound."""
    if not 0 < cfg.min_lr_ratio <= 1:
        raise ValueError("min_lr_ratio must be in (0, 1]")
    if not 0 <= cfg.warmup_epochs < cfg.epochs:
        raise ValueError("warmup_epochs must be nonnegative and smaller than epochs")

    def factor(index: int) -> float:
        if cfg.warmup_epochs and index < cfg.warmup_epochs:
            return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * index / cfg.warmup_epochs
        denominator = max(1, cfg.epochs - 1 - cfg.warmup_epochs)
        progress = min(1.0, max(0.0, (index - cfg.warmup_epochs) / denominator))
        return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=factor)


def _training_objective(output, labels, pos_weight, sample_weight, criterion, *,
                        branch_warmup: bool, aux_generalist_weight: float,
                        aux_specialist_weight: float) -> LossOutput:
    """Branch warmup and auxiliary supervision use the same binary objective."""
    if branch_warmup:
        total = None
        components = {"classification": 0.0, "fusion_loss_weight": 0.0}
        if criterion.hierarchy_constraint_weight > 0:
            components["hierarchy_constraint"] = 0.0
        if criterion.gate_balance_weight > 0:
            components["gate_balance"] = 0.0
    else:
        primary = criterion(output, labels, pos_weight, sample_weight=sample_weight)
        total = primary.total
        components = dict(primary.components)
        components["fusion_loss_weight"] = 1.0
    for branch, weight in (("generalist", aux_generalist_weight), ("specialist", aux_specialist_weight)):
        effective_weight = 1.0 if branch_warmup else weight
        if isinstance(output, dict) and f"{branch}_logits" in output:
            # Keep history columns fixed across the branch-only/fusion transition.
            components[f"{branch}_classification"] = 0.0
            components[f"{branch}_loss_weight"] = effective_weight
        if effective_weight <= 0:
            continue
        if not isinstance(output, dict) or f"{branch}_logits" not in output:
            raise ValueError(f"{branch} supervision requires the corresponding branch logits")
        branch_loss = criterion._classification(output[f"{branch}_logits"], labels, pos_weight, sample_weight)
        if not torch.isfinite(branch_loss):
            raise RuntimeError(f"Non-finite {branch} classification loss")
        weighted = effective_weight * branch_loss
        total = weighted if total is None else total + weighted
        components[f"{branch}_classification"] = float(branch_loss.detach().cpu())
        components[f"{branch}_loss_weight"] = effective_weight
    if total is None:
        raise ValueError("Training objective has no active term")
    components["total"] = float(total.detach().cpu())
    return LossOutput(total=total, components=components)


def compute_temporal_weights(
    data_dir: Path,
    output_dir: Path,
    train_length: int,
    cfg: TrainerConfig,
) -> torch.Tensor | None:
    if not cfg.use_temporal_weights:
        return None

    columns = ["subject_id", "ecg_study_id", "tte_datetime", "ecg_tte_gap_days", "split", "row_index_in_split"]
    parquet_path = data_dir / "mimic_shd_metadata.parquet"
    csv_path = data_dir / "mimic_shd_temporal_metadata.csv"
    try:
        metadata = pd.read_parquet(parquet_path, columns=columns)
    except Exception:
        if not csv_path.exists():
            raise RuntimeError(f"Temporal weighting: cannot read {parquet_path} or {csv_path}")
        metadata = pd.read_csv(csv_path, usecols=columns, parse_dates=["tte_datetime"])

    train_meta = metadata.loc[metadata["split"] == "train"].copy()
    if len(train_meta) != train_length:
        raise ValueError(f"Train metadata ({len(train_meta)}) != train length ({train_length})")

    gap_days = train_meta["ecg_tte_gap_days"].astype(float).clip(lower=0.0).to_numpy()
    
    # Check if we have empirical per-label taus from Phase 3 S8
    tau_csv = Path("runs/analysis/label_taus.csv")
    if tau_csv.exists():
        taus_df = pd.read_csv(tau_csv)
        tau_dict = dict(zip(taus_df["label"], taus_df["tau_days"]))
        taus = np.array([tau_dict.get(lbl, cfg.temporal_weight_tau_days) for lbl in LABEL_COLUMNS])
    else:
        taus = np.full(len(LABEL_COLUMNS), cfg.temporal_weight_tau_days)

    # Calculate per-label weights
    # gap_days is (N,), taus is (K,). We want (N, K).
    gap_matrix = gap_days[:, None] # (N, 1)
    tau_matrix = taus[None, :]     # (1, K)
    
    raw_w = cfg.temporal_weight_min + (1.0 - cfg.temporal_weight_min) * np.exp(-gap_matrix / tau_matrix)

    if cfg.temporal_weight_normalize == "group_mean":
        # We need to normalize per label, per patient group
        # This is easier in pandas
        final_w = np.zeros_like(raw_w)
        for k in range(len(LABEL_COLUMNS)):
            train_meta["raw_w_k"] = raw_w[:, k]
            group_mean = train_meta.groupby(["subject_id", "tte_datetime"])["raw_w_k"].transform("mean")
            final_w[:, k] = raw_w[:, k] / group_mean.clip(lower=1e-6)
    else:
        final_w = raw_w

    if cfg.temporal_weight_max > 0:
        final_w = final_w.clip(max=cfg.temporal_weight_max)

    weights = np.ones((train_length, len(LABEL_COLUMNS)), dtype=np.float32)
    row_idx = train_meta["row_index_in_split"].to_numpy(dtype=np.int64)
    weights[row_idx] = final_w.astype(np.float32)
    
    np.save(output_dir / "train_temporal_weights.npy", weights)
    print(f"Temporal weights (per-label): min={cfg.temporal_weight_min} "
          f"mean={weights.mean():.4f} max={weights.max():.4f}", flush=True)
    return torch.from_numpy(weights)


def train_one_epoch(
    *,
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    criterion: AdvancedMultilabelLoss,
    device: torch.device,
    pos_weight: torch.Tensor,
    temporal_weights: torch.Tensor | None,
    epoch: int,
    log_every: int,
    use_amp: bool,
    limit_batches: int = 0,
    mixup_alpha: float = 0.0,
    audit: RunAudit | None = None,
    phase: str = "unspecified",
    audit_gradient_batches: int = 1,
    branch_warmup: bool = False,
    aux_generalist_weight: float = 0.0,
    aux_specialist_weight: float = 0.0,
    grad_clip_norm: float = 0.0,
) -> tuple[float, dict[str, float]]:
    model.train()
    loss_sum = 0.0
    count_sum = 0
    component_sums: dict[str, float] = defaultdict(float)
    t0 = time.time()

    for step, (indices, waveform, labels, tabular) in enumerate(loader, start=1):
        if limit_batches and step > limit_batches:
            break
        waveform = waveform.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        tabular = tabular.to(device, non_blocking=True)
        sample_weight = (
            temporal_weights[indices].to(device, non_blocking=True)
            if temporal_weights is not None else None
        )
        
        if mixup_alpha > 0.0 and model.training:
            lam = np.random.beta(mixup_alpha, mixup_alpha)
            rand_idx = torch.randperm(waveform.size(0), device=device)
            waveform = lam * waveform + (1.0 - lam) * waveform[rand_idx]
            tabular = lam * tabular + (1.0 - lam) * tabular[rand_idx]
            labels = lam * labels + (1.0 - lam) * labels[rand_idx]
            if sample_weight is not None:
                sample_weight = lam * sample_weight + (1.0 - lam) * sample_weight[rand_idx]

        optimizer.zero_grad(set_to_none=True)
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            output = model((waveform, tabular))
            loss_out = _training_objective(
                output, labels, pos_weight, sample_weight, criterion,
                branch_warmup=branch_warmup,
                aux_generalist_weight=aux_generalist_weight,
                aux_specialist_weight=aux_specialist_weight,
            )
        if not torch.isfinite(loss_out.total):
            raise RuntimeError(f"Non-finite loss at epoch={epoch}, step={step}")
        scaler.scale(loss_out.total).backward()
        inspect_gradients = audit is not None and step <= audit_gradient_batches
        if inspect_gradients or grad_clip_norm > 0:
            scaler.unscale_(optimizer)
        if inspect_gradients:
            allowed_inactive = set()
            if branch_warmup:
                allowed_inactive.update(("prediction_gate", "gate", "gate_ecg", "gate_res", "concat_proj", "head", "global_proj", "fusion_norm", "post_fusion_transformer"))
            elif not str(getattr(_unwrap(model), "prediction_fusion", "feature")).startswith("logit"):
                if aux_generalist_weight == 0:
                    allowed_inactive.update(("generalist_head", "generalist_norm"))
                if aux_specialist_weight == 0:
                    allowed_inactive.update(("specialist_head", "specialist_norm"))
            audit.gradients(_unwrap(model), epoch, step, phase, allowed_inactive=allowed_inactive)
        if grad_clip_norm > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm, error_if_nonfinite=True)
            loss_out.components["grad_norm_before_clip"] = float(grad_norm.detach().cpu())
            loss_out.components["grad_clip_fraction"] = float(grad_norm > grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        batch_n = waveform.shape[0]
        loss_sum += float(loss_out.total.detach().cpu()) * batch_n
        count_sum += batch_n
        for k, v in loss_out.components.items():
            component_sums[k] += v * batch_n

        if log_every and step % log_every == 0:
            elapsed = max(time.time() - t0, 1e-6)
            print(
                f"epoch={epoch} step={step}/{len(loader)} "
                f"loss={float(loss_out.total.detach().cpu()):.5f} "
                f"samples/s={count_sum/elapsed:.1f}",
                flush=True,
            )

    denom = max(count_sum, 1)
    return loss_sum / denom, {k: v / denom for k, v in component_sums.items()}


@torch.no_grad()
def evaluate(
    *,
    model: nn.Module,
    loader: DataLoader,
    criterion: AdvancedMultilabelLoss,
    device: torch.device,
    pos_weight: torch.Tensor,
    use_amp: bool,
    num_labels: int,
    limit_batches: int = 0,
) -> dict[str, Any]:
    model.eval()
    indices_list, probs_list, labels_list = [], [], []
    branch_probs = {"generalist": [], "specialist": []}
    gate_values: dict[str, list[np.ndarray]] = defaultdict(list)
    prediction_gate_weights = []
    loss_sum = 0.0
    count_sum = 0

    for step, (indices, waveform, labels, tabular) in enumerate(loader, start=1):
        if limit_batches and step > limit_batches:
            break
        waveform = waveform.to(device, non_blocking=True)
        labels_gpu = labels.to(device, non_blocking=True)
        tabular = tabular.to(device, non_blocking=True)
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            output = model((waveform, tabular))
            loss = criterion(output, labels_gpu, pos_weight).total
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite evaluation loss")
        probs = torch.sigmoid(extract_logits(output)).float().cpu().numpy()
        if not np.isfinite(probs).all():
            raise RuntimeError("Non-finite validation predictions")
        if isinstance(output, dict):
            for branch, values in branch_probs.items():
                if f"{branch}_logits" in output:
                    branch_prob = torch.sigmoid(output[f"{branch}_logits"]).float().cpu().numpy()
                    if not np.isfinite(branch_prob).all() or branch_prob.shape != probs.shape:
                        raise RuntimeError(f"Invalid {branch} validation predictions")
                    values.append(branch_prob)
            for key, value in output.get("aux", {}).items():
                if key == "prediction_gate_weights" and torch.is_tensor(value):
                    array = value.detach().float().cpu().numpy()
                    if array.shape != probs.shape or not np.isfinite(array).all():
                        raise RuntimeError("Invalid per-label prediction gate weights")
                    if ((array < 0) | (array > 1)).any():
                        raise RuntimeError("Prediction gate weights must be in [0, 1]")
                    prediction_gate_weights.append(array)
                if "gate" in key and torch.is_tensor(value) and value.ndim <= 1:
                    array = value.detach().float().cpu().numpy().reshape(-1)
                    if not np.isfinite(array).all():
                        raise RuntimeError(f"Non-finite gate statistic: {key}")
                    if array.size == 1:
                        array = np.repeat(array, waveform.shape[0])
                    if array.size == waveform.shape[0]:
                        gate_values[key].append(array)
        indices_list.append(indices.numpy())
        probs_list.append(probs)
        labels_list.append(labels.numpy())
        batch_n = waveform.shape[0]
        loss_sum += float(loss.detach().cpu()) * batch_n
        count_sum += batch_n

    empty = lambda: np.empty((0, num_labels), dtype=np.float32)
    probs_np = np.concatenate(probs_list) if probs_list else empty()
    labels_np = np.concatenate(labels_list) if labels_list else empty()
    indices_np = np.concatenate(indices_list) if indices_list else np.empty(0, dtype=np.int64)
    order = np.argsort(indices_np)
    payload = {
        "indices": indices_np[order],
        "probs": probs_np[order],
        "labels": labels_np[order],
        "loss": loss_sum / max(count_sum, 1),
    }
    for branch, values in branch_probs.items():
        if values:
            if len(values) != len(probs_list):
                raise RuntimeError(f"Inconsistent {branch} predictions across batches")
            payload[f"{branch}_probs"] = np.concatenate(values)[order]
    payload["gate_values"] = {key: np.concatenate(values)[order] for key, values in gate_values.items()}
    payload["gate_summary"] = {
        f"{key}_sample_mean": float(values.mean()) for key, values in payload["gate_values"].items()
    }
    if "fusion_gate_mean" in payload["gate_values"]:
        values = payload["gate_values"]["fusion_gate_mean"]
        payload["gate_summary"].update({
            "fusion_gate_mean_across_sample_std": float(values.std()),
            **{f"fusion_gate_mean_p{q:02d}": float(np.percentile(values, q)) for q in (5, 25, 50, 75, 95)},
        })
    if prediction_gate_weights:
        if len(prediction_gate_weights) != len(probs_list):
            raise RuntimeError("Inconsistent per-label gate weights across evaluation batches")
        payload["prediction_gate_weights"] = np.concatenate(prediction_gate_weights)[order]
    return payload


class Trainer:
    def __init__(self, cfg: TrainerConfig, model: nn.Module):
        self.cfg = cfg
        self.model = model
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.is_main = True

    def run(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader | None,
        pos_weight: torch.Tensor,
        temporal_weights: torch.Tensor | None = None,
    ) -> None:
        cfg = self.cfg
        run_t0 = time.perf_counter()
        if not cfg.evaluate_test and test_loader is not None:
            raise ValueError("Validation-only runs must not create a test loader")
        if cfg.audit_run and (cfg.evaluate_test or cfg.resume is not None):
            raise ValueError("Controlled audit runs require validation only and fresh initialization")
        if not 0 <= cfg.branch_warmup_epochs < cfg.epochs:
            raise ValueError("branch_warmup_epochs must be nonnegative and smaller than epochs")
        if any(not math.isfinite(v) or v < 0 for v in (cfg.aux_generalist_weight, cfg.aux_specialist_weight, cfg.grad_clip_norm)):
            raise ValueError("Auxiliary weights and gradient clipping norm must be finite and nonnegative")
        if (cfg.aux_generalist_weight or cfg.aux_specialist_weight or cfg.branch_warmup_epochs) and not getattr(_unwrap(self.model), "branch_heads", False):
            raise ValueError("Auxiliary supervision and branch warmup require branch_heads=True")
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        device = self.device
        model = self.model.to(device)

        if cfg.compile:
            model = torch.compile(model)

        initial_phase = set_training_phase(_unwrap(model), cfg, 1)
        optimizer = _build_optimizer(_unwrap(model), cfg)
        audit = RunAudit(_unwrap(model), cfg.output_dir, optimizer) if cfg.audit_run else None
        print(f"[protocol] evaluate_test={cfg.evaluate_test} test_loader_present={test_loader is not None} initial_phase={initial_phase}", flush=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
        if cfg.lr_scheduler == "warmup_cosine_ratio":
            scheduler = _ratio_cosine_scheduler(optimizer, cfg)
            print(f"[scheduler] group-relative warmup={cfg.warmup_epochs} total_epochs={cfg.epochs} minimum_ratio={cfg.min_lr_ratio}", flush=True)
        elif getattr(cfg, "lr_scheduler", "none") in ("cosine", "warmup_cosine"):
            T_max = getattr(cfg, "lr_scheduler_T_max", 15)
            warmup_epochs = getattr(cfg, "warmup_epochs", 2)
            
            if cfg.lr_scheduler == "warmup_cosine" and warmup_epochs > 0:
                warmup_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, total_iters=warmup_epochs)
                cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, T_max - warmup_epochs), eta_min=cfg.lr * 0.01)
                scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs])
                print(f"[scheduler] SequentialLR (Warmup {warmup_epochs} epochs + Cosine {max(1, T_max - warmup_epochs)} epochs)", flush=True)
            else:
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=T_max,
                    eta_min=cfg.lr * 0.01,
                )
                print(f"[scheduler] CosineAnnealingLR T_max={T_max} eta_min={cfg.lr*0.01:.2e}", flush=True)
        pos_weight = pos_weight.to(device)
        criterion = AdvancedMultilabelLoss(
            classification_loss=cfg.loss,
            bce_weight=cfg.bce_weight,
            asl_gamma_pos=cfg.asl_gamma_pos,
            asl_gamma_neg=cfg.asl_gamma_neg,
            asl_clip=cfg.asl_clip,
            hierarchy_constraint_weight=cfg.hierarchy_constraint_weight,
            hierarchy_parent_idx=cfg.hierarchy_parent_idx,
            gate_balance_weight=cfg.gate_balance_weight,
            gate_balance_target=cfg.gate_balance_target,
        )

        best_path = cfg.output_dir / "best_model.pt"
        last_path = cfg.output_dir / "last_model.pt"
        history_path = cfg.output_dir / "metrics_history.csv"
        start_epoch = 1
        best_score = -math.inf
        bad_epochs = 0

        if cfg.resume is not None and cfg.resume.exists():
            ckpt = torch.load(cfg.resume, map_location=device, weights_only=False)
            _unwrap(model).load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scaler.load_state_dict(ckpt["scaler"])
            if scheduler is not None and ckpt.get("scheduler") is not None:
                scheduler.load_state_dict(ckpt["scheduler"])
            start_epoch = int(ckpt["epoch"]) + 1
            best_score = float(ckpt["best_score"])
            print(f"Resumed from {cfg.resume} at epoch {start_epoch}", flush=True)

        use_amp = cfg.amp and device.type == "cuda"
        num_labels = len(LABEL_COLUMNS)
        train_t0 = time.perf_counter()
        training_compute_seconds = 0.0
        validation_seconds = 0.0
        max_trainable_parameters = parameter_count(_unwrap(model), True)
        completed_epochs = 0

        def checkpoint_state(epoch, phase):
            return {"epoch": epoch, "model": _unwrap(model).state_dict(),
                    "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler is not None else None,
                    "best_score": best_score, "phase": phase,
                    "trainer_config": vars(cfg), "label_columns": LABEL_COLUMNS,
                    "rng_state": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                                  "python": random.getstate(),
                                  "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}}

        for epoch in range(start_epoch, cfg.epochs + 1):
            epoch_t0 = time.time()
            
            phase = set_training_phase(_unwrap(model), cfg, epoch)
            trainable_parameters = parameter_count(_unwrap(model), True)
            max_trainable_parameters = max(max_trainable_parameters, trainable_parameters)
            print(f"[phase] epoch={epoch} phase={phase} trainable_parameters={trainable_parameters}", flush=True)
            train_epoch_t0 = time.perf_counter()
            train_loss, train_components = train_one_epoch(
                model=model, loader=train_loader, optimizer=optimizer, scaler=scaler,
                criterion=criterion, device=device, pos_weight=pos_weight,
                temporal_weights=temporal_weights, epoch=epoch,
                log_every=cfg.log_every, use_amp=use_amp,
                limit_batches=cfg.limit_train_batches,
                mixup_alpha=cfg.mixup_alpha,
                audit=audit, phase=phase, audit_gradient_batches=cfg.audit_gradient_batches,
                branch_warmup=epoch <= cfg.branch_warmup_epochs,
                aux_generalist_weight=cfg.aux_generalist_weight,
                aux_specialist_weight=cfg.aux_specialist_weight,
                grad_clip_norm=cfg.grad_clip_norm,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_seconds = time.perf_counter() - train_epoch_t0
            training_compute_seconds += train_seconds
            if audit is not None and phase.endswith(("permanent_frozen", "warmup_frozen")):
                audit.check_founder(_unwrap(model), f"epoch_{epoch}_end", require_unchanged=True)
            val_t0 = time.perf_counter()
            val_payload = evaluate(
                model=model, loader=val_loader, criterion=criterion,
                device=device, pos_weight=pos_weight, use_amp=use_amp,
                num_labels=num_labels, limit_batches=cfg.limit_eval_batches,
            )
            val_metrics = compute_metrics(val_payload["labels"], val_payload["probs"], LABEL_COLUMNS)
            val_summary = metric_summary(val_metrics, LABEL_COLUMNS)
            branch_summaries = {}
            for branch in ("generalist", "specialist"):
                if f"{branch}_probs" in val_payload:
                    branch_metrics = compute_metrics(val_payload["labels"], val_payload[f"{branch}_probs"], LABEL_COLUMNS)
                    branch_summary = metric_summary(branch_metrics, LABEL_COLUMNS)
                    branch_summaries.update({f"val_{branch}_{key}": value for key, value in branch_summary.items()})
            val_seconds = time.perf_counter() - val_t0
            validation_seconds += val_seconds

            score = checkpoint_score(
                val_summary, cfg.monitor, shd_label=LABEL_COLUMNS[SHD_LABEL_IDX],
                loss=float(val_payload["loss"]),
            )

            selection_eligible = epoch > cfg.branch_warmup_epochs
            improved = selection_eligible and (score > best_score or not best_path.exists())
            if not math.isfinite(score):
                raise RuntimeError(f"Invalid selection metric: {score}")
            if improved:
                best_score = score
                bad_epochs = 0
                save_checkpoint(
                    checkpoint_state(epoch, phase),
                    cfg.output_dir, best_path.name, is_best=False,
                )
                np.save(cfg.output_dir / "val_probs_best.npy", val_payload["probs"])
            elif selection_eligible:
                bad_epochs += 1

            save_checkpoint(
                checkpoint_state(epoch, phase),
                cfg.output_dir, last_path.name,
            )

            shd_auroc = val_metrics.get(f"{LABEL_COLUMNS[SHD_LABEL_IDX]}_auroc", float("nan"))
            shd_auprc = val_metrics.get(f"{LABEL_COLUMNS[SHD_LABEL_IDX]}_auprc", float("nan"))
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_payload["loss"],
                **{f"train_{k}": v for k, v in sorted(train_components.items())},
                **{f"val_{k}": v for k, v in val_summary.items()},
                **branch_summaries,
                **{f"val_{key}": value for key, value in val_payload["gate_summary"].items()},
                "best_score": best_score,
                "selection_metric": cfg.monitor,
                "selection_score": score,
                "improved": int(improved),
                "selection_eligible": int(selection_eligible),
                "bad_epochs": bad_epochs,
                "epoch_seconds": time.time() - epoch_t0,
                "train_seconds": train_seconds,
                "val_seconds": val_seconds,
                "backbone_phase": phase,
                "trainable_parameters": trainable_parameters,
                **{f"lr_{group['name']}": group["lr"] for group in optimizer.param_groups},
            }
            append_history(cfg.output_dir, row)
            print(
                f"epoch={epoch} train_loss={train_loss:.5f} val_loss={val_payload['loss']:.5f} "
                f"val_mean_auroc={val_summary.get('mean_auroc', float('nan')):.6f} "
                f"val_mean_auprc={val_summary.get('mean_auprc', float('nan')):.6f} "
                f"val_shd_auroc={shd_auroc:.6f} val_shd_auprc={shd_auprc:.6f} "
                f"monitor={cfg.monitor} selection_score={score:.6f} bad_epochs={bad_epochs}",
                flush=True,
            )
            if scheduler is not None:
                scheduler.step()
            completed_epochs = epoch

            if selection_eligible and epoch >= cfg.min_epochs and bad_epochs >= cfg.patience:
                print(f"Early stopping at epoch {epoch}", flush=True)
                break

        training_wall_seconds = time.perf_counter() - train_t0
        # Final evaluation on best checkpoint; validation-only is explicit.
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        _unwrap(model).load_state_dict(ckpt["model"])
        _unwrap(model).zero_grad(set_to_none=True)
        best_epoch = int(ckpt["epoch"])
        best_phase = set_training_phase(_unwrap(model), cfg, best_epoch)
        final_loaders = [("val", val_loader)]
        if cfg.evaluate_test:
            if test_loader is None:
                raise ValueError("Test evaluation requested without a test loader")
            final_loaders.append(("test", test_loader))
        for split, loader in final_loaders:
            payload = evaluate(
                model=model, loader=loader, criterion=criterion,
                device=device, pos_weight=pos_weight, use_amp=use_amp,
                num_labels=num_labels, limit_batches=cfg.limit_eval_batches,
            )
            np.save(cfg.output_dir / f"{split}_probs.npy", payload["probs"])
            np.save(cfg.output_dir / f"{split}_labels.npy", payload["labels"])
            np.save(cfg.output_dir / f"{split}_indices.npy", payload["indices"])
            metrics = compute_metrics(payload["labels"], payload["probs"], LABEL_COLUMNS)
            summary = metric_summary(metrics, LABEL_COLUMNS)
            with (cfg.output_dir / f"{split}_metrics.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["label", "auroc", "auprc", "n_valid", "n_positive", "prevalence"])
                writer.writeheader()
                for label_idx, name in enumerate(LABEL_COLUMNS):
                    target = payload["labels"][:, label_idx]
                    target = target[np.isfinite(target)]
                    writer.writerow({
                        "label": name,
                        "auroc": metrics.get(f"{name}_auroc", float("nan")),
                        "auprc": metrics.get(f"{name}_auprc", float("nan")),
                        "n_valid": len(target), "n_positive": int((target == 1).sum()),
                        "prevalence": float(target.mean()) if len(target) else float("nan"),
                    })
            write_json(cfg.output_dir / f"{split}_summary.json", {
                key: value if math.isfinite(value) else None for key, value in summary.items()
            })
            for branch in ("generalist", "specialist"):
                if f"{branch}_probs" not in payload:
                    continue
                branch_prob = payload[f"{branch}_probs"]
                np.save(cfg.output_dir / f"{split}_{branch}_probs.npy", branch_prob)
                branch_metrics = compute_metrics(payload["labels"], branch_prob, LABEL_COLUMNS)
                branch_summary = metric_summary(branch_metrics, LABEL_COLUMNS)
                write_json(cfg.output_dir / f"{split}_{branch}_summary.json", {
                    key: value if math.isfinite(value) else None for key, value in branch_summary.items()
                })
                with (cfg.output_dir / f"{split}_{branch}_metrics.csv").open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=["label", "auroc", "auprc", "n_valid", "n_positive", "prevalence"])
                    writer.writeheader()
                    for label_idx, name in enumerate(LABEL_COLUMNS):
                        target = payload["labels"][:, label_idx]
                        target = target[np.isfinite(target)]
                        writer.writerow({"label": name,
                                         "auroc": branch_metrics.get(f"{name}_auroc", float("nan")),
                                         "auprc": branch_metrics.get(f"{name}_auprc", float("nan")),
                                         "n_valid": len(target), "n_positive": int((target == 1).sum()),
                                         "prevalence": float(target.mean()) if len(target) else float("nan")})
            if payload["gate_values"]:
                np.savez(cfg.output_dir / f"{split}_gate_statistics.npz", **payload["gate_values"])
                write_json(cfg.output_dir / f"{split}_gate_summary.json", payload["gate_summary"])
            if "prediction_gate_weights" in payload:
                weights = payload["prediction_gate_weights"]
                np.save(cfg.output_dir / f"{split}_gate_weights.npy", weights)
                write_json(cfg.output_dir / f"{split}_gate_per_label_summary.json", {
                    "weight_semantics": "generalist_logit_weight; specialist weight is one minus this value",
                    "prediction_rows": len(weights),
                    "labels": {
                        name: {"mean": float(weights[:, idx].mean()), "std": float(weights[:, idx].std()),
                               "p05": float(np.percentile(weights[:, idx], 5)),
                               "p95": float(np.percentile(weights[:, idx], 95))}
                        for idx, name in enumerate(LABEL_COLUMNS)
                    },
                })
            shd_auroc = metrics.get(f"{LABEL_COLUMNS[SHD_LABEL_IDX]}_auroc", float("nan"))
            shd_auprc = metrics.get(f"{LABEL_COLUMNS[SHD_LABEL_IDX]}_auprc", float("nan"))
            print(
                f"{split}: loss={payload['loss']:.5f} "
                f"mean_auroc={summary.get('mean_auroc', float('nan')):.4f} "
                f"mean_auprc={summary.get('mean_auprc', float('nan')):.4f} "
                f"shd_auroc={shd_auroc:.4f} shd_auprc={shd_auprc:.4f}",
                flush=True,
            )

        if audit is not None:
            audit.finish(_unwrap(model), best_epoch, best_phase)
        write_json(cfg.output_dir / "resource_usage.json", {
            "training_wall_seconds": training_wall_seconds,
            "training_compute_seconds": training_compute_seconds,
            "epoch_validation_seconds": validation_seconds,
            "total_run_seconds": time.perf_counter() - run_t0,
            "completed_epochs": completed_epochs, "best_epoch": best_epoch,
            "best_phase": best_phase,
            "total_parameters": parameter_count(_unwrap(model)),
            "trainable_parameters_initial_phase": audit.initialization["trainable_parameters_initial_phase"] if audit else None,
            "trainable_parameters_max": max_trainable_parameters,
            "trainable_parameters_best_phase": parameter_count(_unwrap(model), True),
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0,
            "peak_memory_scope": "training_validation_and_runtime_audits",
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "batch_size": cfg.batch_size, "train_rows": len(train_loader.dataset), "val_rows": len(val_loader.dataset),
            "evaluate_test": cfg.evaluate_test,
            "branch_warmup_epochs": cfg.branch_warmup_epochs,
            "best_checkpoint_excludes_branch_warmup": best_epoch > cfg.branch_warmup_epochs,
        })

        # Remove last_model.pt to save disk space — best_model.pt is kept.
        if last_path.exists():
            last_path.unlink()
            print(f"Removed {last_path} (keeping best_model.pt only)", flush=True)
