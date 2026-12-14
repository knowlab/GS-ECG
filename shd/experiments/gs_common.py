"""Shared full-branch generalist/specialist training and prediction utilities."""
from __future__ import annotations

import copy
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from shd.constants import LABEL_COLUMNS
from shd.data.patient_subset import PatientIndexedDataset, file_sha256
from shd.models import ModelConfig, build_model
from shd.training.audit import parameter_count, state_digest, write_json
from shd.training.losses import extract_logits, masked_asymmetric_loss, masked_bce_with_logits
from shd.training.metrics import compute_metrics, metric_summary


class NoTabularDataset(PatientIndexedDataset):
    def __getitem__(self, index):
        row, wave, label, tab = super().__getitem__(index)
        return row, wave, label, tab[:0]

    def __getitems__(self, indices):
        return [(row, wave, label, tab[:0]) for row, wave, label, tab in super().__getitems__(indices)]


class ProbabilityGate(nn.Module):
    def __init__(self, mode="label", tabular_dim=6):
        super().__init__()
        if mode not in {"scalar", "label", "conditional"}:
            raise ValueError(mode)
        self.mode, self.tabular_dim = mode, tabular_dim
        self.w = nn.Parameter(torch.zeros(1 if mode == "scalar" else 11))
        self.register_buffer("prior", torch.full((11,), 0.5))
        if mode == "conditional":
            self.fc1 = nn.Linear(33 + tabular_dim, 16)
            self.fc2 = nn.Linear(16, 11, bias=False)
            nn.init.zeros_(self.fc2.weight)
            self.dropout = nn.Dropout(0.1)

    def alpha(self, pg, ps, tab):
        offset = 0
        if self.mode == "conditional":
            features = torch.cat((pg, ps, (pg - ps).abs(), tab), dim=1)
            offset = self.fc2(self.dropout(torch.nn.functional.gelu(self.fc1(features))))
        return torch.sigmoid(self.w + offset).expand_as(pg)

    def forward(self, pg, ps, tab):
        alpha = self.alpha(pg, ps, tab)
        return alpha * pg + (1 - alpha) * ps, alpha


def probability_logits(p):
    return torch.logit(p.float().clamp(1e-6, 1 - 1e-6))


def classification_loss(logits, labels, loss="asl", pos_weight=None):
    if loss == "asl":
        return masked_asymmetric_loss(logits, labels, gamma_pos=0, gamma_neg=4, clip=0.05)
    if loss == "bce":
        return masked_bce_with_logits(logits, labels, pos_weight=pos_weight)
    raise ValueError(loss)


def clean_json(value):
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def metrics_for(labels, probs):
    return metric_summary(compute_metrics(labels, probs, LABEL_COLUMNS), LABEL_COLUMNS)


def score(labels, probs):
    result = metrics_for(labels, probs)["mean_auprc"]
    if not math.isfinite(result):
        raise RuntimeError("Nonfinite validation mean AUPRC")
    return result


def save_predictions(folder, payload, probs=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    p = payload["probs"] if probs is None else probs
    y, indices = payload["labels"], payload["indices"]
    if p.shape != y.shape or p.shape[1] != 11 or not np.isfinite(p).all():
        raise ValueError("Invalid eleven-label prediction array")
    if len(indices) != len(np.unique(indices)) or np.any(indices[1:] < indices[:-1]):
        raise ValueError("Prediction rows must be unique and sorted")
    for key, value in (("probs", p), ("labels", y), ("indices", indices)):
        np.save(folder / f"val_{key}.npy", value)
    summary = metrics_for(y, p)
    write_json(folder / "val_summary.json", clean_json(summary))
    with (folder / "val_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "auroc", "auprc", "n_valid", "n_positive", "prevalence"])
        writer.writeheader()
        for k, name in enumerate(LABEL_COLUMNS):
            target = y[:, k][np.isfinite(y[:, k])]
            writer.writerow({"label": name, "auroc": summary[f"{name}_auroc"],
                "auprc": summary[f"{name}_auprc"], "n_valid": len(target),
                "n_positive": int((target == 1).sum()), "prevalence": float(target.mean()) if len(target) else None})
    with (folder / "val_predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row_index_in_split", *[f"label_{x}" for x in LABEL_COLUMNS], *[f"prob_{x}" for x in LABEL_COLUMNS]])
        writer.writerows([int(index), *label.tolist(), *prob.tolist()] for index, label, prob in zip(indices, y, p))
    return summary


def atomic_checkpoint(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def branch_config(reference):
    import yaml
    path = Path(reference["config"])
    return json.loads(path.read_text()) if path.suffix == ".json" else yaml.safe_load(path.read_text())


def build_branch(config, *, restore=None):
    cfg = ModelConfig.from_dict(config["model"])
    model = build_model(cfg)
    if config.get("workflow", {}).get("no_tabular", False):
        assert not cfg.use_tabular_token and cfg.num_tabular == 0
        # The existing factory allocates this projection even when the token
        # is disabled. Remove its unused bias so optimizer/gradient audits only
        # contain modules that contribute to the ECG-only prediction path.
        model.tabular_proj = None
    if config.get("workflow", {}).get("random_founder", False):
        from net1d import Net1D
        with torch.random.fork_rng():
            torch.manual_seed(int(config["trainer"]["seed"]) + 30000)
            net = Net1D(in_channels=12, base_filters=64, ratio=1,
                filter_list=[64, 160, 160, 400, 400, 1024, 1024],
                m_blocks_list=[2, 2, 2, 3, 3, 4, 4], kernel_size=16,
                stride=2, groups_width=16, verbose=False, use_bn=False, use_do=False, n_classes=1)
        net.dense = nn.Identity()
        net.requires_grad_(False)
        model.ecgfounder.net = net
        model.ecgfounder.permanently_frozen = True
        model.ecgfounder.pretrained_load_report = {"initialization": "random_frozen_control",
            "pretrained_weights_used": False, "seed": int(config["trainer"]["seed"]) + 30000}
    if restore:
        checkpoint = torch.load(restore, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"], strict=True)
    return model


def make_datasets(config, manifest_root, *, limit_rows=0):
    root = Path(manifest_root)
    stats = json.loads((root / "manifests/normalization_stats.json").read_text())
    no_tab = config.get("workflow", {}).get("no_tabular", False)
    dataset_cls = NoTabularDataset if no_tab else PatientIndexedDataset
    data = Path(config["trainer"]["data_dir"])
    subset = config["experiment"]["training_subset"]
    out = {}
    for name, file, split in (("train", subset, "train"), ("fusion", "T_fusion", "train"), ("val", "val", "val")):
        indices = np.load(root / "manifests" / f"{file}_indices.npy")
        if limit_rows:
            indices = indices[:limit_rows]
        out[name] = dataset_cls(data, split, stats, indices)
    return out, stats


def normalized_tabular(config, indices, split):
    stats = json.loads(Path(config["experiment"]["normalization_stats"]).read_text())
    if config.get("workflow", {}).get("no_tabular", False):
        return np.empty((len(indices), 0), dtype=np.float32)
    raw = np.load(Path(config["trainer"]["data_dir"]) / f"MIMIC_SHD_{split}_tabular_features.npy", mmap_mode="r")[indices]
    median, mean, std = (np.asarray(stats[key], np.float32) for key in ("tabular_median", "tabular_mean", "tabular_std"))
    return ((np.where(np.isnan(raw), median, raw) - mean) / std).astype(np.float32)


def cached_predictions(reference, split="val"):
    folder = Path(reference["folder"])
    result = {key: np.load(folder / f"{split}_{key}.npy") for key in ("probs", "labels", "indices")}
    result["tabular"] = normalized_tabular(branch_config(reference), result["indices"], "val" if split == "val" else "train")
    return result


def assert_matched(a, b):
    np.testing.assert_array_equal(a["indices"], b["indices"])
    np.testing.assert_equal(a["labels"], b["labels"])
    np.testing.assert_allclose(a["tabular"], b["tabular"], rtol=0, atol=0)


@torch.no_grad()
def predict(models, loader, device, *, amp=True, limit_batches=0, return_logits=False):
    for model in models.values():
        model.eval()
    parts = {"indices": [], "labels": [], "tabular": [], **{name: [] for name in models}}
    if return_logits:
        parts.update({f"{name}_logits": [] for name in models})
    for step, (indices, wave, labels, tab) in enumerate(loader, 1):
        if limit_batches and step > limit_batches:
            break
        wave, tab_gpu = wave.to(device, non_blocking=True), tab.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                            enabled=amp and device.type == "cuda"):
            logits = {name: extract_logits(model((wave, tab_gpu))) for name, model in models.items()}
        parts["indices"].append(indices.numpy())
        parts["labels"].append(labels.numpy())
        parts["tabular"].append(tab.numpy())
        for name, output in logits.items():
            prob = torch.sigmoid(output).float().cpu().numpy()
            if not np.isfinite(prob).all():
                raise RuntimeError("Nonfinite model prediction")
            parts[name].append(prob)
            if return_logits:
                parts[f"{name}_logits"].append(output.float().cpu().numpy())
    combined = {name: np.concatenate(values) for name, values in parts.items()}
    order = np.argsort(combined["indices"])
    return {name: value[order] for name, value in combined.items()}


def gate_prediction(gate, pg, ps, tab, batch_size=1024):
    gate.eval()
    device = next(gate.parameters()).device
    values, weights = [], []
    with torch.no_grad():
        for start in range(0, len(pg), batch_size):
            args = [torch.as_tensor(x[start:start + batch_size], dtype=torch.float32, device=device) for x in (pg, ps, tab)]
            p, alpha = gate(*args)
            values.append(p.cpu().numpy())
            weights.append(alpha.cpu().numpy())
    return np.concatenate(values), np.concatenate(weights)


def fit_gate_epoch(gate, optimizer, pg, ps, tab, labels, *, seed, loss="asl", pos_weight=None):
    gate.train()
    device = next(gate.parameters()).device
    generator = np.random.default_rng(seed)
    order = generator.permutation(len(pg))
    total, count = 0., 0
    for start in range(0, len(order), 1024):
        ids = order[start:start + 1024]
        values = [torch.as_tensor(x[ids], dtype=torch.float32, device=device) for x in (pg, ps, tab, labels)]
        optimizer.zero_grad(set_to_none=True)
        p, alpha = gate(*values[:3])
        objective = classification_loss(probability_logits(p), values[3], loss,
            torch.as_tensor(pos_weight, dtype=torch.float32, device=device) if pos_weight is not None else None)
        objective = objective + 1e-3 * (alpha - gate.prior).square().mean()
        if not torch.isfinite(objective):
            raise RuntimeError("Nonfinite gate loss")
        objective.backward()
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in gate.parameters()):
            raise RuntimeError("Invalid gate gradient")
        optimizer.step()
        total += float(objective.detach()) * len(ids)
        count += len(ids)
    return total / count


def module_gradient_audit(models):
    result = {}
    for branch, model in models.items():
        result[branch] = {}
        for name in ("ecgfounder", "local_branch", "ecg_proj", "resnet_proj", "global_proj", "tabular_proj", "fusion_norm", "head"):
            module = getattr(model, name, None)
            if module is None:
                continue
            trainable = parameter_count(module, True)
            gradients = [p.grad for p in module.parameters() if p.grad is not None]
            norm = math.sqrt(sum(float(g.detach().float().square().sum()) for g in gradients))
            if trainable and (not math.isfinite(norm) or norm <= 0):
                raise RuntimeError(f"Missing/nonfinite gradient in {branch}.{name}")
            if not trainable and gradients:
                raise RuntimeError(f"Frozen module received gradient: {branch}.{name}")
            result[branch][name] = {"trainable_parameters": trainable, "gradient_l2": norm}
    return result


def clip_expert_gradients(models, max_norm=1.0):
    """Keep one branch's gradient magnitude from rescaling the other branch."""
    return {name: torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                max_norm, error_if_nonfinite=True) for name, model in models.items()
            if any(p.requires_grad for p in model.parameters())}
