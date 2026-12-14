"""Isolated, validation-only training/cache/fusion tools for specialist24.

Existing trainers and saved experiments retain their original precision recipe.
This entry uses FP32 loss/probabilities and fully resumable epoch boundaries.
"""
from __future__ import annotations

import contextlib
import copy
import csv
import fcntl
import hashlib
import json
import math
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from shd.constants import LABEL_COLUMNS
from shd.data.patient_subset import file_sha256
from shd.experiments.gs_common import (
    ProbabilityGate, assert_matched, atomic_checkpoint, build_branch, clean_json,
    branch_config, fit_gate_epoch, gate_prediction, make_datasets, metrics_for, module_gradient_audit,
    save_predictions,
)
from shd.models import ModelConfig, build_model
from shd.training.audit import parameter_count, state_digest, write_json
from shd.training.losses import extract_logits, masked_asymmetric_loss


CONDITIONS = {
    "S0": ("resnet1d", "mean_pool", (3e-4, 5e-4)),
    "S1": ("moderntcn_ecg", "mean_pool", (3e-4, 5e-4)),
    "S2": ("medformer_ecg", "mean_pool", (1e-4, 3e-4)),
    "S3": ("resnet1d", "label_query", (3e-4, 5e-4)),
    "S4": ("msconv", "mean_pool", (3e-4, 5e-4)),
    "S5": ("msconv", "label_query", (3e-4, 5e-4)),
}


class DeadlineReached(RuntimeError):
    pass


class Deadline:
    def __init__(self, timestamp=None):
        self.timestamp = timestamp
        self.signalled = False

    def check(self):
        if self.signalled or (self.timestamp is not None and time.time() >= self.timestamp):
            raise DeadlineReached("Campaign deadline or termination signal")

    def install(self):
        def stop(signum, frame):
            self.signalled = True
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def implementation_fingerprint():
    root = Path(__file__).resolve().parents[2]
    names = ["shd/experiments/specialist_architecture.py", "shd/models/builder.py",
             "shd/models/fusion.py", "shd/models/specialist_backbones.py", "shd/models/medformer.py",
             "shd/models/heads.py", "shd/models/resnet1d.py", "shd/training/losses.py"]
    return fingerprint({name: file_sha256(root / name) for name in names})


def log_json(path, value):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(clean_json(value), allow_nan=False) + "\n")


@contextlib.contextmanager
def run_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".worker.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def make_config(manifest_root, data_dir, condition, rate_index=0, seed=2026, slim=False):
    manifest_root, data_dir = Path(manifest_root).resolve(), Path(data_dir).resolve()
    backbone, head, rates = CONDITIONS[condition]
    required = {str(manifest_root / "manifests" / name): file_sha256(manifest_root / "manifests" / name)
                for name in ("T_expert_indices.npy", "T_fusion_indices.npy", "val_indices.npy", "normalization_stats.json")}
    options = {}
    if backbone in {"moderntcn_ecg", "msconv"} and slim:
        options = {"widths": [12, 24, 48], "blocks": [1, 1, 1]}
    elif backbone == "medformer_ecg" and slim:
        options = {"d_model": 64, "layers": 2, "ff_dim": 128}
    return {
        "model": {"backbone": "gl-ecg", "branch_mode": "specialist", "checkpoint": None,
                  "initialization_seed": seed, "local_backbone": backbone, "local_backbone_options": options,
                  "freeze_resnet": False, "freeze_backbone": False, "sample_zscore": False,
                  "resnet_filter_size": 16, "resnet_dropout": 0.3, "dropout": 0.3,
                  "fusion_mode": "v2", "fusion_dim": 512, "downsample_mode": "max_pool",
                  "classifier_type": head, "use_global_token": True, "use_tabular_token": True,
                  "label_query_layers": 1, "use_pos_encoding": False, "num_labels": 11,
                  "num_tabular": 6, "msd_num": 3, "use_se": True, "drop_path_prob": 0.1},
        "trainer": {"data_dir": str(data_dir), "seed": seed, "epochs": 24, "batch_size": 128,
                    "specialist_lr": rates[rate_index], "task_lr": 3e-4, "weight_decay": 5e-4,
                    "warmup_epochs": 2, "min_lr_ratio": 0.01, "num_workers": 1, "amp": True,
                    "evaluate_test": False, "progressive_unfreeze_epochs": 0},
        "experiment": {"manifest_root": str(manifest_root), "training_subset": "T_expert",
                       "required_hashes": required, "split_seed": 2026, "label_columns": LABEL_COLUMNS},
        "architecture": {"condition": condition, "rate_index": rate_index, "slim": slim,
                         "qa_rows": 0, "precision_protocol": "FP32_loss_and_sigmoid_after_cast_v1"},
    }


def validate_config(cfg):
    m, t, e = cfg["model"], cfg["trainer"], cfg["experiment"]
    if m["branch_mode"] != "specialist" or m.get("checkpoint") is not None or m["freeze_resnet"]:
        raise ValueError("Specialist must be entirely random and trainable")
    if m["num_labels"] != 11 or m["num_tabular"] != 6 or t["evaluate_test"] or t["progressive_unfreeze_epochs"]:
        raise ValueError("Eleven-label/six-tabular/validation-only contract violated")
    if e["training_subset"] != "T_expert" or e["label_columns"] != LABEL_COLUMNS:
        raise ValueError("Wrong training subset or label ordering")
    if t["seed"] != m["initialization_seed"]:
        raise ValueError("Model and training seeds differ")
    if m.get("sample_zscore") or not m["use_global_token"] or not m["use_tabular_token"]:
        raise ValueError("Specialist preprocessing/readout differs from protocol")
    for path, expected in e["required_hashes"].items():
        if file_sha256(Path(path)) != expected:
            raise ValueError(f"Changed split/statistic input: {path}")


def loaders_for(cfg):
    validate_config(cfg)
    datasets, _ = make_datasets(cfg, cfg["experiment"]["manifest_root"],
                               limit_rows=cfg["architecture"].get("qa_rows", 0))
    t = cfg["trainer"]
    result = {}
    for i, (name, ds) in enumerate(datasets.items()):
        generator = torch.Generator().manual_seed(t["seed"] + i * 10000)
        result[name] = DataLoader(ds, batch_size=t["batch_size"], shuffle=name == "train",
                                  generator=generator, num_workers=t["num_workers"],
                                  pin_memory=torch.cuda.is_available(), persistent_workers=False,
                                  **({"prefetch_factor": 1} if t["num_workers"] else {}))
    return result


def make_optimizer(model, cfg):
    t = cfg["trainer"]
    groups = []
    for group, backbone in (("specialist", True), ("task", False)):
        named = [(n, p) for n, p in model.named_parameters()
                 if p.requires_grad and n.startswith("local_branch.") == backbone]
        groups.append({"params": [p for _, p in named], "param_names": [n for n, _ in named],
                       "name": group, "lr": t[group + "_lr"]})
    if any(not g["params"] or not math.isfinite(g["lr"]) or g["lr"] <= 0 for g in groups):
        raise ValueError("Empty optimizer group or invalid learning rate")
    optimizer = torch.optim.AdamW(groups, weight_decay=t["weight_decay"])
    warmup, total, floor = t["warmup_epochs"], t["epochs"], t["min_lr_ratio"]
    def ratio(index):
        if warmup and index < warmup:
            return 0.01 + 0.99 * index / warmup
        progress = min(1.0, max(0.0, (index - warmup) / max(1, total - 1 - warmup)))
        return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2
    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, ratio)


def capture_rng(loaders):
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "loaders": {k: v.generator.get_state() for k, v in loaders.items()}}


def restore_rng(state, loaders):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])
    for k, value in state["loaders"].items():
        loaders[k].generator.set_state(value.cpu())


def autocast_for(device, enabled):
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device.type, dtype=dtype, enabled=enabled and device.type == "cuda")


@torch.no_grad()
def predict_fp32(model, loader, device, *, amp=True, deadline=None):
    model.eval()
    parts = {k: [] for k in ("indices", "labels", "tabular", "logits", "probs")}
    for indices, wave, labels, tab in loader:
        if deadline:
            deadline.check()
        with autocast_for(device, amp):
            logits = extract_logits(model((wave.to(device), tab.to(device))))
        logits = logits.float()
        probs = logits.sigmoid()
        if logits.shape != labels.shape or logits.shape[1] != 11 or not torch.isfinite(logits).all():
            raise ValueError("Invalid eleven-label logits")
        for key, value in {"indices": indices, "labels": labels, "tabular": tab,
                           "logits": logits, "probs": probs}.items():
            parts[key].append(value.cpu().numpy())
    result = {k: np.concatenate(v) for k, v in parts.items()}
    order = np.argsort(result["indices"])
    if len(np.unique(result["indices"])) != len(order):
        raise ValueError("Duplicate prediction rows")
    return {k: v[order] for k, v in result.items()}


def validation_score(payload, strict=True):
    summary = metrics_for(payload["labels"], payload["probs"])
    scores = [summary[f"{x}_auprc"] for x in LABEL_COLUMNS]
    if strict and not np.isfinite(scores).all():
        raise ValueError("Full validation must provide all eleven label metrics")
    if not math.isfinite(summary["mean_auprc"]):
        raise ValueError("No finite validation score")
    return summary


def save_payload(out, split, payload, manifest_root):
    for key, value in payload.items():
        np.save(out / f"{split}_{key}.npy", value)
    # IDs are looked up only from train/validation row maps, never test files.
    row_map = Path(manifest_root) / "manifests" / ("val_row_map.csv" if split == "val" else "train_row_map.csv")
    if row_map.exists():
        import pandas as pd
        table = pd.read_csv(row_map).set_index("row_index_in_split")
        table.loc[payload["indices"]].to_csv(out / f"{split}_sample_ids.csv")
    if split == "val":
        save_predictions(out, payload)


def train_specialist(cfg, out, *, stop_epoch=24, resume=False, device="cuda:0", deadline=None):
    """Pause/resume on completed epochs; scheduler always has full horizon."""
    out, device = Path(out), torch.device(device)
    deadline = deadline or Deadline()
    with run_lock(out):
        validate_config(cfg)
        seed_all(cfg["trainer"]["seed"])
        model = build_model(ModelConfig.from_dict(cfg["model"])).to(device)
        if device.type == "cuda":
            # Reset only after .to() has initialized the CUDA device context.
            torch.cuda.reset_peak_memory_stats(device)
        loaders = loaders_for(cfg)
        optimizer, scheduler = make_optimizer(model, cfg)
        scaler = torch.amp.GradScaler("cuda", enabled=cfg["trainer"]["amp"] and device.type == "cuda")
        last = out / "last_model.pt"
        signature = fingerprint(cfg)
        state = {"epoch": 0, "best_score": -math.inf, "best_epoch": 0, "elapsed_seconds": 0.0,
                 "peak_allocated_gib": 0.0, "peak_reserved_gib": 0.0}
        if resume:
            saved = torch.load(last, map_location=device, weights_only=False)
            if saved["config_fingerprint"] != signature:
                raise ValueError("Resume configuration changed")
            if saved["implementation_fingerprint"] != implementation_fingerprint():
                raise ValueError("Implementation changed since checkpoint creation")
            model.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            scaler.load_state_dict(saved["scaler"])
            restore_rng(saved["rng_state"], loaders)
            state = {k: saved[k] for k in state}
        elif last.exists():
            raise FileExistsError("Existing training state; use --resume or a new output directory")
        else:
            write_json(out / "resolved_config.json", cfg)
            write_json(out / "initialization_audit.json", {
                "initialization": "random", "pretrained_specialist_weights": False,
                "backbone_sha256": state_digest(model.local_branch.state_dict()),
                "component_seeds": model.component_initialization_seeds,
                "parameters": parameter_count(model), "trainable_parameters": parameter_count(model, True),
                "optimizer_groups": [{k: v for k, v in g.items() if k != "params"} for g in optimizer.param_groups],
            })
        started, prior_elapsed = time.perf_counter(), state["elapsed_seconds"]

        def checkpoint():
            if device.type == "cuda":
                state["peak_allocated_gib"] = max(state["peak_allocated_gib"], torch.cuda.max_memory_allocated(device) / 2**30)
                state["peak_reserved_gib"] = max(state["peak_reserved_gib"], torch.cuda.max_memory_reserved(device) / 2**30)
            return {**state, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "rng_state": capture_rng(loaders), "config_fingerprint": signature,
                    "implementation_fingerprint": implementation_fingerprint(),
                    "label_columns": LABEL_COLUMNS, "model_config": cfg["model"],
                    }
        if not resume:
            atomic_checkpoint(last, checkpoint())
        try:
            for epoch in range(state["epoch"] + 1, min(stop_epoch, cfg["trainer"]["epochs"]) + 1):
                deadline.check()
                model.train()
                training_start, count, loss_sum = time.perf_counter(), 0, 0.0
                lrs = {g["name"]: g["lr"] for g in optimizer.param_groups}
                for step, (_, wave, labels, tab) in enumerate(loaders["train"], 1):
                    deadline.check()
                    optimizer.zero_grad(set_to_none=True)
                    with autocast_for(device, cfg["trainer"]["amp"]):
                        logits = extract_logits(model((wave.to(device), tab.to(device))))
                    loss = masked_asymmetric_loss(logits.float(), labels.to(device).float())
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Nonfinite loss epoch {epoch} batch {step}")
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    if step == 1:
                        audit = module_gradient_audit({"S": model})
                        log_json(out / "gradient_audit.jsonl", {"epoch": epoch, "modules": audit})
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    scaler.step(optimizer)
                    scaler.update()
                    loss_sum += float(loss.detach()) * len(wave)
                    count += len(wave)
                    if step % 25 == 0:
                        print(f"epoch={epoch} step={step}/{len(loaders['train'])} loss={loss_sum/count:.5f}", flush=True)
                train_seconds = time.perf_counter() - training_start
                val_start = time.perf_counter()
                payload = predict_fp32(model, loaders["val"], device, amp=cfg["trainer"]["amp"], deadline=deadline)
                summary = validation_score(payload, strict=not cfg["architecture"].get("qa_rows"))
                val_seconds = time.perf_counter() - val_start
                improved = summary["mean_auprc"] > state["best_score"]
                state["epoch"] = epoch
                if improved:
                    state.update(best_score=summary["mean_auprc"], best_epoch=epoch)
                # Save the *next epoch's* scheduler state, before RNG capture.
                scheduler.step()
                state["elapsed_seconds"] = prior_elapsed + time.perf_counter() - started
                value = checkpoint()
                atomic_checkpoint(last, value)
                if improved:
                    atomic_checkpoint(out / "best_model.pt", value)
                    save_payload(out, "val", payload, cfg["experiment"]["manifest_root"])
                record = {"epoch": epoch, "train_loss": loss_sum / count, "train_seconds": train_seconds,
                          "val_seconds": val_seconds, "val_mean_auprc": summary["mean_auprc"],
                          "best_score": state["best_score"], "best_epoch": state["best_epoch"],
                          **{f"lr_{k}": v for k, v in lrs.items()}}
                log_json(out / "history.jsonl", record)
                print(json.dumps(record), flush=True)
        except DeadlineReached:
            write_json(out / "interruption.json", {"status": "deadline_exceeded", "last_completed_epoch": state["epoch"],
                       "resume_from": str(last), "partial_epoch_updates_discarded_on_resume": True,
                       "attempt_seconds": time.perf_counter() - started})
            raise
        state["elapsed_seconds"] = prior_elapsed + time.perf_counter() - started
        write_json(out / "training_summary.json", clean_json({**state,
            "status": "completed" if state["epoch"] == cfg["trainer"]["epochs"] else "paused",
            "qa_only": bool(cfg["architecture"].get("qa_rows")), "test_evaluated": False,
            "parameters": parameter_count(model), "trainable_parameters": parameter_count(model, True)} ))
        return state


def cache_hashes(out):
    return {f"{split}_{key}.npy": file_sha256(out / f"{split}_{key}.npy")
            for split in ("val", "fusion") for key in ("indices", "labels", "tabular", "logits", "probs")}


def cache_specialist(cfg, out, *, device="cuda:0", deadline=None):
    out, device = Path(out), torch.device(device)
    validate_config(cfg)
    model = build_model(ModelConfig.from_dict(cfg["model"]))
    checkpoint = out / "best_model.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved["config_fingerprint"] != fingerprint(cfg) or saved["implementation_fingerprint"] != implementation_fingerprint():
        raise ValueError("Specialist checkpoint configuration or implementation mismatch")
    model.load_state_dict(saved["model"], strict=True)
    model.to(device).eval()
    model.requires_grad_(False)
    initial = state_digest(model.state_dict())
    for split, loader in loaders_for(cfg).items():
        if split != "train":
            payload = predict_fp32(model, loader, device, amp=cfg["trainer"]["amp"], deadline=deadline)
            save_payload(out, split, payload, cfg["experiment"]["manifest_root"])
    if state_digest(model.state_dict()) != initial:
        raise RuntimeError("Specialist state changed during cache inference")
    write_json(out / "cache_provenance.json", {"checkpoint_sha256": file_sha256(checkpoint),
        "precision": "sigmoid(logits.float())", "fit_subset": "T_expert", "frozen_state_sha256": initial,
        "config_fingerprint": fingerprint(cfg), "required_hashes": cfg["experiment"]["required_hashes"],
        "seed": cfg["trainer"]["seed"], "cache_sha256": cache_hashes(out),
        "qa_only": bool(cfg["architecture"].get("qa_rows"))})


def cache_generalist(reference, specialist_cfg, out, *, device="cuda:0", deadline=None):
    out, device = Path(out), torch.device(device)
    out.mkdir(parents=True, exist_ok=True)
    validate_config(specialist_cfg)
    for key in ("config", "checkpoint"):
        if reference.get(key + "_sha256") and file_sha256(Path(reference[key])) != reference[key + "_sha256"]:
            raise ValueError(f"Generalist {key} changed since preparation")
    original_cfg = branch_config(reference)
    m, t, e = original_cfg["model"], original_cfg["trainer"], original_cfg["experiment"]
    if m["branch_mode"] != "generalist" or not m["freeze_backbone"] or t["progressive_unfreeze_epochs"]:
        raise ValueError("G reference is not a permanently frozen generalist")
    if t["seed"] != specialist_cfg["trainer"]["seed"] or e["training_subset"] != "T_expert":
        raise ValueError("Generalist seed or training subset mismatch")
    if Path(t["data_dir"]).resolve() != Path(specialist_cfg["trainer"]["data_dir"]).resolve():
        raise ValueError("Generalist data source mismatch")
    if not m.get("checkpoint") or not Path(m["checkpoint"]).is_file():
        raise ValueError("Original pretrained checkpoint must be explicitly available")
    for path, digest in specialist_cfg["experiment"]["required_hashes"].items():
        if e["required_hashes"].get(path) != digest:
            raise ValueError("Generalist split/statistic fingerprint mismatch")
    model = build_branch(original_cfg)
    original_digest = state_digest(model.ecgfounder.state_dict())
    load_report = model.ecgfounder.pretrained_load_report
    model.load_state_dict(torch.load(reference["checkpoint"], map_location="cpu", weights_only=False)["model"], strict=True)
    if state_digest(model.ecgfounder.state_dict()) != original_digest:
        raise ValueError("G backbone differs from original pretrained initialization")
    model.requires_grad_(False).to(device).eval()
    whole_digest = state_digest(model.state_dict())
    for split, loader in loaders_for(specialist_cfg).items():
        if split != "train":
            payload = predict_fp32(model, loader, device, amp=True, deadline=deadline)
            save_payload(out, split, payload, specialist_cfg["experiment"]["manifest_root"])
    if state_digest(model.state_dict()) != whole_digest:
        raise RuntimeError("Generalist state changed during inference")
    write_json(out / "resolved_config.json", original_cfg)
    write_json(out / "cache_provenance.json", {"checkpoint_sha256": file_sha256(Path(reference["checkpoint"])),
        "original_pretrained_sha256": file_sha256(Path(m["checkpoint"])), "pretrained_load_report": load_report,
        "original_backbone_matches": True, "backbone_sha256": original_digest,
        "frozen_state_sha256": whole_digest, "precision": "sigmoid(logits.float())", "fit_subset": "T_expert",
        "required_hashes": specialist_cfg["experiment"]["required_hashes"],
        "seed": specialist_cfg["trainer"]["seed"], "parameters": parameter_count(model),
        "cache_sha256": cache_hashes(out),
        "qa_only": bool(specialist_cfg["architecture"].get("qa_rows"))})


def read_cache(folder, split):
    folder = Path(folder)
    provenance = json.loads((folder / "cache_provenance.json").read_text())
    if provenance["precision"] != "sigmoid(logits.float())" or provenance["fit_subset"] != "T_expert":
        raise ValueError("Cache precision or training subset mismatch")
    for key in ("indices", "labels", "tabular", "logits", "probs"):
        name = f"{split}_{key}.npy"
        if file_sha256(folder / name) != provenance["cache_sha256"][name]:
            raise ValueError(f"Cache integrity failure: {folder / name}")
    value = {k: np.load(folder / f"{split}_{k}.npy") for k in ("indices", "labels", "tabular", "logits", "probs")}
    if value["probs"].dtype != np.float32 or not np.isfinite(value["probs"]).all():
        raise ValueError("Nonfinite or non-FP32 probabilities")
    return value, provenance


def fuse_cached(g_folder, s_folder, out, *, seed=2026, deadline=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    caches = {}
    for split in ("fusion", "val"):
        g, gp = read_cache(g_folder, split)
        s, sp = read_cache(s_folder, split)
        assert_matched(g, s)
        if gp["required_hashes"] != sp["required_hashes"] or gp["qa_only"] != sp["qa_only"] or gp["seed"] != sp["seed"] or sp["seed"] != seed:
            raise ValueError("Cache dataset or QA status mismatch")
        caches[split] = {"G": g, "S": s}
    seed_all(seed)
    v, f = caches["val"], caches["fusion"]
    equal = (v["G"]["probs"] + v["S"]["probs"]) * 0.5
    equal_out, gate_out = out / "F0", out / "F1"
    equal_out.mkdir(exist_ok=True)
    gate_out.mkdir(exist_ok=True)
    save_predictions(equal_out, v["S"], equal)
    atomic_checkpoint(equal_out / "best_model.pt", {"type": "equal_probability", "G": str(g_folder), "S": str(s_folder)})
    gate = ProbabilityGate("label")
    optimizer = torch.optim.AdamW(gate.parameters(), lr=1e-2, weight_decay=0)
    best, bad, best_epoch = -math.inf, 0, 0
    for epoch in range(101):
        if deadline:
            deadline.check()
        loss = None
        if epoch:
            loss = fit_gate_epoch(gate, optimizer, f["G"]["probs"], f["S"]["probs"],
                                  f["S"]["tabular"], f["S"]["labels"], seed=seed + epoch)
        probs, alpha = gate_prediction(gate, v["G"]["probs"], v["S"]["probs"], v["S"]["tabular"])
        score = validation_score({"labels": v["S"]["labels"], "probs": probs}, strict=not sp["qa_only"])["mean_auprc"]
        if score > best:
            best, bad, best_epoch = score, 0, epoch
            save_predictions(gate_out, v["S"], probs)
            np.save(gate_out / "val_gate_weights.npy", alpha)
            atomic_checkpoint(gate_out / "best_model.pt", {"gate_state": gate.state_dict(), "epoch": epoch,
                              "optimizer": optimizer.state_dict(), "G": str(g_folder), "S": str(s_folder)})
        elif epoch:
            bad += 1
        gradient_norm = math.sqrt(sum(float(p.grad.square().sum()) for p in gate.parameters() if p.grad is not None))
        if not math.isfinite(gradient_norm):
            raise RuntimeError("Nonfinite gate gradient")
        log_json(gate_out / "history.jsonl", {"epoch": epoch, "loss": loss, "val_mean_auprc": score,
                 "gate_gradient_l2": gradient_norm})
        if epoch >= 10 and bad >= 10:
            break
    write_json(out / "implementation_audit.json", {"passed": True, "gate_fit_subset": "T_fusion",
        "expert_updates": 0, "gate_parameters": 11, "gate_lr": 0.01, "best_epoch": best_epoch,
        "qa_only": sp["qa_only"], "test_evaluated": False,
        "G_cache_sha256": file_sha256(Path(g_folder) / "cache_provenance.json"),
        "S_cache_sha256": file_sha256(Path(s_folder) / "cache_provenance.json")})


def select_conditions(records, count=4):
    """Prespecified promotion, including paired controls; no method-name preference."""
    best = {}
    for item in records:
        if item.get("qa_only") or item.get("epoch") != 12 or not math.isfinite(item["best_score"]):
            continue
        condition = item["condition"]
        if condition not in best or (-item["best_score"], item["lr"]) < (-best[condition]["best_score"], best[condition]["lr"]):
            best[condition] = item
    if "S0" not in best:
        raise ValueError("The matched S0 reference did not complete screening")
    rank = sorted((x for x in best if x != "S0"), key=lambda x: (-best[x]["best_score"], x))
    if not rank:
        raise ValueError("No new specialist completed screening")
    chosen = ["S0", rank[0]]
    pair = {"S1": "S4", "S3": "S0", "S4": "S5", "S5": "S4"}.get(rank[0])
    if pair in best and pair not in chosen:
        chosen.append(pair)
    for item in rank:
        if item not in chosen:
            chosen.append(item)
        if len(chosen) >= count:
            break
    return [best[x] for x in chosen[:count]]


def profile_specialist(cfg, out, *, device="cuda:0", batches=40, deadline=None):
    """Discarded real-data benchmark. Does not compute validation metrics."""
    out, device = Path(out), torch.device(device)
    out.mkdir(parents=True, exist_ok=True)
    seed_all(cfg["trainer"]["seed"])
    model = build_model(ModelConfig.from_dict(cfg["model"])).to(device)
    optimizer, _ = make_optimizer(model, cfg)
    loaders = loaders_for(cfg)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    model.train()
    times = []
    iterator = iter(loaders["train"])
    for step in range(min(batches + 5, len(loaders["train"]))):
        if deadline:
            deadline.check()
        sync()
        start = time.perf_counter()
        _, wave, labels, tab = next(iterator)
        optimizer.zero_grad(set_to_none=True)
        with autocast_for(device, cfg["trainer"]["amp"]):
            logits = extract_logits(model((wave.to(device), tab.to(device))))
        loss = masked_asymmetric_loss(logits.float(), labels.to(device).float())
        loss.backward()
        if step == 0:
            module_gradient_audit({"S": model})
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        sync()
        if step >= 5:
            times.append(time.perf_counter() - start)
    if not times:
        raise ValueError("Profile requires at least six batches")
    sync()
    start = time.perf_counter()
    predict_fp32(model, loaders["val"], device, amp=cfg["trainer"]["amp"], deadline=deadline)
    sync()
    val_seconds = time.perf_counter() - start
    start = time.perf_counter()
    scratch = out / "discarded_benchmark.pt"
    atomic_checkpoint(scratch, {"model": model.state_dict(), "optimizer": optimizer.state_dict()})
    io_seconds = time.perf_counter() - start
    scratch.unlink()
    epoch_seconds = float(np.quantile(times, 0.9)) * len(loaders["train"]) + val_seconds + 2 * io_seconds
    result = {"condition": cfg["architecture"]["condition"], "slim": cfg["architecture"]["slim"],
              "config_fingerprint": fingerprint(cfg), "parameters": parameter_count(model),
              "batch_p90_seconds": float(np.quantile(times, 0.9)), "val_seconds": val_seconds,
              "checkpoint_seconds": io_seconds, "estimated_epoch_seconds": epoch_seconds,
              "estimated_24epoch_hours_with_margin": epoch_seconds * 24 * 1.25 / 3600,
              "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0,
              "validation_metrics_computed": False, "model_states_discarded": True}
    write_json(out / "profile.json", result)
    return result


def audit_patient_partitions(cfg):
    import pandas as pd
    root = Path(cfg["experiment"]["manifest_root"]) / "manifests"
    train = pd.read_csv(root / "train_row_map.csv").set_index("row_index_in_split")
    val = pd.read_csv(root / "val_row_map.csv").set_index("row_index_in_split")
    expert = np.load(root / "T_expert_indices.npy")
    fusion = np.load(root / "T_fusion_indices.npy")
    val_indices = np.load(root / "val_indices.npy")
    sets = {"expert": set(train.loc[expert, "subject_id"]),
            "fusion": set(train.loc[fusion, "subject_id"]), "val": set(val.loc[val_indices, "subject_id"])}
    if sets["expert"] & sets["fusion"] or sets["expert"] & sets["val"] or sets["fusion"] & sets["val"]:
        raise ValueError("Patient leakage between partitions")
    if len(sets["val"]) != len(val_indices) or len(np.intersect1d(expert, fusion)):
        raise ValueError("Validation not one ECG per patient or training row overlap")
    if any(len(np.unique(x)) != len(x) for x in (expert, fusion, val_indices)):
        raise ValueError("Duplicated split rows")
    from shd.data.dataset import load_split_array
    shapes = {}
    for split in ("train", "val"):
        wave = load_split_array(Path(cfg["trainer"]["data_dir"]), split, "waveforms", mmap=True)
        tab = load_split_array(Path(cfg["trainer"]["data_dir"]), split, "tabular_features", mmap=True)
        labels = load_split_array(Path(cfg["trainer"]["data_dir"]), split, "labels", mmap=True)
        if wave.shape[1:] != (1, 5000, 12) or tab.shape != (len(wave), 6) or labels.shape != (len(wave), 11):
            raise ValueError(f"Input shapes violate protocol in {split}")
        known = labels[np.isfinite(labels)]
        if not np.isin(known, [0, 1]).all():
            raise ValueError("Labels must be binary or missing")
        shapes[split] = {"waveform": list(wave.shape), "tabular": list(tab.shape), "labels": list(labels.shape)}
    return {"passed": True, "patients": {k: len(v) for k, v in sets.items()},
            "ecgs": {"expert": len(expert), "fusion": len(fusion), "val": len(val_indices)}, "shapes": shapes}
