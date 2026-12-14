"""Source-isolated EchoNext-Mini A/B/C/D experiment implementation.

Uses official patient splits, a patient-stratified training-only fusion holdout,
bounded waveform reads, and FP32 loss/sigmoid after BF16 CUDA forwards.
"""
from __future__ import annotations

import contextlib
import csv
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from echonext_mini_baselines.constants import LABEL_COLUMNS, TABULAR_COLUMNS
from echonext_mini_baselines.metrics import compute_metrics, metric_summary
from shd.data.patient_subset import file_sha256, multilabel_patient_partition
from shd.models import ModelConfig
from shd.models.specialist_next import build_next_model
from shd.training.audit import parameter_count, state_digest
from shd.training.losses import extract_logits, masked_asymmetric_loss
from shd.training.trainer import TrainerConfig, _build_optimizer, _ratio_cosine_scheduler

SEEDS = (2026, 2027, 2028)
TITLES = {"A": "ECGFounder-Frozen + projection and task head", "B": "ECGFounder-FT + task head",
          "C": "Standalone DGRNet specialist", "D": "G+S fusion (frozen G + S with per-label calibration)", "F0": "Equal average of G and S"}
STOP = False


def now():
    return datetime.now(ZoneInfo("Europe/London")).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def rows_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def checkpoint(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


@contextlib.contextmanager
def run_lock(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".worker.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


class YieldWorker(Exception):
    pass


def install_stop_handler():
    def handle(_signum, _frame):
        global STOP
        STOP = True
    signal.signal(signal.SIGTERM, handle)
    signal.signal(signal.SIGINT, handle)


def check_stop():
    if STOP:
        raise YieldWorker("Yield requested; resume from last complete epoch")


class BoundedNpy:
    """Read individual array rows without accumulating mmap resident pages."""
    def __init__(self, path):
        self.path = str(path)
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        assert array.flags.c_contiguous
        self.shape, self.dtype, self.offset = array.shape, array.dtype, array.offset
        self.row_bytes = int(np.prod(array.shape[1:])) * self.dtype.itemsize
        self.fd = None
        del array

    def take(self, indices):
        if self.fd is None:
            self.fd = os.open(self.path, os.O_RDONLY)
        rows = []
        for index in indices:
            if not 0 <= int(index) < self.shape[0]:
                raise IndexError(index)
            payload = os.pread(self.fd, self.row_bytes, self.offset + int(index) * self.row_bytes)
            if len(payload) != self.row_bytes:
                raise OSError("Short waveform read")
            rows.append(np.frombuffer(payload, dtype=self.dtype).reshape(self.shape[1:]).astype(np.float32))
        return np.stack(rows)

    def __getstate__(self):
        return {**self.__dict__, "fd": None}

    def __del__(self):
        if getattr(self, "fd", None) is not None:
            os.close(self.fd)


class EchoSubset(Dataset):
    def __init__(self, root, split, *, allow_test=False, limit=0):
        self.root, self.split = Path(root), split
        if split == "test" and not allow_test:
            raise ValueError("Test waveform access requires a locked evaluation job")
        if split not in {"expert", "fusion", "val", "test"}:
            raise ValueError(split)
        cfg = read(self.root / "campaign.json")
        original = "train" if split in {"expert", "fusion"} else split
        self.waveforms = BoundedNpy(Path(cfg["data_dir"]) / f"EchoNext_{original}_waveforms.npy")
        self.rows = np.load(self.root / f"manifests/{split}_indices.npy")
        if limit:
            self.rows = self.rows[:limit]
        self.labels = np.load(self.root / f"manifests/{original}_labels.npy")
        self.tabular = np.load(self.root / f"manifests/{original}_tabular_raw.npy")
        self.stats = read(self.root / "manifests/normalization_stats.json")
        self.wav_mean = np.asarray(self.stats["waveform_mean"], np.float32)
        self.wav_std = np.asarray(self.stats["waveform_std"], np.float32)
        median, mean, std = [np.asarray(self.stats[x], np.float32) for x in ("tabular_median", "tabular_mean", "tabular_std")]
        self.tabular = ((np.where(np.isfinite(self.tabular), self.tabular, median) - mean) / std).astype(np.float32)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        rows = self.rows[np.asarray(indices, np.int64)]
        waves = self.waveforms.take(rows)
        if not np.isfinite(waves).all():
            raise ValueError("Nonfinite official waveform")
        waves = (waves - self.wav_mean) / self.wav_std
        return [(torch.tensor(int(r)), torch.from_numpy(waves[i]),
                 torch.from_numpy(self.labels[r].copy()), torch.from_numpy(self.tabular[r].copy()))
                for i, r in enumerate(rows)]


def loaders_for(root, seed, *, splits=("expert", "val"), allow_test=False, limit=0, batch_size=None):
    cfg = read(Path(root) / "campaign.json")
    loaders = {}
    for i, split in enumerate(splits):
        ds = EchoSubset(root, split, allow_test=allow_test, limit=limit)
        generator = torch.Generator().manual_seed(seed + i * 10000)
        workers = 0 if limit else cfg["num_workers"]
        loaders[split] = DataLoader(ds, batch_size=batch_size or cfg["batch_size"],
                                   shuffle=split == "expert", num_workers=workers, generator=generator,
                                   pin_memory=torch.cuda.is_available(), persistent_workers=False,
                                   **({"prefetch_factor": 1} if workers else {}))
    return loaders


def resample(wave, device):
    x = wave.to(device, non_blocking=True)
    if x.shape[1:] != (1, 2500, 12):
        raise ValueError(f"Unexpected native EchoNext input {x.shape}")
    x = F.interpolate(x.squeeze(1).transpose(1, 2).contiguous(), size=5000, mode="linear", align_corners=False)
    return x.transpose(1, 2).unsqueeze(1).contiguous()


def make_model(cfg):
    model = build_next_model(ModelConfig.from_dict(cfg["model"]))
    if cfg["group"] == "A":
        assert model.ecgfounder.permanently_frozen
        assert not any(p.requires_grad for p in model.ecgfounder.parameters())
    elif cfg["group"] == "B":
        assert not model.ecgfounder.permanently_frozen
        assert all(p.requires_grad for p in model.ecgfounder.parameters())
    else:
        assert model.ecgfounder is None and cfg["group"] == "C"
    return model


def metrics_for(y, p):
    assert y.shape == p.shape and y.shape[1] == 12
    assert np.isfinite(y).all() and np.isfinite(p).all()
    result = metric_summary(compute_metrics(y, p, LABEL_COLUMNS), LABEL_COLUMNS)
    if not all(math.isfinite(x) for x in result.values()):
        raise ValueError("Every one of the twelve labels must be evaluable")
    return result


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    parts = {k: [] for k in ("indices", "labels", "tabular", "logits", "probs")}
    for ids, wave, labels, tab in loader:
        check_stop()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = extract_logits(model((resample(wave, device), tab.to(device))))
        logits = logits.float()
        values = {"indices": ids, "labels": labels, "tabular": tab, "logits": logits, "probs": logits.sigmoid()}
        for k, value in values.items():
            parts[k].append(value.cpu().numpy())
    result = {k: np.concatenate(v) for k, v in parts.items()}
    order = np.argsort(result["indices"])
    assert len(np.unique(result["indices"])) == len(order)
    return {k: v[order] for k, v in result.items()}


def save_prediction(folder, split, data):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for key, value in data.items():
        np.save(folder / f"{split}_{key}.npy", value)
    metrics = metrics_for(data["labels"], data["probs"])
    write(folder / f"{split}_summary.json", metrics)
    rows_csv(folder / f"{split}_metrics.csv", [{"label": label, "n_positive": int(data["labels"][:, j].sum()),
        "auroc": metrics[label + "_auroc"], "auprc": metrics[label + "_auprc"]} for j, label in enumerate(LABEL_COLUMNS)])
    return metrics


def rng_state(loaders):
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all(), "loaders": {k: v.generator.get_state() for k, v in loaders.items()}}


def restore_rng(state, loaders):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])
    for k, value in state["loaders"].items():
        loaders[k].generator.set_state(value.cpu())


def gradient_audit(model, group):
    result = {}
    for name in ("ecgfounder", "local_branch", "ecg_proj", "resnet_proj", "global_proj", "tabular_proj", "head"):
        module = getattr(model, name, None)
        if module is not None:
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            norm = math.sqrt(sum(float(g.float().square().sum()) for g in grads))
            assert math.isfinite(norm)
            result[name] = {"gradient_tensors": len(grads), "gradient_norm": norm}
    if group == "A":
        assert not model.ecgfounder.training
        assert result["ecgfounder"]["gradient_tensors"] == 0
    elif group == "B":
        assert result["ecgfounder"]["gradient_norm"] > 0
    else:
        assert result["local_branch"]["gradient_norm"] > 0
    assert result["head"]["gradient_norm"] > 0
    return result


def train_branch(root, group, seed):
    root = Path(root)
    cfg = read(root / f"configs/{group}_seed{seed}.json")
    out = root / f"tasks/{group}_seed{seed}"
    if (out / "completed.json").exists():
        return read(out / "completed.json")
    with run_lock(out):
        seed_all(seed)
        device = torch.device("cuda:0")
        assert torch.cuda.is_bf16_supported()
        model = make_model(cfg).to(device)
        loaders = loaders_for(root, seed)
        tc = TrainerConfig.from_dict(cfg["trainer"])
        optimizer = _build_optimizer(model, tc)
        scheduler = _ratio_cosine_scheduler(optimizer, tc)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        initial_founder = (state_digest(model.ecgfounder.state_dict()) if model.ecgfounder is not None else None)
        signature = fingerprint(cfg)
        last = out / "last_model.pt"
        history, start_epoch, best_score, best_epoch = [], 1, -math.inf, 0
        def bundle(epoch):
            return {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best_score": best_score, "best_epoch": best_epoch,
                    "rng_state": rng_state(loaders), "history": history, "config_fingerprint": signature,
                    "source_fingerprint": read(root / "campaign.json")["source_fingerprint"],
                    "initial_founder_state": initial_founder, "label_columns": LABEL_COLUMNS}
        if last.exists():
            saved = torch.load(last, map_location=device, weights_only=False)
            assert saved["config_fingerprint"] == signature
            assert saved["source_fingerprint"] == read(root / "campaign.json")["source_fingerprint"]
            model.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            scaler.load_state_dict(saved["scaler"])
            start_epoch, best_score, best_epoch = saved["epoch"] + 1, saved["best_score"], saved["best_epoch"]
            history, initial_founder = saved["history"], saved["initial_founder_state"]
            restore_rng(saved["rng_state"], loaders)
        else:
            write(out / "resolved_config.json", cfg)
            write(out / "initialization_audit.json", {
                "group": group, "seed": seed, "parameters": parameter_count(model),
                "trainable_parameters": parameter_count(model, True), "initial_founder_state": initial_founder,
                "pretrained_load_report": getattr(model.ecgfounder, "pretrained_load_report", None),
                "specialist_pretrained_weights": False,
                "optimizer_groups": [{k: v for k, v in g.items() if k != "params"} for g in optimizer.param_groups]})
            checkpoint(last, bundle(0))
        print(json.dumps({"event": "training_started", "group": group, "seed": seed, "start_epoch": start_epoch,
                          "training_ECGs": len(loaders["expert"].dataset), "time": now()}), flush=True)
        for epoch in range(start_epoch, tc.epochs + 1):
            check_stop()
            model.train()
            t0, total_loss, count = time.monotonic(), 0., 0
            lrs = {g["name"]: g["lr"] for g in optimizer.param_groups}
            for batch, (_, wave, labels, tab) in enumerate(loaders["expert"], 1):
                check_stop()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = extract_logits(model((resample(wave, device), tab.to(device))))
                loss = masked_asymmetric_loss(logits.float(), labels.to(device).float())
                assert torch.isfinite(loss)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if batch == 1:
                    write(out / "latest_gradient_audit.json", {"epoch": epoch, "passed": True, **gradient_audit(model, group)})
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                total_loss += float(loss.detach()) * len(wave)
                count += len(wave)
                if batch == 1 or batch % 100 == 0:
                    write(out / "progress.json", {"status": "training", "epoch": epoch, "batch": batch,
                        "batches": len(loaders["expert"]), "train_loss": total_loss / count, "time": now()})
                    print(f"{group} seed={seed} epoch={epoch} batch={batch}/{len(loaders['expert'])} loss={total_loss/count:.6f}", flush=True)
            train_seconds = time.monotonic() - t0
            val = predict(model, loaders["val"], device)
            metrics = metrics_for(val["labels"], val["probs"])
            improved = metrics["mean_auprc"] > best_score
            if improved:
                best_score, best_epoch = metrics["mean_auprc"], epoch
            if group == "A":
                assert state_digest(model.ecgfounder.state_dict()) == initial_founder
            scheduler.step()
            record = {"epoch": epoch, "train_loss": total_loss / count, "train_seconds": train_seconds,
                      "epoch_seconds": time.monotonic() - t0, "val_mean_auprc": metrics["mean_auprc"],
                      "val_mean_auroc": metrics["mean_auroc"], "best_score": best_score, "best_epoch": best_epoch,
                      **{"lr_" + k: v for k, v in lrs.items()}}
            history.append(record)
            value = bundle(epoch)
            if improved:
                checkpoint(out / "best_model.pt", value)
                save_prediction(out, "val", val)
            checkpoint(last, value)
            rows_csv(out / "history.csv", history)
            write(out / "progress.json", {"status": "epoch_completed", "time": now(), **record})
            print(json.dumps(record), flush=True)
        saved = torch.load(out / "best_model.pt", map_location=device, weights_only=False)
        model.load_state_dict(saved["model"], strict=True)
        model.requires_grad_(False).eval()
        locked_state = state_digest(model.state_dict())
        for split, loader in loaders_for(root, seed, splits=("val", "fusion")).items():
            result = predict(model, loader, device)
            if split == "val":
                previous = np.load(out / "val_probs.npy")
                np.testing.assert_allclose(result["probs"], previous, atol=2e-6, rtol=0)
            save_prediction(out, split, result)
        assert state_digest(model.state_dict()) == locked_state
        if group == "A":
            assert state_digest(model.ecgfounder.state_dict()) == initial_founder
        if group == "B":
            assert state_digest(model.ecgfounder.state_dict()) != initial_founder
        result = {"passed": True, "group": group, "seed": seed, "completed_epoch": tc.epochs,
                  "best_epoch": best_epoch, "best_validation_mean_auprc": best_score,
                  "parameters": parameter_count(model), "checkpoint_sha256": file_sha256(out / "best_model.pt"),
                  "model_state_sha256": locked_state, "frozen_backbone_verified": group == "A",
                  "test_evaluated": False, "finished_london": now()}
        write(out / "completed.json", result)
        return result


class LabelGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(12))

    def forward(self, a, c):
        alpha = self.w.sigmoid()
        return alpha * a + (1 - alpha) * c


def matched_cache(folder, split):
    return {k: np.load(Path(folder) / f"{split}_{k}.npy") for k in ("indices", "labels", "probs")}


def match(a, c):
    np.testing.assert_array_equal(a["indices"], c["indices"])
    np.testing.assert_array_equal(a["labels"], c["labels"])


def fit_fusion(root, seed):
    root = Path(root)
    out = root / f"tasks/D_seed{seed}"
    with run_lock(out):
        caches = {}
        for split in ("fusion", "val"):
            a, c = [matched_cache(root / f"tasks/{m}_seed{seed}", split) for m in ("A", "C")]
            match(a, c)
            caches[split] = (a, c)
        seed_all(seed)
        gate = LabelGate()
        optimizer = torch.optim.AdamW(gate.parameters(), lr=.01, weight_decay=0)
        a, c = caches["fusion"]
        av, cv = caches["val"]
        pa, pc, y = [torch.from_numpy(x).float() for x in (a["probs"], c["probs"], a["labels"])]
        best, best_epoch, bad, history = -math.inf, 0, 0, []
        for epoch in range(101):
            check_stop()
            loss_value = None
            if epoch:
                order = np.random.default_rng(seed + epoch).permutation(len(y))
                losses = []
                for start in range(0, len(order), 1024):
                    ids = order[start:start + 1024]
                    optimizer.zero_grad(set_to_none=True)
                    p = gate(pa[ids], pc[ids])
                    loss = masked_asymmetric_loss(torch.logit(p.clamp(1e-6, 1 - 1e-6)), y[ids])
                    loss.backward()
                    assert gate.w.grad is not None and torch.isfinite(gate.w.grad).all()
                    optimizer.step()
                    losses.append(float(loss.detach()))
                loss_value = float(np.mean(losses))
            with torch.no_grad():
                p = gate(torch.from_numpy(av["probs"]), torch.from_numpy(cv["probs"])).numpy()
                alpha = gate.w.sigmoid().numpy()
            metrics = metrics_for(av["labels"], p)
            if metrics["mean_auprc"] > best:
                best, best_epoch, bad = metrics["mean_auprc"], epoch, 0
                checkpoint(out / "best_model.pt", {"gate_state": gate.state_dict(), "epoch": epoch,
                    "label_columns": LABEL_COLUMNS,
                    "A_checkpoint_sha256": read(root / f"tasks/A_seed{seed}/completed.json")["checkpoint_sha256"],
                    "C_checkpoint_sha256": read(root / f"tasks/C_seed{seed}/completed.json")["checkpoint_sha256"]})
                save_prediction(out, "val", {**av, "probs": p})
                np.save(out / "val_gate_weights.npy", alpha)
            elif epoch:
                bad += 1
            history.append({"epoch": epoch, "fusion_loss": loss_value, "val_mean_auprc": metrics["mean_auprc"]})
            rows_csv(out / "history.csv", history)
            if epoch >= 10 and bad >= 10:
                break
        result = {"passed": True, "group": "D", "seed": seed, "best_epoch": best_epoch,
                  "best_validation_mean_auprc": best, "gate_parameters": 12, "fit_subset": "T_fusion",
                  "expert_updates": 0, "test_evaluated": False,
                  "checkpoint_sha256": file_sha256(out / "best_model.pt"), "finished_london": now()}
        write(out / "completed.json", result)
        return result


def verify_sources(root):
    cfg = read(Path(root) / "campaign.json")
    for entry in cfg["source_files"]:
        assert file_sha256(Path(entry["path"])) == entry["sha256"], entry["path"]
    for entry in cfg.get("configuration_files", []) + cfg.get("development_manifest_files", []):
        assert file_sha256(Path(entry["path"])) == entry["sha256"], entry["path"]
    assert fingerprint(cfg["source_files"]) == cfg["source_fingerprint"]
    return cfg


def lock_test(root):
    """Create the evaluation lock only after every training/fusion job is done."""
    root = Path(root)
    target = root / "test_evaluation_lock.json"
    if target.exists():
        return read(target)
    cfg = verify_sources(root)
    rows = []
    for seed in SEEDS:
        for group in ("A", "B", "C", "D"):
            folder = root / f"tasks/{group}_seed{seed}"
            done = read(folder / "completed.json")
            assert done["passed"] and not done["test_evaluated"]
            path = folder / "best_model.pt"
            digest = file_sha256(path)
            assert digest == done["checkpoint_sha256"]
            rows.append({"group": group, "seed": seed, "checkpoint": str(path), "sha256": digest})
    value = {"created_london": now(), "selection": "validation macro twelve-label AP only",
             "test_based_selection_or_tuning": False, "training_and_gate_jobs_completed": 12,
             "source_fingerprint": cfg["source_fingerprint"], "locked_models": rows}
    write(target, value)
    return value


def evaluate_seed(root, seed):
    root = Path(root)
    lock = read(root / "test_evaluation_lock.json")
    assert lock["training_and_gate_jobs_completed"] == 12
    out = root / f"evaluation/seed{seed}"
    with run_lock(out):
        device = torch.device("cuda:0")
        loaders = loaders_for(root, seed, splits=("val", "test"), allow_test=True)
        predictions, errors = {}, {}
        for group in ("A", "B", "C"):
            check_stop()
            cfg = read(root / f"configs/{group}_seed{seed}.json")
            folder = root / f"tasks/{group}_seed{seed}"
            entry = next(x for x in lock["locked_models"] if (x["group"], x["seed"]) == (group, seed))
            assert file_sha256(folder / "best_model.pt") == entry["sha256"]
            model = make_model(cfg)
            saved = torch.load(folder / "best_model.pt", map_location="cpu", weights_only=False, mmap=True)
            model.load_state_dict(saved["model"], strict=True)
            model.requires_grad_(False).eval().to(device)
            digest = state_digest(model.state_dict())
            val = predict(model, loaders["val"], device)
            for key in ("indices", "labels"):
                np.testing.assert_array_equal(val[key], np.load(folder / f"val_{key}.npy"))
            previous = np.load(folder / "val_probs.npy")
            error = float(np.max(np.abs(val["probs"] - previous)))
            np.testing.assert_allclose(val["probs"], previous, rtol=0, atol=2e-6)
            errors[group] = error
            test = predict(model, loaders["test"], device)
            save_prediction(out / group, "test", test)
            predictions[group] = test
            assert state_digest(model.state_dict()) == digest
            del model, saved
            torch.cuda.empty_cache()
        a, c = predictions["A"], predictions["C"]
        match(a, c)
        match(a, predictions["B"])
        gate_file = root / f"tasks/D_seed{seed}/best_model.pt"
        expected = next(x["sha256"] for x in lock["locked_models"] if (x["group"], x["seed"]) == ("D", seed))
        assert file_sha256(gate_file) == expected
        saved = torch.load(gate_file, map_location="cpu", weights_only=False)
        gate = LabelGate()
        gate.load_state_dict(saved["gate_state"], strict=True)
        gate.requires_grad_(False).eval()
        with torch.no_grad():
            probs = gate(torch.from_numpy(a["probs"]), torch.from_numpy(c["probs"])).numpy()
        save_prediction(out / "D", "test", {**{k: a[k] for k in ("indices", "labels")}, "probs": probs})
        np.save(out / "D/test_gate_weights.npy", gate.w.sigmoid().numpy())
        save_prediction(out / "F0", "test", {**{k: a[k] for k in ("indices", "labels")},
                                                "probs": (a["probs"] + c["probs"]) * .5})
        result = {"passed": True, "seed": seed, "test_patients": len(a["indices"]),
                  "validation_reproduction_errors": errors, "optimizer_steps": 0,
                  "model_states_unchanged": True, "finished_london": now()}
        write(out / "completed.json", result)
        return result


def summarize(root, *, require_complete=False):
    root = Path(root)
    target = root / "report"
    target.mkdir(exist_ok=True)
    per_seed, per_label, weights = [], [], []
    for seed in SEEDS:
        for group in ("A", "B", "C", "D"):
            folder = root / f"tasks/{group}_seed{seed}"
            if (folder / "completed.json").exists():
                for split, path in [("val", folder), ("test", root / f"evaluation/seed{seed}/{group}")]:
                    if not (path / f"{split}_probs.npy").exists():
                        continue
                    y, p = [np.load(path / f"{split}_{key}.npy") for key in ("labels", "probs")]
                    stats = metrics_for(y, p)
                    per_seed.append({"group": group, "seed": seed, "split": split, "n_patients": len(y), **stats})
                    per_label.extend({"group": group, "seed": seed, "split": split, "label": label,
                        "n_positive": int(y[:, j].sum()), "prevalence": float(y[:, j].mean()),
                        "auroc": stats[label + "_auroc"], "auprc": stats[label + "_auprc"]} for j, label in enumerate(LABEL_COLUMNS))
            if group == "D" and (folder / "val_gate_weights.npy").exists():
                alpha = np.load(folder / "val_gate_weights.npy")
                weights.extend({"seed": seed, "label": label, "A_weight": float(alpha[j]), "C_weight": float(1-alpha[j])}
                               for j, label in enumerate(LABEL_COLUMNS))
    if require_complete:
        assert len(per_seed) == 24
    aggregate = []
    for split in ("val", "test"):
        for group in ("A", "B", "C", "D"):
            rows = [x for x in per_seed if x["group"] == group and x["split"] == split]
            if not rows:
                continue
            entry = {"group": group, "split": split, "n_seeds": len(rows)}
            for key in ["mean_auroc", "mean_auprc", *[x + "_" + m for x in LABEL_COLUMNS for m in ("auroc", "auprc")]]:
                values = [r[key] for r in rows]
                entry[key + "_mean"] = float(np.mean(values))
                entry[key + "_sd"] = float(np.std(values, ddof=1)) if len(rows) > 1 else None
            aggregate.append(entry)
    rows_csv(target / "per_seed_metrics.csv", per_seed)
    rows_csv(target / "per_label_metrics.csv", per_label)
    rows_csv(target / "three_seed_summary.csv", aggregate)
    rows_csv(target / "gate_weights.csv", weights)
    text = ["# EchoNext-Mini: A/B/C/D Experiment Summary", f"Updated: {now()}.",
            "Original patient splits preserved; internal 85%/15% train split into expert and fusion subsets. 12 labels and 7 tabular covariates; waveforms resampled from 250 Hz to 5,000 samples.",
            "Mean +/- SD summarizes three independent training seeds under within-cohort retraining."]
    for split in ("val", "test"):
        text += [f"## {split}", "| Model | Seeds | Mean AUROC | Mean AUPRC | Composite SHD AUROC | Composite SHD AUPRC |",
                 "|---|---:|---:|---:|---:|---:|"]
        for row in [r for r in aggregate if r["split"] == split]:
            cells = []
            for metric in ("mean_auroc", "mean_auprc", LABEL_COLUMNS[-1] + "_auroc", LABEL_COLUMNS[-1] + "_auprc"):
                sd = row[metric + "_sd"]
                cells.append(f"{row[metric+'_mean']:.5f}" + (f" +/- {sd:.5f}" if sd is not None else " (single seed)"))
            text.append("| " + " | ".join([row["group"] + ": " + TITLES[row["group"]], str(row["n_seeds"]), *cells]) + " |")
    text += ["## Detailed Tables", f"- [Per-seed metrics]({target/'per_seed_metrics.csv'})",
             f"- [Per-label 12-output metrics]({target/'per_label_metrics.csv'})", f"- [Fusion weights]({target/'gate_weights.csv'})",
             f"- [Protocol]({root/'protocol.md'})"]
    (target / "results_summary.md").write_text("\n\n".join(text).replace("|\n\n|", "|\n|") + "\n")
    return {"validation_views": sum(x["split"] == "val" for x in per_seed),
            "test_views": sum(x["split"] == "test" for x in per_seed)}


def qa(root):
    """Real-data 12-label forward/backward, freeze and resumability checks."""
    import gc
    root = Path(root)
    folder = root / "qa"
    folder.mkdir(exist_ok=True)
    loader = loaders_for(root, 2026, splits=("expert",), limit=128, batch_size=128)["expert"]
    _, wave, labels, tab = next(iter(loader))
    assert labels.shape == (128, 12) and tab.shape == (128, 7)
    device = torch.device("cuda:0")
    results = []
    resume_verified = False
    for group in ("A", "B", "C"):
        seed_all(2026)
        cfg = read(root / f"configs/{group}_seed2026.json")
        model = make_model(cfg).to(device)
        optimizer = _build_optimizer(model, TrainerConfig.from_dict(cfg["trainer"]))
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        model.train()
        founder_before = state_digest(model.ecgfounder.state_dict()) if model.ecgfounder is not None else None
        torch.cuda.reset_peak_memory_stats()
        def step():
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = extract_logits(model((resample(wave, device), tab.to(device))))
            assert logits.shape == (128, 12)
            loss = masked_asymmetric_loss(logits.float(), labels.to(device))
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad = gradient_audit(model, group)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            return float(loss.detach()), grad
        loss, gradients = step()
        if group == "A":
            assert state_digest(model.ecgfounder.state_dict()) == founder_before
        if group == "B":
            assert state_digest(model.ecgfounder.state_dict()) != founder_before
        if group == "C":
            saved = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                     "rng": rng_state({})}
            checkpoint(folder / "resume_probe.pt", saved)
            step()
            expected = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            saved = torch.load(folder / "resume_probe.pt", map_location=device, weights_only=False)
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            scaler.load_state_dict(saved["scaler"])
            restore_rng(saved["rng"], {})
            step()
            for k, value in model.state_dict().items():
                torch.testing.assert_close(value.cpu(), expected[k], rtol=0, atol=1e-7)
            resume_verified = True
            (folder / "resume_probe.pt").unlink()
        results.append({"group": group, "parameters": parameter_count(model), "trainable_parameters": parameter_count(model, True),
                        "loss_finite": True, "gradients": gradients,
                        "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated()/2**30})
        del model, optimizer, scaler
        gc.collect()
        torch.cuda.empty_cache()
    gate = LabelGate()
    pa, pc = torch.rand(128, 12), torch.rand(128, 12)
    torch.testing.assert_close(gate(pa, pc), (pa + pc)*.5)
    masked_asymmetric_loss(torch.logit(gate(pa, pc)), labels).backward()
    assert torch.isfinite(gate.w.grad).all() and gate.w.numel() == 12
    result = {"passed": True, "finished_london": now(), "real_data_batch": 128,
              "input_samples": 5000, "labels": 12, "tabular": 7, "test_waveforms_read": False,
              "frozen_A_and_trainable_B_verified": True, "N16_checkpoint_RNG_resume_verified": resume_verified,
              "D_gate_equal_initialization_and_gradient_verified": True, "models": results}
    write(folder / "verification.json", result)
    return result
