#!/usr/bin/env python3
"""Train a single v2 model (PyTorch GPU/CPU or sklearn/XGBoost CPU) without ever reading test."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shd.constants import LABEL_COLUMNS
from shd.training.audit import parameter_count, state_digest
from shd.training.losses import extract_logits
from shd.training.trainer import TrainerConfig, _build_optimizer, _ratio_cosine_scheduler
from shd.utils.paths import get_path
from shd.protocol.dataset import (
    V6MimicDataset,
    V6TabularOnlyDataset,
    make_v6_loader,
    metrics_v6,
    v6_objective,
)
from shd.protocol.recipes import (
    ALL_MODEL_TYPES,
    DGRNET_ABLATION_COLUMNS,
    ECGFOUNDER_ABLATION_COLUMNS,
    S_SIZE_PRESETS,
    build_v6_model,
    get_v6_recipe,
    receptive_field_n16,
)


def _now_london() -> str:
    return datetime.now(ZoneInfo("Europe/London")).isoformat()


def _sha256_file(path: Path) -> str:
    d = hashlib.sha256()
    with path.open("rb") as s:
        for chunk in iter(lambda: s.read(8 * 1024 * 1024), b""):
            d.update(chunk)
    return d.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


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


def _clean_json(val: Any) -> Any:
    if isinstance(val, dict):
        return {k: _clean_json(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_clean_json(v) for v in val]
    if isinstance(val, np.generic):
        return _clean_json(val.item())
    if isinstance(val, float) and not math.isfinite(val):
        return None
    return val


def _save_split_predictions(
    out_dir: Path, split: str, indices: np.ndarray, labels: np.ndarray, probs: np.ndarray
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    assert probs.shape == labels.shape and probs.shape[1] == len(LABEL_COLUMNS)
    assert np.isfinite(probs).all(), f"Non-finite {split} probabilities"
    np.save(out_dir / f"{split}_indices.npy", np.asarray(indices, dtype=np.int64))
    np.save(out_dir / f"{split}_labels.npy", np.asarray(labels, dtype=np.float32))
    np.save(out_dir / f"{split}_probs.npy", np.asarray(probs, dtype=np.float32))

    summary = metrics_v6(labels, probs)
    if split == "val":
        _write_json(out_dir / "val_summary.json", _clean_json(summary))
        with (out_dir / "val_metrics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["label", "auroc", "auprc", "n_positive", "prevalence"])
            writer.writeheader()
            for j, name in enumerate(LABEL_COLUMNS):
                y_j = labels[:, j]
                writer.writerow(
                    {
                        "label": name,
                        "auroc": summary[f"{name}_auroc"],
                        "auprc": summary[f"{name}_auprc"],
                        "n_positive": int((y_j == 1).sum()),
                        "prevalence": float(np.mean(y_j == 1)),
                    }
                )
    return summary


def _run_tabular_cpu(cfg: dict[str, Any], out_dir: Path, seed: int, xgb_n_jobs: int) -> None:
    model_type = cfg["condition"]
    if model_type == "Tabular-XGBoost":
        cfg["trainer"]["xgboost_n_jobs"] = int(xgb_n_jobs)
    _write_json(out_dir / "config.json", cfg)
    t0 = time.monotonic()

    ds_train = V6TabularOnlyDataset("expert")
    ds_val = V6TabularOnlyDataset("val")
    ds_fusion = V6TabularOnlyDataset("fusion")

    x_tr = ds_train._tabular[ds_train.rows]
    y_tr = ds_train._labels[ds_train.rows]
    x_val = ds_val._tabular[ds_val.rows]
    y_val = ds_val._labels[ds_val.rows]
    x_fus = ds_fusion._tabular[ds_fusion.rows]
    y_fus = ds_fusion._labels[ds_fusion.rows]

    estimators = []
    if model_type == "Tabular-LR":
        for j, col in enumerate(LABEL_COLUMNS):
            yj = y_tr[:, j].astype(int)
            if yj.min() == yj.max():
                estimators.append(None)
            else:
                estimators.append(
                    LogisticRegression(
                        C=cfg["trainer"]["logistic_c"],
                        max_iter=cfg["trainer"]["logistic_max_iter"],
                        class_weight="balanced",
                        solver="lbfgs",
                        random_state=seed,
                    ).fit(x_tr, yj)
                )
    elif model_type == "Tabular-XGBoost":
        from xgboost import XGBClassifier

        for j, col in enumerate(LABEL_COLUMNS):
            yj = y_tr[:, j].astype(int)
            pos, neg = int((yj == 1).sum()), int((yj == 0).sum())
            if pos == 0 or neg == 0:
                estimators.append(None)
            else:
                estimators.append(
                    XGBClassifier(
                        n_estimators=cfg["trainer"]["xgboost_n_estimators"],
                        max_depth=cfg["trainer"]["xgboost_max_depth"],
                        learning_rate=cfg["trainer"]["xgboost_learning_rate"],
                        subsample=cfg["trainer"]["xgboost_subsample"],
                        colsample_bytree=cfg["trainer"]["xgboost_colsample_bytree"],
                        reg_lambda=cfg["trainer"]["weight_decay"],
                        objective="binary:logistic",
                        eval_metric="logloss",
                        tree_method="hist",
                        n_jobs=xgb_n_jobs,
                        random_state=seed + j,
                        scale_pos_weight=neg / max(pos, 1),
                    ).fit(x_tr, yj)
                )
    else:
        raise ValueError(model_type)

    prevalences = np.nanmean(y_tr, axis=0).astype(np.float32)

    def _predict_ests(ests, x):
        cols = []
        for j, est in enumerate(ests):
            if est is None:
                cols.append(np.full(len(x), float(prevalences[j]), dtype=np.float32))
            else:
                cols.append(est.predict_proba(x)[:, 1].astype(np.float32))
        return np.column_stack(cols)

    model_path = out_dir / "model.joblib"
    joblib.dump(
        {"model": model_type, "seed": seed, "estimators": estimators, "prevalences": prevalences, "label_columns": LABEL_COLUMNS},
        model_path,
    )
    loaded = joblib.load(model_path)

    val_probs = _predict_ests(loaded["estimators"], x_val)
    fus_probs = _predict_ests(loaded["estimators"], x_fus)
    val_probs_mem = _predict_ests(estimators, x_val)
    np.testing.assert_allclose(val_probs, val_probs_mem, rtol=0, atol=1e-6)

    val_summary = _save_split_predictions(out_dir, "val", ds_val.rows, y_val, val_probs)
    _save_split_predictions(out_dir, "fusion", ds_fusion.rows, y_fus, fus_probs)

    done = {
        "passed": True,
        "model_type": model_type,
        "condition": cfg["condition"],
        "group": cfg["group"],
        "seed": seed,
        "device": "cpu",
        "train_rows": int(len(ds_train)),
        "best_validation_mean_auprc": float(val_summary["mean_auprc"]),
        "best_validation_mean_auroc": float(val_summary["mean_auroc"]),
        "best_validation_score": float(val_summary["balanced_score"]),
        "selection_metric": cfg["selection_metric"],
        "checkpoint": str(model_path),
        "checkpoint_sha256": _sha256_file(model_path),
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "test_evaluated": False,
        "finished_london": _now_london(),
    }
    _write_json(out_dir / "completed.json", done)
    print(json.dumps(done, ensure_ascii=False), flush=True)


@torch.no_grad()
def _predict_torch(model: torch.nn.Module, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    idx_parts, y_parts, p_parts = [], [], []
    use_amp = device.type == "cuda"
    for ids, wave, labels, tab in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = extract_logits(model((wave.to(device, non_blocking=True), tab.to(device, non_blocking=True))))
        probs = logits.float().sigmoid().cpu().numpy()
        assert np.isfinite(probs).all(), "Non-finite prediction encountered"
        idx_parts.append(ids.numpy())
        y_parts.append(labels.numpy())
        p_parts.append(probs)
    indices = np.concatenate(idx_parts, axis=0)
    labels_arr = np.concatenate(y_parts, axis=0)
    probs_arr = np.concatenate(p_parts, axis=0)
    return indices, labels_arr, probs_arr


def _rng_snapshot() -> dict[str, Any]:
    snap = {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        snap["cuda"] = torch.cuda.get_rng_state_all()
    return snap


def _rng_restore(snap: dict[str, Any]) -> None:
    random.setstate(snap["py"])
    np.random.set_state(snap["np"])
    torch.set_rng_state(snap["torch"])
    if torch.cuda.is_available() and "cuda" in snap:
        torch.cuda.set_rng_state_all(snap["cuda"])


def _run_torch(
    model_type: str,
    cfg: dict[str, Any],
    out_dir: Path,
    seed: int,
    *,
    indices_file: Path | None,
    val_indices_file: Path | None,
    stats_path: Path | None,
    eval_indices_file: Path | None,
    eval_name: str,
    export_heldout_val: bool,
    use_cpu: bool,
    num_workers: int,
    skip_fusion_export: bool = False,
) -> None:
    t_total0 = time.monotonic()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cpu" if use_cpu else "cuda:0")

    train_indices = np.load(indices_file) if indices_file is not None else None
    val_indices = np.load(val_indices_file) if val_indices_file is not None else None
    if indices_file is not None:
        cfg["experiment"]["training_indices_file"] = str(indices_file.resolve())
        cfg["experiment"]["training_rows"] = int(len(train_indices))
    if val_indices_file is not None:
        cfg["experiment"]["val_indices_file"] = str(val_indices_file.resolve())
        cfg["experiment"]["val_rows"] = int(len(val_indices))
        cfg["experiment"]["strict_internal_validation"] = True
    if stats_path is not None:
        cfg["experiment"]["stats_path"] = str(stats_path.resolve())
    cfg["trainer"]["num_workers"] = int(0 if model_type == "TabularMLP" else num_workers)
    cfg["trainer"]["device"] = str(device)
    _write_json(out_dir / "config.json", cfg)

    _seed_all(seed)
    model = build_v6_model(cfg).to(device)
    ema = copy.deepcopy(model).requires_grad_(False).eval() if cfg.get("ema_decay") else None
    tc = TrainerConfig.from_dict(cfg["trainer"])
    optimizer = _build_optimizer(model, tc)
    if cfg.get("schedule", "cosine") == "constant" or tc.lr_scheduler == "none":
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    else:
        scheduler = _ratio_cosine_scheduler(optimizer, tc)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    if model_type == "TabularMLP":
        ds_train = V6TabularOnlyDataset("expert", stats_path=stats_path, indices=train_indices)
        ds_val = (
            V6TabularOnlyDataset("expert", stats_path=stats_path, indices=val_indices)
            if val_indices is not None
            else V6TabularOnlyDataset("val", stats_path=stats_path)
        )
        ds_fusion = None if skip_fusion_export else V6TabularOnlyDataset("fusion", stats_path=stats_path)
        workers = 0
    else:
        columns = cfg["experiment"].get("tabular_columns")
        ds_train = V6MimicDataset("expert", stats_path=stats_path, indices=train_indices, tabular_columns=columns)
        ds_val = (
            V6MimicDataset("expert", stats_path=stats_path, indices=val_indices, tabular_columns=columns)
            if val_indices is not None
            else V6MimicDataset("val", stats_path=stats_path, tabular_columns=columns)
        )
        ds_fusion = None if skip_fusion_export else V6MimicDataset("fusion", stats_path=stats_path, tabular_columns=columns)
        workers = int(num_workers)

    bs = int(cfg["trainer"]["batch_size"])
    pos_weight = torch.tensor(ds_train.stats["pos_weight"], dtype=torch.float32, device=device)

    train_loader = make_v6_loader(ds_train, batch_size=bs, shuffle=True, seed=seed, num_workers=workers)
    val_loader = make_v6_loader(ds_val, batch_size=bs, shuffle=False, seed=seed, num_workers=workers)
    fusion_loader = None if skip_fusion_export else make_v6_loader(ds_fusion, batch_size=bs, shuffle=False, seed=seed, num_workers=workers)

    initial_founder = state_digest(model.ecgfounder.state_dict()) if getattr(model, "ecgfounder", None) is not None else None
    rf = None
    if model_type == "DGRNet" or model_type in DGRNET_ABLATION_COLUMNS or model_type in S_SIZE_PRESETS:
        rf = receptive_field_n16((1, 2, 4, 8))
    elif model_type == "ABL-dil":
        rf = receptive_field_n16((1, 1, 1, 1))

    config_fp = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()

    last_path = out_dir / "last_model.pt"
    best_path = out_dir / "best_model.pt"
    history: list[dict[str, Any]] = []
    start_epoch = 1
    best_score = -math.inf
    best_epoch = 0
    bad_epochs = 0
    ema_steps = 0

    if last_path.exists():
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        assert saved["config_fingerprint"] == config_fp, "Config mismatch on resume"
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
        initial_founder = saved["initial_founder_state"]
        _rng_restore(saved["rng_state"])
        del saved
    else:
        _write_json(
            out_dir / "initialization_audit.json",
            {
                "model_type": model_type,
                "condition": cfg["condition"],
                "group": cfg["group"],
                "seed": seed,
                "train_rows": int(len(ds_train)),
                "parameters": parameter_count(model, False),
                "trainable_parameters": parameter_count(model, True),
                "receptive_field": rf,
                "initial_founder_state": initial_founder,
                "pretrained_load_report": getattr(getattr(model, "ecgfounder", None), "pretrained_load_report", None),
                "positive_class_weights": pos_weight.cpu().tolist(),
                "optimizer_groups": [{k: v for k, v in g.items() if k != "params"} for g in optimizer.param_groups],
                "created_london": _now_london(),
            },
        )

    def _save_bundle(path: Path, epoch_num: int, *, selected: bool = False) -> None:
        state = (ema if selected and ema is not None else model).state_dict()
        payload: dict[str, Any] = {
            "model": state,
            "epoch": epoch_num,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "config_fingerprint": config_fp,
            "initial_founder_state": initial_founder,
            "label_columns": LABEL_COLUMNS,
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
                    "history": history,
                    "rng_state": _rng_snapshot(),
                }
            )
        tmp = path.with_suffix(".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)

    grad_clip = float(tc.grad_clip_norm) if float(tc.grad_clip_norm) > 0 else 0.0
    max_epochs = int(tc.epochs)
    min_epochs = int(tc.min_epochs)
    patience = int(tc.patience)
    use_amp = device.type == "cuda"
    last_epoch = start_epoch - 1

    if not (last_epoch >= min_epochs and bad_epochs >= patience):
        for epoch in range(start_epoch, max_epochs + 1):
            last_epoch = epoch
            model.train()
            t_ep0 = time.monotonic()
            total_loss = 0.0
            total_n = 0

            for step, (_, wave, labels, tab) in enumerate(train_loader, start=1):
                optimizer.zero_grad(set_to_none=True)
                w = wave.to(device, non_blocking=True)
                y = labels.to(device, non_blocking=True)
                tb = tab.to(device, non_blocking=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                    logits = extract_logits(model((w, tb)))
                loss = v6_objective(logits.float(), y, cfg["loss_config"], pos_weight)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at epoch={epoch}, step={step}")
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                ema_steps += 1
                if ema is not None:
                    _ema_update(ema, model, float(cfg["ema_decay"]), ema_steps)
                bsz = len(wave)
                total_loss += float(loss.detach()) * bsz
                total_n += bsz

            if device.type == "cuda":
                torch.cuda.synchronize()
            train_seconds = time.monotonic() - t_ep0

            if cfg.get("group") == "A":
                assert state_digest(model.ecgfounder.state_dict()) == initial_founder

            t_val0 = time.monotonic()
            eval_net = ema if ema is not None else model
            v_idx, v_y, v_p = _predict_torch(eval_net, val_loader, device)
            val_metrics = metrics_v6(v_y, v_p)
            if device.type == "cuda":
                torch.cuda.synchronize()
            val_seconds = time.monotonic() - t_val0
            epoch_seconds = time.monotonic() - t_ep0

            score = float(val_metrics["balanced_score"])
            improved = score > best_score
            if improved:
                best_score = score
                best_epoch = epoch
                bad_epochs = 0
                _save_bundle(best_path, epoch, selected=True)
                _save_split_predictions(out_dir, "val", v_idx, v_y, v_p)
            else:
                bad_epochs += 1

            scheduler.step()

            rec = {
                "epoch": epoch,
                "train_loss": round(total_loss / max(total_n, 1), 6),
                "val_mean_auprc": float(val_metrics["mean_auprc"]),
                "val_mean_auroc": float(val_metrics["mean_auroc"]),
                "val_balanced_score": score,
                "best_score": best_score,
                "best_epoch": best_epoch,
                "bad_epochs": bad_epochs,
                "train_seconds": round(train_seconds, 3),
                "val_seconds": round(val_seconds, 3),
                "epoch_seconds": round(epoch_seconds, 3),
                "time_london": _now_london(),
            }
            history.append(rec)

            tmp_hist = out_dir / "history.csv.tmp"
            with tmp_hist.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rec.keys()))
                writer.writeheader()
                writer.writerows(history)
            os.replace(tmp_hist, out_dir / "history.csv")

            _save_bundle(last_path, epoch, selected=False)
            _write_json(out_dir / "progress.json", {"status": "training", "max_epochs": max_epochs, **rec})

            if epoch >= min_epochs and bad_epochs >= patience:
                break

    # Final validation reproduction check & fusion-subset prediction export
    saved_best = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(saved_best["model"], strict=True)
    del saved_best
    model.requires_grad_(False).eval()
    final_digest = state_digest(model.state_dict())

    v_idx, v_y, v_p_repro = _predict_torch(model, val_loader, device)
    saved_val_p = np.load(out_dir / "val_probs.npy")
    np.testing.assert_allclose(v_p_repro, saved_val_p, rtol=0, atol=1e-6)
    repro_max_diff = float(np.max(np.abs(v_p_repro - saved_val_p)))
    val_summary = _save_split_predictions(out_dir, "val", v_idx, v_y, v_p_repro)

    if not skip_fusion_export:
        f_idx, f_y, f_p = _predict_torch(model, fusion_loader, device)
        _save_split_predictions(out_dir, "fusion", f_idx, f_y, f_p)
        assert state_digest(model.state_dict()) == final_digest

    if eval_indices_file is not None:
        ev_rows = np.load(eval_indices_file).astype(np.int64)
        if model_type == "TabularMLP":
            ds_ev = V6TabularOnlyDataset("expert", stats_path=stats_path, indices=ev_rows)
            ev_workers = 0
        else:
            ds_ev = V6MimicDataset("expert", stats_path=stats_path, indices=ev_rows, tabular_columns=cfg["experiment"].get("tabular_columns"))
            ev_workers = workers
        ev_loader = make_v6_loader(ds_ev, batch_size=bs, shuffle=False, seed=seed, num_workers=ev_workers)
        e_idx, e_y, e_p = _predict_torch(model, ev_loader, device)
        _save_split_predictions(out_dir, eval_name, e_idx, e_y, e_p)
        assert state_digest(model.state_dict()) == final_digest

    if export_heldout_val:
        if model_type == "TabularMLP":
            ds_hv = V6TabularOnlyDataset("val", stats_path=stats_path)
            hv_workers = 0
        else:
            ds_hv = V6MimicDataset("val", stats_path=stats_path, tabular_columns=cfg["experiment"].get("tabular_columns"))
            hv_workers = workers
        hv_loader = make_v6_loader(ds_hv, batch_size=bs, shuffle=False, seed=seed, num_workers=hv_workers)
        hv_idx, hv_y, hv_p = _predict_torch(model, hv_loader, device)
        _save_split_predictions(out_dir, "heldout_val", hv_idx, hv_y, hv_p)
        assert state_digest(model.state_dict()) == final_digest

    if cfg.get("group") == "A":
        assert state_digest(model.ecgfounder.state_dict()) == initial_founder
    elif cfg.get("group") in {"B", "B_RAND"}:
        assert state_digest(model.ecgfounder.state_dict()) != initial_founder

    if last_path.exists():
        last_path.unlink()

    done = {
        "passed": True,
        "model_type": model_type,
        "condition": cfg["condition"],
        "group": cfg["group"],
        "seed": seed,
        "device": str(device),
        "train_rows": int(len(ds_train)),
        "completed_epoch": last_epoch,
        "max_epochs": max_epochs,
        "early_stopped": last_epoch < max_epochs,
        "best_epoch": best_epoch,
        "best_validation_mean_auprc": float(val_summary["mean_auprc"]),
        "best_validation_mean_auroc": float(val_summary["mean_auroc"]),
        "best_validation_score": best_score,
        "selection_metric": cfg["selection_metric"],
        "reproduction_max_diff": repro_max_diff,
        "parameters": parameter_count(model, False),
        "trainable_parameters": parameter_count(model, True),
        "receptive_field": rf,
        "checkpoint": str(best_path),
        "checkpoint_sha256": _sha256_file(best_path),
        "model_state_sha256": final_digest,
        "frozen_backbone_verified": cfg.get("group") == "A",
        "ema_decay": float(cfg.get("ema_decay", 0.0) or 0.0),
        "elapsed_seconds": round(time.monotonic() - t_total0, 3),
        "test_evaluated": False,
        "finished_london": _now_london(),
    }
    _write_json(out_dir / "progress.json", {"status": "completed", **done})
    _write_json(out_dir / "completed.json", done)
    print(json.dumps({"passed": True, "condition": cfg["condition"], "seed": seed, "best_epoch": best_epoch, "best_score": best_score, "val_ap": done["best_validation_mean_auprc"]}, ensure_ascii=False), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model-type",
        required=True,
        choices=(*ALL_MODEL_TYPES, *DGRNET_ABLATION_COLUMNS, *ECGFOUNDER_ABLATION_COLUMNS, *S_SIZE_PRESETS),
    )
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--ecgfounder-lr", type=float, default=1e-4)
    p.add_argument("--ema-decay", type=float, default=None)
    p.add_argument("--indices-file", type=Path, default=None)
    p.add_argument("--val-indices-file", type=Path, default=None)
    p.add_argument("--stats-path", type=Path, default=None)
    p.add_argument("--eval-indices-file", type=Path, default=None)
    p.add_argument("--eval-name", type=str, default="oof")
    p.add_argument("--export-heldout-val", action="store_true")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--xgb-n-jobs", type=int, default=8)
    p.add_argument("--skip-fusion-export", action="store_true")
    args = p.parse_args()

    out_dir = args.output_dir.resolve()
    done_path = out_dir / "completed.json"
    if done_path.exists():
        existing = json.loads(done_path.read_text(encoding="utf-8"))
        if existing.get("passed"):
            has_eval = args.eval_indices_file is None or (out_dir / f"{args.eval_name}_probs.npy").exists()
            has_hv = (not args.export_heldout_val) or (out_dir / "heldout_val_probs.npy").exists()
            if has_eval and has_hv:
                print(json.dumps({"skipped": True, "output_dir": str(out_dir), "condition": existing.get("condition")}), flush=True)
                return

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = get_v6_recipe(
        args.model_type,
        seed=args.seed,
        ecgfounder_lr=args.ecgfounder_lr,
        ema_decay=args.ema_decay,
    )
    if args.model_type in {"Tabular-LR", "Tabular-XGBoost"}:
        _run_tabular_cpu(cfg, out_dir, args.seed, args.xgb_n_jobs)
    else:
        _run_torch(
            args.model_type,
            cfg,
            out_dir,
            args.seed,
            indices_file=args.indices_file,
            val_indices_file=args.val_indices_file,
            stats_path=args.stats_path,
            eval_indices_file=args.eval_indices_file,
            eval_name=args.eval_name,
            export_heldout_val=args.export_heldout_val,
            use_cpu=args.cpu,
            num_workers=args.num_workers,
            skip_fusion_export=args.skip_fusion_export,
        )


if __name__ == "__main__":
    main()
