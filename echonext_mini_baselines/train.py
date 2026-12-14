#!/usr/bin/env python3
"""Train all EchoNext-Mini baselines with 12 labels and 7 tabular features."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Subset

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None  # type: ignore[assignment]

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from echonext_mini_baselines.constants import LABEL_COLUMNS, SHD_LABEL, SHD_LABEL_IDX
from echonext_mini_baselines.dataset import EchoNextDataset, EchoNextTabularDataset, load_tabular_numpy
from echonext_mini_baselines.metrics import compute_metrics, metric_summary
from echonext_mini_baselines.models import ALL_BASELINES, CPU_BASELINES, TORCH_BASELINES, build_model
from shd.training.metrics import checkpoint_score
from shd.utils.paths import get_path


DEFAULTS = {
    "cnn1d": dict(epochs=100, batch_size=128, lr=1e-3, weight_decay=1e-4, patience=4, min_epochs=5),
    "cnn_waveform_tabular": dict(epochs=100, batch_size=128, lr=2e-3, weight_decay=1e-4, patience=4, min_epochs=5),
    "crnn": dict(epochs=100, batch_size=128, lr=5e-4, weight_decay=1e-4, patience=4, min_epochs=5),
    "ecgfounder_frozen": dict(epochs=50, batch_size=256, lr=5e-4, weight_decay=1e-3, patience=4, min_epochs=5),
    "ecgfounder_unfrozen": dict(epochs=50, batch_size=128, lr=5e-5, weight_decay=1e-4, patience=4, min_epochs=5),
    "echonext_mini": dict(epochs=100, batch_size=128, lr=1e-3, weight_decay=1e-2, patience=4, min_epochs=5),
    "tabular_mlp": dict(epochs=100, batch_size=512, lr=1e-3, weight_decay=1e-3, patience=4, min_epochs=5),
    "transformer": dict(epochs=100, batch_size=128, lr=3e-4, weight_decay=1e-2, patience=4, min_epochs=5),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config file")
    parser.add_argument("--model", choices=ALL_BASELINES, default=None)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=get_path("processed", "echonext_mini"),
    )
    parser.add_argument("--output-dir", type=Path, default=get_path("checkpoints", "echonext_mini") / "baselines")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--min-epochs", type=int, default=None)
    parser.add_argument(
        "--monitor", default="val_mean_auprc",
        choices=["val_mean_auprc", "val_mean_auroc", "val_shd_auprc", "val_shd_auroc", "val_balanced_score", "val_loss"],
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=1)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--limit-train-batches", type=int, default=0)
    parser.add_argument("--limit-eval-batches", type=int, default=0)
    parser.add_argument("--train-subsample-frac", type=float, default=None)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--xgboost-n-jobs", type=int, default=16)
    parser.add_argument("--xgboost-n-estimators", type=int, default=700)
    parser.add_argument("--xgboost-max-depth", type=int, default=3)
    parser.add_argument("--xgboost-learning-rate", type=float, default=0.02)
    parser.add_argument("--xgboost-subsample", type=float, default=0.9)
    parser.add_argument("--xgboost-colsample-bytree", type=float, default=0.7)
    parser.add_argument("--logistic-c", type=float, default=1.0)
    parser.add_argument("--logistic-max-iter", type=int, default=1000)
    return parser.parse_args()


def apply_defaults(args: argparse.Namespace) -> argparse.Namespace:
    if args.train_subsample_frac is None:
        args.train_subsample_frac = 0.9 if args.model in CPU_BASELINES else 1.0
    defaults = DEFAULTS.get(args.model, {})
    for key, value in defaults.items():
        arg_key = key.replace("-", "_")
        if getattr(args, arg_key, None) is None:
            setattr(args, arg_key, value)
    return args


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def clear_previous_outputs(output_dir: Path) -> None:
    """Remove stale artifacts when retrying an incomplete run."""
    patterns = [
        "best_model.pt",
        "model.joblib",
        "metrics_history.csv",
        "val_probs.npy",
        "val_labels.npy",
        "val_metrics.csv",
        "val_probs_best.npy",
        "test_probs.npy",
        "test_labels.npy",
        "test_metrics.csv",
    ]
    for pattern in patterns:
        for path in output_dir.glob(pattern):
            path.unlink()


def make_loader(dataset, args: argparse.Namespace, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        persistent_workers=args.num_workers > 0,
        drop_last=False,
    )


def compute_pos_weight(labels: np.ndarray) -> torch.Tensor:
    positives = np.sum(labels == 1, axis=0).astype(np.float64)
    negatives = np.sum(labels == 0, axis=0).astype(np.float64)
    weights = np.divide(
        negatives,
        positives,
        out=np.ones_like(negatives),
        where=positives > 0,
    ).clip(1.0, 100.0)
    return torch.tensor(weights, dtype=torch.float32)


def labels_from_dataset(dataset) -> np.ndarray:
    if isinstance(dataset, Subset):
        base_labels = labels_from_dataset(dataset.dataset)
        return np.asarray(base_labels[dataset.indices], dtype=np.float32)
    if hasattr(dataset, "labels"):
        return np.asarray(dataset.labels, dtype=np.float32)
    if hasattr(dataset, "arrays") and hasattr(dataset.arrays, "labels"):
        return np.asarray(dataset.arrays.labels, dtype=np.float32)
    raise TypeError(f"Cannot extract labels from dataset type {type(dataset)!r}")


def evaluate_torch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    limit_batches: int,
) -> dict[str, Any]:
    model.eval()
    loss_sum = 0.0
    count_sum = 0
    indices_list, probs_list, labels_list = [], [], []
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    with torch.no_grad():
        for step, (indices, waveform, labels, tabular) in enumerate(loader, start=1):
            if limit_batches and step > limit_batches:
                break
            waveform = waveform.to(device, non_blocking=True)
            labels_gpu = labels.to(device, non_blocking=True)
            tabular = tabular.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
                logits = model((waveform, tabular))
                loss = criterion(logits, labels_gpu)
            probs_list.append(torch.sigmoid(logits).float().cpu().numpy())
            labels_list.append(labels.numpy())
            indices_list.append(indices.numpy())
            loss_sum += float(loss.detach().cpu()) * waveform.shape[0]
            count_sum += waveform.shape[0]
    if not probs_list:
        empty = np.empty((0, len(LABEL_COLUMNS)), dtype=np.float32)
        return {"indices": np.empty(0, dtype=np.int64), "probs": empty, "labels": empty, "loss": float("nan")}
    indices_np = np.concatenate(indices_list)
    order = np.argsort(indices_np)
    return {
        "indices": indices_np[order],
        "probs": np.concatenate(probs_list)[order],
        "labels": np.concatenate(labels_list)[order],
        "loss": loss_sum / max(count_sum, 1),
    }


def write_metrics(output_dir: Path, split: str, labels: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    np.save(output_dir / f"{split}_probs.npy", probs.astype(np.float32))
    np.save(output_dir / f"{split}_labels.npy", labels.astype(np.float32))
    metrics = compute_metrics(labels, probs, LABEL_COLUMNS)
    summary = metric_summary(metrics, LABEL_COLUMNS)
    with (output_dir / f"{split}_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "auroc", "auprc"])
        writer.writeheader()
        for label in LABEL_COLUMNS:
            writer.writerow({
                "label": label,
                "auroc": metrics.get(f"{label}_auroc", float("nan")),
                "auprc": metrics.get(f"{label}_auprc", float("nan")),
            })
    return summary


def append_history(output_dir: Path, row: dict[str, Any]) -> None:
    path = output_dir / "metrics_history.csv"
    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def train_torch(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    clear_previous_outputs(args.output_dir)
    with (args.output_dir / "run_config.json").open("w") as f:
        json.dump({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, f, indent=2)

    dataset_cls = EchoNextTabularDataset if args.model == "tabular_mlp" else EchoNextDataset
    train_ds = dataset_cls(args.data_dir, "train")
    if args.train_subsample_frac < 1.0:
        n = len(train_ds)
        n_sub = max(1, int(n * args.train_subsample_frac))
        rng = np.random.default_rng(args.seed)
        indices = rng.choice(n, size=n_sub, replace=False).tolist()
        train_ds = Subset(train_ds, indices)
        print(f"train subsample: {n_sub}/{n}", flush=True)
    val_ds = dataset_cls(args.data_dir, "val")
    test_ds = dataset_cls(args.data_dir, "test")

    train_loader = make_loader(train_ds, args, shuffle=True)
    val_loader = make_loader(val_ds, args, shuffle=False)
    test_loader = make_loader(test_ds, args, shuffle=False)

    train_labels = labels_from_dataset(train_ds)
    pos_weight = compute_pos_weight(np.asarray(train_labels, dtype=np.float32))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = build_model(args.model, checkpoint=args.checkpoint).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    use_amp = args.amp and device.type == "cuda"

    best_score = -float("inf")
    bad_epochs = 0
    best_path = args.output_dir / "best_model.pt"
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum = 0.0
        count_sum = 0
        for step, (_, waveform, labels, tabular) in enumerate(train_loader, start=1):
            if args.limit_train_batches and step > args.limit_train_batches:
                break
            waveform = waveform.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            tabular = tabular.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model((waveform, tabular))
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach().cpu()) * waveform.shape[0]
            count_sum += waveform.shape[0]
            if args.log_every and step % args.log_every == 0:
                elapsed = max(time.time() - t0, 1e-6)
                print(
                    f"epoch={epoch} step={step}/{len(train_loader)} "
                    f"loss={float(loss.detach().cpu()):.5f} samples/s={count_sum/elapsed:.1f}",
                    flush=True,
                )

        val_payload = evaluate_torch(model, val_loader, criterion, device, use_amp, args.limit_eval_batches)
        val_summary = write_metrics(args.output_dir, "val", val_payload["labels"], val_payload["probs"])
        score = checkpoint_score(
            val_summary, args.monitor, shd_label=SHD_LABEL, loss=float(val_payload["loss"]),
        )
        improved = score > best_score or not best_path.exists()
        if improved:
            best_score = score
            bad_epochs = 0
            torch.save({"epoch": epoch, "model": model.state_dict(), "best_score": best_score,
                        "monitor": args.monitor, "label_columns": LABEL_COLUMNS}, best_path)
            np.save(args.output_dir / "val_probs_best.npy", val_payload["probs"].astype(np.float32))
        else:
            bad_epochs += 1

        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(count_sum, 1),
            "val_loss": val_payload["loss"],
            "val_mean_auroc": val_summary["mean_auroc"],
            "val_mean_auprc": val_summary["mean_auprc"],
            "val_balanced_score": val_summary["balanced_score"],
            f"val_{SHD_LABEL}_auroc": val_summary.get(f"{SHD_LABEL}_auroc", float("nan")),
            f"val_{SHD_LABEL}_auprc": val_summary.get(f"{SHD_LABEL}_auprc", float("nan")),
            "best_score": best_score,
            "selection_metric": args.monitor,
            "selection_score": score,
            "improved": int(improved),
            "bad_epochs": bad_epochs,
            "epoch_seconds": time.time() - t0,
        }
        append_history(args.output_dir, row)
        print(
            f"epoch={epoch} train_loss={row['train_loss']:.5f} val_loss={row['val_loss']:.5f} "
            f"val_mean_auroc={row['val_mean_auroc']:.4f} val_mean_auprc={row['val_mean_auprc']:.4f} "
            f"val_shd_auprc={row[f'val_{SHD_LABEL}_auprc']:.4f} "
            f"monitor={args.monitor} selection_score={score:.6f} bad_epochs={bad_epochs}",
            flush=True,
        )
        if epoch >= args.min_epochs and bad_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch}", flush=True)
            break

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    for split, loader in (("val", val_loader), ("test", test_loader)):
        payload = evaluate_torch(model, loader, criterion, device, use_amp, args.limit_eval_batches)
        summary = write_metrics(args.output_dir, split, payload["labels"], payload["probs"])
        print(
            f"{split}: mean_auroc={summary['mean_auroc']:.4f} mean_auprc={summary['mean_auprc']:.4f} "
            f"shd_auroc={summary.get(f'{SHD_LABEL}_auroc', float('nan')):.4f} "
            f"shd_auprc={summary.get(f'{SHD_LABEL}_auprc', float('nan')):.4f}",
            flush=True,
        )


def _fit_estimator(model_name: str, args: argparse.Namespace, x: np.ndarray, y: np.ndarray, label_idx: int):
    y_i = y[:, label_idx].astype(int)
    pos = int((y_i == 1).sum())
    neg = int((y_i == 0).sum())
    if pos == 0 or neg == 0:
        return None
    if model_name == "tabular_lr":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=args.logistic_c,
                max_iter=args.logistic_max_iter,
                class_weight="balanced",
                solver="liblinear",
                random_state=args.seed,
            ),
        ).fit(x, y_i)
    if model_name == "tabular_xgboost":
        if XGBClassifier is None:
            raise ImportError("xgboost is not installed")
        return XGBClassifier(
            n_estimators=args.xgboost_n_estimators,
            max_depth=args.xgboost_max_depth,
            learning_rate=args.xgboost_learning_rate,
            subsample=args.xgboost_subsample,
            colsample_bytree=args.xgboost_colsample_bytree,
            reg_lambda=args.weight_decay or 1e-3,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=args.xgboost_n_jobs,
            random_state=args.seed + label_idx,
            scale_pos_weight=neg / max(pos, 1),
        ).fit(x, y_i)
    raise ValueError(model_name)


def _predict(estimator: Any, fallback: float, x: np.ndarray) -> np.ndarray:
    if estimator is None:
        return np.full(x.shape[0], fallback, dtype=np.float32)
    return estimator.predict_proba(x)[:, 1].astype(np.float32)


def train_cpu(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    clear_previous_outputs(args.output_dir)
    with (args.output_dir / "run_config.json").open("w") as f:
        json.dump({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, f, indent=2)

    train_x, train_y = load_tabular_numpy(args.data_dir, "train")
    val_x, val_y = load_tabular_numpy(args.data_dir, "val")
    test_x, test_y = load_tabular_numpy(args.data_dir, "test")

    if args.train_subsample_frac < 1.0:
        rng = np.random.default_rng(args.seed)
        n = len(train_x)
        n_sub = max(1, int(n * args.train_subsample_frac))
        idx = rng.choice(n, size=n_sub, replace=False)
        train_x, train_y = train_x[idx], train_y[idx]
        print(f"train subsample: {n_sub}/{n} frac={args.train_subsample_frac}", flush=True)

    prevalences = np.nanmean(train_y, axis=0).astype(np.float32)
    estimators = []
    for i, label in enumerate(LABEL_COLUMNS):
        t0 = time.time()
        est = _fit_estimator(args.model, args, train_x, train_y, i)
        estimators.append(est)
        print(f"fit {args.model} label={label} seconds={time.time()-t0:.1f}", flush=True)

    joblib.dump(
        {"model": args.model, "estimators": estimators, "prevalences": prevalences, "label_columns": LABEL_COLUMNS},
        args.output_dir / "model.joblib",
    )

    for split, x, y in (("val", val_x, val_y), ("test", test_x, test_y)):
        probs = np.column_stack([
            _predict(est, float(prevalences[i]), x) for i, est in enumerate(estimators)
        ])
        summary = write_metrics(args.output_dir, split, y, probs)
        print(
            f"{split}: mean_auroc={summary['mean_auroc']:.4f} mean_auprc={summary['mean_auprc']:.4f} "
            f"shd_auroc={summary.get(f'{SHD_LABEL}_auroc', float('nan')):.4f}",
            flush=True,
        )


def load_config_into_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.config:
        import yaml
        with args.config.open() as f:
            cfg = yaml.safe_load(f) or {}
        for k, v in cfg.items():
            if k in ("data_dir", "output_dir", "checkpoint") and v is not None:
                v = Path(v)
            setattr(args, k, v)
    if args.model is None:
        raise ValueError("--model or --config with 'model' key is required")
    if args.data_dir is None:
        args.data_dir = Path("/data2/jiacong_working/data/physionet.org/files/echonext/1.1.1")
    if args.output_dir is None:
        raise ValueError("--output_dir or --config with 'output_dir' key is required")
    return args


def main() -> None:
    args = parse_args()
    args = load_config_into_args(args)
    args = apply_defaults(args)
    if args.model in CPU_BASELINES:
        train_cpu(args)
    elif args.model in TORCH_BASELINES:
        train_torch(args)
    else:
        raise ValueError(args.model)


if __name__ == "__main__":
    main()
