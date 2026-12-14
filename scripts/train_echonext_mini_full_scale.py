#!/usr/bin/env python3
"""From-scratch three-seed training and fusion pipeline on the EchoNext-Mini Dataset.

Trains ECGFounder-Frozen (G), DGRNet (S), and ECGFounder-FT (with 8-point seed-2026
validation search over backbone LR in {3e-6, 1e-5, 3e-5, 1e-4} x EMA in {0, 0.995})
on the patient-disjoint 85% D_expert partition of EchoNext-Mini, then fits calibrated
G+S fusion and DGRNetx2 on the held-out 15% D_fusion partition.

All recipes are read directly from configs/recipes/echonext_mini/*.json and all outputs
are written under checkpoints/echonext_mini/ (git-ignored).
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import itertools
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from echonext_mini_baselines.constants import LABEL_COLUMNS as EN_LABELS  # noqa: E402
from echonext_mini_baselines.metrics import compute_metrics, metric_summary  # noqa: E402
from shd.data.patient_subset import multilabel_patient_partition  # noqa: E402
from shd.experiments.echonext_abcd import BoundedNpy  # noqa: E402
from shd.experiments.echonext_budget import apply_fusion, calibrate, calibrated  # noqa: E402
from shd.experiments.echonext_calgrid_bce import bce_ranking_loss, equal_patient_weights, grid_alpha  # noqa: E402
from shd.models import ModelConfig  # noqa: E402
from shd.models.specialist_next import build_next_model  # noqa: E402
from shd.protocol.recipes import EMA_VALUES, FT_RATES, ft_id  # noqa: E402
from shd.training.losses import extract_logits  # noqa: E402
from shd.training.trainer import TrainerConfig, _build_optimizer, _ratio_cosine_scheduler  # noqa: E402
from shd.utils.paths import get_path  # noqa: E402

SEEDS = (2026, 2027, 2028)
PAIRS = ((2026, 2027), (2026, 2028), (2027, 2028))
TABULAR_COLS = (
    "sex",
    "age_at_ecg",
    "ventricular_rate",
    "atrial_rate",
    "pr_interval",
    "qrs_duration",
    "qt_corrected",
)


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class EchoNextPartitionDataset(Dataset):
    """EchoNext-Mini split dataset with 250->500 Hz linear resampling and D_expert stats."""

    def __init__(
        self,
        waveforms_path: Path,
        tabular_raw: np.ndarray,
        labels: np.ndarray,
        indices: np.ndarray,
        stats: dict[str, list[float]],
    ) -> None:
        self.wave_reader = BoundedNpy(waveforms_path)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.tab_raw = np.asarray(tabular_raw, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.wave_mean = np.asarray(stats["waveform_mean"], dtype=np.float32)[:, None]
        self.wave_std = np.maximum(np.asarray(stats["waveform_std"], dtype=np.float32)[:, None], 1e-6)
        self.tab_med = np.asarray(stats["tabular_median"], dtype=np.float32)
        self.tab_mean = np.asarray(stats["tabular_mean"], dtype=np.float32)
        self.tab_std = np.maximum(np.asarray(stats["tabular_std"], dtype=np.float32), 1e-6)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = int(self.indices[i])
        w_raw = np.asarray(self.wave_reader.take([idx])[0], dtype=np.float32)
        # (1, 2500, 12) -> (12, 2500) -> linear interpolate to (12, 5000)
        w = torch.from_numpy(w_raw[0].T.copy()).unsqueeze(0)
        w = F.interpolate(w, size=5000, mode="linear", align_corners=False).squeeze(0).numpy()
        w = (w - self.wave_mean) / self.wave_std

        t = self.tab_raw[idx].copy()
        nan_mask = ~np.isfinite(t)
        if nan_mask.any():
            t[nan_mask] = self.tab_med[nan_mask]
        t = (t - self.tab_mean) / self.tab_std
        return torch.from_numpy(w.astype(np.float32)), torch.from_numpy(t.astype(np.float32)), torch.from_numpy(self.labels[idx])


def _extract_raw_tabular(df: pd.DataFrame) -> np.ndarray:
    cols = []
    for c in TABULAR_COLS:
        if c == "sex":
            s = df["sex"].astype(str).str.strip().str.lower()
            arr = np.where(s.isin(["m", "male", "1"]), 1.0, np.where(s.isin(["f", "female", "0"]), 0.0, np.nan))
            cols.append(arr.astype(np.float32))
        else:
            cols.append(pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float32))
    return np.column_stack(cols).astype(np.float32)


def prepare_manifests(data_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Create 85/15 patient-disjoint D_expert / D_fusion partition and standardization stats."""
    m_dir = out_dir / "manifests"
    m_dir.mkdir(parents=True, exist_ok=True)
    stats_path = m_dir / "normalization_stats.json"
    part_path = m_dir / "train_patient_partition.csv"

    meta = pd.read_csv(data_dir / "echonext_metadata_100k.csv")
    tr_df = meta[meta["split"].eq("train")].reset_index(drop=True)
    if not part_path.exists():
        y_tr = tr_df[list(EN_LABELS)].to_numpy(dtype=np.float32)
        pkeys = tr_df["patient_key"].to_numpy()
        expert_idx, fusion_idx = multilabel_patient_partition(pkeys, y_tr, fraction=0.85, seed=2026)
        part_df = pd.DataFrame(
            {
                "row_index": np.arange(len(tr_df), dtype=np.int64),
                "patient_key": pkeys,
                "partition": np.where(np.isin(np.arange(len(tr_df)), expert_idx), "expert", "fusion"),
            }
        )
        part_df.to_csv(part_path, index=False)
    else:
        part_df = pd.read_csv(part_path)
        expert_idx = part_df.loc[part_df["partition"].eq("expert"), "row_index"].to_numpy(dtype=np.int64)

    if not stats_path.exists():
        rng = np.random.default_rng(2026)
        sample_idx = np.sort(rng.choice(expert_idx, size=min(10000, len(expert_idx)), replace=False))
        reader = BoundedNpy(data_dir / "EchoNext_train_waveforms.npy")
        sums = np.zeros(12, dtype=np.float64)
        sq_sums = np.zeros(12, dtype=np.float64)
        n_pts = 0
        for s in range(0, len(sample_idx), 512):
            chunk = np.asarray(reader.take(sample_idx[s : s + 512]), dtype=np.float32)
            # (B, 1, 2500, 12) -> (B, 12, 2500)
            x = np.transpose(chunk[:, 0, :, :], (0, 2, 1)).astype(np.float64)
            sums += x.sum(axis=(0, 2))
            sq_sums += (x * x).sum(axis=(0, 2))
            n_pts += x.shape[0] * x.shape[2]
        w_mean = sums / n_pts
        w_std = np.sqrt(np.maximum(sq_sums / n_pts - w_mean * w_mean, 1e-12))

        tab_raw = _extract_raw_tabular(tr_df)[expert_idx]
        t_med = np.nanmedian(tab_raw, axis=0)
        filled = np.where(np.isfinite(tab_raw), tab_raw, t_med[None, :])
        t_mean = filled.mean(axis=0)
        t_std = np.maximum(filled.std(axis=0), 1e-6)
        stats = {
            "waveform_mean": w_mean.tolist(),
            "waveform_std": w_std.tolist(),
            "tabular_median": t_med.tolist(),
            "tabular_mean": t_mean.tolist(),
            "tabular_std": t_std.tolist(),
            "n_expert_ecgs": int(len(expert_idx)),
        }
        stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    else:
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
    return stats


def load_recipe(model_kind: str, seed: int, backbone_lr: float | None = None, ema_decay: float | None = None) -> dict[str, Any]:
    recipe_dir = get_path("recipes", "echonext_mini")
    fname = {
        "DGRNET": "dgrnet_seed2026.json",
        "FROZEN": "ecgfounder_frozen_seed2026.json",
        "FT": "ecgfounder_ft_seed2026.json",
    }[model_kind]
    cfg = copy.deepcopy(json.loads((recipe_dir / fname).read_text(encoding="utf-8")))
    cfg["model"]["initialization_seed"] = int(seed)
    cfg["trainer"]["seed"] = int(seed)
    if model_kind in {"FROZEN", "FT"}:
        cfg["model"]["checkpoint"] = str(get_path("checkpoints", "ecgfounder_pretrained_weights"))
    if backbone_lr is not None:
        cfg["trainer"]["ecgfounder_lr"] = float(backbone_lr)
    if ema_decay is not None:
        cfg["ema_decay"] = float(ema_decay)
    return cfg


@torch.no_grad()
def _predict_loader(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, ys = [], []
    use_amp = device.type == "cuda"
    for w, t, y in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = extract_logits(model((w.to(device, non_blocking=True), t.to(device, non_blocking=True))))
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(probs, axis=0), np.concatenate(ys, axis=0)


def train_one(
    cfg: dict[str, Any],
    trial_dir: Path,
    train_loader: DataLoader,
    val_loader: DataLoader,
    fusion_loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    trial_dir.mkdir(parents=True, exist_ok=True)
    done_path = trial_dir / "completed.json"
    if done_path.exists():
        return json.loads(done_path.read_text(encoding="utf-8"))

    seed = int(cfg["trainer"]["seed"])
    _seed_all(seed)
    model = build_next_model(ModelConfig.from_dict(cfg["model"])).to(device)
    ema_decay = float(cfg.get("ema_decay", 0.0))
    ema_model = copy.deepcopy(model).to(device) if ema_decay > 0 else None

    t_cfg = TrainerConfig(
        epochs=int(cfg["trainer"].get("epochs", 40)),
        min_epochs=int(cfg["trainer"].get("min_epochs", 14)),
        patience=int(cfg["trainer"].get("patience", 10)),
        batch_size=int(cfg["trainer"].get("batch_size", 128)),
        lr=float(cfg["trainer"].get("lr", 5e-4)),
        ecgfounder_lr=float(cfg["trainer"].get("ecgfounder_lr", 1e-4)),
        weight_decay=float(cfg["trainer"].get("weight_decay", 5e-4)),
        grad_clip=float(cfg["trainer"].get("grad_clip", 1.0)),
    )
    optimizer = _build_optimizer(model, t_cfg)
    scheduler = _ratio_cosine_scheduler(optimizer, t_cfg.epochs, warmup_epochs=2, min_ratio=0.01)
    rank_w = float(cfg.get("loss_config", {}).get("ranking_weight", 0.0))

    best_score = -1.0
    best_epoch = 0
    bad_epochs = 0
    history_rows = []
    step = 0
    use_amp = device.type == "cuda"

    for epoch in range(1, t_cfg.epochs + 1):
        model.train()
        loss_sum = 0.0
        n_batches = 0
        for w, t, y in train_loader:
            w = w.to(device, non_blocking=True)
            t = t.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = extract_logits(model((w, t)))
            loss = bce_ranking_loss(logits.float(), y.float(), ranking_weight=rank_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg.grad_clip)
            optimizer.step()
            step += 1
            if ema_model is not None:
                eff = min(ema_decay, (1 + step) / (10 + step))
                with torch.no_grad():
                    for p, q in zip(ema_model.parameters(), model.parameters()):
                        p.lerp_(q.detach(), 1.0 - eff)
                    for p, q in zip(ema_model.buffers(), model.buffers()):
                        p.copy_(q)
            loss_sum += float(loss.item())
            n_batches += 1
        scheduler.step()

        eval_net = ema_model if ema_model is not None else model
        val_probs, val_y = _predict_loader(eval_net, val_loader, device)
        val_metrics = compute_metrics(val_y, val_probs)
        val_sum = metric_summary(val_metrics)
        bal = 0.5 * (val_sum["mean_auprc"] + val_sum["mean_auroc"])
        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / max(n_batches, 1),
                "val_mean_auprc": val_sum["mean_auprc"],
                "val_mean_auroc": val_sum["mean_auroc"],
                "val_balanced_score": bal,
            }
        )
        if bal > best_score:
            best_score = bal
            best_epoch = epoch
            bad_epochs = 0
            torch.save({"model": eval_net.state_dict(), "epoch": epoch, "val_balanced_score": bal}, trial_dir / "best_model.pt")
        else:
            bad_epochs += 1
        if epoch >= t_cfg.min_epochs and bad_epochs >= t_cfg.patience:
            break

    pd.DataFrame(history_rows).to_csv(trial_dir / "history.csv", index=False)
    best_state = torch.load(trial_dir / "best_model.pt", map_location="cpu", weights_only=False)
    eval_net = ema_model if ema_model is not None else model
    eval_net.load_state_dict(best_state["model"], strict=True)

    for split_name, loader in (("val", val_loader), ("fusion", fusion_loader)):
        p_arr, y_arr = _predict_loader(eval_net, loader, device)
        np.save(trial_dir / f"{split_name}_probs.npy", p_arr)
        np.save(trial_dir / f"{split_name}_labels.npy", y_arr)
        m = compute_metrics(y_arr, p_arr)
        s = metric_summary(m)
        (trial_dir / f"{split_name}_summary.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")

    done = {
        "passed": True,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_balanced_score": best_score,
        "checkpoint_sha256": _sha256(trial_dir / "best_model.pt"),
    }
    done_path.write_text(json.dumps(done, indent=2) + "\n", encoding="utf-8")
    return done


def fit_fusions(out_dir: Path, fusion_pkeys: np.ndarray) -> None:
    """Fit calibrated G+S fusion and DGRNetx2 on held-out D_fusion (patient-weighted)."""
    w_pat = equal_patient_weights(fusion_pkeys)
    for seed in SEEDS:
        g_dir = out_dir / f"trials/FROZEN_seed{seed}"
        s_dir = out_dir / f"trials/DGRNET_seed{seed}"
        if not (g_dir / "fusion_probs.npy").exists() or not (s_dir / "fusion_probs.npy").exists():
            continue
        p_g = np.load(g_dir / "fusion_probs.npy")
        p_s = np.load(s_dir / "fusion_probs.npy")
        y_f = np.load(g_dir / "fusion_labels.npy")
        cal_g, cal_s = calibrate(p_g, y_f, w_pat), calibrate(p_s, y_f, w_pat)
        alphas = grid_alpha(calibrated(p_g, cal_g), calibrated(p_s, cal_s), y_f, w_pat, penalty=0.01)
        model_doc = {"kind": "probability", "calibration": True, "recipe": "cal_grid", "alpha": alphas, "cal_a": cal_g, "cal_c": cal_s}
        f_dir = out_dir / f"fusion/GS_ECG/seed{seed}"
        f_dir.mkdir(parents=True, exist_ok=True)
        (f_dir / "model.json").write_text(json.dumps(model_doc, indent=2) + "\n", encoding="utf-8")
        val_p = apply_fusion(np.load(g_dir / "val_probs.npy"), np.load(s_dir / "val_probs.npy"), model_doc)
        np.save(f_dir / "val_probs.npy", val_p)

    for a, c in PAIRS:
        da = out_dir / f"trials/DGRNET_seed{a}"
        dc = out_dir / f"trials/DGRNET_seed{c}"
        if not (da / "fusion_probs.npy").exists() or not (dc / "fusion_probs.npy").exists():
            continue
        p_a, p_c, y_f = np.load(da / "fusion_probs.npy"), np.load(dc / "fusion_probs.npy"), np.load(da / "fusion_labels.npy")
        cal_a, cal_c = calibrate(p_a, y_f, w_pat), calibrate(p_c, y_f, w_pat)
        alphas = grid_alpha(calibrated(p_a, cal_a), calibrated(p_c, cal_c), y_f, w_pat, penalty=0.01)
        model_doc = {"kind": "probability", "calibration": True, "recipe": "cal_grid", "alpha": alphas, "cal_a": cal_a, "cal_c": cal_c}
        f_dir = out_dir / f"fusion/DGRNet_x2/seed{a}_seed{c}"
        f_dir.mkdir(parents=True, exist_ok=True)
        (f_dir / "model.json").write_text(json.dumps(model_doc, indent=2) + "\n", encoding="utf-8")
        val_p = apply_fusion(np.load(da / "val_probs.npy"), np.load(dc / "val_probs.npy"), model_doc)
        np.save(f_dir / "val_probs.npy", val_p)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=get_path("processed", "echonext_mini"))
    parser.add_argument("--output-dir", type=Path, default=get_path("checkpoints", "echonext_mini"))
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true", help="Verify recipes and EchoNext-Mini inputs without training.")
    args = parser.parse_args()

    recipe_dir = get_path("recipes", "echonext_mini")
    if args.dry_run:
        report = {
            "data_dir_exists": args.data_dir.exists(),
            "output_dir": str(args.output_dir),
            "recipes": sorted(p.name for p in recipe_dir.glob("*.json")),
            "ecgfounder_pretrained_exists": get_path("checkpoints", "ecgfounder_pretrained_weights").exists(),
        }
        print(json.dumps(report, indent=2))
        return

    stats = prepare_manifests(args.data_dir, args.output_dir)
    meta = pd.read_csv(args.data_dir / "echonext_metadata_100k.csv")
    tr_df = meta[meta["split"].eq("train")].reset_index(drop=True)
    va_df = meta[meta["split"].eq("val")].reset_index(drop=True)
    part_df = pd.read_csv(args.output_dir / "manifests/train_patient_partition.csv")
    expert_idx = part_df.loc[part_df["partition"].eq("expert"), "row_index"].to_numpy(dtype=np.int64)
    fusion_idx = part_df.loc[part_df["partition"].eq("fusion"), "row_index"].to_numpy(dtype=np.int64)

    tr_tab, va_tab = _extract_raw_tabular(tr_df), _extract_raw_tabular(va_df)
    tr_y = tr_df[list(EN_LABELS)].to_numpy(dtype=np.float32)
    va_y = va_df[list(EN_LABELS)].to_numpy(dtype=np.float32)

    ds_exp = EchoNextPartitionDataset(args.data_dir / "EchoNext_train_waveforms.npy", tr_tab, tr_y, expert_idx, stats)
    ds_fus = EchoNextPartitionDataset(args.data_dir / "EchoNext_train_waveforms.npy", tr_tab, tr_y, fusion_idx, stats)
    ds_val = EchoNextPartitionDataset(args.data_dir / "EchoNext_val_waveforms.npy", va_tab, va_y, np.arange(len(va_df)), stats)

    tr_loader = DataLoader(ds_exp, batch_size=128, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    fu_loader = DataLoader(ds_fus, batch_size=256, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    va_loader = DataLoader(ds_val, batch_size=256, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    device = torch.device(args.device)

    for kind in ("DGRNET", "FROZEN"):
        for seed in SEEDS:
            train_one(load_recipe(kind, seed), args.output_dir / f"trials/{kind}_seed{seed}", tr_loader, va_loader, fu_loader, device)

    # 8-point seed-2026 validation grid search for ECGFounder-FT
    search_rows = []
    for lr, ema in itertools.product(FT_RATES, EMA_VALUES):
        cid = ft_id(lr, ema)
        done = train_one(load_recipe("FT", 2026, lr, ema), args.output_dir / f"trials/{cid}_seed2026", tr_loader, va_loader, fu_loader, device)
        search_rows.append({"condition": cid, "backbone_lr": lr, "ema_decay": ema, "score": done["best_balanced_score"]})
    search_rows.sort(key=lambda r: (-r["score"], r["backbone_lr"], r["ema_decay"]))
    best_ft = search_rows[0]
    (args.output_dir / "selection").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(search_rows).to_csv(args.output_dir / "selection/ft_validation_ranking.csv", index=False)
    (args.output_dir / "selection/ft_selection.json").write_text(json.dumps({"selected": best_ft}, indent=2) + "\n", encoding="utf-8")

    for seed in SEEDS[1:]:
        train_one(
            load_recipe("FT", seed, best_ft["backbone_lr"], best_ft["ema_decay"]),
            args.output_dir / f"trials/{best_ft['condition']}_seed{seed}",
            tr_loader,
            va_loader,
            fu_loader,
            device,
        )

    fit_fusions(args.output_dir, tr_df.loc[fusion_idx, "patient_key"].to_numpy())
    print("EchoNext-Mini full-scale training and D_fusion calibration/fusion completed.")


if __name__ == "__main__":
    main()
