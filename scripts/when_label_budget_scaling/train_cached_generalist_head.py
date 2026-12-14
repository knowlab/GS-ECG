#!/usr/bin/env python3
"""Fast exact-head trainer for ECGFounder-Frozen using pre-extracted bf16 ecg_seq tokens."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shd.constants import LABEL_COLUMNS
from shd.data.test_guard import verify_test_locks
from shd.training.audit import parameter_count
from shd.training.trainer import TrainerConfig, _build_optimizer, _ratio_cosine_scheduler
from shd.utils.paths import get_path
from shd.protocol.dataset import metrics_v6, v6_objective
from shd.protocol.recipes import build_v6_model, get_v6_recipe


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


class CachedSeqDataset(Dataset):
    def __init__(
        self,
        seq_u16: np.ndarray,
        tabs: torch.Tensor,
        labels: torch.Tensor,
        orig_rows: np.ndarray,
    ) -> None:
        self.seq = torch.from_numpy(np.ascontiguousarray(seq_u16)).view(torch.bfloat16)
        self.tabs = tabs
        self.labels = labels
        self.orig_rows = np.asarray(orig_rows, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.orig_rows))

    def __getitem__(self, idx: int):
        return self.orig_rows[idx], self.seq[idx], self.labels[idx], self.tabs[idx]


def _head_forward(model: torch.nn.Module, seq: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
    ecg_t = model.ecg_proj(seq)
    fused = model.fusion_dropout(model.fusion_norm(ecg_t))
    tokens = [fused]
    if model.use_global_token:
        gt = model.global_proj(torch.cat([fused.mean(dim=1), tab], dim=-1)).unsqueeze(1)
        tokens.append(gt)
    if model.use_tabular_token:
        tt = model.tabular_proj(tab).unsqueeze(1)
        tokens.append(tt)
    logits, _ = model.head(torch.cat(tokens, dim=1))
    return logits


@torch.no_grad()
def _predict_cached(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    ids_l, y_l, p_l = [], [], []
    use_amp = device.type == "cuda"
    for ids, seq, y, tab in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = _head_forward(model, seq.to(device, non_blocking=True), tab.to(device, non_blocking=True))
        probs = logits.float().sigmoid().cpu().numpy()
        assert np.isfinite(probs).all()
        ids_l.append(ids.numpy())
        y_l.append(y.numpy())
        p_l.append(probs)
    return np.concatenate(ids_l, 0), np.concatenate(y_l, 0), np.concatenate(p_l, 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--indices-file", type=Path, required=True)
    ap.add_argument("--eval-indices-file", type=Path, default=None, help="Optional extra expert-subset split to export probs on (e.g. OOF fold)")
    ap.add_argument("--eval-name", type=str, default="oof")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--skip-val-export", action="store_true")
    args = ap.parse_args()

    out_dir = args.output_dir.resolve()
    done_path = out_dir / "completed.json"
    if done_path.exists() and json.loads(done_path.read_text(encoding="utf-8")).get("passed"):
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    locks_dir = get_path("checkpoints", "governance_locks")
    verify_test_locks(locks_dir)
    t0 = time.monotonic()
    torch.set_float32_matmul_precision("high")

    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    m_dir = runs_dir / "manifests"
    cache_dir = runs_dir / "shared_g_cache"

    cfg = get_v6_recipe("ECGFounder-Frozen", seed=args.seed)
    tc = TrainerConfig.from_dict(cfg["trainer"])

    expert_idx = np.load(cache_dir / "expert_indices.npy").astype(np.int64)
    val_idx = np.load(cache_dir / "val_indices.npy").astype(np.int64)
    pos_map = np.full(int(expert_idx.max()) + 1, -1, dtype=np.int64)
    pos_map[expert_idx] = np.arange(len(expert_idx), dtype=np.int64)

    stats = json.loads((m_dir / "normalization_stats.json").read_text(encoding="utf-8"))
    tab_med = np.asarray(stats["tabular_median"], dtype=np.float32)
    tab_mean = np.asarray(stats["tabular_mean"], dtype=np.float32)
    tab_std = np.asarray(stats["tabular_std"], dtype=np.float32)

    raw_tr_tab = np.load(m_dir / "train_tabular_raw.npy").astype(np.float32)
    norm_tr_tab = torch.from_numpy(((np.where(np.isnan(raw_tr_tab), tab_med, raw_tr_tab) - tab_mean) / tab_std).astype(np.float32))
    tr_labels = torch.from_numpy(np.load(m_dir / "train_labels.npy").astype(np.float32))

    raw_va_tab = np.load(m_dir / "val_tabular_raw.npy").astype(np.float32)
    norm_va_tab = torch.from_numpy(((np.where(np.isnan(raw_va_tab), tab_med, raw_va_tab) - tab_mean) / tab_std).astype(np.float32))
    va_labels = torch.from_numpy(np.load(m_dir / "val_labels.npy").astype(np.float32))

    exp_mm = np.load(cache_dir / "expert_ecg_seq_bf16_u16.npy", mmap_mode="r")
    val_u16 = np.load(cache_dir / "val_ecg_seq_bf16_u16.npy")

    tr_rows = np.load(args.indices_file).astype(np.int64)
    tr_pos = pos_map[tr_rows]
    assert (tr_pos >= 0).all()

    ds_train = CachedSeqDataset(exp_mm[tr_pos], norm_tr_tab[tr_rows], tr_labels[tr_rows], tr_rows)
    np.testing.assert_array_equal(val_idx, np.arange(len(val_idx)))
    ds_val = CachedSeqDataset(val_u16, norm_va_tab[val_idx], va_labels[val_idx], val_idx)

    bs = int(cfg["trainer"]["batch_size"])
    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(ds_train, batch_size=bs, shuffle=True, generator=gen, num_workers=0, pin_memory=True)
    val_loader = DataLoader(ds_val, batch_size=bs, shuffle=False, num_workers=0, pin_memory=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    _seed_all(args.seed)
    model = build_v6_model(cfg)
    total_params = parameter_count(model, False)
    trainable_params = parameter_count(model, True)
    model.ecgfounder = None  # exact identical head modules and initialization seeds
    model = model.to(device)
    ema = copy.deepcopy(model).requires_grad_(False).eval() if cfg.get("ema_decay") else None

    optimizer = _build_optimizer(model, tc)
    scheduler = _ratio_cosine_scheduler(optimizer, tc)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    pos_weight = torch.tensor(stats["pos_weight"], dtype=torch.float32, device=device)

    best_score = -math.inf
    best_epoch = 0
    bad_epochs = 0
    ema_steps = 0
    best_state = None
    best_val_probs = None
    best_val_y = None
    best_val_idx = None

    grad_clip = float(tc.grad_clip_norm)
    use_amp = device.type == "cuda"
    for epoch in range(1, int(tc.epochs) + 1):
        model.train()
        for _, seq, y, tab in train_loader:
            optimizer.zero_grad(set_to_none=True)
            s = seq.to(device, non_blocking=True)
            yb = y.to(device, non_blocking=True)
            tb = tab.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = _head_forward(model, s, tb)
            loss = v6_objective(logits.float(), yb, cfg["loss_config"], pos_weight)
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            ema_steps += 1
            if ema is not None:
                _ema_update(ema, model, float(cfg["ema_decay"]), ema_steps)

        eval_net = ema if ema is not None else model
        v_idx, v_y, v_p = _predict_cached(eval_net, val_loader, device)
        val_m = metrics_v6(v_y, v_p)
        score = float(val_m["balanced_score"])
        if score > best_score:
            best_score = score
            best_epoch = epoch
            bad_epochs = 0
            best_state = {k: v.detach().cpu().clone() for k, v in eval_net.state_dict().items()}
            best_val_probs, best_val_y, best_val_idx = v_p, v_y, v_idx
        else:
            bad_epochs += 1
        scheduler.step()
        if epoch >= int(tc.min_epochs) and bad_epochs >= int(tc.patience):
            break

    assert best_state is not None
    model.load_state_dict(best_state, strict=True)
    model.requires_grad_(False).eval()

    if not args.skip_val_export:
        np.save(out_dir / "val_indices.npy", best_val_idx.astype(np.int64))
        np.save(out_dir / "val_labels.npy", best_val_y.astype(np.float32))
        np.save(out_dir / "val_probs.npy", best_val_probs.astype(np.float32))

    if args.eval_indices_file is not None:
        ev_rows = np.load(args.eval_indices_file).astype(np.int64)
        ev_pos = pos_map[ev_rows]
        assert (ev_pos >= 0).all()
        ds_ev = CachedSeqDataset(exp_mm[ev_pos], norm_tr_tab[ev_rows], tr_labels[ev_rows], ev_rows)
        ev_loader = DataLoader(ds_ev, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)
        e_idx, e_y, e_p = _predict_cached(model, ev_loader, device)
        np.save(out_dir / f"{args.eval_name}_indices.npy", e_idx.astype(np.int64))
        np.save(out_dir / f"{args.eval_name}_labels.npy", e_y.astype(np.float32))
        np.save(out_dir / f"{args.eval_name}_probs.npy", e_p.astype(np.float32))

    val_sum = metrics_v6(best_val_y, best_val_probs)
    done = {
        "passed": True,
        "cached_head": True,
        "model_type": "ECGFounder-Frozen",
        "condition": "ECGFounder-Frozen",
        "seed": int(args.seed),
        "train_rows": int(len(tr_rows)),
        "best_epoch": int(best_epoch),
        "best_validation_mean_auprc": float(val_sum["mean_auprc"]),
        "best_validation_mean_auroc": float(val_sum["mean_auroc"]),
        "best_validation_score": float(val_sum["balanced_score"]),
        "parameters": int(total_params),
        "trainable_head_parameters": int(trainable_params),
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "test_evaluated": False,
    }
    (out_dir / "completed.json").write_text(json.dumps(done, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(done, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
