#!/usr/bin/env python3
"""Track 3B: EchoNext-native low-data recipe & S scaling replication + Regret vs frozen MIMIC rule (train+val ONLY)."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.special import expit, logit
from sklearn.cluster import MiniBatchKMeans
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ECGFounder"))

from echonext_mini_baselines.constants import LABEL_COLUMNS as EN_LABELS  # noqa: E402
from echonext_mini_baselines.metrics import compute_metrics as en_compute_metrics, metric_summary as en_metric_summary  # noqa: E402
from net1d import Net1D  # noqa: E402
from shd.constants import LABEL_COLUMNS as MIMIC_LABELS, SHD_LABEL_IDX  # noqa: E402
from shd.data.test_guard import verify_test_locks  # noqa: E402
from shd.experiments.echonext_abcd import BoundedNpy  # noqa: E402
from shd.experiments.echonext_budget import apply_fusion, calibrate, calibrated, logistic_fit, make_model  # noqa: E402
from shd.experiments.echonext_calgrid_bce import equal_patient_weights, grid_alpha  # noqa: E402
from shd.training.losses import extract_logits  # noqa: E402
from shd.training.trainer import TrainerConfig, _build_optimizer, _ratio_cosine_scheduler  # noqa: E402
from shd.utils.paths import get_path  # noqa: E402
from shd.protocol.dataset import v6_objective  # noqa: E402
from shd.protocol.metrics_and_bootstrap import eval_member_bootstrap, generate_patient_seed_draws, summarize_ci  # noqa: E402

PYTHON_BIN = sys.executable
SEEDS = (2026, 2027, 2028)
DGR_PAIRS = ((0, 1), (0, 2), (1, 2))
EN_TO_11_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11]
SHORT_LABELS = ("LVEF", "LVWT", "AS", "AR", "MR", "TR", "PR", "RV", "EFF", "TRV", "SHD")
K11 = len(MIMIC_LABELS)
K12 = len(EN_LABELS)
MUSE_UV_PER_UNIT = 4.88
BUDGET_SEEDS = {100: [101, 102, 103], 300: [301, 302, 303], 1000: [1001, 1002, 1003], 3000: [3001, 3002, 3003], 10000: [10001, 10002, 10003]}
SIZE_PRESETS = {
    "DGRNet-tiny": {"width": 48, "fusion_dim": 128},
    "DGRNet-small": {"width": 96, "fusion_dim": 256},
    "DGRNet": {"width": 192, "fusion_dim": 512},
    "DGRNet-xlarge": {"width": 384, "fusion_dim": 768},
}


def _assert_no_test_path(path: Path) -> None:
    if "test" in path.name.lower():
        raise PermissionError(f"STRICT GUARD BLOCKED test file access: {path}")


def _harmonized_y_from_en_metadata(meta_df: pd.DataFrame) -> np.ndarray:
    comp10 = MIMIC_LABELS[:-1]
    y10 = meta_df[comp10].to_numpy(dtype=np.float32)
    y_shd_no_pasp = np.max(y10, axis=1, keepdims=True)
    return np.concatenate([y10, y_shd_no_pasp], axis=1)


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


def _resample_2500_to_5000_torch(wave: torch.Tensor) -> torch.Tensor:
    x = F.interpolate(wave.squeeze(1).transpose(1, 2).contiguous(), size=5000, mode="linear", align_corners=False)
    return x.transpose(1, 2).unsqueeze(1).contiguous()


class EchoNextRowsDataset(Dataset):
    def __init__(self, waveforms: np.ndarray, labels: np.ndarray, tabs: np.ndarray, rows: np.ndarray) -> None:
        self.waveforms = torch.from_numpy(np.ascontiguousarray(waveforms, dtype=np.float32))
        self.labels = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.float32))
        self.tabs = torch.from_numpy(np.ascontiguousarray(tabs, dtype=np.float32))
        self.rows = np.asarray(rows, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.rows))

    def __getitem__(self, i: int):
        return int(self.rows[i]), self.waveforms[i], self.labels[i], self.tabs[i]


class EchoNextCachedSeqDataset(Dataset):
    def __init__(self, seq_u16: np.ndarray, labels: np.ndarray, tabs: np.ndarray, rows: np.ndarray) -> None:
        self.seq = torch.from_numpy(np.ascontiguousarray(seq_u16)).view(torch.bfloat16)
        self.labels = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.float32))
        self.tabs = torch.from_numpy(np.ascontiguousarray(tabs, dtype=np.float32))
        self.rows = np.asarray(rows, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.rows))

    def __getitem__(self, i: int):
        return int(self.rows[i]), self.seq[i], self.labels[i], self.tabs[i]


def _load_en_raw_arrays() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    en_data = get_path("processed", "echonext_mini")
    en_runs = get_path("checkpoints", "echonext_mini")
    en_stats = json.loads((en_runs / "manifests" / "normalization_stats.json").read_text(encoding="utf-8"))
    meta_all = pd.read_csv(en_data / "echonext_metadata_100k.csv")
    meta = meta_all[meta_all["split"].isin(["train", "val"])].copy()
    del meta_all
    tr_meta = meta[meta["split"] == "train"].reset_index(drop=True)
    va_meta = meta[meta["split"] == "val"].reset_index(drop=True)
    assert len(tr_meta) == 72475 and len(va_meta) == 4626

    tr_y12 = np.load(en_runs / "manifests" / "train_labels.npy").astype(np.float32)
    va_y12 = np.load(en_runs / "manifests" / "val_labels.npy").astype(np.float32)
    raw_tr_t = np.load(en_runs / "manifests" / "train_tabular_raw.npy").astype(np.float32)
    raw_va_t = np.load(en_runs / "manifests" / "val_tabular_raw.npy").astype(np.float32)

    med = np.asarray(en_stats["tabular_median"], dtype=np.float32)
    mean = np.asarray(en_stats["tabular_mean"], dtype=np.float32)
    std = np.asarray(en_stats["tabular_std"], dtype=np.float32)
    tr_tab = ((np.where(np.isfinite(raw_tr_t), raw_tr_t, med) - mean) / std).astype(np.float32)
    va_tab = ((np.where(np.isfinite(raw_va_t), raw_va_t, med) - mean) / std).astype(np.float32)
    return tr_meta, va_meta, tr_y12, va_y12, tr_tab, va_tab, en_stats


def _make_en_cfg(model_tag: str, seed: int) -> dict[str, Any]:
    en_runs = get_path("checkpoints", "echonext_mini")
    if model_tag == "FROZEN":
        cfg = json.loads((en_runs / "configs" / "FROZEN_seed2026.json").read_text(encoding="utf-8"))
    elif model_tag == "FT":
        cfg = json.loads((en_runs / "configs" / "FT_lr1e-4_ema0995_seed2026.json").read_text(encoding="utf-8"))
    else:
        cfg = json.loads((en_runs / "configs" / "DGRNET_seed2026.json").read_text(encoding="utf-8"))
        if model_tag in SIZE_PRESETS and model_tag != "DGRNet":
            cfg["n16_options"] = {"width": int(SIZE_PRESETS[model_tag]["width"])}
            cfg["model"]["fusion_dim"] = int(SIZE_PRESETS[model_tag]["fusion_dim"])
            cfg["condition"] = model_tag
    cfg["model"]["initialization_seed"] = int(seed)
    cfg["trainer"]["seed"] = int(seed)
    return cfg


def extract_cache(device: torch.device) -> Path:
    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    cache_dir = runs_dir / "track3_echonext_gen" / "shared_g_cache"
    if (cache_dir / "cache_manifest.json").exists():
        return cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    en_data = get_path("processed", "echonext_mini")
    author_dir = get_path("checkpoints", "echonext_author_optional")
    tr_w_path = en_data / "EchoNext_train_waveforms.npy"
    va_w_path = en_data / "EchoNext_val_waveforms.npy"
    _assert_no_test_path(tr_w_path)
    _assert_no_test_path(va_w_path)

    _, _, _, _, _, _, en_stats = _load_en_raw_arrays()
    wav_param_path = author_dir / "models/echonext_multilabel_minimodel/waveform_normalization_params.json"
    if not wav_param_path.exists():
        wav_param_path = get_path("manifests", "echonext_mini_waveform_norm_params")
    author_wav_p = json.loads(wav_param_path.read_text(encoding="utf-8"))
    a_mean = np.asarray(author_wav_p["mean"], dtype=np.float32)
    a_std = np.asarray(author_wav_p["std"], dtype=np.float32)
    en_wmean = np.asarray(en_stats["waveform_mean"], dtype=np.float32)
    en_wstd = np.asarray(en_stats["waveform_std"], dtype=np.float32)

    ckpt_path = get_path("checkpoints", "ecgfounder_pretrained_weights")
    net150 = Net1D(
        in_channels=12, base_filters=64, ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024], m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16, stride=2, groups_width=16, verbose=False, use_bn=False, use_do=False,
        n_classes=150, return_features=True,
    ).to(device).eval()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net150.load_state_dict(ckpt["state_dict"], strict=True)
    del ckpt

    v6_m = make_model(_make_en_cfg("FROZEN", 2026)).to(device).eval()
    backbone = v6_m.ecgfounder
    backbone.eval()

    b_tr = BoundedNpy(tr_w_path)
    n_tr = 72475
    g150_tr = np.empty((n_tr, 150), dtype=np.float32)
    pool_tr = np.empty((n_tr, 1024), dtype=np.float32)
    seq_tr_mm = np.lib.format.open_memmap(cache_dir / "train_ecg_seq_bf16_u16.npy", mode="w+", dtype=np.uint16, shape=(n_tr, 20, 1024))

    with torch.no_grad():
        for s in range(0, n_tr, 256):
            idx = np.arange(s, min(s + 256, n_tr), dtype=np.int64)
            raw = b_tr.take(idx)  # (B, 1, 2500, 12)
            # 1) G150 + pooled on physical mV upsampled to 5000
            mv_2500 = ((raw * a_std + a_mean) * np.float32(MUSE_UV_PER_UNIT / 1000.0)).astype(np.float32)
            mv_5000 = _resample_2500_to_5000_torch(torch.from_numpy(mv_2500).to(device))
            gx = mv_5000.squeeze(1).transpose(1, 2).contiguous()
            mu = gx.mean(dim=(1, 2), keepdim=True)
            sd = gx.std(dim=(1, 2), unbiased=False, keepdim=True).clamp_min(1e-8)
            logits150, feat1024 = net150((gx - mu) / sd)
            g150_tr[s : s + len(idx)] = logits150.float().cpu().numpy()
            pool_tr[s : s + len(idx)] = feat1024.float().cpu().numpy()

            # 2) Exact EchoNext-native ecg_seq bf16 tokens
            en_norm = (raw - en_wmean) / en_wstd
            en_5000 = _resample_2500_to_5000_torch(torch.from_numpy(en_norm).to(device))
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                ex = en_5000.squeeze(1).transpose(1, 2).contiguous()
                emu = ex.mean(dim=(1, 2), keepdim=True)
                esd = ex.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
                seq = backbone.forward_sequence((ex - emu) / esd)
            seq_tr_mm[s : s + len(idx)] = seq.to(torch.bfloat16).view(torch.uint16).cpu().numpy()

        seq_tr_mm.flush()
        del seq_tr_mm

        val_raw = np.load(va_w_path, allow_pickle=False).astype(np.float32)
        val_parts = []
        for s in range(0, len(val_raw), 256):
            en_norm = (val_raw[s : s + 256] - en_wmean) / en_wstd
            en_5000 = _resample_2500_to_5000_torch(torch.from_numpy(en_norm).to(device))
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                ex = en_5000.squeeze(1).transpose(1, 2).contiguous()
                emu = ex.mean(dim=(1, 2), keepdim=True)
                esd = ex.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
                seq = backbone.forward_sequence((ex - emu) / esd)
            val_parts.append(seq.to(torch.bfloat16).view(torch.uint16).cpu().numpy())
        val_u16 = np.concatenate(val_parts, axis=0)
        np.save(cache_dir / "val_ecg_seq_bf16_u16.npy", val_u16)

    np.save(cache_dir / "train_g150_logits.npy", g150_tr)
    np.save(cache_dir / "train_g_pooled.npy", pool_tr)
    (cache_dir / "cache_manifest.json").write_text(json.dumps({"train_rows": n_tr, "val_rows": 4626, "test_accessed": False}, indent=2) + "\n")
    del net150, v6_m
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return cache_dir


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


def train_single_en(
    *,
    model_tag: str,
    seed: int,
    train_rows: np.ndarray,
    oof_rows: np.ndarray | None,
    out_dir: Path,
    cached: bool,
    arrays: tuple,
    device: torch.device,
) -> None:
    comp = out_dir / "completed.json"
    if comp.exists() and json.loads(comp.read_text(encoding="utf-8")).get("passed"):
        if oof_rows is None or (out_dir / "oof_probs.npy").exists():
            return
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_y12, va_y12, tr_tab, va_tab, en_stats, b_tr, va_w_norm, tr_seq_mm, va_seq_u16 = arrays

    cfg = _make_en_cfg(model_tag, seed)
    tc = TrainerConfig.from_dict(cfg["trainer"])
    _seed_all(seed)

    model = make_model(cfg)
    if cached:
        assert model_tag == "FROZEN"
        model.ecgfounder = None
    model = model.to(device)
    ema = copy.deepcopy(model).requires_grad_(False).eval() if cfg.get("ema_decay") else None
    optimizer = _build_optimizer(model, tc)
    scheduler = _ratio_cosine_scheduler(optimizer, tc)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    if cached:
        ds_tr = EchoNextCachedSeqDataset(tr_seq_mm[train_rows], tr_y12[train_rows], tr_tab[train_rows], train_rows)
        ds_va = EchoNextCachedSeqDataset(va_seq_u16, va_y12, va_tab, np.arange(len(va_y12), dtype=np.int64))
    else:
        en_wmean = np.asarray(en_stats["waveform_mean"], dtype=np.float32)
        en_wstd = np.asarray(en_stats["waveform_std"], dtype=np.float32)
        tr_w = ((b_tr.take(train_rows) - en_wmean) / en_wstd).astype(np.float32)
        ds_tr = EchoNextRowsDataset(tr_w, tr_y12[train_rows], tr_tab[train_rows], train_rows)
        ds_va = EchoNextRowsDataset(va_w_norm, va_y12, va_tab, np.arange(len(va_y12), dtype=np.int64))

    gen = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(ds_tr, batch_size=int(tc.batch_size), shuffle=True, generator=gen, num_workers=0, pin_memory=True)
    va_loader = DataLoader(ds_va, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)

    use_amp = device.type == "cuda"
    best_score, best_epoch, bad, ema_steps = -math.inf, 0, 0, 0
    best_state, best_val_p = None, None

    @torch.no_grad()
    def _eval_loader(net: torch.nn.Module, ldr: DataLoader) -> tuple[np.ndarray, np.ndarray]:
        net.eval()
        idx_l, p_l = [], []
        for ids, x_in, _, tb in ldr:
            x_d = x_in.to(device, non_blocking=True)
            t_d = tb.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                if cached:
                    logits = _head_forward(net, x_d, t_d)
                else:
                    logits = extract_logits(net((_resample_2500_to_5000_torch(x_d), t_d)))
            idx_l.append(ids.numpy())
            p_l.append(logits.float().sigmoid().cpu().numpy())
        all_i = np.concatenate(idx_l, 0)
        all_p = np.concatenate(p_l, 0)
        order = np.argsort(all_i)
        return all_i[order], all_p[order]

    for epoch in range(1, int(tc.epochs) + 1):
        model.train()
        for _, x_in, yb, tb in tr_loader:
            optimizer.zero_grad(set_to_none=True)
            x_d = x_in.to(device, non_blocking=True)
            y_d = yb.to(device, non_blocking=True)
            t_d = tb.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                if cached:
                    logits = _head_forward(model, x_d, t_d)
                else:
                    logits = extract_logits(model((_resample_2500_to_5000_torch(x_d), t_d)))
            loss = v6_objective(logits.float(), y_d, cfg["loss_config"])
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tc.grad_clip_norm), error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            ema_steps += 1
            if ema is not None:
                _ema_update(ema, model, float(cfg["ema_decay"]), ema_steps)

        eval_net = ema if ema is not None else model
        _, v_p = _eval_loader(eval_net, va_loader)
        vm = en_metric_summary(en_compute_metrics(va_y12, v_p, EN_LABELS), EN_LABELS)
        sc = float(vm["balanced_score"])
        if sc > best_score:
            best_score, best_epoch, bad = sc, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in eval_net.state_dict().items()}
            best_val_p = v_p
        else:
            bad += 1
        scheduler.step()
        if epoch >= int(tc.min_epochs) and bad >= int(tc.patience):
            break

    assert best_state is not None
    model.load_state_dict(best_state, strict=True)
    model.requires_grad_(False).eval()
    np.save(out_dir / "val_probs_12lbl.npy", best_val_p.astype(np.float32))
    np.save(out_dir / "val_probs_11lbl.npy", best_val_p[:, EN_TO_11_IDX].astype(np.float32))

    if oof_rows is not None:
        if cached:
            ds_ev = EchoNextCachedSeqDataset(tr_seq_mm[oof_rows], tr_y12[oof_rows], tr_tab[oof_rows], oof_rows)
        else:
            en_wmean = np.asarray(en_stats["waveform_mean"], dtype=np.float32)
            en_wstd = np.asarray(en_stats["waveform_std"], dtype=np.float32)
            ev_w = ((b_tr.take(oof_rows) - en_wmean) / en_wstd).astype(np.float32)
            ds_ev = EchoNextRowsDataset(ev_w, tr_y12[oof_rows], tr_tab[oof_rows], oof_rows)
        ev_loader = DataLoader(ds_ev, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)
        ev_idx, ev_p = _eval_loader(model, ev_loader)
        np.testing.assert_array_equal(ev_idx, np.sort(oof_rows))
        np.save(out_dir / "oof_indices.npy", ev_idx)
        np.save(out_dir / "oof_probs.npy", ev_p[:, EN_TO_11_IDX].astype(np.float32))

    vm_final = en_metric_summary(en_compute_metrics(va_y12, best_val_p, EN_LABELS), EN_LABELS)
    done = {
        "passed": True, "condition": model_tag, "seed": int(seed), "cached": bool(cached),
        "train_rows": int(len(train_rows)), "best_epoch": int(best_epoch),
        "val_mean_auprc_12": float(vm_final["mean_auprc"]), "val_mean_auroc_12": float(vm_final["mean_auroc"]),
        "test_evaluated": False,
    }
    (out_dir / "completed.json").write_text(json.dumps(done, indent=2) + "\n")
    del model, ema


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", type=str, default="0")
    ap.add_argument("--phase", choices=("all", "train", "analyze"), default="all")
    args = ap.parse_args()

    locks_dir = get_path("checkpoints", "governance_locks")
    verify_test_locks(locks_dir)
    if torch.cuda.is_available() and args.phase in ("all", "train"):
        gpu_idx = 0 if torch.cuda.device_count() == 1 else int(args.gpu)
        device = torch.device(f"cuda:{gpu_idx}")
    else:
        device = torch.device("cpu")

    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    t3_dir = runs_dir / "track3_echonext_gen" / "recipe_runs"
    rep_dir = get_path("results", "root") / "track3_echonext_gen"
    rep_dir.mkdir(parents=True, exist_ok=True)
    t3_dir.mkdir(parents=True, exist_ok=True)

    en_data = get_path("processed", "echonext_mini")
    en_runs = get_path("checkpoints", "echonext_mini")
    tr_w_path = en_data / "EchoNext_train_waveforms.npy"
    va_w_path = en_data / "EchoNext_val_waveforms.npy"
    _assert_no_test_path(tr_w_path)
    _assert_no_test_path(va_w_path)

    tr_meta, va_meta, tr_y12, va_y12, tr_tab, va_tab, en_stats = _load_en_raw_arrays()
    y_val_11 = _harmonized_y_from_en_metadata(va_meta)
    y_tr_11 = _harmonized_y_from_en_metadata(tr_meta)

    patients = np.array(sorted(tr_meta["patient_key"].astype(str).unique()), dtype=object)
    assert len(patients) == 26218
    pt_to_pos = {p: i for i, p in enumerate(patients)}
    row_pt_pos = tr_meta["patient_key"].astype(str).map(pt_to_pos).to_numpy()
    pt_shd = np.zeros(len(patients), dtype=np.int64)
    pt_shd[row_pt_pos[y_tr_11[:, SHD_LABEL_IDX] > 0.5]] = 1
    pt_rows: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(len(patients))]
    for pk, grp in tr_meta.groupby(tr_meta["patient_key"].astype(str), sort=False):
        pt_rows[pt_to_pos[str(pk)]] = np.sort(grp.index.to_numpy(dtype=np.int64))

    cache_dir = runs_dir / "track3_echonext_gen" / "shared_g_cache"
    if args.phase in ("all", "train"):
        cache_dir = extract_cache(device)
        en_wmean = np.asarray(en_stats["waveform_mean"], dtype=np.float32)
        en_wstd = np.asarray(en_stats["waveform_std"], dtype=np.float32)
        va_w_norm = ((np.load(va_w_path, allow_pickle=False).astype(np.float32) - en_wmean) / en_wstd).astype(np.float32)
        b_tr = BoundedNpy(tr_w_path)
        tr_seq_mm = np.load(cache_dir / "train_ecg_seq_bf16_u16.npy", mmap_mode="r")
        va_seq_u16 = np.load(cache_dir / "val_ecg_seq_bf16_u16.npy")
        arrays = (tr_y12, va_y12, tr_tab, va_tab, en_stats, b_tr, va_w_norm, tr_seq_mm, va_seq_u16)

        # Parity check on EchoNext n=300 draw0: e2e FROZEN vs cached FROZEN
        rng0 = np.random.default_rng(301)
        p0_rows = np.sort(np.concatenate([pt_rows[p] for p in rng0.choice(len(patients), size=300, replace=False)]))
        train_single_en(model_tag="FROZEN", seed=2026, train_rows=p0_rows, oof_rows=None, out_dir=t3_dir / "parity_e2e", cached=False, arrays=arrays, device=device)
        train_single_en(model_tag="FROZEN", seed=2026, train_rows=p0_rows, oof_rows=None, out_dir=t3_dir / "parity_cached", cached=True, arrays=arrays, device=device)
        d_e2e = json.loads((t3_dir / "parity_e2e" / "completed.json").read_text())
        d_cac = json.loads((t3_dir / "parity_cached" / "completed.json").read_text())
        dap = abs(d_e2e["val_mean_auprc_12"] - d_cac["val_mean_auprc_12"])
        dau = abs(d_e2e["val_mean_auroc_12"] - d_cac["val_mean_auroc_12"])
        print(f"[EchoNext OOF-cache Parity] |dAUPRC_12|={dap:.6f}, |dAUROC_12|={dau:.6f}", flush=True)
        assert dap <= 0.003, f"EchoNext OOF cache |dAUPRC|={dap} exceeded 0.003"

        for n, seeds in BUDGET_SEEDS.items():
            for d, seed in enumerate(seeds):
                rng = np.random.default_rng(seed)
                chosen_pts = np.sort(rng.choice(len(patients), size=n, replace=False))
                all_rows = np.sort(np.concatenate([pt_rows[p] for p in chosen_pts]))
                draw_dir = t3_dir / f"n{n}_draw{d}"
                train_single_en(model_tag="DGRNet", seed=2026 + d, train_rows=all_rows, oof_rows=None, out_dir=draw_dir / "S", cached=False, arrays=arrays, device=device)
                train_single_en(model_tag="DGRNet", seed=3026 + d, train_rows=all_rows, oof_rows=None, out_dir=draw_dir / "S2", cached=False, arrays=arrays, device=device)
                train_single_en(model_tag="FROZEN", seed=2026 + d, train_rows=all_rows, oof_rows=None, out_dir=draw_dir / "G_echo", cached=False, arrays=arrays, device=device)
                train_single_en(model_tag="FT", seed=2026 + d, train_rows=all_rows, oof_rows=None, out_dir=draw_dir / "G_FT", cached=False, arrays=arrays, device=device)
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                for f, (tr_i, va_i) in enumerate(skf.split(chosen_pts, pt_shd[chosen_pts])):
                    tr_r = np.sort(np.concatenate([pt_rows[p] for p in chosen_pts[tr_i]]))
                    ev_r = np.sort(np.concatenate([pt_rows[p] for p in chosen_pts[va_i]]))
                    train_single_en(model_tag="DGRNet", seed=2026 + d, train_rows=tr_r, oof_rows=ev_r, out_dir=draw_dir / "oof_S" / f"fold{f}", cached=False, arrays=arrays, device=device)
                    train_single_en(model_tag="FROZEN", seed=2026 + d, train_rows=tr_r, oof_rows=ev_r, out_dir=draw_dir / "oof_G" / f"fold{f}", cached=True, arrays=arrays, device=device)
                if n in (300, 1000):
                    for sz in ("DGRNet-tiny", "DGRNet-small", "DGRNet-xlarge"):
                        train_single_en(model_tag=sz, seed=2026 + d, train_rows=all_rows, oof_rows=None, out_dir=draw_dir / f"size_{sz}", cached=False, arrays=arrays, device=device)

        # Prospective Allocation replication at N = 300 on EchoNext
        g150_probs = expit(np.load(cache_dir / "train_g150_logits.npy").astype(np.float32))
        g_pooled = np.load(cache_dir / "train_g_pooled.npy").astype(np.float32)
        pt_g150 = np.zeros((len(patients), 150), dtype=np.float32)
        np.maximum.at(pt_g150, row_pt_pos, g150_probs)
        pt_emb = np.zeros((len(patients), 1024), dtype=np.float32)
        np.add.at(pt_emb, row_pt_pos, g_pooled)
        pt_emb /= np.maximum(np.bincount(row_pt_pos, minlength=len(patients)).astype(np.float32)[:, None], 1.0)
        pt_emb /= np.maximum(np.linalg.norm(pt_emb, axis=1, keepdims=True), 1e-8)

        from scripts.which_deployment_and_transfer.prepare_allocation_manifests import _sqrt_quotas
        pheno_s = np.column_stack([
            np.maximum(pt_g150[:, 15], pt_g150[:, 131]),
            np.maximum(pt_g150[:, 5], pt_g150[:, 32]),
            pt_g150[:, [20, 62, 89, 112, 52, 75, 84, 85]].max(axis=1),
            np.maximum(pt_g150[:, 11], pt_g150[:, 82]),
            np.maximum(pt_g150[:, 26], pt_g150[:, 63]),
            pt_g150[:, [13, 60, 74, 12, 17, 24, 40, 54, 61, 87, 132]].max(axis=1),
        ])
        pz = (pheno_s - pheno_s.mean(0, keepdims=True)) / np.maximum(pheno_s.std(0, keepdims=True), 1e-6)
        g150_st = np.where(pz.max(1) >= 1.0, pz.argmax(1), np.where(pt_g150[:, 0] >= 0.5, 6, 7))
        st_cnt = np.bincount(g150_st, minlength=8)
        for d, seed in enumerate(BUDGET_SEEDS[300]):
            rng = np.random.default_rng(seed)
            base_pts = np.sort(rng.choice(len(patients), size=300, replace=False))
            rng_e = np.random.default_rng(seed + 10000)
            r_1 = np.sort(np.array([int(rng_e.choice(pt_rows[p])) for p in base_pts], dtype=np.int64))
            q_g = _sqrt_quotas(st_cnt, 300)
            rg = np.random.default_rng(seed + 30000)
            pts_g = np.sort(np.concatenate([rg.choice(np.flatnonzero(g150_st == k), size=int(q_g[k]), replace=False) for k in range(8) if q_g[k] > 0]))
            r_g = np.sort(np.concatenate([pt_rows[p] for p in pts_g]))
            cl = MiniBatchKMeans(n_clusters=30, random_state=seed, batch_size=2048, n_init=10).fit_predict(pt_emb)
            q_k = _sqrt_quotas(np.bincount(cl, minlength=30), 300)
            rk = np.random.default_rng(seed + 40000)
            pts_k = np.sort(np.concatenate([rk.choice(np.flatnonzero(cl == k), size=int(q_k[k]), replace=False) for k in range(30) if q_k[k] > 0]))
            r_k = np.sort(np.concatenate([pt_rows[p] for p in pts_k]))
            for sname, srows in (("random_1ecg", r_1), ("g150_phenotype_stratified", r_g), ("g_embed_kmeans_coverage", r_k)):
                ad = t3_dir / f"alloc_N300_{sname}_d{d}"
                train_single_en(model_tag="DGRNet", seed=2026 + d, train_rows=srows, oof_rows=None, out_dir=ad / "S", cached=False, arrays=arrays, device=device)
                train_single_en(model_tag="FROZEN", seed=2026 + d, train_rows=srows, oof_rows=None, out_dir=ad / "G_echo", cached=False, arrays=arrays, device=device)

        if args.phase == "train":
            verify_test_locks(locks_dir)
            print("Completed Track 3B training phase cleanly.", flush=True)
            return

    # Analysis phase: low-data curves (11-label & native 12-label) + Regret + S sizes + allocation N=300
    from scripts.when_label_budget_scaling.analyze_scaling_curves import _safe_calibrate, _safe_grid_alpha, _safe_logit_ridge, _logit_equal
    budget_probs: dict[int, dict[str, list[np.ndarray]]] = {}
    budget_probs_12: dict[int, dict[str, list[np.ndarray]]] = {}
    cap_rows = []
    for n, seeds in BUDGET_SEEDS.items():
        bmap: dict[str, list[np.ndarray]] = {m: [] for m in ("S", "S2", "G_echo", "G_FT", "GS_raw_equal", "GS_logit_equal", "GS_cal_equal_oof", "GS_cal_grid_oof", "GS_logit_ridge_oof", "S_x2_raw_equal", "FT_S_raw_equal")}
        bmap12: dict[str, list[np.ndarray]] = {m: [] for m in ("S", "S2", "G_echo", "G_FT", "GS_raw_equal", "GS_logit_equal", "S_x2_raw_equal", "FT_S_raw_equal")}
        for d, seed in enumerate(seeds):
            rng = np.random.default_rng(seed)
            chosen_pts = np.sort(rng.choice(len(patients), size=n, replace=False))
            all_rows = np.sort(np.concatenate([pt_rows[p] for p in chosen_pts]))
            draw_dir = t3_dir / f"n{n}_draw{d}"

            ps = np.load(draw_dir / "S" / "val_probs_11lbl.npy")
            ps2 = np.load(draw_dir / "S2" / "val_probs_11lbl.npy")
            pg = np.load(draw_dir / "G_echo" / "val_probs_11lbl.npy")
            pft = np.load(draw_dir / "G_FT" / "val_probs_11lbl.npy")

            ps12 = np.load(draw_dir / "S" / "val_probs_12lbl.npy")
            ps2_12 = np.load(draw_dir / "S2" / "val_probs_12lbl.npy")
            pg12 = np.load(draw_dir / "G_echo" / "val_probs_12lbl.npy")
            pft12 = np.load(draw_dir / "G_FT" / "val_probs_12lbl.npy")

            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            oof_s_parts, oof_g_parts, oof_idx_parts = [], [], []
            for f, _ in enumerate(skf.split(chosen_pts, pt_shd[chosen_pts])):
                oof_idx_parts.append(np.load(draw_dir / "oof_S" / f"fold{f}" / "oof_indices.npy"))
                oof_s_parts.append(np.load(draw_dir / "oof_S" / f"fold{f}" / "oof_probs.npy"))
                oof_g_parts.append(np.load(draw_dir / "oof_G" / f"fold{f}" / "oof_probs.npy"))

            oidx = np.concatenate(oof_idx_parts)
            order = np.argsort(oidx)
            oidx = oidx[order]
            np.testing.assert_array_equal(oidx, all_rows)
            oof_s = np.concatenate(oof_s_parts)[order]
            oof_g = np.concatenate(oof_g_parts)[order]
            y_oof = y_tr_11[all_rows]
            pk_oof = tr_meta.iloc[all_rows]["patient_key"].astype(str).to_numpy()
            w_oof = equal_patient_weights(pk_oof)

            c_g, _ = _safe_calibrate(oof_g, y_oof, w_oof, pk_oof)
            c_s, _ = _safe_calibrate(oof_s, y_oof, w_oof, pk_oof)
            al_gs, _ = _safe_grid_alpha(y_oof, calibrated(oof_g, c_g), calibrated(oof_s, c_s), w_oof, pk_oof)
            coef_r, _ = _safe_logit_ridge(y_oof, calibrated(oof_g, c_g), calibrated(oof_s, c_s), w_oof, pk_oof)

            bmap["S"].append(ps)
            bmap["S2"].append(ps2)
            bmap["G_echo"].append(pg)
            bmap["G_FT"].append(pft)
            bmap["GS_raw_equal"].append((0.5 * pg + 0.5 * ps).astype(np.float32))
            bmap["GS_logit_equal"].append(_logit_equal(pg, ps))
            bmap["GS_cal_equal_oof"].append(apply_fusion(pg, ps, {"kind": "probability", "calibration": True, "A_calibration": c_g, "C_calibration": c_s, "alpha": [0.5] * K11}))
            bmap["GS_cal_grid_oof"].append(apply_fusion(pg, ps, {"kind": "probability", "calibration": True, "A_calibration": c_g, "C_calibration": c_s, "alpha": al_gs.tolist()}))
            bmap["GS_logit_ridge_oof"].append(apply_fusion(pg, ps, {"kind": "stack", "calibration": True, "A_calibration": c_g, "C_calibration": c_s, "coefficients": coef_r.tolist()}))
            bmap["S_x2_raw_equal"].append((0.5 * ps + 0.5 * ps2).astype(np.float32))
            bmap["FT_S_raw_equal"].append((0.5 * pft + 0.5 * ps).astype(np.float32))

            bmap12["S"].append(ps12)
            bmap12["S2"].append(ps2_12)
            bmap12["G_echo"].append(pg12)
            bmap12["G_FT"].append(pft12)
            bmap12["GS_raw_equal"].append((0.5 * pg12 + 0.5 * ps12).astype(np.float32))
            bmap12["GS_logit_equal"].append(_logit_equal(pg12, ps12))
            bmap12["S_x2_raw_equal"].append((0.5 * ps12 + 0.5 * ps2_12).astype(np.float32))
            bmap12["FT_S_raw_equal"].append((0.5 * pft12 + 0.5 * ps12).astype(np.float32))
        budget_probs[n] = bmap
        budget_probs_12[n] = bmap12

    # Archived EchoNext full-data val_probs.npy (NEVER touch test!)
    en_full12 = {
        "S": [np.load(en_runs / f"trials/DGRNET_seed{s}/val_probs.npy") for s in SEEDS],
        "G_echo": [np.load(en_runs / f"trials/FROZEN_seed{s}/val_probs.npy") for s in SEEDS],
        "G_FT": [np.load(en_runs / f"trials/FT_lr1e-4_ema0995_seed{s}/val_probs.npy") for s in SEEDS],
    }
    en_full12["GS_raw_equal"] = [(0.5 * g + 0.5 * s).astype(np.float32) for g, s in zip(en_full12["G_echo"], en_full12["S"])]
    en_full12["GS_logit_equal"] = [_logit_equal(g, s) for g, s in zip(en_full12["G_echo"], en_full12["S"])]
    en_full12["S_x2_raw_equal"] = [(0.5 * en_full12["S"][a] + 0.5 * en_full12["S"][b]).astype(np.float32) for a, b in DGR_PAIRS]
    en_full12["G_FT_x2_raw_equal"] = [(0.5 * en_full12["G_FT"][a] + 0.5 * en_full12["G_FT"][b]).astype(np.float32) for a, b in DGR_PAIRS]
    en_full12["FT_S_raw_equal"] = [(0.5 * ft + 0.5 * s).astype(np.float32) for ft, s in zip(en_full12["G_FT"], en_full12["S"])]
    en_full12["GS_cal_grid_Tfusion"] = [np.load(en_runs / f"fusion/GS_ECG/seed{s}/val_probs.npy") for s in SEEDS]
    en_full12["S_x2_cal_grid_Tfusion"] = [np.load(en_runs / f"fusion/DGRNet_x2/seed{sa}_seed{sb}/val_probs.npy") for sa, sb in ((2026, 2027), (2026, 2028), (2027, 2028))]
    budget_probs_12[26218] = en_full12
    budget_probs[26218] = {k: [arr[:, EN_TO_11_IDX] for arr in v] for k, v in en_full12.items()}

    alloc_probs: dict[str, dict[str, list[np.ndarray]]] = {k: {"S": [], "G_echo": [], "GS_raw_equal": []} for k in ("random_all_ecg", "random_1ecg", "g150_phenotype_stratified", "g_embed_kmeans_coverage")}
    for d in range(len(BUDGET_SEEDS[300])):
        alloc_probs["random_all_ecg"]["S"].append(budget_probs[300]["S"][d])
        alloc_probs["random_all_ecg"]["G_echo"].append(budget_probs[300]["G_echo"][d])
        alloc_probs["random_all_ecg"]["GS_raw_equal"].append(budget_probs[300]["GS_raw_equal"][d])
        for sname in ("random_1ecg", "g150_phenotype_stratified", "g_embed_kmeans_coverage"):
            ad = t3_dir / f"alloc_N300_{sname}_d{d}"
            ps = np.load(ad / "S" / "val_probs_11lbl.npy")
            pg = np.load(ad / "G_echo" / "val_probs_11lbl.npy")
            alloc_probs[sname]["S"].append(ps)
            alloc_probs[sname]["G_echo"].append(pg)
            alloc_probs[sname]["GS_raw_equal"].append((0.5 * pg + 0.5 * ps).astype(np.float32))

    # Evaluate EchoNext scaling curves (11-label harmonized & 12-label native) + Compute Recipe Transfer Regret vs frozen MIMIC rule
    mimic_rule = json.loads((get_path("results", "root") / "track1_low_data" / "mimic_decision_rule.json").read_text(encoding="utf-8"))
    boot_en: dict[tuple[int, str], dict[str, Any]] = {}
    curve_rows, regret_rows = [], []
    pc_3, sc_3 = generate_patient_seed_draws(len(y_val_11), n_boot=1000, n_seeds=3, seed=2026)

    for n, mmap in budget_probs.items():
        for mname, plist in mmap.items():
            is_pair = (n == 26218 and mname in {"S_x2_raw_equal", "S_x2_cal_grid_Tfusion", "G_FT_x2_raw_equal"})
            res = eval_member_bootstrap(y_val_11, plist, pc_3, sc_3, is_pair_ensemble=is_pair)
            boot_en[(n, mname)] = res
            ci_ap = summarize_ci(res["boot_combined"][:, 2 * K11 + 1])
            ci_au = summarize_ci(res["boot_combined"][:, 2 * K11])
            curve_rows.append({
                "n_patients": n, "method": mname,
                "mean_auprc": float(res["point_mean"][2 * K11 + 1]), "mean_auprc_sd": float(res["point_sd"][2 * K11 + 1]),
                "mean_auprc_lo": ci_ap["ci95_low"], "mean_auprc_hi": ci_ap["ci95_high"],
                "mean_auroc": float(res["point_mean"][2 * K11]),
                "shd_auprc": float(res["point_mean"][2 * K11 - 1]), "shd_auroc": float(res["point_mean"][K11 - 1]),
            })

    # Native 12-label EchoNext evaluation (preserving PASP and native SHD-with-PASP)
    boot_en_12: dict[tuple[int, str], dict[str, Any]] = {}
    curve12_rows, regret12_rows = [], []
    for n, mmap in budget_probs_12.items():
        for mname, plist in mmap.items():
            is_pair = (n == 26218 and mname in {"S_x2_raw_equal", "S_x2_cal_grid_Tfusion", "G_FT_x2_raw_equal"})
            res = eval_member_bootstrap(va_y12, plist, pc_3, sc_3, is_pair_ensemble=is_pair)
            boot_en_12[(n, mname)] = res
            ci_ap = summarize_ci(res["boot_combined"][:, 2 * K12 + 1])
            curve12_rows.append({
                "n_patients": n, "method": mname,
                "mean_auprc_12": float(res["point_mean"][2 * K12 + 1]), "mean_auprc_sd": float(res["point_sd"][2 * K12 + 1]),
                "mean_auprc_lo": ci_ap["ci95_low"], "mean_auprc_hi": ci_ap["ci95_high"],
                "mean_auroc_12": float(res["point_mean"][2 * K12]),
                "pasp_auprc": float(res["point_mean"][K12 + 9]),
                "shd_pasp_auprc": float(res["point_mean"][2 * K12 - 1]),
                "shd_pasp_auroc": float(res["point_mean"][K12 - 1]),
            })

    # Regret computation using exact frozen 6-rung mimic_decision_rule.json
    cands_primary = mimic_rule["recipe_cost_order"]
    cands_ceiling = mimic_rule.get("ceiling_cost_order", cands_primary)
    budget_map = [(100, "100"), (300, "300"), (1000, "1000"), (3000, "3000"), (10000, "10000"), (26218, "30161")]
    for n_en, k_mimic in budget_map:
        avail_p = [m for m in cands_primary if (n_en, m) in boot_en]
        local_best_p = max(avail_p, key=lambda m: float(boot_en[(n_en, m)]["point_mean"][2 * K11 + 1]))
        avail_c = [m for m in cands_ceiling if (n_en, m) in boot_en]
        local_best_c = max(avail_c, key=lambda m: float(boot_en[(n_en, m)]["point_mean"][2 * K11 + 1]))

        mim_primary = mimic_rule["by_budget"][k_mimic]
        mim_ceil = mimic_rule.get("compute_unbounded_by_budget", mimic_rule["by_budget"])[k_mimic]
        specs_r = [
            ("parsimonious_rule", mim_primary["parsimonious_rule"], local_best_p),
            ("equivalence_rule_005", mim_primary["equivalence_rule_005"], local_best_p),
            ("unconstrained_best", mim_primary["unconstrained_best"], local_best_p),
            ("compute_unbounded_best", mim_ceil["unconstrained_best"], local_best_c),
        ]
        for rlabel, m_rule, loc_b in specs_r:
            if (n_en, m_rule) not in boot_en:
                continue
            r_loc = boot_en[(n_en, loc_b)]
            r_mim = boot_en[(n_en, m_rule)]
            reg_ap = float(r_loc["point_mean"][2 * K11 + 1] - r_mim["point_mean"][2 * K11 + 1])
            ci_rap = summarize_ci(r_loc["boot_combined"][:, 2 * K11 + 1] - r_mim["boot_combined"][:, 2 * K11 + 1])
            reg_au = float(r_loc["point_mean"][2 * K11] - r_mim["point_mean"][2 * K11])
            reg_shd = float(r_loc["point_mean"][2 * K11 - 1] - r_mim["point_mean"][2 * K11 - 1])
            regret_rows.append({
                "n_en": n_en, "rule_type": rlabel, "mimic_prescribed": m_rule, "echonext_local_best": loc_b,
                "mimic_rule_auprc": float(r_mim["point_mean"][2 * K11 + 1]),
                "local_best_auprc": float(r_loc["point_mean"][2 * K11 + 1]),
                "regret_macro_auprc": reg_ap, "regret_macro_auprc_lo": ci_rap["ci95_low"], "regret_macro_auprc_hi": ci_rap["ci95_high"],
                "regret_macro_auroc": reg_au, "regret_shd_auprc": reg_shd,
            })

        # Native 12-label Regret (across zero-param + FT candidates available in 12 labels)
        avail12_p = [m for m in cands_primary if (n_en, m) in boot_en_12]
        loc12_p = max(avail12_p, key=lambda m: float(boot_en_12[(n_en, m)]["point_mean"][2 * K12 + 1]))
        avail12_c = [m for m in cands_ceiling if (n_en, m) in boot_en_12]
        loc12_c = max(avail12_c, key=lambda m: float(boot_en_12[(n_en, m)]["point_mean"][2 * K12 + 1]))
        specs_12 = [
            ("parsimonious_rule", mim_primary["parsimonious_rule"], loc12_p),
            ("equivalence_rule_005", mim_primary["equivalence_rule_005"], loc12_p),
            ("unconstrained_best", mim_primary["unconstrained_best"], loc12_p),
            ("compute_unbounded_best", mim_ceil["unconstrained_best"], loc12_c),
        ]
        for rlabel, m_rule, loc_b in specs_12:
            if (n_en, m_rule) not in boot_en_12:
                continue
            r_loc = boot_en_12[(n_en, loc_b)]
            r_mim = boot_en_12[(n_en, m_rule)]
            reg_ap = float(r_loc["point_mean"][2 * K12 + 1] - r_mim["point_mean"][2 * K12 + 1])
            ci_rap = summarize_ci(r_loc["boot_combined"][:, 2 * K12 + 1] - r_mim["boot_combined"][:, 2 * K12 + 1])
            regret12_rows.append({
                "n_en": n_en, "rule_type": rlabel, "mimic_prescribed": m_rule, "echonext_local_best_12": loc_b,
                "mimic_rule_auprc_12": float(r_mim["point_mean"][2 * K12 + 1]),
                "local_best_auprc_12": float(r_loc["point_mean"][2 * K12 + 1]),
                "regret_macro_auprc_12": reg_ap, "regret_lo": ci_rap["ci95_low"], "regret_hi": ci_rap["ci95_high"],
            })

    # S size regret & curves on EchoNext val
    for n in (300, 1000):
        for mode in ("standalone_S", "GS_raw_equal"):
            sz_res = {}
            for sz in ("DGRNet-tiny", "DGRNet-small", "DGRNet", "DGRNet-xlarge"):
                plist = []
                for d in range(3):
                    draw_dir = t3_dir / f"n{n}_draw{d}"
                    ps = np.load((draw_dir / ("S" if sz == "DGRNet" else f"size_{sz}")) / "val_probs_11lbl.npy")
                    pg = np.load(draw_dir / "G_echo" / "val_probs_11lbl.npy")
                    plist.append(ps if mode == "standalone_S" else (0.5 * pg + 0.5 * ps).astype(np.float32))
                res = eval_member_bootstrap(y_val_11, plist, pc_3, sc_3)
                sz_res[sz] = res
                cap_rows.append({
                    "n_en": n, "mode": mode, "size": sz,
                    "mean_auprc": float(res["point_mean"][2 * K11 + 1]),
                    "mean_auroc": float(res["point_mean"][2 * K11]),
                    "shd_auprc": float(res["point_mean"][2 * K11 - 1]),
                })
            loc_sz = max(sz_res, key=lambda sz: float(sz_res[sz]["point_mean"][2 * K11 + 1]))
            mim_sz = mimic_rule["s_size_by_budget"][str(n)][mode]["parsimonious_size"]
            reg = float(sz_res[loc_sz]["point_mean"][2 * K11 + 1] - sz_res[mim_sz]["point_mean"][2 * K11 + 1])
            ci_r = summarize_ci(sz_res[loc_sz]["boot_combined"][:, 2 * K11 + 1] - sz_res[mim_sz]["boot_combined"][:, 2 * K11 + 1])
            regret_rows.append({
                "n_en": n, "rule_type": f"S_size_{mode}", "mimic_prescribed": mim_sz, "echonext_local_best": loc_sz,
                "mimic_rule_auprc": float(sz_res[mim_sz]["point_mean"][2 * K11 + 1]),
                "local_best_auprc": float(sz_res[loc_sz]["point_mean"][2 * K11 + 1]),
                "regret_macro_auprc": reg, "regret_macro_auprc_lo": ci_r["ci95_low"], "regret_macro_auprc_hi": ci_r["ci95_high"],
                "regret_macro_auroc": float(sz_res[loc_sz]["point_mean"][2 * K11] - sz_res[mim_sz]["point_mean"][2 * K11]),
                "regret_shd_auprc": float(sz_res[loc_sz]["point_mean"][2 * K11 - 1] - sz_res[mim_sz]["point_mean"][2 * K11 - 1]),
            })

    # Allocation summary on EchoNext N=300
    alloc_rows = []
    for st, smap in alloc_probs.items():
        for mname, plist in smap.items():
            res = eval_member_bootstrap(y_val_11, plist, pc_3, sc_3)
            ref = eval_member_bootstrap(y_val_11, alloc_probs["random_all_ecg"][mname], pc_3, sc_3)
            dap = float(res["point_mean"][2 * K11 + 1] - ref["point_mean"][2 * K11 + 1])
            ci_d = summarize_ci(res["boot_combined"][:, 2 * K11 + 1] - ref["boot_combined"][:, 2 * K11 + 1])
            alloc_rows.append({
                "N_patients": 300, "strategy": st, "model": mname,
                "mean_auprc": float(res["point_mean"][2 * K11 + 1]),
                "delta_vs_random_all": dap, "delta_lo": ci_d["ci95_low"], "delta_hi": ci_d["ci95_high"],
                "mean_auroc": float(res["point_mean"][2 * K11]),
                "shd_auprc": float(res["point_mean"][2 * K11 - 1]),
            })

    pd.DataFrame(curve_rows).to_csv(rep_dir / "track3b_echonext_lowdata_curves.csv", index=False)
    pd.DataFrame(regret_rows).to_csv(rep_dir / "track3b_recipe_regret.csv", index=False)
    pd.DataFrame(curve12_rows).to_csv(rep_dir / "track3b_echonext_native12_curves.csv", index=False)
    pd.DataFrame(regret12_rows).to_csv(rep_dir / "track3b_echonext_native12_regret.csv", index=False)
    pd.DataFrame(cap_rows).to_csv(rep_dir / "track3b_echonext_s_sizes.csv", index=False)
    pd.DataFrame(alloc_rows).to_csv(rep_dir / "track3b_echonext_allocation_n300.csv", index=False)

    # Combined Track 3 Report
    df_3a = pd.read_csv(rep_dir / "track3a_echonext_val_recal.csv")
    df_con = pd.read_csv(rep_dir / "track3a_gs_vs_sx2_contrasts.csv")
    df_reg = pd.DataFrame(regret_rows)
    df_reg12 = pd.DataFrame(regret12_rows)

    lines = [
        "# Track 3 Report: EchoNext-Mini External Generalization (Fair Per-Seed Recalibration, 6-Budget Rule Regret, and Native 12-Label Check)",
        "",
        "> **Exploratory Note & Test Seal**: Strictly uses `EchoNext train` (26,218 patients / 72,475 ECGs) for sampling/training/recalibration and evaluates on `EchoNext val` (4,626 patients); both `EchoNext test` (5,442) and `MIMIC test` (7,604) remain untouched.",
        "",
        "## 1. Model Transfer: Locked MIMIC Zero-Shot vs Low-Shot Target Recalibration (`per_seed_or_pair`)",
        "",
        "| Regime / Budget | Mode | Model | Macro AUPRC | SHD AUPRC | SHD Brier | SHD ECE | Cal Slope / Intercept | Delta AUPRC vs ZS_per_seed [95% CI] |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in df_3a[df_3a["regime"].isin(["zero_shot_per_seed", "recalibrated_per_seed"])].iterrows():
        if r["budget_mode"] == "all_ecgs_per_patient" and r["model"] != "GS_ECG":
            continue
        delta_s = "-" if pd.isna(r["delta_auprc_vs_zs"]) else f"{r['delta_auprc_vs_zs']:+.5f} [{r['delta_auprc_vs_zs_lo']:+.5f}, {r['delta_auprc_vs_zs_hi']:+.5f}]"
        lines.append(
            f"| {r['recal_method']} (n={int(r['n_cal'])}) | {r['budget_mode']} | `{r['model']}` | {r['mean_auprc']:.5f} | "
            f"{r['shd_auprc']:.5f} | {r['shd_brier']:.4f} | {r['shd_ece']:.4f} | {r['shd_cal_slope']:.3f} / {r['shd_cal_intercept']:+.3f} | {delta_s} |"
        )

    lines += [
        "",
        "### Fair Per-Seed / Per-Pair Key Contrasts (`G+S fusion - DGRNet_x2` and `DGRNet - ECGFounder-FT`)",
        "",
        "| Regime | Contrast | Delta Macro AUPRC [95% CI] | Delta SHD AUPRC [95% CI] |",
        "| --- | --- | ---: | ---: |",
    ]
    sub_c = df_con[(df_con["regime"].isin(["zero_shot_per_seed", "recalibrated_per_seed"])) & (df_con["budget_mode"].isin(["zero_shot", "1_ecg_per_patient"])) & (df_con["contrast"].isin(["GS_ECG_minus_DGRNet_x2", "DGRNet_minus_ECGFounder-FT"]))]
    for (reg, ncal, rmet, con), grp in sub_c.groupby(["regime", "n_cal", "recal_method", "contrast"], sort=False):
        m_ap = grp[grp["metric"] == "macro_auprc"].iloc[0]
        m_shd = grp[grp["metric"] == "shd_auprc"].iloc[0]
        lines.append(
            f"| {rmet} (n={int(ncal)}) | `{con}` | {m_ap['delta']:+.5f} [{m_ap['ci95_low']:+.5f}, {m_ap['ci95_high']:+.5f}] | {m_shd['delta']:+.5f} [{m_shd['ci95_low']:+.5f}, {m_shd['ci95_high']:+.5f}] |"
        )

    lines += [
        "",
        "## 2. Deployment Rule Regret on EchoNext (Regret = Local Best - MIMIC Rule, 11 Shared Labels)",
        "",
        "| Budget | Rule Type | MIMIC Prescribed | EchoNext Local Best | MIMIC Rule AUPRC | Local Best AUPRC | Regret (Macro AUPRC) [95% CI] |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for _, r in df_reg.iterrows():
        lines.append(
            f"| n={int(r['n_en'])} | {r['rule_type']} | `{r['mimic_prescribed']}` | `{r['echonext_local_best']}` | "
            f"{r['mimic_rule_auprc']:.5f} | {r['local_best_auprc']:.5f} | "
            f"{r['regret_macro_auprc']:+.5f} [{r['regret_macro_auprc_lo']:+.5f}, {r['regret_macro_auprc_hi']:+.5f}] |"
        )

    lines += [
        "",
        "## 3. EchoNext Native 12-Label Sensitivity (Including PASP and SHD-with-PASP)",
        "",
        "| Budget | Rule Type | MIMIC Prescribed | EchoNext-12 Best | Regret (12-Label Macro AUPRC) [95% CI] |",
        "| --- | --- | --- | --- | ---: |",
    ]
    for _, r in df_reg12[df_reg12["rule_type"].isin(["parsimonious_rule", "equivalence_rule_005", "compute_unbounded_best"])].iterrows():
        lines.append(
            f"| n={int(r['n_en'])} | {r['rule_type']} | `{r['mimic_prescribed']}` | `{r['echonext_local_best_12']}` | "
            f"{r['regret_macro_auprc_12']:+.5f} [{r['regret_lo']:+.5f}, {r['regret_hi']:+.5f}] |"
        )

    lines += [
        "",
        f"Full CSVs: [track3a_echonext_val_recal.csv](file://{rep_dir / 'track3a_echonext_val_recal.csv'}), [track3a_gs_vs_sx2_contrasts.csv](file://{rep_dir / 'track3a_gs_vs_sx2_contrasts.csv'}), [track3b_echonext_lowdata_curves.csv](file://{rep_dir / 'track3b_echonext_lowdata_curves.csv'}), [track3b_recipe_regret.csv](file://{rep_dir / 'track3b_recipe_regret.csv'}), [track3b_echonext_native12_curves.csv](file://{rep_dir / 'track3b_echonext_native12_curves.csv'}), [track3b_echonext_native12_regret.csv](file://{rep_dir / 'track3b_echonext_native12_regret.csv'}), [track3b_echonext_s_sizes.csv](file://{rep_dir / 'track3b_echonext_s_sizes.csv'}), and [track3b_echonext_allocation_n300.csv](file://{rep_dir / 'track3b_echonext_allocation_n300.csv'}).",
    ]
    (rep_dir / "REPORT_track3_echonext_generalization.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    verify_test_locks(locks_dir)
    print(f"Completed Track 3B + combined report -> {rep_dir / 'REPORT_track3_echonext_generalization.md'}", flush=True)


if __name__ == "__main__":
    main()
