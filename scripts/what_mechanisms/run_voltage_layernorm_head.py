#!/usr/bin/env python3
"""Step 2 (Task 4 + Low-data G_echo2): Cached-head G_echo + 12-lead physical microvolt amplitudes.

1) Extracts T_fusion (28,606) bf16 ecg_seq tokens once (~20s) to enable zero-val-leakage full-n early stopping.
2) Verifies parity of cached strict trainer vs end-to-end strict G_echo on n=1000 draw0 fold0.
3) Trains across all 6 strict budgets (100, 300, 1k, 3k, 10k, full=30,161):
   - G_echo_cached_base (seed 2026+d, 6 tabular)
   - G_echo2_cached_base (seed 3026+d, 6 tabular -> enables G_echo x 2 ensemble control!)
   - G_echo_amp12_p99p1 (seed 2026+d, 6 + 12 robust P99-P1 lead amplitudes)
   - Sensitivity at n=300, 1000, full: log1p(p99_p1) & raw clipped peak-to-peak; plus Oracle val early-stop check.
4) Exports Task 4 summary tables (overall, per-label LVWT/EFF/SHD, and Voltage/hypertrophy stratum gap closure).
"""
from __future__ import annotations

import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.what_mechanisms.common import (  # noqa: E402
    K,
    REPORTS_ROOT,
    RUNS_ROOT,
    SHORT_LABELS,
    assert_test_seal,
    pick_available_gpus,
)
from shd.constants import LABEL_COLUMNS  # noqa: E402
from shd.training.trainer import TrainerConfig, _build_optimizer, _ratio_cosine_scheduler  # noqa: E402
from shd.utils.paths import get_path  # noqa: E402
from shd.protocol.dataset import V6MimicDataset, make_v6_loader, metrics_v6, v6_objective  # noqa: E402
from shd.protocol.metrics_and_bootstrap import (  # noqa: E402
    eval_member_bootstrap,
    generate_patient_seed_draws,
    paired_contrast,
)
from shd.protocol.recipes import build_v6_model, get_v6_recipe  # noqa: E402

STRICT_BUDGETS = {100: 5, 300: 5, 1000: 3, 3000: 3, 10000: 3, 30161: 3}
SENS_BUDGETS = (300, 1000, 30161)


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
    def __init__(self, seq_u16: np.ndarray, tabs: np.ndarray, labels: np.ndarray, orig_rows: np.ndarray) -> None:
        self.seq = torch.from_numpy(np.ascontiguousarray(seq_u16)).view(torch.bfloat16)
        self.tabs = torch.from_numpy(np.ascontiguousarray(tabs, dtype=np.float32))
        self.labels = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.float32))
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


def ensure_fusion_seq_cache(device: torch.device) -> Path:
    out_path = RUNS_ROOT / "fusion_ecg_seq_bf16_u16.npy"
    idx_path = RUNS_ROOT / "fusion_indices.npy"
    if out_path.exists() and idx_path.exists():
        print(f"[Step2] Reusing cached T_fusion sequence tokens: {out_path}", flush=True)
        return out_path

    t0 = time.monotonic()
    fidx = np.load(PROJECT_ROOT / "manifests_v2/fusion_indices.npy").astype(np.int64)
    assert len(fidx) == 28606
    cfg = get_v6_recipe("ECGFounder-Frozen", seed=2026)
    v6_model = build_v6_model(cfg).to(device).eval()
    backbone = v6_model.ecgfounder
    backbone.eval()

    ds_fus = V6MimicDataset("fusion", indices=fidx)
    loader = make_v6_loader(ds_fus, batch_size=256, shuffle=False, seed=2026, num_workers=2)
    parts = []
    with torch.no_grad():
        for _, wave, _, _ in loader:
            w = wave.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                ecg_x = w.squeeze(1).transpose(1, 2).contiguous()
                mu = ecg_x.mean(dim=(1, 2), keepdim=True)
                sigma = ecg_x.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
                seq = backbone.forward_sequence((ecg_x - mu) / sigma)
            parts.append(seq.to(torch.bfloat16).view(torch.uint16).cpu().numpy())
    fus_u16 = np.concatenate(parts, axis=0)
    assert fus_u16.shape == (len(fidx), 20, 1024)
    np.save(out_path, fus_u16)
    np.save(idx_path, fidx)
    del v6_model, backbone
    torch.cuda.empty_cache()
    print(f"[Step2] Extracted T_fusion sequence cache {fus_u16.shape} in {time.monotonic()-t0:.1f}s", flush=True)
    return out_path


def _amp_transform(arr: np.ndarray, mode: str) -> np.ndarray:
    if mode == "p99_p1":
        return arr.astype(np.float32)
    if mode == "log_p99_p1":
        return np.log1p(np.maximum(arr, 0.0)).astype(np.float32)
    if mode == "raw_ptp_clip10mV":
        return arr.astype(np.float32)
    raise ValueError(mode)


def _compute_tab_and_pos_weight(
    raw_tr_tab: np.ndarray,
    tr_labels: np.ndarray,
    tr_rows: np.ndarray,
    raw_eval_tab: np.ndarray,
    raw_hv_tab: np.ndarray,
    amp_tr: np.ndarray | None,
    amp_eval: np.ndarray | None,
    amp_hv: np.ndarray | None,
    amp_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    sub_tab = raw_tr_tab[tr_rows]
    med = np.nanmedian(sub_tab, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    imp_tr = np.where(np.isnan(sub_tab), med, sub_tab)
    mean = imp_tr.mean(axis=0)
    std = imp_tr.std(axis=0)
    std = np.where(std > 1e-6, std, 1.0)

    def _norm_tab(x: np.ndarray) -> np.ndarray:
        imp = np.where(np.isnan(x), med, x)
        return ((imp - mean) / std).astype(np.float32)

    nt_tr = _norm_tab(sub_tab)
    nt_ev = _norm_tab(raw_eval_tab)
    nt_hv = _norm_tab(raw_hv_tab)

    if amp_mode != "none":
        assert amp_tr is not None and amp_eval is not None and amp_hv is not None
        a_tr = _amp_transform(amp_tr, amp_mode)
        a_ev = _amp_transform(amp_eval, amp_mode)
        a_hv = _amp_transform(amp_hv, amp_mode)
        am = a_tr.mean(axis=0)
        as_ = a_tr.std(axis=0)
        as_ = np.where(as_ > 1e-6, as_, 1.0)
        nt_tr = np.concatenate([nt_tr, ((a_tr - am) / as_).astype(np.float32)], axis=1)
        nt_ev = np.concatenate([nt_ev, ((a_ev - am) / as_).astype(np.float32)], axis=1)
        nt_hv = np.concatenate([nt_hv, ((a_hv - am) / as_).astype(np.float32)], axis=1)

    y_sub = tr_labels[tr_rows]
    pos = np.sum(y_sub > 0.5, axis=0)
    neg = len(y_sub) - pos
    pw = [float(min(100.0, n_neg / max(int(n_pos), 1))) for n_pos, n_neg in zip(pos, neg)]
    return nt_tr, nt_ev, nt_hv, pw


def train_cached_head(
    *,
    out_dir: Path,
    seed: int,
    amp_mode: str,
    tr_seq: np.ndarray,
    tr_tab: np.ndarray,
    tr_y: np.ndarray,
    tr_rows: np.ndarray,
    ev_seq: np.ndarray,
    ev_tab: np.ndarray,
    ev_y: np.ndarray,
    ev_rows: np.ndarray,
    hv_seq: np.ndarray,
    hv_tab: np.ndarray,
    hv_y: np.ndarray,
    hv_rows: np.ndarray,
    pos_weight: list[float],
    device: torch.device,
) -> np.ndarray:
    prob_path = out_dir / "heldout_val_probs.npy"
    comp_path = out_dir / "completed.json"
    if comp_path.exists() and prob_path.exists() and json.loads(comp_path.read_text()).get("passed"):
        return np.load(prob_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    cfg = get_v6_recipe("ECGFounder-Frozen", seed=seed)
    cfg["model"]["num_tabular"] = int(tr_tab.shape[1])
    tc = TrainerConfig.from_dict(cfg["trainer"])

    _seed_all(seed)
    model = build_v6_model(cfg)
    model.ecgfounder = None
    model = model.to(device)
    ema = copy.deepcopy(model).requires_grad_(False).eval() if cfg.get("ema_decay") else None

    optimizer = _build_optimizer(model, tc)
    scheduler = _ratio_cosine_scheduler(optimizer, tc)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    pw_t = torch.tensor(pos_weight, dtype=torch.float32, device=device)

    ds_tr = CachedSeqDataset(tr_seq, tr_tab, tr_y, tr_rows)
    ds_ev = CachedSeqDataset(ev_seq, ev_tab, ev_y, ev_rows)
    ds_hv = CachedSeqDataset(hv_seq, hv_tab, hv_y, hv_rows)

    bs = int(tc.batch_size)
    gen = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(ds_tr, batch_size=bs, shuffle=True, generator=gen, num_workers=0, pin_memory=True)
    ev_loader = DataLoader(ds_ev, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)
    hv_loader = DataLoader(ds_hv, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)

    best_score = -math.inf
    best_epoch = 0
    bad_epochs = 0
    ema_steps = 0
    best_state = None
    grad_clip = float(tc.grad_clip_norm)
    use_amp = device.type == "cuda"

    for epoch in range(1, int(tc.epochs) + 1):
        model.train()
        for _, seq, y, tab in tr_loader:
            optimizer.zero_grad(set_to_none=True)
            s = seq.to(device, non_blocking=True)
            yb = y.to(device, non_blocking=True)
            tb = tab.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = _head_forward(model, s, tb)
            loss = v6_objective(logits.float(), yb, cfg["loss_config"], pw_t)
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
        _, e_y, e_p = _predict_cached(eval_net, ev_loader, device)
        val_m = metrics_v6(e_y, e_p)
        score = float(val_m["balanced_score"])
        if score > best_score:
            best_score = score
            best_epoch = epoch
            bad_epochs = 0
            best_state = {k: v.detach().cpu().clone() for k, v in eval_net.state_dict().items()}
        else:
            bad_epochs += 1
        scheduler.step()
        if epoch >= int(tc.min_epochs) and bad_epochs >= int(tc.patience):
            break

    assert best_state is not None
    model.load_state_dict(best_state, strict=True)
    model.requires_grad_(False).eval()
    hv_idx, hv_y_out, hv_p = _predict_cached(model, hv_loader, device)
    hv_sum = metrics_v6(hv_y_out, hv_p)

    np.save(prob_path, hv_p.astype(np.float32))
    done = {
        "passed": True,
        "amp_mode": amp_mode,
        "num_tabular": int(tr_tab.shape[1]),
        "seed": int(seed),
        "train_rows": int(len(tr_rows)),
        "earlystop_rows": int(len(ev_rows)),
        "best_epoch": int(best_epoch),
        "earlystop_best_score": float(best_score),
        "heldout_val_mean_auprc": float(hv_sum["mean_auprc"]),
        "heldout_val_mean_auroc": float(hv_sum["mean_auroc"]),
        "heldout_val_lvwt_auprc": float(hv_sum["lvwt_gte_13_flag_auprc"]),
        "heldout_val_shd_auprc": float(hv_sum["shd_moderate_or_greater_flag_auprc"]),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "test_evaluated": False,
    }
    comp_path.write_text(json.dumps(done, indent=2) + "\n", encoding="utf-8")
    return hv_p.astype(np.float32)


def main() -> None:
    assert_test_seal()
    t0 = time.monotonic()
    gpu = pick_available_gpus(min_free_mib=6000, max_gpus=1)[0]
    device = torch.device(f"cuda:{gpu}")
    torch.set_float32_matmul_precision("high")
    print(f"[Step2] Running Task 4 & G_echo2 cached-head suite on GPU {gpu}", flush=True)

    fus_seq_path = ensure_fusion_seq_cache(device)

    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    m_dir = runs_dir / "manifests"
    cache_dir = runs_dir / "shared_g_cache"
    t1_mdir = runs_dir / "track1_low_data" / "manifests"

    exp_idx = np.load(cache_dir / "expert_indices.npy").astype(np.int64)
    fus_idx = np.load(RUNS_ROOT / "fusion_indices.npy").astype(np.int64)
    val_idx = np.load(cache_dir / "val_indices.npy").astype(np.int64)

    max_tr_row = max(int(exp_idx.max()), int(fus_idx.max()))
    exp_pos = np.full(max_tr_row + 1, -1, dtype=np.int64)
    exp_pos[exp_idx] = np.arange(len(exp_idx), dtype=np.int64)

    raw_tr_tab = np.load(m_dir / "train_tabular_raw.npy").astype(np.float32)
    tr_labels = np.load(m_dir / "train_labels.npy").astype(np.float32)
    raw_va_tab = np.load(m_dir / "val_tabular_raw.npy").astype(np.float32)
    va_labels = np.load(m_dir / "val_labels.npy").astype(np.float32)

    exp_seq_mm = np.load(cache_dir / "expert_ecg_seq_bf16_u16.npy", mmap_mode="r")
    fus_seq_u16 = np.load(fus_seq_path)
    val_seq_u16 = np.load(cache_dir / "val_ecg_seq_bf16_u16.npy")

    amp_npz = np.load(RUNS_ROOT / "mimic_amp12.npz")
    tr_amp_p99 = amp_npz["train_p99_p1"]
    va_amp_p99 = amp_npz["val_p99_p1"]
    tr_amp_raw = amp_npz["train_raw_ptp_clip10mV"]
    va_amp_raw = amp_npz["val_raw_ptp_clip10mV"]

    out_root = RUNS_ROOT / "task4_g_amp"

    def _run_one(protocol: str, n: int, d: int, tag: str, seed: int, amp_mode: str) -> np.ndarray:
        if protocol == "strict":
            if n == 30161:
                tr_rows = exp_idx
                ev_rows = fus_idx
                tr_seq = exp_seq_mm[exp_pos[tr_rows]]
                ev_seq = fus_seq_u16
                ev_tab_raw = raw_tr_tab[ev_rows]
                ev_y = tr_labels[ev_rows]
                ev_amp_src = (tr_amp_raw if amp_mode == "raw_ptp_clip10mV" else tr_amp_p99)[ev_rows]
            else:
                tr_rows = np.load(t1_mdir / f"n{n}_draw{d}_fold0_train_indices.npy").astype(np.int64)
                ev_rows = np.load(t1_mdir / f"n{n}_draw{d}_fold0_oof_indices.npy").astype(np.int64)
                tr_seq = exp_seq_mm[exp_pos[tr_rows]]
                ev_seq = exp_seq_mm[exp_pos[ev_rows]]
                ev_tab_raw = raw_tr_tab[ev_rows]
                ev_y = tr_labels[ev_rows]
                ev_amp_src = (tr_amp_raw if amp_mode == "raw_ptp_clip10mV" else tr_amp_p99)[ev_rows]
        else:
            # Oracle protocol (val early-stopping)
            tr_rows = exp_idx if n == 30161 else np.load(t1_mdir / f"n{n}_draw{d}_indices.npy").astype(np.int64)
            ev_rows = val_idx
            tr_seq = exp_seq_mm[exp_pos[tr_rows]]
            ev_seq = val_seq_u16
            ev_tab_raw = raw_va_tab
            ev_y = va_labels
            ev_amp_src = va_amp_raw if amp_mode == "raw_ptp_clip10mV" else va_amp_p99

        tr_amp_src = (tr_amp_raw if amp_mode == "raw_ptp_clip10mV" else tr_amp_p99)[tr_rows]
        hv_amp_src = va_amp_raw if amp_mode == "raw_ptp_clip10mV" else va_amp_p99
        nt_tr, nt_ev, nt_hv, pw = _compute_tab_and_pos_weight(
            raw_tr_tab, tr_labels, tr_rows, ev_tab_raw, raw_va_tab,
            tr_amp_src if amp_mode != "none" else None,
            ev_amp_src if amp_mode != "none" else None,
            hv_amp_src if amp_mode != "none" else None,
            amp_mode,
        )
        od = out_root / protocol / f"n{n}_draw{d}" / tag
        return train_cached_head(
            out_dir=od, seed=seed, amp_mode=amp_mode,
            tr_seq=tr_seq, tr_tab=nt_tr, tr_y=tr_labels[tr_rows], tr_rows=tr_rows,
            ev_seq=ev_seq, ev_tab=nt_ev, ev_y=ev_y, ev_rows=ev_rows,
            hv_seq=val_seq_u16, hv_tab=nt_hv, hv_y=va_labels, hv_rows=val_idx,
            pos_weight=pw, device=device,
        )

    # 1. Exact parity check on Oracle n=300 draw0 (identical global waveform_stats) + Strict n=1000 draw0 correlation log
    p_ora_300 = _run_one("oracle", 300, 0, "G_echo_base", 2026, "none")
    e2e_300 = np.load(PROJECT_ROOT / "runs_v2/track1_low_data/parity_e2e_n300_draw0/val_probs.npy")
    ap_ora_cac = float(metrics_v6(va_labels, p_ora_300)["mean_auprc"])
    ap_ora_e2e = float(metrics_v6(va_labels, e2e_300)["mean_auprc"])
    ora_diff = abs(ap_ora_cac - ap_ora_e2e)
    print(f"[Step2 Parity Oracle n=300 d0] cached={ap_ora_cac:.5f}, e2e={ap_ora_e2e:.5f}, |diff|={ora_diff:.5f}", flush=True)
    if ora_diff > 0.002:
        raise RuntimeError(f"Oracle cached vs e2e parity exceeded 0.002: {ora_diff:.5f}")

    p_base_1k0 = _run_one("strict", 1000, 0, "G_echo_base", 2026, "none")
    e2e_1k0 = np.load(PROJECT_ROOT / "runs_v2/track1_strict_internal/n1000_draw0/fold0/G_echo/heldout_val_probs.npy")
    ap_cached = float(metrics_v6(va_labels, p_base_1k0)["mean_auprc"])
    ap_e2e = float(metrics_v6(va_labels, e2e_1k0)["mean_auprc"])
    mean_corr = float(np.mean([np.corrcoef(p_base_1k0[:, j], e2e_1k0[:, j])[0, 1] for j in range(K)]))
    print(f"[Step2 Strict n=1000 d0 log] cached={ap_cached:.5f}, e2e={ap_e2e:.5f}, mean_corr={mean_corr:.4f}", flush=True)
    assert mean_corr > 0.93, f"Unexpectedly low strict cached-vs-e2e correlation: {mean_corr:.4f}"

    # 2. Run all strict budgets & sensitivities
    strict_preds: dict[tuple[int, str], list[np.ndarray]] = {}
    for n, nd in STRICT_BUDGETS.items():
        for tag, seed_base, mode in (
            ("G_echo_base", 2026, "none"),
            ("G_echo2_base", 3026, "none"),
            ("G_echo_amp12_p99p1", 2026, "p99_p1"),
        ):
            plist = []
            for d in range(nd):
                plist.append(_run_one("strict", n, d, tag, seed_base + d, mode))
            strict_preds[(n, tag)] = plist
            ap_m = float(np.mean([metrics_v6(va_labels, p)["mean_auprc"] for p in plist]))
            lv_m = float(np.mean([average_precision_score(va_labels[:, 1], p[:, 1]) for p in plist]))
            print(f"  [strict n={n:5d}] {tag:20s} Macro AUPRC={ap_m:.5f} | LVWT AUPRC={lv_m:.5f}", flush=True)

        if n in SENS_BUDGETS:
            for tag, mode in (("G_echo_amp12_logp99p1", "log_p99_p1"), ("G_echo_amp12_rawptp", "raw_ptp_clip10mV")):
                plist = [_run_one("strict", n, d, tag, 2026 + d, mode) for d in range(nd)]
                strict_preds[(n, tag)] = plist
                ap_m = float(np.mean([metrics_v6(va_labels, p)["mean_auprc"] for p in plist]))
                lv_m = float(np.mean([average_precision_score(va_labels[:, 1], p[:, 1]) for p in plist]))
                print(f"  [strict n={n:5d}] {tag:20s} Macro AUPRC={ap_m:.5f} | LVWT AUPRC={lv_m:.5f}", flush=True)

    # 3. Oracle parity check at n=300, 1000, 30161
    oracle_preds: dict[tuple[int, str], list[np.ndarray]] = {}
    for n in SENS_BUDGETS:
        nd = STRICT_BUDGETS[n]
        for tag, mode in (("G_echo_base", "none"), ("G_echo_amp12_p99p1", "p99_p1")):
            plist = [_run_one("oracle", n, d, tag, 2026 + d, mode) for d in range(nd)]
            oracle_preds[(n, tag)] = plist
            ap_m = float(np.mean([metrics_v6(va_labels, p)["mean_auprc"] for p in plist]))
            lv_m = float(np.mean([average_precision_score(va_labels[:, 1], p[:, 1]) for p in plist]))
            print(f"  [oracle n={n:5d}] {tag:20s} Macro AUPRC={ap_m:.5f} | LVWT AUPRC={lv_m:.5f}", flush=True)

    # 4. Compute preliminary Task 4 contrast tables (complete S gap closure updated in Step 4 after strict 10k/full S finish)
    overall_rows, per_lbl_rows = [], []
    for proto, pdict in (("strict", strict_preds), ("oracle", oracle_preds)):
        budgets_here = STRICT_BUDGETS if proto == "strict" else {n: STRICT_BUDGETS[n] for n in SENS_BUDGETS}
        for n, nd in budgets_here.items():
            pc, sc = generate_patient_seed_draws(len(va_labels), n_boot=1000, n_seeds=nd, seed=2026)
            r_base = eval_member_bootstrap(va_labels, pdict[(n, "G_echo_base")], pc, sc)
            for tag in ("G_echo_amp12_p99p1", "G_echo_amp12_logp99p1", "G_echo_amp12_rawptp"):
                if (n, tag) not in pdict:
                    continue
                r_amp = eval_member_bootstrap(va_labels, pdict[(n, tag)], pc, sc)
                c_mac = paired_contrast(r_amp, r_base, 2 * K + 1)
                c_au = paired_contrast(r_amp, r_base, 2 * K)
                c_lv = paired_contrast(r_amp, r_base, K + 1)
                c_eff = paired_contrast(r_amp, r_base, K + 8)
                c_shd = paired_contrast(r_amp, r_base, K + 10)
                overall_rows.append({
                    "protocol": proto, "n_patients": n, "n_draws": nd, "variant": tag,
                    "base_macro_auprc": float(r_base["point_mean"][2 * K + 1]),
                    "amp_macro_auprc": float(r_amp["point_mean"][2 * K + 1]),
                    "delta_macro_auprc": c_mac["delta_abs"], "delta_macro_lo": c_mac["abs_ci95_low"], "delta_macro_hi": c_mac["abs_ci95_high"],
                    "delta_macro_auroc": c_au["delta_abs"], "delta_macro_auroc_lo": c_au["abs_ci95_low"], "delta_macro_auroc_hi": c_au["abs_ci95_high"],
                    "base_lvwt_auprc": float(r_base["point_mean"][K + 1]), "amp_lvwt_auprc": float(r_amp["point_mean"][K + 1]),
                    "delta_lvwt_auprc": c_lv["delta_abs"], "delta_lvwt_lo": c_lv["abs_ci95_low"], "delta_lvwt_hi": c_lv["abs_ci95_high"],
                    "base_eff_auprc": float(r_base["point_mean"][K + 8]), "amp_eff_auprc": float(r_amp["point_mean"][K + 8]),
                    "delta_eff_auprc": c_eff["delta_abs"], "delta_eff_lo": c_eff["abs_ci95_low"], "delta_eff_hi": c_eff["abs_ci95_high"],
                    "base_shd_auprc": float(r_base["point_mean"][K + 10]), "amp_shd_auprc": float(r_amp["point_mean"][K + 10]),
                    "delta_shd_auprc": c_shd["delta_abs"], "delta_shd_lo": c_shd["abs_ci95_low"], "delta_shd_hi": c_shd["abs_ci95_high"],
                })
                if tag == "G_echo_amp12_p99p1":
                    for j, lab in enumerate(SHORT_LABELS):
                        cj = paired_contrast(r_amp, r_base, K + j)
                        cj_au = paired_contrast(r_amp, r_base, j)
                        per_lbl_rows.append({
                            "protocol": proto, "n_patients": n, "label": lab,
                            "base_auprc": float(r_base["point_mean"][K + j]), "amp_auprc": float(r_amp["point_mean"][K + j]),
                            "delta_auprc": cj["delta_abs"], "delta_auprc_lo": cj["abs_ci95_low"], "delta_auprc_hi": cj["abs_ci95_high"],
                            "base_auroc": float(r_base["point_mean"][j]), "amp_auroc": float(r_amp["point_mean"][j]),
                            "delta_auroc": cj_au["delta_abs"], "delta_auroc_lo": cj_au["abs_ci95_low"], "delta_auroc_hi": cj_au["abs_ci95_high"],
                        })

    REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(overall_rows).to_csv(REPORTS_ROOT / "task4_voltage_head_overall.csv", index=False)
    pd.DataFrame(per_lbl_rows).to_csv(REPORTS_ROOT / "task4_voltage_head_per_label.csv", index=False)

    assert_test_seal()
    print(f"[Step2] ALL COMPLETED in {time.monotonic()-t0:.1f}s & TEST SEAL VERIFIED.", flush=True)


if __name__ == "__main__":
    main()
