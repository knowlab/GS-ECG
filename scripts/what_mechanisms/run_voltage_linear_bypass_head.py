#!/usr/bin/env python3
"""Step 2b (Task 4 Variant 4B): Amplitude-preserving direct bypass head on frozen G.

Avoids the architectural bottleneck in ECGFounderDualFusion.tabular_proj (which applies
per-patient LayerNorm across the 18 features, wiping out global high/low voltage shifts,
and dilutes the single tabular token by 1/22 in MeanPoolClassifier).

Trains: logits = _head_forward(model, seq, tab6) + DirectAmpHead(z_amp12)
across all 6 strict budgets (100, 300, 1k, 3k, 10k, full=30,161) and Oracle (300, 1k, full).
"""
from __future__ import annotations

import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn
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
from scripts.what_mechanisms.run_voltage_layernorm_head import (  # noqa: E402
    SENS_BUDGETS,
    STRICT_BUDGETS,
    _amp_transform,
    _ema_update,
    _head_forward,
    _seed_all,
)
from shd.training.trainer import TrainerConfig, _ratio_cosine_scheduler  # noqa: E402
from shd.utils.paths import get_path  # noqa: E402
from shd.protocol.dataset import metrics_v6, v6_objective  # noqa: E402
from shd.protocol.metrics_and_bootstrap import (  # noqa: E402
    eval_member_bootstrap,
    generate_patient_seed_draws,
    paired_contrast,
)
from shd.protocol.recipes import build_v6_model, get_v6_recipe  # noqa: E402


class DirectAmpHead(nn.Module):
    """Amplitude-preserving residual head (NO per-patient LayerNorm across leads, NO 1/22 pooling dilution)."""

    def __init__(self, amp_dim: int = 12, num_labels: int = 11) -> None:
        super().__init__()
        self.linear_skip = nn.Linear(amp_dim, num_labels)
        self.mlp = nn.Sequential(
            nn.Linear(amp_dim, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_labels),
        )
        nn.init.zeros_(self.linear_skip.weight)
        nn.init.zeros_(self.linear_skip.bias)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, z_amp: torch.Tensor) -> torch.Tensor:
        return self.linear_skip(z_amp) + self.mlp(z_amp)


class CachedHeadWithDirectAmp(nn.Module):
    def __init__(self, base_model: nn.Module, amp_dim: int = 12, num_labels: int = 11) -> None:
        super().__init__()
        self.base = base_model
        self.amp_head = DirectAmpHead(amp_dim=amp_dim, num_labels=num_labels)

    def forward(self, seq: torch.Tensor, tab6: torch.Tensor, z_amp: torch.Tensor) -> torch.Tensor:
        return _head_forward(self.base, seq, tab6) + self.amp_head(z_amp)


class CachedSeqTabAmpDataset(Dataset):
    def __init__(
        self, seq_u16: np.ndarray, tab6: np.ndarray, z_amp: np.ndarray, labels: np.ndarray, orig_rows: np.ndarray
    ) -> None:
        self.seq = torch.from_numpy(np.ascontiguousarray(seq_u16)).view(torch.bfloat16)
        self.tab6 = torch.from_numpy(np.ascontiguousarray(tab6, dtype=np.float32))
        self.z_amp = torch.from_numpy(np.ascontiguousarray(z_amp, dtype=np.float32))
        self.labels = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.float32))
        self.orig_rows = np.asarray(orig_rows, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.orig_rows))

    def __getitem__(self, idx: int):
        return self.orig_rows[idx], self.seq[idx], self.labels[idx], self.tab6[idx], self.z_amp[idx]


@torch.no_grad()
def _predict_direct(net: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    net.eval()
    ids_l, y_l, p_l = [], [], []
    use_amp = device.type == "cuda"
    for ids, seq, y, tab6, zamp in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = net(
                seq.to(device, non_blocking=True),
                tab6.to(device, non_blocking=True),
                zamp.to(device, non_blocking=True),
            )
        probs = logits.float().sigmoid().cpu().numpy()
        assert np.isfinite(probs).all()
        ids_l.append(ids.numpy())
        y_l.append(y.numpy())
        p_l.append(probs)
    return np.concatenate(ids_l, 0), np.concatenate(y_l, 0), np.concatenate(p_l, 0)


def _norm_tab6_and_amp12(
    raw_tr_tab: np.ndarray,
    tr_labels: np.ndarray,
    tr_rows: np.ndarray,
    raw_ev_tab: np.ndarray,
    raw_hv_tab: np.ndarray,
    amp_tr: np.ndarray,
    amp_ev: np.ndarray,
    amp_hv: np.ndarray,
    amp_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float]]:
    sub_tab = raw_tr_tab[tr_rows]
    med = np.nanmedian(sub_tab, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    imp_tr = np.where(np.isnan(sub_tab), med, sub_tab)
    mean = imp_tr.mean(axis=0)
    std = np.where(imp_tr.std(axis=0) > 1e-6, imp_tr.std(axis=0), 1.0)

    def _nt(x: np.ndarray) -> np.ndarray:
        return ((np.where(np.isnan(x), med, x) - mean) / std).astype(np.float32)

    a_tr = _amp_transform(amp_tr, amp_mode)
    a_ev = _amp_transform(amp_ev, amp_mode)
    a_hv = _amp_transform(amp_hv, amp_mode)
    am = a_tr.mean(axis=0)
    as_ = np.where(a_tr.std(axis=0) > 1e-6, a_tr.std(axis=0), 1.0)
    z_tr = np.clip((a_tr - am) / as_, -10.0, 10.0).astype(np.float32)
    z_ev = np.clip((a_ev - am) / as_, -10.0, 10.0).astype(np.float32)
    z_hv = np.clip((a_hv - am) / as_, -10.0, 10.0).astype(np.float32)

    y_sub = tr_labels[tr_rows]
    pos = np.sum(y_sub > 0.5, axis=0)
    neg = len(y_sub) - pos
    pw = [float(min(100.0, n_neg / max(int(n_pos), 1))) for n_pos, n_neg in zip(pos, neg)]
    return _nt(sub_tab), _nt(raw_ev_tab), _nt(raw_hv_tab), z_tr, z_ev, z_hv, pw


def train_direct_amp_head(
    *,
    out_dir: Path,
    seed: int,
    amp_mode: str,
    tr_seq: np.ndarray,
    tr_tab6: np.ndarray,
    tr_amp: np.ndarray,
    tr_y: np.ndarray,
    tr_rows: np.ndarray,
    ev_seq: np.ndarray,
    ev_tab6: np.ndarray,
    ev_amp: np.ndarray,
    ev_y: np.ndarray,
    ev_rows: np.ndarray,
    hv_seq: np.ndarray,
    hv_tab6: np.ndarray,
    hv_amp: np.ndarray,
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
    tc = TrainerConfig.from_dict(cfg["trainer"])

    _seed_all(seed)
    base_model = build_v6_model(cfg)
    base_model.ecgfounder = None
    net = CachedHeadWithDirectAmp(base_model, amp_dim=12, num_labels=K).to(device)
    ema = copy.deepcopy(net).requires_grad_(False).eval() if cfg.get("ema_decay") else None

    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(tc.task_lr), weight_decay=float(tc.weight_decay))
    scheduler = _ratio_cosine_scheduler(optimizer, tc)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    pw_t = torch.tensor(pos_weight, dtype=torch.float32, device=device)

    ds_tr = CachedSeqTabAmpDataset(tr_seq, tr_tab6, tr_amp, tr_y, tr_rows)
    ds_ev = CachedSeqTabAmpDataset(ev_seq, ev_tab6, ev_amp, ev_y, ev_rows)
    ds_hv = CachedSeqTabAmpDataset(hv_seq, hv_tab6, hv_amp, hv_y, hv_rows)

    gen = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(ds_tr, batch_size=int(tc.batch_size), shuffle=True, generator=gen, num_workers=0, pin_memory=True)
    ev_loader = DataLoader(ds_ev, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)
    hv_loader = DataLoader(ds_hv, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)

    best_score, best_epoch, bad_epochs, ema_steps = -math.inf, 0, 0, 0
    best_state = None
    grad_clip = float(tc.grad_clip_norm)
    use_amp = device.type == "cuda"

    for epoch in range(1, int(tc.epochs) + 1):
        net.train()
        for _, seq, y, tab6, zamp in tr_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = net(
                    seq.to(device, non_blocking=True),
                    tab6.to(device, non_blocking=True),
                    zamp.to(device, non_blocking=True),
                )
            loss = v6_objective(logits.float(), y.to(device, non_blocking=True), cfg["loss_config"], pw_t)
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, grad_clip, error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            ema_steps += 1
            if ema is not None:
                _ema_update(ema, net, float(cfg["ema_decay"]), ema_steps)

        eval_net = ema if ema is not None else net
        _, e_y, e_p = _predict_direct(eval_net, ev_loader, device)
        score = float(metrics_v6(e_y, e_p)["balanced_score"])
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
    net.load_state_dict(best_state, strict=True)
    net.requires_grad_(False).eval()
    _, hv_y_out, hv_p = _predict_direct(net, hv_loader, device)
    hv_sum = metrics_v6(hv_y_out, hv_p)

    np.save(prob_path, hv_p.astype(np.float32))
    done = {
        "passed": True,
        "head_variant": "direct_amp_bypass",
        "amp_mode": amp_mode,
        "seed": int(seed),
        "train_rows": int(len(tr_rows)),
        "earlystop_rows": int(len(ev_rows)),
        "best_epoch": int(best_epoch),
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
    # Pick GPU with lowest util & >= 6 GiB free (prefers GPU 1 right now!)
    gpu = pick_available_gpus(min_free_mib=6000, max_gpus=1)[0]
    device = torch.device(f"cuda:{gpu}")
    torch.set_float32_matmul_precision("high")
    print(f"[Step2b] Running DirectAmpHead (Variant 4B) on GPU {gpu}", flush=True)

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
    fus_seq_u16 = np.load(RUNS_ROOT / "fusion_ecg_seq_bf16_u16.npy")
    val_seq_u16 = np.load(cache_dir / "val_ecg_seq_bf16_u16.npy")

    amp_npz = np.load(RUNS_ROOT / "mimic_amp12.npz")
    tr_amp_p99 = amp_npz["train_p99_p1"]
    va_amp_p99 = amp_npz["val_p99_p1"]

    out_root = RUNS_ROOT / "task4_g_amp"

    def _run_one(protocol: str, n: int, d: int, tag: str, seed: int, amp_mode: str) -> np.ndarray:
        if protocol == "strict":
            if n == 30161:
                tr_rows, ev_rows = exp_idx, fus_idx
                tr_seq, ev_seq = exp_seq_mm[exp_pos[tr_rows]], fus_seq_u16
                ev_tab_raw, ev_y, ev_amp_src = raw_tr_tab[ev_rows], tr_labels[ev_rows], tr_amp_p99[ev_rows]
            else:
                tr_rows = np.load(t1_mdir / f"n{n}_draw{d}_fold0_train_indices.npy").astype(np.int64)
                ev_rows = np.load(t1_mdir / f"n{n}_draw{d}_fold0_oof_indices.npy").astype(np.int64)
                tr_seq, ev_seq = exp_seq_mm[exp_pos[tr_rows]], exp_seq_mm[exp_pos[ev_rows]]
                ev_tab_raw, ev_y, ev_amp_src = raw_tr_tab[ev_rows], tr_labels[ev_rows], tr_amp_p99[ev_rows]
        else:
            tr_rows = exp_idx if n == 30161 else np.load(t1_mdir / f"n{n}_draw{d}_indices.npy").astype(np.int64)
            ev_rows = val_idx
            tr_seq, ev_seq = exp_seq_mm[exp_pos[tr_rows]], val_seq_u16
            ev_tab_raw, ev_y, ev_amp_src = raw_va_tab, va_labels, va_amp_p99

        nt_tr, nt_ev, nt_hv, z_tr, z_ev, z_hv, pw = _norm_tab6_and_amp12(
            raw_tr_tab, tr_labels, tr_rows, ev_tab_raw, raw_va_tab,
            tr_amp_p99[tr_rows], ev_amp_src, va_amp_p99, amp_mode,
        )
        od = out_root / protocol / f"n{n}_draw{d}" / tag
        return train_direct_amp_head(
            out_dir=od, seed=seed, amp_mode=amp_mode,
            tr_seq=tr_seq, tr_tab6=nt_tr, tr_amp=z_tr, tr_y=tr_labels[tr_rows], tr_rows=tr_rows,
            ev_seq=ev_seq, ev_tab6=nt_ev, ev_amp=z_ev, ev_y=ev_y, ev_rows=ev_rows,
            hv_seq=val_seq_u16, hv_tab6=nt_hv, hv_amp=z_hv, hv_y=va_labels, hv_rows=val_idx,
            pos_weight=pw, device=device,
        )

    for proto, bmap in (("strict", STRICT_BUDGETS), ("oracle", {n: STRICT_BUDGETS[n] for n in SENS_BUDGETS})):
        for n, nd in bmap.items():
            plist = [_run_one(proto, n, d, "G_echo_amp12_direct", 2026 + d, "p99_p1") for d in range(nd)]
            ap_m = float(np.mean([metrics_v6(va_labels, p)["mean_auprc"] for p in plist]))
            lv_m = float(np.mean([average_precision_score(va_labels[:, 1], p[:, 1]) for p in plist]))
            ef_m = float(np.mean([average_precision_score(va_labels[:, 8], p[:, 8]) for p in plist]))
            print(f"  [{proto:6s} n={n:5d}] G_echo_amp12_direct     Macro={ap_m:.5f} | LVWT={lv_m:.5f} | EFF={ef_m:.5f}", flush=True)
            if proto == "strict" and n in SENS_BUDGETS:
                plist_l = [_run_one(proto, n, d, "G_echo_amp12_direct_log", 2026 + d, "log_p99_p1") for d in range(nd)]
                ap_l = float(np.mean([metrics_v6(va_labels, p)["mean_auprc"] for p in plist_l]))
                lv_l = float(np.mean([average_precision_score(va_labels[:, 1], p[:, 1]) for p in plist_l]))
                print(f"  [{proto:6s} n={n:5d}] G_echo_amp12_direct_log Macro={ap_l:.5f} | LVWT={lv_l:.5f}", flush=True)

    # Summarize DirectAmpHead vs G_echo_base (wait until base probs exist or evaluate on completed ones)
    overall_rows, per_lbl_rows = [], []
    for proto, bmap in (("strict", STRICT_BUDGETS), ("oracle", {n: STRICT_BUDGETS[n] for n in SENS_BUDGETS})):
        for n, nd in bmap.items():
            base_paths = [out_root / proto / f"n{n}_draw{d}" / "G_echo_base" / "heldout_val_probs.npy" for d in range(nd)]
            if not all(p.exists() for p in base_paths):
                continue
            p_base = [np.load(p) for p in base_paths]
            pc, sc = generate_patient_seed_draws(len(va_labels), n_boot=1000, n_seeds=nd, seed=2026)
            r_base = eval_member_bootstrap(va_labels, p_base, pc, sc)
            for tag in ("G_echo_amp12_direct", "G_echo_amp12_direct_log"):
                amp_paths = [out_root / proto / f"n{n}_draw{d}" / tag / "heldout_val_probs.npy" for d in range(nd)]
                if not all(p.exists() for p in amp_paths):
                    continue
                r_amp = eval_member_bootstrap(va_labels, [np.load(p) for p in amp_paths], pc, sc)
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
                if tag == "G_echo_amp12_direct":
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
    pd.DataFrame(overall_rows).to_csv(REPORTS_ROOT / "task4_voltage_direct_overall.csv", index=False)
    pd.DataFrame(per_lbl_rows).to_csv(REPORTS_ROOT / "task4_voltage_direct_per_label.csv", index=False)

    assert_test_seal()
    print(f"[Step2b] ALL COMPLETED in {time.monotonic()-t0:.1f}s & TEST SEAL VERIFIED.", flush=True)


if __name__ == "__main__":
    main()
