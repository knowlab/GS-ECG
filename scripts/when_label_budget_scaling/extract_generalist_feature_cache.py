#!/usr/bin/env python3
"""Extract frozen ECGFounder features (G150 logits, pooled embeddings, bfloat16 sequence tokens).

Strictly reads T_expert (162,256 ECGs) and val (7,603 ECGs); NEVER reads test.
Verifies exact val G150 parity against runs_v2/knowledge_step1/data/g150_val_logits.npy
and exact spot-check parity against ECGFounderDualFusion.forward_sequence.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ECGFounder"))

from net1d import Net1D  # noqa: E402
from shd.data.test_guard import authorize_test_access, verify_test_locks  # noqa: E402
from shd.utils.paths import get_path  # noqa: E402
from shd.protocol.dataset import V6MimicDataset, make_v6_loader  # noqa: E402
from shd.protocol.recipes import build_v6_model, get_v6_recipe  # noqa: E402


def _preprocess_g150_batch(raw_batch: np.ndarray) -> np.ndarray:
    """Match scripts/knowledge_step1/extract_ecgfounder_g150.py exactly."""
    x = np.transpose(np.asarray(raw_batch, dtype=np.float32), (0, 2, 1))
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    mu = x.mean(axis=(1, 2), keepdims=True)
    sd = x.std(axis=(1, 2), keepdims=True) + np.float32(1e-8)
    return ((x - mu) / sd).astype(np.float32, copy=False)


def _extract_g150_and_pooled(
    model: torch.nn.Module,
    wave_mmap: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(indices)
    logits_out = np.empty((n, 150), dtype=np.float32)
    pooled_out = np.empty((n, 1024), dtype=np.float32)
    order = np.argsort(indices)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            sel_pos = order[start : start + batch_size]
            raw_idx = indices[sel_pos]
            if len(raw_idx) > 1 and np.all(raw_idx[1:] == raw_idx[:-1] + 1):
                raw_chunk = wave_mmap[int(raw_idx[0]) : int(raw_idx[-1]) + 1, 0]
            else:
                raw_chunk = wave_mmap[raw_idx, 0]
            xb = torch.from_numpy(_preprocess_g150_batch(raw_chunk)).to(device, non_blocking=True)
            logits, feat = model(xb)
            logits_out[sel_pos] = logits.float().cpu().numpy()
            pooled_out[sel_pos] = feat.float().cpu().numpy()
    assert np.isfinite(logits_out).all() and np.isfinite(pooled_out).all()
    return logits_out, pooled_out


def main() -> None:
    t0 = time.monotonic()
    locks_dir = get_path("checkpoints", "governance_locks")
    verify_test_locks(locks_dir)
    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    m_dir = runs_dir / "manifests"
    split_dir = get_path("processed", "mimic_iv_ext_shd_splits")
    out_dir = runs_dir / "shared_g_cache"
    out_dir.mkdir(parents=True, exist_ok=True)

    expert_idx = np.load(m_dir / "expert_indices.npy").astype(np.int64)
    val_idx = np.load(m_dir / "val_indices.npy").astype(np.int64)
    assert len(expert_idx) == 162256 and len(val_idx) == 7603

    w_train_path = split_dir / "MIMIC_SHD_train_waveforms.npy"
    w_val_path = split_dir / "MIMIC_SHD_val_waveforms.npy"
    authorize_test_access(w_train_path, caller="scripts.lowdata.extract_expert_g_cache", split="expert")
    authorize_test_access(w_val_path, caller="scripts.lowdata.extract_expert_g_cache", split="val")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_path = get_path("checkpoints", "ecgfounder_pretrained_weights")

    # Pass 1: Pretrained 150-class G150 logits & 1024-dim pooled embeddings
    net150 = Net1D(
        in_channels=12,
        base_filters=64,
        ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16,
        stride=2,
        groups_width=16,
        verbose=False,
        use_bn=False,
        use_do=False,
        n_classes=150,
        return_features=True,
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    missing, unexpected = net150.load_state_dict(ckpt["state_dict"], strict=True)
    assert not missing and not unexpected
    del ckpt
    net150.eval()

    wf_train = np.load(w_train_path, mmap_mode="r")
    wf_val = np.load(w_val_path, mmap_mode="r")

    t1 = time.monotonic()
    exp_g150, exp_pooled = _extract_g150_and_pooled(net150, wf_train, expert_idx, device, batch_size=256)
    val_g150, val_pooled = _extract_g150_and_pooled(net150, wf_val, val_idx, device, batch_size=256)
    del net150
    if device.type == "cuda":
        torch.cuda.empty_cache()

    arch_val_g150 = np.load(runs_dir / "knowledge_step1/data/g150_val_logits.npy")
    g150_val_diff = float(np.max(np.abs(val_g150 - arch_val_g150)))
    assert g150_val_diff < 1e-4, f"G150 val parity failed: {g150_val_diff}"
    print(f"Pass 1 done in {time.monotonic() - t1:.1f}s; G150 val max_diff = {g150_val_diff:.3e}", flush=True)

    np.save(out_dir / "expert_indices.npy", expert_idx)
    np.save(out_dir / "val_indices.npy", val_idx)
    np.save(out_dir / "expert_g150_logits.npy", exp_g150)
    np.save(out_dir / "expert_g_pooled.npy", exp_pooled)
    np.save(out_dir / "val_g_pooled.npy", val_pooled)

    # Pass 2: Exact V6MimicDataset + sample_zscore + autocast(bf16) ecg_seq tokens (20, 1024)
    t2 = time.monotonic()
    cfg = get_v6_recipe("ECGFounder-Frozen", seed=2026)
    v6_model = build_v6_model(cfg).to(device).eval()
    backbone = v6_model.ecgfounder
    backbone.eval()

    # Build lookup map from original train row index -> 0..162255
    pos_map = np.full(int(expert_idx.max()) + 1, -1, dtype=np.int64)
    pos_map[expert_idx] = np.arange(len(expert_idx), dtype=np.int64)

    ds_exp = V6MimicDataset("expert", indices=np.sort(expert_idx))
    exp_loader = make_v6_loader(ds_exp, batch_size=256, shuffle=False, seed=2026, num_workers=2)

    exp_mm = np.lib.format.open_memmap(
        out_dir / "expert_ecg_seq_bf16_u16.npy",
        mode="w+",
        dtype=np.uint16,
        shape=(len(expert_idx), 20, 1024),
    )
    with torch.no_grad():
        for ids, wave, _, _ in exp_loader:
            w = wave.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                ecg_x = w.squeeze(1).transpose(1, 2).contiguous()
                mu = ecg_x.mean(dim=(1, 2), keepdim=True)
                sigma = ecg_x.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
                ecg_x = (ecg_x - mu) / sigma
                seq = backbone.forward_sequence(ecg_x)
            u16 = seq.to(torch.bfloat16).view(torch.uint16).cpu().numpy()
            target_pos = pos_map[ids.numpy()]
            assert (target_pos >= 0).all()
            exp_mm[target_pos] = u16
    exp_mm.flush()
    del exp_mm

    ds_val = V6MimicDataset("val")
    val_loader = make_v6_loader(ds_val, batch_size=256, shuffle=False, seed=2026, num_workers=2)
    val_parts = []
    with torch.no_grad():
        for ids, wave, _, tab in val_loader:
            w = wave.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                ecg_x = w.squeeze(1).transpose(1, 2).contiguous()
                mu = ecg_x.mean(dim=(1, 2), keepdim=True)
                sigma = ecg_x.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
                ecg_x = (ecg_x - mu) / sigma
                seq = backbone.forward_sequence(ecg_x)
            val_parts.append(seq.to(torch.bfloat16).view(torch.uint16).cpu().numpy())
    val_u16 = np.concatenate(val_parts, axis=0)
    assert val_u16.shape == (len(val_idx), 20, 1024)
    np.save(out_dir / "val_ecg_seq_bf16_u16.npy", val_u16)

    # Spot-check exact 0.0 diff vs full v6_model forward at matching batch_size=256 on first 256 val rows
    _, spot_w, _, spot_t = ds_val.__getitems__(list(range(256)))
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        ref_seq = v6_model((spot_w.to(device), spot_t.to(device)))["aux"]["ecgfounder_sequence_features"].to(torch.bfloat16).float().cpu()
    cached_seq = torch.from_numpy(val_u16[:256]).view(torch.bfloat16).float()
    spot_diff = float((ref_seq - cached_seq).abs().max())
    assert spot_diff == 0.0, f"Spot parity check non-zero: {spot_diff}"

    manifest = {
        "created_seconds": round(time.monotonic() - t0, 2),
        "pass2_seconds": round(time.monotonic() - t2, 2),
        "g150_val_max_abs_diff": g150_val_diff,
        "ecg_seq_spot_max_abs_diff": spot_diff,
        "expert_rows": int(len(expert_idx)),
        "val_rows": int(len(val_idx)),
        "checkpoint": str(ckpt_path),
        "test_accessed": False,
        "test_lock_sha256": hashlib.sha256((locks_dir / "TEST_ACCESS_LOG.jsonl").read_bytes()).hexdigest(),
    }
    (out_dir / "cache_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    verify_test_locks(locks_dir)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
