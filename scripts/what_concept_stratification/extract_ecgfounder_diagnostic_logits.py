#!/usr/bin/env python3
"""Extract frozen 12-lead ECGFounder pretrained 150-class 12SL logits on T_fusion and val.

Strictly uses T_fusion (28,606 ECGs) and val (7,603 ECGs); never reads any test-split file.
Outputs under runs_v2/knowledge_step1/data/:
  - ecgfounder_150_tasks.txt
  - g150_fusion_logits.npy   (28606, 150) float32
  - g150_val_logits.npy      (7603, 150) float32
  - g150_sanity_check_tfusion.csv
"""

from __future__ import annotations

import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ECGFounder"))

from net1d import Net1D  # noqa: E402
from shd.utils.paths import get_path  # noqa: E402

TASKS_URL = "https://raw.githubusercontent.com/PKUDigitalHealth/ECGFounder/master/tasks.txt"


def fetch_or_load_tasks(out_path: Path) -> list[str]:
    if out_path.exists():
        lines = [ln.strip() for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        txt = urllib.request.urlopen(TASKS_URL, timeout=20).read().decode("utf-8")
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert len(lines) == 150, f"Expected 150 tasks, got {len(lines)}"
    assert lines[0] == "ABNORMAL ECG", lines[0]
    assert lines[5] == "ATRIAL FIBRILLATION", lines[5]
    assert lines[149] == "MULTIFOCAL ATRIAL TACHYCARDIA", lines[149]
    return lines


def preprocess_batch(raw_batch: np.ndarray) -> np.ndarray:
    """raw_batch: (B, 5000, 12) in mV -> (B, 12, 5000) per-record z-scored float32."""
    x = np.transpose(np.asarray(raw_batch, dtype=np.float32), (0, 2, 1))
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    mu = x.mean(axis=(1, 2), keepdims=True)
    sd = x.std(axis=(1, 2), keepdims=True) + np.float32(1e-8)
    return ((x - mu) / sd).astype(np.float32, copy=False)


def infer_split_logits(
    model: torch.nn.Module,
    wave_mmap: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    n = len(indices)
    out = np.empty((n, 150), dtype=np.float32)
    # Sort indices for sequential mmap I/O, then restore exact original order
    order = np.argsort(indices)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            sel_pos = order[start : start + batch_size]
            raw_idx = indices[sel_pos]
            if len(raw_idx) > 1 and np.all(raw_idx[1:] == raw_idx[:-1] + 1):
                raw_chunk = wave_mmap[int(raw_idx[0]) : int(raw_idx[-1]) + 1, 0]
            else:
                raw_chunk = wave_mmap[raw_idx, 0]
            xb = preprocess_batch(raw_chunk)
            logits = model(torch.from_numpy(xb).to(device, non_blocking=True))
            out[sel_pos] = logits.float().cpu().numpy()
    assert np.isfinite(out).all(), "Non-finite logits produced!"
    return out


def compute_sanity_table(
    logits: np.ndarray,
    st_df: pd.DataFrame,
    split_name: str,
) -> pd.DataFrame:
    # Closest 12SL statement indices corresponding to each of the 8 MIMIC flags
    specs = [
        ("AF_FLUTTER", "max(idx5 AF, idx32 AFL)", lambda L: np.maximum(L[:, 5], L[:, 32])),
        ("LAE", "idx13 LEFT ATRIAL ENLARGEMENT", lambda L: L[:, 13]),
        ("RAE", "idx60 RIGHT ATRIAL ENLARGEMENT", lambda L: L[:, 60]),
        ("LBBB_IVCD", "max(20,62,89,112 LBBB/IVCD)", lambda L: L[:, [20, 62, 89, 112]].max(axis=1)),
        ("RBBB", "idx11 RIGHT BUNDLE BRANCH BLOCK", lambda L: L[:, 11]),
        ("INFARCT", "max(12,17,24,40,54,61,88,132 INFARCT)", lambda L: L[:, [12, 17, 24, 40, 54, 61, 88, 132]].max(axis=1)),
        ("LVH", "max(26,63 LVH)", lambda L: np.maximum(L[:, 26], L[:, 63])),
        ("LOW_VOLTAGE_STMT", "idx15 LOW VOLTAGE QRS", lambda L: L[:, 15]),
    ]
    rows = []
    for col, desc, fn in specs:
        y = st_df[col].values.astype(int)
        score = fn(logits)
        auc = float(roc_auc_score(y, score))
        rows.append(
            {
                "split": split_name,
                "mimic_flag": col,
                "positives": int(y.sum()),
                "total": int(len(y)),
                "matched_g150": desc,
                "auroc": auc,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    out_dir = PROJECT_ROOT / "runs_v2/knowledge_step1/data"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks_path = out_dir / "ecgfounder_150_tasks.txt"
    tasks = fetch_or_load_tasks(tasks_path)
    print(f"Loaded {len(tasks)} official 12SL task names -> {tasks_path}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_path = get_path("checkpoints", "ecgfounder_pretrained_weights")
    model = Net1D(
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
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=True)
    assert not missing and not unexpected, f"Load mismatch: missing={missing}, unexpected={unexpected}"
    model.eval()
    print(f"Loaded 150-class ECGFounder checkpoint strict=True on {device}: {ckpt_path}")

    # Load indices strictly for fusion and val (no test access)
    fidx = np.load(PROJECT_ROOT / "manifests_v2/fusion_indices.npy")
    vidx = np.load(PROJECT_ROOT / "runs_v2/manifests/val_indices.npy")
    assert len(fidx) == 28606 and len(vidx) == 7603

    wf_train = np.load(PROJECT_ROOT / "split_outputs_v2/MIMIC_SHD_train_waveforms.npy", mmap_mode="r")
    wf_val = np.load(PROJECT_ROOT / "split_outputs_v2/MIMIC_SHD_val_waveforms.npy", mmap_mode="r")

    t1 = time.time()
    g150_fusion = infer_split_logits(model, wf_train, fidx, device, batch_size=256)
    print(f"T_fusion inference done: {g150_fusion.shape} in {time.time() - t1:.2f}s")

    t2 = time.time()
    g150_val = infer_split_logits(model, wf_val, vidx, device, batch_size=256)
    print(f"val inference done: {g150_val.shape} in {time.time() - t2:.2f}s")

    np.save(out_dir / "g150_fusion_logits.npy", g150_fusion)
    np.save(out_dir / "g150_val_logits.npy", g150_val)

    # Sanity check alignment against MIMIC machine flags on both T_fusion and val
    st_raw = pd.read_csv(out_dir / "strata_v2_broad.csv").set_index("study_id")
    tf_ids = pd.read_csv(out_dir / "tfusion_ids.csv").study_id.values
    va_ids = pd.read_csv(PROJECT_ROOT / "manifests_v2/val_row_map.csv").ecg_study_id.values

    sc_tf = compute_sanity_table(g150_fusion, st_raw.loc[tf_ids], "T_fusion")
    sc_va = compute_sanity_table(g150_val, st_raw.loc[va_ids], "val")
    sc_tf.to_csv(out_dir / "g150_sanity_check_tfusion.csv", index=False)

    print("=== Sanity Check: T_fusion ===")
    print(sc_tf.to_string(index=False))
    print("=== Sanity Check: val ===")
    print(sc_va.to_string(index=False))

    sc_tf_map = sc_tf.set_index("mimic_flag")["auroc"].to_dict()
    assert sc_tf_map["AF_FLUTTER"] > 0.97, sc_tf_map
    assert sc_tf_map["RBBB"] > 0.96, sc_tf_map
    assert sc_tf_map["LBBB_IVCD"] > 0.95, sc_tf_map
    sc_va_map = sc_va.set_index("mimic_flag")["auroc"].to_dict()
    assert sc_va_map["AF_FLUTTER"] > 0.97, sc_va_map
    assert sc_va_map["RBBB"] > 0.97, sc_va_map
    assert sc_va_map["LBBB_IVCD"] > 0.95, sc_va_map

    print(f"All assertions PASSED in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
