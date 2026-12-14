#!/usr/bin/env python3
"""Evaluate the authors' publicly released EchoNext-Mini Model checkpoint on EchoNext-Mini.

Source model & weights (public GitHub repository):
  https://github.com/PierreElias/IntroECG/tree/master/7-EchoNext%20Minimodel
Source dataset (PhysioNet, EchoNext 1.1.1):
  https://physionet.org/content/echonext/1.1.1/

Uses the unmodified released architecture and preprocessed arrays without retraining,
resampling, extra normalization, or threshold search. Writes test_probs.npy to
checkpoints/echonext_mini_released/test_probs.npy by default.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from echonext_mini_baselines.constants import LABEL_COLUMNS  # noqa: E402
from shd.utils.paths import get_path  # noqa: E402

PAPER_POSITIVES = np.array([962, 1061, 286, 66, 337, 353, 20, 419, 69, 699, 375, 2318])
KEYS = ("mean_auroc_12", "mean_auprc_12", "shd_auroc", "shd_auprc")


def _now_london() -> str:
    return datetime.now(ZoneInfo("Europe/London")).isoformat()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _scores(labels: np.ndarray, probs: np.ndarray) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    auc = np.array([roc_auc_score(labels[:, j], probs[:, j]) for j in range(12)])
    ap = np.array([average_precision_score(labels[:, j], probs[:, j]) for j in range(12)])
    summary = {
        "mean_auroc_12": float(auc.mean()),
        "mean_auprc_12": float(ap.mean()),
        "shd_auroc": float(auc[-1]),
        "shd_auprc": float(ap[-1]),
        "mean_auroc_11_sublabels": float(auc[:-1].mean()),
        "mean_auprc_11_sublabels": float(ap[:-1].mean()),
    }
    return summary, auc, ap


def _choose_device(request: str) -> torch.device:
    if request != "auto":
        return torch.device(request)
    if torch.cuda.is_available():
        try:
            active = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True
            )
            for line in subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"], text=True
            ).splitlines():
                idx, uuid, mem = [v.strip() for v in line.split(",")]
                if uuid not in active and int(mem) < 512:
                    return torch.device(f"cuda:{idx}")
        except Exception:
            return torch.device("cuda:0")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--released-model-dir",
        type=Path,
        required=True,
        help="Local path to cloned IntroECG/7-EchoNext Minimodel directory containing cradlenet/ and models/.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=get_path("processed", "echonext_mini"),
        help="Path to PhysioNet EchoNext 1.1.1 directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=get_path("checkpoints", "echonext_mini_released").parent,
        help="Directory where test_probs.npy and summary metrics will be written.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    author_dir = args.released_model_dir.resolve()
    data_dir = args.data_dir.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model_source = author_dir / "cradlenet/models/resnet1d_tabular.py"
    weight_path = author_dir / "models/echonext_multilabel_minimodel/weights.pt"
    meta_path = data_dir / "echonext_metadata_100k.csv"
    for req in (model_source, weight_path, meta_path):
        if not req.exists():
            raise FileNotFoundError(f"Required input missing: {req}")

    meta = pd.read_csv(meta_path)
    test = meta[meta["split"].eq("test")].reset_index(drop=True)
    y = test[list(LABEL_COLUMNS)].to_numpy(dtype=np.float32)
    np.testing.assert_array_equal(y.sum(axis=0), PAPER_POSITIVES)

    waves = np.load(data_dir / "EchoNext_test_waveforms.npy", mmap_mode="r", allow_pickle=False)
    tabs = np.load(data_dir / "EchoNext_test_tabular_features.npy", mmap_mode="r", allow_pickle=False)
    assert waves.shape == (5442, 1, 2500, 12) and tabs.shape == (5442, 7)

    spec = importlib.util.spec_from_file_location("official_echonext_model", model_source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    model = module.ResNet1dWithTabular(len_tabular_feature_vector=7, filter_size=16, num_classes=12)
    saved = torch.load(weight_path, map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model"], strict=True)
    assert sum(p.numel() for p in model.parameters()) == 1046080

    device = _choose_device(args.device)
    model.requires_grad_(False).eval().to(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    prob_parts = []
    with torch.inference_mode():
        for start in range(0, len(test), args.batch_size):
            w = np.asarray(waves[start : start + args.batch_size], dtype=np.float32)
            t = np.asarray(tabs[start : start + args.batch_size], dtype=np.float32)
            logits = model((torch.from_numpy(w.copy()).to(device), torch.from_numpy(t.copy()).to(device)))
            prob_parts.append(torch.sigmoid(logits.float()).cpu().numpy())

    probs = np.concatenate(prob_parts, axis=0)
    assert probs.shape == y.shape and np.isfinite(probs).all()
    np.save(out_dir / "test_probs.npy", probs)

    point, auc, ap = _scores(y, probs)
    pd.DataFrame(
        {"label": list(LABEL_COLUMNS), "n_positive": y.sum(axis=0).astype(int), "auroc": auc, "auprc": ap}
    ).to_csv(out_dir / "released_model_per_finding.csv", index=False)

    summary = {
        "completed_london": _now_london(),
        "weights_sha256": _sha256(weight_path),
        "test_probs_sha256": _sha256(out_dir / "test_probs.npy"),
        "metrics": point,
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
        },
    }
    (out_dir / "released_model_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
