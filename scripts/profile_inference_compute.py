#!/usr/bin/env python3
"""Stage 4 Part 3: Computational cost measurement (§10.2, zero test access).

Measures parameter counts, theoretical Conv1d+matmul/profiler FLOPs/MACs, pinned single-thread CPU latency (B=1),
and exclusive-idle GPU latency (B=1, B=128) for MIMIC v2 and EchoNext models (plus fusion overhead).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import perf_counter_ns
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile as torch_profile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shd.experiments.echonext_budget import make_model
from shd.training.losses import extract_logits
from shd.utils.paths import get_path
from shd.protocol.recipes import build_v6_model

WARMUP = 20
ITERATIONS = 100


def _now() -> str:
    return datetime.now(ZoneInfo("Europe/London")).isoformat()


def _nvidia(cols: str, apps: bool = False) -> list[str]:
    sw = "--query-compute-apps" if apps else "--query-gpu"
    out = subprocess.check_output(["nvidia-smi", f"{sw}={cols}", "--format=csv,noheader,nounits"], text=True).strip()
    return [line.strip() for line in out.splitlines() if line.strip()]


def _pick_idle_gpu() -> int | None:
    busy_uuids = {r.split(",")[0].strip() for r in _nvidia("gpu_uuid,pid,used_memory", apps=True)}
    for line in _nvidia("index,uuid,memory.used,utilization.gpu", apps=False):
        idx, uuid, mem_used, util = [x.strip() for x in line.split(",")]
        if uuid not in busy_uuids and int(mem_used) <= 128 and int(util) == 0:
            return int(idx)
    return None


def _count_params(models: list[nn.Module]) -> dict[str, int]:
    total = sum(p.numel() for m in models for p in m.parameters())
    trainable = sum(p.numel() for m in models for p in m.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


def _profile_flops_macs(models: list[nn.Module], forward_fn) -> dict[str, Any]:
    macs = Counter()

    def _conv1d_hook(mod: nn.Conv1d, _inp, out):
        macs["Conv1d"] += int(out.numel()) * (mod.in_channels // mod.groups) * int(mod.kernel_size[0])

    hooks = [m.register_forward_hook(_conv1d_hook) for model in models for m in model.modules() if isinstance(m, nn.Conv1d)]
    try:
        with torch_profile(activities=[ProfilerActivity.CPU], with_flops=True, record_shapes=True) as prof:
            forward_fn()
    finally:
        for h in hooks:
            h.remove()

    supported = Counter()
    for ev in prof.events():
        if ev.flops:
            supported[ev.name] += int(ev.flops)
    matmul_flops = sum(v for k, v in supported.items() if k in {"aten::addmm", "aten::mm", "aten::bmm", "aten::baddbmm", "aten::matmul"})
    conv_macs = int(macs["Conv1d"])
    flops = 2 * conv_macs + sum(supported.values())
    return {
        "MACs": int(conv_macs + matmul_flops // 2),
        "FLOPs": int(flops),
        "conv1d_MACs": conv_macs,
        "profiler_FLOPs": int(sum(supported.values())),
    }


def _latency_ms(fn, sync_fn) -> dict[str, float]:
    for _ in range(WARMUP):
        fn()
    sync_fn()
    samples = []
    for _ in range(ITERATIONS):
        t0 = perf_counter_ns()
        fn()
        sync_fn()
        samples.append((perf_counter_ns() - t0) / 1e6)
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(np.mean(arr)),
    }


def _load_mimic_models(runs_dir: Path, name: str) -> tuple[list[nn.Module], int, int]:
    if name in ("DGRNet", "DGRNet_x2"):
        cfgs = [json.loads((runs_dir / "p0_core" / f"DGRNet_seed{s}" / "config.json").read_text()) for s in ([2026, 2027] if name == "DGRNet_x2" else [2026])]
    elif name == "ECGFounder-Frozen":
        cfgs = [json.loads((runs_dir / "p0_core" / "ECGFounder-Frozen_seed2026" / "config.json").read_text())]
    elif name == "ECGFounder-FT":
        cfgs = [json.loads((runs_dir / "p0_core" / "ECGFounder-FT_seed2026" / "config.json").read_text())]
    elif name == "GS-ECG":
        cfgs = [
            json.loads((runs_dir / "p0_core" / "ECGFounder-Frozen_seed2026" / "config.json").read_text()),
            json.loads((runs_dir / "p0_core" / "DGRNet_seed2026" / "config.json").read_text()),
        ]
    elif name in ("Net1D-RandomInit", "ABL-dil", "ABL-norm", "ABL-rank"):
        cfgs = [json.loads((runs_dir / "p1_ablations" / f"{name}_seed2026" / "config.json").read_text())]
    else:
        raise ValueError(name)
    models = [build_v6_model(c).eval() for c in cfgs]
    return models, int(cfgs[0]["model"]["num_labels"]), int(cfgs[0]["model"]["num_tabular"])


def _load_echonext_models(en_root: Path, author_dir: Path, name: str) -> tuple[list[nn.Module], int, int, int]:
    if name == "Official-EchoNext-Mini":
        spec = importlib.util.spec_from_file_location("author_resnet1d_tab", author_dir / "cradlenet/models/resnet1d_tabular.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        m = mod.ResNet1dWithTabular(len_tabular_feature_vector=7, filter_size=16, num_classes=12).eval()
        return [m], 12, 7, 2500
    cfg_dir = en_root / "configs"
    if name in ("DGRNet", "DGRNet_x2"):
        cfgs = [json.loads((cfg_dir / f"DGRNET_seed{s}.json").read_text()) for s in ([2026, 2027] if name == "DGRNet_x2" else [2026])]
    elif name == "ECGFounder-Frozen":
        cfgs = [json.loads((cfg_dir / "FROZEN_seed2026.json").read_text())]
    elif name == "ECGFounder-FT":
        ft_cond = json.loads((en_root / "selection/ft_selection.json").read_text())["selected"]["condition"]
        cfgs = [json.loads((cfg_dir / f"{ft_cond}_seed2026.json").read_text())]
    elif name == "GS-ECG":
        cfgs = [json.loads((cfg_dir / "FROZEN_seed2026.json").read_text()), json.loads((cfg_dir / "DGRNET_seed2026.json").read_text())]
    else:
        raise ValueError(name)
    models = [make_model(c).eval() for c in cfgs]
    return models, 12, 7, 5000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    runs_dir = get_path("checkpoints", "mimic_iv_ext_shd")
    en_root = get_path("checkpoints", "echonext_mini")
    author_dir = get_path("checkpoints", "echonext_author_optional")
    out_dir = Path(args.output_dir) if args.output_dir else (get_path("results", "root") / "compute_cost")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pin single thread / single core for deterministic CPU timing
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    idle_gpu = None if args.cpu_only else _pick_idle_gpu()
    if not args.cpu_only and idle_gpu is None:
        raise RuntimeError("No exclusive idle GPU (0 processes, mem<=128MiB, util=0%) available for GPU latency timing")

    targets = [
        ("MIMIC_v2", m)
        for m in ("DGRNet", "DGRNet_x2", "ECGFounder-Frozen", "ECGFounder-FT", "GS-ECG", "Net1D-RandomInit", "ABL-dil", "ABL-norm", "ABL-rank")
    ] + [
        ("EchoNext", m)
        for m in ("DGRNet", "DGRNet_x2", "ECGFounder-Frozen", "ECGFounder-FT", "GS-ECG", "Official-EchoNext-Mini")
    ]

    rows = []
    for ds_name, model_name in targets:
        if ds_name == "MIMIC_v2":
            models, n_lbl, n_tab = _load_mimic_models(runs_dir, model_name)
            n_samp = 5000
        else:
            models, n_lbl, n_tab, n_samp = _load_echonext_models(en_root, author_dir, model_name)

        is_fusion = model_name in ("GS-ECG", "DGRNet_x2")
        p_counts = _count_params(models)

        # CPU B=1 profiling + latency
        for m in models:
            m.cpu()
        w_cpu = torch.randn(1, 1, n_samp, 12, dtype=torch.float32)
        t_cpu = torch.randn(1, n_tab, dtype=torch.float32)
        with torch.inference_mode():
            def _fwd_cpu():
                outs = [torch.sigmoid(extract_logits(m((w_cpu, t_cpu))).float()) for m in models]
                if is_fusion:
                    return 0.5 * outs[0] + 0.5 * outs[1]
                return outs[0]

            prof = _profile_flops_macs(models, _fwd_cpu)
            cpu_b1 = _latency_ms(_fwd_cpu, lambda: None)

        gpu_res: dict[str, Any] = {}
        if idle_gpu is not None:
            dev = torch.device(f"cuda:{idle_gpu}")
            for m in models:
                m.to(dev)
            for bs in (1, 128):
                w_g = torch.randn(bs, 1, n_samp, 12, device=dev, dtype=torch.float32)
                t_g = torch.randn(bs, n_tab, device=dev, dtype=torch.float32)
                with torch.inference_mode():
                    def _fwd_gpu():
                        outs = [torch.sigmoid(extract_logits(m((w_g, t_g))).float()) for m in models]
                        if is_fusion:
                            return 0.5 * outs[0] + 0.5 * outs[1]
                        return outs[0]
                    gpu_res[f"gpu_b{bs}"] = _latency_ms(_fwd_gpu, lambda: torch.cuda.synchronize(dev))
            for m in models:
                m.cpu()
            torch.cuda.empty_cache()

        rows.append(
            {
                "dataset": ds_name,
                "model": model_name,
                "input_samples": n_samp,
                "n_labels": n_lbl,
                "n_tabular": n_tab,
                **p_counts,
                "MACs": prof["MACs"],
                "FLOPs": prof["FLOPs"],
                "cpu_b1_median_ms": cpu_b1["median_ms"],
                "cpu_b1_p95_ms": cpu_b1["p95_ms"],
                "gpu_b1_median_ms": gpu_res.get("gpu_b1", {}).get("median_ms"),
                "gpu_b1_p95_ms": gpu_res.get("gpu_b1", {}).get("p95_ms"),
                "gpu_b128_median_ms": gpu_res.get("gpu_b128", {}).get("median_ms"),
                "gpu_b128_p95_ms": gpu_res.get("gpu_b128", {}).get("p95_ms"),
                "gpu_index": idle_gpu,
                "timing_boundary": "device_resident_forward_including_prob_blend_excludes_dataloader",
            }
        )
        print(f"[cost] {ds_name}/{model_name}: params={p_counts['total_params']:,} FLOPs={prof['FLOPs']/1e9:.3f}G cpu_b1={cpu_b1['median_ms']:.2f}ms", flush=True)

    with (out_dir / "compute_cost_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "completed_london": _now(),
        "gpu_device": torch.cuda.get_device_name(idle_gpu) if idle_gpu is not None else None,
        "cpu_threads": 1,
        "rows": rows,
    }
    (out_dir / "compute_cost_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("COMPUTE_COST_OK", flush=True)


if __name__ == "__main__":
    main()
