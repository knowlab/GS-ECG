"""Checkpoint and run-metadata I/O helpers."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import torch


def save_checkpoint(
    state: dict[str, Any],
    run_dir: Path,
    filename: str = "checkpoint.pt",
    is_best: bool = False,
    best_filename: str = "best_model.pt",
) -> None:
    path = run_dir / filename
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)
    if is_best:
        best_path = run_dir / best_filename
        tmp2 = best_path.with_suffix(".tmp")
        torch.save(state, tmp2)
        os.replace(tmp2, best_path)


def load_resume(run_dir: Path, filename: str = "checkpoint.pt") -> dict[str, Any] | None:
    path = run_dir / filename
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


def write_run_config(run_dir: Path, config: dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "run_config.json"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(config, f, indent=2, default=str)
    os.replace(tmp, path)


def append_history(run_dir: Path, row: dict[str, Any], filename: str = "history.csv") -> None:
    path = run_dir / filename
    write_header = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
