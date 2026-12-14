"""Data-layer test-set guard for GS-ECG (MIMIC-IV-Ext-SHD).

Blocks any attempt to read MIMIC-IV-Ext-SHD locked test inputs or labels until both
checkpoints/governance_locks/ANALYSIS_PLAN_LOCK.json and
checkpoints/governance_locks/MODEL_LOCK.json exist, declare locked=True, and pass
SHA256 verification on every locked file. Every authorized test-file access is
appended to checkpoints/governance_locks/TEST_ACCESS_LOG.jsonl.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from shd.utils.paths import PROJECT_ROOT, get_path


def _london_now() -> str:
    return datetime.now(ZoneInfo("Europe/London")).isoformat()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_locks_dir() -> Path:
    cfg_path = PROJECT_ROOT / "configs" / "paths.yaml"
    if cfg_path.exists():
        return get_path("checkpoints", "governance_locks")
    return PROJECT_ROOT / "checkpoints" / "governance_locks"


def _resolve_locked_target(target_path: Path, locks_base: Path) -> Path:
    """Resolve locked relative paths recorded in the read-only governance lock files."""
    if target_path.is_absolute():
        return target_path
    parts = target_path.parts
    if parts:
        prefix_map = {
            "runs_v2": PROJECT_ROOT / "checkpoints" / "mimic_iv_ext_shd",
            "locks": PROJECT_ROOT / "checkpoints" / "governance_locks",
            "manifests_v2": PROJECT_ROOT / "data" / "processed" / "mimic_iv_ext_shd" / "manifests",
            "split_outputs_v2": PROJECT_ROOT / "data" / "processed" / "mimic_iv_ext_shd" / "splits",
            "outputs_v2": PROJECT_ROOT / "data" / "processed" / "mimic_iv_ext_shd" / "tables",
        }
        if parts[0] in prefix_map:
            mapped = prefix_map[parts[0]].joinpath(*parts[1:])
            if mapped.exists():
                return mapped
    direct = PROJECT_ROOT / target_path
    if direct.exists():
        return direct
    fallback = locks_base.resolve().parent / target_path
    if fallback.exists():
        return fallback
    return direct


def is_test_path(path: Path | str | None, *, split: str | None = None) -> bool:
    if split == "test":
        return True
    if path is None:
        return False
    p = Path(path)
    name = p.name.lower()
    if name.startswith("mimic_shd_test_") or name == "mimic_shd_test.h5":
        return True
    parent_names = {part.lower() for part in p.parts[:-1]}
    if ("manifests_v2" in parent_names or "manifests" in parent_names) and name.startswith("test_"):
        return True
    if name in {"test_row_map.csv", "test_labels.npy", "test_tabular_raw.npy", "test_indices.npy"}:
        return True
    return False


def _collect_locked_entries(payload: Any, *, source_name: str) -> list[tuple[Path, str]]:
    entries: list[tuple[Path, str]] = []

    def _visit(obj: Any) -> None:
        if isinstance(obj, dict):
            if isinstance(obj.get("path"), str) and isinstance(obj.get("sha256"), str):
                entries.append((Path(obj["path"]), obj["sha256"].lower()))
            for k, v in obj.items():
                if k in {"analysis_plan", "files", "checkpoints", "fusions", "thresholds", "manifests"}:
                    _visit(v)
        elif isinstance(obj, list):
            for item in obj:
                _visit(item)

    _visit(payload)
    if not entries:
        raise PermissionError(f"{source_name} contains no locked (path, sha256) entries.")
    return entries


def verify_test_locks(locks_dir: Path | str | None = None) -> dict[str, str]:
    base = Path(locks_dir) if locks_dir is not None else default_locks_dir()
    plan_lock = base / "ANALYSIS_PLAN_LOCK.json"
    model_lock = base / "MODEL_LOCK.json"

    missing = [str(p) for p in (plan_lock, model_lock) if not p.exists()]
    if missing:
        raise PermissionError(
            "Test-set access denied by data-layer guard: missing required lock file(s): "
            + ", ".join(missing)
        )

    info: dict[str, str] = {}
    for label, lock_path, out_key in (
        ("ANALYSIS_PLAN_LOCK.json", plan_lock, "plan_lock_sha256"),
        ("MODEL_LOCK.json", model_lock, "model_lock_sha256"),
    ):
        try:
            payload = json.loads(lock_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise PermissionError(f"Test-set access denied: failed to parse {label}: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("locked") is not True:
            raise PermissionError(f"Test-set access denied: {label} does not have locked=true.")
        entries = _collect_locked_entries(payload, source_name=label)
        for target_path, expected_sha in entries:
            resolved = _resolve_locked_target(target_path, base)
            if not resolved.exists():
                raise PermissionError(
                    f"Test-set access denied: locked file referenced in {label} is missing: {resolved}"
                )
            actual_sha = _file_sha256(resolved)
            if actual_sha != expected_sha:
                raise PermissionError(
                    f"Test-set access denied: SHA256 mismatch for {resolved} listed in {label} "
                    f"(expected {expected_sha}, got {actual_sha})."
                )
        info[out_key] = _file_sha256(lock_path)
    return info


def authorize_test_access(
    path: Path | str | None,
    *,
    caller: str,
    split: str | None = None,
    locks_dir: Path | str | None = None,
) -> dict[str, str] | None:
    """Permit test-set access only when both locks verify cleanly, and append an audit log entry."""
    if not is_test_path(path, split=split):
        return None
    base = Path(locks_dir) if locks_dir is not None else default_locks_dir()
    lock_info = verify_test_locks(base)
    base.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_london": _london_now(),
        "pid": os.getpid(),
        "path": str(Path(path).resolve()) if path is not None else None,
        "split": split,
        "caller": caller,
        "plan_lock_sha256": lock_info["plan_lock_sha256"],
        "model_lock_sha256": lock_info["model_lock_sha256"],
    }
    log_path = base / "TEST_ACCESS_LOG.jsonl"
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return lock_info


def load_metadata_guarded(
    parquet_path: Path | str,
    *,
    include_test_labels: bool = False,
    caller: str = "load_metadata_guarded",
    locks_dir: Path | str | None = None,
    columns: list[str] | None = None,
):
    """Read MIMIC-IV-Ext-SHD metadata parquet while blocking test-split rows unless locks verify."""
    import pandas as pd

    p = Path(parquet_path)
    if include_test_labels:
        authorize_test_access(p, caller=caller, split="test", locks_dir=locks_dir)
        return pd.read_parquet(p, columns=columns)

    need_split = columns is not None and "split" not in columns
    read_cols = list(columns) + ["split"] if need_split else columns
    df = pd.read_parquet(p, columns=read_cols)
    if "split" in df.columns:
        df = df.loc[df["split"] != "test"].copy()
    if need_split and columns is not None:
        df = df[columns]
    return df
