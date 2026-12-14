"""Load canonical repository-relative paths for GS-ECG from configs/paths.yaml."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATHS_CONFIG = PROJECT_ROOT / "configs" / "paths.yaml"

# Internal key aliases kept only as a fallback resolver for historical callers.
_KEY_ALIASES: dict[tuple[str, str], tuple[str, str]] = {
    ("processed", "mimic_tables"): ("processed", "mimic_iv_ext_shd_tables"),
    ("processed", "mimic_splits"): ("processed", "mimic_iv_ext_shd_splits"),
    ("processed", "mimic_manifests"): ("processed", "mimic_iv_ext_shd_manifests"),
    ("checkpoints", "ecgfounder_checkpoint"): ("checkpoints", "ecgfounder_pretrained_weights"),
    ("checkpoints", "ecgfounder_checkpoint_sha256"): ("checkpoints", "ecgfounder_pretrained_sha256"),
    ("checkpoints", "mimic_runs"): ("checkpoints", "mimic_iv_ext_shd"),
    ("checkpoints", "echonext_runs"): ("checkpoints", "echonext_mini"),
    ("checkpoints", "echonext_official_reference"): ("checkpoints", "echonext_mini_released"),
    ("checkpoints", "locks"): ("checkpoints", "governance_locks"),
    ("manifests", "echonext_waveform_norm_params"): ("manifests", "echonext_mini_waveform_norm_params"),
    ("manifests", "normalization_stats"): ("manifests", "mimic_iv_ext_shd_standardization_stats"),
    ("external", "ecgfounder_checkpoint"): ("checkpoints", "ecgfounder_pretrained_weights"),
    ("external", "ecgfounder_checkpoint_sha256"): ("checkpoints", "ecgfounder_pretrained_sha256"),
    ("external", "echonext_trained_runs"): ("checkpoints", "echonext_mini"),
    ("external", "echonext_mini_data"): ("processed", "echonext_mini"),
    ("external", "echonext_official_reference"): ("checkpoints", "echonext_mini_released"),
    ("external", "echonext_waveform_norm_params"): ("manifests", "echonext_mini_waveform_norm_params"),
    ("external", "echonext_author_dir"): ("checkpoints", "echonext_author_optional"),
    ("v6", "split_outputs"): ("processed", "mimic_iv_ext_shd_splits"),
    ("v6", "outputs"): ("processed", "mimic_iv_ext_shd_tables"),
    ("v6", "manifests"): ("processed", "mimic_iv_ext_shd_manifests"),
    ("v6", "runs"): ("checkpoints", "mimic_iv_ext_shd"),
    ("v6", "locks"): ("checkpoints", "governance_locks"),
    ("v6", "reports"): ("results", "root"),
    ("v6", "v5_recipes_copy"): ("recipes", "dir"),
}


@lru_cache(maxsize=4)
def load_paths(config_path: Path | str | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path is not None else DEFAULT_PATHS_CONFIG
    with Path(path).open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}")
    return data


def get_value(section: str, key: str | None = None, *, config_path: Path | str | None = None) -> Any:
    data = load_paths(config_path)
    if key is None:
        return data[section]
    if section in data and isinstance(data[section], dict) and key in data[section]:
        return data[section][key]
    alias = _KEY_ALIASES.get((section, key))
    if alias is not None:
        return data[alias[0]][alias[1]]
    return data[section][key]


def get_path(section: str, key: str | None = None, *, config_path: Path | str | None = None) -> Path:
    val = get_value(section, key, config_path=config_path)
    p = Path(val)
    return p if p.is_absolute() else (PROJECT_ROOT / p)
