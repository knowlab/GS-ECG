"""Canonical GS-ECG model recipes resolved from repository-relative configs."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import yaml

from shd.constants import LABEL_COLUMNS, NUM_LABELS, NUM_TABULAR_FEATURES
from shd.models import ModelConfig
from shd.models.n16_configurable import ConfiguredN16
from shd.models.specialist_next import build_next_model
from shd.utils.paths import PROJECT_ROOT, get_path

ALL_MODEL_TYPES = (
    "DGRNet",
    "ECGFounder-Frozen",
    "ECGFounder-FT",
    "Net1D-RandomInit",
    "ABL-dil",
    "ABL-norm",
    "ABL-rank",
    "CNN1D",
    "CRNN",
    "Transformer",
    "EchoNext-Mini",
    "TabularMLP",
    "Tabular-LR",
    "Tabular-XGBoost",
)

DGRNET_ABLATION_COLUMNS = {
    "S-nodemo": ("ventricular_rate", "pr_interval", "qrs_duration", "qt_corrected"),
    "S-wave": (),
}

ECGFOUNDER_ABLATION_COLUMNS = {
    "G-nodemo": ("ventricular_rate", "pr_interval", "qrs_duration", "qt_corrected"),
    "G-wave": (),
}

S_SIZE_PRESETS = {
    "DGRNet-tiny": {"width": 48, "fusion_dim": 128},
    "DGRNet-small": {"width": 96, "fusion_dim": 256},
    "DGRNet-xlarge": {"width": 384, "fusion_dim": 768},
}

FT_RATES = (3e-6, 1e-5, 3e-5, 1e-4)
RAND_RATES = (1e-4, 3e-4, 1e-3)
EMA_VALUES = (0.0, 0.995)


def ft_id(rate: float, ema: float) -> str:
    return f"FT_lr{rate:.0e}_ema{'0995' if ema else 'off'}".replace("-0", "-")


def rand_id(rate: float, ema: float) -> str:
    return f"RAND_lr{rate:.0e}_ema{'0995' if ema else 'off'}".replace("-0", "-")


PYTORCH_BASELINE_YAMLS = {
    "CNN1D": "configs/baselines/cnn1d.yaml",
    "CRNN": "configs/baselines/crnn.yaml",
    "Transformer": "configs/baselines/transformer.yaml",
    "EchoNext-Mini": "configs/baselines/echonext_mini_model.yaml",
    "TabularMLP": "configs/baselines/multilayer_perceptron.yaml",
}


def receptive_field_n16(
    dilations: list[int] | tuple[int, ...] = (1, 2, 4, 8),
    *,
    kernel: int = 7,
    stem_kernel: int = 31,
    stride: int = 10,
    input_len: int = 5000,
    pool_tokens: int = 125,
    fs_hz: float = 500.0,
) -> dict[str, Any]:
    """Compute exact theoretical temporal receptive field of ConfiguredDilated in raw samples & seconds."""
    rf_pre_pool = stem_kernel + sum((kernel - 1) * int(d) * stride for d in dilations)
    post_stem_len = (input_len + 2 * (stem_kernel // 2) - stem_kernel) // stride + 1
    pool_span = max(1, post_stem_len // pool_tokens)
    rf_post_pool = rf_pre_pool + (pool_span - 1) * stride
    return {
        "dilations": [int(d) for d in dilations],
        "pre_pool_samples": int(rf_pre_pool),
        "pre_pool_seconds": round(rf_pre_pool / fs_hz, 4),
        "post_pool_samples": int(rf_post_pool),
        "post_pool_seconds": round(rf_post_pool / fs_hz, 4),
    }


def _load_recipe_json(name: str) -> dict[str, Any]:
    name_map = {
        "DGRNET_seed2026": "dgrnet_seed2026",
        "FROZEN_seed2026": "ecgfounder_frozen_seed2026",
        "FT_lr1e-4_ema0995_seed2026": "ecgfounder_ft_seed2026",
    }
    clean = name_map.get(name, name)
    path = get_path("recipes", "mimic_iv_ext_shd") / f"{clean}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _attach_v6_paths(cfg: dict[str, Any], seed: int, condition: str) -> dict[str, Any]:
    m_dir = get_path("checkpoints", "mimic_iv_ext_shd") / "manifests"
    split_dir = get_path("processed", "mimic_iv_ext_shd_splits")
    cfg.setdefault("model", {})["initialization_seed"] = int(seed)
    cfg.setdefault("trainer", {}).update(
        {
            "data_dir": str(split_dir),
            "seed": int(seed),
            "evaluate_test": False,
        }
    )
    cfg["experiment"] = {
        "dataset": "MIMIC-IV-Ext-SHD",
        "training_subset": "expert",
        "manifests_dir": str(m_dir),
        "normalization_stats": str(m_dir / "normalization_stats.json"),
        "label_columns": list(LABEL_COLUMNS),
        "split_seed": 2026,
    }
    cfg["condition"] = condition
    return cfg


def _load_yaml_with_base(rel_path: str) -> dict[str, Any]:
    path = (PROJECT_ROOT / rel_path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base_rel = raw.pop("_base_", None)
    if base_rel:
        base_path = (path.parent / base_rel).resolve()
        base = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}
        merged = copy.deepcopy(base)
        for sec, vals in raw.items():
            if isinstance(vals, dict) and isinstance(merged.get(sec), dict):
                merged[sec].update(vals)
            else:
                merged[sec] = vals
        return merged
    return raw


MODEL_NAME_ALIASES = {
    "DGRNet without dilation": "ABL-dil",
    "DGRNet + within-record z-scoring": "ABL-norm",
    "DGRNet + ranking loss": "ABL-rank",
    "Randomly initialized ECGFounder": "Net1D-RandomInit",
    "EchoNext-Mini Model": "EchoNext-Mini",
    "Logistic regression": "Tabular-LR",
    "XGBoost": "Tabular-XGBoost",
    "Multilayer perceptron": "TabularMLP",
}


def get_v6_recipe(
    model_type: str,
    *,
    seed: int = 2026,
    ecgfounder_lr: float = 1e-4,
    ema_decay: float | None = None,
) -> dict[str, Any]:
    """Return a clean, self-contained GS-ECG recipe dictionary resolved from configs/paths.yaml."""
    model_type = MODEL_NAME_ALIASES.get(model_type, model_type)
    ckpt_path = str(get_path("checkpoints", "ecgfounder_pretrained_weights"))

    if model_type in DGRNET_ABLATION_COLUMNS:
        cfg = get_v6_recipe("DGRNet", seed=seed)
        cfg["condition"] = model_type
        cfg["experiment"]["tabular_columns"] = list(DGRNET_ABLATION_COLUMNS[model_type])
        return cfg

    if model_type in ECGFOUNDER_ABLATION_COLUMNS:
        cfg = get_v6_recipe("ECGFounder-Frozen", seed=seed)
        cfg["condition"] = model_type
        cfg["experiment"]["tabular_columns"] = list(ECGFOUNDER_ABLATION_COLUMNS[model_type])
        return cfg

    if model_type in S_SIZE_PRESETS:
        preset = S_SIZE_PRESETS[model_type]
        cfg = get_v6_recipe("DGRNet", seed=seed)
        cfg["condition"] = model_type
        cfg["n16_options"] = {"width": int(preset["width"])}
        cfg["model"]["fusion_dim"] = int(preset["fusion_dim"])
        cfg["description"] = f"N16 width{preset['width']} fusion_dim{preset['fusion_dim']}, BCE + EMA .995"
        return cfg

    if model_type in {"DGRNet", "ABL-dil", "ABL-norm", "ABL-rank"}:
        cfg = _load_recipe_json("DGRNET_seed2026")
        cfg["model"]["checkpoint"] = None
        cfg["trainer"]["optimizer_type"] = "adamw"
        cfg["trainer"]["lr_scheduler"] = "warmup_cosine_ratio"
        cfg["trainer"].setdefault("num_workers", 2)
        if model_type == "ABL-dil":
            cfg["n16_options"] = {"width": 192, "dilations": [1, 1, 1, 1]}
            cfg["description"] = "DGRNet ablation: all dilations set to 1 (matched params)"
        elif model_type == "ABL-norm":
            cfg["model"]["sample_zscore"] = True
            cfg["description"] = "DGRNet ablation: enable per-sample waveform z-score"
        elif model_type == "ABL-rank":
            cfg["loss_config"] = {"kind": "bce", "ranking_weight": 0.1}
            cfg["description"] = "DGRNet ablation: BCE + 0.1 pairwise ranking loss"
        return _attach_v6_paths(cfg, seed, model_type)

    if model_type == "ECGFounder-Frozen":
        cfg = _load_recipe_json("FROZEN_seed2026")
        cfg["model"]["checkpoint"] = ckpt_path
        cfg["model"]["load_pretrained"] = True
        return _attach_v6_paths(cfg, seed, model_type)

    if model_type in {"ECGFounder-FT", "Net1D-RandomInit"}:
        cfg = _load_recipe_json("FT_lr1e-4_ema0995_seed2026")
        cfg["trainer"]["ecgfounder_lr"] = float(ecgfounder_lr)
        if ema_decay is not None:
            cfg["ema_decay"] = float(ema_decay)
        if model_type == "Net1D-RandomInit":
            cfg["model"]["checkpoint"] = None
            cfg["model"]["load_pretrained"] = False
            cfg["group"] = "B_RAND"
            cfg["description"] = "Random-init Net1D matching FT settings with independent LR/EMA search"
            return _attach_v6_paths(cfg, seed, rand_id(float(ecgfounder_lr), float(cfg["ema_decay"])))
        else:
            cfg["model"]["checkpoint"] = ckpt_path
            cfg["model"]["load_pretrained"] = True
            return _attach_v6_paths(cfg, seed, ft_id(float(ecgfounder_lr), float(cfg["ema_decay"])))

    if model_type in PYTORCH_BASELINE_YAMLS:
        raw = _load_yaml_with_base(PYTORCH_BASELINE_YAMLS[model_type])
        m_cfg = raw["model"]
        t_cfg = raw["trainer"]
        m_cfg["checkpoint"] = None
        m_cfg["num_labels"] = NUM_LABELS
        m_cfg["num_tabular"] = NUM_TABULAR_FEATURES
        m_cfg["initialization_seed"] = int(seed)
        t_cfg["monitor"] = "val_balanced_score"
        t_cfg["min_epochs"] = 5
        t_cfg["patience"] = 4
        t_cfg["lr_scheduler"] = "none"
        t_cfg["optimizer_type"] = "adamw"
        t_cfg["num_workers"] = 2
        cfg = {
            "group": "BASELINE_TORCH",
            "model": m_cfg,
            "trainer": t_cfg,
            "n16_options": {},
            "loss_config": {"kind": "weighted_bce"},
            "ema_decay": 0.0,
            "schedule": "constant",
            "selection_metric": "balanced_score",
            "description": f"Baseline {model_type} (configs/baselines + Methods 4.9 weighted BCE)",
        }
        return _attach_v6_paths(cfg, seed, model_type)

    if model_type == "Tabular-LR":
        cfg = {
            "group": "BASELINE_CPU",
            "model": {"backbone": "tabular_logistic_regression", "num_labels": NUM_LABELS, "num_tabular": NUM_TABULAR_FEATURES},
            "trainer": {
                "batch_size": None,
                "epochs": 1,
                "logistic_c": 1.0,
                "logistic_max_iter": 1000,
                "train_subsample_frac": 1.0,
            },
            "selection_metric": "fixed_hyperparameters",
            "description": "Tabular LogisticRegression baseline (C=1.0, max_iter=1000, class_weight=balanced)",
        }
        return _attach_v6_paths(cfg, seed, model_type)

    if model_type == "Tabular-XGBoost":
        cfg = {
            "group": "BASELINE_CPU",
            "model": {"backbone": "tabular_xgboost", "num_labels": NUM_LABELS, "num_tabular": NUM_TABULAR_FEATURES},
            "trainer": {
                "batch_size": None,
                "epochs": 1,
                "xgboost_n_estimators": 700,
                "xgboost_max_depth": 3,
                "xgboost_learning_rate": 0.02,
                "xgboost_subsample": 0.9,
                "xgboost_colsample_bytree": 0.7,
                "weight_decay": 1e-3,
                "xgboost_n_jobs": 16,
                "train_subsample_frac": 1.0,
            },
            "selection_metric": "fixed_hyperparameters",
            "description": "Tabular XGBoost baseline (700 trees, depth 3, lr 0.02)",
        }
        return _attach_v6_paths(cfg, seed, model_type)

    raise ValueError(f"Unknown model_type: {model_type!r}")


def build_v6_model(cfg: dict[str, Any]):
    """Instantiate model using GS-ECG adapter rules (including ConfiguredN16 swap when n16_options is set)."""
    model = build_next_model(ModelConfig.from_dict(cfg["model"]))
    n16_opts = cfg.get("n16_options") or {}
    if n16_opts:
        model.local_branch = model._initialize(
            "local_branch",
            lambda: ConfiguredN16(dropout=cfg["model"]["resnet_dropout"], **n16_opts),
        )
    return model


# Canonical manuscript-aligned aliases
get_protocol_recipe = get_v6_recipe
build_protocol_model = build_v6_model
