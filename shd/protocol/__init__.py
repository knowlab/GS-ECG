"""Unified GS-ECG training, dataset, recipe, and statistical evaluation primitives."""
from __future__ import annotations

from shd.protocol.dataset import (
    MimicExtShdDataset,
    MimicTabularOnlyDataset,
    V6MimicDataset,
    V6TabularOnlyDataset,
    make_split_loader,
    make_v6_loader,
    metrics_summary,
    metrics_v6,
    predictor_objective,
    v6_objective,
)
from shd.protocol.recipes import (
    ALL_MODEL_TYPES,
    build_protocol_model,
    build_v6_model,
    get_protocol_recipe,
    get_v6_recipe,
    receptive_field_n16,
)

__all__ = [
    "ALL_MODEL_TYPES",
    "MimicExtShdDataset",
    "MimicTabularOnlyDataset",
    "V6MimicDataset",
    "V6TabularOnlyDataset",
    "build_protocol_model",
    "build_v6_model",
    "get_protocol_recipe",
    "get_v6_recipe",
    "make_split_loader",
    "make_v6_loader",
    "metrics_summary",
    "metrics_v6",
    "predictor_objective",
    "receptive_field_n16",
    "v6_objective",
]
