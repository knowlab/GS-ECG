"""Model factory for standalone EchoNext-Mini baselines."""

from __future__ import annotations

from pathlib import Path

import torch.nn as nn

from shd.models.baselines import (
    CNN1DBaseline,
    CRNNBaseline,
    CnnWaveformTabular,
    ECGFounderOnly,
    TabularMLP,
    TransformerBaseline,
)
from shd.models.resnet1d import EchoNextMini

from .constants import LABEL_COLUMNS, TABULAR_COLUMNS


NUM_CLASSES = len(LABEL_COLUMNS)
NUM_TABULAR = len(TABULAR_COLUMNS)


TORCH_BASELINES = {
    "cnn1d",
    "cnn_waveform_tabular",
    "crnn",
    "ecgfounder_frozen",
    "ecgfounder_unfrozen",
    "echonext_mini",
    "tabular_mlp",
    "transformer",
}

CPU_BASELINES = {
    "tabular_lr",
    "tabular_xgboost",
}

ALL_BASELINES = sorted(TORCH_BASELINES | CPU_BASELINES)


def build_model(name: str, *, checkpoint: Path | None = None) -> nn.Module:
    if name == "cnn1d":
        return CNN1DBaseline(num_classes=NUM_CLASSES, dropout=0.5)
    if name == "cnn_waveform_tabular":
        return CnnWaveformTabular(num_classes=NUM_CLASSES, num_tabular=NUM_TABULAR, dropout=0.2)
    if name == "crnn":
        return CRNNBaseline(num_classes=NUM_CLASSES, dropout=0.5)
    if name == "ecgfounder_frozen":
        return ECGFounderOnly(
            num_classes=NUM_CLASSES,
            num_tabular=NUM_TABULAR,
            checkpoint=checkpoint,
            freeze=True,
            dropout=0.3,
            use_tabular_token=False,
        )
    if name == "ecgfounder_unfrozen":
        return ECGFounderOnly(
            num_classes=NUM_CLASSES,
            num_tabular=NUM_TABULAR,
            checkpoint=checkpoint,
            freeze=False,
            dropout=0.3,
            use_tabular_token=False,
        )
    if name == "echonext_mini":
        return EchoNextMini(
            num_classes=NUM_CLASSES,
            num_tabular=NUM_TABULAR,
            filter_size=16,
            dropout=0.5,
            sample_zscore=True,
        )
    if name == "tabular_mlp":
        return TabularMLP(num_tabular=NUM_TABULAR, num_classes=NUM_CLASSES, dropout=0.3)
    if name == "transformer":
        return TransformerBaseline(num_classes=NUM_CLASSES, dropout=0.1)
    raise ValueError(f"Unknown torch baseline: {name}")
