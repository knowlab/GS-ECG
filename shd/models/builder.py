"""Central model factory."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn

from shd.constants import NUM_LABELS, NUM_TABULAR_FEATURES


@dataclass
class ModelConfig:
    # Backbone
    backbone: Literal[
        "gl-ecg",
        "ecgfounder_only",
        "echonext_mini",
        "tabular_mlp",
        "cnn1d",
        "cnn2d",
        "crnn",
        "transformer",
        "cnn_waveform_tabular",
    ] = "gl-ecg"
    checkpoint: Path | None = None
    load_pretrained: bool = True
    freeze_backbone: bool = False
    freeze_resnet: bool = False
    sample_zscore: bool = True
    branch_mode: Literal["generalist", "specialist", "dual"] = "dual"
    initialization_seed: int | None = None

    # ResNet branch
    resnet_filter_size: int = 16
    resnet_dropout: float = 0.3
    local_backbone: Literal["resnet1d", "convnext1d", "tcn1d", "mamba1d", "transformer1d", "moderntcn_ecg", "msconv", "medformer_ecg"] = "resnet1d"
    local_backbone_options: dict[str, Any] = field(default_factory=dict)

    # Fusion (gl-ecg only)
    fusion_dim: int = 512
    fusion_mode: Literal["gated_sum", "concat_project", "cross_attn"] = "gated_sum"
    use_tabular_token: bool = True
    use_global_token: bool = True
    branch_heads: bool = False
    prediction_fusion: str = "feature"
    fusion_weight: float = 0.5
    gate_init_weight: float | None = None
    gate_temperature: float = 1.0

    # Classifier head
    classifier: Literal["linear"] = "linear"
    classifier_type: str = "linear"

    # V2 extensions
    downsample_mode: str = "avg_pool"
    gate_mode: str = "gated_sum"
    use_full_res_fusion: bool = False
    label_query_layers: int = 1
    use_pos_encoding: bool = False
    dropout: float = 0.1
    post_fusion_transformer_layers: int = 0
    post_fusion_nheads: int = 8
    mamba_d_model: int = 512
    mamba_n_layers: int = 4
    mamba_d_state: int = 16
    mamba_d_conv: int = 4
    mamba_expand: int = 2

    # Labels / tabular (rarely changed)
    num_labels: int = NUM_LABELS
    num_tabular: int = NUM_TABULAR_FEATURES

    # Tricks
    use_se: bool = True
    drop_path_prob: float = 0.1
    msd_num: int = 5
    ecg_branch_dropout: float = 0.0
    local_branch_dropout: float = 0.0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in d.items() if k in valid}
        if "checkpoint" in filtered and filtered["checkpoint"] is not None:
            filtered["checkpoint"] = Path(filtered["checkpoint"])
        return cls(**filtered)


def build_model(cfg: ModelConfig) -> nn.Module:
    """Instantiate the model described by ``cfg``."""

    if cfg.backbone == "echonext_mini":
        from shd.models.resnet1d import EchoNextMini
        return EchoNextMini(
            num_classes=cfg.num_labels,
            num_tabular=cfg.num_tabular,
            filter_size=cfg.resnet_filter_size,
            dropout=cfg.resnet_dropout,
            sample_zscore=cfg.sample_zscore,
            use_se=cfg.use_se,
            drop_path_prob=cfg.drop_path_prob,
        )


    if cfg.backbone == "mamba_mini":
        from shd.models.local_backbones import MambaMini
        return MambaMini(
            num_classes=cfg.num_labels,
            num_tabular=cfg.num_tabular,
            d_model=cfg.mamba_d_model,
            n_layers=cfg.mamba_n_layers,
            dropout=cfg.dropout,
            sample_zscore=cfg.sample_zscore,
            d_state=cfg.mamba_d_state,
            d_conv=cfg.mamba_d_conv,
            expand=cfg.mamba_expand,
        )

    if cfg.backbone == "tabular_mlp":

        from shd.models.baselines import TabularMLP
        return TabularMLP(num_tabular=cfg.num_tabular, num_classes=cfg.num_labels, dropout=cfg.resnet_dropout)

    if cfg.backbone == "cnn1d":
        from shd.models.baselines import CNN1DBaseline
        return CNN1DBaseline(num_classes=cfg.num_labels, dropout=cfg.resnet_dropout)

    if cfg.backbone == "cnn2d":
        from shd.models.baselines import CNN2DBaseline
        return CNN2DBaseline(num_classes=cfg.num_labels, dropout=cfg.resnet_dropout)

    if cfg.backbone == "crnn":
        from shd.models.baselines import CRNNBaseline
        return CRNNBaseline(num_classes=cfg.num_labels, dropout=cfg.resnet_dropout)

    if cfg.backbone == "transformer":
        from shd.models.baselines import TransformerBaseline
        return TransformerBaseline(num_classes=cfg.num_labels, dropout=cfg.resnet_dropout)

    if cfg.backbone == "cnn_waveform_tabular":
        from shd.models.baselines import CnnWaveformTabular
        return CnnWaveformTabular(num_classes=cfg.num_labels, num_tabular=cfg.num_tabular, dropout=cfg.resnet_dropout)

    if cfg.backbone == "ecgfounder_only":
        from shd.models.baselines import ECGFounderOnly
        return ECGFounderOnly(
            num_classes=cfg.num_labels,
            num_tabular=cfg.num_tabular,
            checkpoint=cfg.checkpoint,
            freeze=cfg.freeze_backbone,
            dropout=cfg.dropout,
            use_tabular_token=cfg.use_tabular_token,
        )

    if cfg.backbone == "gl-ecg":
        from shd.models.fusion import ECGFounderDualFusion
        return ECGFounderDualFusion(
            num_labels=cfg.num_labels,
            branch_mode=cfg.branch_mode,
            initialization_seed=cfg.initialization_seed,
            local_backbone=cfg.local_backbone,
            local_backbone_options=cfg.local_backbone_options,
            checkpoint=cfg.checkpoint,
            load_pretrained=cfg.load_pretrained,
            freeze_backbone=cfg.freeze_backbone,
            freeze_resnet=cfg.freeze_resnet,
            sample_zscore=cfg.sample_zscore,
            num_tabular=cfg.num_tabular,
            dropout=cfg.dropout,
            resnet_filter_size=cfg.resnet_filter_size,
            resnet_dropout=cfg.resnet_dropout,
            fusion_dim=cfg.fusion_dim,
            fusion_mode=cfg.fusion_mode,
            use_tabular_token=cfg.use_tabular_token,
            use_global_token=cfg.use_global_token,
            branch_heads=cfg.branch_heads,
            prediction_fusion=cfg.prediction_fusion,
            fusion_weight=cfg.fusion_weight,
            gate_init_weight=cfg.gate_init_weight,
            gate_temperature=cfg.gate_temperature,
            post_fusion_transformer_layers=cfg.post_fusion_transformer_layers,
            post_fusion_nheads=cfg.post_fusion_nheads,
            classifier_type=cfg.classifier_type,
            use_se=cfg.use_se,
            drop_path_prob=cfg.drop_path_prob,
            msd_num=cfg.msd_num,
            ecg_branch_dropout=cfg.ecg_branch_dropout,
            local_branch_dropout=cfg.local_branch_dropout,
            # V2 features
            downsample_mode=cfg.downsample_mode,
            gate_mode=cfg.gate_mode,
            use_full_res_fusion=cfg.use_full_res_fusion,
            label_query_layers=cfg.label_query_layers,
            use_pos_encoding=cfg.use_pos_encoding,
            nheads=cfg.post_fusion_nheads,
        )

    raise ValueError(f"Unknown backbone: {cfg.backbone!r}")
