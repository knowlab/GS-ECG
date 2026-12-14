"""Baseline models for MIMIC-SHD experiments.

All models share the same forward signature as the main models:
    forward(x_and_tabular: tuple[Tensor, Tensor]) -> Tensor
        waveform : (batch, 1, 5000, 12)
        tabular  : (batch, num_tabular)
    returns logits : (batch, num_classes)

Models
------
Tabular-only
  TabularMLP            : MLP on 6 ECG/demographic features

Waveform-only
  CNN1DBaseline         : 6-layer 1D CNN  (IntroECG)
  CNN2DBaseline         : 8-block 2D CNN  (IntroECG)
  CRNNBaseline          : Conv2d + GRU    (IntroECG)
  TransformerBaseline   : Patch-based ViT-style Transformer

Waveform + Tabular
  CnnWaveformTabular    : 4-layer 1D CNN + tabular concat  (MIMIC-SHD baseline)
"""

from __future__ import annotations

from functools import reduce
from operator import __add__

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Tabular-only
# ---------------------------------------------------------------------------

class TabularMLP(nn.Module):
    """MLP on tabular features only.

    Input  : (batch, 1, 5000, 12) waveform [ignored], (batch, num_tabular)
    Output : (batch, num_classes)
    """

    def __init__(
        self,
        num_tabular: int = 6,
        hidden_dims: tuple[int, ...] = (128, 128, 64),
        num_classes: int = 11,
        dropout: float = 0.3,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = num_tabular
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x_and_tabular: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        _, tabular = x_and_tabular
        return self.net(tabular)


# ---------------------------------------------------------------------------
# Waveform-only — CNN1D
# ---------------------------------------------------------------------------

class CNN1DBaseline(nn.Module):
    """6-layer 1D CNN waveform-only baseline.

    Adapted from IntroECG/4-Models/1D_CNN-pytorch Net class.
    Input  : (batch, 1, 5000, 12)  — tabular ignored
    Output : (batch, num_classes)
    """

    def __init__(self, num_classes: int = 11, dropout: float = 0.5):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(12, 20, kernel_size=15),
            nn.BatchNorm1d(20), nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(20, 40, kernel_size=15),
            nn.BatchNorm1d(40), nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(40, 50, kernel_size=15),
            nn.BatchNorm1d(50), nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=1),
        )
        self.conv4 = nn.Sequential(
            nn.Conv1d(50, 75, kernel_size=15),
            nn.BatchNorm1d(75), nn.ReLU(inplace=True),
        )
        self.conv5 = nn.Sequential(
            nn.Conv1d(75, 90, kernel_size=15),
            nn.BatchNorm1d(90), nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=1),
        )
        self.conv6 = nn.Sequential(
            nn.Conv1d(90, 110, kernel_size=15),
            nn.BatchNorm1d(110), nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=1),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(110, 70), nn.Dropout(dropout),
            nn.Linear(70, 35), nn.Linear(35, num_classes),
        )

    def forward(self, x_and_tabular: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        waveform, _ = x_and_tabular
        x = waveform.squeeze(1).transpose(1, 2).contiguous()  # (batch, 12, 5000)
        x = self.conv1(x); x = self.conv2(x); x = self.conv3(x)
        x = self.conv4(x); x = self.conv5(x); x = self.conv6(x)
        return self.head(x)


# ---------------------------------------------------------------------------
# Waveform-only — CNN2D
# ---------------------------------------------------------------------------

class CNN2DBaseline(nn.Module):
    """8-block 2D CNN waveform-only baseline.

    Adapted from IntroECG/4-Models/2D_CNN-pytorch Net class.
    AdaptiveAvgPool2d replaces the hard-coded FC input size.
    Input  : (batch, 1, 5000, 12)  — tabular ignored
    Output : (batch, num_classes)
    """

    def __init__(self, num_classes: int = 11, base_conv: int = 64, dropout: float = 0.5):
        super().__init__()
        c = base_conv
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, c, kernel_size=(12, 3), stride=1),
            nn.ReLU(inplace=True), nn.BatchNorm2d(c),
            nn.Conv2d(c, c, kernel_size=(1, 1)),
            nn.ReLU(inplace=True), nn.BatchNorm2d(c),
            nn.MaxPool2d(kernel_size=(3, 1), stride=(3, 1)),
        )

        def _block(pool: bool) -> nn.Sequential:
            layers: list[nn.Module] = [
                nn.Conv2d(c, c, (1, 1)), nn.ReLU(inplace=True), nn.BatchNorm2d(c),
                nn.Conv2d(c, c, (1, 1)), nn.ReLU(inplace=True), nn.BatchNorm2d(c),
            ]
            if pool:
                layers.append(nn.MaxPool2d(kernel_size=(3, 1), stride=(3, 1)))
            return nn.Sequential(*layers)

        self.conv2 = _block(False); self.conv3 = _block(True)
        self.conv4 = _block(False); self.conv5 = _block(True)
        self.conv6 = _block(False); self.conv7 = _block(True)
        self.conv8 = _block(False)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(c, 256), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x_and_tabular: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        waveform, _ = x_and_tabular
        out = waveform  # (batch, 1, 5000, 12) used directly as 2D input
        for block in (self.conv1, self.conv2, self.conv3, self.conv4,
                      self.conv5, self.conv6, self.conv7, self.conv8):
            out = block(out)
        return self.head(out)


# ---------------------------------------------------------------------------
# Waveform-only — CRNN
# ---------------------------------------------------------------------------

class CRNNBaseline(nn.Module):
    """Convolutional Recurrent Neural Network waveform-only baseline.

    Adapted from IntroECG/4-Models/CRNN-pytorch CRNN class.
    Input  : (batch, 1, 5000, 12)  — tabular ignored
    Output : (batch, num_classes)
    """

    def __init__(
        self,
        num_classes: int = 11,
        hidC: int = 256,
        hidR: int = 256,
        layerR: int = 1,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.hidR = hidR
        self.layerR = layerR
        self.conv = nn.Sequential(
            nn.Conv2d(1, hidC, kernel_size=(5, 12)),  # (5, m) — consumes all 12 leads
            nn.BatchNorm2d(hidC), nn.ReLU(inplace=True), nn.Dropout(dropout),
        )
        self.gru = nn.GRU(hidC, hidR, num_layers=layerR, bidirectional=False, batch_first=False)
        self.head = nn.Sequential(
            nn.Linear(hidR * layerR, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(128, 32), nn.ReLU(inplace=True), nn.BatchNorm1d(32),
            nn.Linear(32, num_classes),
        )

    def forward(self, x_and_tabular: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        waveform, _ = x_and_tabular
        batch_size = waveform.size(0)
        c = self.conv(waveform).squeeze(3)            # (batch, hidC, T-Ck+1)
        r = c.permute(2, 0, 1).contiguous()           # (T-Ck+1, batch, hidC)
        _, r = self.gru(r)                             # (layerR, batch, hidR)
        return self.head(r.view(batch_size, -1))


# ---------------------------------------------------------------------------
# Waveform + Tabular — CNN Waveform+Tabular
# ---------------------------------------------------------------------------

class CnnWaveformTabular(nn.Module):
    """4-layer 1D CNN with optional tabular feature concatenation.

    Architecture from the MIMIC-SHD baseline (train_mimic_shd_baselines.py).
    channels=[32, 64, 128, 128], strides=[2,2,2,2], kernels=[15,9,7,5].
    Input  : (batch, 1, 5000, 12) waveform, (batch, num_tabular)
    Output : (batch, num_classes)
    """

    def __init__(
        self,
        num_classes: int = 11,
        num_tabular: int = 6,
        dropout: float = 0.3,
    ):
        super().__init__()
        channels = [32, 64, 128, 128]
        strides  = [2,  2,  2,   2]
        kernels  = [15, 9,  7,   5]
        layers: list[nn.Module] = []
        in_ch = 12
        for out_ch, stride, kernel in zip(channels, strides, kernels):
            layers += [
                nn.Conv1d(in_ch, out_ch, kernel_size=kernel, stride=stride, padding=kernel // 2, bias=False),
                nn.BatchNorm1d(out_ch), nn.ReLU(inplace=True), nn.Dropout(dropout),
            ]
            in_ch = out_ch
        self.features = nn.Sequential(*layers)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(channels[-1] * 2 + num_tabular, num_classes)

    def forward(self, x_and_tabular: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        waveform, tabular = x_and_tabular
        x = waveform.squeeze(1).transpose(1, 2).contiguous()  # (batch, 12, 5000)
        x = self.features(x)
        x = torch.cat([self.avg_pool(x), self.max_pool(x)], dim=1)
        x = self.dropout(x).flatten(1)
        return self.output(torch.cat([x, tabular], dim=1))


# ---------------------------------------------------------------------------
# Waveform-only — Transformer
# ---------------------------------------------------------------------------

class TransformerBaseline(nn.Module):
    """Patch-based 1D Transformer for ECG classification.

    Splits the 5000-sample waveform into non-overlapping patches of size 50
    (100 patches) via a strided Conv1d, prepends a CLS token, adds learned
    positional embeddings, then applies a standard Transformer encoder.
    Input  : (batch, 1, 5000, 12)  — tabular ignored
    Output : (batch, num_classes)
    ~621K parameters with default settings.
    """

    def __init__(
        self,
        num_classes: int = 11,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        patch_size: int = 50,
    ):
        super().__init__()
        num_patches = 5000 // patch_size  # 100
        self.patch_embed = nn.Conv1d(12, d_model, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x_and_tabular: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        waveform, _ = x_and_tabular
        b = waveform.shape[0]
        x = waveform.squeeze(1).permute(0, 2, 1).contiguous()  # (b, 12, 5000)
        x = self.patch_embed(x).permute(0, 2, 1)               # (b, 100, d_model)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1)                          # (b, 101, d_model)
        if x.shape[1] <= self.pos_embed.shape[1]:
            pos_embed = self.pos_embed[:, : x.shape[1], :]
        else:
            cls_pos = self.pos_embed[:, :1, :]
            patch_pos = self.pos_embed[:, 1:, :].transpose(1, 2)
            patch_pos = F.interpolate(patch_pos, size=x.shape[1] - 1, mode="linear", align_corners=False)
            pos_embed = torch.cat([cls_pos, patch_pos.transpose(1, 2)], dim=1)
        x = x + pos_embed
        x = self.transformer(x)
        return self.head(self.norm(x[:, 0]))

# ---------------------------------------------------------------------------
# Waveform + Tabular — ECGFounder Only (No Local Branch)
# ---------------------------------------------------------------------------

from shd.models.ecgfounder import ECGFounderBackbone
from pathlib import Path

class ECGFounderOnly(nn.Module):
    """ECGFounder backbone only (no local branch) + tabular concatenation.
    Input  : (batch, 1, 5000, 12) waveform, (batch, num_tabular)
    Output : (batch, num_classes)
    """

    def __init__(
        self,
        num_classes: int = 11,
        num_tabular: int = 6,
        checkpoint: Path | None = None,
        freeze: bool = False,
        dropout: float = 0.3,
        use_tabular_token: bool = True,
    ):
        super().__init__()
        self.use_tabular_token = use_tabular_token
        self.ecgfounder = ECGFounderBackbone(checkpoint=checkpoint, freeze=freeze)
        
        in_dim = self.ecgfounder.feature_dim
        if use_tabular_token:
            in_dim += num_tabular
            
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, num_classes)
        )

    def forward(self, x_and_tabular: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        waveform, tabular = x_and_tabular
        x = waveform.squeeze(1).transpose(1, 2).contiguous()
        
        tokens = self.ecgfounder(x)
        pooled = tokens.mean(dim=1)
        
        if self.use_tabular_token:
            pooled = torch.cat([pooled, tabular], dim=1)
            
        return self.head(pooled)
