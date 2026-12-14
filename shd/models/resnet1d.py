"""ResNet1D backbone definitions.

Provides two variants:
  - ResNet1DBackbone   : waveform-only feature extractor returning sequence tokens
                         and a pooled vector (used in ECGFounder+ResNet fusion).
  - EchoNextMini       : full classification model that concatenates tabular
                         features to the pooled waveform embedding before the
                         linear output head (used for baseline experiments).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


def drop_path(x, drop_prob: float = 0., training: bool = False, scale_by_keep: bool = True):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0., scale_by_keep: bool = True):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)


class SEBlock1d(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(channels // reduction, 8), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // reduction, 8), channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)


class BasicBlock1d(nn.Module):
    expansion = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        dropout: float = 0.5,
        kernel_size: int = 7,
        padding: int = 3,
        bias: bool = False,
        use_se: bool = True,
        drop_path_prob: float = 0.1,
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(inplanes, planes, kernel_size, stride=stride, padding=padding, bias=bias)
        self.bn1 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=dropout)
        self.conv2 = nn.Conv1d(planes, planes, kernel_size, stride=1, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(planes)
        self.downsample = downsample
        
        # New tricks
        self.use_se = use_se
        if use_se:
            self.se = SEBlock1d(planes)
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        
        # Apply Squeeze-and-Excitation
        if self.use_se:
            out = self.se(out)
        
        if self.downsample is not None:
            residual = self.downsample(x)
            
        # Apply DropPath
        out = self.drop_path(out)
        return self.relu(out + residual)


def _make_layer(
    block: type[BasicBlock1d],
    inplanes: int,
    planes: int,
    num_blocks: int,
    stride: int = 1,
    dropout: float = 0.5,
    use_se: bool = True,
    drop_path_prob: float = 0.1,
) -> tuple[nn.Sequential, int]:
    downsample = None
    if stride != 1 or inplanes != planes * block.expansion:
        downsample = nn.Sequential(
            nn.Conv1d(inplanes, planes * block.expansion, 1, stride=stride, bias=False),
            nn.BatchNorm1d(planes * block.expansion),
        )
    layers = [block(inplanes, planes, stride, downsample, dropout=dropout, use_se=use_se, drop_path_prob=drop_path_prob)]
    inplanes = planes * block.expansion
    for _ in range(1, num_blocks):
        layers.append(block(inplanes, planes, dropout=dropout, use_se=use_se, drop_path_prob=drop_path_prob))
    return nn.Sequential(*layers), inplanes


class ResNet1DBackbone(nn.Module):
    """Waveform-only ResNet1D feature extractor.

    Input:  (batch, 1, 5000, 12)  — MIMIC-SHD waveform format
    Output: sequence tokens (batch, T, C) and pooled vector (batch, 2*C)
    """

    def __init__(
        self,
        filter_size: int = 16,
        input_channels: int = 12,
        dropout: float = 0.3,
        use_se: bool = True,
        drop_path_prob: float = 0.1,
    ):
        super().__init__()
        fs = filter_size
        self.inplanes = fs
        self.conv1 = nn.Conv1d(input_channels, fs, kernel_size=15, stride=2, padding=7, bias=False)
        self.bn1 = nn.BatchNorm1d(fs)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        self.dropout = nn.Dropout(dropout)
        self.dropout_value = dropout

        self.layer1, ip = _make_layer(BasicBlock1d, fs,     fs,     3, dropout=dropout, use_se=use_se, drop_path_prob=drop_path_prob)
        self.layer2, ip = _make_layer(BasicBlock1d, ip,  2*fs,     4, stride=2, dropout=dropout, use_se=use_se, drop_path_prob=drop_path_prob)
        self.layer3, ip = _make_layer(BasicBlock1d, ip,  4*fs,     6, stride=2, dropout=dropout, use_se=use_se, drop_path_prob=drop_path_prob)
        self.layer4, ip = _make_layer(BasicBlock1d, ip,  8*fs,     3, stride=2, dropout=dropout, use_se=use_se, drop_path_prob=drop_path_prob)

        self.adaptiveavgpool = nn.AdaptiveAvgPool1d(1)
        self.adaptivemaxpool = nn.AdaptiveMaxPool1d(1)
        self.sequence_dim = 8 * fs
        self.pooled_dim = self.sequence_dim * 2

    def forward_features(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # waveform: (batch, 1, samples, leads)
        x = waveform.squeeze(1).transpose(1, 2).contiguous()  # -> (batch, leads, samples)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        avg = self.adaptiveavgpool(x)
        maxv = self.adaptivemaxpool(x)
        pooled = self.dropout(torch.cat((avg, maxv), dim=1)).flatten(1)
        tokens = x.transpose(1, 2).contiguous()  # (batch, T, C)
        return tokens, pooled


class EchoNextMini(nn.Module):
    """EchoNext-Mini: ResNet1D + tabular concatenation for multi-label SHD prediction.

    Input:  (waveform, tabular)
               waveform: (batch, 1, 5000, 12)
               tabular:  (batch, num_tabular)
    Output: logits (batch, num_classes)
    """

    def __init__(
        self,
        num_classes: int,
        num_tabular: int = 6,
        filter_size: int = 16,
        dropout: float = 0.5,
        sample_zscore: bool = True,
        use_se: bool = True,
        drop_path_prob: float = 0.1,
    ):
        super().__init__()
        self.sample_zscore = sample_zscore
        self.backbone = ResNet1DBackbone(
            filter_size=filter_size, 
            dropout=dropout,
            use_se=use_se,
            drop_path_prob=drop_path_prob,
        )
        self.output = nn.Linear(self.backbone.pooled_dim + num_tabular, num_classes)

    def forward(self, x_and_tabular: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        waveform, tabular = x_and_tabular
        if self.sample_zscore:
            # waveform is (batch, 1, 5000, 12)
            x = waveform.squeeze(1).transpose(1, 2).contiguous() # (batch, 12, 5000)
            mu = x.mean(dim=(1, 2), keepdim=True)
            sigma = x.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
            x = (x - mu) / sigma
            waveform = x.transpose(1, 2).unsqueeze(1).contiguous()
            
        _, pooled = self.backbone.forward_features(waveform)
        return self.output(torch.cat([pooled, tabular], dim=1))
