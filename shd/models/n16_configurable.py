"""Explicit N16 configuration variants for the bounded EchoNext search.

The original N16 and its archived experiment sources are left unchanged.
Every variant returns the original 128-dimensional sequence / 256 pooled API.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from shd.models.specialist_backbones import lead_waveform


class ConfiguredDilated(nn.Module):
    def __init__(self, dropout=.3, width=128, dilations=(1, 2, 4, 8),
                 kernel=7, stride=10, stem_kernel=31, multiscale=False):
        super().__init__()
        assert width % 8 == 0 and kernel % 2 == 1 and stem_kernel % 2 == 1
        self.multiscale = multiscale
        if multiscale:
            widths = (width // 4, width // 4, width // 2)
            self.stems = nn.ModuleList(nn.Conv1d(12, w, k, stride=stride, padding=k//2)
                                      for w, k in zip(widths, (15, 31, 63)))
        else:
            self.stem = nn.Conv1d(12, width, stem_kernel, stride=stride, padding=stem_kernel//2)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.Conv1d(width, width*2, kernel, padding=(kernel//2)*d, dilation=d, groups=width),
            nn.GLU(dim=1), nn.Conv1d(width, width, 1), nn.Dropout(dropout)
        ) for d in dilations)
        self.norms = nn.ModuleList(nn.GroupNorm(8, width) for _ in dilations)
        self.output_projection = nn.Identity() if width == 128 else nn.Conv1d(width, 128, 1)

    def forward(self, raw):
        x = torch.cat([m(raw) for m in self.stems], 1) if self.multiscale else self.stem(raw)
        for block, norm in zip(self.blocks, self.norms):
            x = x + block(F.gelu(norm(x)))
        return F.adaptive_avg_pool1d(self.output_projection(x), 125).transpose(1, 2)


class ConfiguredN16(nn.Module):
    sequence_dim, pooled_dim = 128, 256

    def __init__(self, dropout=.3, pooling="mean_max", center=False, **kwargs):
        super().__init__()
        assert pooling in ("mean_max", "mean_std", "attention")
        self.pooling, self.center = pooling, center
        self.dilated = ConfiguredDilated(dropout=dropout, **kwargs)
        if pooling == "attention":
            self.time_scores = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))

    def forward_features(self, waveform):
        raw = lead_waveform(waveform)
        assert raw.shape[1:] == (12, 5000)
        if self.center:
            raw = raw - raw.mean(-1, keepdim=True)
        tokens = self.dilated(raw)
        first, second = tokens.mean(1), tokens.amax(1)
        if self.pooling == "mean_std":
            second = tokens.std(1, unbiased=False)
        elif self.pooling == "attention":
            first = (self.time_scores(tokens).softmax(1) * tokens).sum(1)
        return tokens, torch.cat((first, second), -1)
