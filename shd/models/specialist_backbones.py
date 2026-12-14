"""Randomly initialized ModernTCN ECG adaptation and multiscale-stem variant.

Block algebra adapted from luodhhh/ModernTCN (ICLR 2024), commit
56a9a2c018385cd5acef015378cae7f084d1b11c, MIT; see third_party/.
Changes: centered stem padding, shared 128-dimensional output interface,
optional multiscale stem, no RevIN, forecasting decoder or flattened classifier.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def lead_waveform(waveform: torch.Tensor, leads: int = 12) -> torch.Tensor:
    if waveform.ndim != 4 or waveform.shape[1] != 1 or waveform.shape[-1] != leads:
        raise ValueError(f"Expected [B,1,T,{leads}], received {tuple(waveform.shape)}")
    return waveform[:, 0].transpose(1, 2).contiguous()


class LargeKernelConv(nn.Module):
    """Train-time sum of large/small depthwise Conv+BN branches."""

    def __init__(self, channels: int, kernel: int, small: int = 3):
        super().__init__()
        if kernel < small or kernel % 2 != 1 or small % 2 != 1:
            raise ValueError("Odd kernels with large >= small are required")
        self.large = nn.Sequential(nn.Conv1d(channels, channels, kernel, padding=kernel // 2,
                                            groups=channels, bias=False), nn.BatchNorm1d(channels))
        self.small = nn.Sequential(nn.Conv1d(channels, channels, small, padding=small // 2,
                                            groups=channels, bias=False), nn.BatchNorm1d(channels))

    def forward(self, x):
        return self.large(x) + self.small(x)


class ModernTemporalBlock(nn.Module):
    """Temporal depthwise convolution, within-lead FFN, then across-lead FFN."""

    def __init__(self, leads, width, kernel, expansion=4, dropout=0.3):
        super().__init__()
        channels, hidden = leads * width, leads * width * expansion
        self.temporal = LargeKernelConv(channels, kernel)
        self.norm = nn.BatchNorm1d(width)
        self.feature_ffn = nn.Sequential(
            nn.Conv1d(channels, hidden, 1, groups=leads), nn.Dropout(dropout), nn.GELU(),
            nn.Conv1d(hidden, channels, 1, groups=leads), nn.Dropout(dropout),
        )
        self.lead_ffn = nn.Sequential(
            nn.Conv1d(channels, hidden, 1, groups=width), nn.Dropout(dropout), nn.GELU(),
            nn.Conv1d(hidden, channels, 1, groups=width), nn.Dropout(dropout),
        )

    def forward(self, x):
        b, m, d, n = x.shape
        residual = x
        x = self.temporal(x.reshape(b, m * d, n)).reshape(b * m, d, n)
        x = self.norm(x).reshape(b, m * d, n)
        x = self.feature_ffn(x).reshape(b, m, d, n)
        x = self.lead_ffn(x.permute(0, 2, 1, 3).reshape(b, d * m, n))
        return residual + x.reshape(b, d, m, n).permute(0, 2, 1, 3)


class ModernTCNECGBackbone(nn.Module):
    sequence_dim = 128
    pooled_dim = 256

    def __init__(self, *, multiscale=False, widths=(16, 32, 64), blocks=(1, 1, 2),
                 kernels=(31, 31, 15), leads=12, dropout=0.3, expansion=4):
        super().__init__()
        if len(widths) != 3 or len(blocks) != 3 or len(kernels) != 3:
            raise ValueError("Exactly three stages are required")
        if min(*widths, *blocks, expansion) < 1:
            raise ValueError("Widths, blocks and expansion must be positive")
        self.leads = leads
        self.multiscale = multiscale
        sizes = (15, 31, 63) if multiscale else (31,)
        channels = (widths[0] // 4, widths[0] // 4, widths[0] - 2 * (widths[0] // 4)) if multiscale else (widths[0],)
        if min(channels) < 1:
            raise ValueError("Multiscale stem width must be at least four")
        self.stems = nn.ModuleList([nn.Conv1d(1, c, k, stride=10, padding=k // 2)
                                    for k, c in zip(sizes, channels)])
        self.stem_norm = nn.BatchNorm1d(widths[0])
        self.downsamples = nn.ModuleList([
            nn.Sequential(nn.BatchNorm1d(a), nn.Conv1d(a, b, 2, stride=2))
            for a, b in zip(widths, widths[1:])
        ])
        self.stages = nn.ModuleList([nn.Sequential(*[
            ModernTemporalBlock(leads, d, k, expansion, dropout) for _ in range(count)
        ]) for d, k, count in zip(widths, kernels, blocks)])
        self.output_projection = nn.Linear(leads * widths[-1], self.sequence_dim)

    def forward_features(self, waveform):
        x = lead_waveform(waveform, self.leads)
        b, m, t = x.shape
        x = x.reshape(b * m, 1, t)
        x = self.stem_norm(torch.cat([stem(x) for stem in self.stems], dim=1))
        x = x.reshape(b, m, x.shape[1], x.shape[2])
        for i, stage in enumerate(self.stages):
            if i:
                _, _, d, n = x.shape
                y = x.reshape(b * m, d, n)
                if n % 2:
                    y = F.pad(y, (0, 1), mode="replicate")
                y = self.downsamples[i - 1](y)
                x = y.reshape(b, m, y.shape[1], y.shape[2])
            x = stage(x)
        tokens = self.output_projection(x.permute(0, 3, 1, 2).flatten(2))
        pooled = torch.cat([tokens.mean(dim=1), tokens.amax(dim=1)], dim=1)
        return tokens, pooled
