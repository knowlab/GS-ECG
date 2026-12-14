"""Medformer paper-version ECG encoder, randomly initialized.

Adapted from DL4mHealth/Medformer, commit
446275f27b713a9f09917a6ba0bc51a18e921597 (NeurIPS 2024, MIT).
Retains cross-channel patches, positional/granularity embeddings, intra-scale
attention and inter-scale attention on each scale's last token (router).
Replaces the flattened classifier with the project's common feature interface;
removes augmentation and unrelated forecasting/reformer dependencies.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from shd.models.specialist_backbones import lead_waveform


class MultiGranularityLayer(nn.Module):
    def __init__(self, scales, width, heads, ff_dim, dropout):
        super().__init__()
        self.intra = nn.ModuleList([nn.MultiheadAttention(width, heads, dropout=dropout,
                                                         batch_first=True) for _ in range(scales)])
        self.inter = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        # The paper implementation shares its FFN and norms across granularities.
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, ff_dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(ff_dim, width), nn.Dropout(dropout))
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs):
        within = [attn(x, x, x, need_weights=False)[0] for x, attn in zip(inputs, self.intra)]
        routers = torch.cat([x[:, -1:] for x in within], dim=1)
        routers = self.inter(routers, routers, routers, need_weights=False)[0]
        outputs = []
        for i, (residual, x) in enumerate(zip(inputs, within)):
            x = torch.cat([x[:, :-1], routers[:, i:i + 1]], dim=1)
            x = self.norm1(residual + self.dropout(x))
            outputs.append(self.norm2(x + self.ffn(x)))
        return outputs


class MedformerECGBackbone(nn.Module):
    sequence_dim = 128
    pooled_dim = 256

    def __init__(self, *, patch_lengths=(50, 100, 250), d_model=128, heads=4,
                 layers=3, ff_dim=256, dropout=0.3, leads=12):
        super().__init__()
        if d_model % heads or d_model % 2 or not patch_lengths or min(patch_lengths) < 1:
            raise ValueError("Even width divisible by heads and positive patch lengths are required")
        if len(patch_lengths) < 2 or layers < 1:
            raise ValueError("Medformer requires at least two granularities and one layer")
        self.leads = leads
        self.patch_lengths = tuple(patch_lengths)
        self.embeddings = nn.ModuleList([
            nn.Conv2d(1, d_model, (leads, p), stride=(1, p), bias=False) for p in patch_lengths
        ])
        for embedding in self.embeddings:
            nn.init.kaiming_normal_(embedding.weight, mode="fan_in", nonlinearity="leaky_relu")
        self.granularity_embeddings = nn.ParameterList([
            nn.Parameter(torch.randn(1, d_model)) for _ in patch_lengths
        ])
        self.layers = nn.ModuleList([
            MultiGranularityLayer(len(patch_lengths), d_model, heads, ff_dim, dropout)
            for _ in range(layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.output_projection = nn.Linear(d_model, self.sequence_dim)

    @staticmethod
    def positional_encoding(x):
        length, width = x.shape[1:]
        position = torch.arange(length, device=x.device, dtype=torch.float32)[:, None]
        divisor = torch.exp(torch.arange(0, width, 2, device=x.device, dtype=torch.float32)
                            * (-math.log(10000.0) / width))
        pe = torch.empty(length, width, device=x.device, dtype=torch.float32)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(position * divisor), torch.cos(position * divisor)
        return pe.to(dtype=x.dtype)[None]

    def forward_features(self, waveform):
        x = lead_waveform(waveform, self.leads)
        if x.shape[-1] < max(self.patch_lengths):
            raise ValueError("Waveform shorter than the longest patch")
        values = []
        for p, embedding, granularity in zip(self.patch_lengths, self.embeddings, self.granularity_embeddings):
            y = embedding(F.pad(x, (0, p), mode="replicate").unsqueeze(1))
            y = y.squeeze(2).transpose(1, 2)
            values.append(y + granularity + self.positional_encoding(y))
        for layer in self.layers:
            values = layer(values)
        tokens = self.output_projection(F.gelu(self.norm(torch.cat(values, dim=1))))
        pooled = torch.cat([tokens.mean(dim=1), tokens.amax(dim=1)], dim=1)
        return tokens, pooled
