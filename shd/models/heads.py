"""Classifier heads for multi-label SHD prediction."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn


class MeanPoolClassifier(nn.Module):
    """Mean-pool over token sequence then linear projection to label logits."""

    def __init__(self, input_dim: int, num_labels: int, dropout: float = 0.1, msd_num: int = 5):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.msd_num = msd_num
        self.dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(self.msd_num)])
        self.fc = nn.Linear(input_dim, num_labels)

    def forward(self, sequence: torch.Tensor) -> tuple[torch.Tensor, dict]:
        pooled = sequence.mean(dim=1)
        pooled_norm = self.norm(pooled)
        if self.training:
            logits_list = [self.fc(dropout(pooled_norm)) for dropout in self.dropouts]
            logits = torch.mean(torch.stack(logits_list), dim=0)
        else:
            logits = self.fc(self.dropouts[0](pooled_norm))
        return logits, {"pooled_features": pooled}


class AttentionPoolHead(nn.Module):
    """R1: Single learnable query does cross-attention over the token sequence.

    Instead of averaging all tokens equally (mean pool), a single learnable
    query vector attends to the sequence and learns which tokens matter.
    This preserves positional/peak information that mean pool destroys.
    """

    def __init__(
        self,
        input_dim: int,
        num_labels: int,
        nheads: int = 8,
        dropout: float = 0.1,
        msd_num: int = 5,
    ):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, input_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=input_dim,
            num_heads=nheads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(input_dim)
        self.msd_num = msd_num
        self.dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(msd_num)])
        self.fc = nn.Linear(input_dim, num_labels)

    def forward(
        self, sequence: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        B = sequence.shape[0]
        q = self.query.expand(B, -1, -1)  # (B, 1, D)
        attended, attn_weights = self.cross_attn(
            query=q, key=sequence, value=sequence, need_weights=True,
        )
        pooled = self.norm(attended.squeeze(1))  # (B, D)

        if self.training:
            logits_list = [self.fc(d(pooled)) for d in self.dropouts]
            logits = torch.mean(torch.stack(logits_list), dim=0)
        else:
            logits = self.fc(self.dropouts[0](pooled))

        return logits, {
            "pooled_features": pooled,
            "readout_attn_weights": attn_weights.detach(),
        }


class LabelQueryHead(nn.Module):
    """R2/R3/R4: Per-label cross-attention readout with configurable depth.

    Each of the num_labels disease labels has its own learnable query vector.
    These queries independently cross-attend to the fused token sequence,
    allowing each label to focus on different ECG regions (e.g., LVEF might
    attend to QRS morphology while valve disease attends to ST segments).

    Enhancements over V1 LabelQueryHead:
    - Configurable number of cross-attention layers (num_layers=1,2)
    - Optional sinusoidal positional encoding on keys/values
    """

    def __init__(
        self,
        input_dim: int,
        num_labels: int,
        nheads: int = 8,
        dropout: float = 0.1,
        msd_num: int = 5,
        num_layers: int = 1,
        use_pos_encoding: bool = False,
    ):
        super().__init__()
        self.num_labels = num_labels
        self.use_pos_encoding = use_pos_encoding

        # Learnable query embeddings — one per label
        self.label_queries = nn.Parameter(
            torch.randn(1, num_labels, input_dim) * 0.02
        )

        # Stack of cross-attention + FFN layers
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "cross_attn": nn.MultiheadAttention(
                            embed_dim=input_dim,
                            num_heads=nheads,
                            dropout=dropout,
                            batch_first=True,
                        ),
                        "norm1": nn.LayerNorm(input_dim),
                        "norm2": nn.LayerNorm(input_dim),
                        "ffn": nn.Sequential(
                            nn.Linear(input_dim, input_dim * 2),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(input_dim * 2, input_dim),
                            nn.Dropout(dropout),
                        ),
                    }
                )
            )

        self.msd_num = msd_num
        self.dropouts = nn.ModuleList(
            [nn.Dropout(dropout) for _ in range(msd_num)]
        )
        self.proj = nn.Linear(input_dim, 1)  # Per-label scalar logit

    @staticmethod
    def _sinusoidal_pe(
        seq_len: int, dim: int, device: torch.device
    ) -> torch.Tensor:
        """Generate sinusoidal positional encoding."""
        position = torch.arange(seq_len, device=device).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, dim, 2, device=device).float()
            * (-math.log(10000.0) / dim)
        )
        pe = torch.zeros(1, seq_len, dim, device=device)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term[:dim // 2])
        return pe

    def forward(
        self, sequence: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        B = sequence.shape[0]

        # Optional: add positional encoding to key/value sequence
        if self.use_pos_encoding:
            pe = self._sinusoidal_pe(
                sequence.shape[1], sequence.shape[2], sequence.device
            )
            sequence = sequence + pe

        queries = self.label_queries.expand(B, -1, -1)  # (B, num_labels, D)

        attn_weights_last = None
        for layer in self.layers:
            attended, attn_weights_last = layer["cross_attn"](
                query=queries,
                key=sequence,
                value=sequence,
                need_weights=True,
            )
            queries = layer["norm1"](queries + attended)
            queries = layer["norm2"](queries + layer["ffn"](queries))

        # (B, num_labels, D) → (B, num_labels)
        if self.training:
            logits_list = [
                self.proj(d(queries)).squeeze(-1) for d in self.dropouts
            ]
            logits = torch.mean(torch.stack(logits_list), dim=0)
        else:
            logits = self.proj(self.dropouts[0](queries)).squeeze(-1)

        return logits, {
            "pooled_features": queries.mean(dim=1),
            "label_query_features": queries,
            "label_attn_weights": (
                attn_weights_last.detach()
                if attn_weights_last is not None
                else None
            ),
        }
