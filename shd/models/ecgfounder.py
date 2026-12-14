"""ECGFounder backbone wrapper.

Loads ECGFounder weights and exposes deep sequence features. The upstream
ECGFounder source is expected at PROJECT_ROOT/ECGFounder/ (a symlink or copy).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn


def _ensure_ecgfounder_on_path() -> None:
    ecgfounder_dir = Path(__file__).resolve().parents[2] / "ECGFounder"
    if not ecgfounder_dir.exists():
        raise RuntimeError(
            f"ECGFounder directory not found at {ecgfounder_dir}. "
            "Create a symlink: ln -s /path/to/ECGFounder <project_root>/ECGFounder"
        )
    if str(ecgfounder_dir) not in sys.path:
        sys.path.insert(0, str(ecgfounder_dir))


_ensure_ecgfounder_on_path()

from finetune_model import (  # noqa: E402
    ECGFOUNDER_12LEAD_FILENAME,
    ECGFOUNDER_HF_REPO,
    resolve_ecgfounder_checkpoint,
)
from net1d import Net1D  # noqa: E402

FEATURE_DIM = 1024


class ECGFounderBackbone(nn.Module):
    """ECGFounder backbone returning last-layer sequence tokens.

    Input:  (batch, 12, samples)   — per-record z-scored waveform (leads first)
    Output: sequence tokens (batch, T, feature_dim)
    """

    feature_dim: int = FEATURE_DIM

    def __init__(
        self,
        checkpoint: Path | None = None,
        hf_repo: str = ECGFOUNDER_HF_REPO,
        hf_filename: str = ECGFOUNDER_12LEAD_FILENAME,
        freeze: bool = False,
        load_pretrained: bool = True,
    ):
        super().__init__()
        self.permanently_frozen = bool(freeze)
        self.net = Net1D(
            in_channels=12,
            base_filters=64,
            ratio=1,
            filter_list=[64, 160, 160, 400, 400, 1024, 1024],
            m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
            kernel_size=16,
            stride=2,
            groups_width=16,
            verbose=False,
            use_bn=False,
            use_do=False,
            n_classes=1,
        )
        self.feature_dim = self.net.dense.in_features
        if load_pretrained:
            if checkpoint is None:
                from shd.utils.paths import PROJECT_ROOT, get_path
                if (PROJECT_ROOT / "configs" / "paths.yaml").exists():
                    candidate = get_path("checkpoints", "ecgfounder_pretrained_weights")
                    if candidate.exists():
                        checkpoint = candidate
            self.pretrained_load_report = self._load_pretrained(checkpoint, hf_repo, hf_filename)
        else:
            self.pretrained_load_report = {"mode": "random_init", "checkpoint": None, "missing": [], "unexpected": []}
        self.net.dense = nn.Identity()
        if freeze:
            for param in self.net.parameters():
                param.requires_grad = False

    def _load_pretrained(
        self,
        checkpoint: Path | None,
        hf_repo: str,
        hf_filename: str,
    ) -> dict[str, Any]:
        ckpt_path = resolve_ecgfounder_checkpoint(
            checkpoint,
            hf_repo=hf_repo,
            hf_filename=hf_filename,
        )
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        if isinstance(state, dict):
            state = {k: v for k, v in state.items() if not k.startswith("dense.")}
        missing, unexpected = self.net.load_state_dict(state, strict=False)
        backbone_missing = [key for key in missing if not key.startswith("dense.")]
        if backbone_missing or unexpected:
            raise RuntimeError(f"Incomplete ECGFounder initialization: missing={backbone_missing}, unexpected={unexpected}")
        return {"checkpoint": str(ckpt_path), "missing": list(missing), "unexpected": list(unexpected)}

    def train(self, mode: bool = True):
        # Frozen feature extraction must not update buffers or enable dropout.
        frozen = not any(param.requires_grad for param in self.parameters())
        return super().train(mode and not frozen)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Alias for forward_sequence."""
        return self.forward_sequence(x)

    def forward_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """Return pre-pooling sequence tokens (batch, T, C)."""
        x = self.net.first_conv(x)
        if self.net.use_bn:
            x = self.net.first_bn(x)
        x = self.net.first_activation(x)
        for stage in self.net.stage_list:
            x = stage(x)
        return x.transpose(1, 2).contiguous()  # (batch, T, C)
