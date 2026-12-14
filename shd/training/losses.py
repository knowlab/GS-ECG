"""Multi-label training objectives for sparse MIMIC-SHD labels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

from shd.constants import SHD_LABEL_IDX


def extract_logits(output: torch.Tensor | dict[str, Any]) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    return output["logits"]


def extract_aux(output: torch.Tensor | dict[str, Any]) -> dict[str, Any]:
    if isinstance(output, torch.Tensor):
        return {}
    return output.get("aux", {})


def weighted_masked_mean(
    loss: torch.Tensor,
    mask: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    if not mask.any():
        return loss.mean() * 0.0
    weights = mask.float()
    if sample_weight is not None:
        sw = sample_weight.to(device=loss.device, dtype=loss.dtype)
        if sw.ndim == 1:
            sw = sw.view(-1, 1)
        weights = weights * sw
    return (loss * weights).sum() / weights.sum().clamp_min(eps)


def masked_bce_with_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    mask = torch.isfinite(labels)
    safe_labels = torch.where(mask, labels, torch.zeros_like(labels))
    loss = F.binary_cross_entropy_with_logits(logits, safe_labels, pos_weight=pos_weight, reduction="none")
    return weighted_masked_mean(loss, mask, sample_weight)


def masked_asymmetric_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    gamma_pos: float = 0.0,
    gamma_neg: float = 4.0,
    clip: float = 0.05,
    sample_weight: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    mask = torch.isfinite(labels)
    safe_labels = torch.where(mask, labels, torch.zeros_like(labels))
    prob_pos = torch.sigmoid(logits)
    prob_neg = (1.0 - prob_pos + clip).clamp(max=1.0) if clip > 0 else 1.0 - prob_pos
    pt = prob_pos * safe_labels + prob_neg * (1.0 - safe_labels)
    gamma = gamma_pos * safe_labels + gamma_neg * (1.0 - safe_labels)
    loss = -torch.pow(1.0 - pt, gamma) * (
        safe_labels * torch.log(prob_pos.clamp_min(eps))
        + (1.0 - safe_labels) * torch.log(prob_neg.clamp_min(eps))
    )
    return weighted_masked_mean(loss, mask, sample_weight)


def masked_soft_f1_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    finite = torch.isfinite(labels)
    weights = finite.float()
    if sample_weight is not None:
        sw = sample_weight.to(device=logits.device, dtype=logits.dtype)
        if sw.ndim == 1:
            sw = sw.view(-1, 1)
        weights = weights * sw
    y = torch.where(finite, labels, torch.zeros_like(labels))
    p = torch.sigmoid(logits)
    tp = (p * y * weights).sum(dim=0)
    fp = (p * (1.0 - y) * weights).sum(dim=0)
    fn = ((1.0 - p) * y * weights).sum(dim=0)
    valid = weights.sum(dim=0) > 0
    soft_f1 = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    if not valid.any():
        return logits.mean() * 0.0
    return 1.0 - soft_f1[valid].mean()


def masked_soft_jaccard_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    finite = torch.isfinite(labels)
    weights = finite.float()
    if sample_weight is not None:
        sw = sample_weight.to(device=logits.device, dtype=logits.dtype)
        if sw.ndim == 1:
            sw = sw.view(-1, 1)
        weights = weights * sw
    y = torch.where(finite, labels, torch.zeros_like(labels))
    p = torch.sigmoid(logits)
    intersection = (p * y * weights).sum(dim=0)
    union = ((p + y - p * y) * weights).sum(dim=0)
    valid = weights.sum(dim=0) > 0
    jaccard = (intersection + eps) / (union + eps)
    if not valid.any():
        return logits.mean() * 0.0
    return 1.0 - jaccard[valid].mean()


def hierarchy_constraint_loss(
    logits: torch.Tensor,
    *,
    parent_idx: int = SHD_LABEL_IDX,
    sample_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Penalize child-label probabilities that exceed the composite SHD probability."""
    if logits.ndim != 2:
        raise ValueError(f"Expected logits with shape (batch, labels), got {tuple(logits.shape)}")
    if not 0 <= parent_idx < logits.shape[1]:
        raise ValueError(f"parent_idx={parent_idx} is outside logits shape {tuple(logits.shape)}")
    if parent_idx < 1:
        return logits.sum() * 0.0

    probs = torch.sigmoid(logits.float())
    parent_prob = probs[:, parent_idx]
    subtype_probs = probs[:, :parent_idx]
    max_subtype_prob = subtype_probs.max(dim=1).values
    violation = F.relu(max_subtype_prob - parent_prob).pow(2)

    if sample_weight is not None:
        sw = sample_weight.to(device=logits.device, dtype=violation.dtype)
        if sw.ndim == 2:
            weights = sw[:, parent_idx]
        else:
            weights = sw.view(-1)
        return (violation * weights).sum() / weights.sum().clamp_min(eps)
    return violation.mean()


@dataclass
class LossOutput:
    total: torch.Tensor
    components: dict[str, float]


class AdvancedMultilabelLoss(nn.Module):
    """Configurable multi-label objective with optional hierarchy constraint."""

    def __init__(
        self,
        classification_loss: Literal[
            "bce", "asl", "soft_f1", "soft_jaccard", "bce_soft_f1", "bce_soft_jaccard"
        ] = "asl",
        bce_weight: float = 0.5,
        asl_gamma_pos: float = 0.0,
        asl_gamma_neg: float = 4.0,
        asl_clip: float = 0.05,
        hierarchy_constraint_weight: float = 0.0,
        hierarchy_parent_idx: int = SHD_LABEL_IDX,
        gate_balance_weight: float = 0.0,
        gate_balance_target: float = 0.5,
    ):
        super().__init__()
        self.classification_loss = classification_loss
        self.bce_weight = bce_weight
        self.asl_gamma_pos = asl_gamma_pos
        self.asl_gamma_neg = asl_gamma_neg
        self.asl_clip = asl_clip
        self.hierarchy_constraint_weight = hierarchy_constraint_weight
        self.hierarchy_parent_idx = hierarchy_parent_idx
        self.gate_balance_weight = gate_balance_weight
        self.gate_balance_target = gate_balance_target

    def _classification(self, logits, labels, pos_weight, sample_weight):
        if self.classification_loss == "bce":
            return masked_bce_with_logits(logits, labels, pos_weight, sample_weight)
        if self.classification_loss == "asl":
            return masked_asymmetric_loss(
                logits, labels,
                gamma_pos=self.asl_gamma_pos, gamma_neg=self.asl_gamma_neg,
                clip=self.asl_clip, sample_weight=sample_weight,
            )
        if self.classification_loss == "soft_f1":
            return masked_soft_f1_loss(logits, labels, sample_weight)
        if self.classification_loss == "soft_jaccard":
            return masked_soft_jaccard_loss(logits, labels, sample_weight)
        if self.classification_loss == "bce_soft_f1":
            return (
                self.bce_weight * masked_bce_with_logits(logits, labels, pos_weight, sample_weight)
                + (1.0 - self.bce_weight) * masked_soft_f1_loss(logits, labels, sample_weight)
            )
        if self.classification_loss == "bce_soft_jaccard":
            return (
                self.bce_weight * masked_bce_with_logits(logits, labels, pos_weight, sample_weight)
                + (1.0 - self.bce_weight) * masked_soft_jaccard_loss(logits, labels, sample_weight)
            )
        raise ValueError(f"Unknown classification loss: {self.classification_loss!r}")

    def forward(
        self,
        output: torch.Tensor | dict[str, Any],
        labels: torch.Tensor,
        pos_weight: torch.Tensor,
        sample_weight: torch.Tensor | None = None,
    ) -> LossOutput:
        logits = extract_logits(output)

        total = self._classification(logits, labels, pos_weight, sample_weight)
        components: dict[str, float] = {"classification": float(total.detach().cpu())}

        if self.hierarchy_constraint_weight > 0:
            hier = hierarchy_constraint_loss(
                logits, parent_idx=self.hierarchy_parent_idx, sample_weight=sample_weight
            )
            total = total + self.hierarchy_constraint_weight * hier
            components["hierarchy_constraint"] = float(hier.detach().cpu())

        if self.gate_balance_weight > 0:
            aux = extract_aux(output)
            gate_terms = []
            for key in ("fusion_gate_mean", "gate_ecg_mean", "gate_res_mean", "fullres_gate1_mean", "fullres_gate2_mean"):
                value = aux.get(key)
                if torch.is_tensor(value):
                    gate_terms.append((value.float() - self.gate_balance_target).pow(2).mean())
            if gate_terms:
                gate_balance = torch.stack(gate_terms).mean()
                total = total + self.gate_balance_weight * gate_balance
                components["gate_balance"] = float(gate_balance.detach().cpu())

        components["total"] = float(total.detach().cpu())
        return LossOutput(total=total, components=components)
