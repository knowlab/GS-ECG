"""Configuration and dependent-seed bootstrap primitives for the reviewer run."""
from __future__ import annotations

import copy

SEEDS = (2026, 2027, 2028)
FT_RATES = (3e-6, 1e-5, 3e-5, 1e-4)
EMA_VALUES = (0.0, 0.995)
FAMILIES = ("DGRNet", "Frozen", "FT", "GS_ECG")


def ft_id(rate, ema):
    return f"FT_lr{rate:.0e}_ema{'0995' if ema else 'off'}".replace("-0", "-")


def training_config(template, condition, seed, output, *, rate=None, ema=None):
    cfg = copy.deepcopy(template)
    cfg["condition"] = condition
    cfg["trainer"]["seed"] = seed
    cfg["model"]["initialization_seed"] = seed
    if "output_dir" in cfg["trainer"]:
        cfg["trainer"]["output_dir"] = str(output)
    if rate is not None:
        cfg["group"] = "B"
        cfg["model"]["freeze_backbone"] = False
        cfg["trainer"]["ecgfounder_lr"] = rate
    if ema is not None:
        cfg["ema_decay"] = ema
    return cfg


def substantive_config(cfg):
    value = copy.deepcopy(cfg)
    for key in ("condition", "description"):
        value.pop(key, None)
    value["trainer"].pop("output_dir", None)
    return value


def select_ft(candidates):
    """Validation B, then AP, lower LR, EMA off; no test-derived tie break."""
    if len(candidates) != 8 or not all(row["passed"] for row in candidates):
        raise ValueError("Eight completed FT candidates are required")
    return sorted(candidates, key=lambda r: (-r["score"], -r["validation_ap"],
                                           r["backbone_lr"], r["ema_decay"]))


def mixed_seed_metrics(per_seed, seed_counts):
    """Average METRICS across sampled seed identities, never average probabilities."""
    import numpy as np
    a, counts = np.asarray(per_seed), np.asarray(seed_counts)
    if a.ndim < 3 or a.shape[:2] != counts.T.shape:
        raise ValueError("Expected seed x bootstrap x ... metrics and bootstrap x seed counts")
    weights = counts.T.reshape(counts.T.shape + (1,) * (a.ndim - 2))
    # A missing class in an unsampled seed must not contaminate that draw.
    terms = np.where(weights > 0, a * weights, 0.0)
    return terms.sum(axis=0) / counts.sum(axis=1).reshape((-1,) + (1,) * (a.ndim - 2))


def dependent_pair_metrics(per_pair, pairs, seed_counts):
    """Reweight the three distinct-seed pairs by their sampled member multiplicities.

    Shared members stay coupled. A draw containing only one distinct base seed has
    no distinct pair and is explicitly undefined, never replaced by a self-ensemble.
    """
    import numpy as np
    a, counts = np.asarray(per_pair), np.asarray(seed_counts)
    w = np.stack([counts[:, i] * counts[:, j] for i, j in pairs])
    shape = w.shape + (1,) * (a.ndim - 2)
    numerator = np.where(w.reshape(shape) > 0, a * w.reshape(shape), 0.0).sum(axis=0)
    denominator = w.sum(axis=0).reshape((-1,) + (1,) * (a.ndim - 2))
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
