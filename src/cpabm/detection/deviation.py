"""Deviation computation: z-score and sigmoid normalization to [0, 1] (no Mesa imports)."""

from __future__ import annotations

import math


def compute_z_score(
    value: float,
    mean: float,
    std: float,
    min_std: float = 1e-3,
) -> float:
    """Compute standardized deviation (z-score) against baseline statistics."""
    safe_std = max(float(std), float(min_std))
    return (float(value) - float(mean)) / safe_std


def normalize_deviation(z_score: float, sigmoid_scale: float = 1.0) -> float:
    """Map a z-score onto [0, 1) symmetrically via shifted logistic sigmoid."""
    x = min(60.0, float(sigmoid_scale) * abs(float(z_score)))
    return 2.0 / (1.0 + math.exp(-x)) - 1.0
