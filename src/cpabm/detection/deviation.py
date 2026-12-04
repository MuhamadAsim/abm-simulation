"""Deviation computation: z-score and directional sigmoid normalization (no Mesa imports)."""

from __future__ import annotations

import math
from typing import Literal

DeviationDirection = Literal["upper", "lower", "both"]


def compute_z_score(
    value: float,
    mean: float,
    std: float,
    min_std: float = 1e-3,
) -> float:
    """Compute standardized deviation (z-score) against baseline statistics."""
    safe_std = max(float(std), float(min_std))
    return (float(value) - float(mean)) / safe_std


def normalize_deviation(
    z_score: float,
    sigmoid_scale: float = 1.0,
    direction: DeviationDirection = "both",
) -> float:
    """Map a z-score onto [0, 1) according to the configured tail direction."""
    z = float(z_score)
    if direction == "upper":
        magnitude = max(0.0, z)
    elif direction == "lower":
        magnitude = max(0.0, -z)
    elif direction == "both":
        magnitude = abs(z)
    else:
        raise ValueError(
            f"Invalid deviation direction '{direction}'; expected 'upper', 'lower', or 'both'."
        )
    x = min(60.0, float(sigmoid_scale) * magnitude)
    return 2.0 / (1.0 + math.exp(-x)) - 1.0
