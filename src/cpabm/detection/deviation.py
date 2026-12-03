"""Deviation computation: z-score and normalization to [0, 1] (no Mesa imports)."""

from __future__ import annotations


def compute_z_score(value: float, mean: float, std: float) -> float:
    """Compute standardized deviation (z-score) against baseline statistics."""
    # TODO(step-7): implement z-score calculation with safe variance/std floor
    raise NotImplementedError


def normalize_deviation(z_score: float) -> float:
    """Map a z-score onto a bounded [0, 1] deviation scale."""
    # TODO(step-7): implement deviation normalization to [0, 1]
    raise NotImplementedError
