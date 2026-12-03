"""Weighted composite anomaly score across monitored factors (no Mesa imports)."""

from __future__ import annotations

from collections.abc import Mapping


def compute_composite_score(
    normalized_deviations: Mapping[str, float],
    weights: Mapping[str, float],
) -> float:
    """Aggregate per-factor normalized deviations using configured weights (w1-w4)."""
    # TODO(step-7): implement weighted composite anomaly score
    raise NotImplementedError
