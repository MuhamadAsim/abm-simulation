"""Weighted composite anomaly score across monitored factors (no Mesa imports)."""

from __future__ import annotations

from collections.abc import Mapping


def compute_composite_score(
    normalized_deviations: Mapping[str, float],
    weights: Mapping[str, float],
    *,
    location: str | None = None,
    location_weight_overrides: Mapping[str, Mapping[str, float]] | None = None,
) -> float:
    """Aggregate per-factor normalized deviations using configured weights (w1-w4)."""
    if not normalized_deviations:
        return 0.0

    active_weights = (
        location_weight_overrides[location]
        if (
            location is not None
            and location_weight_overrides is not None
            and location in location_weight_overrides
        )
        else weights
    )

    weighted_sum = 0.0
    total_weight = 0.0
    for factor, deviation in normalized_deviations.items():
        w = float(active_weights.get(factor, 0.0))
        if w > 0.0:
            weighted_sum += w * float(deviation)
            total_weight += w

    if total_weight <= 0.0:
        return 0.0
    return float(weighted_sum / total_weight)
