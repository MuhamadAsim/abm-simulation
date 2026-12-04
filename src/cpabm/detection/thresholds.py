"""Green/yellow/red threshold logic with red-confirmation and tipping rules (no Mesa)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any, Protocol


class AlertLevel(StrEnum):
    """Discrete alert states emitted by the detection system."""

    GREEN = "green"
    YELLOW = "yellow"
    RED = "red"


class TippingPointRule(Protocol):
    """Pluggable scenario tipping-point rule evaluated on plain observation metadata."""

    def evaluate(
        self,
        *,
        ewma_value: float,
        threshold_yellow: float | None,
        threshold_red: float | None,
        metadata: Mapping[str, Any],
    ) -> tuple[bool, str | None]:
        """Return (triggered, plain_reason) for this step."""
        ...


def count_components_above_p95(
    component_deviations: Mapping[str, float] | Sequence[float],
    component_p95: Mapping[str, float] | None = None,
) -> int:
    """Count how many component deviations strictly exceed their 95th percentile."""
    if isinstance(component_deviations, Mapping):
        p95_map = component_p95 or {}
        return sum(
            1
            for name, dev in component_deviations.items()
            if float(dev) > float(p95_map.get(name, 0.95))
        )
    return sum(1 for dev in component_deviations if float(dev) > 0.95)


def classify_alert(
    ewma_value: float,
    threshold_yellow: float | None,
    threshold_red: float | None,
    component_deviations: Mapping[str, float] | Sequence[float],
    red_requires_n_components_above_p95: int,
    *,
    component_p95: Mapping[str, float] | None = None,
    tipping_point_active: bool = False,
) -> AlertLevel:
    """Classify current state into green, yellow, or red with red-confirmation logic."""
    if threshold_yellow is None or threshold_red is None:
        return AlertLevel.GREEN

    if tipping_point_active:
        return AlertLevel.RED

    above_p95 = count_components_above_p95(component_deviations, component_p95)
    if (
        ewma_value > threshold_red
        and above_p95 >= red_requires_n_components_above_p95
    ):
        return AlertLevel.RED

    if ewma_value > threshold_yellow:
        return AlertLevel.YELLOW

    return AlertLevel.GREEN
