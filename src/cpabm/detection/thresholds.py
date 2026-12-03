"""Green/yellow/red threshold logic with red-confirmation rule (no Mesa imports)."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum


class AlertLevel(StrEnum):
    """Discrete alert states emitted by the detection system."""

    GREEN = "green"
    YELLOW = "yellow"
    RED = "red"


def classify_alert(
    ewma_value: float,
    threshold_yellow: float | None,
    threshold_red: float | None,
    component_deviations: Sequence[float],
    red_requires_n_components_above_p95: int,
) -> AlertLevel:
    """Classify current state into green, yellow, or red with red-confirmation logic."""
    # TODO(step-7): implement threshold comparison and red confirmation rule
    raise NotImplementedError
