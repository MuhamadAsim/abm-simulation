"""Evaluation metrics: detection delay, false alarm counts, and empirical ARL0."""

from __future__ import annotations

from collections.abc import Sequence


def compute_detection_delay(alert_steps: Sequence[int], tipping_point_step: int) -> int | None:
    """Compute steps between tipping point and first confirmed alert."""
    # TODO(step-10): implement detection delay metric
    raise NotImplementedError


def count_false_alarms(alert_steps: Sequence[int], introduction_step: int | None) -> int:
    """Count alerts occurring during baseline or before stranger introduction."""
    # TODO(step-10): implement false alarm counter
    raise NotImplementedError


def compute_arl0(run_lengths_to_false_alarm: Sequence[int]) -> float:
    """Compute empirical Average Run Length under the null (ARL0) in steps."""
    # TODO(step-10): implement empirical ARL0 calculation
    raise NotImplementedError
