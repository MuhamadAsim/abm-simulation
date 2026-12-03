"""Exponentially Weighted Moving Average (EWMA) statistic (no Mesa imports)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EWMAState:
    """Holds the current EWMA statistic and observation count."""

    value: float = 0.0
    steps: int = 0


def update_ewma(state: EWMAState, observation: float, ewma_lambda: float) -> EWMAState:
    """Update the EWMA statistic given a new composite anomaly score."""
    # TODO(step-7): implement EWMA recurrence update
    raise NotImplementedError
