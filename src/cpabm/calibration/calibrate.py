"""Threshold calibration from baseline no-stranger Monte Carlo runs."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from cpabm.config import AppConfig


@dataclass(frozen=True)
class CalibratedThresholds:
    """Calibrated yellow/red thresholds and achieved empirical ARL0."""

    threshold_yellow: float
    threshold_red: float
    achieved_arl0_steps: float


def calibrate_thresholds(
    no_stranger_runs: list[pd.DataFrame],
    config: AppConfig,
) -> CalibratedThresholds:
    """Determine yellow and red thresholds targeting the configured ARL0 steps."""
    # TODO(step-9): implement ARL0-based threshold calibration from no-stranger runs
    raise NotImplementedError
