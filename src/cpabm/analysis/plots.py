"""Diagnostic matplotlib visualizations for EWMA traces and detection delays."""

from __future__ import annotations

from pathlib import Path

import matplotlib.figure
import pandas as pd


def plot_ewma_trace(
    results_df: pd.DataFrame,
    threshold_yellow: float | None,
    threshold_red: float | None,
    output_path: Path | None = None,
) -> matplotlib.figure.Figure:
    """Plot EWMA statistic over simulation steps against yellow and red thresholds."""
    # TODO(step-10): implement EWMA vs threshold plot
    raise NotImplementedError


def plot_detection_delay(
    delays_df: pd.DataFrame,
    output_path: Path | None = None,
) -> matplotlib.figure.Figure:
    """Plot detection delay distributions across scenarios or aggression levels."""
    # TODO(step-10): implement detection delay visualization
    raise NotImplementedError
