"""Parallel Monte Carlo simulation runner backed by joblib."""

from __future__ import annotations

import joblib  # noqa: F401
import pandas as pd

from cpabm.config import AppConfig


def run_single(config: AppConfig, seed: int) -> pd.DataFrame:
    """Run one seeded simulation using an explicit numpy.random.Generator."""
    # TODO(step-9): build model with np.random.default_rng(seed), execute run, return DataFrame
    raise NotImplementedError


def run_batch(config: AppConfig, seeds: list[int], n_jobs: int = -1) -> list[pd.DataFrame]:
    """Run N seeded simulations in parallel using joblib."""
    # TODO(step-9): execute run_single across seeds via joblib.Parallel
    raise NotImplementedError
