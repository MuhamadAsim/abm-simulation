"""Smoke test verifying the Mesa 3 model builds and steps without error."""

from __future__ import annotations

import numpy as np

from cpabm.config import AppConfig
from cpabm.model import ChildProtectionModel


def test_model_builds_and_runs_10_steps(
    default_config: AppConfig,
    seeded_rng: np.random.Generator,
) -> None:
    """Model initializes with config + seeded RNG and executes 10 steps cleanly."""
    model = ChildProtectionModel(config=default_config, rng=seeded_rng)
    for _ in range(10):
        model.step()

    assert model.current_step == 10
