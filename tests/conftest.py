"""Shared pytest fixtures: explicit seeded RNG and default configuration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cpabm.config import AppConfig, load_config


@pytest.fixture()
def project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[1]


@pytest.fixture()
def default_config(project_root: Path) -> AppConfig:
    """Load configs/default.yaml as a typed AppConfig."""
    return load_config(project_root / "configs" / "default.yaml")


@pytest.fixture()
def seeded_rng(default_config: AppConfig) -> np.random.Generator:
    """Return an explicit seeded numpy.random.Generator."""
    return np.random.default_rng(default_config.simulation.seed)
