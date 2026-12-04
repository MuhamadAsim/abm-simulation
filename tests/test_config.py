"""Tests for configuration loading and typed dataclasses."""

from __future__ import annotations

from pathlib import Path

from cpabm.config import AppConfig, load_config


def test_load_default_config(default_config: AppConfig) -> None:
    """Default YAML config loads into typed dataclasses with expected fields."""
    assert default_config.simulation.step_minutes == 5
    assert default_config.simulation.burn_in_steps == 16128
    assert default_config.simulation.run_steps == 18144
    assert default_config.simulation.seed == 42
    assert default_config.clock.term_days == 14
    assert default_config.clock.holiday_days == 7

    assert default_config.baseline.alpha_default == 0.03
    assert default_config.baseline.alpha_risk_factors == 0.005
    assert default_config.baseline.freeze_on_alert is True

    assert default_config.detection.ewma_lambda == 0.2
    assert default_config.detection.threshold_yellow is None
    assert default_config.detection.threshold_red is None
    assert default_config.detection.red_requires_n_components_above_p95 == 2
    assert default_config.detection.deviation_directions == {
        "duration": "upper",
        "trust_network": "lower",
        "stranger_proximity": "upper",
        "co_occurrence": "both",
    }

    weights = default_config.detection.weights
    assert (
        weights.duration
        + weights.trust_network
        + weights.stranger_proximity
        + weights.co_occurrence
    ) == 1.0

    assert default_config.stranger.initial_trust == 0.05
    assert default_config.stranger.aggression_level == 0.5
    assert default_config.stranger.introduction_step is None

    assert default_config.calibration.target_arl0_steps is None
    assert default_config.calibration.n_runs == 1000


def test_load_scenario_configs(project_root: Path) -> None:
    """School and park scenario configs load cleanly into AppConfig."""
    school_cfg = load_config(project_root / "configs" / "school_scenario.yaml")
    park_cfg = load_config(project_root / "configs" / "park_scenario.yaml")

    assert school_cfg.stranger.introduction_step == 16128
    assert park_cfg.stranger.introduction_step == 16128
    assert school_cfg.stranger.introduction_step >= school_cfg.simulation.burn_in_steps
    assert park_cfg.stranger.introduction_step >= park_cfg.simulation.burn_in_steps
    assert park_cfg.stranger.aggression_level == 0.7
