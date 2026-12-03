"""Typed configuration dataclasses and YAML loader for cpabm."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class SimulationConfig:
    """Simulation timing and random seed configuration."""

    step_minutes: int
    burn_in_steps: int
    run_steps: int
    seed: int


@dataclass(frozen=True)
class BaselineConfig:
    """Time-varying baseline learning rates and freeze behavior."""

    alpha_default: float
    alpha_risk_factors: float
    freeze_on_alert: bool


@dataclass(frozen=True)
class DetectionWeightsConfig:
    """Component weights (w1-w4) for the composite anomaly score."""

    duration: float
    trust_network: float
    stranger_proximity: float
    co_occurrence: float


@dataclass(frozen=True)
class DetectionConfig:
    """EWMA smoothing, alert thresholds, weights, and confirmation rule."""

    ewma_lambda: float
    threshold_yellow: float | None
    threshold_red: float | None
    weights: DetectionWeightsConfig
    red_requires_n_components_above_p95: int


@dataclass(frozen=True)
class StrangerConfig:
    """Stranger agent parameters and introduction timing."""

    initial_trust: float
    aggression_level: float
    introduction_step: int | None


@dataclass(frozen=True)
class CalibrationConfig:
    """Monte Carlo calibration parameters."""

    target_arl0_steps: int | None
    n_runs: int


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration container aggregating all subsystem configs."""

    simulation: SimulationConfig
    baseline: BaselineConfig
    detection: DetectionConfig
    stranger: StrangerConfig
    calibration: CalibrationConfig


def _require_mapping(raw: Any, section: str) -> dict[str, Any]:
    """Validate that a YAML section is a mapping."""
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping for config section '{section}'.")
    return raw


def load_config(path: str | Path) -> AppConfig:
    """Load and parse a YAML configuration file into typed dataclasses."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    root = _require_mapping(raw, "root")
    sim_raw = _require_mapping(root.get("simulation"), "simulation")
    base_raw = _require_mapping(root.get("baseline"), "baseline")
    det_raw = _require_mapping(root.get("detection"), "detection")
    weights_raw = _require_mapping(det_raw.get("weights"), "detection.weights")
    stranger_raw = _require_mapping(root.get("stranger"), "stranger")
    cal_raw = _require_mapping(root.get("calibration"), "calibration")

    return AppConfig(
        simulation=SimulationConfig(
            step_minutes=int(sim_raw["step_minutes"]),
            burn_in_steps=int(sim_raw["burn_in_steps"]),
            run_steps=int(sim_raw["run_steps"]),
            seed=int(sim_raw["seed"]),
        ),
        baseline=BaselineConfig(
            alpha_default=float(base_raw["alpha_default"]),
            alpha_risk_factors=float(base_raw["alpha_risk_factors"]),
            freeze_on_alert=bool(base_raw["freeze_on_alert"]),
        ),
        detection=DetectionConfig(
            ewma_lambda=float(det_raw["ewma_lambda"]),
            threshold_yellow=(
                None if det_raw["threshold_yellow"] is None else float(det_raw["threshold_yellow"])
            ),
            threshold_red=(
                None if det_raw["threshold_red"] is None else float(det_raw["threshold_red"])
            ),
            weights=DetectionWeightsConfig(
                duration=float(weights_raw["duration"]),
                trust_network=float(weights_raw["trust_network"]),
                stranger_proximity=float(weights_raw["stranger_proximity"]),
                co_occurrence=float(weights_raw["co_occurrence"]),
            ),
            red_requires_n_components_above_p95=int(
                det_raw["red_requires_n_components_above_p95"]
            ),
        ),
        stranger=StrangerConfig(
            initial_trust=float(stranger_raw["initial_trust"]),
            aggression_level=float(stranger_raw["aggression_level"]),
            introduction_step=(
                None
                if stranger_raw["introduction_step"] is None
                else int(stranger_raw["introduction_step"])
            ),
        ),
        calibration=CalibrationConfig(
            target_arl0_steps=(
                None
                if cal_raw["target_arl0_steps"] is None
                else int(cal_raw["target_arl0_steps"])
            ),
            n_runs=int(cal_raw["n_runs"]),
        ),
    )
