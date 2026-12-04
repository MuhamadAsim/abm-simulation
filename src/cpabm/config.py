"""Typed configuration dataclasses and YAML loader/serializer for cpabm."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

DeviationDirection = Literal["upper", "lower", "both"]


def _default_deviation_directions() -> dict[str, DeviationDirection]:
    return {
        "duration": "upper",
        "trust_network": "lower",
        "stranger_proximity": "upper",
        "co_occurrence": "both",
    }


@dataclass(frozen=True)
class SimulationConfig:
    """Simulation timing and random seed configuration."""

    step_minutes: int
    burn_in_steps: int
    run_steps: int
    seed: int
    scenario_name: str = "default"


@dataclass(frozen=True)
class ClockConfig:
    """Config-driven calendar and time-of-day bucket boundaries."""

    start_hour: int = 7
    term_days: int = 14
    holiday_days: int = 7
    weekend_start_day: int = 5
    morning_start_hour: int = 6
    afternoon_start_hour: int = 12
    evening_start_hour: int = 18
    night_start_hour: int = 22


@dataclass(frozen=True)
class LocationConfig:
    """Configuration for a single physical location."""

    trust_score: float
    open_hour: int
    close_hour: int


@dataclass(frozen=True)
class DwellDistConfig:
    """Truncated normal dwell-time parameters in minutes."""

    mean_minutes: float
    std_minutes: float
    min_minutes: float
    max_minutes: float


@dataclass(frozen=True)
class RoutineConfig:
    """Child routine probabilities and per-location dwell distributions."""

    park_visit_probability_weekday_term: float = 0.50
    park_visit_probability_weekend: float = 0.65
    park_visit_probability_holiday: float = 0.70
    dwell_distributions: dict[str, DwellDistConfig] = field(default_factory=dict)


@dataclass(frozen=True)
class KnownIndividualConfig:
    """Schedule, trust, and aggression configuration for a known individual role."""

    initial_trust: float
    aggression: float
    trust_drift_per_step: float
    work_start_hour: int
    work_end_hour: int
    park_visit_probability: float = 0.0


@dataclass(frozen=True)
class TrustConfig:
    """Trust network dynamics configuration."""

    growth_rate_smoothing_alpha: float = 0.3


@dataclass(frozen=True)
class BaselineConfig:
    """Time-varying baseline learning rates, freeze behavior, and cold-start guards."""

    alpha_default: float
    alpha_risk_factors: float
    freeze_on_alert: bool
    min_samples: int = 10
    min_std: float = 0.001
    cooldown_steps: int = 6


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
    sigmoid_scale: float = 1.0
    provisional_quantiles: tuple[float, float] = (0.99, 0.999)
    park_growth_rate_ewma_limit: float = 0.005
    deviation_directions: dict[str, DeviationDirection] = field(
        default_factory=_default_deviation_directions
    )
    location_weight_overrides: dict[str, DetectionWeightsConfig] | None = None


@dataclass(frozen=True)
class StrangerConfig:
    """Stranger agent parameters and introduction timing."""

    initial_trust: float
    aggression_level: float
    introduction_step: int | None
    r_min: float = 0.02
    r_max: float = 0.20
    trust_decay_per_step: float = 0.005
    harm_threshold: float = 0.60
    allowed_locations: tuple[str, ...] = ("school", "park")


@dataclass(frozen=True)
class CalibrationConfig:
    """Monte Carlo calibration parameters."""

    target_arl0_steps: int | None
    n_runs: int


@dataclass(frozen=True)
class RecordingConfig:
    """Disk persistence, buffering, and snapshot intervals."""

    output_dir_parts: tuple[str, ...] = ("outputs", "runs")
    flush_every_n_steps: int = 50
    baseline_snapshot_every_n_steps: int = 100
    schema_version: str = "1.0.0"

    @property
    def output_dir(self) -> Path:
        """Build the output base Path using pathlib without hardcoded separators."""
        return Path(*self.output_dir_parts)


def _default_locations() -> dict[str, LocationConfig]:
    return {
        "home": LocationConfig(trust_score=0.95, open_hour=0, close_hour=24),
        "school": LocationConfig(trust_score=0.85, open_hour=8, close_hour=15),
        "park": LocationConfig(trust_score=0.60, open_hour=7, close_hour=20),
    }


def _default_dwells() -> dict[str, DwellDistConfig]:
    return {
        "home": DwellDistConfig(120.0, 30.0, 30.0, 360.0),
        "school": DwellDistConfig(360.0, 20.0, 240.0, 420.0),
        "park": DwellDistConfig(60.0, 20.0, 15.0, 150.0),
    }


def _default_known_individuals() -> dict[str, KnownIndividualConfig]:
    return {
        "parent": KnownIndividualConfig(0.95, 0.0, 0.0005, 9, 17, 0.0),
        "teacher": KnownIndividualConfig(0.80, 0.0, 0.0005, 8, 15, 0.0),
        "friend": KnownIndividualConfig(0.75, 0.0, 0.0005, 8, 15, 0.5),
    }


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration container aggregating all subsystem configs."""

    simulation: SimulationConfig
    baseline: BaselineConfig
    detection: DetectionConfig
    stranger: StrangerConfig
    calibration: CalibrationConfig
    clock: ClockConfig = field(default_factory=ClockConfig)
    locations: dict[str, LocationConfig] = field(default_factory=_default_locations)
    routine: RoutineConfig = field(
        default_factory=lambda: RoutineConfig(dwell_distributions=_default_dwells())
    )
    known_individuals: dict[str, KnownIndividualConfig] = field(
        default_factory=_default_known_individuals
    )
    trust: TrustConfig = field(default_factory=TrustConfig)
    recording: RecordingConfig = field(default_factory=RecordingConfig)


def _require_mapping(raw: Any, section: str) -> dict[str, Any]:
    """Validate that a YAML section is a mapping."""
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping for config section '{section}'.")
    return raw


def _parse_directions(raw: Any) -> dict[str, DeviationDirection]:
    if raw is None:
        return _default_deviation_directions()
    mapping = _require_mapping(raw, "detection.deviation_directions")
    parsed: dict[str, DeviationDirection] = {}
    for factor, direction in mapping.items():
        val = str(direction)
        if val not in ("upper", "lower", "both"):
            raise ValueError(
                f"Invalid deviation direction '{val}' for '{factor}'; "
                "expected 'upper', 'lower', or 'both'."
            )
        parsed[str(factor)] = val  # type: ignore[assignment]
    return parsed
def _parse_weights(raw: dict[str, Any]) -> DetectionWeightsConfig:
    return DetectionWeightsConfig(
        duration=float(raw["duration"]),
        trust_network=float(raw["trust_network"]),
        stranger_proximity=float(raw["stranger_proximity"]),
        co_occurrence=float(raw["co_occurrence"]),
    )


def _json_safe(obj: Any) -> Any:
    """Convert tuples/Paths to YAML-safe plain Python types."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def config_to_dict(config: AppConfig) -> dict[str, Any]:
    """Serialize AppConfig into a plain dictionary suitable for YAML dumping."""
    result = _json_safe(asdict(config))
    assert isinstance(result, dict)
    return result


def save_config(config: AppConfig, path: str | Path) -> None:
    """Write a resolved AppConfig snapshot to YAML."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config_to_dict(config), fh, sort_keys=False)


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

    clock_raw = root.get("clock") or {}
    clock_cfg = ClockConfig(
        start_hour=int(clock_raw.get("start_hour", 7)),
        term_days=int(clock_raw.get("term_days", 14)),
        holiday_days=int(clock_raw.get("holiday_days", 7)),
        weekend_start_day=int(clock_raw.get("weekend_start_day", 5)),
        morning_start_hour=int(clock_raw.get("morning_start_hour", 6)),
        afternoon_start_hour=int(clock_raw.get("afternoon_start_hour", 12)),
        evening_start_hour=int(clock_raw.get("evening_start_hour", 18)),
        night_start_hour=int(clock_raw.get("night_start_hour", 22)),
    )

    locs_raw = root.get("locations")
    if locs_raw is not None:
        locs_map = _require_mapping(locs_raw, "locations")
        locations_cfg = {
            name: LocationConfig(
                trust_score=float(vals["trust_score"]),
                open_hour=int(vals["open_hour"]),
                close_hour=int(vals["close_hour"]),
            )
            for name, vals in locs_map.items()
        }
    else:
        locations_cfg = _default_locations()

    routine_raw = root.get("routine") or {}
    dwells_raw = routine_raw.get("dwell_distributions")
    if dwells_raw is not None:
        dwells_cfg = {
            loc: DwellDistConfig(
                mean_minutes=float(vals["mean_minutes"]),
                std_minutes=float(vals["std_minutes"]),
                min_minutes=float(vals["min_minutes"]),
                max_minutes=float(vals["max_minutes"]),
            )
            for loc, vals in _require_mapping(dwells_raw, "routine.dwell_distributions").items()
        }
    else:
        dwells_cfg = _default_dwells()

    routine_cfg = RoutineConfig(
        park_visit_probability_weekday_term=float(
            routine_raw.get("park_visit_probability_weekday_term", 0.50)
        ),
        park_visit_probability_weekend=float(
            routine_raw.get("park_visit_probability_weekend", 0.65)
        ),
        park_visit_probability_holiday=float(
            routine_raw.get("park_visit_probability_holiday", 0.70)
        ),
        dwell_distributions=dwells_cfg,
    )

    known_raw = root.get("known_individuals")
    if known_raw is not None:
        known_cfg = {
            role: KnownIndividualConfig(
                initial_trust=float(vals["initial_trust"]),
                aggression=float(vals.get("aggression", 0.0)),
                trust_drift_per_step=float(vals.get("trust_drift_per_step", 0.0005)),
                work_start_hour=int(vals["work_start_hour"]),
                work_end_hour=int(vals["work_end_hour"]),
                park_visit_probability=float(vals.get("park_visit_probability", 0.0)),
            )
            for role, vals in _require_mapping(known_raw, "known_individuals").items()
        }
    else:
        known_cfg = _default_known_individuals()

    trust_raw = root.get("trust") or {}
    trust_cfg = TrustConfig(
        growth_rate_smoothing_alpha=float(trust_raw.get("growth_rate_smoothing_alpha", 0.3))
    )

    rec_raw = root.get("recording") or {}
    parts_raw = rec_raw.get("output_dir_parts", ["outputs", "runs"])
    rec_cfg = RecordingConfig(
        output_dir_parts=tuple(str(p) for p in parts_raw),
        flush_every_n_steps=int(rec_raw.get("flush_every_n_steps", 50)),
        baseline_snapshot_every_n_steps=int(rec_raw.get("baseline_snapshot_every_n_steps", 100)),
        schema_version=str(rec_raw.get("schema_version", "1.0.0")),
    )

    quantiles_raw = det_raw.get("provisional_quantiles", [0.99, 0.999])
    loc_overrides_raw = det_raw.get("location_weight_overrides")
    loc_overrides = (
        {
            loc: _parse_weights(_require_mapping(w, f"detection.location_weight_overrides.{loc}"))
            for loc, w in _require_mapping(
                loc_overrides_raw, "detection.location_weight_overrides"
            ).items()
        }
        if loc_overrides_raw is not None
        else None
    )

    allowed_locs_raw = stranger_raw.get("allowed_locations", ["school", "park"])

    return AppConfig(
        simulation=SimulationConfig(
            step_minutes=int(sim_raw["step_minutes"]),
            burn_in_steps=int(sim_raw["burn_in_steps"]),
            run_steps=int(sim_raw["run_steps"]),
            seed=int(sim_raw["seed"]),
            scenario_name=str(sim_raw.get("scenario_name", "default")),
        ),
        baseline=BaselineConfig(
            alpha_default=float(base_raw["alpha_default"]),
            alpha_risk_factors=float(base_raw["alpha_risk_factors"]),
            freeze_on_alert=bool(base_raw["freeze_on_alert"]),
            min_samples=int(base_raw.get("min_samples", 10)),
            min_std=float(base_raw.get("min_std", 0.001)),
            cooldown_steps=int(base_raw.get("cooldown_steps", 6)),
        ),
        detection=DetectionConfig(
            ewma_lambda=float(det_raw["ewma_lambda"]),
            threshold_yellow=(
                None if det_raw["threshold_yellow"] is None else float(det_raw["threshold_yellow"])
            ),
            threshold_red=(
                None if det_raw["threshold_red"] is None else float(det_raw["threshold_red"])
            ),
            weights=_parse_weights(weights_raw),
            red_requires_n_components_above_p95=int(
                det_raw["red_requires_n_components_above_p95"]
            ),
            sigmoid_scale=float(det_raw.get("sigmoid_scale", 1.0)),
            provisional_quantiles=(float(quantiles_raw[0]), float(quantiles_raw[1])),
            park_growth_rate_ewma_limit=float(
                det_raw.get("park_growth_rate_ewma_limit", 0.005)
            ),
            deviation_directions=_parse_directions(det_raw.get("deviation_directions")),
            location_weight_overrides=loc_overrides,
        ),
        stranger=StrangerConfig(
            initial_trust=float(stranger_raw["initial_trust"]),
            aggression_level=float(stranger_raw["aggression_level"]),
            introduction_step=(
                None
                if stranger_raw["introduction_step"] is None
                else int(stranger_raw["introduction_step"])
            ),
            r_min=float(stranger_raw.get("r_min", 0.02)),
            r_max=float(stranger_raw.get("r_max", 0.20)),
            trust_decay_per_step=float(stranger_raw.get("trust_decay_per_step", 0.005)),
            harm_threshold=float(stranger_raw.get("harm_threshold", 0.60)),
            allowed_locations=tuple(str(loc) for loc in allowed_locs_raw),
        ),
        calibration=CalibrationConfig(
            target_arl0_steps=(
                None
                if cal_raw["target_arl0_steps"] is None
                else int(cal_raw["target_arl0_steps"])
            ),
            n_runs=int(cal_raw["n_runs"]),
        ),
        clock=clock_cfg,
        locations=locations_cfg,
        routine=routine_cfg,
        known_individuals=known_cfg,
        trust=trust_cfg,
        recording=rec_cfg,
    )
