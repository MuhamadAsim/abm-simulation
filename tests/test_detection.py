"""Tests for pure Python/NumPy AnomalyDetector, EWMA behavior, and G->Y->R detection."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from cpabm.baseline.baseline import BaselineTracker
from cpabm.baseline.context import ContextKey
from cpabm.config import AppConfig, DetectionConfig, DetectionWeightsConfig, load_config
from cpabm.control.commands import ForceNextLocation, QueuedCommand, SetDwell, SpawnStranger
from cpabm.detection.detector import AnomalyDetector, Observation
from cpabm.detection.deviation import compute_z_score, normalize_deviation
from cpabm.detection.thresholds import AlertLevel
from cpabm.model import ChildProtectionModel, run_headless
from cpabm.scenarios.park import ParkTippingPointRule
from cpabm.scenarios.school import SchoolTippingPointRule


def _make_detector(
    *,
    threshold_yellow: float | None = 0.25,
    threshold_red: float | None = 0.55,
    red_n: int = 2,
    ewma_lambda: float = 0.25,
    cooldown_steps: int = 3,
) -> AnomalyDetector:
    baseline = BaselineTracker(
        alpha_default=0.05,
        alpha_risk_factors=0.01,
        freeze_on_alert=True,
        min_samples=10,
        min_std=0.01,
    )
    det_cfg = DetectionConfig(
        ewma_lambda=ewma_lambda,
        threshold_yellow=threshold_yellow,
        threshold_red=threshold_red,
        weights=DetectionWeightsConfig(0.25, 0.25, 0.25, 0.25),
        red_requires_n_components_above_p95=red_n,
        sigmoid_scale=1.0,
    )
    return AnomalyDetector(baseline=baseline, config=det_cfg, cooldown_steps=cooldown_steps)


def test_cold_start_reports_insufficient_baseline_without_alarm() -> None:
    """During cold start, detector reports insufficient baseline and stays GREEN."""
    detector = _make_detector()
    ctx = ContextKey("morning", "weekday", "term")
    res = detector.process_step(
        Observation(
            step=0,
            context=ctx,
            factors={
                "duration": 60.0,
                "trust_network": 0.9,
                "stranger_proximity": 0.0,
                "co_occurrence": 1.0,
            },
            is_burn_in=False,
        )
    )
    assert res.alert_level == AlertLevel.GREEN
    assert len(res.insufficient_factors) == 4
    assert any("insufficient baseline" in r for r in res.reasons)


def test_sustained_shift_raises_state_single_spike_does_not() -> None:
    """Single-step spike stays GREEN under EWMA; sustained shift escalates G -> Y -> R."""
    detector = _make_detector(
        threshold_yellow=0.45, threshold_red=0.65, ewma_lambda=0.20, cooldown_steps=3
    )
    ctx = ContextKey("afternoon", "weekday", "term")
    rng = np.random.default_rng(11)

    for step_idx in range(60):
        detector.process_step(
            Observation(
                step=step_idx,
                context=ctx,
                factors={
                    "duration": float(rng.normal(60.0, 5.0)),
                    "trust_network": float(rng.normal(0.85, 0.02)),
                    "stranger_proximity": 0.0,
                    "co_occurrence": float(rng.normal(1.0, 0.2)),
                },
                is_burn_in=True,
            )
        )

    # Single spike across all factors -> EWMA rises slightly but stays below thresholds
    spike_res = detector.process_step(
        Observation(
            step=60,
            context=ctx,
            factors={
                "duration": 250.0,
                "trust_network": 0.1,
                "stranger_proximity": 1.0,
                "co_occurrence": 4.0,
            },
            is_burn_in=False,
        )
    )
    assert spike_res.alert_level == AlertLevel.GREEN

    # Return to normal for a few steps, then apply sustained anomaly shift
    for s in range(61, 70):
        detector.process_step(
            Observation(
                step=s,
                context=ctx,
                factors={
                    "duration": 60.0,
                    "trust_network": 0.85,
                    "stranger_proximity": 0.0,
                    "co_occurrence": 1.0,
                },
                is_burn_in=False,
            )
        )

    states: list[AlertLevel] = []
    for s in range(70, 82):
        res = detector.process_step(
            Observation(
                step=s,
                context=ctx,
                factors={
                    "duration": 260.0,
                    "trust_network": 0.1,
                    "stranger_proximity": 1.0,
                    "co_occurrence": 4.0,
                },
                is_burn_in=False,
                metadata={"stranger_in_proximity": True},
            )
        )
        states.append(res.alert_level)

    assert AlertLevel.YELLOW in states
    assert AlertLevel.RED in states
    assert states.index(AlertLevel.YELLOW) < states.index(AlertLevel.RED)
    assert detector.baseline.is_frozen is True

    # Cooldown green steps unfreeze baseline
    for s in range(82, 105):
        res = detector.process_step(
            Observation(
                step=s,
                context=ctx,
                factors={
                    "duration": 60.0,
                    "trust_network": 0.85,
                    "stranger_proximity": 0.0,
                    "co_occurrence": 1.0,
                },
                is_burn_in=False,
            )
        )
    assert res.alert_level == AlertLevel.GREEN
    assert detector.baseline.is_frozen is False


def test_red_withheld_without_enough_components_above_p95() -> None:
    """EWMA > threshold_red stays YELLOW when < red_requires_n_components_above_p95."""
    detector = _make_detector(threshold_yellow=0.10, threshold_red=0.15, red_n=3, ewma_lambda=0.5)
    ctx = ContextKey("morning", "weekday", "term")
    for s in range(40):
        detector.process_step(
            Observation(
                step=s,
                context=ctx,
                factors={
                    "duration": 60.0 + (s % 3),
                    "trust_network": 0.85,
                    "stranger_proximity": 0.0,
                    "co_occurrence": 1.0,
                },
                is_burn_in=True,
            )
        )

    # Shift only 1 factor strongly for 2 steps; EWMA passes 0.15 but only 1 component > p95 (< 3)
    for s in (40, 41):
        res = detector.process_step(
            Observation(
                step=s,
                context=ctx,
                factors={
                    "duration": 60.0,
                    "trust_network": 0.85,
                    "stranger_proximity": 1.0,
                    "co_occurrence": 1.0,
                },
                is_burn_in=False,
            )
        )
    assert res.ewma_value > 0.15
    assert res.alert_level == AlertLevel.YELLOW
    assert any("red withheld" in r for r in res.reasons)


def test_school_and_park_tipping_point_rules() -> None:
    """Verify SchoolTippingPointRule and ParkTippingPointRule trigger under conditions."""
    school_rule = SchoolTippingPointRule()
    trig, reason = school_rule.evaluate(
        ewma_value=0.6,
        threshold_yellow=0.3,
        threshold_red=0.5,
        metadata={"stranger_colocated_at_school": True, "teacher_trust_increased": False},
    )
    assert trig is True and reason is not None

    trig_false, _ = school_rule.evaluate(
        ewma_value=0.6,
        threshold_yellow=0.3,
        threshold_red=0.5,
        metadata={"stranger_colocated_at_school": True, "teacher_trust_increased": True},
    )
    assert trig_false is False

    park_rule = ParkTippingPointRule(growth_rate_ewma_limit=0.005)
    p_trig, p_reason = park_rule.evaluate(
        ewma_value=0.2,
        threshold_yellow=0.3,
        threshold_red=0.5,
        metadata={
            "child_at_park": True,
            "stranger_growth_rate_ewma": 0.02,
            "park_trust": 0.60,
            "median_location_trust": 0.85,
        },
    )
    assert p_trig is True and p_reason is not None


def test_headless_scripted_stranger_shows_green_yellow_red(
    default_config: AppConfig,
    tmp_path: Path,
) -> None:
    """Headless run with provisional thresholds and scripted stranger escalates G -> Y -> R."""
    burn_in = default_config.simulation.burn_in_steps
    total_steps = burn_in + 120
    cfg = replace(
        default_config,
        simulation=replace(default_config.simulation, run_steps=total_steps),
    )
    scripted: dict[int, list[QueuedCommand]] = {
        burn_in + 2: [
            QueuedCommand(
                ForceNextLocation(agent_id="child", location="park", at_step=burn_in + 2),
                source="scenario",
            ),
            QueuedCommand(
                SetDwell(location="park", minutes=240, mode="set_once"),
                source="scenario",
            ),
            QueuedCommand(
                SpawnStranger(location="park", aggression=0.95, initial_trust=0.05),
                source="scenario",
            ),
        ],
    }

    model, run_dir = run_headless(
        cfg,
        steps=total_steps,
        scripted_commands=scripted,
        output_base_dir=tmp_path,
    )

    assert model.detector.thresholds_status == "provisional"
    assert model.detector.threshold_yellow is not None
    assert model.detector.threshold_red is not None

    live_states = [
        res.alert_level
        for res in model.detection_history
        if res.step >= cfg.simulation.burn_in_steps
    ]
    assert AlertLevel.GREEN in live_states
    assert AlertLevel.YELLOW in live_states
    assert AlertLevel.RED in live_states
    assert live_states.index(AlertLevel.GREEN) < live_states.index(AlertLevel.YELLOW)
    assert live_states.index(AlertLevel.YELLOW) < live_states.index(AlertLevel.RED)

    alerts_table = pq.read_table(run_dir / "alerts.parquet")
    assert alerts_table.num_rows >= 2
    baseline_table = pq.read_table(run_dir / "baseline_snapshots.parquet")
    assert baseline_table.num_rows > 0


def test_z_score_uses_pre_update_baseline() -> None:
    """Detector computes z-score and normalized deviation BEFORE updating baseline."""
    detector = _make_detector(threshold_yellow=0.9, threshold_red=0.95)
    ctx = ContextKey("morning", "weekday", "term")

    # Warm up baseline with exact mean=50.0, var=0.0 (std floored to min_std=0.01)
    for step_idx in range(15):
        detector.process_step(
            Observation(
                step=step_idx,
                context=ctx,
                factors={
                    "duration": 50.0,
                    "trust_network": 0.9,
                    "stranger_proximity": 0.0,
                    "co_occurrence": 1.0,
                },
                is_burn_in=True,
            )
        )

    pre_stats = detector.baseline.get_exact_stats("duration", ctx)
    assert pre_stats is not None
    pre_mean = pre_stats.mean
    pre_std = pre_stats.safe_std(detector.baseline.min_std)
    expected_z = compute_z_score(55.0, pre_mean, pre_std, detector.baseline.min_std)
    expected_dev = normalize_deviation(expected_z, sigmoid_scale=1.0, direction="upper")

    res = detector.process_step(
        Observation(
            step=15,
            context=ctx,
            factors={
                "duration": 55.0,
                "trust_network": 0.9,
                "stranger_proximity": 0.0,
                "co_occurrence": 1.0,
            },
            is_burn_in=False,
        )
    )
    assert res.normalized_deviations["duration"] == expected_dev
    post_stats = detector.baseline.get_exact_stats("duration", ctx)
    assert post_stats is not None
    assert post_stats.mean > pre_mean


def test_directional_deviation_upper_lower_both() -> None:
    """Upper ignores negative z, lower ignores positive z, both responds symmetrically."""
    assert normalize_deviation(-3.0, direction="upper") == 0.0
    assert normalize_deviation(3.0, direction="upper") > 0.8
    assert normalize_deviation(3.0, direction="lower") == 0.0
    assert normalize_deviation(-3.0, direction="lower") > 0.8
    assert normalize_deviation(-3.0, direction="both") == normalize_deviation(3.0, direction="both")

    detector = _make_detector()
    ctx = ContextKey("afternoon", "weekday", "term")
    for s in range(20):
        detector.process_step(
            Observation(
                step=s,
                context=ctx,
                factors={
                    "duration": 100.0 + (s % 2),
                    "trust_network": 0.80 + 0.01 * (s % 2),
                    "stranger_proximity": 0.0,
                    "co_occurrence": 1.0 + 0.1 * (s % 2),
                },
                is_burn_in=True,
            )
        )

    # Shorter duration (z < 0) and higher trust (z > 0) must yield 0 deviation
    benign_res = detector.process_step(
        Observation(
            step=20,
            context=ctx,
            factors={
                "duration": 20.0,
                "trust_network": 0.99,
                "stranger_proximity": 0.0,
                "co_occurrence": 1.0,
            },
            is_burn_in=False,
        )
    )
    assert benign_res.normalized_deviations["duration"] == 0.0
    assert benign_res.normalized_deviations["trust_network"] == 0.0


def test_detector_uses_context_fallback_for_sparse_context() -> None:
    """Sparse exact context (< min_samples) falls back to coarser parent in detector."""
    detector = _make_detector()
    term_ctx = ContextKey("morning", "weekday", "term")
    sparse_holiday_ctx = ContextKey("morning", "weekday", "holiday")

    for s in range(25):
        detector.process_step(
            Observation(
                step=s,
                context=term_ctx,
                factors={
                    "duration": 60.0,
                    "trust_network": 0.9,
                    "stranger_proximity": 0.0,
                    "co_occurrence": 1.0,
                },
                is_burn_in=True,
            )
        )

    # Sparse holiday context has only 2 samples (< min_samples=10)
    for s in range(25, 27):
        detector.process_step(
            Observation(
                step=s,
                context=sparse_holiday_ctx,
                factors={
                    "duration": 60.0,
                    "trust_network": 0.9,
                    "stranger_proximity": 0.0,
                    "co_occurrence": 1.0,
                },
                is_burn_in=True,
            )
        )

    res = detector.process_step(
        Observation(
            step=27,
            context=sparse_holiday_ctx,
            factors={
                "duration": 180.0,
                "trust_network": 0.9,
                "stranger_proximity": 0.0,
                "co_occurrence": 1.0,
            },
            is_burn_in=False,
        )
    )
    assert res.insufficient_factors == []
    assert res.fallback_levels["duration"] == "drop_season"
    assert res.normalized_deviations["duration"] > 0.9


def test_no_stranger_before_burn_in_ends_and_thresholds_use_burn_in_only(
    project_root: Path,
) -> None:
    """No stranger exists before burn-in ends; p95 & provisional thresholds freeze at burn-in."""
    school_cfg = load_config(project_root / "configs" / "school_scenario.yaml")
    park_cfg = load_config(project_root / "configs" / "park_scenario.yaml")
    assert school_cfg.stranger.introduction_step is not None
    assert park_cfg.stranger.introduction_step is not None
    assert school_cfg.stranger.introduction_step >= school_cfg.simulation.burn_in_steps
    assert park_cfg.stranger.introduction_step >= park_cfg.simulation.burn_in_steps

    # Run school scenario through burn-in + 20 live steps
    burn_in = school_cfg.simulation.burn_in_steps
    model = ChildProtectionModel(school_cfg, np.random.default_rng(school_cfg.simulation.seed))
    for step_idx in range(burn_in):
        model.step()
        assert len(model.strangers) == 0, f"Stranger existed during burn-in at step {step_idx}"

    assert len(model.detector._burn_in_ewma_history) == burn_in
    # First live step finalizes burn-in and spawns school scenario stranger
    model.step()
    assert len(model.strangers) == 1
    assert len(model.detector._burn_in_ewma_history) == burn_in
    p95_at_end_of_burn_in = dict(model.detector.component_p95)
    y_at_end_of_burn_in = model.detector.threshold_yellow
    r_at_end_of_burn_in = model.detector.threshold_red

    for _ in range(20):
        model.step()

    # Live steps must NOT alter burn-in p95 or provisional thresholds
    assert len(model.detector._burn_in_ewma_history) == burn_in
    assert model.detector.component_p95 == p95_at_end_of_burn_in
    assert model.detector.threshold_yellow == y_at_end_of_burn_in
    assert model.detector.threshold_red == r_at_end_of_burn_in
