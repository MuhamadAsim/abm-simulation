"""Tests for pure Python/NumPy AnomalyDetector, EWMA behavior, and G->Y->R detection."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from cpabm.baseline.baseline import BaselineTracker
from cpabm.baseline.context import ContextKey
from cpabm.config import AppConfig, DetectionConfig, DetectionWeightsConfig
from cpabm.control.commands import ForceNextLocation, QueuedCommand, SetDwell, SpawnStranger
from cpabm.detection.detector import AnomalyDetector, Observation
from cpabm.detection.thresholds import AlertLevel
from cpabm.model import run_headless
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

    # Shift only 1 factor strongly; composite EWMA passes 0.15 but only 1 component > p95 (< 3)
    res = detector.process_step(
        Observation(
            step=40,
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
