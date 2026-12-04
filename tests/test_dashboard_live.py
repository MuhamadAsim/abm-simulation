"""Tests for Checkpoint E live dashboard controller, charts, ring buffer, and Solara UI."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import pytest
import reacton

from cpabm.config import AppConfig
from cpabm.control.commands import (
    ForceNextLocation,
    RemoveAgent,
    SetAggression,
    SetContext,
    SetDwell,
    SetTrust,
    SpawnStranger,
)
from cpabm.dashboard import app as dashboard_app
from cpabm.dashboard.charts import (
    build_components_chart,
    build_dwell_chart,
    build_ewma_chart,
    build_trust_chart,
    build_trust_graph_figure,
    build_world_figure,
)
from cpabm.dashboard.state import LiveDashboardController, RingBuffer


def test_ring_buffer_and_stacked_ewma_identity(default_config: AppConfig) -> None:
    """Ring buffer enforces capacity and stacked component EWMAs sum exactly to EWMA."""
    cfg = replace(
        default_config,
        simulation=replace(default_config.simulation, burn_in_steps=20, run_steps=40),
    )
    ctrl = LiveDashboardController(config=cfg, buffer_capacity=15)
    ctrl.step_many(30)

    assert len(ctrl.ring_buffer) == 15
    tail = ctrl.ring_buffer.tail(10)
    assert len(tail) == 10
    assert tail[-1].step == 29

    for sample in tail:
        stacked_sum = (
            sample.ewma_comp_duration
            + sample.ewma_comp_trust_network
            + sample.ewma_comp_stranger_proximity
            + sample.ewma_comp_co_occurrence
        )
        assert stacked_sum == pytest.approx(sample.ewma, abs=1e-9)

    buf = RingBuffer(capacity=5)
    assert buf.tail(10) == []


def test_live_controller_commands_play_pause_and_charts(
    default_config: AppConfig,
    project_root: Path,
) -> None:
    """Live controller runs commands, play/pause/reset, and renders all 6 figures cleanly."""
    cfg = replace(
        default_config,
        simulation=replace(default_config.simulation, burn_in_steps=25, run_steps=60),
    )
    ctrl = LiveDashboardController(config=cfg)

    # Empty state snapshot & charts render cleanly
    empty_snap = ctrl.get_snapshot()
    assert build_world_figure(empty_snap) is not None
    assert build_trust_graph_figure(empty_snap) is not None
    assert build_ewma_chart(empty_snap.chart_samples, empty_snap.event_rows) is not None
    assert build_components_chart(empty_snap.chart_samples) is not None
    assert build_trust_chart(empty_snap.chart_samples) is not None
    assert build_dwell_chart(empty_snap.chart_samples) is not None

    ctrl.step_many(30)
    ctrl.send_command(ForceNextLocation(agent_id="child", location="park", at_step=30))
    ctrl.send_command(SpawnStranger(location="park", aggression=0.9, initial_trust=0.1))
    ctrl.step_once()
    assert ctrl.get_snapshot().latest_toast_ok is True

    ctrl.send_command(SetAggression(agent_id="stranger_1", aggression=0.95))
    ctrl.send_command(SetDwell(location="park", minutes=30, mode="extend_current"))
    ctrl.send_command(SetTrust(agent_id="stranger_1", value=0.45))
    ctrl.send_command(SetContext(term_or_holiday="holiday"))
    ctrl.step_many(5)

    snap = ctrl.get_snapshot(window_size=50)
    assert snap.step == 36
    assert "stranger_1" in snap.stranger_ids
    assert snap.stranger_trust > 0.0
    assert isinstance(snap.stranger_in_proximity, bool)
    assert not snap.baseline_table.empty

    # Invalid command produces rejection toast
    ctrl.send_command(SetTrust(agent_id="parent", value=2.5))
    ctrl.step_once()
    bad_snap = ctrl.get_snapshot()
    assert bad_snap.latest_toast_ok is False

    # Populated charts render cleanly (including stackplot collections and twinx)
    ewma_fig = build_ewma_chart(bad_snap.chart_samples, bad_snap.event_rows)
    assert len(ewma_fig.axes[0].collections) >= 4  # stackplot creates 4 PolyCollections
    trust_fig = build_trust_chart(bad_snap.chart_samples)
    assert len(trust_fig.axes) == 2  # primary trust axis + twinx growth rate axis
    assert build_world_figure(bad_snap) is not None
    assert build_trust_graph_figure(bad_snap) is not None
    assert build_components_chart(bad_snap.chart_samples) is not None
    assert build_dwell_chart(bad_snap.chart_samples) is not None

    # Play / pause background thread
    ctrl.set_speed(40.0)
    ctrl.play()
    time.sleep(0.15)
    ctrl.pause()
    ctrl.stop()
    assert ctrl.get_snapshot().step > 37

    # RemoveAgent & Reset
    ctrl.send_command(RemoveAgent(agent_id="stranger_1"))
    ctrl.step_once()
    assert "stranger_1" not in ctrl.get_snapshot().stranger_ids

    ctrl.reset(config_path=project_root / "configs" / "park_scenario.yaml", seed=99)
    reset_snap = ctrl.get_snapshot()
    assert reset_snap.step == 0
    assert reset_snap.seed == 99
    assert reset_snap.scenario_name == "park"


def test_solara_live_page_renders_with_reacton(
    default_config: AppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Solara Page component builds a valid Reacton element tree without errors."""
    cfg = replace(
        default_config,
        simulation=replace(default_config.simulation, burn_in_steps=15, run_steps=30),
    )
    ctrl = LiveDashboardController(config=cfg)
    ctrl.step_many(10)
    monkeypatch.setattr(dashboard_app, "_CONTROLLER_SINGLETON", ctrl)

    _, rc = reacton.render(dashboard_app.Page())
    assert rc is not None
