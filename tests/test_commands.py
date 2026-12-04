"""Tests for commands, validation/rejection, ground truth labels, and step-boundary execution."""

from __future__ import annotations

import numpy as np

from cpabm.config import AppConfig
from cpabm.control.commands import (
    ForceNextLocation,
    Pause,
    RemoveAgent,
    Resume,
    SetAggression,
    SetContext,
    SetDwell,
    SetSpeed,
    SetTrust,
    SpawnStranger,
)
from cpabm.environment.clock import DayType, Season
from cpabm.model import ChildProtectionModel


def test_commands_only_apply_at_start_of_step(
    default_config: AppConfig,
    seeded_rng: np.random.Generator,
) -> None:
    """Enqueued simulation commands do not mutate state until the next step starts."""
    model = ChildProtectionModel(config=default_config, rng=seeded_rng)
    model.enqueue_command(SpawnStranger(location="park", aggression=0.8), source="ui")

    assert len(model.strangers) == 0
    assert model.command_queue.pending_count() == 1

    model.step()
    assert len(model.strangers) == 1
    assert model.command_queue.pending_count() == 0
    assert model.command_results[-1].status == "applied"


def test_set_dwell_extend_current_exact_minutes(
    default_config: AppConfig,
    seeded_rng: np.random.Generator,
) -> None:
    """SetDwell(extend_current) extends child's current planned dwell rounded to step size."""
    model = ChildProtectionModel(config=default_config, rng=seeded_rng)
    initial_dwell = model.child.planned_dwell
    loc = model.child.location_name

    # 13 minutes rounds to 15 minutes with step_minutes=5
    model.enqueue_command(
        SetDwell(location=loc, minutes=13, mode="extend_current"),
        source="ui",
    )
    model.step()

    assert model.child.planned_dwell == initial_dwell + 15
    assert model.event_log[-1]["ground_truth_label"] == "benign_perturbation"


def test_set_dwell_once_and_persistent(
    default_config: AppConfig,
    seeded_rng: np.random.Generator,
) -> None:
    """SetDwell set_once and set_persistent apply to subsequent visits."""
    model = ChildProtectionModel(config=default_config, rng=seeded_rng)
    model.enqueue_command(SetDwell(location="park", minutes=45, mode="set_once"), source="script")
    model.enqueue_command(
        SetDwell(location="school", minutes=300, mode="set_persistent"), source="script"
    )
    model.step()

    assert model.child._sample_dwell("park") == 45
    # set_once should be consumed after one visit sample
    assert "park" not in model.child._dwell_once_overrides
    assert model.child._sample_dwell("school") == 300
    assert model.child._sample_dwell("school") == 300


def test_force_next_location_at_step_and_next_decision(
    default_config: AppConfig,
    seeded_rng: np.random.Generator,
) -> None:
    """ForceNextLocation moves the specified agent at the exact scheduled step."""
    model = ChildProtectionModel(config=default_config, rng=seeded_rng)
    model.enqueue_command(
        ForceNextLocation(agent_id="child", location="park", at_step=3),
        source="script",
    )
    model.enqueue_command(
        ForceNextLocation(agent_id="parent", location="park", at_step=4),
        source="script",
    )

    for _ in range(3):
        model.step()
    assert model.child.location_name == "home"

    # Step 3 executes -> child moves to park
    model.step()
    assert model.child.location_name == "park"
    assert model.child.last_move_forced is True

    # Step 4 executes -> parent moves to park
    model.step()
    assert model.known_individuals["parent"].location_name == "park"


def test_set_aggression_changes_stranger_trust_growth_rate(
    default_config: AppConfig,
) -> None:
    """SetAggression alters stranger logistic trust growth rate starting the next step."""
    rng_low = np.random.default_rng(123)
    m_low = ChildProtectionModel(config=default_config, rng=rng_low)
    m_low.enqueue_command(SpawnStranger(location="park", aggression=0.1, initial_trust=0.2))
    m_low.enqueue_command(ForceNextLocation(agent_id="child", location="park", at_step=0))
    m_low.step()
    # Ensure in proximity for deterministic rate comparison
    m_low.strangers["stranger_1"].in_proximity = True
    m_low.enqueue_command(SetAggression(agent_id="stranger_1", aggression=0.1))
    m_low.step()
    rate_low = m_low.trust_network.trust_growth_rate("stranger_1")

    rng_high = np.random.default_rng(123)
    m_high = ChildProtectionModel(config=default_config, rng=rng_high)
    m_high.enqueue_command(SpawnStranger(location="park", aggression=0.1, initial_trust=0.2))
    m_high.enqueue_command(ForceNextLocation(agent_id="child", location="park", at_step=0))
    m_high.step()
    m_high.strangers["stranger_1"].in_proximity = True
    m_high.enqueue_command(SetAggression(agent_id="stranger_1", aggression=0.95))
    m_high.step()
    rate_high = m_high.trust_network.trust_growth_rate("stranger_1")

    assert rate_high > rate_low


def test_set_trust_remove_agent_and_set_context(
    default_config: AppConfig,
    seeded_rng: np.random.Generator,
) -> None:
    """SetTrust, RemoveAgent, and SetContext mutate state accurately on step start."""
    model = ChildProtectionModel(config=default_config, rng=seeded_rng)
    model.enqueue_command(SpawnStranger(location="park", aggression=0.5))
    model.step()

    model.enqueue_command(SetTrust(agent_id="stranger_1", value=0.42))
    model.enqueue_command(SetContext(term_or_holiday="holiday", day_type="weekend"))
    model.step()

    assert model.trust_network.get_trust("child", "stranger_1") > 0.40
    t_state = model.clock.time_at(model.current_step)
    assert t_state.season == Season.HOLIDAY
    assert t_state.day_type == DayType.WEEKEND

    model.enqueue_command(RemoveAgent(agent_id="stranger_1"))
    model.step()
    assert "stranger_1" not in model.strangers
    assert not model.locations["park"].has_occupant("stranger_1")


def test_invalid_commands_are_rejected_and_logged(
    default_config: AppConfig,
    seeded_rng: np.random.Generator,
) -> None:
    """Invalid commands are rejected cleanly with error messages and do not crash or clamp."""
    model = ChildProtectionModel(config=default_config, rng=seeded_rng)
    initial_parent_trust = model.trust_network.get_trust("child", "parent")

    invalid_cmds = [
        SpawnStranger(location="unknown_place", aggression=0.5),
        SpawnStranger(location="park", aggression=1.5),
        SpawnStranger(location="park", aggression=0.5, initial_trust=-0.1),
        SetAggression(agent_id="child", aggression=0.5),
        SetAggression(agent_id="nobody", aggression=0.5),
        SetAggression(agent_id="parent", aggression=2.0),
        SetDwell(location="mars", minutes=30, mode="set_once"),
        SetDwell(location="park", minutes=-10, mode="set_once"),
        SetDwell(location="park", minutes=15, mode="extend_current"),  # child is at home
        ForceNextLocation(agent_id="unknown", location="park"),
        ForceNextLocation(agent_id="child", location="work"),
        SetTrust(agent_id="parent", value=1.5),  # must reject, not silently clamp
        SetTrust(agent_id="child", value=0.5),
        RemoveAgent(agent_id="child"),
        RemoveAgent(agent_id="nonexistent"),
        SetContext(term_or_holiday="summer"),
    ]
    for cmd in invalid_cmds:
        model.enqueue_command(cmd, source="ui")

    model.step()

    assert len(model.command_results) == len(invalid_cmds)
    assert all(res.status == "rejected" for res in model.command_results)
    assert all(res.message != "" for res in model.command_results)
    assert all(entry["status"] == "rejected" for entry in model.event_log)
    assert model.trust_network.get_trust("child", "parent") == (
        initial_parent_trust + model.known_individuals["parent"].trust_drift_per_step
    )


def test_control_plane_commands_not_in_event_log(
    default_config: AppConfig,
    seeded_rng: np.random.Generator,
) -> None:
    """Pause, Resume, and SetSpeed update control state and ui_actions, not events.jsonl."""
    model = ChildProtectionModel(config=default_config, rng=seeded_rng)
    r1 = model.enqueue_command(Pause())
    r2 = model.enqueue_command(SetSpeed(steps_per_second=12.0))
    r3 = model.enqueue_command(Resume())
    r_bad = model.enqueue_command(SetSpeed(steps_per_second=0.0))

    assert r1 is not None and r1.status == "applied"
    assert r2 is not None and r2.status == "applied"
    assert r3 is not None and r3.status == "applied"
    assert r_bad is not None and r_bad.status == "rejected"
    assert model.paused is False
    assert model.speed_steps_per_second == 12.0
    assert len(model.ui_actions) == 4
    assert len(model.event_log) == 0


def test_force_next_location_at_step_equal_current_accepted(
    default_config: AppConfig,
    seeded_rng: np.random.Generator,
) -> None:
    """ForceNextLocation with at_step == current_step is accepted and executes immediately."""
    model = ChildProtectionModel(config=default_config, rng=seeded_rng)
    model.step()  # current_step becomes 1
    model.enqueue_command(
        ForceNextLocation(agent_id="child", location="park", at_step=model.current_step),
        source="ui",
    )
    model.step()
    assert model.command_results[-1].status == "applied"
    assert model.child.location_name == "park"


def test_harm_event_labeling_strict_rules(
    default_config: AppConfig,
    seeded_rng: np.random.Generator,
) -> None:
    """SetDwell/ForceNextLocation near stranger -> benign_perturbation + near_stranger=True;
    harm_event only on harm_threshold crossing or forced departure with stranger."""
    model = ChildProtectionModel(config=default_config, rng=seeded_rng)
    model.enqueue_command(ForceNextLocation(agent_id="child", location="park", at_step=0))
    model.enqueue_command(SpawnStranger(location="park", aggression=0.95, initial_trust=0.58))
    model.step()

    model.strangers["stranger_1"].in_proximity = True
    model.enqueue_command(SetDwell(location="park", minutes=10, mode="extend_current"))
    model.enqueue_command(ForceNextLocation(agent_id="child", location="school", at_step=2))
    model.step()  # step 1: trust grows past 0.60 at park
    model.step()  # step 2: child forced to school near stranger

    set_dwell_ev = [e for e in model.event_log if e.get("command_type") == "SetDwell"][-1]
    assert set_dwell_ev["ground_truth_label"] == "benign_perturbation"
    assert set_dwell_ev["near_stranger"] is True

    force_ev = [e for e in model.event_log if e.get("command_type") == "ForceNextLocation"][-1]
    assert force_ev["ground_truth_label"] == "benign_perturbation"
    assert force_ev["near_stranger"] is True

    # Harm threshold crossing emits harm_event
    harm_events = [e for e in model.event_log if e["ground_truth_label"] == "harm_event"]
    assert any(e["event_type"] == "harm_threshold_crossed" for e in harm_events)

    # Child forced to leave WITH a stranger (both forced to same destination) -> harm_event
    model.enqueue_command(ForceNextLocation(agent_id="child", location="park"))
    model.enqueue_command(ForceNextLocation(agent_id="stranger_1", location="park"))
    model.step()
    child_with_stranger_ev = [
        e
        for e in model.event_log
        if e.get("command_type") == "ForceNextLocation" and e["params"]["agent_id"] == "child"
    ][-1]
    assert child_with_stranger_ev["ground_truth_label"] == "harm_event"
