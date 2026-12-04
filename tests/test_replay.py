"""Replay determinism and control-plane invariance tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cpabm.config import AppConfig
from cpabm.control.commands import (
    ForceNextLocation,
    Pause,
    QueuedCommand,
    RemoveAgent,
    Resume,
    SetAggression,
    SetContext,
    SetDwell,
    SetSpeed,
    SetTrust,
    SpawnStranger,
)
from cpabm.model import ChildProtectionModel
from cpabm.recording.replay import load_events, replay_run


def test_replay_determinism_with_mixed_commands_and_ui_timing(
    default_config: AppConfig,
    tmp_path: Path,
) -> None:
    """Replaying config_snapshot + events.jsonl produces identical steps.parquet & events.jsonl."""
    rng = np.random.default_rng(default_config.simulation.seed)
    model = ChildProtectionModel(
        config=default_config,
        rng=rng,
        record_to_disk=True,
        output_base_dir=tmp_path,
    )
    assert model.run_recorder is not None
    run_dir = model.run_recorder.run_dir

    scripted: dict[int, list[QueuedCommand]] = {
        2: [
            QueuedCommand(
                SetDwell(location="home", minutes=10, mode="extend_current"), source="ui"
            ),
            QueuedCommand(SpawnStranger(location="park", aggression=0.6), source="scenario"),
        ],
        10: [
            QueuedCommand(SetAggression(agent_id="stranger_1", aggression=0.9), source="ui"),
            QueuedCommand(ForceNextLocation(agent_id="child", location="park"), source="ui"),
        ],
        15: [
            # Invalid command should be rejected and still replay deterministically
            QueuedCommand(SetTrust(agent_id="parent", value=1.8), source="ui"),
            QueuedCommand(
                SetContext(term_or_holiday="holiday", day_type="weekend"), source="script"
            ),
        ],
        22: [
            QueuedCommand(SetContext(clear=True), source="script"),
        ],
        25: [
            QueuedCommand(RemoveAgent(agent_id="stranger_1"), source="ui"),
        ],
    }

    try:
        for step_idx in range(40):
            if step_idx in (3, 17, 28):
                model.enqueue_command(Pause())
                model.enqueue_command(SetSpeed(steps_per_second=10.0))
                model.enqueue_command(Resume())
            for item in scripted.get(step_idx, ()):
                model.enqueue_command(
                    item.command,
                    source=item.source,
                    ground_truth_label=item.ground_truth_label,
                )
            model.step()
    finally:
        model.close()

    result = replay_run(run_dir, verify=True)
    assert result.matches is True
    assert result.events_match is True
    assert result.n_steps == 40


def test_random_control_plane_calls_preserve_steps_and_events(
    default_config: AppConfig,
    tmp_path: Path,
) -> None:
    """Random Pause/Resume/SetSpeed calls yield identical steps.parquet and events.jsonl."""
    scripted: dict[int, list[QueuedCommand]] = {
        5: [QueuedCommand(SpawnStranger(location="park", aggression=0.7), source="scenario")],
        12: [QueuedCommand(SetContext(term_or_holiday="holiday"), source="ui")],
        20: [QueuedCommand(ForceNextLocation(agent_id="child", location="park"), source="ui")],
    }

    # Baseline run without any control-plane calls
    m_clean = ChildProtectionModel(
        config=default_config,
        rng=np.random.default_rng(default_config.simulation.seed),
        record_to_disk=True,
        output_base_dir=tmp_path,
    )
    assert m_clean.run_recorder is not None
    dir_clean = m_clean.run_recorder.run_dir
    try:
        for step_idx in range(60):
            for item in scripted.get(step_idx, ()):
                m_clean.enqueue_command(item.command, source=item.source)
            m_clean.step()
    finally:
        m_clean.close()

    # Run with random Pause/Resume/SetSpeed calls driven by an independent UI RNG
    ui_rng = np.random.default_rng(999)
    m_ui = ChildProtectionModel(
        config=default_config,
        rng=np.random.default_rng(default_config.simulation.seed),
        record_to_disk=True,
        output_base_dir=tmp_path,
    )
    assert m_ui.run_recorder is not None
    dir_ui = m_ui.run_recorder.run_dir
    try:
        for step_idx in range(60):
            for _ in range(int(ui_rng.integers(0, 4))):
                action = int(ui_rng.integers(0, 3))
                if action == 0:
                    m_ui.enqueue_command(Pause())
                elif action == 1:
                    m_ui.enqueue_command(Resume())
                else:
                    speed = float(ui_rng.uniform(0.5, 20.0))
                    m_ui.enqueue_command(SetSpeed(steps_per_second=speed))
            for item in scripted.get(step_idx, ()):
                m_ui.enqueue_command(item.command, source=item.source)
            m_ui.step()
    finally:
        m_ui.close()

    df_clean = pd.read_parquet(dir_clean / "steps.parquet")
    df_ui = pd.read_parquet(dir_ui / "steps.parquet")
    pd.testing.assert_frame_equal(df_clean, df_ui)

    events_clean = load_events(dir_clean / "events.jsonl")
    events_ui = load_events(dir_ui / "events.jsonl")
    assert events_clean == events_ui
