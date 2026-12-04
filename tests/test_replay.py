"""Replay determinism tests verifying config + seed + events.jsonl reproduces steps.parquet."""

from __future__ import annotations

from pathlib import Path

import numpy as np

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
from cpabm.recording.replay import replay_run


def test_replay_determinism_with_mixed_commands_and_ui_timing(
    default_config: AppConfig,
    tmp_path: Path,
) -> None:
    """Replaying config_snapshot + events.jsonl produces identical steps.parquet."""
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
            QueuedCommand(SetContext(term_or_holiday="holiday"), source="script"),
        ],
        25: [
            QueuedCommand(RemoveAgent(agent_id="stranger_1"), source="ui"),
        ],
    }

    try:
        for step_idx in range(40):
            # Interleave arbitrary UI control-plane actions to confirm zero RNG impact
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
    assert result.n_steps == 40
