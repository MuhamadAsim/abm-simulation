"""Deterministic replay of a persisted run from config_snapshot.yaml and events.jsonl."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cpabm.config import load_config
from cpabm.control.commands import QueuedCommand, command_from_dict


@dataclass(frozen=True)
class ReplayResult:
    """Result of replaying a saved run and comparing against original steps.parquet."""

    run_id: str
    n_steps: int
    matches: bool
    original_df: pd.DataFrame
    replayed_df: pd.DataFrame


def load_commands_from_events(events_path: Path) -> dict[int, list[QueuedCommand]]:
    """Parse simulation command entries from events.jsonl grouped by step."""
    by_step: dict[int, list[QueuedCommand]] = defaultdict(list)
    if not events_path.exists():
        return by_step
    with events_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            entry = json.loads(stripped)
            if entry.get("event_type") != "command":
                continue
            cmd = command_from_dict(str(entry["command_type"]), dict(entry["params"]))
            source = str(entry.get("source", "script"))
            if source not in ("ui", "script", "scenario"):
                source = "script"
            by_step[int(entry["step"])].append(
                QueuedCommand(
                    command=cmd,
                    source=source,  # type: ignore[arg-type]
                    ground_truth_label=entry.get("ground_truth_label"),
                )
            )
    return by_step


def replay_run(run_dir: Path, *, verify: bool = True) -> ReplayResult:
    """Replay a run from config_snapshot.yaml + events.jsonl and verify steps.parquet."""
    from cpabm.model import ChildProtectionModel

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    config = load_config(run_dir / "config_snapshot.yaml")
    original_df = pd.read_parquet(run_dir / "steps.parquet")
    commands_by_step = load_commands_from_events(run_dir / "events.jsonl")

    n_steps = int(manifest.get("n_steps", len(original_df)))
    rng = np.random.default_rng(config.simulation.seed)
    model = ChildProtectionModel(config=config, rng=rng, record_to_disk=False)

    for step_idx in range(n_steps):
        for queued in commands_by_step.get(step_idx, ()):
            model.enqueue_command(
                queued.command,
                source=queued.source,
                ground_truth_label=queued.ground_truth_label,
            )
        model.step()

    replayed_df = model.step_recorder.to_dataframe()
    if verify:
        pd.testing.assert_frame_equal(original_df, replayed_df)
        matches = True
    else:
        try:
            pd.testing.assert_frame_equal(original_df, replayed_df)
            matches = True
        except AssertionError:
            matches = False

    return ReplayResult(
        run_id=str(manifest["run_id"]),
        n_steps=n_steps,
        matches=matches,
        original_df=original_df,
        replayed_df=replayed_df,
    )
