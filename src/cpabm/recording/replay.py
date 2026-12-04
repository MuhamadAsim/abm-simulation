"""Deterministic replay of a persisted run from config_snapshot.yaml and events.jsonl."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cpabm.config import load_config
from cpabm.control.commands import QueuedCommand, command_from_dict

_WALL_CLOCK_KEYS = frozenset({"timestamp", "wall_time", "created_at"})


@dataclass(frozen=True)
class ReplayResult:
    """Result of replaying a saved run and comparing steps.parquet and events.jsonl."""

    run_id: str
    n_steps: int
    matches: bool
    events_match: bool
    original_df: pd.DataFrame
    replayed_df: pd.DataFrame


def _strip_wall_clock(entry: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in entry.items() if k not in _WALL_CLOCK_KEYS}


def load_events(events_path: Path) -> list[dict[str, Any]]:
    """Load all event entries from events.jsonl with wall-clock keys stripped."""
    if not events_path.exists():
        return []
    events: list[dict[str, Any]] = []
    with events_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                events.append(_strip_wall_clock(dict(json.loads(stripped))))
    return events


def load_commands_from_events(events_path: Path) -> dict[int, list[QueuedCommand]]:
    """Parse simulation command entries from events.jsonl grouped by step."""
    by_step: dict[int, list[QueuedCommand]] = defaultdict(list)
    for entry in load_events(events_path):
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
    """Replay a run from config_snapshot.yaml + events.jsonl and verify steps & events."""
    from cpabm.model import ChildProtectionModel

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    config = load_config(run_dir / "config_snapshot.yaml")
    original_df = pd.read_parquet(run_dir / "steps.parquet")
    events_path = run_dir / "events.jsonl"
    original_events = load_events(events_path)
    commands_by_step = load_commands_from_events(events_path)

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
    replayed_events = [_strip_wall_clock(e) for e in model.event_log]

    if verify:
        pd.testing.assert_frame_equal(original_df, replayed_df)
        assert original_events == replayed_events, (
            f"Event logs differ: original={len(original_events)} vs "
            f"replayed={len(replayed_events)}"
        )
        matches = True
        events_match = True
    else:
        try:
            pd.testing.assert_frame_equal(original_df, replayed_df)
            matches = True
        except AssertionError:
            matches = False
        events_match = original_events == replayed_events

    return ReplayResult(
        run_id=str(manifest["run_id"]),
        n_steps=n_steps,
        matches=matches,
        events_match=events_match,
        original_df=original_df,
        replayed_df=replayed_df,
    )
