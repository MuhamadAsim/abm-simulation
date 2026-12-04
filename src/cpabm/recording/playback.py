"""Read-only playback controller over persisted RunData (never touches model or RNG)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import pandas as pd

from cpabm.recording.loader import RunData


@dataclass(frozen=True)
class PlaybackFrame:
    """Immutable snapshot of simulation and detection state at a single recorded step."""

    step: int
    run_phase: str
    minute_of_day: int
    hour: int
    day_index: int
    day_type: str
    season: str
    time_bucket: str
    location: str
    duration: float
    planned_dwell: float
    next_location: str
    factors: dict[str, float]
    components: dict[str, float | None]
    composite_score: float | None
    ewma: float | None
    alert_state: str | None
    agent_locations: dict[str, str]
    trust_values: dict[str, float]
    agent_aggressions: dict[str, float]
    stranger_trust_growth_rate: float
    events_at_step: list[dict[str, Any]]
    alerts_at_step: list[dict[str, Any]]


def _opt_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    return float(val)


def _opt_str(val: Any) -> str | None:
    if val is None or pd.isna(val):
        return None
    return str(val)


class RunPlayback:
    """Read-only cursor for stepping and seeking through a saved RunData."""

    def __init__(self, run_data: RunData) -> None:
        """Initialize playback at index 0 over loaded RunData."""
        self.run_data = run_data
        self._steps_df = run_data.steps.reset_index(drop=True)
        self._n_steps = len(self._steps_df)
        self._cursor = 0

        self._events_by_step: dict[int, list[dict[str, Any]]] = {}
        for event in run_data.events:
            s = int(event.get("step", -1))
            self._events_by_step.setdefault(s, []).append(event)

        self._alerts_by_step: dict[int, list[dict[str, Any]]] = {}
        if not run_data.alerts.empty:
            for alert_row in run_data.alerts.to_dict(orient="records"):
                s = int(alert_row["step"])
                self._alerts_by_step.setdefault(s, []).append(alert_row)

    @property
    def run_id(self) -> str:
        """Return the loaded run identifier."""
        return self.run_data.manifest.run_id

    @property
    def n_steps(self) -> int:
        """Total number of recorded steps available for playback."""
        return self._n_steps

    @property
    def current_index(self) -> int:
        """Zero-based row cursor into the recorded steps table."""
        return self._cursor

    @property
    def at_start(self) -> bool:
        """Return True when positioned at the first step."""
        return self._cursor <= 0

    @property
    def at_end(self) -> bool:
        """Return True when positioned at or past the last recorded step."""
        return self._n_steps == 0 or self._cursor >= self._n_steps - 1

    def frame_at(self, index: int) -> PlaybackFrame:
        """Return the immutable PlaybackFrame at row `index` without mutating state."""
        if self._n_steps == 0:
            raise IndexError("Cannot read frame from an empty run.")
        if index < 0 or index >= self._n_steps:
            raise IndexError(f"Step index {index} out of bounds [0, {self._n_steps - 1}].")

        row = self._steps_df.iloc[index]
        step_val = int(row["step"])
        minute_of_day = int(row["minute_of_day"])
        return PlaybackFrame(
            step=step_val,
            run_phase=str(row["run_phase"]),
            minute_of_day=minute_of_day,
            hour=int(row["hour"]),
            day_index=int(row["day_index"]),
            day_type=str(row["day_type"]),
            season=str(row["season"]),
            time_bucket=str(row["time_bucket"]),
            location=str(row["location"]),
            duration=float(row["duration"]),
            planned_dwell=float(row["child_planned_dwell"]),
            next_location=str(row["child_next_location"]),
            factors={
                "duration": float(row["duration"]),
                "trust_network": float(row["trust_network"]),
                "stranger_proximity": float(row["stranger_proximity"]),
                "co_occurrence": float(row["co_occurrence"]),
            },
            components={
                "duration": _opt_float(row["comp_duration"]),
                "trust_network": _opt_float(row["comp_trust_network"]),
                "stranger_proximity": _opt_float(row["comp_stranger_proximity"]),
                "co_occurrence": _opt_float(row["comp_co_occurrence"]),
            },
            composite_score=_opt_float(row["composite_score"]),
            ewma=_opt_float(row["ewma"]),
            alert_state=_opt_str(row["alert_state"]),
            agent_locations={
                str(k): str(v) for k, v in json.loads(str(row["agent_locations_json"])).items()
            },
            trust_values={
                str(k): float(v) for k, v in json.loads(str(row["trust_values_json"])).items()
            },
            agent_aggressions={
                str(k): float(v)
                for k, v in json.loads(str(row["agent_aggressions_json"])).items()
            },
            stranger_trust_growth_rate=float(row["stranger_trust_growth_rate"]),
            events_at_step=list(self._events_by_step.get(step_val, ())),
            alerts_at_step=list(self._alerts_by_step.get(step_val, ())),
        )

    @property
    def current_frame(self) -> PlaybackFrame:
        """Return the PlaybackFrame at the current cursor."""
        return self.frame_at(self._cursor)

    def seek(self, index: int) -> PlaybackFrame:
        """Move the playback cursor to `index` (clamped if empty check passes) and return frame."""
        if self._n_steps == 0:
            raise IndexError("Cannot seek in an empty run.")
        clamped = max(0, min(self._n_steps - 1, int(index)))
        self._cursor = clamped
        return self.frame_at(self._cursor)

    def reset(self) -> PlaybackFrame:
        """Reset playback cursor to step 0."""
        return self.seek(0)

    def step_forward(self) -> PlaybackFrame:
        """Advance playback cursor by 1 step (stopping at the final step)."""
        return self.seek(self._cursor + 1)

    def step_backward(self) -> PlaybackFrame:
        """Rewind playback cursor by 1 step (stopping at step 0)."""
        return self.seek(self._cursor - 1)

    def window(self, *, end_index: int | None = None, window_size: int = 200) -> pd.DataFrame:
        """Return a read-only slice of steps up to `end_index` (default current_index)."""
        if self._n_steps == 0:
            return self._steps_df
        end = self._cursor if end_index is None else min(self._n_steps - 1, max(0, end_index))
        start = max(0, end - max(1, window_size) + 1)
        return self._steps_df.iloc[start : end + 1]

    def events_up_to(self, step_value: int | None = None) -> list[dict[str, Any]]:
        """Return recorded events at or before `step_value`."""
        limit = self.current_frame.step if step_value is None else step_value
        return [e for e in self.run_data.events if int(e.get("step", 0)) <= limit]

    def alerts_up_to(self, step_value: int | None = None) -> pd.DataFrame:
        """Return alerts recorded at or before `step_value`."""
        if self.run_data.alerts.empty:
            return self.run_data.alerts
        limit = self.current_frame.step if step_value is None else step_value
        return self.run_data.alerts[self.run_data.alerts["step"] <= limit]

    def latest_baseline_at(self, step_value: int | None = None) -> pd.DataFrame:
        """Return the latest baseline snapshot table captured at or before `step_value`."""
        snaps = self.run_data.baseline_snapshots
        if snaps.empty:
            return snaps
        limit = self.current_frame.step if step_value is None else step_value
        eligible = snaps[snaps["step"] <= limit]
        if eligible.empty:
            return eligible
        latest_step = int(eligible["step"].max())
        return eligible[eligible["step"] == latest_step]
