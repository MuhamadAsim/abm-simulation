"""Discrete simulation clock mapping step index to time-of-day, day type, and season."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class DayType(StrEnum):
    """Calendar day classification."""

    WEEKDAY = "weekday"
    WEEKEND = "weekend"


class Season(StrEnum):
    """Academic/calendar period classification."""

    TERM = "term"
    HOLIDAY = "holiday"


@dataclass(frozen=True)
class TimeState:
    """Decoded calendar and time-of-day attributes for a simulation step."""

    step: int
    minute_of_day: int
    hour: int
    day_index: int
    day_type: DayType
    season: Season


class SimulationClock:
    """Converts integer simulation steps into structured time states."""

    def __init__(self, step_minutes: int) -> None:
        """Initialize the clock with the configured step length in minutes."""
        self.step_minutes = step_minutes

    def time_at(self, step: int) -> TimeState:
        """Map a zero-based step index to its TimeState."""
        # TODO(step-2): implement step-to-time mapping
        raise NotImplementedError
