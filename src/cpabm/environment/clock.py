"""Discrete simulation clock mapping step index to time-of-day, day type, and season."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from cpabm.config import ClockConfig


class DayType(StrEnum):
    """Calendar day classification."""

    WEEKDAY = "weekday"
    WEEKEND = "weekend"


class Season(StrEnum):
    """Academic/calendar period classification."""

    TERM = "term"
    HOLIDAY = "holiday"


class TimeBucket(StrEnum):
    """Coarse time-of-day buckets used for baseline context keys."""

    MORNING = "morning"
    AFTERNOON = "afternoon"
    EVENING = "evening"
    NIGHT = "night"


@dataclass(frozen=True)
class TimeState:
    """Decoded calendar and time-of-day attributes for a simulation step."""

    step: int
    total_minutes: int
    minute_of_day: int
    hour: int
    minute: int
    day_index: int
    day_of_week: int
    day_type: DayType
    season: Season
    time_bucket: TimeBucket


class SimulationClock:
    """Converts integer simulation steps into structured, config-driven time states."""

    def __init__(self, step_minutes: int, clock_config: ClockConfig | None = None) -> None:
        """Initialize the clock with the configured step length and calendar settings."""
        if step_minutes <= 0:
            raise ValueError("step_minutes must be positive.")
        self.step_minutes = step_minutes
        self.config = clock_config or ClockConfig()
        self._season_override: Season | None = None
        self._day_type_override: DayType | None = None

    def set_context_override(
        self,
        *,
        season: Season | None = None,
        day_type: DayType | None = None,
        clear: bool = False,
    ) -> None:
        """Override season and/or day type (used by SetContext command)."""
        if clear:
            self._season_override = None
            self._day_type_override = None
            return
        if season is not None:
            self._season_override = season
        if day_type is not None:
            self._day_type_override = day_type

    def _classify_bucket(self, hour: int) -> TimeBucket:
        cfg = self.config
        if cfg.morning_start_hour <= hour < cfg.afternoon_start_hour:
            return TimeBucket.MORNING
        if cfg.afternoon_start_hour <= hour < cfg.evening_start_hour:
            return TimeBucket.AFTERNOON
        if cfg.evening_start_hour <= hour < cfg.night_start_hour:
            return TimeBucket.EVENING
        return TimeBucket.NIGHT

    def time_at(self, step: int) -> TimeState:
        """Map a zero-based step index to its TimeState."""
        if step < 0:
            raise ValueError("step must be non-negative.")

        total_minutes = step * self.step_minutes + self.config.start_hour * 60
        day_index = total_minutes // 1440
        minute_of_day = total_minutes % 1440
        hour = minute_of_day // 60
        minute = minute_of_day % 60
        day_of_week = day_index % 7

        natural_day_type = (
            DayType.WEEKEND if day_of_week >= self.config.weekend_start_day else DayType.WEEKDAY
        )
        cycle_days = self.config.term_days + self.config.holiday_days
        natural_season = (
            Season.TERM
            if cycle_days <= 0 or (day_index % cycle_days) < self.config.term_days
            else Season.HOLIDAY
        )

        return TimeState(
            step=step,
            total_minutes=total_minutes,
            minute_of_day=minute_of_day,
            hour=hour,
            minute=minute,
            day_index=day_index,
            day_of_week=day_of_week,
            day_type=self._day_type_override or natural_day_type,
            season=self._season_override or natural_season,
            time_bucket=self._classify_bucket(hour),
        )
