"""Tests for discrete simulation clock and calendar mapping."""

from __future__ import annotations

from cpabm.config import ClockConfig
from cpabm.environment.clock import DayType, Season, SimulationClock, TimeBucket


def test_clock_step_mapping() -> None:
    """Verify step-to-time-of-day, day-type, season, and time bucket mapping."""
    cfg = ClockConfig(start_hour=7, term_days=10, holiday_days=4, weekend_start_day=5)
    clock = SimulationClock(step_minutes=5, clock_config=cfg)

    t0 = clock.time_at(0)
    assert t0.hour == 7
    assert t0.minute == 0
    assert t0.day_index == 0
    assert t0.day_type == DayType.WEEKDAY
    assert t0.season == Season.TERM
    assert t0.time_bucket == TimeBucket.MORNING

    # 6 hours later -> 13:00 (afternoon)
    t_afternoon = clock.time_at(72)
    assert t_afternoon.hour == 13
    assert t_afternoon.time_bucket == TimeBucket.AFTERNOON

    # Day 5 (5 * 288 steps from 07:00) -> Saturday (weekend)
    t_weekend = clock.time_at(5 * 288)
    assert t_weekend.day_index == 5
    assert t_weekend.day_type == DayType.WEEKEND
    assert t_weekend.season == Season.TERM

    # Day 10 -> enters holiday block
    t_holiday = clock.time_at(10 * 288)
    assert t_holiday.day_index == 10
    assert t_holiday.season == Season.HOLIDAY


def test_clock_context_override() -> None:
    """Verify context overrides replace natural day_type and season cleanly."""
    clock = SimulationClock(step_minutes=5)
    clock.set_context_override(season=Season.HOLIDAY, day_type=DayType.WEEKEND)
    t0 = clock.time_at(0)
    assert t0.season == Season.HOLIDAY
    assert t0.day_type == DayType.WEEKEND

    clock.set_context_override(clear=True)
    t0_restored = clock.time_at(0)
    assert t0_restored.season == Season.TERM
    assert t0_restored.day_type == DayType.WEEKDAY
