"""Focal child agent tracking location, daily routine, and trust interactions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mesa
import numpy as np
from scipy.special import ndtr, ndtri

from cpabm.config import DwellDistConfig
from cpabm.environment.clock import DayType, Season, TimeBucket, TimeState

if TYPE_CHECKING:
    from cpabm.model import ChildProtectionModel


def _round_to_step(minutes: float, step_minutes: int) -> int:
    """Round a positive duration in minutes to the nearest multiple of step_minutes."""
    steps = max(1, round(minutes / step_minutes))
    return steps * step_minutes


class ChildAgent(mesa.Agent):  # type: ignore[misc]
    """Focal child agent moving between locations and interacting with other agents."""

    def __init__(
        self,
        model: ChildProtectionModel,
        rng: np.random.Generator,
        agent_id: str = "child",
        initial_location: str = "home",
    ) -> None:
        """Initialize the focal child agent attached to a Mesa 3 model."""
        super().__init__(model)
        self.cpabm_model = model
        self.agent_id = agent_id
        self._rng = rng
        self.aggression: float = 0.0

        self.location_name: str = initial_location
        self.time_at_location: int = 0
        self._dwell_once_overrides: dict[str, int] = {}
        self._dwell_persistent_overrides: dict[str, int] = {}
        self._forced_next_location: str | None = None
        self._forced_at_step: int | None = None
        self.last_move_forced: bool = False

        self.planned_dwell: int = self._sample_dwell(initial_location)
        self.next_location: str = self._choose_next_location(
            model.clock.time_at(model.current_step)
        )

    def _sample_dwell(self, location_name: str) -> int:
        """Sample a dwell time from the configured truncated normal for location_name."""
        step_minutes = self.cpabm_model.config.simulation.step_minutes
        if location_name in self._dwell_once_overrides:
            return self._dwell_once_overrides.pop(location_name)
        if location_name in self._dwell_persistent_overrides:
            return self._dwell_persistent_overrides[location_name]

        dists = self.cpabm_model.config.routine.dwell_distributions
        dist: DwellDistConfig | None = dists.get(location_name)
        if dist is None:
            return step_minutes * 6

        if dist.std_minutes <= 0.0:
            return _round_to_step(dist.mean_minutes, step_minutes)

        a = (dist.min_minutes - dist.mean_minutes) / dist.std_minutes
        b = (dist.max_minutes - dist.mean_minutes) / dist.std_minutes
        p_low = float(ndtr(a))
        p_high = float(ndtr(b))
        if p_high - p_low < 1e-12:
            return _round_to_step(dist.mean_minutes, step_minutes)

        eps = 1e-9
        u = float(self._rng.uniform(min(p_low + eps, p_high), max(p_high - eps, p_low)))
        u = min(max(u, 1e-12), 1.0 - 1e-12)
        sample = dist.mean_minutes + dist.std_minutes * float(ndtri(u))
        clamped = min(max(sample, dist.min_minutes), dist.max_minutes)
        return _round_to_step(clamped, step_minutes)

    def extend_current_dwell(self, minutes: int) -> None:
        """Add minutes (rounded to step_minutes) to the child's current planned dwell."""
        step_minutes = self.cpabm_model.config.simulation.step_minutes
        delta = max(step_minutes, round(minutes / step_minutes) * step_minutes)
        self.planned_dwell += delta

    def set_dwell_once(self, location_name: str, minutes: int) -> None:
        """Override the dwell duration for the next visit to location_name."""
        step_minutes = self.cpabm_model.config.simulation.step_minutes
        self._dwell_once_overrides[location_name] = _round_to_step(float(minutes), step_minutes)

    def set_dwell_persistent(self, location_name: str, minutes: int) -> None:
        """Persistently override the routine dwell duration for location_name."""
        step_minutes = self.cpabm_model.config.simulation.step_minutes
        self._dwell_persistent_overrides[location_name] = _round_to_step(
            float(minutes), step_minutes
        )

    def set_forced_next_location(
        self, location_name: str, at_step: int | None = None
    ) -> None:
        """Force the child's next destination, optionally at a specific step."""
        self._forced_next_location = location_name
        self._forced_at_step = at_step
        self.next_location = location_name

    def _choose_next_location(self, time_state: TimeState) -> str:
        """Choose the next routine destination given current location and calendar context."""
        routine = self.cpabm_model.config.routine
        locations = self.cpabm_model.locations

        if self.location_name == "home":
            if (
                time_state.day_type == DayType.WEEKDAY
                and time_state.season == Season.TERM
                and locations["school"].is_open(time_state.hour)
            ):
                return "school"
            if (
                locations["park"].is_open(time_state.hour)
                and time_state.time_bucket in (TimeBucket.MORNING, TimeBucket.AFTERNOON)
            ):
                prob = (
                    routine.park_visit_probability_holiday
                    if time_state.season == Season.HOLIDAY
                    else routine.park_visit_probability_weekend
                )
                if float(self._rng.random()) < prob:
                    return "park"
            return "home"

        if self.location_name == "school":
            if (
                time_state.day_type == DayType.WEEKDAY
                and time_state.season == Season.TERM
                and locations["park"].is_open(time_state.hour)
                and float(self._rng.random()) < routine.park_visit_probability_weekday_term
            ):
                return "park"
            return "home"

        return "home"

    def step(self) -> None:
        """Execute one simulation step for the focal child."""
        model = self.cpabm_model
        step_minutes = model.config.simulation.step_minutes
        time_state = model.clock.time_at(model.current_step)
        self.last_move_forced = False

        forced_now = (
            self._forced_next_location is not None
            and self._forced_at_step is not None
            and model.current_step >= self._forced_at_step
        )

        if forced_now or self.time_at_location >= self.planned_dwell:
            is_forced = self._forced_next_location is not None
            if is_forced:
                assert self._forced_next_location is not None
                target = self._forced_next_location
                self._forced_next_location = None
                self._forced_at_step = None
            else:
                target = self.next_location
                target_loc = model.locations.get(target)
                if target_loc is None or not target_loc.is_open(time_state.hour):
                    target = "home"

            if target != self.location_name:
                model.move_agent(self.agent_id, target)
            self.location_name = target
            self.time_at_location = 0
            self.planned_dwell = self._sample_dwell(target)
            self.next_location = self._choose_next_location(time_state)
            self.last_move_forced = is_forced
        else:
            self.time_at_location += step_minutes
