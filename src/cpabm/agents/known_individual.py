"""Known individual agents (parent, teacher, friend) with routine schedules."""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

import mesa
import numpy as np

from cpabm.environment.clock import DayType, Season, TimeBucket, TimeState

if TYPE_CHECKING:
    from cpabm.model import ChildProtectionModel


class KnownRole(StrEnum):
    """Social roles for known individuals in the child's network."""

    PARENT = "parent"
    TEACHER = "teacher"
    FRIEND = "friend"


class KnownIndividualAgent(mesa.Agent):  # type: ignore[misc]
    """Agent representing a parent, teacher, or friend following a configured schedule."""

    def __init__(
        self,
        model: ChildProtectionModel,
        role: KnownRole,
        rng: np.random.Generator,
        agent_id: str | None = None,
    ) -> None:
        """Initialize a known individual with a role and explicit Generator."""
        super().__init__(model)
        self.cpabm_model = model
        self.role = role
        self.agent_id = agent_id or role.value
        self._rng = rng

        cfg = model.config.known_individuals[role.value]
        self.aggression: float = cfg.aggression
        self.trust_drift_per_step: float = cfg.trust_drift_per_step
        self.work_start_hour: int = cfg.work_start_hour
        self.work_end_hour: int = cfg.work_end_hour
        self.park_visit_probability: float = cfg.park_visit_probability

        self.location_name: str = "home" if role == KnownRole.PARENT else "off_site"
        self.time_at_location: int = 0
        self.next_location: str | None = None
        self._forced_next_location: str | None = None
        self._forced_at_step: int | None = None
        self._friend_park_hour: tuple[int, int] | None = None
        self._friend_at_park_this_hour: bool = False

    def set_forced_next_location(
        self, location_name: str, at_step: int | None = None
    ) -> None:
        """Force this agent's next destination, optionally at a specific step."""
        self._forced_next_location = location_name
        self._forced_at_step = at_step
        self.next_location = location_name

    def _scheduled_location(self, time_state: TimeState) -> str:
        """Compute scheduled location for the given TimeState."""
        is_weekday = time_state.day_type == DayType.WEEKDAY
        is_term = time_state.season == Season.TERM
        in_work_hours = self.work_start_hour <= time_state.hour < self.work_end_hour

        if self.role == KnownRole.PARENT:
            if is_weekday and in_work_hours:
                return "work"
            return "home"

        if self.role == KnownRole.TEACHER:
            if is_weekday and is_term and in_work_hours:
                return "school"
            return "off_site"

        # Friend schedule: school during term weekday hours; sometimes park in afternoon/weekend
        if is_weekday and is_term and in_work_hours:
            return "school"
        park = self.cpabm_model.locations["park"]
        if (
            park.is_open(time_state.hour)
            and time_state.time_bucket in (TimeBucket.MORNING, TimeBucket.AFTERNOON)
        ):
            if self._friend_park_hour != (time_state.day_index, time_state.hour):
                self._friend_park_hour = (time_state.day_index, time_state.hour)
                self._friend_at_park_this_hour = (
                    float(self._rng.random()) < self.park_visit_probability
                )
            return "park" if self._friend_at_park_this_hour else "off_site"
        return "off_site"

    def step(self) -> None:
        """Execute one behavioral step according to the individual's schedule."""
        model = self.cpabm_model
        time_state = model.clock.time_at(model.current_step)
        step_minutes = model.config.simulation.step_minutes

        if self._forced_next_location is not None and (
            self._forced_at_step is None or model.current_step >= self._forced_at_step
        ):
            target = self._forced_next_location
            self._forced_next_location = None
            self._forced_at_step = None
        else:
            target = self._scheduled_location(time_state)

        if target != self.location_name:
            model.move_agent(self.agent_id, target)
            self.location_name = target
            self.time_at_location = 0
        else:
            self.time_at_location += step_minutes
        self.next_location = self._scheduled_location(
            model.clock.time_at(model.current_step + 1)
        )
