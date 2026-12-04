"""Stranger agent with configurable aggression-level behavioral policy."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mesa
import numpy as np

if TYPE_CHECKING:
    from cpabm.model import ChildProtectionModel


class StrangerAgent(mesa.Agent):  # type: ignore[misc]
    """External agent whose approach and trust-growth policy depend on aggression."""

    def __init__(
        self,
        model: ChildProtectionModel,
        aggression_level: float,
        initial_trust: float,
        rng: np.random.Generator,
        agent_id: str = "stranger_1",
        initial_location: str = "off_site",
    ) -> None:
        """Initialize a stranger agent with aggression level, initial trust, and RNG."""
        super().__init__(model)
        self.cpabm_model = model
        self.agent_id = agent_id
        self.aggression = float(aggression_level)
        self.initial_trust = float(initial_trust)
        self._rng = rng

        self.location_name: str = initial_location
        self.time_at_location: int = 0
        self.next_location: str | None = None
        self.in_proximity: bool = False
        self._forced_next_location: str | None = None
        self._forced_at_step: int | None = None

    @property
    def aggression_level(self) -> float:
        """Alias for aggression for backward compatibility."""
        return self.aggression

    @aggression_level.setter
    def aggression_level(self, value: float) -> None:
        self.aggression = float(value)

    def set_forced_next_location(
        self, location_name: str, at_step: int | None = None
    ) -> None:
        """Force the stranger's next destination, optionally at a specific step."""
        self._forced_next_location = location_name
        self._forced_at_step = at_step
        self.next_location = location_name

    def step(self) -> None:
        """Execute one behavioral step under the configured aggression policy."""
        model = self.cpabm_model
        time_state = model.clock.time_at(model.current_step)
        step_minutes = model.config.simulation.step_minutes
        child_loc = model.child.location_name

        if self._forced_next_location is not None and (
            self._forced_at_step is None or model.current_step >= self._forced_at_step
        ):
            target = self._forced_next_location
            self._forced_next_location = None
            self._forced_at_step = None
        else:
            allowed = model.config.stranger.allowed_locations
            loc_obj = model.locations.get(child_loc)
            if child_loc in allowed and loc_obj is not None and loc_obj.is_open(time_state.hour):
                if self.location_name == child_loc:
                    target = child_loc
                else:
                    approach_prob = 0.1 + 0.8 * self.aggression
                    target = (
                        child_loc
                        if float(self._rng.random()) < approach_prob
                        else self.location_name
                    )
            else:
                target = "off_site"

        if target != self.location_name:
            model.move_agent(self.agent_id, target)
            self.location_name = target
            self.time_at_location = 0
            self.in_proximity = False
        else:
            self.time_at_location += step_minutes

        if self.location_name == child_loc and self.location_name in model.locations:
            if not self.in_proximity:
                prox_prob = 0.15 + 0.85 * self.aggression
                self.in_proximity = float(self._rng.random()) < prox_prob
        else:
            self.in_proximity = False
