"""Mesa 3 Model orchestrating agents, locations, time, and simulation steps."""

from __future__ import annotations

import mesa
import numpy as np

from cpabm.config import AppConfig


class ChildProtectionModel(mesa.Model):  # type: ignore[misc]
    """Top-level Mesa 3 ABM owning agents, environment locations, clock, and step execution."""

    def __init__(self, config: AppConfig, rng: np.random.Generator) -> None:
        """Initialize the model with configuration and an explicit seeded Generator."""
        super().__init__(rng=rng)
        self.config = config
        self.current_step: int = 0
        # TODO(step-4): initialize clock, locations, trust network, agents, and recorder

    def step(self) -> None:
        """Advance the simulation by one discrete time step."""
        self.current_step += 1
        # TODO(step-4): advance clock, shuffle/step AgentSet, update trust, record observations
