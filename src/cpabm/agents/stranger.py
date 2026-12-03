"""Stranger agent with configurable aggression-level behavioral policy."""

from __future__ import annotations

import mesa
import numpy as np


class StrangerAgent(mesa.Agent):  # type: ignore[misc]
    """External agent whose interactions depend on an aggression-level parameter."""

    def __init__(
        self,
        model: mesa.Model,
        aggression_level: float,
        initial_trust: float,
        rng: np.random.Generator,
    ) -> None:
        """Initialize a stranger agent with aggression level, initial trust, and RNG."""
        super().__init__(model)
        self.aggression_level = aggression_level
        self.initial_trust = initial_trust
        self.rng = rng
        self.location_name: str | None = None
        # TODO(step-4): initialize stranger targeting and escalation state

    def step(self) -> None:
        """Execute one behavioral step under the configured aggression policy."""
        # TODO(step-4): implement stranger movement and approach policy
        raise NotImplementedError
