"""Focal child agent tracking location, daily routine, and trust interactions."""

from __future__ import annotations

import mesa
import numpy as np


class ChildAgent(mesa.Agent):  # type: ignore[misc]
    """Focal child agent moving between locations and interacting with other agents."""

    def __init__(self, model: mesa.Model, rng: np.random.Generator) -> None:
        """Initialize the focal child agent attached to a Mesa 3 model."""
        super().__init__(model)
        self.rng = rng
        self.location_name: str | None = None
        # TODO(step-4): initialize routine state and trust tracking references

    def step(self) -> None:
        """Execute one 5-minute behavioral step for the focal child."""
        # TODO(step-4): implement routine movement and interaction policy
        raise NotImplementedError
