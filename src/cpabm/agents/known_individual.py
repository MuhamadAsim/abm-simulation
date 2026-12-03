"""Known individual agents (parent, teacher, friend) with routine schedules."""

from __future__ import annotations

from enum import StrEnum

import mesa
import numpy as np


class KnownRole(StrEnum):
    """Social roles for known individuals in the child's network."""

    PARENT = "parent"
    TEACHER = "teacher"
    FRIEND = "friend"


class KnownIndividualAgent(mesa.Agent):  # type: ignore[misc]
    """Agent representing a parent, teacher, or friend following a schedule."""

    def __init__(
        self,
        model: mesa.Model,
        role: KnownRole,
        rng: np.random.Generator,
    ) -> None:
        """Initialize a known individual with a role and explicit Generator."""
        super().__init__(model)
        self.role = role
        self.rng = rng
        self.location_name: str | None = None
        # TODO(step-4): initialize role schedule and availability parameters

    def step(self) -> None:
        """Execute one behavioral step according to the individual's schedule."""
        # TODO(step-4): implement scheduled movement and child interaction
        raise NotImplementedError
