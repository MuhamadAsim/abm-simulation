"""Park scenario configuration and tipping-point rule."""

from __future__ import annotations

import numpy as np

from cpabm.config import AppConfig
from cpabm.model import ChildProtectionModel


class ParkScenario:
    """Configures a park-setting run and evaluates the scenario tipping-point rule."""

    def build_model(self, config: AppConfig, rng: np.random.Generator) -> ChildProtectionModel:
        """Build a ChildProtectionModel configured for the park scenario."""
        # TODO(step-8): configure park locations, actors, and stranger introduction
        raise NotImplementedError

    def is_tipping_point_reached(self, model: ChildProtectionModel) -> bool:
        """Evaluate whether the park scenario tipping-point condition has occurred."""
        # TODO(step-8): implement park tipping-point predicate
        raise NotImplementedError
