"""School scenario configuration and tipping-point rule."""

from __future__ import annotations

import numpy as np

from cpabm.config import AppConfig
from cpabm.model import ChildProtectionModel


class SchoolScenario:
    """Configures a school-setting run and evaluates the scenario tipping-point rule."""

    def build_model(self, config: AppConfig, rng: np.random.Generator) -> ChildProtectionModel:
        """Build a ChildProtectionModel configured for the school scenario."""
        # TODO(step-8): configure school locations, actors, and stranger introduction
        raise NotImplementedError

    def is_tipping_point_reached(self, model: ChildProtectionModel) -> bool:
        """Evaluate whether the school scenario tipping-point condition has occurred."""
        # TODO(step-8): implement school tipping-point predicate
        raise NotImplementedError
