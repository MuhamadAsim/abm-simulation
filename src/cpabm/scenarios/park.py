"""Park scenario configuration, scripted runner, and tipping-point rule."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from cpabm.config import AppConfig
from cpabm.control.commands import QueuedCommand
from cpabm.model import ChildProtectionModel, run_headless


class ParkTippingPointRule:
    """Park tipping point: red if EWMA of stranger trust-growth rate > limit
    and park location trust < child's median location trust."""

    def __init__(self, growth_rate_ewma_limit: float) -> None:
        """Initialize with configured stranger trust-growth-rate EWMA limit."""
        self.growth_rate_ewma_limit = float(growth_rate_ewma_limit)

    def evaluate(
        self,
        *,
        ewma_value: float,
        threshold_yellow: float | None,
        threshold_red: float | None,
        metadata: Mapping[str, Any],
    ) -> tuple[bool, str | None]:
        """Evaluate park tipping-point condition from plain observation metadata."""
        if threshold_red is None:
            return False, None
        growth_ewma = float(metadata.get("stranger_growth_rate_ewma", 0.0))
        park_trust = float(metadata.get("park_trust", 1.0))
        median_loc_trust = float(metadata.get("median_location_trust", 0.0))
        child_at_park = bool(metadata.get("child_at_park", False))
        if (
            child_at_park
            and growth_ewma > self.growth_rate_ewma_limit
            and park_trust < median_loc_trust
        ):
            return (
                True,
                f"park tipping point: stranger trust-growth EWMA {growth_ewma:.4f} > "
                f"{self.growth_rate_ewma_limit:.4f} and park trust {park_trust:.2f} < "
                f"median location trust {median_loc_trust:.2f}",
            )
        return False, None


class ParkScenario:
    """Configures a park-setting run and evaluates the scenario tipping-point rule."""

    def tipping_point_rule(self, config: AppConfig) -> ParkTippingPointRule:
        """Return the pluggable tipping-point rule for the park scenario."""
        return ParkTippingPointRule(config.detection.park_growth_rate_ewma_limit)

    def build_model(
        self,
        config: AppConfig,
        rng: np.random.Generator,
        *,
        record_to_disk: bool = False,
        output_base_dir: Path | None = None,
    ) -> ChildProtectionModel:
        """Build a ChildProtectionModel configured with the park tipping-point rule."""
        return ChildProtectionModel(
            config=config,
            rng=rng,
            tipping_point_rules=[self.tipping_point_rule(config)],
            record_to_disk=record_to_disk,
            output_base_dir=output_base_dir,
        )

    def is_tipping_point_reached(self, model: ChildProtectionModel) -> bool:
        """Evaluate whether the park scenario tipping-point condition has occurred."""
        if model.detector is None:
            return False
        triggered, _ = self.tipping_point_rule(model.config).evaluate(
            ewma_value=model.detector.ewma_state.value,
            threshold_yellow=model.detector.threshold_yellow,
            threshold_red=model.detector.threshold_red,
            metadata=model.latest_detection_metadata(),
        )
        return triggered

    def run(
        self,
        config: AppConfig,
        *,
        steps: int | None = None,
        scripted_commands: dict[int, list[QueuedCommand]] | None = None,
        output_base_dir: Path | None = None,
    ) -> tuple[ChildProtectionModel, Path]:
        """Run the park scenario headless with optional scripted commands."""
        return run_headless(
            config,
            steps=steps,
            scripted_commands=scripted_commands,
            tipping_point_rules=[self.tipping_point_rule(config)],
            output_base_dir=output_base_dir,
        )
