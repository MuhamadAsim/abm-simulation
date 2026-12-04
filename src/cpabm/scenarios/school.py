"""School scenario configuration, scripted runner, and tipping-point rule."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from cpabm.config import AppConfig
from cpabm.control.commands import QueuedCommand
from cpabm.model import ChildProtectionModel, run_headless


class SchoolTippingPointRule:
    """School tipping point: red if EWMA > threshold_red, stranger co-located,
    and teacher trust has not increased."""

    def evaluate(
        self,
        *,
        ewma_value: float,
        threshold_yellow: float | None,
        threshold_red: float | None,
        metadata: Mapping[str, Any],
    ) -> tuple[bool, str | None]:
        """Evaluate school tipping-point condition from plain observation metadata."""
        if threshold_red is None:
            return False, None
        stranger_colocated = bool(metadata.get("stranger_colocated_at_school", False))
        teacher_trust_increased = bool(metadata.get("teacher_trust_increased", False))
        if ewma_value > threshold_red and stranger_colocated and not teacher_trust_increased:
            return (
                True,
                "school tipping point: EWMA > red threshold, stranger co-located at school, "
                "and teacher trust has not increased",
            )
        return False, None


class SchoolScenario:
    """Configures a school-setting run and evaluates the scenario tipping-point rule."""

    def tipping_point_rule(self) -> SchoolTippingPointRule:
        """Return the pluggable tipping-point rule for the school scenario."""
        return SchoolTippingPointRule()

    def build_model(
        self,
        config: AppConfig,
        rng: np.random.Generator,
        *,
        record_to_disk: bool = False,
        output_base_dir: Path | None = None,
    ) -> ChildProtectionModel:
        """Build a ChildProtectionModel configured with the school tipping-point rule."""
        return ChildProtectionModel(
            config=config,
            rng=rng,
            tipping_point_rules=[self.tipping_point_rule()],
            record_to_disk=record_to_disk,
            output_base_dir=output_base_dir,
        )

    def is_tipping_point_reached(self, model: ChildProtectionModel) -> bool:
        """Evaluate whether the school scenario tipping-point condition has occurred."""
        if model.detector is None:
            return False
        triggered, _ = self.tipping_point_rule().evaluate(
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
        """Run the school scenario headless with optional scripted commands."""
        return run_headless(
            config,
            steps=steps,
            scripted_commands=scripted_commands,
            tipping_point_rules=[self.tipping_point_rule()],
            output_base_dir=output_base_dir,
        )
