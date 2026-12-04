"""Detection orchestrator combining baseline, deviations, EWMA, and alerts (no Mesa imports)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cpabm.baseline.baseline import BaselineTracker
from cpabm.baseline.context import ContextKey
from cpabm.config import DetectionConfig, DetectionWeightsConfig
from cpabm.detection.anomaly_score import compute_composite_score
from cpabm.detection.deviation import compute_z_score, normalize_deviation
from cpabm.detection.ewma import EWMAState, update_ewma
from cpabm.detection.thresholds import (
    AlertLevel,
    TippingPointRule,
    classify_alert,
    count_components_above_p95,
)


@dataclass(frozen=True)
class Observation:
    """Plain per-step observation input decoupled from simulation internals."""

    step: int
    context: ContextKey
    factors: dict[str, float]
    location: str | None = None
    is_burn_in: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DetectionResult:
    """Structured per-step output emitted by AnomalyDetector."""

    step: int
    composite_score: float
    ewma_value: float
    alert_level: AlertLevel
    normalized_deviations: dict[str, float]
    reasons: list[str]
    insufficient_factors: list[str]
    fallback_levels: dict[str, str]
    baseline_frozen: bool
    thresholds_status: str


def _weights_to_dict(w: DetectionWeightsConfig) -> dict[str, float]:
    return {
        "duration": w.duration,
        "trust_network": w.trust_network,
        "stranger_proximity": w.stranger_proximity,
        "co_occurrence": w.co_occurrence,
    }


def load_calibrated_thresholds(path: Path) -> tuple[float, float] | None:
    """Load calibrated yellow/red thresholds from calibrated_thresholds.json if present."""
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("threshold_yellow") is None or data.get("threshold_red") is None:
        return None
    return float(data["threshold_yellow"]), float(data["threshold_red"])


class AnomalyDetector:
    """Orchestrates baseline updates, deviation normalization, EWMA, and alert classification."""

    def __init__(
        self,
        baseline: BaselineTracker,
        config: DetectionConfig,
        *,
        cooldown_steps: int = 6,
        tipping_point_rules: Sequence[TippingPointRule] = (),
        calibrated_thresholds_path: Path | None = None,
    ) -> None:
        """Initialize the detector with a baseline tracker, detection config, and rules."""
        self.baseline = baseline
        self.config = config
        self.cooldown_steps = int(cooldown_steps)
        self.tipping_point_rules = list(tipping_point_rules)
        self.ewma_state = EWMAState()

        self._weights: dict[str, float] = _weights_to_dict(config.weights)
        self._location_weight_overrides: dict[str, dict[str, float]] | None = (
            {
                loc: _weights_to_dict(w_cfg)
                for loc, w_cfg in config.location_weight_overrides.items()
            }
            if config.location_weight_overrides is not None
            else None
        )

        self.threshold_yellow: float | None = config.threshold_yellow
        self.threshold_red: float | None = config.threshold_red
        self.thresholds_status: str = "provisional"

        if self.threshold_yellow is not None and self.threshold_red is not None:
            self.thresholds_status = "calibrated"
        elif calibrated_thresholds_path is not None:
            loaded = load_calibrated_thresholds(calibrated_thresholds_path)
            if loaded is not None:
                self.threshold_yellow, self.threshold_red = loaded
                self.thresholds_status = "calibrated"

        self.component_p95: dict[str, float] = {}
        self._burn_in_ewma_history: list[float] = []
        self._burn_in_component_history: dict[str, list[float]] = {}
        self._burn_in_finalized: bool = False
        self._green_streak: int = 0

    def finalize_burn_in(self) -> None:
        """Compute burn-in 95th percentiles and derive provisional thresholds if needed."""
        if self._burn_in_finalized:
            return
        self._burn_in_finalized = True

        for factor, values in self._burn_in_component_history.items():
            if values:
                self.component_p95[factor] = float(np.percentile(values, 95))

        if (
            self.threshold_yellow is None or self.threshold_red is None
        ) and self._burn_in_ewma_history:
            q_y, q_r = self.config.provisional_quantiles
            arr = np.asarray(self._burn_in_ewma_history, dtype=float)
            provisional_y = max(float(np.quantile(arr, q_y)), 1e-4)
            provisional_r = max(float(np.quantile(arr, q_r)), provisional_y + 1e-4)
            self.threshold_yellow = provisional_y
            self.threshold_red = provisional_r
            self.thresholds_status = "provisional"

    def process_step(self, observation: Observation) -> DetectionResult:
        """Run one detection step on a plain Observation and return DetectionResult."""
        normalized_deviations: dict[str, float] = {}
        insufficient_factors: list[str] = []
        fallback_levels: dict[str, str] = {}
        reasons: list[str] = []
        z_scores: dict[str, float] = {}
        resolved_means: dict[str, float] = {}

        for factor, raw_value in observation.factors.items():
            resolved = self.baseline.resolve(factor, observation.context)
            if resolved is None:
                insufficient_factors.append(factor)
                continue
            fallback_levels[factor] = resolved.fallback_level
            std = resolved.stats.safe_std(self.baseline.min_std)
            z = compute_z_score(
                raw_value,
                resolved.stats.mean,
                std,
                min_std=self.baseline.min_std,
            )
            direction = self.config.deviation_directions.get(factor, "both")
            dev = normalize_deviation(
                z,
                sigmoid_scale=self.config.sigmoid_scale,
                direction=direction,
            )
            normalized_deviations[factor] = dev
            z_scores[factor] = z
            resolved_means[factor] = resolved.stats.mean

        if insufficient_factors:
            reasons.append(
                f"insufficient baseline for {', '.join(sorted(insufficient_factors))}"
            )

        composite = compute_composite_score(
            normalized_deviations,
            self._weights,
            location=observation.location,
            location_weight_overrides=self._location_weight_overrides,
        )
        self.ewma_state = update_ewma(self.ewma_state, composite, self.config.ewma_lambda)

        if observation.is_burn_in:
            self._burn_in_ewma_history.append(self.ewma_state.value)
            for factor, dev in normalized_deviations.items():
                self._burn_in_component_history.setdefault(factor, []).append(dev)
            for factor, raw_value in observation.factors.items():
                self.baseline.update(factor, observation.context, raw_value, is_alert=False)
            reasons.append("burn-in phase: accumulating baseline statistics")
            return DetectionResult(
                step=observation.step,
                composite_score=composite,
                ewma_value=self.ewma_state.value,
                alert_level=AlertLevel.GREEN,
                normalized_deviations=normalized_deviations,
                reasons=reasons,
                insufficient_factors=insufficient_factors,
                fallback_levels=fallback_levels,
                baseline_frozen=self.baseline.is_frozen,
                thresholds_status=self.thresholds_status,
            )

        if not self._burn_in_finalized:
            self.finalize_burn_in()

        if insufficient_factors and not normalized_deviations:
            for factor, raw_value in observation.factors.items():
                self.baseline.update(factor, observation.context, raw_value, is_alert=False)
            return DetectionResult(
                step=observation.step,
                composite_score=0.0,
                ewma_value=self.ewma_state.value,
                alert_level=AlertLevel.GREEN,
                normalized_deviations={},
                reasons=reasons,
                insufficient_factors=insufficient_factors,
                fallback_levels=fallback_levels,
                baseline_frozen=self.baseline.is_frozen,
                thresholds_status=self.thresholds_status,
            )

        tipping_active = False
        tipping_reasons: list[str] = []
        meta: Mapping[str, Any] = observation.metadata
        for rule in self.tipping_point_rules:
            triggered, reason = rule.evaluate(
                ewma_value=self.ewma_state.value,
                threshold_yellow=self.threshold_yellow,
                threshold_red=self.threshold_red,
                metadata=meta,
            )
            if triggered:
                tipping_active = True
                if reason:
                    tipping_reasons.append(reason)

        alert_level = classify_alert(
            self.ewma_state.value,
            self.threshold_yellow,
            self.threshold_red,
            normalized_deviations,
            self.config.red_requires_n_components_above_p95,
            component_p95=self.component_p95,
            tipping_point_active=tipping_active,
        )

        # Build human-readable reasons
        for factor, z in sorted(z_scores.items(), key=lambda kv: abs(kv[1]), reverse=True):
            if abs(z) >= 2.0:
                reasons.append(
                    f"{factor} z={z:.2f} vs baseline {resolved_means[factor]:.2f}"
                )
        if bool(meta.get("stranger_in_proximity", False)):
            reasons.append("stranger within interaction radius")

        above_p95 = count_components_above_p95(normalized_deviations, self.component_p95)
        if alert_level == AlertLevel.RED:
            if tipping_reasons:
                reasons.extend(tipping_reasons)
            if self.threshold_red is not None and self.ewma_state.value > self.threshold_red:
                reasons.append(
                    f"EWMA {self.ewma_state.value:.3f} > red threshold {self.threshold_red:.3f} "
                    f"({above_p95} components > p95)"
                )
        elif alert_level == AlertLevel.YELLOW and self.threshold_yellow is not None:
            reasons.append(
                f"EWMA {self.ewma_state.value:.3f} > yellow threshold {self.threshold_yellow:.3f}"
            )
            if (
                self.threshold_red is not None
                and self.ewma_state.value > self.threshold_red
                and above_p95 < self.config.red_requires_n_components_above_p95
            ):
                reasons.append(
                    f"red withheld: {above_p95} < "
                    f"{self.config.red_requires_n_components_above_p95} components > p95"
                )
        elif not reasons:
            reasons.append("all monitored factors within normal baseline")

        # Freeze on yellow/red; unfreeze after cooldown_steps consecutive green steps.
        if alert_level in (AlertLevel.YELLOW, AlertLevel.RED):
            self._green_streak = 0
            if self.baseline.freeze_on_alert and not self.baseline.is_frozen:
                self.baseline.freeze()
                reasons.append("baseline frozen on alert")
        elif self.baseline.is_frozen:
            self._green_streak += 1
            if self._green_streak >= self.cooldown_steps:
                self.baseline.unfreeze()
                self._green_streak = 0
                reasons.append("baseline unfrozen after cooldown")

        is_alert = alert_level in (AlertLevel.YELLOW, AlertLevel.RED)
        for factor, raw_value in observation.factors.items():
            self.baseline.update(factor, observation.context, raw_value, is_alert=is_alert)

        return DetectionResult(
            step=observation.step,
            composite_score=composite,
            ewma_value=self.ewma_state.value,
            alert_level=alert_level,
            normalized_deviations=normalized_deviations,
            reasons=reasons,
            insufficient_factors=insufficient_factors,
            fallback_levels=fallback_levels,
            baseline_frozen=self.baseline.is_frozen,
            thresholds_status=self.thresholds_status,
        )
