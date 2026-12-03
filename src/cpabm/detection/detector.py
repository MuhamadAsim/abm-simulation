"""Detection orchestrator combining baseline, deviations, EWMA, and alerts (no Mesa imports)."""

from __future__ import annotations

from dataclasses import dataclass

from cpabm.baseline.baseline import BaselineTracker
from cpabm.baseline.context import ContextKey
from cpabm.config import DetectionConfig
from cpabm.detection.ewma import EWMAState
from cpabm.detection.thresholds import AlertLevel


@dataclass(frozen=True)
class Observation:
    """Plain per-step observation input decoupled from simulation internals."""

    step: int
    context: ContextKey
    factors: dict[str, float]


@dataclass(frozen=True)
class DetectionResult:
    """Structured per-step output emitted by AnomalyDetector."""

    step: int
    composite_score: float
    ewma_value: float
    alert_level: AlertLevel
    normalized_deviations: dict[str, float]


class AnomalyDetector:
    """Orchestrates baseline updates, deviation normalization, EWMA, and alert classification."""

    def __init__(self, baseline: BaselineTracker, config: DetectionConfig) -> None:
        """Initialize the detector with a baseline tracker and detection configuration."""
        self.baseline = baseline
        self.config = config
        self.ewma_state = EWMAState()

    def process_step(self, observation: Observation) -> DetectionResult:
        """Run one detection step on a plain Observation and return DetectionResult."""
        # TODO(step-7): orchestrate deviation, composite score, EWMA, threshold, and baseline update
        raise NotImplementedError
