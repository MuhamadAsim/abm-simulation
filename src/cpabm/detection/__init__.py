"""Pure Python/NumPy anomaly detection subpackage (no Mesa imports)."""

from cpabm.detection.anomaly_score import compute_composite_score
from cpabm.detection.detector import AnomalyDetector, DetectionResult, Observation
from cpabm.detection.deviation import compute_z_score, normalize_deviation
from cpabm.detection.ewma import EWMAState, update_ewma
from cpabm.detection.thresholds import AlertLevel, classify_alert

__all__ = [
    "AlertLevel",
    "AnomalyDetector",
    "DetectionResult",
    "EWMAState",
    "Observation",
    "classify_alert",
    "compute_composite_score",
    "compute_z_score",
    "normalize_deviation",
    "update_ewma",
]
