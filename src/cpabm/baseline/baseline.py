"""Per-factor, per-context exponentially weighted mean/variance baseline (no Mesa imports)."""

from __future__ import annotations

from dataclasses import dataclass

from cpabm.baseline.context import ContextKey


@dataclass
class FactorBaseline:
    """Running exponentially weighted mean and variance for a single (factor, context) pair."""

    mean: float = 0.0
    variance: float = 1.0
    count: int = 0


class BaselineTracker:
    """Maintains per-factor, per-context baselines with configurable learning rates and freeze."""

    def __init__(
        self,
        alpha_default: float,
        alpha_risk_factors: float,
        freeze_on_alert: bool,
    ) -> None:
        """Initialize baseline learning rates and alert-freeze policy."""
        self.alpha_default = alpha_default
        self.alpha_risk_factors = alpha_risk_factors
        self.freeze_on_alert = freeze_on_alert
        self._stats: dict[tuple[str, ContextKey], FactorBaseline] = {}

    def update(
        self,
        factor_name: str,
        context: ContextKey,
        value: float,
        is_alert: bool = False,
    ) -> FactorBaseline:
        """Update the EW mean and variance for a factor/context unless frozen."""
        # TODO(step-6): implement EW mean/variance update with freeze_on_alert guard
        raise NotImplementedError

    def get_stats(self, factor_name: str, context: ContextKey) -> FactorBaseline:
        """Retrieve current baseline statistics for a factor and context."""
        # TODO(step-6): implement lookup with cold-start defaults
        raise NotImplementedError
