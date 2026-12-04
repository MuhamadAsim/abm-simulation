"""Per-factor, per-context exponentially weighted mean/variance baseline (no Mesa imports)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from cpabm.baseline.context import ContextKey

DEFAULT_RISK_FACTORS: frozenset[str] = frozenset({"trust_network", "stranger_proximity"})


@dataclass
class FactorBaseline:
    """Running exponentially weighted mean and variance for a single (factor, context) pair."""

    mean: float = 0.0
    variance: float = 0.0
    count: int = 0

    def safe_std(self, min_std: float) -> float:
        """Return standard deviation floored at min_std."""
        return max(math.sqrt(max(0.0, self.variance)), min_std)


@dataclass(frozen=True)
class ResolvedBaseline:
    """Baseline lookup result including which fallback level satisfied min_samples."""

    stats: FactorBaseline
    fallback_level: str
    resolved_context: ContextKey


class BaselineTracker:
    """Maintains per-factor, per-context EW baselines with hierarchical fallback and freeze."""

    def __init__(
        self,
        alpha_default: float,
        alpha_risk_factors: float,
        freeze_on_alert: bool,
        min_samples: int = 10,
        min_std: float = 1e-3,
        risk_factors: frozenset[str] = DEFAULT_RISK_FACTORS,
    ) -> None:
        """Initialize baseline learning rates, cold-start threshold, std floor, and freeze state."""
        self.alpha_default = float(alpha_default)
        self.alpha_risk_factors = float(alpha_risk_factors)
        self.freeze_on_alert = bool(freeze_on_alert)
        self.min_samples = int(min_samples)
        self.min_std = float(min_std)
        self.risk_factors = risk_factors
        self._frozen: bool = False
        self._stats: dict[tuple[str, ContextKey], FactorBaseline] = {}

    @property
    def is_frozen(self) -> bool:
        """Return True if baseline updates are currently paused."""
        return self._frozen

    def freeze(self) -> None:
        """Freeze baseline updates (e.g. during yellow/red alert)."""
        self._frozen = True

    def unfreeze(self) -> None:
        """Resume baseline updates after cooldown."""
        self._frozen = False

    def alpha_for(self, factor_name: str) -> float:
        """Return learning rate alpha for a factor (slower for risk factors)."""
        return (
            self.alpha_risk_factors if factor_name in self.risk_factors else self.alpha_default
        )

    def _update_single(self, factor_name: str, key: ContextKey, value: float) -> FactorBaseline:
        entry = self._stats.get((factor_name, key))
        if entry is None:
            entry = FactorBaseline(mean=float(value), variance=0.0, count=1)
            self._stats[(factor_name, key)] = entry
            return entry

        alpha = self.alpha_for(factor_name)
        delta = float(value) - entry.mean
        entry.mean = entry.mean + alpha * delta
        entry.variance = (1.0 - alpha) * (entry.variance + alpha * delta * delta)
        entry.count += 1
        return entry

    def update(
        self,
        factor_name: str,
        context: ContextKey,
        value: float,
        is_alert: bool = False,
    ) -> FactorBaseline | None:
        """Update exact and parent fallback contexts unless frozen or alert-blocked."""
        if self._frozen or (is_alert and self.freeze_on_alert):
            return self._stats.get((factor_name, context))

        exact_entry: FactorBaseline | None = None
        seen: set[ContextKey] = set()
        for level, key in context.fallback_chain():
            if key in seen:
                continue
            seen.add(key)
            updated = self._update_single(factor_name, key, value)
            if level == "exact":
                exact_entry = updated
        return exact_entry

    def resolve(self, factor_name: str, context: ContextKey) -> ResolvedBaseline | None:
        """Resolve baseline stats using hierarchical fallback; return None on cold start."""
        for level, key in context.fallback_chain():
            entry = self._stats.get((factor_name, key))
            if entry is not None and entry.count >= self.min_samples:
                return ResolvedBaseline(
                    stats=entry,
                    fallback_level=level,
                    resolved_context=key,
                )
        return None

    def get_stats(self, factor_name: str, context: ContextKey) -> FactorBaseline | None:
        """Retrieve resolved baseline statistics for a factor/context, or None if cold start."""
        resolved = self.resolve(factor_name, context)
        return resolved.stats if resolved is not None else None

    def get_exact_stats(self, factor_name: str, context: ContextKey) -> FactorBaseline | None:
        """Retrieve raw exact-context statistics without fallback."""
        return self._stats.get((factor_name, context))

    def snapshot(
        self,
        *,
        step: int = 0,
        include_fallbacks: bool = False,
    ) -> pd.DataFrame:
        """Return a DataFrame snapshot of stored baseline statistics."""
        rows: list[dict[str, object]] = []
        for (factor, key), stats in sorted(
            self._stats.items(),
            key=lambda item: (
                item[0][0],
                item[0][1].time_of_day,
                item[0][1].day_type,
                item[0][1].season,
            ),
        ):
            if not include_fallbacks and not key.is_exact():
                continue
            rows.append(
                {
                    "step": step,
                    "factor": factor,
                    "time_bucket": key.time_of_day,
                    "day_type": key.day_type,
                    "season": key.season,
                    "mean": stats.mean,
                    "variance": stats.variance,
                    "std": stats.safe_std(self.min_std),
                    "count": stats.count,
                }
            )
        if not rows:
            return pd.DataFrame(
                columns=[
                    "step",
                    "factor",
                    "time_bucket",
                    "day_type",
                    "season",
                    "mean",
                    "variance",
                    "std",
                    "count",
                ]
            )
        return pd.DataFrame(rows)
