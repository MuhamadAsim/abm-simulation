"""Context key definition for time-varying baseline conditioning (no Mesa imports)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ContextKey:
    """Hashable context key composed of (time_of_day, day_type, season)."""

    time_of_day: str
    day_type: str
    season: str
