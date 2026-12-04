"""Context key definition and parent fallback hierarchy (no Mesa imports)."""

from __future__ import annotations

from dataclasses import dataclass

WILDCARD = "*"


@dataclass(frozen=True)
class ContextKey:
    """Hashable context key composed of (time_of_day, day_type, season)."""

    time_of_day: str
    day_type: str
    season: str

    def drop_season(self) -> ContextKey:
        """Return coarser parent context dropping season."""
        return ContextKey(self.time_of_day, self.day_type, WILDCARD)

    def drop_day_type(self) -> ContextKey:
        """Return coarser parent context dropping both season and day_type."""
        return ContextKey(self.time_of_day, WILDCARD, WILDCARD)

    def global_key(self) -> ContextKey:
        """Return coarsest global context across all time/day/season buckets."""
        return ContextKey(WILDCARD, WILDCARD, WILDCARD)

    def fallback_chain(self) -> tuple[tuple[str, ContextKey], ...]:
        """Return ordered (level_name, ContextKey) candidates from finest to coarsest."""
        return (
            ("exact", self),
            ("drop_season", self.drop_season()),
            ("drop_day_type", self.drop_day_type()),
            ("global", self.global_key()),
        )

    def is_exact(self) -> bool:
        """Return True if no dimension is a wildcard."""
        return (
            self.time_of_day != WILDCARD
            and self.day_type != WILDCARD
            and self.season != WILDCARD
        )
