"""Location definitions tracking trust score, operating hours, and co-located agents."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Location:
    """Represents a physical setting (home, school, park) in the simulation."""

    name: str
    trust_score: float
    open_hour: int
    close_hour: int
    occupant_ids: set[str] = field(default_factory=set)

    def is_open(self, hour: int) -> bool:
        """Return whether the location is accessible at the given hour of day (0-23)."""
        if self.open_hour == 0 and self.close_hour >= 24:
            return True
        if self.open_hour <= self.close_hour:
            return self.open_hour <= hour < self.close_hour
        return hour >= self.open_hour or hour < self.close_hour

    def add_occupant(self, agent_id: str) -> None:
        """Register an agent as present at this location."""
        self.occupant_ids.add(agent_id)

    def remove_occupant(self, agent_id: str) -> None:
        """Remove an agent from this location's current occupants."""
        self.occupant_ids.discard(agent_id)

    def has_occupant(self, agent_id: str) -> bool:
        """Check whether an agent is currently co-located at this location."""
        return agent_id in self.occupant_ids
