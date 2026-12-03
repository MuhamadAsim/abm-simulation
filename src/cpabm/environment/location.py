"""Location definitions tracking trust score, operating hours, and co-located agents."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Location:
    """Represents a physical setting (home, school, park) in the simulation."""

    name: str
    base_trust: float
    open_hour: int
    close_hour: int
    occupant_ids: set[int] = field(default_factory=set)

    def is_open(self, hour: int) -> bool:
        """Return whether the location is accessible at the given hour of day."""
        # TODO(step-2): implement operating hours check
        raise NotImplementedError

    def add_occupant(self, agent_id: int) -> None:
        """Register an agent as present at this location."""
        # TODO(step-2): implement occupant tracking
        raise NotImplementedError

    def remove_occupant(self, agent_id: int) -> None:
        """Remove an agent from this location's current occupants."""
        # TODO(step-2): implement occupant removal
        raise NotImplementedError
