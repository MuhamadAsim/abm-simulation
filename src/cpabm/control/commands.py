"""Typed frozen command dataclasses and thread-safe CommandQueue."""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass
from typing import Any, Literal

CommandSource = Literal["ui", "script", "scenario"]
DwellMode = Literal["extend_current", "set_once", "set_persistent"]


@dataclass(frozen=True)
class SpawnStranger:
    """Introduce a new stranger agent at a location with given aggression and trust."""

    location: str
    aggression: float
    initial_trust: float | None = None


@dataclass(frozen=True)
class SetAggression:
    """Update the aggression level of any non-child agent starting next step."""

    agent_id: str
    aggression: float


@dataclass(frozen=True)
class SetDwell:
    """Modify child dwell time at a location."""

    location: str
    minutes: int
    mode: DwellMode


@dataclass(frozen=True)
class ForceNextLocation:
    """Override the next destination of the child or another agent."""

    agent_id: str
    location: str
    at_step: int | None = None


@dataclass(frozen=True)
class SetTrust:
    """Directly set the trust edge weight between child and agent_id in [0, 1]."""

    agent_id: str
    value: float


@dataclass(frozen=True)
class RemoveAgent:
    """Remove a non-child agent from the simulation."""

    agent_id: str


@dataclass(frozen=True)
class SetContext:
    """Override simulated clock season and/or day type."""

    term_or_holiday: str | None = None
    day_type: str | None = None
    clear: bool = False


@dataclass(frozen=True)
class Pause:
    """Control-plane command pausing interactive execution."""


@dataclass(frozen=True)
class Resume:
    """Control-plane command resuming interactive execution."""


@dataclass(frozen=True)
class SetSpeed:
    """Control-plane command adjusting interactive simulation playback speed."""

    steps_per_second: float


SimulationCommand = (
    SpawnStranger
    | SetAggression
    | SetDwell
    | ForceNextLocation
    | SetTrust
    | RemoveAgent
    | SetContext
)
ControlCommand = Pause | Resume | SetSpeed
Command = SimulationCommand | ControlCommand


@dataclass(frozen=True)
class QueuedCommand:
    """Command paired with origin metadata for deterministic start-of-step execution."""

    command: Command
    source: CommandSource = "script"
    ground_truth_label: str | None = None


@dataclass(frozen=True)
class CommandResult:
    """Outcome of validating and executing a command."""

    step: int
    command_type: str
    status: Literal["applied", "rejected"]
    message: str
    source: CommandSource
    ground_truth_label: str
    params: dict[str, Any]
    near_stranger: bool | None = None


@dataclass(frozen=True)
class UIActionRecord:
    """Record of a control-plane UI action (not logged to simulation events.jsonl)."""

    step: int
    command_type: str
    status: Literal["applied", "rejected"]
    message: str
    params: dict[str, Any]


class CommandQueue:
    """Thread-safe FIFO queue ensuring commands are applied only at step boundaries."""

    def __init__(self) -> None:
        """Initialize an empty command queue."""
        self._lock = threading.Lock()
        self._items: list[QueuedCommand] = []

    def enqueue(
        self,
        command: Command,
        *,
        source: CommandSource = "script",
        ground_truth_label: str | None = None,
    ) -> None:
        """Add a command to the pending queue."""
        with self._lock:
            self._items.append(
                QueuedCommand(
                    command=command,
                    source=source,
                    ground_truth_label=ground_truth_label,
                )
            )

    def drain(self) -> list[QueuedCommand]:
        """Atomically pop and return all pending commands in FIFO order."""
        with self._lock:
            items = list(self._items)
            self._items.clear()
            return items

    def pending_count(self) -> int:
        """Return the number of queued commands waiting for the next step."""
        with self._lock:
            return len(self._items)


def command_to_params(command: Command) -> dict[str, Any]:
    """Serialize a command dataclass into a plain JSON-compatible dictionary."""
    return asdict(command)


def command_from_dict(command_type: str, params: dict[str, Any]) -> SimulationCommand:
    """Reconstruct a SimulationCommand dataclass from an event log entry."""
    if command_type == "SpawnStranger":
        return SpawnStranger(
            location=str(params["location"]),
            aggression=float(params["aggression"]),
            initial_trust=(
                None if params.get("initial_trust") is None else float(params["initial_trust"])
            ),
        )
    if command_type == "SetAggression":
        return SetAggression(
            agent_id=str(params["agent_id"]),
            aggression=float(params["aggression"]),
        )
    if command_type == "SetDwell":
        mode_val = str(params["mode"])
        if mode_val not in ("extend_current", "set_once", "set_persistent"):
            raise ValueError(f"Invalid SetDwell mode '{mode_val}'.")
        return SetDwell(
            location=str(params["location"]),
            minutes=int(params["minutes"]),
            mode=mode_val,  # type: ignore[arg-type]
        )
    if command_type == "ForceNextLocation":
        return ForceNextLocation(
            agent_id=str(params["agent_id"]),
            location=str(params["location"]),
            at_step=None if params.get("at_step") is None else int(params["at_step"]),
        )
    if command_type == "SetTrust":
        return SetTrust(
            agent_id=str(params["agent_id"]),
            value=float(params["value"]),
        )
    if command_type == "RemoveAgent":
        return RemoveAgent(agent_id=str(params["agent_id"]))
    if command_type == "SetContext":
        return SetContext(
            term_or_holiday=(
                None if params.get("term_or_holiday") is None else str(params["term_or_holiday"])
            ),
            day_type=None if params.get("day_type") is None else str(params["day_type"]),
            clear=bool(params.get("clear", False)),
        )
    raise ValueError(f"Unknown simulation command_type: '{command_type}'.")
