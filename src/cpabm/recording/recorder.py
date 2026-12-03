"""Per-step factor logger exporting structured simulation records to pandas DataFrame."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class StepRecord:
    """Typed record capturing observed factors at a single simulation step."""

    step: int
    location: str
    duration: float
    trust_network: float
    stranger_proximity: float
    co_occurrence: float


class StepRecorder:
    """Collects per-step factor logs and converts them to a pandas DataFrame."""

    def __init__(self) -> None:
        """Initialize an empty list of step records."""
        self.records: list[StepRecord] = []

    def log(self, record: StepRecord) -> None:
        """Append a single StepRecord to the log."""
        # TODO(step-5): implement step record capture
        raise NotImplementedError

    def to_dataframe(self) -> pd.DataFrame:
        """Export recorded step logs as a pandas DataFrame."""
        # TODO(step-5): convert stored StepRecords to DataFrame
        raise NotImplementedError
