"""Per-step factor logger and buffered disk persistence for simulation runs."""

from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any

import joblib
import matplotlib
import mesa
import networkx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
import solara
import yaml

from cpabm.config import AppConfig, save_config


@dataclass(frozen=True)
class StepRecord:
    """Typed record capturing observed factors, state, and optional detection outputs."""

    step: int
    run_phase: str
    minute_of_day: int
    hour: int
    day_index: int
    day_type: str
    season: str
    time_bucket: str
    location: str
    duration: float
    trust_network: float
    stranger_proximity: float
    co_occurrence: float
    child_planned_dwell: float = 0.0
    child_next_location: str = ""
    parent_location: str = ""
    teacher_location: str = ""
    friend_location: str = ""
    trust_parent: float = 0.0
    trust_teacher: float = 0.0
    trust_friend: float = 0.0
    max_stranger_trust: float = 0.0
    stranger_trust_growth_rate: float = 0.0
    agent_locations_json: str = "{}"
    trust_values_json: str = "{}"
    agent_aggressions_json: str = "{}"
    comp_duration: float | None = None
    comp_trust_network: float | None = None
    comp_stranger_proximity: float | None = None
    comp_co_occurrence: float | None = None
    composite_score: float | None = None
    ewma: float | None = None
    alert_state: str | None = None


@dataclass(frozen=True)
class AlertRecord:
    """Typed record for an alert event written to alerts.parquet."""

    step: int
    level: str
    reasons_json: str
    components_json: str


@dataclass(frozen=True)
class BaselineSnapshotRow:
    """Typed record for periodic baseline statistics written to baseline_snapshots.parquet."""

    step: int
    factor: str
    time_bucket: str
    day_type: str
    season: str
    mean: float
    variance: float
    count: int


STEPS_SCHEMA = pa.schema(
    [
        ("step", pa.int64()),
        ("run_phase", pa.string()),
        ("minute_of_day", pa.int32()),
        ("hour", pa.int32()),
        ("day_index", pa.int32()),
        ("day_type", pa.string()),
        ("season", pa.string()),
        ("time_bucket", pa.string()),
        ("location", pa.string()),
        ("duration", pa.float64()),
        ("trust_network", pa.float64()),
        ("stranger_proximity", pa.float64()),
        ("co_occurrence", pa.float64()),
        ("child_planned_dwell", pa.float64()),
        ("child_next_location", pa.string()),
        ("parent_location", pa.string()),
        ("teacher_location", pa.string()),
        ("friend_location", pa.string()),
        ("trust_parent", pa.float64()),
        ("trust_teacher", pa.float64()),
        ("trust_friend", pa.float64()),
        ("max_stranger_trust", pa.float64()),
        ("stranger_trust_growth_rate", pa.float64()),
        ("agent_locations_json", pa.string()),
        ("trust_values_json", pa.string()),
        ("agent_aggressions_json", pa.string()),
        ("comp_duration", pa.float64()),
        ("comp_trust_network", pa.float64()),
        ("comp_stranger_proximity", pa.float64()),
        ("comp_co_occurrence", pa.float64()),
        ("composite_score", pa.float64()),
        ("ewma", pa.float64()),
        ("alert_state", pa.string()),
    ]
)

ALERTS_SCHEMA = pa.schema(
    [
        ("step", pa.int64()),
        ("level", pa.string()),
        ("reasons_json", pa.string()),
        ("components_json", pa.string()),
    ]
)

BASELINE_SNAPSHOTS_SCHEMA = pa.schema(
    [
        ("step", pa.int64()),
        ("factor", pa.string()),
        ("time_bucket", pa.string()),
        ("day_type", pa.string()),
        ("season", pa.string()),
        ("mean", pa.float64()),
        ("variance", pa.float64()),
        ("count", pa.int64()),
    ]
)


def _git_commit_sha() -> str:
    """Return current git commit SHA if available, otherwise 'unknown'."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=2,
        )
        return proc.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _library_versions() -> dict[str, str]:
    """Collect versions of core runtime dependencies for run provenance."""
    return {
        "python": platform.python_version(),
        "mesa": str(getattr(mesa, "__version__", "unknown")),
        "numpy": str(getattr(np, "__version__", "unknown")),
        "pandas": str(getattr(pd, "__version__", "unknown")),
        "networkx": str(getattr(networkx, "__version__", "unknown")),
        "scipy": str(getattr(scipy, "__version__", "unknown")),
        "pyarrow": str(getattr(pa, "__version__", "unknown")),
        "matplotlib": str(getattr(matplotlib, "__version__", "unknown")),
        "joblib": str(getattr(joblib, "__version__", "unknown")),
        "solara": str(getattr(solara, "__version__", "unknown")),
        "pyyaml": str(getattr(yaml, "__version__", "unknown")),
    }


def make_run_id(
    seed: int,
    now: datetime | None = None,
    output_base_dir: Path | None = None,
) -> str:
    """Generate a collision-safe run identifier formatted as YYYYMMDD-HHMMSS-<seed>[-N]."""
    ts = now or datetime.now(UTC)
    base_id = f"{ts.strftime('%Y%m%d-%H%M%S')}-{seed}"
    if output_base_dir is None:
        return base_id
    candidate = base_id
    counter = 1
    while (output_base_dir / candidate).exists():
        candidate = f"{base_id}-{counter}"
        counter += 1
    return candidate


class StepRecorder:
    """In-memory per-step factor logger exporting records to a pandas DataFrame."""

    def __init__(self) -> None:
        """Initialize an empty list of step records."""
        self.records: list[StepRecord] = []

    def log(self, record: StepRecord) -> None:
        """Append a single StepRecord to the log."""
        self.records.append(record)

    def to_dataframe(self) -> pd.DataFrame:
        """Export recorded step logs as a pandas DataFrame matching STEPS_SCHEMA."""
        if not self.records:
            return STEPS_SCHEMA.empty_table().to_pandas()
        table = pa.Table.from_pylist([asdict(r) for r in self.records], schema=STEPS_SCHEMA)
        return table.to_pandas()


class RunRecorder:
    """Buffered disk persistence writing a complete run directory under outputs/runs/<run_id>/."""

    def __init__(
        self,
        config: AppConfig,
        output_base_dir: Path | None = None,
        run_id: str | None = None,
        thresholds_status: str = "provisional",
    ) -> None:
        """Create the run directory, write initial metadata, and open buffered writers."""
        self.config = config
        base = output_base_dir if output_base_dir is not None else config.recording.output_dir
        base.mkdir(parents=True, exist_ok=True)
        if run_id is not None:
            self.run_id = run_id
            self.run_dir = base / run_id
            self.run_dir.mkdir(parents=True, exist_ok=True)
        else:
            base_id = make_run_id(config.simulation.seed)
            candidate = base_id
            counter = 1
            while True:
                target_dir = base / candidate
                try:
                    target_dir.mkdir(parents=False, exist_ok=False)
                    self.run_id = candidate
                    self.run_dir = target_dir
                    break
                except FileExistsError:
                    candidate = f"{base_id}-{counter}"
                    counter += 1

        self.flush_every_n_steps = max(1, config.recording.flush_every_n_steps)
        self.thresholds_status = thresholds_status
        self.start_time = datetime.now(UTC).isoformat()
        self.end_time: str | None = None
        self.n_steps: int = 0
        self._closed: bool = False

        self._step_buffer: list[dict[str, Any]] = []
        self._alert_buffer: list[dict[str, Any]] = []
        self._baseline_buffer: list[dict[str, Any]] = []

        self._steps_path = self.run_dir / "steps.parquet"
        self._alerts_path = self.run_dir / "alerts.parquet"
        self._baseline_path = self.run_dir / "baseline_snapshots.parquet"
        self._events_path = self.run_dir / "events.jsonl"
        self._manifest_path = self.run_dir / "manifest.json"
        self._config_path = self.run_dir / "config_snapshot.yaml"

        save_config(config, self._config_path)
        self._write_manifest()

        self._steps_writer = pq.ParquetWriter(self._steps_path, STEPS_SCHEMA)
        self._alerts_writer = pq.ParquetWriter(self._alerts_path, ALERTS_SCHEMA)
        self._baseline_writer = pq.ParquetWriter(self._baseline_path, BASELINE_SNAPSHOTS_SCHEMA)
        self._events_file = self._events_path.open("a", encoding="utf-8")

    def __enter__(self) -> RunRecorder:
        """Enter context manager."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Ensure buffered data is flushed and files are closed on exit or interrupt."""
        self.close()

    def _write_manifest(self) -> None:
        manifest = {
            "run_id": self.run_id,
            "seed": self.config.simulation.seed,
            "git_commit": _git_commit_sha(),
            "library_versions": _library_versions(),
            "thresholds_status": self.thresholds_status,
            "scenario": self.config.simulation.scenario_name,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "n_steps": self.n_steps,
            "schema_version": self.config.recording.schema_version,
        }
        with self._manifest_path.open("w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)

    def set_thresholds_status(self, status: str) -> None:
        """Update thresholds status in manifest metadata."""
        self.thresholds_status = status

    def log_step(self, record: StepRecord) -> None:
        """Buffer a step record and flush to Parquet periodically."""
        if self._closed:
            raise RuntimeError("Cannot log step after RunRecorder is closed.")
        self._step_buffer.append(asdict(record))
        self.n_steps += 1
        if len(self._step_buffer) >= self.flush_every_n_steps:
            self.flush()

    def log_alert(self, alert: AlertRecord) -> None:
        """Buffer an alert record."""
        if self._closed:
            raise RuntimeError("Cannot log alert after RunRecorder is closed.")
        self._alert_buffer.append(asdict(alert))

    def log_baseline_snapshot(self, rows: list[BaselineSnapshotRow]) -> None:
        """Buffer baseline snapshot rows."""
        if self._closed:
            raise RuntimeError("Cannot log baseline snapshot after RunRecorder is closed.")
        for row in rows:
            self._baseline_buffer.append(asdict(row))

    def log_event(
        self,
        *,
        step: int,
        event_type: str,
        params: dict[str, Any],
        source: str = "system",
        ground_truth_label: str = "none",
        status: str = "applied",
        command_type: str | None = None,
        near_stranger: bool | None = None,
        error: str | None = None,
    ) -> None:
        """Immediately append and flush an event line to events.jsonl."""
        if self._closed:
            raise RuntimeError("Cannot log event after RunRecorder is closed.")
        payload: dict[str, Any] = {
            "step": step,
            "event_type": event_type,
            "params": params,
            "source": source,
            "ground_truth_label": ground_truth_label,
            "status": status,
        }
        if command_type is not None:
            payload["command_type"] = command_type
        if near_stranger is not None:
            payload["near_stranger"] = near_stranger
        if error is not None:
            payload["error"] = error
        self._events_file.write(json.dumps(payload) + "\n")
        self._events_file.flush()

    def _flush_table(
        self,
        buffer: list[dict[str, Any]],
        writer: pq.ParquetWriter,
        schema: pa.Schema,
    ) -> None:
        if not buffer:
            return
        table = pa.Table.from_pylist(buffer, schema=schema)
        writer.write_table(table)
        buffer.clear()

    def flush(self) -> None:
        """Flush buffered step, alert, and baseline rows to Parquet and update manifest."""
        if self._closed:
            return
        self._flush_table(self._step_buffer, self._steps_writer, STEPS_SCHEMA)
        self._flush_table(self._alert_buffer, self._alerts_writer, ALERTS_SCHEMA)
        self._flush_table(self._baseline_buffer, self._baseline_writer, BASELINE_SNAPSHOTS_SCHEMA)
        self._events_file.flush()
        self._write_manifest()

    def close(self) -> None:
        """Flush remaining buffers, close writers cleanly, and finalize manifest.json."""
        if self._closed:
            return
        try:
            self.flush()
            self.end_time = datetime.now(UTC).isoformat()
            self._write_manifest()
        finally:
            self._steps_writer.close()
            self._alerts_writer.close()
            self._baseline_writer.close()
            self._events_file.close()
            self._closed = True
