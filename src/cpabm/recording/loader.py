"""Read-only typed loader for persisted simulation run directories."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from cpabm.config import AppConfig, load_config
from cpabm.recording.recorder import ALERTS_SCHEMA, BASELINE_SNAPSHOTS_SCHEMA, STEPS_SCHEMA


@dataclass(frozen=True)
class RunManifest:
    """Typed provenance metadata loaded from manifest.json."""

    run_id: str
    seed: int
    git_commit: str
    library_versions: dict[str, str]
    thresholds_status: str
    scenario: str
    start_time: str
    end_time: str | None
    n_steps: int
    schema_version: str


@dataclass(frozen=True)
class RunSummary:
    """Lightweight summary entry used by list_runs()."""

    run_id: str
    run_dir: Path
    scenario: str
    seed: int
    n_steps: int
    thresholds_status: str
    start_time: str
    end_time: str | None


@dataclass(frozen=True)
class RunData:
    """Typed container holding all persisted artifacts for a single simulation run."""

    manifest: RunManifest
    config: AppConfig
    steps: pd.DataFrame
    events: list[dict[str, Any]]
    alerts: pd.DataFrame
    baseline_snapshots: pd.DataFrame
    run_dir: Path


def default_runs_dir() -> Path:
    """Return the default outputs/runs Path using pathlib."""
    return Path("outputs", "runs")


def resolve_run_dir(
    run_id_or_path: str | Path,
    *,
    output_base_dir: Path | None = None,
) -> Path:
    """Resolve a run_id or directory path to an existing run folder."""
    candidate = Path(run_id_or_path)
    if candidate.is_dir() and (candidate / "manifest.json").is_file():
        return candidate

    base = output_base_dir if output_base_dir is not None else default_runs_dir()
    by_id = base / str(run_id_or_path)
    if by_id.is_dir() and (by_id / "manifest.json").is_file():
        return by_id

    raise FileNotFoundError(
        f"Run '{run_id_or_path}' not found (checked '{candidate}' and '{by_id}')."
    )


def _parse_manifest(path: Path) -> RunManifest:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return RunManifest(
        run_id=str(raw["run_id"]),
        seed=int(raw["seed"]),
        git_commit=str(raw.get("git_commit", "unknown")),
        library_versions={
            str(k): str(v) for k, v in dict(raw.get("library_versions", {})).items()
        },
        thresholds_status=str(raw.get("thresholds_status", "provisional")),
        scenario=str(raw.get("scenario", "default")),
        start_time=str(raw.get("start_time", "")),
        end_time=None if raw.get("end_time") is None else str(raw["end_time"]),
        n_steps=int(raw.get("n_steps", 0)),
        schema_version=str(raw.get("schema_version", "1.0.0")),
    )


def _read_parquet_or_empty(path: Path, empty_df: pd.DataFrame) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size == 0:
        return empty_df
    return pd.read_parquet(path)


def _read_events_resilient(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                # Ignore trailing incomplete JSON line if interrupted mid-write
                continue
            if isinstance(parsed, dict):
                events.append(parsed)
    return events


def load_run(
    run_id_or_path: str | Path,
    *,
    output_base_dir: Path | None = None,
) -> RunData:
    """Load a persisted run (complete or interrupted) into typed RunData."""
    run_dir = resolve_run_dir(run_id_or_path, output_base_dir=output_base_dir)
    manifest = _parse_manifest(run_dir / "manifest.json")
    config = load_config(run_dir / "config_snapshot.yaml")
    steps = _read_parquet_or_empty(
        run_dir / "steps.parquet", STEPS_SCHEMA.empty_table().to_pandas()
    )
    alerts = _read_parquet_or_empty(
        run_dir / "alerts.parquet", ALERTS_SCHEMA.empty_table().to_pandas()
    )
    baseline_snapshots = _read_parquet_or_empty(
        run_dir / "baseline_snapshots.parquet",
        BASELINE_SNAPSHOTS_SCHEMA.empty_table().to_pandas(),
    )
    events = _read_events_resilient(run_dir / "events.jsonl")

    return RunData(
        manifest=manifest,
        config=config,
        steps=steps,
        events=events,
        alerts=alerts,
        baseline_snapshots=baseline_snapshots,
        run_dir=run_dir,
    )


def list_runs(output_base_dir: Path | None = None) -> list[RunSummary]:
    """List available runs sorted newest-first."""
    base = output_base_dir if output_base_dir is not None else default_runs_dir()
    if not base.is_dir():
        return []

    summaries: list[RunSummary] = []
    for entry in base.iterdir():
        manifest_path = entry / "manifest.json"
        if not entry.is_dir() or not manifest_path.is_file():
            continue
        manifest = _parse_manifest(manifest_path)
        summaries.append(
            RunSummary(
                run_id=manifest.run_id,
                run_dir=entry,
                scenario=manifest.scenario,
                seed=manifest.seed,
                n_steps=manifest.n_steps,
                thresholds_status=manifest.thresholds_status,
                start_time=manifest.start_time,
                end_time=manifest.end_time,
            )
        )

    summaries.sort(key=lambda s: (s.start_time, s.run_id), reverse=True)
    return summaries
