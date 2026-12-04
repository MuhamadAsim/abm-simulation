"""Smoke and persistence tests for the Mesa 3 model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from cpabm.config import AppConfig
from cpabm.model import ChildProtectionModel, run_headless


def test_model_builds_and_runs_10_steps(
    default_config: AppConfig,
    seeded_rng: np.random.Generator,
) -> None:
    """Model initializes with config + seeded RNG and executes 10 steps cleanly."""
    model = ChildProtectionModel(config=default_config, rng=seeded_rng)
    for _ in range(10):
        model.step()

    assert model.current_step == 10
    df = model.step_recorder.to_dataframe()
    assert len(df) == 10
    assert list(df["step"]) == list(range(10))


def test_headless_no_stranger_run_persists_valid_run_folder(
    default_config: AppConfig,
    tmp_path: Path,
) -> None:
    """Headless no-stranger run writes all required run artifacts cleanly."""
    model, run_dir = run_headless(
        default_config,
        steps=120,
        output_base_dir=tmp_path,
        run_id="20261204-000000-42",
    )
    assert run_dir.exists()
    expected_files = [
        "manifest.json",
        "config_snapshot.yaml",
        "steps.parquet",
        "events.jsonl",
        "alerts.parquet",
        "baseline_snapshots.parquet",
    ]
    for fname in expected_files:
        assert (run_dir / fname).is_file(), f"Missing {fname}"

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_id"] == "20261204-000000-42"
    assert manifest["seed"] == 42
    assert manifest["n_steps"] == 120
    assert manifest["thresholds_status"] == "provisional"
    assert manifest["end_time"] is not None

    steps_table = pq.read_table(run_dir / "steps.parquet")
    assert steps_table.num_rows == 120
    assert len(model.strangers) == 0

    alerts_table = pq.read_table(run_dir / "alerts.parquet")
    assert alerts_table.num_rows == 0

    baseline_table = pq.read_table(run_dir / "baseline_snapshots.parquet")
    assert baseline_table.num_rows == 0


def test_interrupted_run_leaves_readable_files(
    default_config: AppConfig,
    tmp_path: Path,
) -> None:
    """An interrupted run flushes buffered records and produces valid Parquet/manifest files."""
    rng = np.random.default_rng(default_config.simulation.seed)
    model = ChildProtectionModel(
        config=default_config,
        rng=rng,
        record_to_disk=True,
        output_base_dir=tmp_path,
        run_id="20261204-000001-42",
    )
    assert model.run_recorder is not None
    run_dir = model.run_recorder.run_dir

    with pytest.raises(KeyboardInterrupt):
        try:
            for step_idx in range(75):
                if step_idx == 63:
                    raise KeyboardInterrupt("Simulated Ctrl-C")
                model.step()
        finally:
            model.close()

    steps_table = pq.read_table(run_dir / "steps.parquet")
    assert steps_table.num_rows == 63

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_steps"] == 63
    assert manifest["end_time"] is not None


def test_same_seed_identical(
    default_config: AppConfig,
    tmp_path: Path,
) -> None:
    """Two headless runs with identical config and seed produce identical steps.parquet."""
    _, run_dir_a = run_headless(default_config, steps=300, output_base_dir=tmp_path)
    _, run_dir_b = run_headless(default_config, steps=300, output_base_dir=tmp_path)

    assert run_dir_a != run_dir_b
    df_a = pd.read_parquet(run_dir_a / "steps.parquet")
    df_b = pd.read_parquet(run_dir_b / "steps.parquet")
    pd.testing.assert_frame_equal(df_a, df_b)
