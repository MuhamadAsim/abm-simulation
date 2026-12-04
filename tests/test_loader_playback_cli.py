"""Tests for typed run loader, read-only playback, interrupted run loading, and CLI."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cpabm.cli import main as cli_main
from cpabm.config import AppConfig
from cpabm.control.commands import SpawnStranger
from cpabm.model import ChildProtectionModel, run_headless
from cpabm.recording.loader import list_runs, load_run
from cpabm.recording.playback import RunPlayback


def test_load_run_and_list_runs_by_id_and_path(
    default_config: AppConfig,
    tmp_path: Path,
) -> None:
    """load_run and list_runs load persisted runs accurately by ID or Path."""
    _, run_dir_1 = run_headless(
        default_config, steps=120, output_base_dir=tmp_path, run_id="20261205-000001-42"
    )
    _, run_dir_2 = run_headless(
        default_config, steps=50, output_base_dir=tmp_path, run_id="20261205-000002-42"
    )

    runs = list_runs(output_base_dir=tmp_path)
    assert len(runs) == 2
    assert runs[0].run_id == "20261205-000002-42"
    assert runs[1].run_id == "20261205-000001-42"

    data_by_id = load_run("20261205-000001-42", output_base_dir=tmp_path)
    data_by_path = load_run(run_dir_2)
    assert data_by_id.manifest.n_steps == 120
    assert len(data_by_id.steps) == 120
    assert not data_by_id.baseline_snapshots.empty
    assert data_by_path.manifest.n_steps == 50
    assert data_by_path.run_dir == run_dir_2


def test_load_run_works_on_interrupted_run(
    default_config: AppConfig,
    tmp_path: Path,
) -> None:
    """load_run cleanly loads a run interrupted mid-execution and tolerates partial event lines."""
    rng = np.random.default_rng(default_config.simulation.seed)
    model = ChildProtectionModel(
        config=default_config,
        rng=rng,
        record_to_disk=True,
        output_base_dir=tmp_path,
        run_id="20261205-interrupted-42",
    )
    assert model.run_recorder is not None
    run_dir = model.run_recorder.run_dir

    with pytest.raises(KeyboardInterrupt):
        try:
            for step_idx in range(80):
                if step_idx == 10:
                    model.enqueue_command(SpawnStranger(location="park", aggression=0.6))
                if step_idx == 67:
                    raise KeyboardInterrupt("Simulated Ctrl-C")
                model.step()
        finally:
            model.close()

    # Simulate a partially-written trailing event line left after crash
    with (run_dir / "events.jsonl").open("a", encoding="utf-8") as fh:
        fh.write('{"step": 67, "truncated": ')

    loaded = load_run("20261205-interrupted-42", output_base_dir=tmp_path)
    assert loaded.manifest.n_steps == 67
    assert len(loaded.steps) == 67
    assert len(loaded.events) >= 1


def test_playback_read_only_and_no_model_or_rng_imports(
    default_config: AppConfig,
    tmp_path: Path,
) -> None:
    """loader.py and playback.py never import model/mesa/numpy.random, and playback navigates."""
    rec_dir = Path(__file__).resolve().parents[1] / "src" / "cpabm" / "recording"
    for fname in ("loader.py", "playback.py"):
        tree = ast.parse((rec_dir / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "mesa" not in alias.name
                    assert "numpy.random" not in alias.name
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert "mesa" not in node.module
                assert "cpabm.model" not in node.module
                assert "numpy.random" not in node.module

    _, run_dir = run_headless(default_config, steps=110, output_base_dir=tmp_path)
    run_data = load_run(run_dir)
    pb = RunPlayback(run_data)

    assert pb.n_steps == 110
    assert pb.at_start is True
    assert pb.current_frame.step == 0

    f_next = pb.step_forward()
    assert f_next.step == 1
    f_seek = pb.seek(105)
    assert f_seek.step == 105
    assert len(pb.window(window_size=20)) == 20
    assert not pb.latest_baseline_at().empty

    f_back = pb.step_backward()
    assert f_back.step == 104
    pb.seek(9999)
    assert pb.at_end is True
    assert pb.current_frame.step == 109
    assert pb.reset().step == 0


def test_cli_run_list_replay_and_dashboard(
    project_root: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI subcommands run, list-runs, replay, and dashboard work end-to-end."""
    cfg_path = project_root / "configs" / "default.yaml"

    # Run via `python -m cpabm` subprocess to verify entrypoint end-to-end
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cpabm",
            "run",
            "--config",
            str(cfg_path),
            "--steps",
            "40",
            "--headless",
            "--output-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "steps=40" in proc.stdout

    runs = list_runs(output_base_dir=tmp_path)
    assert len(runs) == 1
    run_id = runs[0].run_id

    assert cli_main(["list-runs", "--output-dir", str(tmp_path)]) == 0
    list_out = capsys.readouterr().out
    assert run_id in list_out

    assert cli_main(["replay", run_id, "--output-dir", str(tmp_path)]) == 0
    replay_out = capsys.readouterr().out
    assert "steps_match=True" in replay_out
    assert "events_match=True" in replay_out

    launched: dict[str, object] = {}

    def _fake_launch(
        *,
        run_id: str | None = None,
        output_base_dir: Path | None = None,
        port: int = 8765,
    ) -> None:
        launched["run_id"] = run_id
        launched["output_base_dir"] = output_base_dir
        launched["port"] = port

    monkeypatch.setattr("cpabm.dashboard.launch_dashboard", _fake_launch)
    assert cli_main(["dashboard", "--run", run_id, "--output-dir", str(tmp_path)]) == 0
    dash_out = capsys.readouterr().out
    assert run_id in dash_out
    assert launched["run_id"] == run_id

    # Missing run fails cleanly
    assert cli_main(["replay", "nonexistent-run", "--output-dir", str(tmp_path)]) == 1
