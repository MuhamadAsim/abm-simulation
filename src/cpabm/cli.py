"""Command-line interface for running, replaying, listing, and viewing cpabm runs."""

from __future__ import annotations

import argparse
import importlib
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from cpabm.config import load_config
from cpabm.detection.thresholds import TippingPointRule
from cpabm.model import run_headless
from cpabm.recording.loader import list_runs, load_run, resolve_run_dir
from cpabm.recording.replay import replay_run
from cpabm.scenarios.park import ParkScenario
from cpabm.scenarios.school import SchoolScenario


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cpabm",
        description="Child Protection Agent-Based Model CLI.",
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    run_p = subparsers.add_parser("run", help="Run a simulation and persist run artifacts.")
    run_p.add_argument("--config", required=True, type=Path, help="Path to YAML config file.")
    run_p.add_argument("--steps", type=int, default=None, help="Number of steps to run.")
    run_p.add_argument(
        "--headless",
        action="store_true",
        help="Run headlessly (default execution mode for CLI runs).",
    )
    run_p.add_argument("--seed", type=int, default=None, help="Override RNG seed from config.")
    run_p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Base directory for run output folders (defaults to config recording path).",
    )

    replay_p = subparsers.add_parser(
        "replay", help="Replay a saved run and verify steps & events determinism."
    )
    replay_p.add_argument("run_id", help="Run ID or path to a saved run directory.")
    replay_p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Base runs directory when specifying a run ID.",
    )

    list_p = subparsers.add_parser("list-runs", help="List persisted simulation runs.")
    list_p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Base runs directory to scan.",
    )

    dash_p = subparsers.add_parser(
        "dashboard", help="Launch interactive Solara dashboard (live or saved run playback)."
    )
    dash_p.add_argument(
        "--run",
        default=None,
        help="Optional saved run ID or path to open in read-only playback mode.",
    )
    dash_p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Base runs directory when specifying a run ID.",
    )
    dash_p.add_argument("--port", type=int, default=8765, help="Solara server port.")

    return parser


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg = replace(cfg, simulation=replace(cfg.simulation, seed=int(args.seed)))

    rules: list[TippingPointRule] = []
    if cfg.simulation.scenario_name == "school":
        rules.append(SchoolScenario().tipping_point_rule())
    elif cfg.simulation.scenario_name == "park":
        rules.append(ParkScenario().tipping_point_rule(cfg))

    model, run_dir = run_headless(
        cfg,
        steps=args.steps,
        tipping_point_rules=rules,
        output_base_dir=args.output_dir,
    )
    assert model.run_recorder is not None
    print(
        f"run_id={model.run_recorder.run_id} "
        f"steps={model.current_step} "
        f"thresholds={model.detector.thresholds_status} "
        f"alerts={len(model.alert_history)} "
        f"dir={run_dir}"
    )
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    run_dir = resolve_run_dir(args.run_id, output_base_dir=args.output_dir)
    result = replay_run(run_dir, verify=True)
    print(
        f"run_id={result.run_id} "
        f"steps={result.n_steps} "
        f"steps_match={result.matches} "
        f"events_match={result.events_match}"
    )
    return 0 if (result.matches and result.events_match) else 1


def _cmd_list_runs(args: argparse.Namespace) -> int:
    summaries = list_runs(output_base_dir=args.output_dir)
    if not summaries:
        print("No saved runs found.")
        return 0

    header = f"{'RUN_ID':<24} {'SCENARIO':<10} {'SEED':<6} {'STEPS':<7} {'STATUS':<12} {'END_TIME'}"
    print(header)
    for item in summaries:
        end_str = item.end_time or "interrupted"
        print(
            f"{item.run_id:<24} {item.scenario:<10} {item.seed:<6} "
            f"{item.n_steps:<7} {item.thresholds_status:<12} {end_str}"
        )
    return 0


def _cmd_dashboard(args: argparse.Namespace) -> int:
    if args.run is not None:
        run_data = load_run(args.run, output_base_dir=args.output_dir)
        print(
            f"Validated playback run: {run_data.manifest.run_id} "
            f"({len(run_data.steps)} steps)"
        )

    try:
        dash_mod = importlib.import_module("cpabm.dashboard")
    except ModuleNotFoundError:
        print("Dashboard UI will be available in Checkpoint E (cpabm.dashboard not yet installed).")
        return 0

    launch = getattr(dash_mod, "launch_dashboard", None)
    if launch is None:
        print("cpabm.dashboard does not expose launch_dashboard yet.")
        return 0
    launch(run_id=args.run, output_base_dir=args.output_dir, port=args.port)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m cpabm ...`."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.subcommand == "run":
            return _cmd_run(args)
        if args.subcommand == "replay":
            return _cmd_replay(args)
        if args.subcommand == "list-runs":
            return _cmd_list_runs(args)
        if args.subcommand == "dashboard":
            return _cmd_dashboard(args)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return 1
    return 1
