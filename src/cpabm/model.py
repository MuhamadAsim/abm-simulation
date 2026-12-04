"""Mesa 3 Model orchestrating agents, commands, detection, locations, trust, and recording."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from statistics import median
from typing import Any, Literal

import mesa
import numpy as np

from cpabm.agents.child import ChildAgent
from cpabm.agents.known_individual import KnownIndividualAgent, KnownRole
from cpabm.agents.stranger import StrangerAgent
from cpabm.baseline.baseline import BaselineTracker
from cpabm.baseline.context import ContextKey
from cpabm.config import AppConfig
from cpabm.control.commands import (
    Command,
    CommandQueue,
    CommandResult,
    CommandSource,
    ForceNextLocation,
    Pause,
    QueuedCommand,
    RemoveAgent,
    Resume,
    SetAggression,
    SetContext,
    SetDwell,
    SetSpeed,
    SetTrust,
    SpawnStranger,
    UIActionRecord,
    command_to_params,
)
from cpabm.detection.detector import AnomalyDetector, DetectionResult, Observation
from cpabm.detection.ewma import EWMAState, update_ewma
from cpabm.detection.thresholds import AlertLevel, TippingPointRule
from cpabm.environment.clock import DayType, Season, SimulationClock
from cpabm.environment.location import Location
from cpabm.recording.recorder import (
    AlertRecord,
    BaselineSnapshotRow,
    RunRecorder,
    StepRecord,
    StepRecorder,
)
from cpabm.trust.trust_network import TrustNetwork


class ChildProtectionModel(mesa.Model):  # type: ignore[misc]
    """Top-level Mesa 3 ABM owning agents, commands, detection, and step execution."""

    def __init__(
        self,
        config: AppConfig,
        rng: np.random.Generator,
        *,
        tipping_point_rules: Sequence[TippingPointRule] = (),
        calibrated_thresholds_path: Path | None = None,
        record_to_disk: bool = False,
        output_base_dir: Path | None = None,
        run_id: str | None = None,
    ) -> None:
        """Initialize the model with config, explicit Generator, detector, and persistence."""
        super().__init__(rng=rng)
        self.config = config
        self.current_step: int = 0

        self.paused: bool = False
        self.speed_steps_per_second: float = 5.0
        self.command_queue = CommandQueue()
        self.command_results: list[CommandResult] = []
        self.ui_actions: list[UIActionRecord] = []
        self.event_log: list[dict[str, Any]] = []
        self.alert_history: list[AlertRecord] = []
        self.detection_history: list[DetectionResult] = []
        self.latest_detection: DetectionResult | None = None

        self.clock = SimulationClock(config.simulation.step_minutes, config.clock)
        self.locations: dict[str, Location] = {
            name: Location(
                name=name,
                trust_score=loc_cfg.trust_score,
                open_hour=loc_cfg.open_hour,
                close_hour=loc_cfg.close_hour,
            )
            for name, loc_cfg in config.locations.items()
        }
        self.trust_network = TrustNetwork(
            growth_rate_smoothing_alpha=config.trust.growth_rate_smoothing_alpha
        )

        self.child = ChildAgent(
            model=self, rng=self.rng, agent_id="child", initial_location="home"
        )
        self.locations["home"].add_occupant(self.child.agent_id)

        self.known_individuals: dict[str, KnownIndividualAgent] = {}
        for role in (KnownRole.PARENT, KnownRole.TEACHER, KnownRole.FRIEND):
            if role.value in config.known_individuals:
                agent = KnownIndividualAgent(model=self, role=role, rng=self.rng)
                self.known_individuals[agent.agent_id] = agent
                if agent.location_name in self.locations:
                    self.locations[agent.location_name].add_occupant(agent.agent_id)
                self.trust_network.set_trust(
                    "child",
                    agent.agent_id,
                    config.known_individuals[role.value].initial_trust,
                )

        self.strangers: dict[str, StrangerAgent] = {}
        self._next_stranger_index: int = 1
        self._harm_crossed_agents: set[str] = set()
        self._prev_teacher_trust: float = self.trust_network.get_trust(
            "child", "teacher", default=0.0
        )
        self._teacher_trust_increased: bool = False
        self._stranger_growth_ewma = EWMAState()
        self._prev_alert_level = AlertLevel.GREEN

        self.baseline = BaselineTracker(
            alpha_default=config.baseline.alpha_default,
            alpha_risk_factors=config.baseline.alpha_risk_factors,
            freeze_on_alert=config.baseline.freeze_on_alert,
            min_samples=config.baseline.min_samples,
            min_std=config.baseline.min_std,
        )
        self.detector = AnomalyDetector(
            baseline=self.baseline,
            config=config.detection,
            cooldown_steps=config.baseline.cooldown_steps,
            tipping_point_rules=tipping_point_rules,
            calibrated_thresholds_path=calibrated_thresholds_path,
        )

        self.step_recorder = StepRecorder()
        self.run_recorder: RunRecorder | None = (
            RunRecorder(
                config=config,
                output_base_dir=output_base_dir,
                run_id=run_id,
                thresholds_status=self.detector.thresholds_status,
            )
            if record_to_disk
            else None
        )

    @property
    def run_phase(self) -> str:
        """Return 'burn_in' or 'live' based on current_step vs burn_in_steps."""
        return "burn_in" if self.current_step < self.config.simulation.burn_in_steps else "live"

    def enqueue_command(
        self,
        command: Command,
        *,
        source: CommandSource = "script",
        ground_truth_label: str | None = None,
    ) -> CommandResult | None:
        """Queue a simulation command for step-start execution, or apply control-plane command."""
        if isinstance(command, (Pause, Resume, SetSpeed)):
            return self._apply_control_command(command)
        self.command_queue.enqueue(command, source=source, ground_truth_label=ground_truth_label)
        return None

    def _apply_control_command(self, command: Pause | Resume | SetSpeed) -> CommandResult:
        """Apply control-plane command immediately without logging to simulation events.jsonl."""
        cmd_name = type(command).__name__
        params = command_to_params(command)
        status: Literal["applied", "rejected"]
        if isinstance(command, Pause):
            self.paused = True
            status, msg = "applied", "Simulation paused."
        elif isinstance(command, Resume):
            self.paused = False
            status, msg = "applied", "Simulation resumed."
        else:
            if not math.isfinite(command.steps_per_second) or command.steps_per_second <= 0.0:
                status = "rejected"
                msg = (
                    f"Invalid speed {command.steps_per_second}: "
                    "steps_per_second must be finite and > 0."
                )
            else:
                self.speed_steps_per_second = float(command.steps_per_second)
                status = "applied"
                msg = f"Speed set to {self.speed_steps_per_second:.2f} steps/s."

        self.ui_actions.append(
            UIActionRecord(
                step=self.current_step,
                command_type=cmd_name,
                status=status,
                message=msg,
                params=params,
            )
        )
        return CommandResult(
            step=self.current_step,
            command_type=cmd_name,
            status=status,
            message=msg,
            source="ui",
            ground_truth_label="none",
            params=params,
        )

    def _record_event(
        self,
        *,
        step: int,
        event_type: str,
        params: dict[str, Any],
        source: str,
        ground_truth_label: str,
        status: str = "applied",
        command_type: str | None = None,
        near_stranger: bool | None = None,
        error: str | None = None,
    ) -> None:
        entry: dict[str, Any] = {
            "step": step,
            "event_type": event_type,
            "params": params,
            "source": source,
            "ground_truth_label": ground_truth_label,
            "status": status,
        }
        if command_type is not None:
            entry["command_type"] = command_type
        if near_stranger is not None:
            entry["near_stranger"] = near_stranger
        if error is not None:
            entry["error"] = error
        self.event_log.append(entry)
        if self.run_recorder is not None:
            self.run_recorder.log_event(
                step=step,
                event_type=event_type,
                params=params,
                source=source,
                ground_truth_label=ground_truth_label,
                status=status,
                command_type=command_type,
                near_stranger=near_stranger,
                error=error,
            )

    def _stranger_in_proximity(self) -> bool:
        return any(s.in_proximity for s in self.strangers.values())

    def _resolve_non_child(
        self, agent_id: str
    ) -> KnownIndividualAgent | StrangerAgent | None:
        if agent_id in self.known_individuals:
            return self.known_individuals[agent_id]
        if agent_id in self.strangers:
            return self.strangers[agent_id]
        return None

    def _resolve_any_agent(
        self, agent_id: str
    ) -> ChildAgent | KnownIndividualAgent | StrangerAgent | None:
        if agent_id == self.child.agent_id:
            return self.child
        return self._resolve_non_child(agent_id)

    def _execute_queued_command(
        self,
        queued: QueuedCommand,
        batch_forced_stranger_locs: set[str] | None = None,
    ) -> CommandResult:
        """Validate and apply a single simulation command at the start of current_step."""
        cmd = queued.command
        cmd_name = type(cmd).__name__
        params = command_to_params(cmd)
        error: str | None = None
        default_label = "none"
        near_stranger: bool | None = None

        if isinstance(cmd, SpawnStranger):
            if cmd.location not in self.locations and cmd.location != "off_site":
                error = f"Unknown location '{cmd.location}' for SpawnStranger."
            elif not math.isfinite(cmd.aggression) or not (0.0 <= cmd.aggression <= 1.0):
                error = f"Aggression {cmd.aggression} out of valid range [0, 1]."
            elif cmd.initial_trust is not None and (
                not math.isfinite(cmd.initial_trust) or not (0.0 <= cmd.initial_trust <= 1.0)
            ):
                error = f"initial_trust {cmd.initial_trust} out of valid range [0, 1]."
            else:
                stranger = self.spawn_stranger(
                    location=cmd.location,
                    aggression=cmd.aggression,
                    initial_trust=cmd.initial_trust,
                    log_spawn_event=False,
                )
                params["spawned_agent_id"] = stranger.agent_id

        elif isinstance(cmd, SetAggression):
            target = self._resolve_non_child(cmd.agent_id)
            if target is None:
                error = (
                    f"Unknown or ineligible agent '{cmd.agent_id}' for SetAggression "
                    "(must be an existing non-child agent)."
                )
            elif not math.isfinite(cmd.aggression) or not (0.0 <= cmd.aggression <= 1.0):
                error = f"Aggression {cmd.aggression} out of valid range [0, 1]."
            else:
                target.aggression = float(cmd.aggression)

        elif isinstance(cmd, SetDwell):
            if cmd.location not in self.locations:
                error = f"Unknown location '{cmd.location}' for SetDwell."
            elif cmd.minutes <= 0:
                error = f"Invalid dwell minutes {cmd.minutes}: must be > 0."
            elif cmd.mode not in ("extend_current", "set_once", "set_persistent"):
                error = f"Invalid SetDwell mode '{cmd.mode}'."
            elif cmd.mode == "extend_current" and self.child.location_name != cmd.location:
                error = (
                    f"Cannot extend_current at '{cmd.location}': child is at "
                    f"'{self.child.location_name}'."
                )
            else:
                near_stranger = self._stranger_in_proximity()
                default_label = "benign_perturbation"
                if cmd.mode == "extend_current":
                    self.child.extend_current_dwell(cmd.minutes)
                elif cmd.mode == "set_once":
                    self.child.set_dwell_once(cmd.location, cmd.minutes)
                else:
                    self.child.set_dwell_persistent(cmd.location, cmd.minutes)

        elif isinstance(cmd, ForceNextLocation):
            agent = self._resolve_any_agent(cmd.agent_id)
            valid_locs = set(self.locations) | (
                set() if cmd.agent_id == self.child.agent_id else {"work", "off_site"}
            )
            if agent is None:
                error = f"Unknown agent '{cmd.agent_id}' for ForceNextLocation."
            elif cmd.location not in valid_locs:
                error = f"Unknown or invalid location '{cmd.location}' for '{cmd.agent_id}'."
            elif cmd.at_step is not None and cmd.at_step < self.current_step:
                error = (
                    f"Invalid at_step={cmd.at_step}: cannot schedule in the past "
                    f"(current_step={self.current_step})."
                )
            else:
                near_stranger = self._stranger_in_proximity()
                stranger_forced_same_dest = (
                    batch_forced_stranger_locs is not None
                    and cmd.location in batch_forced_stranger_locs
                ) or any(
                    s._forced_next_location == cmd.location
                    for s in self.strangers.values()
                )
                leaving_with_stranger = (
                    cmd.agent_id == self.child.agent_id and stranger_forced_same_dest
                )
                default_label = "harm_event" if leaving_with_stranger else "benign_perturbation"
                agent.set_forced_next_location(cmd.location, at_step=cmd.at_step)

        elif isinstance(cmd, SetTrust):
            target = self._resolve_non_child(cmd.agent_id)
            if target is None:
                error = (
                    f"Unknown or ineligible agent '{cmd.agent_id}' for SetTrust "
                    "(must be an existing non-child agent)."
                )
            elif not math.isfinite(cmd.value) or not (0.0 <= cmd.value <= 1.0):
                error = f"Trust value {cmd.value} out of valid range [0, 1]."
            else:
                self.trust_network.set_trust("child", cmd.agent_id, float(cmd.value))

        elif isinstance(cmd, RemoveAgent):
            target = self._resolve_non_child(cmd.agent_id)
            if target is None:
                error = (
                    f"Unknown or ineligible agent '{cmd.agent_id}' for RemoveAgent "
                    "(cannot remove 'child')."
                )
            else:
                for loc in self.locations.values():
                    loc.remove_occupant(cmd.agent_id)
                self.trust_network.remove_agent(cmd.agent_id)
                self.known_individuals.pop(cmd.agent_id, None)
                self.strangers.pop(cmd.agent_id, None)
                self._harm_crossed_agents.discard(cmd.agent_id)
                target.remove()

        elif isinstance(cmd, SetContext):
            if cmd.clear:
                self.clock.set_context_override(clear=True)
            else:
                season_val: Season | None = None
                day_type_val: DayType | None = None
                if cmd.term_or_holiday is not None:
                    if cmd.term_or_holiday not in (Season.TERM.value, Season.HOLIDAY.value):
                        error = (
                            f"Invalid term_or_holiday '{cmd.term_or_holiday}': "
                            "expected 'term' or 'holiday'."
                        )
                    else:
                        season_val = Season(cmd.term_or_holiday)
                if error is None and cmd.day_type is not None:
                    if cmd.day_type not in (DayType.WEEKDAY.value, DayType.WEEKEND.value):
                        error = (
                            f"Invalid day_type '{cmd.day_type}': "
                            "expected 'weekday' or 'weekend'."
                        )
                    else:
                        day_type_val = DayType(cmd.day_type)
                if error is None and season_val is None and day_type_val is None:
                    error = "SetContext requires term_or_holiday, day_type, or clear=True."
                if error is None:
                    self.clock.set_context_override(season=season_val, day_type=day_type_val)
        else:
            error = f"Unsupported simulation command: {cmd_name}."

        if error is not None:
            result = CommandResult(
                step=self.current_step,
                command_type=cmd_name,
                status="rejected",
                message=error,
                source=queued.source,
                ground_truth_label="none",
                params=params,
            )
            self._record_event(
                step=self.current_step,
                event_type="command",
                command_type=cmd_name,
                params=params,
                source=queued.source,
                ground_truth_label="none",
                status="rejected",
                error=error,
            )
        else:
            label = (
                queued.ground_truth_label
                if queued.ground_truth_label is not None
                else default_label
            )
            result = CommandResult(
                step=self.current_step,
                command_type=cmd_name,
                status="applied",
                message=f"{cmd_name} applied at step {self.current_step}.",
                source=queued.source,
                ground_truth_label=label,
                params=params,
                near_stranger=near_stranger,
            )
            self._record_event(
                step=self.current_step,
                event_type="command",
                command_type=cmd_name,
                params=params,
                source=queued.source,
                ground_truth_label=label,
                status="applied",
                near_stranger=near_stranger,
            )

        self.command_results.append(result)
        return result

    def _apply_pending_commands(self) -> list[CommandResult]:
        """Drain and execute all queued simulation commands at the start of a step."""
        pending = self.command_queue.drain()
        batch_forced_stranger_locs: set[str] = {
            item.command.location
            for item in pending
            if isinstance(item.command, ForceNextLocation)
            and item.command.agent_id in self.strangers
        }
        return [
            self._execute_queued_command(item, batch_forced_stranger_locs)
            for item in pending
        ]

    def move_agent(self, agent_id: str, target_location: str) -> None:
        """Move an agent across location occupant sets (handling off-site locations cleanly)."""
        for loc in self.locations.values():
            loc.remove_occupant(agent_id)
        if target_location in self.locations:
            self.locations[target_location].add_occupant(agent_id)

    def spawn_stranger(
        self,
        location: str = "off_site",
        aggression: float | None = None,
        initial_trust: float | None = None,
        *,
        log_spawn_event: bool = True,
    ) -> StrangerAgent:
        """Spawn and register a new StrangerAgent with a unique agent_id."""
        agent_id = f"stranger_{self._next_stranger_index}"
        self._next_stranger_index += 1
        agg = self.config.stranger.aggression_level if aggression is None else float(aggression)
        trust = (
            self.config.stranger.initial_trust
            if initial_trust is None
            else float(initial_trust)
        )
        stranger = StrangerAgent(
            model=self,
            aggression_level=agg,
            initial_trust=trust,
            rng=self.rng,
            agent_id=agent_id,
            initial_location=location,
        )
        self.strangers[agent_id] = stranger
        if location in self.locations:
            self.locations[location].add_occupant(agent_id)
        self.trust_network.set_trust("child", agent_id, trust)
        if log_spawn_event:
            self._record_event(
                step=self.current_step,
                event_type="agent_spawned",
                params={
                    "agent_id": agent_id,
                    "location": location,
                    "aggression": agg,
                    "initial_trust": trust,
                },
                source="system",
                ground_truth_label="none",
            )
        return stranger

    def _update_trust_edges(self) -> None:
        """Update interpersonal trust edges after all agents finish moving this step."""
        child_loc = self.child.location_name

        for agent_id in sorted(self.known_individuals):
            agent = self.known_individuals[agent_id]
            if agent.location_name == child_loc and child_loc in self.locations:
                self.trust_network.update_trust(
                    "child", agent.agent_id, agent.trust_drift_per_step
                )
            else:
                self.trust_network.update_trust("child", agent.agent_id, 0.0)

        teacher_trust = self.trust_network.get_trust("child", "teacher", default=0.0)
        self._teacher_trust_increased = teacher_trust > self._prev_teacher_trust
        self._prev_teacher_trust = teacher_trust

        stranger_cfg = self.config.stranger
        for stranger_id in sorted(self.strangers):
            stranger = self.strangers[stranger_id]
            if stranger.in_proximity and stranger.location_name == child_loc:
                r = (
                    stranger_cfg.r_min
                    + (stranger_cfg.r_max - stranger_cfg.r_min) * stranger.aggression
                )
                updated_trust = self.trust_network.apply_logistic_growth(
                    "child", stranger.agent_id, r
                )
            else:
                updated_trust = self.trust_network.apply_decay(
                    "child", stranger.agent_id, stranger_cfg.trust_decay_per_step
                )

            if (
                updated_trust >= stranger_cfg.harm_threshold
                and stranger.agent_id not in self._harm_crossed_agents
            ):
                self._harm_crossed_agents.add(stranger.agent_id)
                self._record_event(
                    step=self.current_step,
                    event_type="harm_threshold_crossed",
                    params={
                        "agent_id": stranger.agent_id,
                        "trust": updated_trust,
                        "harm_threshold": stranger_cfg.harm_threshold,
                    },
                    source="system",
                    ground_truth_label="harm_event",
                )

        max_growth = max(
            (self.trust_network.trust_growth_rate(sid, "child") for sid in self.strangers),
            default=0.0,
        )
        self._stranger_growth_ewma = update_ewma(
            self._stranger_growth_ewma, max_growth, self.config.detection.ewma_lambda
        )

    def latest_detection_metadata(self) -> dict[str, Any]:
        """Build plain metadata dict passed to Observation and scenario tipping-point rules."""
        child_loc = self.child.location_name
        school_stranger_colocated = any(
            s.location_name == "school" and child_loc == "school" for s in self.strangers.values()
        )
        loc_trusts = [loc.trust_score for loc in self.locations.values()]
        park_loc = self.locations.get("park")
        return {
            "stranger_in_proximity": self._stranger_in_proximity(),
            "stranger_colocated_at_school": school_stranger_colocated,
            "teacher_trust_increased": self._teacher_trust_increased,
            "stranger_growth_rate_ewma": self._stranger_growth_ewma.value,
            "park_trust": park_loc.trust_score if park_loc is not None else 1.0,
            "median_location_trust": float(median(loc_trusts)) if loc_trusts else 0.0,
            "child_at_park": child_loc == "park",
        }

    def _persist_baseline_snapshot(self) -> None:
        if self.run_recorder is None:
            return
        df = self.baseline.snapshot(step=self.current_step, include_fallbacks=False)
        if df.empty:
            return
        rows = [
            BaselineSnapshotRow(
                step=int(row["step"]),
                factor=str(row["factor"]),
                time_bucket=str(row["time_bucket"]),
                day_type=str(row["day_type"]),
                season=str(row["season"]),
                mean=float(row["mean"]),
                variance=float(row["variance"]),
                count=int(row["count"]),
            )
            for row in df.to_dict(orient="records")
        ]
        self.run_recorder.log_baseline_snapshot(rows)

    def _collect_and_detect(self) -> StepRecord:
        """Compute step observation factors, run AnomalyDetector, and package StepRecord."""
        time_state = self.clock.time_at(self.current_step)
        child_loc = self.child.location_name
        loc_obj = self.locations.get(child_loc)
        occupants = set(loc_obj.occupant_ids) if loc_obj is not None else set()
        other_occupants = sorted(aid for aid in occupants if aid != self.child.agent_id)

        if other_occupants:
            colocated_trusts = [
                self.trust_network.get_trust("child", aid, default=0.0) for aid in other_occupants
            ]
            trust_factor = float(sum(colocated_trusts) / len(colocated_trusts))
        else:
            trust_factor = float(loc_obj.trust_score) if loc_obj is not None else 0.0

        stranger_prox = 1.0 if self._stranger_in_proximity() else 0.0
        co_occ = float(len(other_occupants))
        factors = {
            "duration": float(self.child.time_at_location),
            "trust_network": trust_factor,
            "stranger_proximity": stranger_prox,
            "co_occurrence": co_occ,
        }

        context = ContextKey(
            time_of_day=time_state.time_bucket.value,
            day_type=time_state.day_type.value,
            season=time_state.season.value,
        )
        obs = Observation(
            step=self.current_step,
            context=context,
            factors=factors,
            location=child_loc,
            is_burn_in=(self.run_phase == "burn_in"),
            metadata=self.latest_detection_metadata(),
        )
        det = self.detector.process_step(obs)
        self.latest_detection = det
        self.detection_history.append(det)

        if det.alert_level != self._prev_alert_level:
            self._record_event(
                step=self.current_step,
                event_type="state_change",
                params={
                    "from": self._prev_alert_level.value,
                    "to": det.alert_level.value,
                    "ewma": det.ewma_value,
                },
                source="system",
                ground_truth_label="none",
            )
            if det.alert_level in (AlertLevel.YELLOW, AlertLevel.RED):
                self._record_event(
                    step=self.current_step,
                    event_type="alert_raised",
                    params={
                        "level": det.alert_level.value,
                        "ewma": det.ewma_value,
                        "reasons": det.reasons,
                    },
                    source="system",
                    ground_truth_label="none",
                )
                alert_rec = AlertRecord(
                    step=self.current_step,
                    level=det.alert_level.value,
                    reasons_json=json.dumps(det.reasons),
                    components_json=json.dumps(det.normalized_deviations, sort_keys=True),
                )
                self.alert_history.append(alert_rec)
                if self.run_recorder is not None:
                    self.run_recorder.log_alert(alert_rec)
            self._prev_alert_level = det.alert_level

        if self.run_recorder is not None:
            self.run_recorder.set_thresholds_status(det.thresholds_status)
            snap_interval = self.config.recording.baseline_snapshot_every_n_steps
            is_end_of_burn_in = self.current_step == self.config.simulation.burn_in_steps - 1
            if (snap_interval > 0 and (self.current_step + 1) % snap_interval == 0) or (
                is_end_of_burn_in
            ):
                self._persist_baseline_snapshot()

        agent_locations: dict[str, str] = {self.child.agent_id: self.child.location_name}
        agent_aggressions: dict[str, float] = {self.child.agent_id: self.child.aggression}
        for aid, known in self.known_individuals.items():
            agent_locations[aid] = known.location_name
            agent_aggressions[aid] = known.aggression
        for aid, stranger in self.strangers.items():
            agent_locations[aid] = stranger.location_name
            agent_aggressions[aid] = stranger.aggression

        trust_values = self.trust_network.all_child_trusts("child")
        stranger_trusts = [
            self.trust_network.get_trust("child", sid, default=0.0) for sid in self.strangers
        ]
        stranger_growth_rates = [
            self.trust_network.trust_growth_rate(sid, "child") for sid in self.strangers
        ]

        parent = self.known_individuals.get("parent")
        teacher = self.known_individuals.get("teacher")
        friend = self.known_individuals.get("friend")

        return StepRecord(
            step=self.current_step,
            run_phase=self.run_phase,
            minute_of_day=time_state.minute_of_day,
            hour=time_state.hour,
            day_index=time_state.day_index,
            day_type=time_state.day_type.value,
            season=time_state.season.value,
            time_bucket=time_state.time_bucket.value,
            location=child_loc,
            duration=factors["duration"],
            trust_network=factors["trust_network"],
            stranger_proximity=factors["stranger_proximity"],
            co_occurrence=factors["co_occurrence"],
            child_planned_dwell=float(self.child.planned_dwell),
            child_next_location=self.child.next_location,
            parent_location=parent.location_name if parent else "",
            teacher_location=teacher.location_name if teacher else "",
            friend_location=friend.location_name if friend else "",
            trust_parent=trust_values.get("parent", 0.0),
            trust_teacher=trust_values.get("teacher", 0.0),
            trust_friend=trust_values.get("friend", 0.0),
            max_stranger_trust=max(stranger_trusts, default=0.0),
            stranger_trust_growth_rate=max(stranger_growth_rates, default=0.0),
            agent_locations_json=json.dumps(agent_locations, sort_keys=True),
            trust_values_json=json.dumps(trust_values, sort_keys=True),
            agent_aggressions_json=json.dumps(agent_aggressions, sort_keys=True),
            comp_duration=det.normalized_deviations.get("duration"),
            comp_trust_network=det.normalized_deviations.get("trust_network"),
            comp_stranger_proximity=det.normalized_deviations.get("stranger_proximity"),
            comp_co_occurrence=det.normalized_deviations.get("co_occurrence"),
            composite_score=det.composite_score,
            ewma=det.ewma_value,
            alert_state=det.alert_level.value,
        )

    def step(self) -> None:
        """Advance the simulation by one discrete time step."""
        self._apply_pending_commands()

        intro_step = self.config.stranger.introduction_step
        if intro_step is not None and self.current_step == intro_step and not self.strangers:
            self.spawn_stranger()

        # Fixed deterministic stepping order sorted by agent_id (never uses Mesa internal RNG).
        self.child.step()
        for agent_id in sorted(self.known_individuals):
            self.known_individuals[agent_id].step()
        for agent_id in sorted(self.strangers):
            self.strangers[agent_id].step()

        self._update_trust_edges()
        record = self._collect_and_detect()
        self.step_recorder.log(record)
        if self.run_recorder is not None:
            self.run_recorder.log_step(record)

        self.current_step += 1

    def close(self) -> None:
        """Flush and close any open disk persistence writers."""
        if self.run_recorder is not None:
            self.run_recorder.close()


def run_headless(
    config: AppConfig,
    *,
    steps: int | None = None,
    scripted_commands: dict[int, list[QueuedCommand]] | None = None,
    tipping_point_rules: Sequence[TippingPointRule] = (),
    calibrated_thresholds_path: Path | None = None,
    output_base_dir: Path | None = None,
    run_id: str | None = None,
) -> tuple[ChildProtectionModel, Path]:
    """Run a headless simulation and persist a valid run folder even if interrupted."""
    rng = np.random.default_rng(config.simulation.seed)
    model = ChildProtectionModel(
        config=config,
        rng=rng,
        tipping_point_rules=tipping_point_rules,
        calibrated_thresholds_path=calibrated_thresholds_path,
        record_to_disk=True,
        output_base_dir=output_base_dir,
        run_id=run_id,
    )
    assert model.run_recorder is not None
    total_steps = config.simulation.run_steps if steps is None else steps
    try:
        for step_idx in range(total_steps):
            if scripted_commands and step_idx in scripted_commands:
                for item in scripted_commands[step_idx]:
                    model.enqueue_command(
                        item.command,
                        source=item.source,
                        ground_truth_label=item.ground_truth_label,
                    )
            model.step()
    finally:
        model.close()
    return model, model.run_recorder.run_dir
