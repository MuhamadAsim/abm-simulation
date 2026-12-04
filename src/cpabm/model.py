"""Mesa 3 Model orchestrating agents, locations, time, trust, and recording."""

from __future__ import annotations

import json
from pathlib import Path

import mesa
import numpy as np

from cpabm.agents.child import ChildAgent
from cpabm.agents.known_individual import KnownIndividualAgent, KnownRole
from cpabm.agents.stranger import StrangerAgent
from cpabm.config import AppConfig
from cpabm.environment.clock import SimulationClock
from cpabm.environment.location import Location
from cpabm.recording.recorder import RunRecorder, StepRecord, StepRecorder
from cpabm.trust.trust_network import TrustNetwork


class ChildProtectionModel(mesa.Model):  # type: ignore[misc]
    """Top-level Mesa 3 ABM owning agents, environment locations, clock, and step execution."""

    def __init__(
        self,
        config: AppConfig,
        rng: np.random.Generator,
        *,
        record_to_disk: bool = False,
        output_base_dir: Path | None = None,
        run_id: str | None = None,
    ) -> None:
        """Initialize the model with configuration, explicit Generator, and optional persistence."""
        super().__init__(rng=rng)
        self.config = config
        self.current_step: int = 0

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

        self.child = ChildAgent(model=self, rng=self.rng, agent_id="child", initial_location="home")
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

        self.step_recorder = StepRecorder()
        self.run_recorder: RunRecorder | None = (
            RunRecorder(
                config=config,
                output_base_dir=output_base_dir,
                run_id=run_id,
                thresholds_status="uncalibrated",
            )
            if record_to_disk
            else None
        )

    @property
    def run_phase(self) -> str:
        """Return 'burn_in' or 'live' based on current_step vs burn_in_steps."""
        return "burn_in" if self.current_step < self.config.simulation.burn_in_steps else "live"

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
    ) -> StrangerAgent:
        """Spawn and register a new StrangerAgent with a unique agent_id."""
        agent_id = f"stranger_{self._next_stranger_index}"
        self._next_stranger_index += 1
        agg = (
            self.config.stranger.aggression_level if aggression is None else float(aggression)
        )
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
        if self.run_recorder is not None:
            self.run_recorder.log_event(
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

        for agent in self.known_individuals.values():
            if agent.location_name == child_loc and child_loc in self.locations:
                self.trust_network.update_trust(
                    "child", agent.agent_id, agent.trust_drift_per_step
                )
            else:
                self.trust_network.update_trust("child", agent.agent_id, 0.0)

        stranger_cfg = self.config.stranger
        for stranger in self.strangers.values():
            if stranger.in_proximity and stranger.location_name == child_loc:
                r = (
                    stranger_cfg.r_min
                    + (stranger_cfg.r_max - stranger_cfg.r_min) * stranger.aggression
                )
                self.trust_network.apply_logistic_growth("child", stranger.agent_id, r)
            else:
                self.trust_network.apply_decay(
                    "child", stranger.agent_id, stranger_cfg.trust_decay_per_step
                )

    def _collect_step_record(self) -> StepRecord:
        """Compute step observation factors and package a StepRecord."""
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

        stranger_prox = (
            1.0 if any(s.in_proximity for s in self.strangers.values()) else 0.0
        )
        co_occ = float(len(other_occupants))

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
            duration=float(self.child.time_at_location),
            trust_network=trust_factor,
            stranger_proximity=stranger_prox,
            co_occurrence=co_occ,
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
        )

    def step(self) -> None:
        """Advance the simulation by one discrete time step."""
        intro_step = self.config.stranger.introduction_step
        if intro_step is not None and self.current_step == intro_step and not self.strangers:
            self.spawn_stranger()

        self.agents_by_type[ChildAgent].do("step")
        if KnownIndividualAgent in self.agents_by_type:
            self.agents_by_type[KnownIndividualAgent].shuffle_do("step")
        if StrangerAgent in self.agents_by_type:
            self.agents_by_type[StrangerAgent].shuffle_do("step")

        self._update_trust_edges()
        record = self._collect_step_record()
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
    output_base_dir: Path | None = None,
    run_id: str | None = None,
) -> tuple[ChildProtectionModel, Path]:
    """Run a headless simulation and persist a valid run folder even if interrupted."""
    rng = np.random.default_rng(config.simulation.seed)
    model = ChildProtectionModel(
        config=config,
        rng=rng,
        record_to_disk=True,
        output_base_dir=output_base_dir,
        run_id=run_id,
    )
    assert model.run_recorder is not None
    total_steps = config.simulation.run_steps if steps is None else steps
    try:
        for _ in range(total_steps):
            model.step()
    finally:
        model.close()
    return model, model.run_recorder.run_dir
