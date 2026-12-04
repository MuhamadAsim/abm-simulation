"""Thread-safe live dashboard state controller and bounded ring buffer."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cpabm.baseline.context import ContextKey
from cpabm.config import AppConfig, load_config
from cpabm.control.commands import (
    Command,
    CommandResult,
    Pause,
    Resume,
    SetSpeed,
)
from cpabm.detection.thresholds import AlertLevel, TippingPointRule
from cpabm.model import ChildProtectionModel
from cpabm.scenarios.park import ParkScenario
from cpabm.scenarios.school import SchoolScenario


@dataclass(frozen=True)
class ChartSample:
    """Single step snapshot stored in the dashboard ring buffer."""

    step: int
    ewma: float
    ewma_comp_duration: float
    ewma_comp_trust_network: float
    ewma_comp_stranger_proximity: float
    ewma_comp_co_occurrence: float
    comp_duration: float | None
    comp_trust_network: float | None
    comp_stranger_proximity: float | None
    comp_co_occurrence: float | None
    trust_parent: float
    trust_teacher: float
    trust_friend: float
    max_stranger_trust: float
    stranger_trust_growth_rate: float
    child_dwell: float
    baseline_dwell_mean: float | None
    baseline_dwell_std: float | None
    alert_state: str
    threshold_yellow: float | None
    threshold_red: float | None


@dataclass(frozen=True)
class AgentInspectorInfo:
    """Read-only snapshot of an agent's current state for the world-view inspector."""

    agent_id: str
    role: str
    location: str
    time_at_location: int
    next_location: str
    aggression: float
    trust: float | None
    in_proximity: bool


@dataclass(frozen=True)
class LiveUISnapshot:
    """Immutable snapshot passed to Solara components and chart builders."""

    step: int
    seed: int
    scenario_name: str
    run_phase: str
    thresholds_status: str
    threshold_yellow: float | None
    threshold_red: float | None
    day_index: int
    hour: int
    minute: int
    day_type: str
    season: str
    time_bucket: str
    alert_state: str
    reasons: list[str]
    insufficient_factors: list[str]
    fallback_levels: dict[str, str]
    baseline_frozen: bool
    stranger_in_proximity: bool
    stranger_trust: float
    stranger_growth_rate: float
    stranger_ids: list[str]
    non_child_agent_ids: list[str]
    all_agent_ids: list[str]
    agent_states: dict[str, AgentInspectorInfo]
    location_occupants: dict[str, list[str]]
    location_trusts: dict[str, float]
    trust_edges: dict[str, float]
    latest_toast: str
    latest_toast_ok: bool
    paused: bool
    speed_steps_per_second: float
    baseline_table: pd.DataFrame
    alert_rows: list[dict[str, Any]]
    event_rows: list[dict[str, Any]]
    chart_samples: list[ChartSample]


class RingBuffer:
    """Fixed-capacity FIFO buffer preventing full-history recomputation in charts."""

    def __init__(self, capacity: int = 2000) -> None:
        """Initialize ring buffer with maximum step capacity."""
        if capacity <= 0:
            raise ValueError("RingBuffer capacity must be positive.")
        self._buf: deque[ChartSample] = deque(maxlen=capacity)

    @property
    def capacity(self) -> int:
        """Maximum number of samples retained."""
        return self._buf.maxlen or 0

    def append(self, sample: ChartSample) -> None:
        """Append one ChartSample, evicting oldest if at capacity."""
        self._buf.append(sample)

    def clear(self) -> None:
        """Remove all samples."""
        self._buf.clear()

    def tail(self, window_size: int) -> list[ChartSample]:
        """Return at most the most recent `window_size` samples."""
        if window_size <= 0 or not self._buf:
            return []
        if window_size >= len(self._buf):
            return list(self._buf)
        return list(self._buf)[-window_size:]

    def __len__(self) -> int:
        return len(self._buf)


def _build_model_for_config(config: AppConfig, seed: int | None = None) -> ChildProtectionModel:
    resolved_cfg = (
        config
        if seed is None
        else replace(config, simulation=replace(config.simulation, seed=int(seed)))
    )
    rules: list[TippingPointRule] = []
    if resolved_cfg.simulation.scenario_name == "school":
        rules.append(SchoolScenario().tipping_point_rule())
    elif resolved_cfg.simulation.scenario_name == "park":
        rules.append(ParkScenario().tipping_point_rule(resolved_cfg))
    rng = np.random.default_rng(resolved_cfg.simulation.seed)
    return ChildProtectionModel(
        config=resolved_cfg,
        rng=rng,
        tipping_point_rules=rules,
        record_to_disk=False,
    )


class LiveDashboardController:
    """Thread-safe controller driving a live ChildProtectionModel for Solara UI or tests."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        config_path: Path | None = None,
        buffer_capacity: int = 2000,
    ) -> None:
        """Initialize the live controller with a configuration and empty ring buffer."""
        if config is not None:
            self._config = config
        elif config_path is not None:
            self._config = load_config(config_path)
        else:
            default_path = Path("configs", "default.yaml")
            self._config = load_config(default_path)

        self._lock = threading.RLock()
        self.model = _build_model_for_config(self._config)
        self.model.paused = True
        self.ring_buffer = RingBuffer(capacity=buffer_capacity)
        self._ewma_components: dict[str, float] = {
            "duration": 0.0,
            "trust_network": 0.0,
            "stranger_proximity": 0.0,
            "co_occurrence": 0.0,
        }
        self._toast: str = "Ready (paused at step 0)."
        self._toast_ok: bool = True
        self._last_seen_result_count: int = 0
        self._worker_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._on_update: Callable[[], None] | None = None

    def set_on_update(self, callback: Callable[[], None] | None) -> None:
        """Register an optional UI notification callback invoked on state changes."""
        with self._lock:
            self._on_update = callback

    def _notify(self) -> None:
        cb = self._on_update
        if cb is not None:
            cb()

    def _active_weights_for(self, location: str) -> dict[str, float]:
        det_cfg = self.model.config.detection
        w_cfg = det_cfg.weights
        if det_cfg.location_weight_overrides and location in det_cfg.location_weight_overrides:
            w_cfg = det_cfg.location_weight_overrides[location]
        return {
            "duration": w_cfg.duration,
            "trust_network": w_cfg.trust_network,
            "stranger_proximity": w_cfg.stranger_proximity,
            "co_occurrence": w_cfg.co_occurrence,
        }

    def _record_chart_sample(self) -> None:
        records = self.model.step_recorder.records
        if not records:
            return
        rec = records[-1]
        det = self.model.latest_detection
        lam = self.model.config.detection.ewma_lambda

        if det is not None and det.normalized_deviations:
            weights = self._active_weights_for(rec.location)
            total_w = sum(
                w for k, w in weights.items() if k in det.normalized_deviations and w > 0.0
            )
            for key in self._ewma_components:
                if total_w > 0.0 and key in det.normalized_deviations:
                    contrib = (weights.get(key, 0.0) / total_w) * det.normalized_deviations[key]
                else:
                    contrib = 0.0
                self._ewma_components[key] = (
                    lam * contrib + (1.0 - lam) * self._ewma_components[key]
                )
        else:
            for key in self._ewma_components:
                self._ewma_components[key] = (1.0 - lam) * self._ewma_components[key]

        ctx = ContextKey(rec.time_bucket, rec.day_type, rec.season)
        dwell_stats = self.model.baseline.get_stats("duration", ctx)
        dwell_mean = dwell_stats.mean if dwell_stats is not None else None
        dwell_std = (
            dwell_stats.safe_std(self.model.baseline.min_std)
            if dwell_stats is not None
            else None
        )

        self.ring_buffer.append(
            ChartSample(
                step=rec.step,
                ewma=float(rec.ewma) if rec.ewma is not None else 0.0,
                ewma_comp_duration=self._ewma_components["duration"],
                ewma_comp_trust_network=self._ewma_components["trust_network"],
                ewma_comp_stranger_proximity=self._ewma_components["stranger_proximity"],
                ewma_comp_co_occurrence=self._ewma_components["co_occurrence"],
                comp_duration=rec.comp_duration,
                comp_trust_network=rec.comp_trust_network,
                comp_stranger_proximity=rec.comp_stranger_proximity,
                comp_co_occurrence=rec.comp_co_occurrence,
                trust_parent=rec.trust_parent,
                trust_teacher=rec.trust_teacher,
                trust_friend=rec.trust_friend,
                max_stranger_trust=rec.max_stranger_trust,
                stranger_trust_growth_rate=rec.stranger_trust_growth_rate,
                child_dwell=rec.duration,
                baseline_dwell_mean=dwell_mean,
                baseline_dwell_std=dwell_std,
                alert_state=rec.alert_state or AlertLevel.GREEN.value,
                threshold_yellow=self.model.detector.threshold_yellow,
                threshold_red=self.model.detector.threshold_red,
            )
        )

    def _sync_toast_from_results(self) -> None:
        results = self.model.command_results
        if len(results) > self._last_seen_result_count:
            latest = results[-1]
            self._last_seen_result_count = len(results)
            self._toast = latest.message
            self._toast_ok = latest.status == "applied"

    def step_once(self) -> CommandResult | None:
        """Advance the live model by exactly 1 step safely under the controller lock."""
        with self._lock:
            self.model.step()
            self._record_chart_sample()
            self._sync_toast_from_results()
            latest = (
                self.model.command_results[-1] if self.model.command_results else None
            )
        self._notify()
        return latest

    def step_many(self, n_steps: int) -> None:
        """Advance N steps (e.g. fast burn-in) while keeping ring buffer updated."""
        with self._lock:
            for _ in range(max(0, n_steps)):
                self.model.step()
                self._record_chart_sample()
            self._sync_toast_from_results()
        self._notify()

    def send_command(self, command: Command) -> str:
        """Enqueue a UI command (or apply control command) and return toast message."""
        with self._lock:
            res = self.model.enqueue_command(command, source="ui")
            if res is not None:
                self._toast = res.message
                self._toast_ok = res.status == "applied"
                toast = self._toast
            else:
                cmd_name = type(command).__name__
                self._toast = f"Queued {cmd_name} for step {self.model.current_step}."
                self._toast_ok = True
                toast = self._toast
        self._notify()
        return toast

    def play(self) -> None:
        """Resume simulation and start background runner thread if not already active."""
        with self._lock:
            self.model.enqueue_command(Resume(), source="ui")
            self._toast = f"Playing at {self.model.speed_steps_per_second:.1f} steps/s."
            self._toast_ok = True
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._stop_event.clear()
            self._worker_thread = threading.Thread(
                target=self._run_loop, name="cpabm-live-loop", daemon=True
            )
            self._worker_thread.start()
        self._notify()

    def pause(self) -> None:
        """Pause simulation execution."""
        with self._lock:
            self.model.enqueue_command(Pause(), source="ui")
            self._toast = f"Paused at step {self.model.current_step}."
            self._toast_ok = True
        self._notify()

    def stop(self) -> None:
        """Stop the background runner thread cleanly."""
        self._stop_event.set()
        with self._lock:
            self.model.paused = True
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)

    def set_speed(self, steps_per_second: float) -> str:
        """Adjust playback speed via SetSpeed control command."""
        return self.send_command(SetSpeed(steps_per_second=float(steps_per_second)))

    def reset(
        self,
        *,
        config_path: Path | None = None,
        seed: int | None = None,
    ) -> None:
        """Reset the live simulation with optional new config and seed."""
        with self._lock:
            self.model.paused = True
            if config_path is not None:
                self._config = load_config(config_path)
            self.model = _build_model_for_config(self._config, seed=seed)
            self.model.paused = True
            self.ring_buffer.clear()
            for key in self._ewma_components:
                self._ewma_components[key] = 0.0
            self._last_seen_result_count = 0
            self._toast = (
                f"Reset simulation (scenario={self.model.config.simulation.scenario_name}, "
                f"seed={self.model.config.simulation.seed})."
            )
            self._toast_ok = True
        self._notify()

    def _run_loop(self) -> None:
        last_ui_notify = 0.0
        while not self._stop_event.is_set():
            with self._lock:
                paused = self.model.paused
                speed = max(0.1, self.model.speed_steps_per_second)
            if paused:
                time.sleep(0.05)
                continue

            with self._lock:
                if not self.model.paused:
                    self.model.step()
                    self._record_chart_sample()
                    self._sync_toast_from_results()

            now = time.monotonic()
            # Throttle UI updates to <= 10 Hz when running fast so UI never clogs
            if speed <= 10.0 or (now - last_ui_notify) >= 0.1:
                last_ui_notify = now
                self._notify()

            time.sleep(1.0 / speed)

    def get_snapshot(self, *, window_size: int = 200) -> LiveUISnapshot:
        """Return an immutable snapshot of all live UI state under lock."""
        with self._lock:
            m = self.model
            time_state = m.clock.time_at(m.current_step)
            det = m.latest_detection
            trust_edges = m.trust_network.all_child_trusts("child")

            agent_states: dict[str, AgentInspectorInfo] = {
                m.child.agent_id: AgentInspectorInfo(
                    agent_id=m.child.agent_id,
                    role="child",
                    location=m.child.location_name,
                    time_at_location=m.child.time_at_location,
                    next_location=m.child.next_location,
                    aggression=m.child.aggression,
                    trust=None,
                    in_proximity=False,
                )
            }
            for aid in sorted(m.known_individuals):
                k = m.known_individuals[aid]
                agent_states[aid] = AgentInspectorInfo(
                    agent_id=aid,
                    role=k.role.value,
                    location=k.location_name,
                    time_at_location=k.time_at_location,
                    next_location=k.next_location or "",
                    aggression=k.aggression,
                    trust=trust_edges.get(aid, 0.0),
                    in_proximity=k.location_name == m.child.location_name
                    and k.location_name in m.locations,
                )
            for aid in sorted(m.strangers):
                s = m.strangers[aid]
                agent_states[aid] = AgentInspectorInfo(
                    agent_id=aid,
                    role="stranger",
                    location=s.location_name,
                    time_at_location=s.time_at_location,
                    next_location=s.next_location or "",
                    aggression=s.aggression,
                    trust=trust_edges.get(aid, 0.0),
                    in_proximity=s.in_proximity,
                )

            loc_occupants = {
                name: sorted(loc.occupant_ids) for name, loc in m.locations.items()
            }
            loc_trusts = {name: loc.trust_score for name, loc in m.locations.items()}

            stranger_ids = sorted(m.strangers)
            stranger_prox = any(s.in_proximity for s in m.strangers.values())
            stranger_trust = max(
                (trust_edges.get(sid, 0.0) for sid in stranger_ids), default=0.0
            )
            stranger_growth = max(
                (m.trust_network.trust_growth_rate(sid, "child") for sid in stranger_ids),
                default=0.0,
            )

            ctx = ContextKey(
                time_state.time_bucket.value,
                time_state.day_type.value,
                time_state.season.value,
            )
            baseline_rows: list[dict[str, Any]] = []
            for factor in ("duration", "trust_network", "stranger_proximity", "co_occurrence"):
                resolved = m.baseline.resolve(factor, ctx)
                if resolved is not None:
                    baseline_rows.append(
                        {
                            "factor": factor,
                            "context": (
                                f"{resolved.resolved_context.time_of_day}/"
                                f"{resolved.resolved_context.day_type}/"
                                f"{resolved.resolved_context.season}"
                            ),
                            "fallback": resolved.fallback_level,
                            "mean": round(resolved.stats.mean, 4),
                            "std": round(
                                resolved.stats.safe_std(m.baseline.min_std), 4
                            ),
                            "count": resolved.stats.count,
                        }
                    )
                else:
                    exact = m.baseline.get_exact_stats(factor, ctx)
                    baseline_rows.append(
                        {
                            "factor": factor,
                            "context": f"{ctx.time_of_day}/{ctx.day_type}/{ctx.season}",
                            "fallback": "cold_start",
                            "mean": None,
                            "std": None,
                            "count": exact.count if exact is not None else 0,
                        }
                    )

            alert_rows = [
                {
                    "step": a.step,
                    "level": a.level,
                    "reasons": a.reasons_json,
                }
                for a in reversed(m.alert_history[-100:])
            ]
            event_rows = list(reversed(m.event_log[-200:]))

            return LiveUISnapshot(
                step=m.current_step,
                seed=m.config.simulation.seed,
                scenario_name=m.config.simulation.scenario_name,
                run_phase=m.run_phase,
                thresholds_status=m.detector.thresholds_status,
                threshold_yellow=m.detector.threshold_yellow,
                threshold_red=m.detector.threshold_red,
                day_index=time_state.day_index,
                hour=time_state.hour,
                minute=time_state.minute,
                day_type=time_state.day_type.value,
                season=time_state.season.value,
                time_bucket=time_state.time_bucket.value,
                alert_state=det.alert_level.value if det else AlertLevel.GREEN.value,
                reasons=list(det.reasons) if det else ["Simulation not yet stepped."],
                insufficient_factors=list(det.insufficient_factors) if det else [],
                fallback_levels=dict(det.fallback_levels) if det else {},
                baseline_frozen=m.baseline.is_frozen,
                stranger_in_proximity=stranger_prox,
                stranger_trust=stranger_trust,
                stranger_growth_rate=stranger_growth,
                stranger_ids=stranger_ids,
                non_child_agent_ids=sorted(
                    list(m.known_individuals.keys()) + stranger_ids
                ),
                all_agent_ids=[m.child.agent_id]
                + sorted(list(m.known_individuals.keys()) + stranger_ids),
                agent_states=agent_states,
                location_occupants=loc_occupants,
                location_trusts=loc_trusts,
                trust_edges=trust_edges,
                latest_toast=self._toast,
                latest_toast_ok=self._toast_ok,
                paused=m.paused,
                speed_steps_per_second=m.speed_steps_per_second,
                baseline_table=pd.DataFrame(baseline_rows),
                alert_rows=alert_rows,
                event_rows=event_rows,
                chart_samples=self.ring_buffer.tail(window_size),
            )
