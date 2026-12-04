"""Solara live dashboard UI for the Child Protection ABM."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pandas as pd
import solara

from cpabm.control.commands import (
    DwellMode,
    ForceNextLocation,
    RemoveAgent,
    SetAggression,
    SetContext,
    SetDwell,
    SetTrust,
    SpawnStranger,
)
from cpabm.dashboard.charts import (
    build_components_chart,
    build_dwell_chart,
    build_ewma_chart,
    build_trust_chart,
    build_trust_graph_figure,
    build_world_figure,
)
from cpabm.dashboard.state import LiveDashboardController, LiveUISnapshot

_CONTROLLER_SINGLETON: LiveDashboardController | None = None
_RENDER_TICK = solara.reactive(0)


def get_live_controller() -> LiveDashboardController:
    """Return or lazily create the module-level LiveDashboardController."""
    global _CONTROLLER_SINGLETON
    if _CONTROLLER_SINGLETON is None:
        cfg_env = os.environ.get("CPABM_DASHBOARD_CONFIG")
        cfg_path = Path(cfg_env) if cfg_env else Path("configs", "default.yaml")
        _CONTROLLER_SINGLETON = LiveDashboardController(config_path=cfg_path)
        _CONTROLLER_SINGLETON.set_on_update(lambda: _RENDER_TICK.set(_RENDER_TICK.value + 1))
    return _CONTROLLER_SINGLETON


def _ignore_ret(_: object) -> None:
    """Adapter discarding return value for Solara void callbacks."""


def _state_badge_style(alert_state: str) -> dict[str, str]:
    palette = {
        "green": ("#166534", "#dcfce7"),
        "yellow": ("#854d0e", "#fef9c3"),
        "red": ("#991b1b", "#fee2e2"),
    }
    fg, bg = palette.get(alert_state, ("#1e293b", "#f1f5f9"))
    return {
        "backgroundColor": bg,
        "color": fg,
        "padding": "6px 14px",
        "borderRadius": "6px",
        "fontWeight": "bold",
        "fontSize": "1.05rem",
        "border": f"2px solid {fg}",
    }


def _threshold_badge_style(status: str) -> dict[str, str]:
    is_cal = status == "calibrated"
    fg = "#1d4ed8" if is_cal else "#9a3412"
    bg = "#dbeafe" if is_cal else "#ffedd5"
    return {
        "backgroundColor": bg,
        "color": fg,
        "padding": "5px 10px",
        "borderRadius": "6px",
        "fontWeight": "bold",
        "fontSize": "0.85rem",
        "border": f"1px solid {fg}",
    }


@solara.component
def TopStatusBar(snap: LiveUISnapshot) -> None:
    """Top status strip showing alert state, thresholds status, clock, phase, and stranger."""
    thresh_label = (
        "CALIBRATED"
        if snap.thresholds_status == "calibrated"
        else "UNCALIBRATED (PROVISIONAL)"
    )
    prox_text = "IN PROXIMITY" if snap.stranger_in_proximity else "NONE"
    prox_color = "#dc2626" if snap.stranger_in_proximity else "#475569"

    with (
        solara.Card(margin=1),
        solara.Row(gap="14px", style={"alignItems": "center", "flexWrap": "wrap"}),
    ):
            solara.HTML(
                tag="span",
                unsafe_innerHTML=snap.alert_state.upper(),
                style=_state_badge_style(snap.alert_state),
            )
            solara.HTML(
                tag="span",
                unsafe_innerHTML=thresh_label,
                style=_threshold_badge_style(snap.thresholds_status),
            )
            solara.Markdown(
                f"**Day {snap.day_index}** ({snap.hour:02d}:{snap.minute:02d}) · "
                f"`{snap.day_type}` · `{snap.season}` · `{snap.time_bucket}`"
            )
            solara.Markdown(
                f"**Phase:** `{snap.run_phase}` | **Step:** `{snap.step}` | "
                f"**Seed:** `{snap.seed}`"
            )
            solara.HTML(
                tag="span",
                unsafe_innerHTML=(
                    f"Stranger Proximity: <b>{prox_text}</b> | "
                    f"Stranger Trust: <b>{snap.stranger_trust:.3f}</b>"
                ),
                style={
                    "color": prox_color,
                    "padding": "4px 8px",
                    "borderRadius": "4px",
                    "backgroundColor": "#fef2f2" if snap.stranger_in_proximity else "#f8fafc",
                },
            )


@solara.component
def ControlsPanel(
    controller: LiveDashboardController,
    snap: LiveUISnapshot,
    window_size: solara.Reactive[int],
) -> None:
    """Interactive simulation controls and all 7 command forms with validation toast."""
    scenario_choice = solara.use_reactive("default")
    seed_input = solara.use_reactive(snap.seed)
    speed_input = solara.use_reactive(snap.speed_steps_per_second)

    spawn_loc = solara.use_reactive("park")
    spawn_agg = solara.use_reactive(0.7)
    spawn_trust = solara.use_reactive(0.05)

    non_child_choices = snap.non_child_agent_ids or ["parent"]
    selected_agg_agent = solara.use_reactive(non_child_choices[0])
    agg_value = solara.use_reactive(0.5)

    dwell_loc = solara.use_reactive("park")
    dwell_minutes = solara.use_reactive(30)
    dwell_mode = solara.use_reactive("extend_current")

    force_agent = solara.use_reactive("child")
    force_loc = solara.use_reactive("park")
    force_at_step: solara.Reactive[int | None] = solara.use_reactive(cast(int | None, None))

    trust_agent = solara.use_reactive(non_child_choices[0])
    trust_value = solara.use_reactive(0.5)
    remove_agent_id = solara.use_reactive(non_child_choices[0])

    ctx_season = solara.use_reactive("term")
    ctx_day_type = solara.use_reactive("weekday")

    config_map = {
        "default": Path("configs", "default.yaml"),
        "school_scenario": Path("configs", "school_scenario.yaml"),
        "park_scenario": Path("configs", "park_scenario.yaml"),
    }

    with solara.Card("Live Controls & Commands", margin=1):
        toast_bg = "#ecfdf5" if snap.latest_toast_ok else "#fef2f2"
        toast_fg = "#065f46" if snap.latest_toast_ok else "#991b1b"
        solara.HTML(
            tag="div",
            unsafe_innerHTML=f"<b>Status:</b> {snap.latest_toast}",
            style={
                "backgroundColor": toast_bg,
                "color": toast_fg,
                "padding": "6px 10px",
                "borderRadius": "4px",
                "marginBottom": "8px",
            },
        )

        with solara.Row(gap="8px", style={"alignItems": "center", "flexWrap": "wrap"}):
            if snap.paused:
                solara.Button("Play", color="primary", on_click=controller.play)
            else:
                solara.Button("Pause", color="warning", on_click=controller.pause)
            solara.Button("Step Once", on_click=controller.step_once)
            solara.Button("+100 Steps", on_click=lambda: controller.step_many(100))
            solara.Select(
                label="Config",
                values=list(config_map.keys()),
                value=scenario_choice,
                dense=True,
            )
            solara.InputInt("Seed", value=seed_input, dense=True)
            solara.Button(
                "Reset",
                on_click=lambda: controller.reset(
                    config_path=config_map.get(scenario_choice.value),
                    seed=seed_input.value,
                ),
            )

        with solara.Row(gap="16px", style={"flexWrap": "wrap"}):
            solara.SliderFloat(
                label="Speed (steps/s)",
                value=speed_input,
                min=0.5,
                max=100.0,
                step=0.5,
                on_value=lambda v: _ignore_ret(controller.set_speed(v)),
            )
            solara.SliderInt(
                label="Chart Window (steps)",
                value=window_size,
                min=50,
                max=1000,
                step=25,
            )

        with solara.Columns([1, 1, 1]):
            with solara.Card("Spawn Stranger", margin=1):
                solara.Select("Location", values=["home", "school", "park"], value=spawn_loc)
                solara.SliderFloat("Aggression", value=spawn_agg, min=0.0, max=1.0, step=0.05)
                solara.SliderFloat(
                    "Initial Trust", value=spawn_trust, min=0.0, max=1.0, step=0.01
                )
                solara.Button(
                    "SpawnStranger",
                    color="error",
                    on_click=lambda: controller.send_command(
                        SpawnStranger(
                            location=spawn_loc.value,
                            aggression=spawn_agg.value,
                            initial_trust=spawn_trust.value,
                        )
                    ),
                )

            with solara.Card("Dwell Editor (Child)", margin=1):
                solara.Select("Location", values=["home", "school", "park"], value=dwell_loc)
                solara.InputInt("Minutes", value=dwell_minutes, dense=True)
                solara.ToggleButtonsSingle(
                    value=dwell_mode,
                    values=["extend_current", "set_once", "set_persistent"],
                    dense=True,
                )
                solara.Button(
                    "SetDwell",
                    on_click=lambda: controller.send_command(
                        SetDwell(
                            location=dwell_loc.value,
                            minutes=int(dwell_minutes.value or 0),
                            mode=cast(DwellMode, dwell_mode.value),
                        )
                    ),
                )

            with solara.Card("Force Next Location", margin=1):
                solara.Select("Agent", values=snap.all_agent_ids, value=force_agent)
                solara.Select(
                    "Destination",
                    values=["home", "school", "park", "work", "off_site"],
                    value=force_loc,
                )
                solara.InputInt(
                    "At Step (optional)",
                    value=force_at_step,
                    optional=True,
                    dense=True,
                )
                solara.Button(
                    "ForceNextLocation",
                    on_click=lambda: controller.send_command(
                        ForceNextLocation(
                            agent_id=force_agent.value,
                            location=force_loc.value,
                            at_step=force_at_step.value,
                        )
                    ),
                )

        with solara.Columns([1, 1, 1]):
            with solara.Card("Agent Aggression", margin=1):
                solara.Select("Agent", values=non_child_choices, value=selected_agg_agent)
                solara.SliderFloat("Aggression", value=agg_value, min=0.0, max=1.0, step=0.05)
                solara.Button(
                    "SetAggression",
                    on_click=lambda: controller.send_command(
                        SetAggression(
                            agent_id=selected_agg_agent.value,
                            aggression=agg_value.value,
                        )
                    ),
                )

            with solara.Card("Trust & Remove Agent", margin=1):
                solara.Select("Target Agent", values=non_child_choices, value=trust_agent)
                solara.SliderFloat("Trust", value=trust_value, min=0.0, max=1.0, step=0.02)
                with solara.Row(gap="8px"):
                    solara.Button(
                        "SetTrust",
                        on_click=lambda: controller.send_command(
                            SetTrust(agent_id=trust_agent.value, value=trust_value.value)
                        ),
                    )
                    solara.Select("Remove", values=non_child_choices, value=remove_agent_id)
                    solara.Button(
                        "RemoveAgent",
                        color="error",
                        on_click=lambda: controller.send_command(
                            RemoveAgent(agent_id=remove_agent_id.value)
                        ),
                    )

            with solara.Card("Context Override", margin=1):
                solara.Select("Season", values=["term", "holiday"], value=ctx_season)
                solara.Select("Day Type", values=["weekday", "weekend"], value=ctx_day_type)
                with solara.Row(gap="8px"):
                    solara.Button(
                        "SetContext",
                        on_click=lambda: controller.send_command(
                            SetContext(
                                term_or_holiday=ctx_season.value,
                                day_type=ctx_day_type.value,
                            )
                        ),
                    )
                    solara.Button(
                        "Clear Override",
                        on_click=lambda: controller.send_command(SetContext(clear=True)),
                    )


@solara.component
def ExplanationAndInspector(snap: LiveUISnapshot) -> None:
    """Explanation panel, stranger status, active context, and interactive agent inspector."""
    inspected_id = solara.use_reactive("child")
    agent_info = snap.agent_states.get(inspected_id.value) or snap.agent_states["child"]

    with solara.Columns([1, 1]):
        with solara.Card("Detection Explanation & Context", margin=1):
            frozen_badge = "FROZEN" if snap.baseline_frozen else "UPDATING"
            solara.Markdown(
                f"**Active Context:** `({snap.time_bucket}, {snap.day_type}, {snap.season})` · "
                f"**Baseline:** `{frozen_badge}`\n\n"
                f"**Stranger Proximity:** `{'YES' if snap.stranger_in_proximity else 'NO'}` · "
                f"**Stranger Trust:** `{snap.stranger_trust:.4f}` · "
                f"**Growth Rate:** `{snap.stranger_growth_rate:.5f}`"
            )
            reasons_md = "\n".join(f"- {r}" for r in snap.reasons)
            solara.Markdown(f"**Reasons:**\n{reasons_md}")

        with solara.Card("Agent Inspector", margin=1):
            solara.Select("Inspect Agent", values=snap.all_agent_ids, value=inspected_id)
            trust_str = "N/A" if agent_info.trust is None else f"{agent_info.trust:.4f}"
            solara.Markdown(
                f"- **ID / Role:** `{agent_info.agent_id}` (`{agent_info.role}`)\n"
                f"- **Location:** `{agent_info.location}` "
                f"(time at location: `{agent_info.time_at_location}` min)\n"
                f"- **Next Location:** `{agent_info.next_location}`\n"
                f"- **Aggression:** `{agent_info.aggression:.2f}` · "
                f"**Trust:** `{trust_str}` · "
                f"**In Proximity:** `{agent_info.in_proximity}`"
            )


@solara.component
def TablesPanel(snap: LiveUISnapshot) -> None:
    """Alert log, filterable event/command log, and current-context baseline table."""
    event_status_filter = solara.use_reactive("all")
    event_label_filter = solara.use_reactive("all")

    filtered_events: list[dict[str, Any]] = []
    for ev in snap.event_rows:
        if event_status_filter.value != "all" and ev.get("status") != event_status_filter.value:
            continue
        if (
            event_label_filter.value != "all"
            and ev.get("ground_truth_label") != event_label_filter.value
        ):
            continue
        filtered_events.append(
            {
                "step": ev.get("step"),
                "event_type": ev.get("event_type"),
                "command": ev.get("command_type", "-"),
                "source": ev.get("source"),
                "status": ev.get("status"),
                "ground_truth_label": ev.get("ground_truth_label"),
                "near_stranger": ev.get("near_stranger", "-"),
                "params": str(ev.get("params", {})),
            }
        )

    alerts_df = (
        pd.DataFrame(snap.alert_rows)
        if snap.alert_rows
        else pd.DataFrame(columns=["step", "level", "reasons"])
    )
    events_df = (
        pd.DataFrame(filtered_events)
        if filtered_events
        else pd.DataFrame(
            columns=[
                "step",
                "event_type",
                "command",
                "source",
                "status",
                "ground_truth_label",
                "near_stranger",
                "params",
            ]
        )
    )

    with solara.Columns([1, 1, 1]):
        with solara.Card("Alert Log", margin=1):
            solara.DataFrame(alerts_df, items_per_page=8)

        with solara.Card("Event / Command Log", margin=1):
            with solara.Row(gap="8px"):
                solara.Select(
                    "Status",
                    values=["all", "applied", "rejected"],
                    value=event_status_filter,
                    dense=True,
                )
                solara.Select(
                    "Label",
                    values=["all", "none", "benign_perturbation", "harm_event"],
                    value=event_label_filter,
                    dense=True,
                )
            solara.DataFrame(events_df, items_per_page=8)

        with solara.Card("Current Context Baseline", margin=1):
            solara.DataFrame(snap.baseline_table, items_per_page=8)


@solara.component
def LiveDashboard() -> None:
    """Main live dashboard page combining status bar, controls, visuals, charts, and tables."""
    _ = _RENDER_TICK.value
    controller = get_live_controller()
    window_size = solara.use_reactive(200)
    snap = controller.get_snapshot(window_size=window_size.value)

    world_fig = build_world_figure(snap)
    trust_graph_fig = build_trust_graph_figure(snap)
    ewma_fig = build_ewma_chart(snap.chart_samples, snap.event_rows)
    comp_fig = build_components_chart(snap.chart_samples)
    trust_fig = build_trust_chart(snap.chart_samples)
    dwell_fig = build_dwell_chart(snap.chart_samples)

    with solara.Column(gap="10px", style={"padding": "10px"}):
        solara.Title("Child Protection ABM — Live Dashboard")
        TopStatusBar(snap)
        ControlsPanel(controller, snap, window_size)

        with solara.Columns([3, 2]):
            with solara.Card(margin=1):
                solara.FigureMatplotlib(world_fig, dependencies=[snap.step], format="png")
            with solara.Card(margin=1):
                solara.FigureMatplotlib(trust_graph_fig, dependencies=[snap.step], format="png")

        ExplanationAndInspector(snap)

        with solara.Columns([1, 1]):
            with solara.Card(margin=1):
                solara.FigureMatplotlib(
                    ewma_fig, dependencies=[snap.step, window_size.value], format="png"
                )
            with solara.Card(margin=1):
                solara.FigureMatplotlib(
                    comp_fig, dependencies=[snap.step, window_size.value], format="png"
                )

        with solara.Columns([1, 1]):
            with solara.Card(margin=1):
                solara.FigureMatplotlib(
                    trust_fig, dependencies=[snap.step, window_size.value], format="png"
                )
            with solara.Card(margin=1):
                solara.FigureMatplotlib(
                    dwell_fig, dependencies=[snap.step, window_size.value], format="png"
                )

        TablesPanel(snap)


@solara.component
def Page() -> None:
    """Solara entry page component."""
    run_env = os.environ.get("CPABM_DASHBOARD_RUN")
    if run_env:
        solara.Info(
            f"Playback mode for run '{run_env}' will be added in Checkpoint E Part 2. "
            "Showing Live Mode below."
        )
    LiveDashboard()


def launch_dashboard(
    *,
    run_id: str | None = None,
    output_base_dir: Path | None = None,
    port: int = 8765,
) -> None:
    """Launch the Solara dashboard server via `python -m solara run`."""
    env = os.environ.copy()
    if run_id is not None:
        env["CPABM_DASHBOARD_RUN"] = str(run_id)
    if output_base_dir is not None:
        env["CPABM_DASHBOARD_OUTPUT_DIR"] = str(output_base_dir)
    app_path = Path(__file__).resolve()
    subprocess.run(
        [sys.executable, "-m", "solara", "run", str(app_path), "--port", str(port)],
        env=env,
        check=True,
    )
