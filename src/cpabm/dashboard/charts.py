"""Matplotlib Figure builders for the Solara dashboard (no pyplot global state)."""

from __future__ import annotations

import math
from typing import Any

import matplotlib.patches as mpatches
import networkx as nx
from matplotlib.figure import Figure

from cpabm.dashboard.state import ChartSample, LiveUISnapshot

_STATE_BG_COLORS = {
    "green": "#dcfce7",
    "yellow": "#fef9c3",
    "red": "#fee2e2",
}


def build_world_figure(snapshot: LiveUISnapshot) -> Figure:
    """Draw the 3 location boxes (home, school, park), agents inside, and proximity lines."""
    fig = Figure(figsize=(6.5, 3.6), dpi=100)
    ax = fig.add_subplot(111)
    ax.set_xlim(0.0, 3.0)
    ax.set_ylim(-0.55, 1.15)
    ax.axis("off")
    ax.set_title("World View (3 Locations & Co-Location)", fontsize=10, fontweight="bold")

    box_specs = [
        ("home", 0.08, "#eff6ff", "#3b82f6"),
        ("school", 1.08, "#f0fdf4", "#22c55e"),
        ("park", 2.08, "#fefce8", "#eab308"),
    ]
    agent_positions: dict[str, tuple[float, float]] = {}

    for loc_name, x0, fill, edge in box_specs:
        rect = mpatches.FancyBboxPatch(
            (x0, 0.05),
            0.84,
            0.95,
            boxstyle="round,pad=0.03",
            facecolor=fill,
            edgecolor=edge,
            linewidth=2.0,
        )
        ax.add_patch(rect)
        loc_trust = snapshot.location_trusts.get(loc_name, 0.0)
        occupants = list(snapshot.location_occupants.get(loc_name, ()))
        ax.text(
            x0 + 0.42,
            0.93,
            f"{loc_name.upper()} (trust={loc_trust:.2f})",
            ha="center",
            va="top",
            fontsize=8.5,
            fontweight="bold",
            color="#1e293b",
        )

        # Place agents inside box on a neat 2-column sub-grid
        for idx, aid in enumerate(occupants):
            col = idx % 2
            row = idx // 2
            px = x0 + (0.25 if col == 0 else 0.59)
            py = 0.72 - row * 0.22
            agent_positions[aid] = (px, py)

    # Off-site / work strip at bottom
    offsite_rect = mpatches.FancyBboxPatch(
        (0.08, -0.45),
        2.84,
        0.35,
        boxstyle="round,pad=0.02",
        facecolor="#f8fafc",
        edgecolor="#94a3b8",
        linewidth=1.2,
        linestyle="--",
    )
    ax.add_patch(offsite_rect)
    ax.text(0.14, -0.17, "OFF-SITE / WORK:", fontsize=7.5, color="#475569", fontweight="bold")
    offsite_agents = [
        aid
        for aid, info in sorted(snapshot.agent_states.items())
        if info.location not in ("home", "school", "park")
    ]
    for idx, aid in enumerate(offsite_agents):
        px = 1.05 + idx * 0.45
        py = -0.28
        agent_positions[aid] = (px, py)

    # Proximity lines between child and strangers in proximity
    if "child" in agent_positions:
        cx, cy = agent_positions["child"]
        for aid, info in snapshot.agent_states.items():
            if info.role == "stranger" and info.in_proximity and aid in agent_positions:
                sx, sy = agent_positions[aid]
                ax.plot(
                    [cx, sx],
                    [cy, sy],
                    color="#dc2626",
                    linestyle="--",
                    linewidth=2.2,
                    zorder=3,
                )

    # Draw agent markers and labels
    for aid, (px, py) in agent_positions.items():
        info = snapshot.agent_states[aid]
        if info.role == "child":
            color, marker, size = "#2563eb", "*", 180
        elif info.role == "stranger":
            color, marker, size = "#dc2626", "D", 95
        else:
            color, marker, size = "#0f766e", "o", 85

        ax.scatter([px], [py], c=color, marker=marker, s=size, zorder=4, edgecolors="#0f172a")
        label = aid if info.role != "stranger" else f"{aid} ({info.aggression:.2f})"
        ax.text(
            px,
            py - 0.08,
            label,
            ha="center",
            va="top",
            fontsize=7.2,
            color="#0f172a",
            fontweight="bold" if info.role in ("child", "stranger") else "normal",
        )

    fig.tight_layout()
    return fig


def build_trust_graph_figure(snapshot: LiveUISnapshot) -> Figure:
    """Draw NetworkX trust network with edge thickness and color mapped to trust [0, 1]."""
    fig = Figure(figsize=(4.6, 3.6), dpi=100)
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.set_title("Trust Network (Edges in [0, 1])", fontsize=10, fontweight="bold")

    graph = nx.Graph()
    graph.add_node("child")
    for aid, weight in sorted(snapshot.trust_edges.items()):
        graph.add_edge("child", aid, weight=weight)

    pos: dict[str, tuple[float, float]] = {"child": (0.0, 0.0)}
    neighbors = [n for n in graph.nodes if n != "child"]
    for idx, aid in enumerate(neighbors):
        angle = 2.0 * math.pi * idx / max(1, len(neighbors))
        pos[aid] = (math.cos(angle), math.sin(angle))

    # Draw edges with thickness & color proportional to trust
    for aid in neighbors:
        w = float(snapshot.trust_edges.get(aid, 0.0))
        x0, y0 = pos["child"]
        x1, y1 = pos[aid]
        color = "#dc2626" if w < 0.3 else ("#ca8a04" if w < 0.65 else "#16a34a")
        ax.plot([x0, x1], [y0, y1], color=color, linewidth=1.0 + 4.5 * w, alpha=0.85, zorder=1)
        ax.text(
            0.55 * x1,
            0.55 * y1,
            f"{w:.2f}",
            ha="center",
            va="center",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": color},
            zorder=2,
        )

    for node, (nx_x, nx_y) in pos.items():
        if node == "child":
            color, size = "#2563eb", 360
        elif node in snapshot.stranger_ids:
            color, size = "#dc2626", 260
        else:
            color, size = "#0f766e", 260
        ax.scatter([nx_x], [nx_y], c=color, s=size, zorder=3, edgecolors="#0f172a")
        ax.text(nx_x, nx_y - 0.22, node, ha="center", va="top", fontsize=8, fontweight="bold")

    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)
    fig.tight_layout()
    return fig


def build_ewma_chart(
    samples: list[ChartSample],
    events: list[dict[str, Any]],
) -> Figure:
    """Plot EWMA vs thresholds with stacked component contributions, state bands, and events."""
    fig = Figure(figsize=(6.4, 3.2), dpi=100)
    ax = fig.add_subplot(111)
    ax.set_title(
        "EWMA Anomaly Score & Stacked Weighted Component Contributions",
        fontsize=9.5,
        fontweight="bold",
    )

    if not samples:
        ax.text(0.5, 0.5, "No steps recorded yet", ha="center", va="center", transform=ax.transAxes)
        fig.tight_layout()
        return fig

    steps = [s.step for s in samples]
    ewma_vals = [s.ewma for s in samples]
    c_dur = [s.ewma_comp_duration for s in samples]
    c_trust = [s.ewma_comp_trust_network for s in samples]
    c_prox = [s.ewma_comp_stranger_proximity for s in samples]
    c_co = [s.ewma_comp_co_occurrence for s in samples]

    # Background state bands
    for idx, s in enumerate(samples):
        left = s.step - 0.5
        right = s.step + 0.5
        bg = _STATE_BG_COLORS.get(s.alert_state, "#f8fafc")
        ax.axvspan(left, right, facecolor=bg, alpha=0.55, zorder=0)
        if idx == 0:
            continue

    # Stacked component contributions directly under the EWMA curve
    ax.stackplot(
        steps,
        c_dur,
        c_trust,
        c_prox,
        c_co,
        labels=["duration", "trust_network", "stranger_proximity", "co_occurrence"],
        colors=["#60a5fa", "#a78bfa", "#f87171", "#fbbf24"],
        alpha=0.55,
        zorder=1,
    )
    ax.plot(steps, ewma_vals, color="#0f172a", linewidth=2.0, label="EWMA total", zorder=3)

    # Yellow and red threshold lines (from latest finalized threshold values in window)
    y_thresh = next(
        (s.threshold_yellow for s in reversed(samples) if s.threshold_yellow is not None),
        None,
    )
    r_thresh = next(
        (s.threshold_red for s in reversed(samples) if s.threshold_red is not None),
        None,
    )
    if y_thresh is not None:
        ax.axhline(
            y_thresh,
            color="#ca8a04",
            linestyle="--",
            linewidth=1.5,
            label=f"Yellow ({y_thresh:.3f})",
            zorder=4,
        )
    if r_thresh is not None:
        ax.axhline(
            r_thresh,
            color="#dc2626",
            linestyle="--",
            linewidth=1.5,
            label=f"Red ({r_thresh:.3f})",
            zorder=4,
        )

    # Event / command markers inside the visible window
    min_step, max_step = steps[0], steps[-1]
    seen_event_steps: set[int] = set()
    for ev in events:
        ev_step = int(ev.get("step", -1))
        if min_step <= ev_step <= max_step and ev_step not in seen_event_steps:
            seen_event_steps.add(ev_step)
            ax.axvline(ev_step, color="#475569", linestyle=":", linewidth=1.0, alpha=0.75, zorder=2)

    ax.set_xlabel("Step", fontsize=8.5)
    ax.set_ylabel("EWMA Score", fontsize=8.5)
    ax.set_ylim(0.0, max(1.0, max(ewma_vals) * 1.15, (r_thresh or 0.0) * 1.15))
    ax.legend(loc="upper left", fontsize=7.2, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def build_components_chart(samples: list[ChartSample]) -> Figure:
    """Plot per-component normalized deviations in [0, 1]."""
    fig = Figure(figsize=(6.4, 3.2), dpi=100)
    ax = fig.add_subplot(111)
    ax.set_title("Component Normalized Deviations [0, 1]", fontsize=9.5, fontweight="bold")

    if not samples:
        ax.text(0.5, 0.5, "No steps recorded yet", ha="center", va="center", transform=ax.transAxes)
        fig.tight_layout()
        return fig

    steps = [s.step for s in samples]
    series = [
        ("duration", [s.comp_duration or 0.0 for s in samples], "#2563eb"),
        ("trust_network", [s.comp_trust_network or 0.0 for s in samples], "#7c3aed"),
        ("stranger_proximity", [s.comp_stranger_proximity or 0.0 for s in samples], "#dc2626"),
        ("co_occurrence", [s.comp_co_occurrence or 0.0 for s in samples], "#d97706"),
    ]
    for label, vals, color in series:
        ax.plot(steps, vals, label=label, color=color, linewidth=1.6)

    ax.set_xlabel("Step", fontsize=8.5)
    ax.set_ylabel("Deviation", fontsize=8.5)
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="upper left", fontsize=7.5, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def build_trust_chart(samples: list[ChartSample]) -> Figure:
    """Plot trust scores per edge and stranger trust growth rate on secondary axis."""
    fig = Figure(figsize=(6.4, 3.2), dpi=100)
    ax = fig.add_subplot(111)
    ax.set_title("Trust Scores & Stranger Trust Growth Rate", fontsize=9.5, fontweight="bold")

    if not samples:
        ax.text(0.5, 0.5, "No steps recorded yet", ha="center", va="center", transform=ax.transAxes)
        fig.tight_layout()
        return fig

    steps = [s.step for s in samples]
    l1 = ax.plot(steps, [s.trust_parent for s in samples], label="parent", color="#16a34a")
    l2 = ax.plot(steps, [s.trust_teacher for s in samples], label="teacher", color="#0284c7")
    l3 = ax.plot(steps, [s.trust_friend for s in samples], label="friend", color="#6366f1")
    l4 = ax.plot(
        steps,
        [s.max_stranger_trust for s in samples],
        label="stranger (max)",
        color="#dc2626",
        linewidth=2.0,
    )
    ax.set_xlabel("Step", fontsize=8.5)
    ax.set_ylabel("Trust Weight [0, 1]", fontsize=8.5)
    ax.set_ylim(-0.02, 1.05)

    ax2 = ax.twinx()
    l5 = ax2.plot(
        steps,
        [s.stranger_trust_growth_rate for s in samples],
        label="stranger growth rate",
        color="#ea580c",
        linestyle="--",
        linewidth=1.7,
    )
    ax2.set_ylabel("Growth Rate / Step", fontsize=8.5, color="#ea580c")

    lines = l1 + l2 + l3 + l4 + l5
    labels = [str(line.get_label()) for line in lines]
    ax.legend(lines, labels, loc="upper left", fontsize=7.2, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def build_dwell_chart(samples: list[ChartSample]) -> Figure:
    """Plot child dwell time at current location vs baseline mean +/- 2 std."""
    fig = Figure(figsize=(6.4, 3.2), dpi=100)
    ax = fig.add_subplot(111)
    ax.set_title(
        "Child Dwell Time vs Context Baseline (Mean ± 2 Std)",
        fontsize=9.5,
        fontweight="bold",
    )

    if not samples:
        ax.text(0.5, 0.5, "No steps recorded yet", ha="center", va="center", transform=ax.transAxes)
        fig.tight_layout()
        return fig

    steps = [s.step for s in samples]
    dwells = [s.child_dwell for s in samples]
    ax.plot(steps, dwells, label="child dwell (min)", color="#2563eb", linewidth=1.8)

    valid_means = [
        (s.step, s.baseline_dwell_mean, s.baseline_dwell_std or 0.0)
        for s in samples
        if s.baseline_dwell_mean is not None
    ]
    if valid_means:
        b_steps = [t[0] for t in valid_means]
        b_means = [t[1] for t in valid_means]
        b_upper = [t[1] + 2.0 * t[2] for t in valid_means]
        b_lower = [max(0.0, t[1] - 2.0 * t[2]) for t in valid_means]
        ax.plot(b_steps, b_means, label="baseline mean", color="#0f766e", linestyle="--")
        ax.fill_between(
            b_steps,
            b_lower,
            b_upper,
            color="#99f6e4",
            alpha=0.45,
            label="baseline mean ± 2 std",
        )

    ax.set_xlabel("Step", fontsize=8.5)
    ax.set_ylabel("Minutes", fontsize=8.5)
    ax.set_ylim(bottom=0.0)
    ax.legend(loc="upper left", fontsize=7.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig
