"""Solara dashboard subpackage (live mode)."""

from cpabm.dashboard.app import LiveDashboard, Page, launch_dashboard
from cpabm.dashboard.charts import (
    build_components_chart,
    build_dwell_chart,
    build_ewma_chart,
    build_trust_chart,
    build_trust_graph_figure,
    build_world_figure,
)
from cpabm.dashboard.state import (
    AgentInspectorInfo,
    ChartSample,
    LiveDashboardController,
    LiveUISnapshot,
    RingBuffer,
)

__all__ = [
    "AgentInspectorInfo",
    "ChartSample",
    "LiveDashboard",
    "LiveDashboardController",
    "LiveUISnapshot",
    "Page",
    "RingBuffer",
    "build_components_chart",
    "build_dwell_chart",
    "build_ewma_chart",
    "build_trust_chart",
    "build_trust_graph_figure",
    "build_world_figure",
    "launch_dashboard",
]
