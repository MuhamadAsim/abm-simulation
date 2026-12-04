"""Scenario definitions and pluggable tipping-point rules."""

from cpabm.scenarios.park import ParkScenario, ParkTippingPointRule
from cpabm.scenarios.school import SchoolScenario, SchoolTippingPointRule

__all__ = [
    "ParkScenario",
    "ParkTippingPointRule",
    "SchoolScenario",
    "SchoolTippingPointRule",
]
