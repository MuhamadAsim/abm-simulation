"""Tests for NetworkX-backed weighted trust network."""

from __future__ import annotations

import pytest

from cpabm.trust.trust_network import TrustNetwork


def test_trust_network_bounds_and_updates() -> None:
    """Verify trust edge weights remain bounded in [0, 1] across updates."""
    net = TrustNetwork(growth_rate_smoothing_alpha=0.5)
    assert net.set_trust("child", "parent", 1.5) == 1.0
    assert net.set_trust("child", "stranger_1", -0.2) == 0.0
    assert net.get_trust("child", "parent") == 1.0
    assert net.get_trust("child", "unknown", default=0.25) == 0.25

    net.set_trust("child", "stranger_1", 0.1)
    updated = net.apply_logistic_growth("child", "stranger_1", r=0.2)
    expected = 0.1 + 0.2 * 0.1 * 0.9
    assert updated == pytest.approx(expected)
    assert net.trust_growth_rate("stranger_1") > 0.0

    decayed = net.apply_decay("child", "stranger_1", decay=0.05)
    assert decayed == pytest.approx(expected - 0.05)


def test_trust_network_remove_agent() -> None:
    """Removing an agent deletes its node and growth-rate entries."""
    net = TrustNetwork()
    net.set_trust("child", "stranger_1", 0.2)
    net.update_trust("child", "stranger_1", 0.1)
    net.remove_agent("stranger_1")
    assert net.get_trust("child", "stranger_1") == 0.0
    assert net.trust_growth_rate("stranger_1") == 0.0
