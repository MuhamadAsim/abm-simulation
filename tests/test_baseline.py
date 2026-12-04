"""Tests for pure Python/NumPy BaselineTracker, fallback hierarchy, and freeze policy."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from cpabm.baseline.baseline import BaselineTracker
from cpabm.baseline.context import ContextKey


def test_baseline_converges_on_synthetic_data() -> None:
    """EW mean and std converge toward stationary synthetic normal observations."""
    rng = np.random.default_rng(7)
    tracker = BaselineTracker(
        alpha_default=0.05,
        alpha_risk_factors=0.005,
        freeze_on_alert=True,
        min_samples=10,
        min_std=1e-3,
    )
    ctx = ContextKey("morning", "weekday", "term")

    for val in rng.normal(loc=100.0, scale=10.0, size=500):
        tracker.update("duration", ctx, float(val))

    stats = tracker.get_stats("duration", ctx)
    assert stats is not None
    assert stats.count == 500
    assert abs(stats.mean - 100.0) < 4.5
    assert abs(stats.safe_std(tracker.min_std) - 10.0) < 4.0

    # Risk factors use slower alpha_risk_factors
    assert tracker.alpha_for("trust_network") == pytest.approx(0.005)
    assert tracker.alpha_for("duration") == pytest.approx(0.05)


def test_frozen_baseline_does_not_change() -> None:
    """Calling freeze() turns update() into a no-op until unfreeze()."""
    tracker = BaselineTracker(
        alpha_default=0.1,
        alpha_risk_factors=0.01,
        freeze_on_alert=True,
        min_samples=5,
    )
    ctx = ContextKey("afternoon", "weekday", "term")
    for _ in range(10):
        tracker.update("duration", ctx, 60.0)

    before = tracker.get_exact_stats("duration", ctx)
    assert before is not None
    mean_before, var_before, count_before = before.mean, before.variance, before.count

    tracker.freeze()
    assert tracker.is_frozen is True
    for _ in range(20):
        tracker.update("duration", ctx, 500.0)

    after_frozen = tracker.get_exact_stats("duration", ctx)
    assert after_frozen is not None
    assert after_frozen.mean == mean_before
    assert after_frozen.variance == var_before
    assert after_frozen.count == count_before

    tracker.unfreeze()
    assert tracker.is_frozen is False
    tracker.update("duration", ctx, 120.0)
    after_unfrozen = tracker.get_exact_stats("duration", ctx)
    assert after_unfrozen is not None
    assert after_unfrozen.count == count_before + 1
    assert after_unfrozen.mean > mean_before


def test_cold_start_and_hierarchical_context_fallback() -> None:
    """Cold start returns None; sparse exact contexts fall back to coarser parent contexts."""
    tracker = BaselineTracker(
        alpha_default=0.1,
        alpha_risk_factors=0.01,
        freeze_on_alert=True,
        min_samples=5,
    )
    term_ctx = ContextKey("morning", "weekday", "term")
    holiday_ctx = ContextKey("morning", "weekday", "holiday")
    weekend_holiday_ctx = ContextKey("morning", "weekend", "holiday")

    # Insufficient everywhere -> None
    tracker.update("duration", term_ctx, 50.0)
    assert tracker.resolve("duration", term_ctx) is None

    # Populate term_ctx past min_samples
    for _ in range(5):
        tracker.update("duration", term_ctx, 50.0)

    exact_res = tracker.resolve("duration", term_ctx)
    assert exact_res is not None
    assert exact_res.fallback_level == "exact"

    # holiday_ctx has 0 exact samples -> falls back to drop_season (morning, weekday, *)
    drop_season_res = tracker.resolve("duration", holiday_ctx)
    assert drop_season_res is not None
    assert drop_season_res.fallback_level == "drop_season"

    # weekend_holiday_ctx falls back to drop_day_type (morning, *, *)
    drop_day_res = tracker.resolve("duration", weekend_holiday_ctx)
    assert drop_day_res is not None
    assert drop_day_res.fallback_level == "drop_day_type"

    # Different time bucket falls back to global (*, *, *)
    night_res = tracker.resolve("duration", ContextKey("night", "weekend", "holiday"))
    assert night_res is not None
    assert night_res.fallback_level == "global"


def test_no_mesa_imports_in_baseline_and_detection() -> None:
    """baseline/ and detection/ packages must contain zero Mesa imports."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "cpabm"
    for subpkg in ("baseline", "detection"):
        for py_file in (src_root / subpkg).glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("mesa"), f"Mesa import in {py_file}"
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    assert not node.module.startswith("mesa"), f"Mesa import in {py_file}"
