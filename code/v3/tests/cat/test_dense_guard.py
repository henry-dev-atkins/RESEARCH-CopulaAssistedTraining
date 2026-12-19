"""Dense/no-fallback guard evidence tests."""

from __future__ import annotations

import pytest

from cat.common import CATConfigurationError
from cat.dense_guard import DENSE_GUARD_COUNTER_FIELDS, DenseGuard


def test_dense_guard_summary_emits_closed_counter_set() -> None:
    guard = DenseGuard()

    summary = guard.summary()

    assert summary["format_version"] == "cat_dense_guard"
    assert summary["passed"] is True
    assert summary["evidence_source"] == "runtime_explicit_guard_counters"
    assert "counter_" + "residency" not in summary
    assert {field for field in DENSE_GUARD_COUNTER_FIELDS if field in summary} == set(
        DENSE_GUARD_COUNTER_FIELDS
    )
    assert all(summary[field] == 0 for field in DENSE_GUARD_COUNTER_FIELDS)
    assert summary["reason_codes"] == []


def test_diagnostic_dense_guard_reports_without_failing() -> None:
    guard = DenseGuard()

    with pytest.raises(CATConfigurationError, match="Sparse route violated dense guard"):
        guard.record_forbidden_event(
            "autograd_fallback_count",
            section="exact_values",
            detail="diagnostic tensor route",
        )

    summary = guard.summary()
    assert summary["passed"] is False
    assert summary["autograd_fallback_count"] == 1
    assert summary["reason_codes"] == ["autograd_fallback"]


def test_dense_guard_fails_when_fatal_event_is_recorded() -> None:
    guard = DenseGuard()

    with pytest.raises(CATConfigurationError, match="Sparse route violated dense guard"):
        guard.record_forbidden_event(
            "cpu_or_implicit_transfer_count",
            section="apply_update",
            detail="per-step host synchronisation",
        )

    summary = guard.summary()
    assert summary["passed"] is False
    assert summary["cpu_or_implicit_transfer_count"] == 1
    assert "cpu_or_implicit_transfer" in summary["reason_codes"]


def test_dense_guard_evidence_views_cannot_be_mutated() -> None:
    """Published guard evidence cannot be changed through retained views."""

    guard = DenseGuard()
    counters = guard.counters
    events = guard.events

    with pytest.raises(TypeError):
        counters["autograd_fallback_count"] = 1  # type: ignore[index]
    assert events == ()
