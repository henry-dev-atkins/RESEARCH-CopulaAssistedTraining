"""Exercise real result verification when saved and live quality share a prefix."""

from pathlib import Path

import pytest

from tests.experiments.test_vision_checkpoint_contract import (
    test_real_fresh_and_reused_vision_result as _run_real_result,
)


@pytest.mark.parametrize("row", ["checkpoint", "terminal"])
@pytest.mark.parametrize("metric", ["accuracy", "crossentropy"])
@pytest.mark.parametrize("case", [
    "missing", "null", "boolean", "string", "nonfinite", "hugepos", "hugeneg",
    "matchingnull", "matchingfinite", "unrelated", "ambiguous", "mixedcontradiction",
])
@pytest.mark.parametrize("phase", ["fresh", "reuse"])
def test_same_prefix_quality_damage_uses_real_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: str, metric: str, case: str, phase: str,
    request: pytest.FixtureRequest,
) -> None:
    """Check both verification paths for each independently damaged quality value."""
    _run_real_result(tmp_path, monkeypatch, "linear_mnist", 2, f"matrix_{row}_{metric}_{case}", phase, request)


@pytest.mark.parametrize("row", ["checkpoint", "terminal"])
@pytest.mark.parametrize("metric", ["accuracy", "crossentropy"])
@pytest.mark.parametrize("case", ["mixednull", "mixedfinite"])
@pytest.mark.parametrize("phase", ["fresh", "reuse"])
def test_three_way_errors_at_same_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: str, metric: str, case: str, phase: str,
    request: pytest.FixtureRequest,
) -> None:
    """Keep matching, unrelated and ambiguous errors distinct in real result checks."""
    _run_real_result(tmp_path, monkeypatch, "linear_mnist", 2, f"matrix_{row}_{metric}_{case}", phase, request)


@pytest.mark.parametrize("phase", ["negative_checkpoint", "negative_terminal", "negative_both"])
def test_negative_accuracy_at_same_prefix_is_completed_and_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str, request: pytest.FixtureRequest,
) -> None:
    """Reuse completed results with independent negative accuracy observations."""
    _run_real_result(tmp_path, monkeypatch, "linear_mnist", 2, None, phase, request)
