"""Current measurement TODO regression tests."""

from __future__ import annotations

import pytest
import inspect

from experiments.metrics.flops import reduce_calculated_flops
from validation.flop_runner import run_flop_validation


def test_no_full_training_profiler_recorder_is_exported() -> None:
    """The metrics package must not export the removed full-training profiler."""

    import experiments.metrics as metrics

    assert not hasattr(metrics, "Flop" + "CountingRecorder")


@pytest.mark.cuda
def test_bounded_validation_replaces_ordinary_ncu_replay(repository_root, tmp_path) -> None:
    """FLOP evidence comes from one bounded validation case."""

    result = run_flop_validation(
        "selected_linear_rows",
        dimensions={
            "batch": 32,
            "input_width": 64,
            "output_width": 32,
            "active_rows": 1,
            "bias": True,
        },
        repetitions=1,
        output_root=tmp_path / "case",
    )

    assert result.joinpath("case_summary.json").is_file()
    assert not result.joinpath("flop_counting").exists()


def test_calculated_flop_reducer_has_no_profiler_inputs() -> None:
    """Ordinary FLOP reduction must stay arithmetic-only."""

    source = inspect.getsource(reduce_calculated_flops).lower()

    assert "profiler" not in source
    assert "ncu" not in source
    assert "active_ratio" not in source
