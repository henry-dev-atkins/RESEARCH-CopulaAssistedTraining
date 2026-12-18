"""Direct instrumentation input tests."""

from pathlib import Path

import pytest

from validation.instrumentation import InstrumentationConfigError, RAW_CASE, RAW_DIMENSIONS, run_raw_instrumentation


def test_raw_case_rejects_unknown_case(tmp_path: Path) -> None:
    with pytest.raises(InstrumentationConfigError):
        run_raw_instrumentation("unknown", dimensions=RAW_DIMENSIONS, repetitions=1, output_root=tmp_path / "out")


def test_raw_case_rejects_extra_dimensions(tmp_path: Path) -> None:
    with pytest.raises(InstrumentationConfigError):
        run_raw_instrumentation(RAW_CASE, dimensions={**RAW_DIMENSIONS, "extra": 1}, repetitions=1, output_root=tmp_path / "out")


def test_raw_case_rejects_non_specification_repetition_count(tmp_path: Path) -> None:
    with pytest.raises(InstrumentationConfigError, match="exactly seven"):
        run_raw_instrumentation(RAW_CASE, dimensions=RAW_DIMENSIONS, repetitions=6, output_root=tmp_path / "out")


def test_raw_case_rejects_invalid_input_before_reservation(tmp_path: Path) -> None:
    output = tmp_path / "out"
    with pytest.raises(InstrumentationConfigError):
        run_raw_instrumentation(RAW_CASE, dimensions=RAW_DIMENSIONS, repetitions=6, output_root=output)
    assert not output.exists()
