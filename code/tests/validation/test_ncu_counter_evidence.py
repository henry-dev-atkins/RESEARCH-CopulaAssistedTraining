"""Host checks for factual NCU arithmetic counter evidence."""

import json
from pathlib import Path

import pytest

from validation.ncu_postprocess import NCUPostprocessError, update_case_summary_from_ncu


def test_empty_wide_export_cannot_be_reported_as_zero(tmp_path: Path) -> None:
    """A header without observations cannot establish zero arithmetic work."""

    raw = tmp_path / "profiler" / "ncu" / "raw_export.csv"
    raw.parent.mkdir(parents=True)
    raw.write_text("Kernel Name,arithmetic\n", encoding="utf-8")
    summary = tmp_path / "case_summary.json"
    original = json.dumps({"calculated_flops_repeated": 0, "pass": True})
    summary.write_text(original, encoding="utf-8")
    with pytest.raises(NCUPostprocessError):
        update_case_summary_from_ncu(tmp_path, arithmetic_counters=("arithmetic",))
    assert summary.read_text(encoding="utf-8") == original
    assert raw.read_text(encoding="utf-8") == "Kernel Name,arithmetic\n"


@pytest.mark.parametrize("count", ["9007199254740993", "9.007199254740993e15"])
def test_large_integral_counters_are_exact(tmp_path: Path, count: str) -> None:
    """Integer counters retain values beyond binary floating-point precision."""

    from validation.ncu_postprocess import _sum_arithmetic_counters

    raw = tmp_path / "raw.csv"
    raw.write_text(f"Kernel Name,arithmetic\nkernel,{count}\n", encoding="utf-8")
    assert _sum_arithmetic_counters(raw, ("arithmetic",), {"arithmetic": 1}) == 9007199254740993


@pytest.mark.parametrize("count", ["-1", "NaN", "Infinity", "1.5"])
def test_invalid_counter_is_rejected(tmp_path: Path, count: str) -> None:
    """Negative, nonfinite and fractional counts cannot be arithmetic evidence."""

    from validation.ncu_postprocess import _sum_arithmetic_counters

    raw = tmp_path / "raw.csv"
    raw.write_text(f"Kernel Name,arithmetic\nkernel,{count}\n", encoding="utf-8")
    with pytest.raises(NCUPostprocessError):
        _sum_arithmetic_counters(raw, ("arithmetic",), {"arithmetic": 1})
