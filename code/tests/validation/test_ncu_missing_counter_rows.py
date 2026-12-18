"""Check missing wide-row counters and retained launcher failure evidence."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from validation import ncu_launcher
from validation.ncu_postprocess import NCUCounterUnavailableError, NCUPostprocessError, _sum_arithmetic_counters


COUNTERS = ncu_launcher.ARITHMETIC_COUNTERS
WEIGHTS = ncu_launcher.COUNTER_WEIGHTS
DIMENSIONS = {"batch": 32, "input_width": 64, "output_width": 32, "active_rows": 8, "bias": True}
SUMMARY = {"calculated_flops_repeated": 100, "tolerance_class": "custom", "pass": True,
           "numerical_check_passed": True, "numerical_details": {"retained": 3}}


def _export(counter: int, missing: str, later: bool) -> str:
    """Build a wide export with one absent cell in the selected row."""
    values = ["5", "10", "15"]
    if missing == "short":
        values = values[:counter]
    else:
        values[counter] = missing
    header = "Kernel Name," + ",".join(COUNTERS) + "\n"
    previous = "prior,5,10,15\n" if later else ""
    return header + previous + ",".join(["kernel", *values]) + "\n"


@pytest.mark.parametrize("counter", range(3))
@pytest.mark.parametrize("missing", ["short", "", "   "])
@pytest.mark.parametrize("later", [False, True])
def test_missing_row_counter_is_unavailable_with_retained_facts(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, counter: int, missing: str, later: bool) -> None:
    """Identify the missing counter without publishing a partial total."""
    root = tmp_path / "audit"
    export = _export(counter, missing, later)
    raw = tmp_path / "input.csv"
    raw.write_text(export, encoding="utf-8")
    row_number = 2 if later else 1
    with pytest.raises(NCUCounterUnavailableError, match="counter_unavailable") as parsed:
        _sum_arithmetic_counters(raw, COUNTERS, WEIGHTS)
    assert COUNTERS[counter] in str(parsed.value)
    assert f"row {row_number}" in str(parsed.value)

    monkeypatch.setattr(ncu_launcher, "_resolve_ncu_executable", lambda: "host-ncu")
    monkeypatch.setattr(ncu_launcher, "_cuda_identity", lambda: {"name": "host-double"})

    def run_double(_command: list[str], *, role: str, **_kwargs: object) -> SimpleNamespace:
        """Replace capture and export processes with test-owned data."""
        if role == "NCU direct FLOP case":
            (root / "profiler/ncu/report.ncu-rep").write_bytes(b"report")
            (root / "case_summary.json").write_text(json.dumps(SUMMARY), encoding="utf-8")
            (root / "status.json").write_text(json.dumps({"state": "completed", "pass": True}), encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="capture", stderr="")
        assert role == "NCU arithmetic export"
        return SimpleNamespace(returncode=0, stdout=export, stderr="")

    monkeypatch.setattr(ncu_launcher, "run_bounded", run_double)
    with pytest.raises(NCUCounterUnavailableError, match="counter_unavailable") as launched:
        ncu_launcher.profile_flop_validation("selected_linear_rows", dimensions=DIMENSIONS,
                                             repetitions=1, output_root=root)
    assert COUNTERS[counter] in str(launched.value)
    assert f"row {row_number}" in str(launched.value)
    assert (root / "profiler/ncu/raw_export.csv").read_bytes() == export.encode("utf-8")
    assert json.loads((root / "case_summary.json").read_text(encoding="utf-8")) == SUMMARY
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed" and status["pass"] is False
    assert str(launched.value) in status["error"]
    entries = json.loads((root / "artifact_hashes.json").read_text(encoding="utf-8"))["artifacts"]
    paths = [entry["path"] for entry in entries]
    actual = {path.relative_to(root).as_posix() for path in root.rglob("*")
              if path.is_file() and path.name != "artifact_hashes.json"}
    assert len(paths) == len(set(paths))
    assert set(paths) == actual
    assert {"status.json", "case_summary.json", "profiler/ncu/raw_export.csv"} <= set(paths)
    for entry in entries:
        data = (root / entry["path"]).read_bytes()
        assert entry["byte_length"] == len(data)
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()


def test_zero_and_weighted_rows_remain_valid(tmp_path: Path) -> None:
    """Preserve zero observations and the launcher's weighted multi-row sum."""
    raw = tmp_path / "input.csv"
    raw.write_text("Kernel Name," + ",".join(COUNTERS) + "\nfirst,0,0,0\nsecond,5,10,15\n", encoding="utf-8")
    assert tuple(WEIGHTS[name] for name in COUNTERS) == (1, 2, 1)
    assert _sum_arithmetic_counters(raw, COUNTERS, WEIGHTS) == 40


@pytest.mark.parametrize("value", ["invalid", "-1", "NaN", "Infinity", "1.5"])
def test_nonempty_invalid_counter_remains_numeric_error(tmp_path: Path, value: str) -> None:
    """Keep malformed and invalid nonempty values distinct from missing coverage."""
    raw = tmp_path / "input.csv"
    raw.write_text("Kernel Name," + ",".join(COUNTERS) + f"\nkernel,{value},10,15\n", encoding="utf-8")
    with pytest.raises(NCUPostprocessError) as error:
        _sum_arithmetic_counters(raw, COUNTERS, WEIGHTS)
    assert not isinstance(error.value, NCUCounterUnavailableError)
