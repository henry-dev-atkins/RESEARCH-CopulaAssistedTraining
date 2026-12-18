"""Check grouped arithmetic counters and connected failure publication."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from validation import ncu_launcher
from validation.ncu_postprocess import NCUCounterUnavailableError, NCUPostprocessError, _sum_arithmetic_counters


COUNTERS = ncu_launcher.ARITHMETIC_COUNTERS
WEIGHTS = ncu_launcher.COUNTER_WEIGHTS
SUMMARY = {"calculated_flops_repeated": 100, "tolerance_class": "custom", "pass": True,
           "numerical_check_passed": True, "numerical_details": {"retained": 3}}
DIMENSIONS = {"batch": 32, "input_width": 64, "output_width": 32, "active_rows": 8, "bias": True}


def _csv(value: str, *, later: bool = False) -> str:
    """Build a wide export with a quoted first counter and optional prior row."""
    header = "Kernel Name," + ",".join(COUNTERS) + "\n"
    prior = "prior,5,10,15\n" if later else ""
    return header + prior + f'kernel,"{value}",10,15\n'


@pytest.mark.parametrize("value,expected", [
    ("1,234", 1269), ("1,234.0", 1269), ("1,234e2", 123435),
    ("1,234.0e+2", 123435), ("+1,234", 1269), ("1,234,567", 1234602),
    ("  1,234.0  ", 1269), ("1234", 1269), ("1234.0", 1269), ("1234e2", 123435),
])
def test_wide_grouped_and_ungrouped_integral_values(tmp_path: Path, value: str, expected: int) -> None:
    """Sum valid counters using the real launcher weights."""
    raw = tmp_path / "raw.csv"
    raw.write_text(_csv(value), encoding="utf-8")
    assert tuple(WEIGHTS[name] for name in COUNTERS) == (1, 2, 1)
    assert _sum_arithmetic_counters(raw, COUNTERS, WEIGHTS) == expected


@pytest.mark.parametrize("value", ["1,,2", ",12", "12,", "1,23", "12,34,567", "1,234.0,0", "1,234e1,0"])
@pytest.mark.parametrize("later", [False, True])
def test_ambiguous_grouping_preserves_failure_evidence(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str, later: bool) -> None:
    """Reject malformed grouping without publishing a partial arithmetic total."""
    root = tmp_path / "audit"
    export = _csv(value, later=later)
    monkeypatch.setattr(ncu_launcher, "_resolve_ncu_executable", lambda: "host-ncu")
    monkeypatch.setattr(ncu_launcher, "_cuda_identity", lambda: {"name": "host-double"})

    def run_double(_command: list[str], *, role: str, **_kwargs: object) -> SimpleNamespace:
        """Replace both process calls with test-owned capture and export results."""
        if role == "NCU direct FLOP case":
            (root / "profiler/ncu/report.ncu-rep").write_bytes(b"report")
            (root / "case_summary.json").write_text(json.dumps(SUMMARY), encoding="utf-8")
            (root / "status.json").write_text(json.dumps({"state": "completed", "pass": True}), encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="capture", stderr="")
        assert role == "NCU arithmetic export"
        return SimpleNamespace(returncode=0, stdout=export, stderr="")

    monkeypatch.setattr(ncu_launcher, "run_bounded", run_double)
    with pytest.raises(NCUCounterUnavailableError, match="counter_unavailable"):
        ncu_launcher.profile_flop_validation("selected_linear_rows", dimensions=DIMENSIONS,
                                             repetitions=1, output_root=root)
    assert (root / "profiler/ncu/raw_export.csv").read_bytes() == export.encode("utf-8")
    assert json.loads((root / "case_summary.json").read_text(encoding="utf-8")) == SUMMARY
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed" and status["pass"] is False
    assert "counter_unavailable" in status["error"]
    rows = json.loads((root / "artifact_hashes.json").read_text(encoding="utf-8"))["artifacts"]
    paths = [row["path"] for row in rows]
    actual = {path.relative_to(root).as_posix() for path in root.rglob("*")
              if path.is_file() and path.name != "artifact_hashes.json"}
    assert len(paths) == len(set(paths))
    assert set(paths) == actual
    assert {"status.json", "case_summary.json", "profiler/ncu/raw_export.csv"} <= set(paths)
    for row in rows:
        data = (root / row["path"]).read_bytes()
        assert row["byte_length"] == len(data)
        assert row["sha256"] == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("value", ["1,234e-3", "-1", "NaN", "Infinity", "1.5", "invalid"])
def test_well_formed_invalid_numbers_keep_numeric_error(tmp_path: Path, value: str) -> None:
    """Keep invalid numeric values distinct from ambiguous grouping."""
    raw = tmp_path / "raw.csv"
    raw.write_text(_csv(value), encoding="utf-8")
    with pytest.raises(NCUPostprocessError) as error:
        _sum_arithmetic_counters(raw, COUNTERS, WEIGHTS)
    assert not isinstance(error.value, NCUCounterUnavailableError)
