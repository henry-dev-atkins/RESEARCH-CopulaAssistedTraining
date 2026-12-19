"""CPU-only checks for NCU tolerance decisions and failed audit evidence."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from validation import ncu_launcher
from validation.ncu_postprocess import NCUPostprocessError, update_case_summary_from_ncu


def _case(root: Path, calculated: object, tolerance: object, observed: int, passed: bool = True) -> tuple[Path, Path, dict]:
    """Create a worker summary and one complete host-only arithmetic export."""
    raw = root / "profiler" / "ncu" / "raw_export.csv"
    raw.parent.mkdir(parents=True)
    raw.write_text(f"Kernel Name,arithmetic\nkernel,{observed}\n", encoding="utf-8")
    summary = root / "case_summary.json"
    facts = {"calculated_flops_repeated": calculated, "tolerance_class": tolerance,
             "pass": passed, "numerical_check_passed": passed,
             "numerical_details": {"error": 0.0}, "reasons": ["worker fact"]}
    summary.write_text(json.dumps(facts), encoding="utf-8")
    return summary, raw, facts


@pytest.mark.parametrize("tolerance,calculated,observed,expected", [
    ("custom", 100, 132, True), ("custom", 100, 133, False),
    ("custom", 10000, 10200, True), ("custom", 10000, 10201, False),
    ("vendor", 100, 228, True), ("vendor", 100, 229, False),
    ("vendor", 10000, 11500, True), ("vendor", 10000, 11501, False),
    ("solver", 400, 300, True), ("solver", 400, 299, False),
    ("solver", 400, 500, True), ("solver", 400, 501, False),
    ("custom", 100000000000000000, 102000000000000001, False),
    ("vendor", 100000000000000000, 115000000000000001, False),
    ("solver", 100000000000000000, 125000000000000001, False),
    ("custom", 0, 32, True), ("custom", 0, 33, False),
    ("vendor", 0, 128, True), ("vendor", 0, 129, False),
])
def test_tolerance_boundaries(tmp_path: Path, tolerance: str, calculated: int, observed: int, expected: bool) -> None:
    """Use exact inclusive class boundaries and preserve worker facts and raw bytes."""
    summary, raw, facts = _case(tmp_path, calculated, tolerance, observed)
    original = raw.read_bytes()
    result = update_case_summary_from_ncu(tmp_path, arithmetic_counters=("arithmetic",))
    assert result["pass"] is expected
    assert result["counter_qualification"]["status"] == ("passed" if expected else "failed")
    assert raw.read_bytes() == original
    assert all(result[key] == value for key, value in facts.items() if key != "pass")
    if calculated == 0:
        assert result["relative_difference"] is None
        assert result["observed_to_calculated_ratio"] is None
    assert json.loads(summary.read_text(encoding="utf-8")) == result


@pytest.mark.parametrize("observed", [0, 23])
@pytest.mark.parametrize("passed", [True, False])
def test_solver_zero_preserves_facts(tmp_path: Path, observed: int, passed: bool) -> None:
    """Unspecified solver-zero tolerance publishes observed facts before failing."""
    summary, raw, facts = _case(tmp_path, 0, "solver", observed, passed)
    original = raw.read_bytes()
    with pytest.raises(NCUPostprocessError, match="solver_zero_tolerance_unspecified"):
        update_case_summary_from_ncu(tmp_path, arithmetic_counters=("arithmetic",), counter_weights={"arithmetic": 1})
    result = json.loads(summary.read_text(encoding="utf-8"))
    assert raw.read_bytes() == original
    assert result["observed_arithmetic_repeated"] == observed
    assert result["absolute_difference"] == observed
    assert result["relative_difference"] is None
    assert result["observed_to_calculated_ratio"] is None
    assert result["counter_qualification"] == {"status": "unqualified", "reason": "solver_zero_tolerance_unspecified", "arithmetic_counters": ["arithmetic"], "weights": {"arithmetic": 1}}
    assert result["case_pass_before_counter_qualification"] is passed
    assert result["pass"] is False
    assert all(result[key] == value for key, value in facts.items() if key != "pass")


@pytest.mark.parametrize("calculated,tolerance", [(0, None), (0, 1), (0, "other"), (-1, "custom"), (True, "custom"), (1.0, "custom"), (None, "custom")])
def test_invalid_case_unchanged(tmp_path: Path, calculated: object, tolerance: object) -> None:
    """Invalid case metadata fails without changing the original evidence."""
    summary, raw, _ = _case(tmp_path, calculated, tolerance, 1)
    original = summary.read_bytes(), raw.read_bytes()
    with pytest.raises(NCUPostprocessError):
        update_case_summary_from_ncu(tmp_path, arithmetic_counters=("arithmetic",))
    assert (summary.read_bytes(), raw.read_bytes()) == original


def test_missing_class_and_counter_precedence(tmp_path: Path) -> None:
    """Counter parsing precedes class validation and neither error changes bytes."""
    summary, raw, _ = _case(tmp_path, 1, "custom", 1)
    facts = json.loads(summary.read_text(encoding="utf-8"))
    del facts["tolerance_class"]
    summary.write_text(json.dumps(facts), encoding="utf-8")
    original = summary.read_bytes(), raw.read_bytes()
    with pytest.raises(NCUPostprocessError, match="arithmetic counter is missing"):
        update_case_summary_from_ncu(tmp_path, arithmetic_counters=("missing",))
    with pytest.raises(NCUPostprocessError):
        update_case_summary_from_ncu(tmp_path, arithmetic_counters=("arithmetic",))
    assert (summary.read_bytes(), raw.read_bytes()) == original


def test_worker_failure_is_not_overridden(tmp_path: Path) -> None:
    """A passing tolerance cannot turn a numerical failure into success."""
    _case(tmp_path, 100, "custom", 100, False)
    result = update_case_summary_from_ncu(tmp_path, arithmetic_counters=("arithmetic",))
    assert result["counter_qualification"]["status"] == "passed"
    assert result["pass"] is False
    assert result["numerical_check_passed"] is False


@pytest.mark.parametrize("observed", [0, 23])
@pytest.mark.parametrize("passed", [True, False])
def test_launcher_records_solver_zero_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, observed: int, passed: bool) -> None:
    """Real launcher failure handling hashes retained facts without starting a process."""
    root = tmp_path / "audit"
    counters = ncu_launcher.ARITHMETIC_COUNTERS
    csv = "Kernel Name," + ",".join(counters) + f"\nkernel,{observed},0,0\n"
    facts = {"calculated_flops_repeated": 0, "tolerance_class": "solver", "pass": passed,
             "numerical_check_passed": passed, "numerical_details": {"error": 0.0}, "reasons": ["worker fact"]}
    monkeypatch.setattr(ncu_launcher, "_resolve_ncu_executable", lambda: "synthetic-ncu")
    monkeypatch.setattr(ncu_launcher, "_cuda_identity", lambda: {"name": "synthetic"})

    def run_double(command: list[str], *, role: str, **kwargs: object) -> SimpleNamespace:
        """Supply capture files or a synthetic CSV without launching a process."""
        if role == "NCU direct FLOP case":
            (root / "profiler" / "ncu" / "report.ncu-rep").write_bytes(b"report")
            (root / "case_summary.json").write_text(json.dumps(facts), encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        assert role == "NCU arithmetic export"
        return SimpleNamespace(returncode=0, stdout=csv, stderr="")

    monkeypatch.setattr(ncu_launcher, "run_bounded", run_double)
    with pytest.raises(NCUPostprocessError, match="solver_zero_tolerance_unspecified"):
        ncu_launcher.profile_flop_validation("selected_linear_rows", dimensions={"batch": 32, "input_width": 64, "output_width": 32, "active_rows": 8, "bias": True}, repetitions=1, output_root=root)
    summary = root / "case_summary.json"
    result = json.loads(summary.read_text(encoding="utf-8"))
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed" and "solver_zero_tolerance_unspecified" in status["error"]
    assert result["observed_arithmetic_repeated"] == observed
    assert result["absolute_difference"] == observed
    assert result["case_pass_before_counter_qualification"] is passed
    assert result["pass"] is False
    assert result["counter_qualification"] == {"status": "unqualified", "reason": "solver_zero_tolerance_unspecified", "arithmetic_counters": list(counters), "weights": ncu_launcher.COUNTER_WEIGHTS}
    assert all(result[key] == value for key, value in facts.items() if key != "pass")
    assert (root / "profiler" / "ncu" / "raw_export.csv").read_bytes() == csv.encode()
    assert not (root / "profiler" / "ncu" / "provenance.json").exists()
    hashes = json.loads((root / "artifact_hashes.json").read_text(encoding="utf-8"))["artifacts"]
    entry = next(row for row in hashes if row["path"] == "case_summary.json")
    assert entry["sha256"] == hashlib.sha256(summary.read_bytes()).hexdigest()
