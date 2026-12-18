"""Host checks for unproven long-format NCU counter coverage."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from validation import ncu_launcher
from validation.ncu_postprocess import NCUPostprocessError, update_case_summary_from_ncu


@pytest.mark.parametrize("rows", [
    "a,first,3\nb,second,5\n",
    "a,first,3\na,first,4\na,second,5\n",
    "a,first,3\na,second,5\n",
    "",
    "a,first,invalid\na,second,5\n",
])
def test_long_coverage_is_unavailable(tmp_path: Path, rows: str) -> None:
    """Unproved long-format attribution cannot publish an observed total."""
    raw = tmp_path / "profiler" / "ncu" / "raw_export.csv"
    raw.parent.mkdir(parents=True)
    raw_bytes = ("Kernel Name,Metric Name,Metric Value\n" + rows).encode()
    raw.write_bytes(raw_bytes)
    summary = tmp_path / "case_summary.json"
    summary_bytes = json.dumps({"calculated_flops_repeated": 8, "tolerance_class": "custom",
                                "observed_arithmetic_repeated": None, "pass": True}).encode()
    summary.write_bytes(summary_bytes)
    with pytest.raises(NCUPostprocessError, match="counter_unavailable"):
        update_case_summary_from_ncu(tmp_path, arithmetic_counters=("first", "second"))
    assert raw.read_bytes() == raw_bytes
    assert summary.read_bytes() == summary_bytes


def test_launcher_preserves_unavailable_counter_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real launcher retains numerical facts and raw bytes on unavailable coverage."""
    root = tmp_path / "audit"
    counters = ncu_launcher.ARITHMETIC_COUNTERS
    raw = ("Kernel Name,Metric Name,Metric Value\n" +
           "".join(f"kernel,{name},1\n" for name in counters)).encode()
    facts = {"calculated_flops_repeated": 4, "tolerance_class": "custom",
             "observed_arithmetic_repeated": None, "pass": True,
             "numerical_check_passed": True, "checksum": "retained"}
    summary_bytes = json.dumps(facts).encode()
    monkeypatch.setattr(ncu_launcher, "_resolve_ncu_executable", lambda: "synthetic-ncu")
    monkeypatch.setattr(ncu_launcher, "_cuda_identity", lambda: {"name": "synthetic"})

    def run_double(_command: list[str], *, role: str, **_kwargs: object) -> SimpleNamespace:
        """Supply fixture-owned output without launching a process."""
        if role == "NCU direct FLOP case":
            (root / "profiler" / "ncu" / "report.ncu-rep").write_bytes(b"report")
            (root / "case_summary.json").write_bytes(summary_bytes)
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        assert role == "NCU arithmetic export"
        return SimpleNamespace(returncode=0, stdout=raw.decode(), stderr="")

    monkeypatch.setattr(ncu_launcher, "run_bounded", run_double)
    update_summary = ncu_launcher.update_case_summary_from_ncu

    def require_coverage_failure(*args: object, **kwargs: object) -> None:
        """Stop before success cleanup if the real parser accepts ambiguous coverage."""
        update_summary(*args, **kwargs)
        raise AssertionError("ambiguous long coverage was accepted")

    monkeypatch.setattr(ncu_launcher, "update_case_summary_from_ncu", require_coverage_failure)
    with pytest.raises(NCUPostprocessError, match="counter_unavailable"):
        ncu_launcher.profile_flop_validation(
            "selected_linear_rows", dimensions={"batch": 32, "input_width": 64, "output_width": 32,
                                                "active_rows": 8, "bias": True},
            repetitions=1, output_root=root)
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    assert status["state"] in {"failed", "unavailable"}
    assert "counter_unavailable" in json.dumps(status)
    assert (root / "case_summary.json").read_bytes() == summary_bytes
    assert (root / "profiler" / "ncu" / "raw_export.csv").read_bytes() == raw
    entries = json.loads((root / "artifact_hashes.json").read_text(encoding="utf-8"))["artifacts"]
    hashes = {entry["path"]: entry["sha256"] for entry in entries}
    assert hashes["case_summary.json"] == hashlib.sha256(summary_bytes).hexdigest()
    assert hashes["profiler/ncu/raw_export.csv"] == hashlib.sha256(raw).hexdigest()


def test_launcher_does_not_relabel_other_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A separate process failure remains distinct from counter coverage."""
    root = tmp_path / "audit"
    monkeypatch.setattr(ncu_launcher, "_resolve_ncu_executable", lambda: "synthetic-ncu")
    monkeypatch.setattr(ncu_launcher, "_cuda_identity", lambda: {"name": "synthetic"})
    monkeypatch.setattr(ncu_launcher, "run_bounded", lambda *_args, **_kwargs:
                        SimpleNamespace(returncode=9, stdout="", stderr="failure"))
    with pytest.raises(ncu_launcher.NCUValidationError, match="exit code 9"):
        ncu_launcher.profile_flop_validation(
            "selected_linear_rows", dimensions={"batch": 32, "input_width": 64, "output_width": 32,
                                                "active_rows": 8, "bias": True},
            repetitions=1, output_root=root)
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert "counter_unavailable" not in json.dumps(status)
