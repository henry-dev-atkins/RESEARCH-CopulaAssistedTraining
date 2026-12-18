"""Host-only checks for the final NCU audit result."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from validation import case_worker, ncu_launcher
from validation.ncu_postprocess import NCUCounterUnavailableError, NCUPostprocessError


DIMENSIONS = {"batch": 32, "input_width": 64, "output_width": 32, "active_rows": 8, "bias": True}


def _verify_inventory(root: Path, inventory: Path) -> None:
    """Check every advertised file against its actual bytes."""
    entries = json.loads(inventory.read_text(encoding="utf-8"))["artifacts"]
    for entry in entries:
        data = (root / entry["path"]).read_bytes()
        assert entry["byte_length"] == len(data)
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()


def _run_fixture(monkeypatch: pytest.MonkeyPatch, root: Path, *, passed: bool,
                 csv: str, mode: str = "normal", solver: bool = False) -> None:
    """Run the real launcher with file-owning capture and export doubles."""
    monkeypatch.setattr(ncu_launcher, "_resolve_ncu_executable", lambda: "host-ncu")
    monkeypatch.setattr(ncu_launcher, "_cuda_identity", lambda: {"name": "host-double"})

    def run_double(_command: list[str], *, role: str, **_kwargs: object) -> SimpleNamespace:
        if role == "NCU direct FLOP case":
            if mode == "capture":
                return SimpleNamespace(returncode=7, stdout="capture output", stderr="capture error")
            (root / "profiler/ncu/report.ncu-rep").write_bytes(b"report")
            (root / "case_inputs.json").write_text('{"case": "selected_linear_rows"}', encoding="utf-8")
            (root / "checksum.json").write_text('{"checksum": "retained"}', encoding="utf-8")
            (root / "case_summary.json").write_text(json.dumps({
                "calculated_flops_repeated": 0 if solver else 100,
                "tolerance_class": "solver" if solver else "custom",
                "pass": passed, "numerical_check_passed": passed,
                "numerical_details": {"retained": 3},
            }), encoding="utf-8")
            (root / "status.json").write_text(json.dumps({
                "state": "completed", "pass": passed, "device": "cuda", "elapsed_seconds": 1.25,
            }), encoding="utf-8")
            case_worker._write_hashes(root)
            return SimpleNamespace(returncode=0, stdout="capture output", stderr="capture error")
        assert role == "NCU arithmetic export"
        if mode == "export":
            return SimpleNamespace(returncode=9, stdout="partial export output", stderr="export failure detail")
        return SimpleNamespace(returncode=0, stdout=csv, stderr="export warning")

    monkeypatch.setattr(ncu_launcher, "run_bounded", run_double)
    ncu_launcher.profile_flop_validation("selected_linear_rows", dimensions=DIMENSIONS,
                                         repetitions=1, output_root=root)


def _wide(value: str = "100", missing: int | None = None) -> str:
    """Return one wide counter row with an optional missing field."""
    counters = ncu_launcher.ARITHMETIC_COUNTERS
    fields = [name for index, name in enumerate(counters) if index != missing]
    values = [value if index == 0 else "0" for index in range(len(counters)) if index != missing]
    return "Kernel Name," + ",".join(fields) + "\nkernel," + ",".join(values) + "\n"


@pytest.mark.parametrize("worker_pass", [True, False])
@pytest.mark.parametrize("counter_pass", [True, False])
def test_final_ncu_status_and_inventories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                          worker_pass: bool, counter_pass: bool) -> None:
    """Final pass and inventories describe the final qualified case."""
    root = tmp_path / "audit"
    counters = ["sm__sass_thread_inst_executed_op_fadd_pred_on.sum",
                "sm__sass_thread_inst_executed_op_ffma_pred_on.sum",
                "sm__sass_thread_inst_executed_op_fmul_pred_on.sum"]
    csv = "Kernel Name," + ",".join(counters) + "\nfirst,5,10,15\n"
    csv += "second,5,10,15\n" if counter_pass else "second,105,10,15\n"
    _run_fixture(monkeypatch, root, passed=worker_pass, csv=csv)
    summary = json.loads((root / "case_summary.json").read_text(encoding="utf-8"))
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    assert summary["pass"] is (worker_pass and counter_pass)
    assert summary["counter_qualification"]["status"] == ("passed" if counter_pass else "failed")
    assert summary["counter_qualification"]["arithmetic_counters"] == counters
    assert summary["counter_qualification"]["weights"] == dict(zip(counters, [1, 2, 1]))
    assert summary["observed_arithmetic_repeated"] == (80 if counter_pass else 180)
    assert summary["absolute_difference"] == (20 if counter_pass else 80)
    assert summary["relative_difference"] == (0.2 if counter_pass else 0.8)
    assert summary["observed_to_calculated_ratio"] == (0.8 if counter_pass else 1.8)
    assert summary["numerical_details"] == {"retained": 3}
    assert status == {"state": "completed", "pass": worker_pass and counter_pass,
                      "device": "cuda", "elapsed_seconds": 1.25}
    assert not (root / "case_input.json").exists()
    _verify_inventory(root, root / "artifact_hashes.json")
    _verify_inventory(root / "profiler/ncu", root / "profiler/ncu/artifact_hashes.json")
    names = [row["path"] for row in json.loads((root / "artifact_hashes.json").read_text())["artifacts"]]
    assert "case_summary.json" in names and "status.json" in names and "case_input.json" not in names


@pytest.mark.parametrize("header", ["Kernel Name", "Name", "Range Name"])
@pytest.mark.parametrize("identity", ["", "   ", "valid"])
@pytest.mark.parametrize("invalid_row", [0, 1])
def test_ncu_row_identity_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                      header: str, identity: str, invalid_row: int) -> None:
    """Every counter row requires its own usable operation identity."""
    root = tmp_path / "audit"
    names = ",".join(ncu_launcher.ARITHMETIC_COUNTERS)
    identities = ["first", "second"]
    identities[invalid_row] = identity
    csv = f"{header},{names}\n{identities[0]},5,10,15\n{identities[1]},5,10,15\n"
    if identity == "valid":
        _run_fixture(monkeypatch, root, passed=True, csv=csv)
        summary = json.loads((root / "case_summary.json").read_text(encoding="utf-8"))
        assert summary["observed_arithmetic_repeated"] == 80
        assert summary["counter_qualification"]["status"] == "passed"
        _verify_inventory(root / "profiler/ncu", root / "profiler/ncu/artifact_hashes.json")
    else:
        reason = f"counter_unavailable: operation identity is missing in row {invalid_row + 1}"
        with pytest.raises(NCUCounterUnavailableError, match=reason):
            _run_fixture(monkeypatch, root, passed=True, csv=csv)
        status = json.loads((root / "status.json").read_text(encoding="utf-8"))
        assert status["state"] == "failed" and status["pass"] is False
        assert reason in status["error"]
        summary = json.loads((root / "case_summary.json").read_text(encoding="utf-8"))
        assert summary == {"calculated_flops_repeated": 100, "tolerance_class": "custom",
                           "pass": True, "numerical_check_passed": True,
                           "numerical_details": {"retained": 3}}
    assert (root / "profiler/ncu/raw_export.csv").read_bytes() == csv.encode()
    _verify_inventory(root, root / "artifact_hashes.json")


@pytest.mark.parametrize("case", ["missing0", "missing1", "missing2", "long", "empty", "identity",
                                    "malformed", "solver", "capture", "export"])
def test_final_ncu_failure_and_unavailable_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     case: str) -> None:
    """Coverage failures remain distinct from process, number and tolerance errors."""
    root = tmp_path / "audit"
    csv = _wide()
    if case.startswith("missing"):
        csv = _wide(missing=int(case[-1]))
    elif case == "long":
        csv = "Kernel Name,Metric Name,Metric Value\nk,m,1\n"
    elif case == "empty":
        csv = _wide().splitlines()[0] + "\n"
    elif case == "identity":
        csv = _wide().replace("Kernel Name", "Unknown")
    elif case == "malformed":
        csv = _wide("bad")
    coverage = case.startswith("missing") or case in {"long", "empty", "identity"}
    expected = NCUCounterUnavailableError if coverage else NCUPostprocessError if case in {"malformed", "solver"} else ncu_launcher.NCUValidationError
    with pytest.raises(expected) as caught:
        _run_fixture(monkeypatch, root, passed=True, csv=csv,
                     mode=case if case in {"capture", "export"} else "normal", solver=case == "solver")
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed" and status["pass"] is False
    assert ("counter_unavailable" in str(caught.value)) is coverage
    assert ("counter_unavailable" in status["error"]) is coverage
    if case.startswith("missing"):
        assert ncu_launcher.ARITHMETIC_COUNTERS[int(case[-1])] in str(caught.value)
    if case not in {"capture", "export"}:
        assert (root / "profiler/ncu/raw_export.csv").read_bytes() == csv.encode()
        summary = json.loads((root / "case_summary.json").read_text(encoding="utf-8"))
        assert summary["numerical_details"] == {"retained": 3}
        assert summary["pass"] is (case != "solver")
    if case == "export":
        assert (root / "profiler/ncu/raw_export.csv").read_bytes() == b"partial export output"
        assert (root / "profiler/ncu/export_stderr.log").read_bytes() == b"export failure detail"
    if case == "capture":
        assert not (root / "case_summary.json").exists()
    _verify_inventory(root, root / "artifact_hashes.json")


@pytest.mark.parametrize("mode", ["capture", "export"])
def test_failure_publication_preserves_original_exception(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                        mode: str) -> None:
    """A failed status write cannot replace the original process failure."""
    def fail_publication(*_args: object, **_kwargs: object) -> None:
        raise OSError("injected status failure")

    monkeypatch.setattr(ncu_launcher, "_write_failed_status", fail_publication)
    with pytest.raises(ncu_launcher.NCUValidationError, match="exit code") as caught:
        _run_fixture(monkeypatch, tmp_path / "audit", passed=True, csv=_wide(), mode=mode)
    assert any("injected status failure" in note for note in caught.value.__notes__)


def test_cleanup_failure_publishes_failed_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    error = ncu_launcher.BoundedSubprocessCleanupError("cleanup failed")
    monkeypatch.setattr(ncu_launcher, "_resolve_ncu_executable", lambda: "host-ncu")
    monkeypatch.setattr(ncu_launcher, "_cuda_identity", lambda: {"name": "host-double"})
    monkeypatch.setattr(ncu_launcher, "run_bounded", lambda *_args, **_kwargs: (_ for _ in ()).throw(error))
    with pytest.raises(ncu_launcher.NCUValidationError, match="cleanup failed"):
        ncu_launcher.profile_flop_validation("selected_linear_rows", dimensions=DIMENSIONS,
                                             repetitions=1, output_root=tmp_path / "audit")
    status = json.loads((tmp_path / "audit" / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert status["pass"] is False
