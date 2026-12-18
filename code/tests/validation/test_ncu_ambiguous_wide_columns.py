"""Reject wide exports whose arithmetic attribution is ambiguous."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from validation import ncu_launcher
from validation.ncu_postprocess import NCUCounterUnavailableError


COUNTERS = ncu_launcher.ARITHMETIC_COUNTERS
DIMENSIONS = {"batch": 32, "input_width": 64, "output_width": 32, "active_rows": 8, "bias": True}
SUMMARY = {"calculated_flops_repeated": 100, "tolerance_class": "custom", "pass": True,
           "numerical_check_passed": True, "numerical_details": {"retained": 3}}


def _launch(monkeypatch: pytest.MonkeyPatch, root: Path, csv: str) -> None:
    """Run the real launcher with capture and device boundaries replaced."""
    monkeypatch.setattr(ncu_launcher, "_resolve_ncu_executable", lambda: "host-ncu")
    monkeypatch.setattr(ncu_launcher, "_cuda_identity", lambda: {"name": "host-double"})

    def run_double(_command: list[str], *, role: str, **_kwargs: object) -> SimpleNamespace:
        """Supply a test-owned worker result and export without starting a process."""
        if role == "NCU direct FLOP case":
            (root / "profiler/ncu/report.ncu-rep").write_bytes(b"report")
            (root / "case_summary.json").write_text(json.dumps(SUMMARY), encoding="utf-8")
            (root / "status.json").write_text(json.dumps({"state": "completed", "pass": True}), encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="capture", stderr="")
        assert role == "NCU arithmetic export"
        return SimpleNamespace(returncode=0, stdout=csv, stderr="")

    monkeypatch.setattr(ncu_launcher, "run_bounded", run_double)
    ncu_launcher.profile_flop_validation("selected_linear_rows", dimensions=DIMENSIONS,
                                         repetitions=1, output_root=root)


@pytest.mark.parametrize("equal", [False, True])
@pytest.mark.parametrize("counter", range(3))
def test_duplicate_counter_is_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                          counter: int, equal: bool) -> None:
    """Repeated requested counter names are ambiguous even when values agree."""
    fields = list(COUNTERS)
    fields.insert(counter, COUNTERS[counter])
    values = ["60", "10", "20"]
    values.insert(counter, values[counter] if equal else "999")
    csv = "Kernel Name," + ",".join(fields) + "\nkernel," + ",".join(values) + "\n"
    _assert_unavailable(monkeypatch, tmp_path / "audit", csv)


@pytest.mark.parametrize("identity", ["Kernel Name", "Name", "Range Name"])
@pytest.mark.parametrize("equal", [False, True])
def test_duplicate_identity_is_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                           identity: str, equal: bool) -> None:
    """Repeated selected operation names cannot establish row identity."""
    first = "kernel" if equal else "other"
    csv = f"{identity},{identity}," + ",".join(COUNTERS) + f"\n{first},kernel,60,10,20\n"
    _assert_unavailable(monkeypatch, tmp_path / "audit", csv)


@pytest.mark.parametrize("extra", ["", "unknown"])
@pytest.mark.parametrize("later", [False, True])
def test_extra_unnamed_field_is_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                            extra: str, later: bool) -> None:
    """Reject an excess value on any row, including an empty excess value."""
    header = "Kernel Name," + ",".join(COUNTERS) + "\n"
    valid = "kernel,60,10,20\n"
    invalid = f"kernel,60,10,20,{extra}\n"
    _assert_unavailable(monkeypatch, tmp_path / "audit", header + (valid if later else "") + invalid)


def _assert_unavailable(monkeypatch: pytest.MonkeyPatch, root: Path, csv: str) -> None:
    """Check failure publication retains the raw export and numerical facts."""
    with pytest.raises(NCUCounterUnavailableError, match="counter_unavailable"):
        _launch(monkeypatch, root, csv)
    assert (root / "profiler/ncu/raw_export.csv").read_bytes() == csv.encode("utf-8")
    assert json.loads((root / "case_summary.json").read_text(encoding="utf-8")) == SUMMARY
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed" and status["pass"] is False
    assert "counter_unavailable" in status["error"]
    _assert_failure_inventory(root)


def _assert_failure_inventory(root: Path) -> None:
    """Check unique membership and byte evidence for the final failure root."""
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


@pytest.mark.parametrize("damage", ["none", "missing", "duplicate"])
def test_failure_inventory_checks_membership_and_uniqueness(tmp_path: Path, damage: str) -> None:
    """Accept a complete inventory and reject omitted or repeated entries."""
    names = ["status.json", "case_summary.json", "profiler/ncu/raw_export.csv"]
    rows = []
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        data = name.encode("utf-8")
        path.write_bytes(data)
        rows.append({"path": name, "byte_length": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    if damage == "missing":
        rows.pop(0)
    elif damage == "duplicate":
        rows.append(rows[0].copy())
    (tmp_path / "artifact_hashes.json").write_text(json.dumps({"artifacts": rows}), encoding="utf-8")
    if damage == "none":
        _assert_failure_inventory(tmp_path)
    else:
        with pytest.raises(AssertionError):
            _assert_failure_inventory(tmp_path)


def test_distinct_identity_and_named_metadata_are_valid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve selected identity precedence and weighted multi-row totals."""
    csv = "Kernel Name,Name,metadata," + ",".join(COUNTERS) + "\nkernel,,note,5,10,15\nother,,note,5,10,15\n"
    root = tmp_path / "audit"
    _launch(monkeypatch, root, csv)
    summary = json.loads((root / "case_summary.json").read_text(encoding="utf-8"))
    assert summary["observed_arithmetic_repeated"] == 80
    assert summary["counter_qualification"]["status"] == "passed"
    assert summary["numerical_details"] == SUMMARY["numerical_details"]
