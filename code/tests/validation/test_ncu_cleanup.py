"""NCU parent behaviour when subprocess cleanup is unverified."""

from pathlib import Path
from types import SimpleNamespace
import json

import pytest

from experiments.subprocess_control import BoundedSubprocessCleanupError
from validation import ncu_launcher


@pytest.mark.parametrize("failure_phase", ["capture", "export"])
def test_ncu_unknown_cleanup_publishes_terminal_failure(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure_phase: str,
        ) -> None:
    """Publish a factual terminal failure when subprocess cleanup is unknown."""

    root = tmp_path / "ncu"
    error = BoundedSubprocessCleanupError("cleanup is unknown")
    before: dict[str, bytes] = {}
    roles: list[str] = []
    monkeypatch.setattr(ncu_launcher, "_resolve_ncu_executable", lambda: "fake-ncu")
    monkeypatch.setattr(ncu_launcher, "_cuda_identity", lambda: {"name": "fake", "compute_capability": "0.0"})

    def run_fake(command: list[str], *, role: str, **kwargs: object) -> SimpleNamespace:
        """Simulate capture or export and retain the files at the failure boundary."""

        del command, kwargs
        roles.append(role)
        profiler = root / "profiler" / "ncu"
        if role == "NCU direct FLOP case":
            (root / "status.json").write_bytes(b"worker status before uncertainty\n")
            (profiler / "report.ncu-rep").write_bytes(b"worker report before uncertainty\n")
            if failure_phase == "export":
                return SimpleNamespace(returncode=0, stdout="capture stdout", stderr="capture stderr")
        else:
            assert role == "NCU arithmetic export"
            assert failure_phase == "export"
            (profiler / "raw_export.csv").write_bytes(b"partial export before uncertainty\n")
        before.update({path.relative_to(root).as_posix(): path.read_bytes()
                       for path in root.rglob("*") if path.is_file()})
        raise error

    monkeypatch.setattr(ncu_launcher, "run_bounded", run_fake)

    with pytest.raises(ncu_launcher.NCUValidationError) as caught:
        ncu_launcher.profile_flop_validation(
            "selected_linear_rows",
            dimensions={"batch": 32, "input_width": 64, "output_width": 32, "active_rows": 8, "bias": True},
            repetitions=1,
            output_root=root,
        )

    assert str(error) in str(caught.value)
    assert roles == (["NCU direct FLOP case"] if failure_phase == "capture"
                     else ["NCU direct FLOP case", "NCU arithmetic export"])
    after = {path.relative_to(root).as_posix(): path.read_bytes()
             for path in root.rglob("*") if path.is_file()}
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert status["pass"] is False
    assert "artifact_hashes.json" in after
