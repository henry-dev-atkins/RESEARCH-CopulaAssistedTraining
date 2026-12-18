import subprocess

import pytest

from validation.ncu_launcher import NCUValidationError, _resolve_ncu_executable


def test_ncu_target_is_checked_exactly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("validation.ncu_launcher.shutil.which", lambda _: "ncu")
    monkeypatch.setattr(
        "validation.ncu_launcher.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, "Version 2026.4.1.01\n", ""),
    )
    with pytest.raises(NCUValidationError, match="does not match required"):
        _resolve_ncu_executable()
