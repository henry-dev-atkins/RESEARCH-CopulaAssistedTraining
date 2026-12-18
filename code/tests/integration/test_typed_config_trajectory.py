"""Public runner admission checks for temporary experiment inputs."""

from __future__ import annotations

from pathlib import Path

import pytest

from experiments import runner


def test_temporary_toml_is_rejected_before_parsing_or_worker(
                                                        tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch,
                                                        ) -> None:
    """Reject a temporary TOML before parsing, reservation or worker launch."""

    temporary_toml = tmp_path / "experiment.toml"
    temporary_toml.write_text("not valid TOML", encoding="utf-8")
    calls: list[str] = []
    monkeypatch.setattr(runner, "load_toml", lambda path: calls.append("parse"))
    monkeypatch.setattr(runner, "reserve_result_directory", lambda path: calls.append("reserve"))
    monkeypatch.setattr(runner, "launch_fresh_worker", lambda **kwargs: calls.append("worker"))

    with pytest.raises(runner.ConfigError, match="under configs/test-suite, configs/paper-suite or configs/diagnostics"):
        runner.run_experiment(temporary_toml, tmp_path / "results")
    assert calls == []
