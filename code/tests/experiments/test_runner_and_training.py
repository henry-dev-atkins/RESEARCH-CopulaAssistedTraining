"""Fresh-process execution and sole ten-section training transaction tests."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from experiments.training import CANONICAL_SECTION_IDS
from experiments.runner import _repo_relative_file, worker_argv
from experiments.training import _run_section, _run_step_transaction


def test_canonical_sections_are_exact() -> None:
    assert CANONICAL_SECTION_IDS == (
        "data_to_device",
        "select_active",
        "forward",
        "loss",
        "exact_values",
        "prepare_exact_values",
        "estimate_dormant",
        "optimizer_state",
        "apply_update",
        "observe_active",
    )


def test_training_step_contains_each_section_once_in_order() -> None:
    source = inspect.getsource(_run_step_transaction)
    positions = [source.index(f'"{section}"') for section in CANONICAL_SECTION_IDS]
    assert positions == sorted(positions)


def test_measurement_instrumentation_does_not_change_section_science() -> None:
    """Section timing records events around the same callback in every mode."""

    calls: list[str] = []

    class Recorder:
        def begin_section(self, section: str, step: int) -> None:
            calls.append(f"begin:{section}:{step}")

        def end_section(self, section: str, step: int, *, outcome: str) -> None:
            calls.append(f"end:{section}:{step}:{outcome}")

    recorder = Recorder()
    result = _run_section(recorder, "forward", 3, lambda: calls.append("science") or 7)

    assert result == 7
    assert calls == ["begin:forward:3", "science", "end:forward:3:completed"]


def test_public_run_training_step_is_not_exported() -> None:
    import experiments.training as training

    assert not hasattr(training, "run_training_step")


def test_private_worker_command_uses_fresh_module_process(tmp_path: Path) -> None:
    argv = worker_argv(
        resolved_toml_path=tmp_path / "resolved.toml",
        result_dir=tmp_path / "result",
        evidence_mode="canonical",
    )
    assert argv[1:4] == ["-m", "experiments.runner", "_worker"]
    assert "--resolved-toml" in argv
    assert "--result-dir" in argv


def test_runner_rejects_directory_discovery(repository_root: Path) -> None:
    with pytest.raises(Exception, match="file|TOML|directory"):
        _repo_relative_file(repository_root / "configs" / "test-suite")
