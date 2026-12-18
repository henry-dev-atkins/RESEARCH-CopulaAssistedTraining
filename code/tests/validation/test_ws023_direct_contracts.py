from __future__ import annotations

import importlib
from pathlib import Path

import pytest


def test_qualify_help_has_direct_options() -> None:
    module = importlib.import_module("scripts.qualify_gpu")
    parser = module.build_parser()
    actions = {action.dest for action in parser._actions}
    assert {"nsys_source_config", "result_dir", "nsys_executable"} <= actions


def test_nsys_output_containment(tmp_path: Path) -> None:
    module = importlib.import_module("scripts.qualify_gpu")
    with pytest.raises(module.GPUEnvironmentError):
        module._validate_nsys_output_root("../outside", message="escape")


def test_nsys_cli_passes_repo_relative_output_root(monkeypatch: pytest.MonkeyPatch) -> None:
    module = importlib.import_module("scripts.qualify_gpu")
    captured: dict[str, object] = {}

    def fake_qualify(source: Path, ops: dict[str, object], executable: str) -> dict[str, object]:
        captured["output_root"] = ops["output_root"]
        return {"qualified": False}

    monkeypatch.setattr(module, "_qualify_nsys", fake_qualify)
    monkeypatch.setattr(module.shutil, "which", lambda _name: "nsys.exe")
    assert module.main([
        "--nsys-source-config", "configs/test-suite/linear_mnist/baseline_torch/experiment.toml",
        "--result-dir", "GPU_env/nsys/qualification_artifacts/test_cli",
        "--nsys-executable", "nsys",
    ]) == 0
    assert captured["output_root"] == "GPU_env/nsys/qualification_artifacts/test_cli"


def test_nsys_policy_matches_current_nsys_trace_names() -> None:
    module = importlib.import_module("scripts.qualify_gpu")
    ops = {
        "task": "nsys_qualify", "nsys_path": "nsys", "trace": ["cuda", "nvtx"],
        "sample": "none", "cuda_memory_usage": True, "capture_range": "none",
        "capture_range_end": "none", "nvtx_capture": "CAT_ROUTE_VALIDATION",
        "force_overwrite": True, "export_sqlite": True,
        "output_root": "GPU_env/nsys/qualification_artifacts",
    }
    module._validate_archived_task(ops)


def test_prep_private_continuation_requires_marker() -> None:
    module = importlib.import_module("scripts.prep_env")
    assert module.main(["--_continue"]) == 2
