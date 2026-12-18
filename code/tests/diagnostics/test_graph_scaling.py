"""Direct graph-scaling diagnostic tests."""

from __future__ import annotations

import hashlib
import builtins
import inspect
import io
import json
import math
import socket
import subprocess
import tomllib
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cat.common import derive_seed
from experiments.outputs import _normal_path_text
from experiments.subprocess_control import BoundedSubprocessTimeout
from diagnostics import graph_scaling
from diagnostics.graph_scaling import (
    GraphScalingConfigError,
    load_graph_scaling_config,
    run_graph_scaling,
)


FIXTURE_ROOT = Path("tests/fixtures/config/current/graph_scaling")
DIAGNOSTIC_ROOT = Path("configs/diagnostics/graph_scaling")
GRAPH_TEST_SUITE_ROOT = DIAGNOSTIC_ROOT
SECTION6_FRACTIONS = {
    "1of16": 0.0625,
    "1of8": 0.125,
    "1of4": 0.25,
    "1of2": 0.5,
    "1": 1.0,
}


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_toml_scalar_rejects_nonfinite_float(value: float) -> None:
    """Resolved graph configuration cannot contain non-finite TOML numbers."""

    with pytest.raises(ValueError, match="must be finite"):
        graph_scaling._toml_scalar(value)


@pytest.fixture
def graph_host_forbidden_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forbid external work in selected graph host-only checks."""
    def forbidden(*args: object, **kwargs: object) -> None:
        """Reject a forbidden host-test boundary."""
        raise AssertionError("graph host test reached a forbidden boundary")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(torch.ops, "load_library", forbidden)
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(graph_scaling, "collect_source_identity", lambda **_kwargs: {
            "git_commit": "test-revision", "python_sources_sha256": "a" * 64})
    monkeypatch.setattr(graph_scaling, "_graph_gpu_identity", lambda: {})
    monkeypatch.setattr(graph_scaling, "_graph_gpu_environment_identity", lambda: {})


@pytest.fixture
def graph_host_prepared_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Supply a stable prepared identity for selected host-only result tests."""
    identity = {
            "binary_path": str(Path.cwd() / "temp" / "graph_host_fixture.pyd"),
            "binary_sha256": "1" * 64,
            "manifest_sha256": "2" * 64,
            "source_digest": "3" * 64,
            "toolchain_digest": "4" * 64,
            "build_identity_digest": "5" * 64,
            }
    monkeypatch.setattr(graph_scaling, "_graph_prepared_identity", lambda: dict(identity))


def _expected_section6_graph_scaling_paths() -> list[Path]:
    """Return the exact active Section 6 graph-scaling TOML inventory."""

    return sorted(
        [
            DIAGNOSTIC_ROOT / "full_backward.toml",
            DIAGNOSTIC_ROOT / "graph_closed.toml",
            DIAGNOSTIC_ROOT / "mask_after_backward.toml",
            *(
                DIAGNOSTIC_ROOT
                / "graph_closed_16expert"
                / algorithm
                / f"active_{fraction_id}"
                / f"seed{seed}.toml"
                for algorithm in ("graph_closed", "mask_after_backward")
                for fraction_id in SECTION6_FRACTIONS
                for seed in (0, 1, 2)
            ),
        ]
    )


def test_graph_closed_16expert_is_a_separate_run_graph_scaling_diagnostic() -> None:
    """The graph diagnostic has its own runner and does not enter ordinary CAT training."""

    source = inspect.getsource(run_graph_scaling)
    assert "graph_scaling" in source
    assert "CATStep" not in source
    assert "estimator" not in source.lower()
    assert "_run_graph_scaling_worker" in inspect.getsource(graph_scaling)


GRAPH_STATUS_KEYS = {
    "format",
    "state",
    "completed_global_step",
    "failure_stage",
    "failed_section",
    "exception_type",
    "exception_message",
}


def _graph_scaling_test_repo(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> tuple[Path, Path, Path]:
    repository = tmp_path / "repo"
    config_rel = Path("configs/g.toml")
    config_path = repository / config_rel
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        (Path.cwd() / FIXTURE_ROOT / "graph_closed.toml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    notebook = repository / "notebooks" / "g.ipynb"
    notebook.parent.mkdir(parents=True)
    notebook.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(graph_scaling, "REPO_ROOT", repository)
    monkeypatch.setattr(graph_scaling, "collect_source_identity", lambda **kwargs: {
        "git_commit": "fixture", "git_dirty_state_digest": "a" * 64,
        "python_sources_sha256": "b" * 64, "native_sources_sha256": None,
    })
    return repository, config_rel, Path("outputs/notebooks/g")


@pytest.mark.parametrize("corruption", ["extra", "failure_field", "missing", "format", "state",
                                         "stage", "section", "message", "boundary", "utf8", "json",
                                         "object", "read", "committed_missing", "committed_corrupt", "running",
                                         "failed", "initial", "replacement", "disappeared"])
def test_failure_status_trust_parent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                     corruption: str) -> None:
    """The public parent retains invalid status bytes and the original failure."""
    repository, config, output = _graph_scaling_test_repo(monkeypatch, tmp_path)
    original = RuntimeError("original parent failure")
    recorded = {}
    atomic = graph_scaling.write_json_atomic
    read_text = Path.read_text

    def read_status(path: Path, *args: object, **kwargs: object) -> str:
        """Inject an unreadable status after the worker fails."""
        if corruption == "read" and Path(_normal_path_text(str(path))) == recorded.get("status_path"):
            raise OSError("status read failed")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_status)

    if corruption in {"running", "failed", "initial", "replacement", "disappeared"}:
        def fail_atomic(path: Path, value: dict[str, object]) -> None:
            """Inject failure at initial or final status replacement."""
            if (corruption == "initial" and value["state"] == "running") or (
                    corruption == "replacement" and value["state"] == "failed"):
                raise original if corruption == "initial" else OSError("replacement failed")
            atomic(path, value)

        def fail_valid_launch(**kwargs: object) -> None:
            """Leave a valid or missing status before failing."""
            status_path = kwargs["result_dir"] / "status.json"
            if corruption == "failed":
                status = json.loads(status_path.read_text(encoding="utf-8"))
                status.update(state="failed", failure_stage="training", exception_type="ValueError",
                              exception_message="worker failure")
                recorded["bytes"] = json.dumps(status).encode()
                status_path.write_bytes(recorded["bytes"])
            elif corruption == "disappeared":
                status_path.unlink()
            raise original

        monkeypatch.setattr(graph_scaling, "write_json_atomic", fail_atomic)
        monkeypatch.setattr(graph_scaling, "_launch_graph_scaling_worker", fail_valid_launch)
        with pytest.raises(RuntimeError) as error:
            run_graph_scaling(config, output)
        assert error.value is original
        result = next((repository / output).iterdir())
        status_path = result / "status.json"
        if corruption == "disappeared":
            assert not status_path.exists()
            assert "disappeared" in " ".join(error.value.__notes__)
        elif corruption == "failed":
            assert status_path.read_bytes() == recorded["bytes"]
        elif corruption == "replacement":
            assert json.loads(status_path.read_bytes())["state"] == "running"
            assert "replacement failed" in " ".join(error.value.__notes__)
        else:
            assert json.loads(status_path.read_bytes())["state"] == "failed"
        return

    def fail_launch(**kwargs: object) -> None:
        status_path = kwargs["result_dir"] / "status.json"
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if corruption == "extra":
            status["extra"] = 1
        elif corruption == "failure_field":
            status.update(state="failed", failure_stage="training", exception_type=[])
        elif corruption == "missing":
            del status["format"]
        elif corruption == "format":
            status["format"] = "bad"
        elif corruption == "state":
            status["state"] = []
        elif corruption in {"stage", "section", "message"}:
            status.update(state="failed", failure_stage="training")
            status[{"stage": "failure_stage", "section": "failed_section", "message": "exception_message"}[corruption]] = []
        elif corruption == "boundary":
            status["completed_global_step"] = True
        elif corruption.startswith("committed_"):
            status["completed_global_step"] = 0
        recorded["bytes"] = {"utf8": b"\xff", "json": b"{", "object": b"[]"}.get(corruption, json.dumps(status).encode())
        status_path.write_bytes(recorded["bytes"])
        recorded["status_path"] = status_path
        if corruption != "committed_missing":
            (status_path.parent / "steps.jsonl").write_bytes(b'{"step":0')
        raise original

    monkeypatch.setattr(graph_scaling, "_launch_graph_scaling_worker", fail_launch)
    with pytest.raises(RuntimeError) as error:
        run_graph_scaling(config, output)
    assert error.value is original
    assert error.value.__notes__
    result = next((repository / output).iterdir())
    assert (result / "status.json").read_bytes() == recorded["bytes"]
    if corruption == "committed_missing":
        assert not (result / "steps.jsonl").exists()
    else:
        assert (result / "steps.jsonl").read_bytes() == b'{"step":0'


@pytest.mark.parametrize("corruption", ["read", "utf8", "json", "structure"])
def test_parent_preserves_original_failure_when_status_cannot_be_inspected(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, corruption: str,
        ) -> None:
    """Untrusted status stays intact and inspection errors accompany the original failure."""
    repository, config, output = _graph_scaling_test_repo(monkeypatch, tmp_path)
    original = RuntimeError("worker failed")
    contents = {"utf8": b"\xff", "json": b"{", "structure": b'{}'}
    status_path = None
    read_text = Path.read_text

    def fail_launch(**kwargs: object) -> None:
        nonlocal status_path
        status_path = kwargs["result_dir"] / "status.json"
        if corruption != "read":
            status_path.write_bytes(contents[corruption])
        raise original

    def fail_read(path: Path, *args: object, **kwargs: object) -> str:
        if corruption == "read" and Path(_normal_path_text(str(path))) == status_path:
            raise OSError("status read failed")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(graph_scaling, "_launch_graph_scaling_worker", fail_launch)
    monkeypatch.setattr(Path, "read_text", fail_read)
    with pytest.raises(RuntimeError, match="worker failed") as error:
        run_graph_scaling(config, output)
    assert error.value is original
    assert "status" in " ".join(error.value.__notes__).lower()
    assert status_path is not None
    if corruption != "read":
        assert status_path.read_bytes() == contents[corruption]
    else:
        assert json.loads(status_path.read_bytes())["state"] == "running"


def test_parent_records_failed_status_finalisation_error(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        ) -> None:
    """A failed status write remains diagnostic evidence on the worker failure."""
    _repository, config, output = _graph_scaling_test_repo(monkeypatch, tmp_path)
    original = RuntimeError("worker failed")
    atomic_write = graph_scaling.write_json_atomic

    def fail_launch(**_kwargs: object) -> None:
        raise original

    def fail_finalisation(path: Path, value: dict[str, object]) -> None:
        if value["state"] == "failed":
            raise OSError("finalisation failed")
        atomic_write(path, value)

    monkeypatch.setattr(graph_scaling, "_launch_graph_scaling_worker", fail_launch)
    monkeypatch.setattr(graph_scaling, "write_json_atomic", fail_finalisation)
    with pytest.raises(RuntimeError) as error:
        run_graph_scaling(config, output)
    assert error.value is original
    assert "finalisation failed" in " ".join(error.value.__notes__)


def _fake_worker_inputs(command: list[str]) -> tuple[Path, str, str]:
    identity_path = next((graph_scaling.REPO_ROOT / "temp" / "runner_identity").glob("graph__*.json"))
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    return Path(command[-1]), identity["source_config"], identity["resolved_sha256"]


def _write_fake_graph_worker_result(
    result_dir: Path,
    source_config: str,
    expected_sha256: str,
    algorithm: str = "graph_closed",
    section_gpu_ms: dict[str, object] | None = None,
) -> None:
    config = graph_scaling.load_graph_scaling_config(result_dir / "resolved.toml")
    selected_count = max(1, math.ceil(config.active_fraction * 16))
    selected = graph_scaling._selected_experts(config.seed, 0, selected_count)
    sections = {
        "forward": 0.4,
        "loss": 0.1,
        "backward": 0.8,
        "apply_update": 0.7,
    }
    if section_gpu_ms is not None:
        sections = section_gpu_ms
    executed = selected_count if algorithm == "graph_closed" else 16
    updated = 16 if algorithm == "full_backward" else selected_count
    ledger = graph_scaling._graph_flop_ledger(batch_size=config.batch_size, executed_experts=executed, updated_experts=updated)
    (result_dir / "steps.jsonl").write_text(
        json.dumps(
            {
                "step": 0,
                "algorithm": algorithm,
                "selected_experts": list(selected),
                "selected_expert_count": selected_count,
                "loss": 1.0,
                "cuda_complete_step_ms": 2.0,
                "calculated_flops": ledger.step_flops,
                "step_flops": ledger.step_flops,
                "operation_flops": dict(ledger.operation_flops),
                "section_flops": dict(ledger.section_flops),
                "section_gpu_ms": sections,
                "measurement_facts": {"gpu_time": {"cuda_complete_step_ms": 2.0,
                                      **{f"section_gpu_ms.{name}": value for name, value in sections.items()}},
                                      "flops": None},
                "before_mask_digest": "e" * 64,
                "parameter_digest": "d" * 64,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (result_dir / "summary.json").write_text(
        json.dumps(
            {
                "format_version": "cat_graph_scaling_summary_v1",
                "summary_scope": "complete",
                "completed_steps": 1,
                "algorithm": algorithm,
                "steps": 1,
                "batch_size": config.batch_size,
                "active_fraction": config.active_fraction,
                "selected_expert_count": selected_count,
                "expert_count": 16,
                "wall_time_seconds": 1.0,
                "cuda_complete_step_ms_total": 2.0,
                "cuda_complete_step_ms_mean": 2.0,
                "calculated_flops": ledger.step_flops,
                "input_digest": "a" * 64,
                "target_digest": "b" * 64,
                "active_schedule_digest": hashlib.sha256(json.dumps(selected).encode("utf-8")).hexdigest(),
                "final_parameter_digest": "d" * 64,
                "checks": {name: {"state": "not_applicable" if name in {"quality", "memory", "resources"} else "ok", "errors": []}
                           for name in ("quality", "wall_time", "gpu_time", "memory", "resources")}
                          | {"flops": {"state": "ok", "errors": []}},
                "execution_checks": {
                    "format_version": "cat_graph_scaling_checks_v1", "cuda_required": True,
                    "cuda_available": True, "device": "cuda", "uses_ordinary_training": False,
                    "uses_cat_estimator_state": False,
                    "mask_after_backward_is_negative_control": algorithm == "mask_after_backward",
                    "flops_follow_selected_experts": algorithm == "graph_closed",
                    "dense_forward_backward_flops": algorithm in {"full_backward", "mask_after_backward"},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (result_dir / "status.json").write_text(
        json.dumps(
            {
                "format": "cat_status",
                "state": "completed",
                "completed_global_step": 0,
                "failure_stage": None,
                "failed_section": None,
                "exception_type": None,
                "exception_message": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    config = graph_scaling.load_graph_scaling_config(result_dir / "resolved.toml")
    (result_dir / "graph_identity.json").write_text(
        json.dumps(
            graph_scaling._graph_identity(
                config=config,
                result_dir=result_dir,
                source_config=source_config,
            ),
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    graph_scaling._write_artifact_hashes(result_dir)


_SUMMARY_EXECUTION_DAMAGE = (
    "valid", "summary_format", "execution_format", "cuda_required", "cuda_required_type",
    "cuda_available_type", "device", "ordinary", "estimator", "negative_control",
    "selected_flops", "dense_flops", "quality", "memory", "resources",
)


def _damage_graph_execution_summary(summary: dict[str, object], damage: str) -> None:
    """Mutate one execution or applicability fact in a test-owned summary."""
    execution = summary["execution_checks"]
    checks = summary["checks"]
    if damage == "summary_format":
        summary["format_version"] = "wrong"
    elif damage == "execution_format":
        execution["format_version"] = "wrong"
    elif damage == "cuda_required":
        execution["cuda_required"] = False
    elif damage == "cuda_required_type":
        execution["cuda_required"] = 1
    elif damage == "cuda_available_type":
        execution["cuda_available"] = 0
    elif damage == "device":
        execution["device"] = "cpu"
    elif damage in {"ordinary", "estimator"}:
        execution[{"ordinary": "uses_ordinary_training", "estimator": "uses_cat_estimator_state"}[damage]] = True
    elif damage in {"negative_control", "selected_flops", "dense_flops"}:
        field = {"negative_control": "mask_after_backward_is_negative_control",
                 "selected_flops": "flops_follow_selected_experts",
                 "dense_flops": "dense_forward_backward_flops"}[damage]
        execution[field] = not execution[field]
    elif damage in {"quality", "memory", "resources"}:
        checks[damage] = {"state": "ok", "errors": []}


@pytest.mark.parametrize("algorithm", ["full_backward", "mask_after_backward", "graph_closed"])
@pytest.mark.parametrize("damage", _SUMMARY_EXECUTION_DAMAGE)
@pytest.mark.usefixtures("graph_host_forbidden_boundaries", "graph_host_prepared_identity")
def test_graph_completed_summary_execution_contract(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                    algorithm: str, damage: str) -> None:
    """Completed verification rejects false execution facts despite a valid inventory."""
    repository, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    config_file = repository / config_path
    document = tomllib.loads(config_file.read_text(encoding="utf-8"))
    document["graph_scaling"]["algorithm"] = algorithm
    config_file.write_text(_dump_fixture(document), encoding="utf-8")
    def fake_run(command: list[str], **_kwargs: object) -> object:
        identity_path = next((graph_scaling.REPO_ROOT / "temp" / "runner_identity").glob("graph__*.json"))
        identity = json.loads(identity_path.read_text(encoding="utf-8"))
        _write_fake_graph_worker_result(Path(command[-1]), identity["source_config"], identity["resolved_sha256"], algorithm=algorithm)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    result = run_graph_scaling(config_path, output_root)
    path = result / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    _damage_graph_execution_summary(summary, damage)
    path.write_text(json.dumps(summary), encoding="utf-8")
    graph_scaling._write_artifact_hashes(result)
    before = path.read_bytes()
    verify = lambda: graph_scaling._verify_graph_scaling_worker_result(
        result_dir=result, expected_resolved_sha256=graph_scaling._sha256_file(result / "resolved.toml"))
    if damage == "valid":
        verify()
    else:
        with pytest.raises(graph_scaling.ExistingResultError, match="summary|execution|quality|memory|resources"):
            verify()
    assert path.read_bytes() == before


@pytest.mark.parametrize("algorithm", ["full_backward", "mask_after_backward", "graph_closed"])
@pytest.mark.parametrize("scope", ["empty_prefix", "prefix", "complete"])
@pytest.mark.parametrize("damage", _SUMMARY_EXECUTION_DAMAGE)
@pytest.mark.parametrize("available", [False, True])
@pytest.mark.usefixtures("graph_host_prepared_identity")
def test_graph_failure_summary_execution_contract(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                  algorithm: str, scope: str, damage: str,
                                                  available: bool) -> None:
    """Failure inspection checks execution facts and preserves saved bytes."""
    repository, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    config_file = repository / config_path
    document = tomllib.loads(config_file.read_text(encoding="utf-8"))
    document["graph_scaling"]["algorithm"] = algorithm
    config_file.write_text(_dump_fixture(document), encoding="utf-8")
    def fake_run(command: list[str], **_kwargs: object) -> object:
        _write_fake_graph_worker_result(_fake_worker_inputs(command)[0], _fake_worker_inputs(command)[1], _fake_worker_inputs(command)[2], algorithm=algorithm)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    result = run_graph_scaling(config_path, output_root)
    config = graph_scaling.load_graph_scaling_config(result / "resolved.toml")
    status_path = result / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status.update(state="failed", failure_stage="output", exception_type="RuntimeError", exception_message="failure")
    if scope == "empty_prefix":
        status["completed_global_step"] = -1
        (result / "steps.jsonl").write_text("", encoding="utf-8")
    status_path.write_text(json.dumps(status), encoding="utf-8")
    status_bytes = status_path.read_bytes()
    path = result / "summary.json"
    if scope == "complete":
        summary = json.loads(path.read_text(encoding="utf-8"))
    else:
        failure = RuntimeError("failure")
        failure.graph_failure_stage = "output"
        failure.graph_elapsed_seconds = 1.0
        monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
        summary = graph_scaling._graph_prefix_summary(config, result, failure)
        assert summary["execution_checks"]["cuda_available"] is available
    _damage_graph_execution_summary(summary, damage)
    path.write_text(json.dumps(summary), encoding="utf-8")
    before = path.read_bytes()
    if damage == "valid":
        graph_scaling._verify_graph_failure_summary(result_dir=result, config=config)
    else:
        with pytest.raises(graph_scaling.ExistingResultError, match="summary|execution|quality|memory|resources"):
            graph_scaling._verify_graph_failure_summary(result_dir=result, config=config)
    assert path.read_bytes() == before
    assert status_path.read_bytes() == status_bytes


@pytest.mark.parametrize("algorithm", ("full_backward", "mask_after_backward", "graph_closed"))
@pytest.mark.usefixtures("graph_host_forbidden_boundaries")
def test_closed_graph_scaling_fixtures_parse(algorithm: str) -> None:
    """Closed graph-scaling TOMLs parse through the diagnostic parser."""

    config = load_graph_scaling_config(FIXTURE_ROOT / f"{algorithm}.toml")

    assert config.algorithm == algorithm
    assert config.device == "cuda"
    assert config.steps == 1


def test_graph_scaling_owns_three_algorithms_without_cat_construction() -> None:
    """Graph scaling keeps its three execution modes outside the CAT engine."""

    source = inspect.getsource(graph_scaling)
    assert {"full_backward", "mask_after_backward", "graph_closed"} <= set(source.split('"')) | set(source.split("'"))
    assert "build_cat_step" not in source
    assert "EstimatorOptions" not in source


def test_graph_scaling_does_not_own_temporal_fill() -> None:
    """Graph scaling remains separate from the temporal-fill estimator route."""

    graph_source = inspect.getsource(graph_scaling)
    temporal_source = inspect.getsource(__import__("cat.estimators.temporal_fill", fromlist=["TemporalFillEstimator"]))
    assert "temporal_fill" not in graph_source
    assert "graph_scaling" not in temporal_source


def test_graph_scaling_reports_observations_without_empirical_ranking_gate() -> None:
    """The diagnostic records measured observations and has no method-ranking gate."""

    source = inspect.getsource(graph_scaling)
    assert '"section_gpu_ms"' in source
    assert '"operation_flops"' in source
    assert "expected_ranking" not in source
    assert "method_ranking" not in source
    assert "winner" not in source.lower()


def test_graph_scaling_requires_explicit_altered_graph_diagnostic_shape() -> None:
    """Graph experiments remain explicit diagnostics rather than ordinary dense claims."""

    source = inspect.getsource(graph_scaling.validate_graph_scaling_config)
    assert 'diagnostic["kind"] != "graph_scaling"' in source
    assert '"graph_scaling"' in source
    assert "CAT" not in source


@pytest.mark.parametrize(
    ("algorithm", "fraction_id", "active_fraction", "seed"),
    tuple(
        (algorithm, fraction_id, active_fraction, seed)
        for algorithm in ("mask_after_backward", "graph_closed")
        for fraction_id, active_fraction in SECTION6_FRACTIONS.items()
        for seed in (0, 1, 2)
    ),
)
def test_section6_graph_scaling_inventory_configs_parse(
    algorithm: str,
    fraction_id: str,
    active_fraction: float,
    seed: int,
) -> None:
    """The Section 6 graph-scaling inventory is literal and parseable."""

    path = (
        DIAGNOSTIC_ROOT
        / "graph_closed_16expert"
        / algorithm
        / f"active_{fraction_id}"
        / f"seed{seed}.toml"
    )
    config = load_graph_scaling_config(path)

    assert config.algorithm == algorithm
    expected_name = f"graph_closed_16expert_{algorithm}_active_{fraction_id}_seed{seed}"
    if algorithm == "mask_after_backward" and fraction_id == "1of4" and seed == 0:
        expected_name = "graph_closed_16expert_mask_after_backward"
    assert config.name == expected_name
    assert config.seed == seed
    assert config.device == "cuda"
    assert config.steps == 2048
    assert config.batch_size == 256
    assert config.active_fraction == active_fraction


@pytest.mark.parametrize("filename,seed", [("full_backward.toml", 0)])
def test_section6_graph_scaling_full_backward_reference_parses(filename: str, seed: int) -> None:
    """The one reference condition parses with the fixed full-backward protocol."""

    config = load_graph_scaling_config(DIAGNOSTIC_ROOT / filename)

    assert config.algorithm == "full_backward"
    assert config.active_fraction == 1.0
    assert config.seed == seed
    assert config.device == "cuda"
    assert config.batch_size == 256
    assert config.steps == 2048


@pytest.mark.parametrize(
    ("algorithm", "expected_name", "active_fraction"),
    (
        ("full_backward", "diagnostics_graph_scaling_full_backward", 1.0),
        ("graph_closed", "diagnostics_graph_scaling_graph_closed", 0.125),
        (
            "mask_after_backward",
            "graph_scaling_mask_after_backward_ar0p25",
            0.25,
        ),
    ),
)
def test_section6_graph_scaling_top_level_diagnostics_parse(
    algorithm: str,
    expected_name: str,
    active_fraction: float,
) -> None:
    """The active top-level Section 6 diagnostic TOMLs parse directly."""

    config = load_graph_scaling_config(DIAGNOSTIC_ROOT / f"{algorithm}.toml")

    assert config.algorithm == algorithm
    assert config.name == expected_name
    assert config.seed == 0
    assert config.device == "cuda"
    assert config.steps == 2048
    assert config.batch_size == 256
    assert config.active_fraction == active_fraction


def test_section6_graph_scaling_inventory_has_exact_35_configs() -> None:
    """Only the required Section 6 graph-scaling inventory is present."""

    paths = sorted(DIAGNOSTIC_ROOT.rglob("*.toml"))

    assert paths == _expected_section6_graph_scaling_paths()
    assert len(paths) == 33
    assert DIAGNOSTIC_ROOT / "full_backward.toml" in paths
    assert DIAGNOSTIC_ROOT / "graph_closed.toml" in paths
    assert DIAGNOSTIC_ROOT / "mask_after_backward.toml" in paths
    assert not (DIAGNOSTIC_ROOT / "graph_closed_16expert" / "full_backward").exists()
    assert {path.name for path in paths if path.parent.name.startswith("active_")} == {
        f"seed{seed}.toml" for seed in (0, 1, 2)
    }


@pytest.mark.parametrize("algorithm", ("full_backward", "mask_after_backward", "graph_closed"))
def test_section1310_graph_test_suite_configs_parse(algorithm: str) -> None:
    """The Section 13.10 graph test-suite TOMLs are direct diagnostics."""

    config = load_graph_scaling_config(GRAPH_TEST_SUITE_ROOT / f"{algorithm}.toml")

    assert config.algorithm == algorithm
    assert config.seed == 0
    assert config.steps == 2048
    assert config.batch_size == 256
    if algorithm == "full_backward":
        assert config.active_fraction == 1.0
    elif algorithm == "mask_after_backward":
        assert config.active_fraction == 0.25
    else:
        assert config.active_fraction == 0.125


def test_active_graph_protocol_rejects_short_step_count() -> None:
    """Active committed graph configs require the closed 2,048-step protocol."""

    document = tomllib.loads((FIXTURE_ROOT / "graph_closed.toml").read_text(encoding="utf-8"))
    document["graph_scaling"]["steps"] = 1

    with pytest.raises(GraphScalingConfigError, match="steps = 2048"):
        graph_scaling.validate_graph_scaling_config(
            document,
            source_config=Path("configs/diagnostics/graph_scaling/bad.toml"),
        )


def test_active_graph_protocol_rejects_short_batch_size() -> None:
    """Active committed graph configs require the closed batch size."""

    document = tomllib.loads((FIXTURE_ROOT / "graph_closed.toml").read_text(encoding="utf-8"))
    document["graph_scaling"]["steps"] = 2048
    document["graph_scaling"]["batch_size"] = 2

    with pytest.raises(GraphScalingConfigError, match="batch_size = 256"):
        graph_scaling.validate_graph_scaling_config(
            document,
            source_config=Path("configs/diagnostics/graph_scaling/bad.toml"),
        )


@pytest.mark.parametrize(
    "root_key",
    ("CAT", "data", "model", "training", "optimizer", "control", "validation"),
)
def test_graph_scaling_config_rejects_ordinary_tables(
    root_key: str,
    tmp_path: Path,
) -> None:
    """Ordinary training and validation tables are invalid in this diagnostic."""

    document = tomllib.loads((FIXTURE_ROOT / "graph_closed.toml").read_text(encoding="utf-8"))
    document[root_key] = {}
    path = tmp_path / f"bad_{root_key}.toml"
    path.write_text(_dump_fixture(document), encoding="utf-8")

    with pytest.raises(GraphScalingConfigError, match="unknown key"):
        load_graph_scaling_config(path)


@pytest.mark.parametrize("algorithm", ["full_backward", "mask_after_backward", "graph_closed"])
@pytest.mark.parametrize("fraction", [0.01, 0.3, 0.9375])
def test_graph_scaling_config_rejects_undeclared_fractions(algorithm: str, fraction: float) -> None:
    """Only the five declared active fractions are valid for graph diagnostics."""

    document = tomllib.loads((FIXTURE_ROOT / "graph_closed.toml").read_text(encoding="utf-8"))
    document["graph_scaling"]["algorithm"] = algorithm
    document["graph_scaling"]["active_fraction"] = fraction

    with pytest.raises(GraphScalingConfigError, match="active_fraction"):
        graph_scaling.validate_graph_scaling_config(document, source_config=FIXTURE_ROOT / "graph_closed.toml")


def test_graph_scaling_config_rejects_profiler_keys(tmp_path: Path) -> None:
    """Profiler config is not part of the graph-scaling schema."""

    document = tomllib.loads((FIXTURE_ROOT / "graph_closed.toml").read_text(encoding="utf-8"))
    document["profiler"] = {"tool": "external"}
    path = tmp_path / "bad_profiler.toml"
    path.write_text(_dump_fixture(document), encoding="utf-8")

    with pytest.raises(GraphScalingConfigError, match="unknown key"):
        load_graph_scaling_config(path)


def test_graph_scaling_config_rejects_schema_version(tmp_path: Path) -> None:
    """The removed schema-version root key is invalid for graph scaling."""

    document = tomllib.loads((FIXTURE_ROOT / "graph_closed.toml").read_text(encoding="utf-8"))
    document["schema_version"] = "1.1"
    path = tmp_path / "bad_schema_version.toml"
    path.write_text(_dump_fixture(document), encoding="utf-8")

    with pytest.raises(GraphScalingConfigError, match="unknown key"):
        load_graph_scaling_config(path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("active_fraction", 0.0, r"\(0, 1\]"),
        ("active_fraction", 1.1, r"\(0, 1\]"),
        ("steps", 0, "positive"),
        ("batch_size", 0, "positive"),
    ),
)
def test_graph_scaling_config_rejects_invalid_scalars(
    field: str,
    value: object,
    message: str,
    tmp_path: Path,
) -> None:
    """Scalar graph-scaling fields are closed and bounded."""

    document = tomllib.loads((FIXTURE_ROOT / "graph_closed.toml").read_text(encoding="utf-8"))
    document["graph_scaling"][field] = value
    path = tmp_path / f"bad_{field}.toml"
    path.write_text(_dump_fixture(document), encoding="utf-8")

    with pytest.raises(GraphScalingConfigError, match=message):
        load_graph_scaling_config(path)


def test_graph_known_flops_follow_executed_expert_count() -> None:
    """Known expert operations scale with the actual executed graph."""
    dense = graph_scaling._graph_flop_ledger(batch_size=2, executed_experts=16, updated_experts=2)
    selected = graph_scaling._graph_flop_ledger(batch_size=2, executed_experts=2, updated_experts=2)
    assert dense.operation_flops["expert_mean_backward"] == 8 * selected.operation_flops["expert_mean_backward"]
    assert dense.operation_flops["mse_backward"] == selected.operation_flops["mse_backward"]
    assert dense.section_flops["forward"] is not None and dense.section_flops["backward"] is not None


def test_graph_execution_modes_keep_distinct_update_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    """The negative control masks dense work while graph-closed uses its own body."""

    calls: list[tuple[str, tuple[int, ...]]] = []

    def fake_dense(*_args: object, update_experts: tuple[int, ...], selected_experts: tuple[int, ...]) -> str:
        calls.append(("dense", update_experts))
        assert selected_experts == (1, 3)
        return "dense"

    def fake_selected(*_args: object) -> str:
        selected_experts = _args[-1]
        assert selected_experts == (1, 3)
        calls.append(("selected", selected_experts))
        return "selected"

    monkeypatch.setattr(graph_scaling, "_dense_step", fake_dense)
    monkeypatch.setattr(graph_scaling, "_selected_step", fake_selected)

    assert graph_scaling.mask_after_backward_step(object(), None, None, (3, 1)) == "dense"
    assert graph_scaling.graph_closed_step(object(), None, None, (3, 1)) == "selected"
    assert calls == [("dense", (1, 3)), ("selected", (1, 3))]


def test_mask_after_backward_exception_is_an_explicit_diagnostic_route() -> None:
    """The dense negative control and graph-closed route are named execution definitions."""

    mask_source = inspect.getsource(graph_scaling.mask_after_backward_step)
    closed_source = inspect.getsource(graph_scaling.graph_closed_step)

    assert "return _dense_step" in mask_source
    assert "return _selected_step" in closed_source
    assert "fallback" not in mask_source.lower()
    assert "fallback" not in closed_source.lower()


def test_graph_closed_tensor_diagnostic_does_not_inherit_masked_backward() -> None:
    """The tensor diagnostic keeps its selected execution body separate from the masked route."""

    source = inspect.getsource(graph_scaling.graph_closed_step)

    assert "_selected_step" in source
    assert "mask_after_backward_step" not in source
    assert "_dense_step" not in source


@pytest.mark.usefixtures("graph_host_forbidden_boundaries")
def test_graph_scaling_flop_ledger_reconciles_with_independent_expected_values() -> None:
    """Operation, section, and step FLOPs reconcile for one selected graph step."""

    ledger = graph_scaling._graph_flop_ledger(
        batch_size=2,
        executed_experts=2,
        updated_experts=2,
    )
    expected = _expected_graph_flops(batch_size=2, executed_experts=2, updated_experts=2)

    assert dict(ledger.operation_flops) == expected["operations"]
    assert dict(ledger.section_flops) == expected["sections"]
    assert ledger.step_flops == expected["step"]


@pytest.mark.usefixtures("graph_host_forbidden_boundaries")
def test_graph_scaling_prefix_reader_returns_last_contiguous_step(tmp_path: Path) -> None:
    """The graph prefix reader ignores a malformed suffix row."""

    path = tmp_path / "steps.jsonl"
    row = {
        "step": 0, "algorithm": "graph_closed", "selected_experts": [0],
        "selected_expert_count": 1, "loss": 1.0, "cuda_complete_step_ms": 2.0,
        "calculated_flops": 3, "step_flops": 3, "operation_flops": {"op": 3},
        "section_flops": {"forward": 1, "loss": 1, "backward": 1, "apply_update": 0},
        "section_gpu_ms": {"forward": 0.4, "loss": 0.1, "backward": 0.8, "apply_update": 0.7},
        "before_mask_digest": "e" * 64, "parameter_digest": "d" * 64,
        "measurement_facts": {"flops": None, "gpu_time": {"cuda_complete_step_ms": 2.0,
            "section_gpu_ms.forward": 0.4, "section_gpu_ms.loss": 0.1,
            "section_gpu_ms.backward": 0.8, "section_gpu_ms.apply_update": 0.7}},
    }
    path.write_text(
        json.dumps(row) + "\n" + json.dumps({**row, "step": 1}) + "\n"
        + '{"step":"incomplete"}\n', encoding="utf-8",
    )

    assert graph_scaling._confirmed_graph_step_prefix(path) == 1


@pytest.mark.parametrize(
    "failure_stage",
    ("setup", "data", "model", "training", "evaluation", "profiler", "output"),
)
def test_graph_scaling_status_accepts_only_canonical_failure_stages(
    failure_stage: str,
) -> None:
    """The seven execution stages are the only accepted graph failure stages."""

    assert failure_stage in graph_scaling.FailureStage.__args__


@pytest.mark.parametrize("failure_stage", ("env_preflight", "validation"))
def test_graph_scaling_status_rejects_old_failure_stages(failure_stage: str) -> None:
    """Removed graph failure stage names are unavailable."""

    assert failure_stage not in graph_scaling.FailureStage.__args__


def test_graph_scaling_running_status_uses_direct_schema(tmp_path: Path) -> None:
    """A running graph-scaling status uses compact nullable product fields."""

    config = load_graph_scaling_config(FIXTURE_ROOT / "graph_closed.toml")
    result = tmp_path / "result"
    result.mkdir()
    (result / "resolved.toml").write_text(_dump_fixture(dict(config.raw)), encoding="utf-8")

    status = graph_scaling._status(config, state="running", result_dir=result)

    assert set(status) == GRAPH_STATUS_KEYS
    assert status["format"] == "cat_status"
    assert status["state"] == "running"
    assert status["completed_global_step"] == -1
    assert status["failure_stage"] is None


def test_graph_scaling_completed_status_requires_committed_status(tmp_path: Path) -> None:
    """Completion cannot invent a boundary when the status is missing."""

    config = load_graph_scaling_config(FIXTURE_ROOT / "graph_closed.toml")
    result = tmp_path / "result"
    result.mkdir()
    (result / "resolved.toml").write_text(_dump_fixture(dict(config.raw)), encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        graph_scaling._status(config, state="completed", result_dir=result)


def test_graph_scaling_completed_non_closed_requires_committed_status(
    tmp_path: Path,
) -> None:
    """Non-closed completion also requires a committed status."""

    config = load_graph_scaling_config(FIXTURE_ROOT / "mask_after_backward.toml")
    result = tmp_path / "result"
    result.mkdir()
    (result / "resolved.toml").write_text(_dump_fixture(dict(config.raw)), encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        graph_scaling._status(config, state="completed", result_dir=result)


def test_graph_scaling_failed_status_preserves_failure_details(tmp_path: Path) -> None:
    """A failed graph status keeps the failed stage and exception."""

    config = load_graph_scaling_config(FIXTURE_ROOT / "graph_closed.toml")
    result = tmp_path / "result"
    result.mkdir()
    (result / "resolved.toml").write_text(_dump_fixture(dict(config.raw)), encoding="utf-8")
    (result / "status.json").write_text(json.dumps(graph_scaling._status(config, state="running", result_dir=result)), encoding="utf-8")

    graph_scaling._write_failed_status(
        config=config,
        result_dir=result,
        exception=RuntimeError("CUDA is required"),
        failure_stage="setup",
        failed_section=None,
    )

    status = json.loads((result / "status.json").read_text(encoding="utf-8"))
    assert set(status) == GRAPH_STATUS_KEYS
    assert status["format"] == "cat_status"
    assert status["state"] == "failed"
    assert status["completed_global_step"] == -1
    assert status["failure_stage"] == "setup"
    assert status["failed_section"] is None
    assert status["exception_type"] == "RuntimeError"
    assert status["exception_message"] == "CUDA is required"


def test_graph_identity_records_reuse_inputs(tmp_path: Path) -> None:
    """Graph identity records config, model, code, lockfile, and GPU inputs."""

    config = load_graph_scaling_config(FIXTURE_ROOT / "graph_closed.toml")
    result = tmp_path / "result"
    result.mkdir()
    (result / "resolved.toml").write_text(_dump_fixture(dict(config.raw)), encoding="utf-8")

    identity = graph_scaling._graph_identity(
        config=config,
        result_dir=result,
        source_config="configs/g.toml",
    )

    assert identity["format_version"] == "cat_graph_identity_v1"
    assert identity["source_config"] == "configs/g.toml"
    assert identity["resolved_toml_sha256"] == graph_scaling._sha256_file(
        result / "resolved.toml"
    )
    assert identity["algorithm"] == "graph_closed"
    assert identity["seed"] == config.seed
    assert identity["device"] == "cuda"
    assert identity["active_fraction"] == config.active_fraction
    assert identity["steps"] == config.steps
    assert identity["batch_size"] == config.batch_size
    assert identity["expert_count"] == 16
    assert identity["input_dim"] == 64
    assert identity["hidden_dim"] == 128
    assert identity["output_dim"] == 64
    assert identity["learning_rate"] == 1.0e-3
    assert identity["harness_identity"]["harness"] == "direct_graph_scaling"
    assert identity["source_identity"]["python_sources_sha256"]


@pytest.mark.parametrize("revision,digest", [(None, "a" * 64), ("", "a" * 64), ("revision", None), ("revision", "bad")])
def test_source_identity_successor_rejects_unavailable_source(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, revision: object, digest: object,
        ) -> None:
    """A graph identity requires a revision and usable Python digest."""
    config = load_graph_scaling_config(FIXTURE_ROOT / "graph_closed.toml")
    monkeypatch.setattr(graph_scaling, "collect_source_identity", lambda **kwargs: {
        "git_commit": revision, "python_sources_sha256": digest,
    })
    with pytest.raises(RuntimeError, match="source revision"):
        graph_scaling._graph_identity(config=config, result_dir=tmp_path, source_config="configs/g.toml")


def test_run_graph_scaling_launches_fresh_worker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The public graph-scaling entrypoint launches a worker process."""

    repository, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    calls: list[tuple[list[str], dict[str, object]]] = []

    def fail_parent_harness(_config: object, _result_dir: Path) -> dict[str, object]:
        """Fail if CUDA work runs in the parent process."""

        raise AssertionError("parent must not run graph-scaling harness")

    def fake_run(command: list[str], **kwargs: object) -> object:
        """Record the child command and write worker artefacts."""

        calls.append((command, kwargs))
        resolved_path = Path(command[-2])
        result_dir, source_config, expected_sha256 = _fake_worker_inputs(command)
        assert resolved_path == result_dir / "resolved.toml"
        assert graph_scaling._sha256_file(resolved_path) == expected_sha256
        _write_fake_graph_worker_result(
            result_dir,
            source_config,
            expected_sha256,
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(graph_scaling, "_run_harness", fail_parent_harness)
    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)

    result = run_graph_scaling(config_path, output_root)

    assert len(calls) == 1
    assert result.parent == repository / output_root
    assert result.name.endswith(graph_scaling._sha256_file(result / "resolved.toml")[:16])
    command, kwargs = calls[0]
    assert command[1:4] == ["-m", "diagnostics.graph_scaling", "_worker"]
    assert Path(command[-2]).is_absolute()
    assert Path(command[-1]).is_absolute()
    assert str(graph_scaling.REPO_ROOT / "src") in str(kwargs["env"]["PYTHONPATH"])
    assert kwargs["check"] is True


def test_run_graph_scaling_timeout_writes_training_failed_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Graph worker timeout writes terminal training failed status."""

    repository, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)

    def timeout_run(*_args: object, **_kwargs: object) -> object:
        """Raise the helper timeout without launching a process."""

        raise BoundedSubprocessTimeout(role="graph scaling worker", timeout_seconds=0.01)

    monkeypatch.setattr(graph_scaling, "run_bounded", timeout_run)

    with pytest.raises(BoundedSubprocessTimeout):
        run_graph_scaling(config_path, output_root)

    roots = list((repository / output_root).iterdir())
    assert len(roots) == 1
    status = json.loads((roots[0] / "status.json").read_text(encoding="utf-8"))
    assert status["format"] == "cat_status"
    assert status["state"] == "failed"
    assert status["completed_global_step"] == -1
    assert status["failure_stage"] == "training"
    assert status["exception_type"] == "BoundedSubprocessTimeout"


@pytest.mark.usefixtures("graph_host_forbidden_boundaries", "graph_host_prepared_identity")
def test_graph_rejects_schedule_digest_inconsistent_with_recorded_selection(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        ) -> None:
    """Reject a completed result whose schedule digest does not match its rows."""
    _, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)

    def fake_run(command: list[str], **_kwargs: object) -> object:
        result = _fake_worker_inputs(command)[0]
        _write_fake_graph_worker_result(result, _fake_worker_inputs(command)[1], _fake_worker_inputs(command)[2])
        summary_path = result / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["active_schedule_digest"] = "c" * 64
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        graph_scaling._write_artifact_hashes(result)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    with pytest.raises(graph_scaling.ExistingResultError, match="schedule digest"):
        run_graph_scaling(config_path, output_root)


@pytest.mark.parametrize("algorithm", ["full_backward", "mask_after_backward", "graph_closed"])
@pytest.mark.parametrize("damage", ["match", "mismatch", "malformed", "missing"])
def test_graph_final_parameter_digest_identity(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, algorithm: str, damage: str,
        ) -> None:
    """Fresh verification and reuse require the final confirmed parameter digest."""
    repository, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    document = tomllib.loads((repository / config_path).read_text(encoding="utf-8"))
    document["graph_scaling"]["algorithm"] = algorithm
    (repository / config_path).write_text(_dump_fixture(document), encoding="utf-8")
    calls = []
    def fake_run(command: list[str], **_kwargs: object) -> object:
        calls.append(command)
        _write_fake_graph_worker_result(_fake_worker_inputs(command)[0], _fake_worker_inputs(command)[1], _fake_worker_inputs(command)[2], algorithm=algorithm)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    result = run_graph_scaling(config_path, output_root)
    path = result / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    if damage == "mismatch":
        summary["final_parameter_digest"] = "f" * 64
    elif damage == "malformed":
        summary["final_parameter_digest"] = None
    elif damage == "missing":
        del summary["final_parameter_digest"]
    path.write_text(json.dumps(summary), encoding="utf-8")
    graph_scaling._write_artifact_hashes(result)
    before = {p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()}
    if damage == "match":
        graph_scaling._verify_graph_scaling_worker_result(
            result_dir=result, expected_resolved_sha256=graph_scaling._sha256_file(result / "resolved.toml"))
        assert run_graph_scaling(config_path, output_root) == result
    else:
        with pytest.raises(graph_scaling.ExistingResultError):
            graph_scaling._verify_graph_scaling_worker_result(
                result_dir=result, expected_resolved_sha256=graph_scaling._sha256_file(result / "resolved.toml"))
        with pytest.raises(graph_scaling.ExistingResultError):
            run_graph_scaling(config_path, output_root)
    assert len(calls) == 1
    assert {p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("algorithm", ["full_backward", "mask_after_backward", "graph_closed"])
@pytest.mark.parametrize("field", ["input_digest", "target_digest"])
@pytest.mark.parametrize("damage", ["valid", "missing", "null", "bool", "number", "empty",
                                   "short", "long", "uppercase", "nonhex"])
@pytest.mark.parametrize("route", ["fresh", "reuse"])
def test_graph_input_target_digest_completed(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, algorithm: str, field: str,
        damage: str, route: str,
        ) -> None:
    """Validate both digest fields at the fresh and immutable reuse boundaries."""
    repository, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    config_file = repository / config_path
    document = tomllib.loads(config_file.read_text(encoding="utf-8"))
    document["graph_scaling"]["algorithm"] = algorithm
    config_file.write_text(_dump_fixture(document), encoding="utf-8")
    calls: list[object] = []

    def mutate(result: Path) -> None:
        """Change the digest and recalculate the real fixture artifact hashes."""
        path = result / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        values = {"null": None, "bool": True, "number": 123, "empty": "",
                  "short": "a" * 63, "long": "a" * 65, "uppercase": "A" * 64,
                  "nonhex": "g" * 64}
        if damage == "missing":
            del summary[field]
        elif damage != "valid":
            summary[field] = values[damage]
        path.write_text(json.dumps(summary), encoding="utf-8")
        graph_scaling._write_artifact_hashes(result)

    def fake_run(command: list[str], **_kwargs: object) -> object:
        """Substitute the worker while retaining the real artifact verifier."""
        calls.append(command)
        result = _fake_worker_inputs(command)[0]
        _write_fake_graph_worker_result(result, _fake_worker_inputs(command)[1], _fake_worker_inputs(command)[2], algorithm=algorithm)
        if route == "fresh":
            mutate(result)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    if route == "fresh":
        if damage == "valid":
            run_graph_scaling(config_path, output_root)
        else:
            with pytest.raises(graph_scaling.ExistingResultError, match=field):
                run_graph_scaling(config_path, output_root)
    else:
        result = run_graph_scaling(config_path, output_root)
        mutate(result)
        before = {p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()}
        if damage == "valid":
            assert run_graph_scaling(config_path, output_root) == result
        else:
            with pytest.raises(graph_scaling.ExistingResultError, match=field):
                run_graph_scaling(config_path, output_root)
        assert {p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()} == before
    assert len(calls) == 1


@pytest.mark.parametrize("scope", ["complete", "confirmed_prefix"])
@pytest.mark.parametrize("field", ["input_digest", "target_digest"])
@pytest.mark.parametrize("damage", ["valid", "invalid"])
def test_graph_input_target_digest_failed_summary(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, scope: str, field: str, damage: str,
        ) -> None:
    """Failure verification retains complete and confirmed-prefix digest rules."""
    _, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    def fake_run(command: list[str], **_kwargs: object) -> object:
        _write_fake_graph_worker_result(_fake_worker_inputs(command)[0], _fake_worker_inputs(command)[1], _fake_worker_inputs(command)[2])
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    result = run_graph_scaling(config_path, output_root)
    config = graph_scaling.load_graph_scaling_config(result / "resolved.toml")
    status_path = result / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status.update(state="failed", failure_stage="output", exception_type="OSError", exception_message="output failed")
    status_path.write_text(json.dumps(status), encoding="utf-8")
    path = result / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["checks"]["quality"] = {"state": "not_applicable", "errors": []}
    summary["summary_scope"] = scope
    if scope == "confirmed_prefix":
        for name in ("input_digest", "target_digest", "active_schedule_digest", "final_parameter_digest"):
            summary[name] = None
    if damage == "invalid":
        summary[field] = "a" * 64 if scope == "confirmed_prefix" else None
    path.write_text(json.dumps(summary), encoding="utf-8")
    graph_scaling._write_artifact_hashes(result)
    if damage == "valid":
        graph_scaling._verify_graph_failure_output(result_dir=result, config=config)
    else:
        with pytest.raises(graph_scaling.ExistingResultError):
            graph_scaling._verify_graph_failure_output(result_dir=result, config=config)
    with pytest.raises(graph_scaling.ExistingResultError):
        run_graph_scaling(config_path, output_root)
    if scope == "complete" and field == "input_digest" and damage == "valid":
        parent_root = tmp_path / "parent"
        parent_root.mkdir()
        _, parent_config, parent_output = _graph_scaling_test_repo(monkeypatch, parent_root)
        primary = RuntimeError("original worker failure")
        saved = {}
        def fail_with_false_execution(**kwargs: object) -> None:
            directory = kwargs["result_dir"]
            _write_fake_graph_worker_result(directory, kwargs["source_config"], kwargs["resolved_sha256"])
            status_file = directory / "status.json"
            status = json.loads(status_file.read_text(encoding="utf-8"))
            status.update(state="failed", failure_stage="output", exception_type="RuntimeError",
                          exception_message=str(primary))
            status_file.write_text(json.dumps(status), encoding="utf-8")
            summary_file = directory / "summary.json"
            summary = json.loads(summary_file.read_text(encoding="utf-8"))
            summary["execution_checks"]["uses_ordinary_training"] = True
            summary_file.write_text(json.dumps(summary), encoding="utf-8")
            graph_scaling._write_artifact_hashes(directory)
            saved["path"] = summary_file
            saved["bytes"] = summary_file.read_bytes()
            raise primary
        monkeypatch.setattr(graph_scaling, "_launch_graph_scaling_worker", fail_with_false_execution)
        with pytest.raises(RuntimeError) as caught:
            run_graph_scaling(parent_config, parent_output)
        assert caught.value is primary
        assert "summary: invalid" in " ".join(primary.__notes__).lower()
        assert saved["path"].read_bytes() == saved["bytes"]


def test_graph_failed_complete_final_parameter_digest_identity(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        ) -> None:
    """A complete output-stage failure retains a consistent final digest."""
    _, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    def fake_run(command: list[str], **_kwargs: object) -> object:
        _write_fake_graph_worker_result(_fake_worker_inputs(command)[0], _fake_worker_inputs(command)[1], _fake_worker_inputs(command)[2])
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    result = run_graph_scaling(config_path, output_root)
    config = graph_scaling.load_graph_scaling_config(result / "resolved.toml")
    status_path = result / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status.update(state="failed", failure_stage="output", exception_type="OSError", exception_message="output failed")
    status_path.write_text(json.dumps(status), encoding="utf-8")
    summary_path = result / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["checks"]["quality"] = {"state": "not_applicable", "errors": []}
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    graph_scaling._write_artifact_hashes(result)
    graph_scaling._verify_graph_failure_output(result_dir=result, config=config)
    summary["final_parameter_digest"] = "f" * 64
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    graph_scaling._write_artifact_hashes(result)
    before = {p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()}
    with pytest.raises(graph_scaling.ExistingResultError):
        graph_scaling._verify_graph_failure_output(result_dir=result, config=config)
    assert {p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()} == before


@pytest.mark.usefixtures("graph_host_prepared_identity")
def test_run_graph_scaling_reuses_exact_completed_result(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repository, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    calls = 0

    def fake_run(command: list[str], **_kwargs: object) -> object:
        nonlocal calls
        calls += 1
        result_dir = _fake_worker_inputs(command)[0]
        resolved = tomllib.loads((_fake_worker_inputs(command)[0] / "resolved.toml").read_text(encoding="utf-8"))
        _write_fake_graph_worker_result(
            result_dir,
            _fake_worker_inputs(command)[1],
            _fake_worker_inputs(command)[2],
            algorithm=resolved["graph_scaling"]["algorithm"],
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)

    first = run_graph_scaling(config_path, output_root)
    marker = (first / "summary.json").read_bytes()
    second = run_graph_scaling(config_path, output_root)

    assert first == second
    assert first.parent == repository / output_root
    assert calls == 1
    assert (second / "summary.json").read_bytes() == marker


@pytest.mark.parametrize("algorithm", ["full_backward", "mask_after_backward", "graph_closed"])
@pytest.mark.parametrize("source_path,change", [
    ("src/diagnostics/graph_scaling.py", "modify"),
    ("src/cat/common.py", "modify"),
    ("src/cat/flops.py", "modify"),
    ("src/experiments/outputs.py", "modify"),
    ("src/experiments/subprocess_control.py", "modify"),
    ("src/new_untracked.py", "add"),
    ("src/new_untracked.py", "modify"),
    ("src/new_untracked.py", "remove"),
    ("src/cat/kernels/new_untracked.cu", "add"),
    ("src/cat/kernels/new_untracked.cu", "modify"),
    ("src/cat/kernels/new_untracked.cu", "remove"),
    ("src/cat/common.py", "revision"),
])
def test_source_identity_successor_blocks_changed_import(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, algorithm: str, source_path: str, change: str,
        ) -> None:
    """A completed graph result cannot be reused after an imported source changes."""
    from experiments import outputs

    repository, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    monkeypatch.setattr(graph_scaling, "collect_source_identity", outputs.collect_source_identity)
    monkeypatch.setattr(graph_scaling, "_graph_prepared_identity", lambda: {
        "binary_path": str(tmp_path / "cat_lowrank_native.pyd"),
        "binary_sha256": "1" * 64,
        "manifest_sha256": "2" * 64,
        "source_digest": "3" * 64,
        "toolchain_digest": "4" * 64,
        "build_identity_digest": "5" * 64,
    })
    config = repository / config_path
    config.write_text(config.read_text(encoding="utf-8").replace(
        'algorithm = "graph_closed"', f'algorithm = "{algorithm}"'), encoding="utf-8")
    source = repository / source_path
    source.parent.mkdir(parents=True)
    (repository / "src" / "baseline.py").write_text("value = 0\n", encoding="utf-8")
    if change != "add":
        source.write_text("value = 1\n", encoding="utf-8")
    revision = ["revision"]
    monkeypatch.setattr(outputs.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=revision[0]))
    monkeypatch.setattr(graph_scaling, "_graph_gpu_identity", lambda: None)
    monkeypatch.setattr(graph_scaling, "_graph_gpu_environment_identity", lambda: None)
    calls = []
    def fake_run(command: list[str], **kwargs: object) -> object:
        calls.append(command)
        _write_fake_graph_worker_result(_fake_worker_inputs(command)[0], _fake_worker_inputs(command)[1], _fake_worker_inputs(command)[2], algorithm=algorithm)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    result = run_graph_scaling(config_path, output_root)
    assert run_graph_scaling(config_path, output_root) == result
    before = {p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()}
    if change == "remove":
        source.unlink()
    elif change == "revision":
        revision[0] = "new_revision"
    else:
        source.write_text("value = 2\n", encoding="utf-8")
    with pytest.raises(graph_scaling.ExistingResultError, match="identity"):
        run_graph_scaling(config_path, output_root)
    assert len(calls) == 1
    assert {p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("field,value", [
    ("algorithm", "full_backward"),
    ("batch_size", 3),
    ("active_fraction", 0.5),
    ("selected_expert_count", 3),
    ("expert_count", 15),
])
def test_graph_reuse_rejects_summary_config_mismatch(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, field: str, value: object,
        ) -> None:
    """A completed summary must describe its resolved configuration."""
    _, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)

    def fake_run(command: list[str], **_kwargs: object) -> object:
        _write_fake_graph_worker_result(_fake_worker_inputs(command)[0], _fake_worker_inputs(command)[1], _fake_worker_inputs(command)[2])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    result = run_graph_scaling(config_path, output_root)
    path = result / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary[field] = value
    path.write_text(json.dumps(summary), encoding="utf-8")
    graph_scaling._write_artifact_hashes(result)
    with pytest.raises(graph_scaling.ExistingResultError, match="summary"):
        run_graph_scaling(config_path, output_root)


@pytest.mark.parametrize("algorithm", ["full_backward", "mask_after_backward", "graph_closed"])
@pytest.mark.parametrize("fraction", [0.0625, 0.5, 1.0])
def test_graph_reuse_accepts_configured_schedule(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, algorithm: str, fraction: float,
        ) -> None:
    """Matching schedules and summary fields are accepted for each graph mode."""
    repository, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    path = repository / config_path
    source = path.read_text(encoding="utf-8")
    source = source.replace('algorithm = "graph_closed"', f'algorithm = "{algorithm}"')
    source = source.replace("active_fraction = 0.125", f"active_fraction = {fraction}")
    path.write_text(source, encoding="utf-8")

    def fake_run(command: list[str], **_kwargs: object) -> object:
        _write_fake_graph_worker_result(_fake_worker_inputs(command)[0], _fake_worker_inputs(command)[1], _fake_worker_inputs(command)[2], algorithm=algorithm)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    result = run_graph_scaling(config_path, output_root)
    assert run_graph_scaling(config_path, output_root) == result


@pytest.mark.parametrize("change", ["identity", "count"])
def test_graph_reuse_rejects_wrong_selection(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, change: str,
        ) -> None:
    """A completed row must record the configured deterministic selection."""
    _, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)

    def fake_run(command: list[str], **_kwargs: object) -> object:
        _write_fake_graph_worker_result(_fake_worker_inputs(command)[0], _fake_worker_inputs(command)[1], _fake_worker_inputs(command)[2])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    result = run_graph_scaling(config_path, output_root)
    path = result / "steps.jsonl"
    row = json.loads(path.read_text(encoding="utf-8"))
    selected = row["selected_experts"]
    replacement = next(i for i in range(16) if i not in selected)
    row["selected_experts"] = sorted([selected[0], replacement]) if change == "identity" else [selected[0]]
    row["selected_expert_count"] = len(row["selected_experts"])
    if change == "count":
        ledger = graph_scaling._graph_flop_ledger(batch_size=2, executed_experts=1, updated_experts=1)
        row["operation_flops"] = dict(ledger.operation_flops)
        row["section_flops"] = dict(ledger.section_flops)
        row["step_flops"] = ledger.step_flops
        row["calculated_flops"] = ledger.step_flops
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    graph_scaling._write_artifact_hashes(result)
    expected_error = "selection" if change == "identity" else "FLOP evidence"
    with pytest.raises(graph_scaling.ExistingResultError, match=expected_error):
        run_graph_scaling(config_path, output_root)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    (
        ("format", "cat_graph_scaling_status_v1", "unsupported format"),
        ("state", "unknown", "did not complete"),
        ("completed_global_step", 2, "final confirmed prefix"),
        ("failure_stage", "training", "failure fields"),
    ),
)
def test_run_graph_scaling_rejects_stale_status_fields(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    field: str,
    value: object,
    match: str,
) -> None:
    """Reuse rejects stale or invalid compact graph status fields."""

    _repository, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)

    def fake_run(command: list[str], **_kwargs: object) -> object:
        """Write one fake completed graph result."""

        _write_fake_graph_worker_result(
            _fake_worker_inputs(command)[0],
            _fake_worker_inputs(command)[1],
            _fake_worker_inputs(command)[2],
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    result = run_graph_scaling(config_path, output_root)
    status = json.loads((result / "status.json").read_text(encoding="utf-8"))
    status[field] = value
    (result / "status.json").write_text(json.dumps(status, sort_keys=True), encoding="utf-8")
    graph_scaling._write_artifact_hashes(result)

    def fail_run(_command: list[str], **_kwargs: object) -> object:
        """Fail if reuse validation launches a worker."""

        raise AssertionError("invalid existing graph result must not launch a worker")

    monkeypatch.setattr(graph_scaling, "run_bounded", fail_run)

    with pytest.raises(graph_scaling.ExistingResultError, match=match):
        run_graph_scaling(config_path, output_root)


def test_run_graph_scaling_rejects_missing_graph_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reuse rejects graph results that lack graph identity."""

    _repository, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)

    def fake_run(command: list[str], **_kwargs: object) -> object:
        """Write one fake completed graph result."""

        _write_fake_graph_worker_result(
            _fake_worker_inputs(command)[0],
            _fake_worker_inputs(command)[1],
            _fake_worker_inputs(command)[2],
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    result = run_graph_scaling(config_path, output_root)
    (result / "graph_identity.json").unlink()
    graph_scaling._write_artifact_hashes(result)

    def fail_run(_command: list[str], **_kwargs: object) -> object:
        """Fail if reuse validation launches a worker."""

        raise AssertionError("missing identity must not launch a worker")

    monkeypatch.setattr(graph_scaling, "run_bounded", fail_run)

    with pytest.raises(graph_scaling.ExistingResultError, match="graph_identity"):
        run_graph_scaling(config_path, output_root)


@pytest.mark.parametrize(
    ("identity_edit", "match"),
    (
        ({"format_version": "old_graph_identity"}, "unsupported format"),
        ({"algorithm": "mask_after_backward"}, "algorithm mismatch"),
        ({"source_identity": {"python_sources_sha256": "0" * 64}}, "current execution identity"),
        ({"source_file_identity": {"path": "src/diagnostics/graph_scaling.py", "sha256": "0" * 64}}, "malformed graph identity"),
    ),
)
def test_run_graph_scaling_rejects_bad_graph_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    identity_edit: dict[str, object],
    match: str,
) -> None:
    """Reuse rejects malformed or mismatched graph identity."""

    _repository, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)

    def fake_run(command: list[str], **_kwargs: object) -> object:
        """Write one fake completed graph result."""

        _write_fake_graph_worker_result(
            _fake_worker_inputs(command)[0],
            _fake_worker_inputs(command)[1],
            _fake_worker_inputs(command)[2],
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    result = run_graph_scaling(config_path, output_root)
    identity = json.loads((result / "graph_identity.json").read_text(encoding="utf-8"))
    if "source_file_identity" in identity_edit:
        identity.pop("source_identity")
    identity.update(identity_edit)
    (result / "graph_identity.json").write_text(
        json.dumps(identity, sort_keys=True),
        encoding="utf-8",
    )
    graph_scaling._write_artifact_hashes(result)

    def fail_run(_command: list[str], **_kwargs: object) -> object:
        """Fail if reuse validation launches a worker."""

        raise AssertionError("bad identity must not launch a worker")

    monkeypatch.setattr(graph_scaling, "run_bounded", fail_run)

    with pytest.raises(graph_scaling.ExistingResultError, match=match):
        run_graph_scaling(config_path, output_root)


@pytest.mark.parametrize(
    ("section_gpu_ms", "match"),
    (
        (None, "section_gpu_ms must be a mapping"),
        ({"forward": 0.1, "loss": 0.1, "backward": 0.1}, "wrong keys"),
        (
            {"forward": 0.1, "loss": -0.1, "backward": 0.1, "apply_update": 0.1},
            "non-negative",
        ),
        (
            {"forward": 1.0, "loss": 1.0, "backward": 1.0, "apply_update": 1.0},
            "do not reconcile",
        ),
    ),
)
def test_run_graph_scaling_rejects_bad_section_gpu_ms(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    section_gpu_ms: dict[str, object] | None,
    match: str,
) -> None:
    """Reuse rejects missing, malformed, or impossible graph section times."""

    _repository, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)

    def fake_run(command: list[str], **_kwargs: object) -> object:
        """Write one fake completed graph result."""

        _write_fake_graph_worker_result(
            _fake_worker_inputs(command)[0],
            _fake_worker_inputs(command)[1],
            _fake_worker_inputs(command)[2],
            section_gpu_ms={
                "forward": 0.4,
                "loss": 0.1,
                "backward": 0.8,
                "apply_update": 0.7,
            },
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    result = run_graph_scaling(config_path, output_root)
    row = json.loads((result / "steps.jsonl").read_text(encoding="utf-8"))
    if section_gpu_ms is None:
        row.pop("section_gpu_ms")
    else:
        row["section_gpu_ms"] = section_gpu_ms
    (result / "steps.jsonl").write_text(json.dumps(row, sort_keys=True) + "\n", encoding="utf-8")
    graph_scaling._write_artifact_hashes(result)

    def fail_run(_command: list[str], **_kwargs: object) -> object:
        """Fail if invalid reuse launches a worker."""

        raise AssertionError("invalid section timing must not launch a worker")

    monkeypatch.setattr(graph_scaling, "run_bounded", fail_run)

    with pytest.raises(graph_scaling.ExistingResultError, match=match):
        run_graph_scaling(config_path, output_root)


def test_run_graph_scaling_uses_distinct_children_for_distinct_tomls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repository, first_config, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    second_config = Path("configs/full.toml")
    document = tomllib.loads((repository / first_config).read_text(encoding="utf-8"))
    document["graph_scaling"]["algorithm"] = "full_backward"
    document["experiment"]["name"] = "full"
    (repository / second_config).write_text(_dump_fixture(document), encoding="utf-8")
    calls = 0

    def fake_run(command: list[str], **_kwargs: object) -> object:
        nonlocal calls
        calls += 1
        result_dir = _fake_worker_inputs(command)[0]
        resolved = tomllib.loads((_fake_worker_inputs(command)[0] / "resolved.toml").read_text(encoding="utf-8"))
        _write_fake_graph_worker_result(
            result_dir,
            _fake_worker_inputs(command)[1],
            _fake_worker_inputs(command)[2],
            algorithm=resolved["graph_scaling"]["algorithm"],
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)

    first = run_graph_scaling(first_config, output_root)
    second = run_graph_scaling(second_config, output_root)

    assert first != second
    assert first.parent == repository / output_root
    assert second.parent == repository / output_root
    assert first.name == f"g__{graph_scaling._sha256_file(first / 'resolved.toml')[:16]}"
    assert second.name == f"full__{graph_scaling._sha256_file(second / 'resolved.toml')[:16]}"
    assert not first.name.startswith("configs__")
    assert not second.name.startswith("configs__")
    assert first.name.endswith(graph_scaling._sha256_file(first / "resolved.toml")[:16])
    assert second.name.endswith(graph_scaling._sha256_file(second / "resolved.toml")[:16])
    assert calls == 2


def test_run_graph_scaling_uses_distinct_children_for_same_stem_tomls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Same-stem graph-scaling TOMLs differ only through resolved digest."""

    repository, first_config, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    second_config = Path("configs/variant/experiment.toml")
    first_same_stem = Path("configs/base/experiment.toml")
    document = tomllib.loads((repository / first_config).read_text(encoding="utf-8"))
    (repository / first_same_stem).parent.mkdir(parents=True)
    (repository / first_same_stem).write_text(_dump_fixture(document), encoding="utf-8")
    variant = dict(document)
    variant["experiment"] = dict(document["experiment"])
    variant["experiment"]["seed"] = 1
    (repository / second_config).parent.mkdir(parents=True)
    (repository / second_config).write_text(_dump_fixture(variant), encoding="utf-8")

    def fake_run(command: list[str], **_kwargs: object) -> object:
        result_dir = _fake_worker_inputs(command)[0]
        resolved = tomllib.loads((_fake_worker_inputs(command)[0] / "resolved.toml").read_text(encoding="utf-8"))
        _write_fake_graph_worker_result(
            result_dir,
            _fake_worker_inputs(command)[1],
            _fake_worker_inputs(command)[2],
            algorithm=resolved["graph_scaling"]["algorithm"],
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)

    first = run_graph_scaling(first_same_stem, output_root)
    second = run_graph_scaling(second_config, output_root)

    assert first != second
    assert first.parent == second.parent
    assert first.name == f"experiment__{graph_scaling._sha256_file(first / 'resolved.toml')[:16]}"
    assert second.name == f"experiment__{graph_scaling._sha256_file(second / 'resolved.toml')[:16]}"
    assert first.name[: len("experiment__")] == second.name[: len("experiment__")]


@pytest.mark.skipif(__import__("os").name != "nt", reason="requires Windows extended paths")
def test_graph_result_long_windows_path_reuse_and_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Create, verify and reuse a long result and preserve a worker failure."""
    from experiments.outputs import _os_path

    repository, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    long_config = config_path.with_name("graph_" + "x" * 60 + ".toml")
    (repository / long_config).write_bytes((repository / config_path).read_bytes())
    calls = 0

    def fake_run(command: list[str], **_kwargs: object) -> object:
        nonlocal calls
        calls += 1
        result_dir = _fake_worker_inputs(command)[0]
        assert len(str(result_dir / "artifact_hashes.json")) > 260
        _write_fake_graph_worker_result(_fake_worker_inputs(command)[0], _fake_worker_inputs(command)[1], _fake_worker_inputs(command)[2])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    result = run_graph_scaling(long_config, output_root)
    assert run_graph_scaling(long_config, output_root) == result
    assert calls == 1

    failure_config = config_path.with_name("failure_" + "y" * 60 + ".toml")
    (repository / failure_config).write_bytes((repository / config_path).read_bytes())
    def fail_run(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("injected long-path worker failure")

    monkeypatch.setattr(graph_scaling, "run_bounded", fail_run)
    with pytest.raises(RuntimeError, match="injected long-path worker failure"):
        run_graph_scaling(failure_config, output_root)
    config = load_graph_scaling_config(repository / failure_config)
    digest = hashlib.sha256(graph_scaling._serialise_toml(config.raw).encode("utf-8")).hexdigest()
    failed = repository / graph_scaling.result_path(output_root, source_config=failure_config, resolved_toml_sha256=digest)
    assert graph_scaling._status_state(failed) == "failed"


def test_run_graph_scaling_blocks_stale_digest_child(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repository, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    config = graph_scaling.load_graph_scaling_config(repository / config_path)
    digest = graph_scaling.hashlib.sha256(graph_scaling._serialise_toml(config.raw).encode("utf-8")).hexdigest()
    child = repository / graph_scaling.result_path(output_root, source_config=config_path, resolved_toml_sha256=digest)
    child.mkdir(parents=True)
    (child / "resolved.toml").write_text("stale", encoding="utf-8")
    assert child.name == f"g__{digest[:16]}"

    def fake_run(_command: list[str], **_kwargs: object) -> object:
        raise AssertionError("stale result must not launch a worker")

    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)

    with pytest.raises(graph_scaling.ExistingResultError):
        run_graph_scaling(config_path, output_root)


def test_run_graph_scaling_blocks_unlisted_existing_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repository, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)

    def fake_run(command: list[str], **_kwargs: object) -> object:
        result_dir = _fake_worker_inputs(command)[0]
        _write_fake_graph_worker_result(
            result_dir,
            _fake_worker_inputs(command)[1],
            _fake_worker_inputs(command)[2],
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)

    result = run_graph_scaling(config_path, output_root)
    (result / "extra.json").write_text("{}", encoding="utf-8")

    def fail_run(_command: list[str], **_kwargs: object) -> object:
        raise AssertionError("unlisted result content must not launch a worker")

    monkeypatch.setattr(graph_scaling, "run_bounded", fail_run)

    with pytest.raises(graph_scaling.ExistingResultError, match="unlisted"):
        run_graph_scaling(config_path, output_root)

    assert result.parent == repository / output_root


def test_worker_seed_streams_are_distinct_and_canonical(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Check worker and private generator seeds without initialising CUDA."""

    calls: list[tuple[str, int]] = []

    class Generator:
        def __init__(self, device: str) -> None:
            assert device == "cuda"

        def manual_seed(self, seed: int) -> None:
            calls.append(("generator", seed))

    class Model:
        def to(self, device: str) -> "Model":
            assert device == "cuda"
            return self

        def parameters(self) -> tuple[()]:
            return ()

    def stop(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("stop before CUDA allocation")

    monkeypatch.setattr(graph_scaling.random, "seed", lambda seed: calls.append(("python", seed)))
    monkeypatch.setattr(torch.random, "default_generator", SimpleNamespace(manual_seed=lambda seed: calls.append(("cpu", seed))))
    monkeypatch.setattr(torch.random, "fork_rng", lambda **_kwargs: nullcontext())
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: calls.append(("cuda", seed)))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (100000, 100000))
    monkeypatch.setattr(torch, "Generator", Generator)
    monkeypatch.setattr(torch, "empty", stop)
    monkeypatch.setattr(graph_scaling, "_SixteenExpertModel", Model)
    config = SimpleNamespace(seed=0, active_fraction=0.25, algorithm="graph_closed", steps=1, batch_size=2)

    with pytest.raises(RuntimeError, match="graph snapshot allocation failed"):
        graph_scaling._run_harness(config, tmp_path)

    assert calls == [
        ("python", derive_seed(0, "python")),
        ("cpu", derive_seed(0, "torch_cpu")),
        ("cuda", derive_seed(0, "torch_cuda")),
        ("cpu", derive_seed(0, "model_initialisation")),
        ("generator", derive_seed(0, "graph_input")),
        ("generator", derive_seed(0, "graph_target")),
    ]
    assert len({seed for _, seed in calls}) == len(calls)


@pytest.mark.usefixtures("graph_host_forbidden_boundaries")
def test_selector_uses_known_seed_and_is_independent_of_global_stream() -> None:
    """Selection uses the step counter and does not consume global Torch randomness."""

    assert derive_seed(0, "selector", 0) == 6822401781943259324
    generator = torch.Generator(device="cpu").manual_seed(6822401781943259324)
    expected = tuple(sorted(torch.randperm(16, generator=generator)[:4].tolist()))
    torch.manual_seed(9)
    before = torch.get_rng_state().clone()
    assert graph_scaling._selected_experts(0, 0, 4) == expected
    assert graph_scaling._selected_experts(0, 0, 4) == expected
    assert graph_scaling._selected_experts(0, 1, 4) != expected
    assert torch.equal(torch.get_rng_state(), before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.cuda
def test_full_backward_and_mask_match_before_masking() -> None:
    """Dense controls have the same gradient digest before masking."""

    first = _model()
    second = _model()
    inputs, targets = _batch()

    full = graph_scaling.full_backward_step(first, inputs.clone(), targets.clone(), (0, 1))
    masked = graph_scaling.mask_after_backward_step(second, inputs.clone(), targets.clone(), (0, 1))

    assert full.before_mask_digest == masked.before_mask_digest
    assert full.loss == masked.loss


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.cuda
def test_all_algorithms_match_at_all_active_endpoint() -> None:
    """All algorithms are identical when every expert is selected."""

    selected = tuple(range(16))
    inputs, targets = _batch()
    outputs = []
    for step in (
        graph_scaling.full_backward_step,
        graph_scaling.mask_after_backward_step,
        graph_scaling.graph_closed_step,
    ):
        model = _model()
        outputs.append(step(model, inputs.clone(), targets.clone(), selected))

    assert {row.before_mask_digest for row in outputs} == {outputs[0].before_mask_digest}
    assert {row.parameter_digest for row in outputs} == {outputs[0].parameter_digest}
    assert {row.loss for row in outputs} == {outputs[0].loss}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.cuda
def test_masked_and_graph_closed_steps_report_executed_flops() -> None:
    """Check step FLOPs against the independent formula at each selected count."""

    inputs, targets = _batch()
    masked_sections = []
    for count in (1, 2, 4, 16):
        selected = tuple(range(count))
        for step, executed in ((graph_scaling.mask_after_backward_step, 16), (graph_scaling.graph_closed_step, count)):
            result = step(_model(), inputs.clone(), targets.clone(), selected)
            expected = _expected_graph_flops(batch_size=2, executed_experts=executed, updated_experts=count)
            assert dict(result.operation_flops) == expected["operations"]
            assert dict(result.section_flops) == expected["sections"]
            assert result.step_flops == expected["step"]
            if step is graph_scaling.mask_after_backward_step:
                masked_sections.append((result.section_flops["forward"], result.section_flops["backward"]))
    assert len(set(masked_sections)) == 1


def test_run_graph_scaling_writes_required_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A one-step fixture run writes the closed graph-scaling result contract."""

    repository, config_path, output_root = _graph_scaling_test_repo(
        monkeypatch,
        tmp_path,
    )

    def fake_run(command: list[str], **_kwargs: object) -> object:
        result_dir = _fake_worker_inputs(command)[0]
        _write_fake_graph_worker_result(
            result_dir,
            _fake_worker_inputs(command)[1],
            _fake_worker_inputs(command)[2],
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)

    result = run_graph_scaling(config_path, output_root)

    files = {path.relative_to(result).as_posix() for path in result.rglob("*") if path.is_file()}
    assert {
        "resolved.toml",
        "steps.jsonl",
        "summary.json",
        "status.json",
        "artifact_hashes.json",
    } <= files
    status = json.loads((result / "status.json").read_text(encoding="utf-8"))
    assert set(status) == GRAPH_STATUS_KEYS
    assert status["state"] == "completed"
    assert status["completed_global_step"] == 0
    identity = json.loads((result / "graph_identity.json").read_text(encoding="utf-8"))
    assert identity["algorithm"] == "graph_closed"
    assert identity["device"] == "cuda"
    summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
    assert set(summary) == {
        "format_version",
        "algorithm",
        "steps",
        "batch_size",
        "active_fraction",
        "selected_expert_count",
        "expert_count",
        "wall_time_seconds",
        "cuda_complete_step_ms_total",
        "cuda_complete_step_ms_mean",
        "calculated_flops",
        "input_digest",
        "target_digest",
        "active_schedule_digest",
        "final_parameter_digest",
        "summary_scope",
        "completed_steps",
        "checks",
        "execution_checks",
    }
    row = json.loads((result / "steps.jsonl").read_text(encoding="utf-8"))
    assert set(row["section_gpu_ms"]) == set(graph_scaling.GRAPH_SCALING_SECTION_IDS)
    assert set(row["section_gpu_ms"]) == set(row["section_flops"])
    assert abs(sum(row["section_gpu_ms"].values()) - row["cuda_complete_step_ms"]) <= max(0.005, 0.01 * row["cuda_complete_step_ms"])
    assert run_graph_scaling(config_path, output_root) == result
    assert result.parent == repository / output_root


def _expected_graph_flops(
    *,
    batch_size: int,
    executed_experts: int,
    updated_experts: int,
) -> dict[str, object]:
    """Return independent graph-scaling FLOPs for the fixed expert graph."""

    b = batch_size
    i = 64
    h = 128
    o = 64
    operations = {
        "first_linear_matmul": 2 * b * i * h * executed_experts,
        "first_linear_bias_add": b * h * executed_experts,
        "gelu_forward": 9 * b * h * executed_experts,
        "second_linear_matmul": 2 * b * h * o * executed_experts,
        "second_linear_bias_add": b * o * executed_experts,
        "expert_output_mean": b * o * (max(executed_experts - 1, 0) + 1),
        "mse_loss": b * o * 2 + max(b * o - 1, 0) + 1,
        "second_linear_input_adjoint": 2 * b * o * h * executed_experts,
        "second_linear_weight_gradient": 2 * h * b * o * executed_experts,
        "second_linear_bias_gradient": o * max(b - 1, 0) * executed_experts,
        "gelu_backward": 11 * b * h * executed_experts,
        "mse_backward": 3 * b * o,
        "expert_mean_backward": executed_experts * b * o,
        "first_linear_weight_gradient": 2 * i * b * h * executed_experts,
        "first_linear_bias_gradient": h * max(b - 1, 0) * executed_experts,
        "sgd_parameter_update": 2 * ((i * h + h + h * o + o) * updated_experts),
    }
    sections = {
        "forward": (
            2 * b * i * h * executed_experts + b * h * executed_experts
            + 9 * b * h * executed_experts + 2 * b * h * o * executed_experts
            + b * o * executed_experts + b * o * (max(executed_experts - 1, 0) + 1)
        ),
        "loss": operations["mse_loss"],
        "backward": (
            2 * b * o * h * executed_experts + 2 * h * b * o * executed_experts
            + o * max(b - 1, 0) * executed_experts + 11 * b * h * executed_experts
            + 3 * b * o + executed_experts * b * o
            + 2 * i * b * h * executed_experts + h * max(b - 1, 0) * executed_experts
        ),
        "apply_update": operations["sgd_parameter_update"],
    }
    return {"operations": operations, "sections": sections, "step": sum(sections.values())}



def _model() -> graph_scaling._SixteenExpertModel:
    """Return one deterministically initialised CUDA model."""

    torch.manual_seed(123)
    torch.cuda.manual_seed_all(123)
    return graph_scaling._SixteenExpertModel().to("cuda")


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    """Return one deterministic CUDA batch."""

    generator = torch.Generator(device="cuda")
    generator.manual_seed(456)
    inputs = torch.randn((2, 64), device="cuda", generator=generator)
    targets = torch.randn((2, 64), device="cuda", generator=generator)
    return inputs, targets


def _dump_fixture(document: dict[str, object]) -> str:
    """Serialise the small test TOML shape."""

    lines: list[str] = []
    for key, value in document.items():
        if not isinstance(value, dict):
            lines.append(f'{key} = "{value}"')
            lines.append("")
            continue
        lines.append(f"[{key}]")
        for child_key, child_value in value.items():
            lines.append(f"{child_key} = {_scalar(child_value)}")
        lines.append("")
    return "\n".join(lines)


def _scalar(value: object) -> str:
    """Serialise one scalar test value."""

    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    raise TypeError(f"unsupported value: {value!r}")


@pytest.mark.parametrize("complete,sections,valid", [
    (0.0, (0.0, 0.0, 0.0, 0.0), True),
    (2.0, (0.5, 0.5, 0.5, 0.5), True),
    (2.0, (0.5, 0.5, 0.5, 0.481), True),
    (2.0, (0.5, 0.5, 0.5, 0.47), False),
    (2.0, (0.5, 0.5, 0.5, 0.53), False),
    (float("nan"), (0.5, 0.5, 0.5, 0.5), False),
    (-1.0, (0.5, 0.5, 0.5, 0.5), False),
])
def test_graph_timing_reports_both_reconciliation_directions(complete: float, sections: tuple[float, ...], valid: bool) -> None:
    """Timing failures retain scientific rows and finite raw values."""
    class Event:
        def __init__(self, value: float) -> None:
            self.value = value

        def elapsed_time(self, _end: object) -> float:
            return self.value

    pair = (Event(complete), Event(0))
    section_pairs = {name: (Event(value), Event(0)) for name, value in zip(graph_scaling.GRAPH_SCALING_SECTION_IDS, sections)}
    elapsed, measured, errors = graph_scaling._collect_graph_timing(0, pair, section_pairs)
    assert bool(errors) is not valid
    assert elapsed == complete if valid else elapsed is None
    assert all(value is not None for value in measured.values()) if valid else all(value is None for value in measured.values())
    if errors:
        assert errors[0]["global_step"] == 0
        assert set(errors[0]) == {"code", "global_step", "field", "expected", "observed", "message"}



def test_graph_final_snapshot_digest_matches_model() -> None:
    """The staged post-update tensors use the final model's digest encoding."""
    model = graph_scaling._SixteenExpertModel()
    parameters = tuple(model.parameters())
    snapshots = graph_scaling._GraphSnapshots(parameters, steps=1, device="cpu")
    inputs = torch.randn(2, 64)
    targets = torch.randn(2, 64)
    torch.nn.functional.mse_loss(model.forward_experts(inputs, (0, 1)), targets).backward()
    _reference_graph_update(model, {0, 1})
    snapshots.stage_parameters(0, parameters)
    digest = hashlib.sha256()
    for parameter in snapshots.parameters:
        graph_scaling._update_tensor_digest(digest, parameter[0])
    assert digest.hexdigest() == graph_scaling._parameter_digest(model)


def test_graph_snapshot_storage_owns_each_step_and_preserves_missing_gradients() -> None:
    """Later source mutations cannot alter recorded losses, gradients or parameters."""
    model = torch.nn.Linear(2, 1)
    recorder = graph_scaling._GraphSnapshots(tuple(model.parameters()), steps=2, device="cpu")
    for step in range(2):
        model.weight.data.fill_(step + 1)
        model.bias.data.fill_(step + 2)
        model.weight.grad = torch.full_like(model.weight, step + 3)
        model.bias.grad = None
        recorder.stage_loss(step, torch.tensor(float(step + 4)))
        recorder.stage_gradients(step, tuple(model.parameters()))
        recorder.stage_parameters(step, tuple(model.parameters()))
    model.weight.data.fill_(99)
    model.weight.grad.fill_(99)
    assert recorder.losses.tolist() == [4.0, 5.0]
    assert recorder.gradients[0][0].tolist() == [[3.0, 3.0]]
    assert recorder.gradients[0][1].tolist() == [[4.0, 4.0]]
    assert recorder.parameters[0][0].tolist() == [[1.0, 1.0]]
    assert recorder.parameters[0][1].tolist() == [[2.0, 2.0]]
    assert recorder.gradient_present == [[True, False], [True, False]]


def test_graph_timing_keeps_raw_values_when_one_event_query_fails() -> None:
    """A query failure is a measurement error, with other readings retained."""
    class Event:
        def __init__(self, value: float | Exception) -> None:
            self.value = value

        def elapsed_time(self, _end: object) -> float:
            if isinstance(self.value, Exception):
                raise self.value
            return self.value

    sections = {name: (Event(0.25), Event(0)) for name in graph_scaling.GRAPH_SCALING_SECTION_IDS}
    sections["loss"] = (Event(RuntimeError("event unavailable")), Event(0))
    complete, measured, errors = graph_scaling._collect_graph_timing(7, (Event(1), Event(0)), sections)
    assert complete is None
    assert all(value is None for value in measured.values())
    assert errors[0]["observed"]["cuda_complete_step_ms"] == 1
    assert errors[0]["observed"]["section_gpu_ms.forward"] == 0.25
    assert "event unavailable" in errors[0]["observed"]["section_gpu_ms.loss"]
    assert errors[0]["global_step"] == 7


@pytest.mark.parametrize("algorithm", ["full_backward", "mask_after_backward", "graph_closed"])
def test_recorded_graph_step_owns_actual_values_without_host_reads(monkeypatch: pytest.MonkeyPatch, algorithm: str) -> None:
    """Each algorithm records its real loss, pre-mask gradients and updated parameters."""
    import copy

    torch.manual_seed(42)
    model = graph_scaling._SixteenExpertModel()
    reference = copy.deepcopy(model)
    inputs = torch.randn(2, 64)
    targets = torch.randn(2, 64)
    selected = (0, 1)
    executed = selected if algorithm == "graph_closed" else tuple(range(16))
    updated = tuple(range(16)) if algorithm == "full_backward" else selected
    reference_loss = torch.nn.functional.mse_loss(reference.forward_experts(inputs, executed), targets)
    reference_loss.backward()
    expected_gradients = [None if p.grad is None else p.grad.detach().clone() for p in reference.parameters()]
    _reference_graph_update(reference, set(updated))
    expected_parameters = [p.detach().clone() for p in reference.parameters()]

    calls: list[str] = []
    class Event:
        def __init__(self, name: str) -> None:
            self.name = name

        def record(self) -> None:
            calls.append(self.name)

        def elapsed_time(self, _other: object) -> float:
            raise AssertionError("event was read before the final join")

    events = {name: (Event(name + ":start"), Event(name + ":end"))
              for name in graph_scaling.GRAPH_SCALING_SECTION_IDS}
    snapshots = graph_scaling._GraphSnapshots(tuple(model.parameters()), steps=1, device="cpu")
    class Guard:
        """Use a host update only to inspect snapshot placement."""
        def apply(self, model: object, loss: torch.Tensor, update_experts: set[int], step: int) -> None:
            _reference_graph_update(model, update_experts)
    def forbidden(*_args: object) -> None:
        raise AssertionError("digest was read before the final join")
    monkeypatch.setattr(graph_scaling, "_gradient_digest", forbidden)
    monkeypatch.setattr(graph_scaling, "_parameter_digest", forbidden)
    events["forward"][0].record()
    if algorithm == "graph_closed":
        graph_scaling._selected_step(model, inputs, targets, selected, snapshots=snapshots, prepared_events=events,
                                     guard=Guard())
    else:
        graph_scaling._dense_step(model, inputs, targets, update_experts=updated, selected_experts=selected,
                                  snapshots=snapshots, prepared_events=events, guard=Guard())
    assert calls == [f"{name}:{edge}" for name in graph_scaling.GRAPH_SCALING_SECTION_IDS for edge in ("start", "end")]
    assert torch.equal(snapshots.losses[0], reference_loss.detach())
    for index, expected in enumerate(expected_gradients):
        assert snapshots.gradient_present[0][index] == (expected is not None)
        if expected is not None:
            assert torch.equal(snapshots.gradients[index][0], expected)
        assert torch.equal(snapshots.parameters[index][0], expected_parameters[index])


@pytest.mark.parametrize("case", ["changing", "valid", "captured_mismatch", "invalid_first", "malformed", "wrong_count",
                                  "wrong_length", "wrong_digest", "duplicate"])
@pytest.mark.usefixtures("graph_host_forbidden_boundaries", "graph_host_prepared_identity")
def test_graph_completed_rows_single_capture(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                             case: str) -> None:
    """Validate and reconcile the same captured row bytes and inventory entry."""
    _, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)

    def fake_run(command: list[str], **_kwargs: object) -> object:
        """Write a completed graph result without launching a worker."""
        _write_fake_graph_worker_result(_fake_worker_inputs(command)[0], _fake_worker_inputs(command)[1], _fake_worker_inputs(command)[2])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    result = run_graph_scaling(config_path, output_root)
    steps = result / "steps.jsonl"
    original = steps.read_bytes()
    invalid_row = json.loads(original)
    invalid_row["loss"] = "invalid"
    invalid = (json.dumps(invalid_row) + "\n").encode("utf-8")
    changed = json.loads(original)
    changed["loss"] = 2.0
    changed_bytes = (json.dumps(changed, sort_keys=True) + "\n").encode("utf-8")
    if case in {"wrong_length", "wrong_digest", "duplicate"}:
        inventory_path = result / "artifact_hashes.json"
        inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
        entry = next(item for item in inventory["artifacts"] if item["path"] == "steps.jsonl")
        if case == "wrong_length":
            entry["byte_length"] += 1
        elif case == "wrong_digest":
            entry["sha256"] = "0" * 64
        else:
            inventory["artifacts"].append(dict(entry))
        inventory_path.write_text(json.dumps(inventory), encoding="utf-8")

    real_open = builtins.open
    real_path_open = Path.open
    reads = 0

    def captured(mode: str) -> object:
        """Supply a deterministic sequence of row captures."""
        nonlocal reads
        reads += 1
        payload = original
        if case == "changing" and reads == 2:
            payload = invalid
        elif case == "captured_mismatch" and reads == 1:
            payload = changed_bytes
        elif case == "invalid_first" and reads == 1:
            payload = invalid
        elif case == "malformed" and reads == 1:
            payload = b"{"
        elif case == "wrong_count" and reads == 1:
            payload = b""
        return io.BytesIO(payload) if "b" in mode else io.StringIO(payload.decode("utf-8"))

    def intercept_open(file: object, mode: str = "r", *args: object, **kwargs: object) -> object:
        """Intercept only reads of the test result's step file."""
        if isinstance(file, (str, Path)) and Path(_normal_path_text(str(file))) == steps and "r" in mode:
            return captured(mode)
        return real_open(file, mode, *args, **kwargs)

    def intercept_path_open(path: Path, mode: str = "r", *args: object, **kwargs: object) -> object:
        """Intercept pathlib reads of the same step file."""
        if Path(_normal_path_text(str(path))) == steps and "r" in mode:
            return captured(mode)
        return real_path_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", intercept_open)
    monkeypatch.setattr(Path, "open", intercept_path_open)
    verify = lambda: graph_scaling._verify_graph_scaling_worker_result(
        result_dir=result, expected_resolved_sha256=graph_scaling._sha256_file(result / "resolved.toml"))
    if case in {"changing", "valid"}:
        verify()
        assert reads == 1
    else:
        with pytest.raises((graph_scaling.ExistingResultError, json.JSONDecodeError, UnicodeDecodeError)):
            verify()


@pytest.mark.parametrize("algorithm", ["full_backward", "mask_after_backward", "graph_closed"])
@pytest.mark.usefixtures("graph_host_forbidden_boundaries", "graph_host_prepared_identity")
def test_graph_prepared_identity_publication(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                             algorithm: str) -> None:
    """Publish a producer-shaped identity through the public result verifier."""
    repository, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    config_file = repository / config_path
    document = tomllib.loads(config_file.read_text(encoding="utf-8"))
    document["graph_scaling"]["algorithm"] = algorithm
    config_file.write_text(_dump_fixture(document), encoding="utf-8")
    calls = 0

    def fake_run(command: list[str], **_kwargs: object) -> object:
        nonlocal calls
        calls += 1
        _write_fake_graph_worker_result(_fake_worker_inputs(command)[0], _fake_worker_inputs(command)[1], _fake_worker_inputs(command)[2], algorithm=algorithm)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    result = run_graph_scaling(config_path, output_root)
    identity = json.loads((result / "graph_identity.json").read_text(encoding="utf-8"))
    assert identity["prepared_extension"] == graph_scaling._graph_prepared_identity()
    assert json.loads((result / "status.json").read_text(encoding="utf-8"))["state"] == "completed"
    assert (result / "artifact_hashes.json").is_file()
    assert calls == 1


@pytest.mark.parametrize("route,damage", [
    ("reuse", "valid"),
    *((route, damage) for route in ("fresh", "reuse")
      for damage in ("missing", "extra_top", "extra_nested", "changed")),
])
@pytest.mark.usefixtures("graph_host_forbidden_boundaries", "graph_host_prepared_identity")
def test_graph_prepared_identity_rejection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                           route: str, damage: str) -> None:
    """Reject changed prepared identity on fresh publication and immutable reuse."""
    _, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    calls = 0

    def damage_identity(result: Path) -> None:
        path = result / "graph_identity.json"
        identity = json.loads(path.read_text(encoding="utf-8"))
        if damage == "missing":
            del identity["prepared_extension"]
        elif damage == "extra_top":
            identity["unexpected"] = "extra"
        elif damage == "extra_nested":
            identity["prepared_extension"]["unexpected"] = "extra"
        elif damage == "changed":
            identity["prepared_extension"]["binary_sha256"] = "a" * 64
        path.write_text(json.dumps(identity), encoding="utf-8")
        graph_scaling._write_artifact_hashes(result)

    def fake_run(command: list[str], **_kwargs: object) -> object:
        nonlocal calls
        calls += 1
        result = _fake_worker_inputs(command)[0]
        _write_fake_graph_worker_result(result, _fake_worker_inputs(command)[1], _fake_worker_inputs(command)[2])
        if route == "fresh":
            damage_identity(result)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    match = "malformed graph identity" if damage in {"missing", "extra_top"} else "identity does not match current execution identity"
    if route == "fresh":
        with pytest.raises(graph_scaling.ExistingResultError, match=match):
            run_graph_scaling(config_path, output_root)
    else:
        result = run_graph_scaling(config_path, output_root)
        if damage == "valid":
            assert run_graph_scaling(config_path, output_root) == result
        else:
            damage_identity(result)
            before = {p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()}
            with pytest.raises(graph_scaling.ExistingResultError, match=match):
                run_graph_scaling(config_path, output_root)
            assert {p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()} == before
    assert calls == 1


@pytest.mark.parametrize("algorithm", ["full_backward", "mask_after_backward", "graph_closed"])
@pytest.mark.parametrize("case", ["fresh_inapplicable", "reuse_inapplicable", "valid", "timing_error", "malformed_error"])
@pytest.mark.usefixtures("graph_host_forbidden_boundaries", "graph_host_prepared_identity")
def test_graph_completed_gpu_timing_applicability(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, algorithm: str, case: str) -> None:
    """Completed GPU timing checks agree with their recorded timing facts."""
    repository, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    config_file = repository / config_path
    document = tomllib.loads(config_file.read_text(encoding="utf-8"))
    document["graph_scaling"]["algorithm"] = algorithm
    config_file.write_text(_dump_fixture(document), encoding="utf-8")
    calls = 0

    def fake_run(command: list[str], **_kwargs: object) -> object:
        nonlocal calls
        calls += 1
        result = _fake_worker_inputs(command)[0]
        _write_fake_graph_worker_result(result, _fake_worker_inputs(command)[1], _fake_worker_inputs(command)[2], algorithm=algorithm)
        summary_path = result / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if case == "fresh_inapplicable":
            summary["checks"]["gpu_time"] = {"state": "not_applicable", "errors": []}
        if case in {"timing_error", "malformed_error"}:
            row_path = result / "steps.jsonl"
            row = json.loads(row_path.read_text(encoding="utf-8"))
            row["cuda_complete_step_ms"] = None
            row["section_gpu_ms"] = {name: None for name in graph_scaling.GRAPH_SCALING_SECTION_IDS}
            raw = {"cuda_complete_step_ms": "nan", **{f"section_gpu_ms.{name}": 0.5
                   for name in graph_scaling.GRAPH_SCALING_SECTION_IDS}}
            row["measurement_facts"]["gpu_time"] = raw
            row_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            summary["cuda_complete_step_ms_total"] = None
            summary["cuda_complete_step_ms_mean"] = None
            error = graph_scaling._graph_timing_error(0, raw)
            if case == "malformed_error":
                del error["message"]
            summary["checks"]["gpu_time"] = {"state": "error", "errors": [error]}
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        graph_scaling._write_artifact_hashes(result)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    if case in {"fresh_inapplicable", "malformed_error"}:
        match = "GPU timing check state does not match errors" if case == "fresh_inapplicable" else "check is malformed"
        with pytest.raises(graph_scaling.ExistingResultError, match=match):
            run_graph_scaling(config_path, output_root)
        assert calls == 1
        return
    result = run_graph_scaling(config_path, output_root)
    assert run_graph_scaling(config_path, output_root) == result
    if case == "reuse_inapplicable":
        summary_path = result / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["checks"]["gpu_time"] = {"state": "not_applicable", "errors": []}
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        graph_scaling._write_artifact_hashes(result)
        before = {p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()}
        with pytest.raises(graph_scaling.ExistingResultError, match="GPU timing check state does not match errors"):
            run_graph_scaling(config_path, output_root)
        assert {p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()} == before
    assert calls == 1


@pytest.mark.usefixtures("graph_host_forbidden_boundaries", "graph_host_prepared_identity")
def test_graph_host_prepared_identity_reuse_mismatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Reject a changed prepared identity without modifying an existing result."""
    _, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    calls = 0

    def fake_run(command: list[str], **_kwargs: object) -> object:
        nonlocal calls
        calls += 1
        _write_fake_graph_worker_result(_fake_worker_inputs(command)[0], _fake_worker_inputs(command)[1], _fake_worker_inputs(command)[2])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    result = run_graph_scaling(config_path, output_root)
    identity_path = result / "graph_identity.json"
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    identity["prepared_extension"]["binary_sha256"] = "a" * 64
    identity_path.write_text(json.dumps(identity), encoding="utf-8")
    graph_scaling._write_artifact_hashes(result)
    before = {p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()}
    with pytest.raises(graph_scaling.ExistingResultError, match="identity does not match current execution identity"):
        run_graph_scaling(config_path, output_root)
    assert calls == 1
    assert {p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()} == before


@pytest.mark.usefixtures("graph_host_prepared_identity")
def test_graph_timing_error_preserves_row_and_reopens_result(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A documented timing error keeps completed science and rejects malformed checks."""
    _, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    def fake_run(command: list[str], **_kwargs: object) -> object:
        result_dir = _fake_worker_inputs(command)[0]
        _write_fake_graph_worker_result(result_dir, _fake_worker_inputs(command)[1], _fake_worker_inputs(command)[2])
        row_path = result_dir / "steps.jsonl"
        row = json.loads(row_path.read_text(encoding="utf-8"))
        row["cuda_complete_step_ms"] = None
        row["section_gpu_ms"] = {name: None for name in graph_scaling.GRAPH_SCALING_SECTION_IDS}
        raw = {"cuda_complete_step_ms": "nan", **{f"section_gpu_ms.{name}": 0.5
               for name in graph_scaling.GRAPH_SCALING_SECTION_IDS}}
        row["measurement_facts"]["gpu_time"] = raw
        row_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        summary_path = result_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["cuda_complete_step_ms_total"] = None
        summary["cuda_complete_step_ms_mean"] = None
        summary["checks"]["gpu_time"] = {"state": "error", "errors": [graph_scaling._graph_timing_error(0, raw)]}
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        graph_scaling._write_artifact_hashes(result_dir)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    result = run_graph_scaling(config_path, output_root)
    row = json.loads((result / "steps.jsonl").read_text(encoding="utf-8"))
    assert row["loss"] == 1.0 and row["before_mask_digest"] == "e" * 64
    assert json.loads((result / "status.json").read_text(encoding="utf-8"))["state"] == "completed"
    assert run_graph_scaling(config_path, output_root) == result
    summary_path = result / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    del summary["checks"]["gpu_time"]["errors"][0]["message"]
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    graph_scaling._write_artifact_hashes(result)
    with pytest.raises(graph_scaling.ExistingResultError, match="check is malformed"):
        run_graph_scaling(config_path, output_root)


def _reference_graph_update(model: object, update_experts: set[int]) -> None:
    """Apply the two-operation reference update in test code only."""
    with torch.no_grad():
        for expert_id, expert in enumerate(model.experts):
            for parameter in expert.parameters():
                if parameter.grad is not None:
                    if expert_id in update_experts:
                        parameter.sub_(graph_scaling._LEARNING_RATE * parameter.grad)
                    parameter.grad = None


@pytest.fixture
def graph_host_boundaries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                          graph_host_forbidden_boundaries: None) -> tuple[object, dict[str, object], Path]:
    """Instrument the real harness on host tensors to test boundary ordering only."""
    state: dict[str, object] = {"events": [], "phase": "setup", "joins": 0, "fail_join": False,
                                "section": None, "running_record_counts": {}, "query_counts": {}}
    calls = state["events"]
    original_empty = torch.empty
    original_normal = torch.Tensor.normal_
    original_generator = torch.Generator
    original_model = graph_scaling._SixteenExpertModel
    original_snapshots = graph_scaling._GraphSnapshots
    original_digest = graph_scaling._update_tensor_digest
    original_persist = graph_scaling._persist_graph_step

    class Model(original_model):
        def to(self, device: str) -> "Model":
            assert device == "cuda"
            return self

    class Event:
        count = 0
        def __init__(self, **_kwargs: object) -> None:
            assert state["phase"] == "setup"
            self.index = Event.count
            Event.count += 1
            calls.append(("allocate_event", self.index))

        def record(self) -> None:
            calls.append(("record", self.index, state["phase"]))
            if state["phase"] == "running":
                boundary = self.index % 5
                counts = state["running_record_counts"]
                count = int(counts.get(self.index, 0)) + 1
                counts[self.index] = count
                section = graph_scaling.GRAPH_SCALING_SECTION_IDS
                state["section"] = {
                    (0, 1): section[0],
                    (1, 2): section[1],
                    (2, 2): section[2],
                    (3, 2): section[3],
                }.get((boundary, count))

        def elapsed_time(self, _end: object) -> float:
            assert state["phase"] == "stopped"
            calls.append(("query", self.index))
            counts = state["query_counts"]
            count = int(counts.get(self.index, 0)) + 1
            counts[self.index] = count
            return 4.0 if self.index % 5 == 0 and count == 1 else 1.0

    class Stream:
        def synchronize(self) -> None:
            state["joins"] += 1
            calls.append(("join", state["joins"]))
            if state["joins"] == 2 and state["fail_join"]:
                raise RuntimeError("injected final join failure")

    class Snapshots(original_snapshots):
        def __init__(self, *args: object, **kwargs: object) -> None:
            assert state["phase"] == "setup"
            calls.append(("allocate_snapshots",))
            super().__init__(*args, **kwargs)

        def stage_loss(self, *args: object) -> None:
            assert state["section"] == "loss"
            calls.append(("snapshot", "loss"))
            super().stage_loss(*args)

        def stage_gradients(self, *args: object) -> None:
            assert state["section"] == "backward"
            calls.append(("snapshot", "backward"))
            super().stage_gradients(*args)

        def stage_parameters(self, *args: object) -> None:
            assert state["section"] == "apply_update"
            calls.append(("snapshot", "apply_update"))
            super().stage_parameters(*args)

    class Guard:
        """Stand in for native device operations in host ordering checks."""

        def __init__(self, parameters: tuple[torch.Tensor, ...]) -> None:
            self.prepared_identity = {
                "binary_path": str(Path.cwd() / "temp" / "graph_host_fixture.pyd"),
                "binary_sha256": "1" * 64,
                "manifest_sha256": "2" * 64,
                "source_digest": "3" * 64,
                "toolchain_digest": "4" * 64,
                "build_identity_digest": "5" * 64,
            }
            self.status = torch.zeros((), dtype=torch.int32)
            self.failed_step = torch.full((), -1, dtype=torch.int32)
            self.completed_step = torch.full((), -1, dtype=torch.int32)

        def apply(self, model: object, loss: torch.Tensor, update_experts: set[int], step: int) -> None:
            _reference_graph_update(model, update_experts)
            self.completed_step.fill_(step)

    def clock() -> float:
        if state["phase"] == "setup":
            state["phase"] = "running"
            calls.append(("timer_start",))
            return 1.0
        assert state["joins"] == 2
        state["phase"] = "stopped"
        calls.append(("timer_stop",))
        return 2.0

    def empty(*args: object, **kwargs: object) -> torch.Tensor:
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return original_empty(*args, **kwargs)

    def normal(tensor: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        if state["phase"] == "running":
            index = sum(call[0] == "normal" for call in calls)
            calls.append(("normal", index // 2, "input" if index % 2 == 0 else "target"))
        return original_normal(tensor, *args, **kwargs)

    def digest(*args: object) -> None:
        assert state["phase"] == "stopped"
        calls.append(("digest",))
        original_digest(*args)

    def persist(*args: object) -> None:
        assert state["phase"] == "stopped"
        calls.append(("persist",))
        original_persist(*args)

    monkeypatch.setattr(graph_scaling, "_SixteenExpertModel", Model)
    monkeypatch.setattr(graph_scaling, "_GraphSnapshots", Snapshots)
    monkeypatch.setattr(graph_scaling, "_GraphGuard", Guard)
    monkeypatch.setattr(graph_scaling, "_update_tensor_digest", digest)
    monkeypatch.setattr(graph_scaling, "_persist_graph_step", persist)
    monkeypatch.setattr(graph_scaling.time, "perf_counter", clock)
    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.Tensor, "normal_", normal)
    monkeypatch.setattr(torch, "Generator", lambda **_kwargs: original_generator(device="cpu"))
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda *_args: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (10**9, 10**9))
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: Stream())
    config = SimpleNamespace(seed=0, active_fraction=0.125, algorithm="graph_closed", steps=2, batch_size=2)
    (tmp_path / "status.json").write_text(json.dumps({
        "format": "cat_status", "state": "running", "completed_global_step": -1,
        "failure_stage": None, "failed_section": None, "exception_type": None, "exception_message": None,
    }), encoding="utf-8")
    return config, state, tmp_path


def test_graph_harness_flushes_only_after_final_join(graph_host_boundaries: tuple[object, dict[str, object], Path]) -> None:
    """Allocation, snapshot sections, final join and output follow the required order."""
    config, state, result_dir = graph_host_boundaries
    summary = graph_scaling._run_harness(config, result_dir)["summary"]
    calls = state["events"]
    start = calls.index(("timer_start",))
    stop = calls.index(("timer_stop",))
    assert sum(call[0] == "allocate_event" for call in calls[:start]) == 10
    assert ("allocate_snapshots",) in calls[:start]
    assert calls[stop - 1] == ("join", 2)
    assert all(call[0] not in {"query", "digest", "persist", "join"} for call in calls[start:stop - 1])
    for step in range(2):
        complete_start = calls.index(("record", 5 * step, "running"))
        forward_start = complete_start
        forward_end = calls.index(("record", 5 * step + 1, "running"))
        first = calls.index(("normal", step, "input"))
        second = calls.index(("normal", step, "target"))
        assert complete_start < first < second < forward_end
        assert forward_start < first
    assert [call for call in calls if call[0] == "snapshot"] == [("snapshot", section) for _ in range(2)
               for section in ("loss", "backward", "apply_update")]
    rows = [json.loads(line) for line in (result_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    digest = hashlib.sha256()
    for row in rows:
        digest.update(json.dumps(row["selected_experts"]).encode("utf-8"))
    assert summary["active_schedule_digest"] == digest.hexdigest()
    assert summary["checks"]["gpu_time"]["state"] == "ok"
    assert summary["checks"]["flops"] == {"state": "ok", "errors": []}


def test_graph_harness_host_failure_joins_and_commits_only_confirmed_steps(
        graph_host_boundaries: tuple[object, dict[str, object], Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """A synchronous second-step failure is joined before committing the first step."""
    config, state, result_dir = graph_host_boundaries
    original = graph_scaling._selected_step
    count = 0
    def fail_second(*args: object, **kwargs: object) -> object:
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("injected host failure")
        return original(*args, **kwargs)
    monkeypatch.setattr(graph_scaling, "_selected_step", fail_second)
    with pytest.raises(RuntimeError, match="injected host failure"):
        graph_scaling._run_harness(config, result_dir)
    assert state["joins"] == 2
    assert json.loads((result_dir / "status.json").read_text(encoding="utf-8"))["completed_global_step"] == 0
    rows = (result_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 1
    assert json.loads(rows[0])["step_flops"] is not None


def test_graph_harness_join_failure_does_not_commit_unproven_steps(
        graph_host_boundaries: tuple[object, dict[str, object], Path]) -> None:
    """A failed final join leaves the previous committed prefix unchanged."""
    config, state, result_dir = graph_host_boundaries
    state["fail_join"] = True
    with pytest.raises(RuntimeError, match="injected final join failure"):
        graph_scaling._run_harness(config, result_dir)
    assert json.loads((result_dir / "status.json").read_text(encoding="utf-8"))["completed_global_step"] == -1
    assert not (result_dir / "steps.jsonl").exists()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("algorithm", ["full_backward", "mask_after_backward", "graph_closed"])
@pytest.mark.parametrize("all_active", [False, True])
def test_cuda_recorded_graph_values_and_event_placement(algorithm: str, all_active: bool) -> None:
    """Real CUDA snapshots match an independent step and sit inside recorded sections."""
    import copy

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    model = graph_scaling._SixteenExpertModel().to("cuda")
    reference = copy.deepcopy(model)
    inputs = torch.randn(2, 64, device="cuda")
    targets = torch.randn(2, 64, device="cuda")
    selected = tuple(range(16)) if all_active else (0, 1)
    executed = selected if algorithm == "graph_closed" else tuple(range(16))
    updated = tuple(range(16)) if algorithm == "full_backward" else selected
    loss = torch.nn.functional.mse_loss(reference.forward_experts(inputs, executed), targets)
    loss.backward()
    expected_gradients = [None if p.grad is None else p.grad.detach().clone() for p in reference.parameters()]
    _reference_graph_update(reference, set(updated))
    expected_parameters = [p.detach().clone() for p in reference.parameters()]
    trace: list[str] = []

    class Event:
        def __init__(self, name: str) -> None:
            self.name = name
            self.event = torch.cuda.Event(enable_timing=True)

        def record(self) -> None:
            trace.append(self.name)
            self.event.record()

    class Snapshots(graph_scaling._GraphSnapshots):
        def stage_loss(self, *args: object) -> None:
            trace.append("stage_loss")
            super().stage_loss(*args)

        def stage_gradients(self, *args: object) -> None:
            trace.append("stage_gradients")
            super().stage_gradients(*args)

        def stage_parameters(self, *args: object) -> None:
            trace.append("stage_parameters")
            super().stage_parameters(*args)

    snapshots = Snapshots(tuple(model.parameters()), steps=1, device="cuda")
    sections = {name: (Event(name + ":start"), Event(name + ":end"))
                for name in graph_scaling.GRAPH_SCALING_SECTION_IDS}
    complete = (Event("complete:start"), Event("complete:end"))
    complete[0].record()
    sections["forward"][0].record()
    if algorithm == "graph_closed":
        graph_scaling._selected_step(model, inputs, targets, selected, snapshots=snapshots, prepared_events=sections)
    else:
        graph_scaling._dense_step(model, inputs, targets, update_experts=updated, selected_experts=selected,
                                  snapshots=snapshots, prepared_events=sections)
    complete[1].record()
    torch.cuda.current_stream().synchronize()
    complete_ms = complete[0].event.elapsed_time(complete[1].event)
    section_ms = [start.event.elapsed_time(end.event) for start, end in sections.values()]
    assert math.isfinite(complete_ms) and complete_ms >= 0
    assert all(math.isfinite(value) and value >= 0 for value in section_ms)
    assert abs(complete_ms - sum(section_ms)) <= max(0.005, 0.01 * complete_ms)
    assert torch.equal(snapshots.losses[0], loss.detach())
    for index, expected in enumerate(expected_gradients):
        assert snapshots.gradient_present[0][index] == (expected is not None)
        if expected is not None:
            assert torch.equal(snapshots.gradients[index][0], expected)
        assert torch.equal(snapshots.parameters[index][0], expected_parameters[index])
    for section, stage in (("loss", "stage_loss"), ("backward", "stage_gradients"),
                           ("apply_update", "stage_parameters")):
        assert trace.index("complete:start") < trace.index(section + ":start") < trace.index(stage)
        assert trace.index(stage) < trace.index(section + ":end") < trace.index("complete:end")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_recorded_masked_premask_and_all_active_parity() -> None:
    """Staged dense gradients agree before masking and all-active stages agree."""
    import copy

    torch.manual_seed(83)
    original = graph_scaling._SixteenExpertModel().to("cuda")
    inputs = torch.randn(2, 64, device="cuda")
    targets = torch.randn(2, 64, device="cuda")
    def run(algorithm: str, selected: tuple[int, ...]) -> graph_scaling._GraphSnapshots:
        model = copy.deepcopy(original)
        snapshots = graph_scaling._GraphSnapshots(tuple(model.parameters()), steps=1, device="cuda")
        events = {name: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for name in graph_scaling.GRAPH_SCALING_SECTION_IDS}
        events["forward"][0].record()
        if algorithm == "graph_closed":
            graph_scaling._selected_step(model, inputs, targets, selected, snapshots=snapshots, prepared_events=events)
        else:
            updated = tuple(range(16)) if algorithm == "full_backward" else selected
            graph_scaling._dense_step(model, inputs, targets, update_experts=updated, selected_experts=selected,
                                      snapshots=snapshots, prepared_events=events)
        return snapshots
    full = run("full_backward", (0, 1))
    masked = run("mask_after_backward", (0, 1))
    all_active = [run(algorithm, tuple(range(16))) for algorithm in
                  ("full_backward", "mask_after_backward", "graph_closed")]
    torch.cuda.current_stream().synchronize()
    assert full.gradient_present == masked.gradient_present
    assert all(torch.equal(a, b) for a, b in zip(full.gradients, masked.gradients, strict=True))
    for snapshot in all_active[1:]:
        assert snapshot.gradient_present == all_active[0].gradient_present
        assert torch.equal(snapshot.losses, all_active[0].losses)
        assert all(torch.equal(a, b) for a, b in zip(snapshot.gradients, all_active[0].gradients, strict=True))
        assert all(torch.equal(a, b) for a, b in zip(snapshot.parameters, all_active[0].parameters, strict=True))


@pytest.mark.parametrize("case,match", [
    ("null_without_error", "timing errors do not match affected rows"),
    ("error_without_null", "timing errors do not match affected rows"),
    ("partial_null", "section_gpu_ms must be finite and non-negative"),
    ("error_with_total", "timing totals must be null"),
    ("raw_mismatch", "timing errors do not match raw facts"),
    ("incorrect_total", "timing totals do not match steps"),
    ("incorrect_mean", "timing totals do not match steps"),
])
@pytest.mark.usefixtures("graph_host_prepared_identity")
def test_public_graph_result_rejects_inconsistent_timing(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str, match: str) -> None:
    """The public result verifier rejects mismatched timing rows, errors and totals."""
    _, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    def fake_run(command: list[str], **_kwargs: object) -> object:
        result = _fake_worker_inputs(command)[0]
        _write_fake_graph_worker_result(result, _fake_worker_inputs(command)[1], _fake_worker_inputs(command)[2])
        row_path = result / "steps.jsonl"
        summary_path = result / "summary.json"
        row = json.loads(row_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        error = {"code": "graph_gpu_time_invalid", "global_step": 0, "field": "cuda_complete_step_ms",
                 "expected": "finite time", "observed": "nan", "message": "Timing failed."}
        if case in {"null_without_error", "error_with_total", "raw_mismatch"}:
            row["cuda_complete_step_ms"] = None
            row["section_gpu_ms"] = {name: None for name in graph_scaling.GRAPH_SCALING_SECTION_IDS}
            summary["cuda_complete_step_ms_total"] = None
            summary["cuda_complete_step_ms_mean"] = None
            row["measurement_facts"]["gpu_time"]["cuda_complete_step_ms"] = "nan"
        if case in {"error_without_null", "error_with_total", "raw_mismatch"}:
            selected_error = (graph_scaling._graph_timing_error(0, row["measurement_facts"]["gpu_time"])
                              if case in {"error_with_total", "raw_mismatch"} else error)
            if case == "raw_mismatch":
                selected_error["observed"]["section_gpu_ms.loss"] = 123.0
            summary["checks"]["gpu_time"] = {"state": "error", "errors": [selected_error]}
        if case == "partial_null":
            row["section_gpu_ms"]["loss"] = None
        if case == "error_with_total":
            summary["cuda_complete_step_ms_total"] = 2.0
        if case == "incorrect_total":
            summary["cuda_complete_step_ms_total"] = 3.0
        if case == "incorrect_mean":
            summary["cuda_complete_step_ms_mean"] = 3.0
        row_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        graph_scaling._write_artifact_hashes(result)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    with pytest.raises(graph_scaling.ExistingResultError, match=match):
        run_graph_scaling(config_path, output_root)


@pytest.mark.parametrize("section_sum,accepted", [(1.985, True), (2.015, True), (1.979, False), (2.021, False)])
def test_public_graph_result_uses_two_sided_timing_tolerance(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, section_sum: float, accepted: bool) -> None:
    """Completed result creation and reopening use the full two-sided tolerance."""
    _, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    def fake_run(command: list[str], **_kwargs: object) -> object:
        result = _fake_worker_inputs(command)[0]
        _write_fake_graph_worker_result(result, _fake_worker_inputs(command)[1], _fake_worker_inputs(command)[2])
        row_path = result / "steps.jsonl"
        row = json.loads(row_path.read_text(encoding="utf-8"))
        row["section_gpu_ms"] = {"forward": 0.5, "loss": 0.5, "backward": 0.5,
                                 "apply_update": section_sum - 1.5}
        row["measurement_facts"]["gpu_time"] = {"cuda_complete_step_ms": 2.0,
            **{f"section_gpu_ms.{name}": value for name, value in row["section_gpu_ms"].items()}}
        row_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        graph_scaling._write_artifact_hashes(result)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    if accepted:
        result = run_graph_scaling(config_path, output_root)
        summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
        assert summary["cuda_complete_step_ms_total"] == 2.0
        assert summary["cuda_complete_step_ms_mean"] == 2.0
        assert run_graph_scaling(config_path, output_root) == result
    else:
        with pytest.raises(graph_scaling.ExistingResultError, match="GPU timings do not reconcile"):
            run_graph_scaling(config_path, output_root)


@pytest.mark.parametrize("field", ["cuda_complete_step_ms", "section_gpu_ms.forward", "section_gpu_ms.loss",
                                    "section_gpu_ms.backward", "section_gpu_ms.apply_update"])
@pytest.mark.parametrize("failure", ["exception", "missing", "negative", "nan", "positive_infinity", "negative_infinity"])
def test_graph_timing_error_preserves_each_invalid_event(field: str, failure: str) -> None:
    """Each failed event leaves null times and retains every raw observation."""
    class Event:
        def __init__(self, value: float | Exception) -> None:
            self.value = value

        def elapsed_time(self, _other: object) -> float:
            if isinstance(self.value, Exception):
                raise self.value
            return self.value

    values = {"cuda_complete_step_ms": 4.0, **{f"section_gpu_ms.{name}": 1.0
              for name in graph_scaling.GRAPH_SCALING_SECTION_IDS}}
    invalid = {"exception": RuntimeError("unavailable"), "negative": -1.0, "nan": float("nan"),
               "positive_infinity": float("inf"), "negative_infinity": float("-inf")}
    pairs = {name: (Event(value), Event(0.0)) for name, value in values.items()}
    if failure == "missing":
        pairs[field] = None
    else:
        pairs[field] = (Event(invalid[failure]), Event(0.0))
    sections = {name: pairs[f"section_gpu_ms.{name}"] for name in graph_scaling.GRAPH_SCALING_SECTION_IDS}
    complete, durations, errors = graph_scaling._collect_graph_timing(5, pairs["cuda_complete_step_ms"], sections)
    assert complete is None and all(value is None for value in durations.values())
    assert len(errors) == 1 and errors[0]["global_step"] == 5
    observed = errors[0]["observed"]
    for name, expected in values.items():
        if name != field:
            assert observed[name] == expected
    expected_invalid = {"exception": "RuntimeError: unavailable", "missing": "ValueError: event pair is missing",
                        "negative": -1.0, "nan": "nan", "positive_infinity": "inf", "negative_infinity": "-inf"}
    assert observed[field] == expected_invalid[failure]


@pytest.mark.parametrize("difference", [-1, 0, 1])
def test_graph_harness_preflight_memory_boundaries(
        graph_host_boundaries: tuple[object, dict[str, object], Path], monkeypatch: pytest.MonkeyPatch,
        difference: int) -> None:
    """Payload preflight rejects insufficient memory before allocations or timed work."""
    config, state, result_dir = graph_host_boundaries
    model = graph_scaling._SixteenExpertModel()
    parameter_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    required = config.steps * (4 + 2 * parameter_bytes) + 4 * config.batch_size * (64 + 64) + parameter_bytes + 12
    available = required + difference
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (available, available))
    if difference < 0:
        with pytest.raises(RuntimeError, match=f"requires {required} bytes, available {available} bytes"):
            graph_scaling._run_harness(config, result_dir)
        assert state["phase"] == "setup"
        assert not any(call[0] in {"allocate_snapshots", "allocate_event", "timer_start"} for call in state["events"])
    else:
        summary = graph_scaling._run_harness(config, result_dir)["summary"]
        assert summary["steps"] == 2
        assert ("allocate_snapshots",) in state["events"]
        assert ("timer_start",) in state["events"]


def test_graph_harness_allocation_failure_reports_preflight_bytes(
        graph_host_boundaries: tuple[object, dict[str, object], Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """Allocation failure after sufficient memory preflight remains explicit and untimed."""
    config, state, result_dir = graph_host_boundaries
    model = graph_scaling._SixteenExpertModel()
    parameter_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    required = config.steps * (4 + 2 * parameter_bytes) + 4 * config.batch_size * (64 + 64) + parameter_bytes + 12
    available = required + 1
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (available, available))
    def fail_allocation(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("allocation failed")
    monkeypatch.setattr(graph_scaling, "_GraphSnapshots", fail_allocation)
    with pytest.raises(RuntimeError, match=f"allocation failed for {required} bytes; available {available} bytes"):
        graph_scaling._run_harness(config, result_dir)
    assert state["phase"] == "setup"
    assert not any(call[0] in {"allocate_event", "timer_start"} for call in state["events"])


@pytest.mark.parametrize("batch", [1, 7])
@pytest.mark.parametrize("executed", [1, 2, 4, 16])
def test_graph_flops_report_declared_tanh_gelu_cost(batch: int, executed: int) -> None:
    """The graph ledger reports the declared tanh GELU costs and reconciles them."""
    ledger = graph_scaling._graph_flop_ledger(batch_size=batch, executed_experts=executed, updated_experts=executed)
    assert ledger.operation_flops["mse_backward"] == 3 * batch * 64
    assert ledger.operation_flops["expert_mean_backward"] == executed * batch * 64
    assert ledger.operation_flops["gelu_forward"] == 9 * batch * 128 * executed
    assert ledger.operation_flops["gelu_backward"] == 11 * batch * 128 * executed
    assert all(value is not None for value in ledger.section_flops.values())
    assert ledger.step_flops == sum(ledger.section_flops.values())


def test_graph_flops_reject_int64_overflow() -> None:
    """Known FLOP operations cannot overflow the int64 measurement contract."""
    with pytest.raises(OverflowError):
        graph_scaling._graph_flop_ledger(batch_size=2**63, executed_experts=1, updated_experts=1)


def test_graph_flop_error_and_gpu_error_remain_independent_on_reopen(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                                   request: pytest.FixtureRequest) -> None:
    """Completed rows preserve known FLOPs and science with both measurement errors."""
    _, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    def fake_run(command: list[str], **_kwargs: object) -> object:
        result = _fake_worker_inputs(command)[0]
        _write_fake_graph_worker_result(result, _fake_worker_inputs(command)[1], _fake_worker_inputs(command)[2])
        row_path = result / "steps.jsonl"
        row = json.loads(row_path.read_text(encoding="utf-8"))
        row["cuda_complete_step_ms"] = None
        row["section_gpu_ms"] = {name: None for name in graph_scaling.GRAPH_SCALING_SECTION_IDS}
        raw = {"cuda_complete_step_ms": "nan", **{f"section_gpu_ms.{name}": 0.5
               for name in graph_scaling.GRAPH_SCALING_SECTION_IDS}}
        row["measurement_facts"]["gpu_time"] = raw
        row_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        summary_path = result / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["cuda_complete_step_ms_total"] = None
        summary["cuda_complete_step_ms_mean"] = None
        summary["checks"]["gpu_time"] = {"state": "error", "errors": [graph_scaling._graph_timing_error(0, raw)]}
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        graph_scaling._write_artifact_hashes(result)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    result = run_graph_scaling(config_path, output_root)
    row = json.loads((result / "steps.jsonl").read_text(encoding="utf-8"))
    summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
    assert row["loss"] == 1.0 and row["before_mask_digest"] == "e" * 64
    assert row["operation_flops"]["mse_backward"] == 3 * 2 * 64
    assert row["operation_flops"]["expert_mean_backward"] == 2 * 2 * 64
    assert row["step_flops"] is not None and summary["calculated_flops"] == row["step_flops"]
    assert summary["checks"]["gpu_time"]["state"] == "error"
    assert summary["checks"]["flops"] == {"state": "ok", "errors": []}
    assert json.loads((result / "status.json").read_text(encoding="utf-8"))["state"] == "completed"
    assert run_graph_scaling(config_path, output_root) == result
    host_config, _, host_result = request.getfixturevalue("graph_host_boundaries")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    produced = graph_scaling._run_harness(host_config, host_result)["summary"]
    assert produced["format_version"] == "cat_graph_scaling_summary_v1"
    actual_checks = produced["execution_checks"]
    saved_checks = summary["execution_checks"]
    assert set(actual_checks) == set(saved_checks)
    assert saved_checks["cuda_available"] is True
    assert actual_checks["cuda_available"] is False
    assert {key: value for key, value in actual_checks.items() if key != "cuda_available"} == {
        key: value for key, value in saved_checks.items() if key != "cuda_available"
    }
    for name in ("quality", "memory", "resources"):
        assert produced["checks"][name] == {"state": "not_applicable", "errors": []}


@pytest.mark.parametrize("case,match", [
    ("wrong_total", "FLOP evidence does not match confirmed rows"),
    ("wrong_component", "graph steps FLOPs do not reconcile"),
    ("numeric_gelu", "graph steps FLOPs do not reconcile"),
    ("numeric_section", "graph steps FLOPs do not reconcile"),
])
def test_graph_flop_error_rejects_inconsistent_public_result(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str, match: str) -> None:
    """A completed result requires factual components and reconciled FLOPs."""
    _, config_path, output_root = _graph_scaling_test_repo(monkeypatch, tmp_path)
    def fake_run(command: list[str], **_kwargs: object) -> object:
        result = _fake_worker_inputs(command)[0]
        _write_fake_graph_worker_result(result, _fake_worker_inputs(command)[1], _fake_worker_inputs(command)[2])
        row_path = result / "steps.jsonl"
        summary_path = result / "summary.json"
        row = json.loads(row_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if case == "wrong_total":
            summary["calculated_flops"] = 0
        elif case == "wrong_component":
            row["operation_flops"]["mse_backward"] += 1
        elif case == "numeric_gelu":
            row["operation_flops"]["gelu_forward"] = 0
        else:
            row["section_flops"]["forward"] = 0
        row_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        graph_scaling._write_artifact_hashes(result)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(graph_scaling, "run_bounded", fake_run)
    with pytest.raises(graph_scaling.ExistingResultError, match=match):
        run_graph_scaling(config_path, output_root)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("algorithm", ["full_backward", "mask_after_backward", "graph_closed"])
def test_cuda_graph_step_reports_known_adjoint_flops(algorithm: str) -> None:
    """Actual graph steps report the selected execution's known adjoint counts."""
    model = _model()
    inputs, targets = _batch()
    selected = (0, 1)
    step = {"full_backward": graph_scaling.full_backward_step,
            "mask_after_backward": graph_scaling.mask_after_backward_step,
            "graph_closed": graph_scaling.graph_closed_step}[algorithm]
    result = step(model, inputs, targets, selected)
    executed = 2 if algorithm == "graph_closed" else 16
    assert result.operation_flops["mse_backward"] == 3 * 2 * 64
    assert result.operation_flops["expert_mean_backward"] == executed * 2 * 64
    assert result.step_flops is not None


@pytest.mark.skipif(__import__("os").name != "nt", reason="requires Windows extended paths")
def test_graph_worker_long_path_preserves_failed_prefix(
        graph_host_boundaries: tuple[object, dict[str, object], Path], monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """A failed worker retains and verifies committed rows on a long path."""
    import os
    from experiments.outputs import _os_path

    _, _, root = graph_host_boundaries
    result = root / ("result_" + "z" * 100)
    os.makedirs(_os_path(result))
    safe_result = Path(_os_path(result))
    (safe_result / "status.json").write_bytes((root / "status.json").read_bytes())
    document = tomllib.loads((FIXTURE_ROOT / "graph_closed.toml").read_text(encoding="utf-8"))
    document["graph_scaling"]["steps"] = 2
    resolved = result / "resolved.toml"
    (safe_result / "resolved.toml").write_text(_dump_fixture(document), encoding="utf-8")
    assert len(str(result / "steps.jsonl")) > 260
    config = graph_scaling.load_graph_scaling_config(resolved)
    monkeypatch.setattr(graph_scaling, "_require_cuda", lambda: None)
    original = graph_scaling._selected_step
    calls = 0

    def fail_second(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected long-path step failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(graph_scaling, "_selected_step", fail_second)
    with pytest.raises(RuntimeError, match="injected long-path step failure"):
        graph_scaling._run_graph_scaling_worker(
                resolved_path=resolved, result_dir=result,
                expected_resolved_sha256=graph_scaling._sha256_file(resolved), source_config="configs/graph.toml",
                )
    assert graph_scaling._committed_graph_prefix(result, config.algorithm) == 0
    graph_scaling._verify_graph_failure_output(result_dir=result, config=config)


@pytest.mark.parametrize("timing_invalid", [False, True])
def test_graph_worker_failure_preserves_committed_measurement_facts(
        graph_host_boundaries: tuple[object, dict[str, object], Path], monkeypatch: pytest.MonkeyPatch,
        timing_invalid: bool) -> None:
    """A joined failure retains row facts and a matching confirmed-prefix summary."""
    config, _state, result_dir = graph_host_boundaries
    resolved = result_dir / "resolved.toml"
    document = tomllib.loads((FIXTURE_ROOT / "graph_closed.toml").read_text(encoding="utf-8"))
    document["graph_scaling"]["steps"] = 2
    resolved.write_text(_dump_fixture(document), encoding="utf-8")
    config = graph_scaling.load_graph_scaling_config(resolved)
    monkeypatch.setattr(graph_scaling, "_require_cuda", lambda: None)
    original_step = graph_scaling._selected_step
    count = 0
    def fail_second(*args: object, **kwargs: object) -> object:
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("second step failed")
        return original_step(*args, **kwargs)
    monkeypatch.setattr(graph_scaling, "_selected_step", fail_second)
    if timing_invalid:
        original_collect = graph_scaling._collect_graph_timing
        class BadEvent:
            def elapsed_time(self, _other: object) -> float:
                raise RuntimeError("event unavailable")
        def collect(step: int, pair: tuple[object, object], sections: dict[str, object]) -> object:
            return original_collect(step, (BadEvent(), pair[1]), sections)
        monkeypatch.setattr(graph_scaling, "_collect_graph_timing", collect)
    with pytest.raises(RuntimeError, match="second step failed"):
        graph_scaling._run_graph_scaling_worker(resolved_path=resolved, result_dir=result_dir,
                                               expected_resolved_sha256=graph_scaling._sha256_file(resolved),
                                               source_config="configs/graph.toml")
    status = json.loads((result_dir / "status.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (result_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = json.loads((result_dir / "summary.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed" and status["completed_global_step"] == 0
    assert len(rows) == 1 and rows[0]["loss"] >= 0 and len(rows[0]["parameter_digest"]) == 64
    assert rows[0]["measurement_facts"]["flops"] is None
    assert summary["summary_scope"] == "confirmed_prefix" and summary["completed_steps"] == 1
    assert summary["steps"] == 2 and summary["calculated_flops"] == rows[0]["step_flops"]
    assert summary["checks"]["flops"] == {"state": "ok", "errors": []}
    assert summary["checks"]["wall_time"]["state"] == "error"
    assert summary["checks"]["gpu_time"]["state"] == ("error" if timing_invalid else "ok")
    assert all(summary[name] is None for name in ("input_digest", "target_digest", "active_schedule_digest",
                                                  "final_parameter_digest", "wall_time_seconds"))
    if timing_invalid:
        assert "event unavailable" in rows[0]["measurement_facts"]["gpu_time"]["cuda_complete_step_ms"]
        assert summary["cuda_complete_step_ms_total"] is None
        assert summary["checks"]["gpu_time"]["errors"][0]["observed"] == rows[0]["measurement_facts"]["gpu_time"]
    else:
        assert summary["cuda_complete_step_ms_total"] == 4.0
    graph_scaling._verify_graph_failure_output(result_dir=result_dir, config=config)
    summary_path = result_dir / "summary.json"
    original_bytes = summary_path.read_bytes()
    original = original_bytes.decode("utf-8")
    try:
        _assert_graph_failure_check_contract(result_dir, config)
        for field, value in (("completed_steps", 2), ("steps", 3), ("summary_scope", "complete"),
                             ("input_digest", "f" * 64), ("wall_time_seconds", 1.0)):
            bad = json.loads(original)
            bad[field] = value
            summary_path.write_text(json.dumps(bad), encoding="utf-8")
            with pytest.raises(graph_scaling.ExistingResultError):
                graph_scaling._verify_graph_failure_output(result_dir=result_dir, config=config)
        bad = json.loads(original)
        bad["checks"]["flops"] = {"state": "error", "errors": [graph_scaling._graph_flop_error(1)]}
        summary_path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(graph_scaling.ExistingResultError, match="FLOP evidence"):
            graph_scaling._verify_graph_failure_output(result_dir=result_dir, config=config)
        summary_path.unlink()
        with pytest.raises(graph_scaling.ExistingResultError, match="lacks prefix summary"):
            graph_scaling._verify_graph_failure_output(result_dir=result_dir, config=config)
    finally:
        summary_path.write_bytes(original_bytes)


@pytest.mark.parametrize("failure,expected_boundary", [("write", 0), ("flush", 0), ("fsync", 0),
                                                        ("status_before", 0), ("status_after", 1)])
def test_graph_worker_classifies_post_join_output_failure(
        graph_host_boundaries: tuple[object, dict[str, object], Path], monkeypatch: pytest.MonkeyPatch,
        failure: str, expected_boundary: int) -> None:
    """Worker output failures retain the actual committed boundary and raw row facts."""
    _, state, result = graph_host_boundaries
    document = tomllib.loads((FIXTURE_ROOT / "graph_closed.toml").read_text(encoding="utf-8"))
    document["graph_scaling"]["steps"] = 2
    resolved = result / "resolved.toml"
    resolved.write_text(_dump_fixture(document), encoding="utf-8")
    config = graph_scaling.load_graph_scaling_config(resolved)
    monkeypatch.setattr(graph_scaling, "_require_cuda", lambda: None)
    original_open = Path.open
    original_fsync = graph_scaling.os.fsync
    original_atomic = graph_scaling.write_json_atomic
    seen = {"writes": 0, "fd": None, "injections": 0}
    class Stream:
        def __init__(self, wrapped: object) -> None:
            self.wrapped = wrapped
        def __enter__(self) -> "Stream":
            self.wrapped.__enter__()
            return self
        def __exit__(self, *args: object) -> object:
            return self.wrapped.__exit__(*args)
        def write(self, value: str) -> int:
            seen["writes"] += 1
            if failure == "write" and seen["writes"] == 2:
                self.wrapped.write(value[:20])
                raise OSError("injected output failure")
            return self.wrapped.write(value)
        def flush(self) -> None:
            self.wrapped.flush()
            if failure == "flush" and seen["writes"] == 2:
                raise OSError("injected output failure")
        def fileno(self) -> int:
            seen["fd"] = self.wrapped.fileno()
            return seen["fd"]
    def open_file(path: Path, *args: object, **kwargs: object) -> object:
        stream = original_open(path, *args, **kwargs)
        if Path(_normal_path_text(str(path))) == result / "steps.jsonl" and args and args[0] == "a":
            return Stream(stream)
        return stream
    def fsync(fd: int) -> None:
        if failure == "fsync" and seen["writes"] == 2 and fd == seen["fd"] and not seen["injections"]:
            seen["injections"] += 1
            raise OSError("injected output failure")
        original_fsync(fd)
    def atomic(path: Path, payload: object) -> None:
        if (failure in {"status_before", "status_after"} and path.name == "status.json"
                and payload["state"] == "running" and payload["completed_global_step"] == 1):
            if failure == "status_after":
                original_atomic(path, payload)
            raise OSError("injected output failure")
        original_atomic(path, payload)
    monkeypatch.setattr(Path, "open", open_file)
    monkeypatch.setattr(graph_scaling.os, "fsync", fsync)
    monkeypatch.setattr(graph_scaling, "write_json_atomic", atomic)
    with pytest.raises(OSError, match="injected output failure"):
        graph_scaling._run_graph_scaling_worker(resolved_path=resolved, result_dir=result,
            expected_resolved_sha256=graph_scaling._sha256_file(resolved), source_config="configs/graph.toml")
    status = json.loads((result / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed" and status["failure_stage"] == "output"
    assert status["completed_global_step"] == expected_boundary
    rows = (result / "steps.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 2
    assert json.loads(rows[0])["measurement_facts"]["flops"] is None
    summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
    assert summary["completed_steps"] == expected_boundary + 1
    assert summary["summary_scope"] == "confirmed_prefix"
    assert all(summary[name] is None for name in ("input_digest", "target_digest", "active_schedule_digest",
                                                   "final_parameter_digest"))
    if expected_boundary == 1:
        assert summary["wall_time_seconds"] == 1.0
        assert summary["checks"]["wall_time"] == {"state": "ok", "errors": []}
    else:
        assert summary["wall_time_seconds"] is None
        assert "joined interval" in summary["checks"]["wall_time"]["errors"][0]["message"]
    if failure == "fsync":
        assert seen["injections"] == 1
    assert state["joins"] == 2
    graph_scaling._verify_graph_failure_output(result_dir=result, config=config)
    _assert_graph_failure_check_contract(result, config)
    with pytest.raises(graph_scaling.ExistingResultError):
        graph_scaling._verify_graph_scaling_worker_result(
            result_dir=result, expected_resolved_sha256=graph_scaling._sha256_file(resolved))
    summary_path = result / "summary.json"
    original_summary = summary_path.read_text(encoding="utf-8")
    bad = json.loads(original_summary)
    bad["wall_time_seconds"] = None if expected_boundary == 1 else 1.0
    summary_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(graph_scaling.ExistingResultError, match="wall time check"):
        graph_scaling._verify_graph_failure_output(result_dir=result, config=config)
    if expected_boundary == 1:
        unavailable = json.loads(original_summary)
        unavailable["wall_time_seconds"] = None
        error = {"code": "prefix_wall_time_unavailable", "global_step": 2, "field": "wall_time_seconds",
                 "expected": "complete successful trajectory", "observed": None,
                 "message": "Elapsed interval was unavailable."}
        unavailable["checks"]["wall_time"] = {"state": "error", "errors": [error]}
        summary_path.write_text(json.dumps(unavailable), encoding="utf-8")
        graph_scaling._verify_graph_failure_output(result_dir=result, config=config)
        unavailable["checks"]["wall_time"]["errors"][0]["observed"] = 1.0
        summary_path.write_text(json.dumps(unavailable), encoding="utf-8")
        with pytest.raises(graph_scaling.ExistingResultError, match="wall time check"):
            graph_scaling._verify_graph_failure_output(result_dir=result, config=config)
    summary_path.write_text(original_summary, encoding="utf-8")


@pytest.mark.parametrize("failure", ["summary_write", "flush_after_training", "join", "identity_after_summary"])
def test_graph_worker_preserves_primary_failure_and_actual_outputs(
        graph_host_boundaries: tuple[object, dict[str, object], Path], monkeypatch: pytest.MonkeyPatch,
        failure: str) -> None:
    """Worker failure reports the actual stage and preserves the files already committed."""
    _, state, result = graph_host_boundaries
    document = tomllib.loads((FIXTURE_ROOT / "graph_closed.toml").read_text(encoding="utf-8"))
    document["graph_scaling"]["steps"] = 2
    resolved = result / "resolved.toml"
    resolved.write_text(_dump_fixture(document), encoding="utf-8")
    config = graph_scaling.load_graph_scaling_config(resolved)
    monkeypatch.setattr(graph_scaling, "_require_cuda", lambda: None)
    if failure in {"summary_write", "flush_after_training"}:
        original_step = graph_scaling._selected_step
        count = 0
        def fail_second(*args: object, **kwargs: object) -> object:
            nonlocal count
            count += 1
            if count == 2:
                raise RuntimeError("primary training failure")
            return original_step(*args, **kwargs)
        monkeypatch.setattr(graph_scaling, "_selected_step", fail_second)
    if failure == "summary_write":
        original_write = graph_scaling.write_json_atomic
        def fail_summary(path: Path, value: object) -> None:
            if path.name == "summary.json":
                raise OSError("injected summary failure")
            original_write(path, value)
        monkeypatch.setattr(graph_scaling, "write_json_atomic", fail_summary)
    elif failure == "flush_after_training":
        original_persist = graph_scaling._persist_graph_step
        def fail_after_persist(*args: object) -> None:
            original_persist(*args)
            raise OSError("injected salvage failure")
        monkeypatch.setattr(graph_scaling, "_persist_graph_step", fail_after_persist)
    elif failure == "join":
        state["fail_join"] = True
    else:
        def fail_identity(**_kwargs: object) -> object:
            raise OSError("injected identity failure")
        monkeypatch.setattr(graph_scaling, "_graph_identity", fail_identity)
    match = {"summary_write": "primary training failure", "flush_after_training": "primary training failure",
             "join": "injected final join failure", "identity_after_summary": "injected identity failure"}[failure]
    with pytest.raises((RuntimeError, OSError), match=match) as captured:
        graph_scaling._run_graph_scaling_worker(resolved_path=resolved, result_dir=result,
            expected_resolved_sha256=graph_scaling._sha256_file(resolved), source_config="configs/graph.toml")
    status = json.loads((result / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert status["failure_stage"] == ("output" if failure == "identity_after_summary" else "training")
    assert status["completed_global_step"] == (-1 if failure == "join" else 1 if failure == "identity_after_summary" else 0)
    if failure in {"summary_write", "join"}:
        assert not (result / "summary.json").exists()
    else:
        summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
        assert summary["summary_scope"] == "confirmed_prefix"
        graph_scaling._verify_graph_failure_output(result_dir=result, config=config)
        _assert_graph_failure_check_contract(result, config)
    if failure in {"summary_write", "flush_after_training"}:
        assert any("failure" in note for note in captured.value.__notes__)


def _assert_graph_failure_check_contract(result: Path, config: object) -> None:
    """Reject invented checks and errors for a real worker failure result."""
    summary_path = result / "summary.json"
    original = summary_path.read_text(encoding="utf-8")
    pristine = json.loads(original)
    count = pristine["completed_steps"]
    row = json.loads((result / "steps.jsonl").read_text(encoding="utf-8").splitlines()[0])
    def reject(mutated: dict[str, object]) -> None:
        summary_path.write_text(json.dumps(mutated), encoding="utf-8")
        with pytest.raises(graph_scaling.ExistingResultError):
            graph_scaling._verify_graph_failure_output(result_dir=result, config=config)
    for category in ("quality", "memory", "resources"):
        for step in (None, 0, count):
            mutated = json.loads(original)
            if step is None:
                mutated["checks"][category] = {"state": "ok", "errors": []}
            else:
                error = graph_scaling._graph_flop_error(step)
                mutated["checks"][category] = {"state": "error", "errors": [error]}
            reject(mutated)
    if pristine["summary_scope"] == "complete":
        mutated = json.loads(original)
        mutated["checks"]["wall_time"] = {"state": "error", "errors": [graph_scaling._graph_flop_error(0)]}
        reject(mutated)
        mutated = json.loads(original)
        mutated["wall_time_seconds"] = None
        reject(mutated)
    elif pristine["checks"]["wall_time"]["state"] == "error":
        for field, value in (("field", "unrelated"), ("expected", "unrelated"),
                             ("global_step", -1), ("global_step", count + 1)):
            mutated = json.loads(original)
            mutated["checks"]["wall_time"]["errors"][0][field] = value
            reject(mutated)
    for category in ("gpu_time", "flops"):
        valid_errors = pristine["checks"][category]["errors"]
        if valid_errors:
            for step in (-1, count, count + 1):
                mutated = json.loads(original)
                mutated["checks"][category]["errors"][0]["global_step"] = step
                reject(mutated)
            mutated = json.loads(original)
            mutated["checks"][category]["errors"].append(mutated["checks"][category]["errors"][0])
            reject(mutated)
            mutated = json.loads(original)
            mutated["checks"][category] = {"state": "ok", "errors": []}
            reject(mutated)
            if category == "gpu_time":
                mutated = json.loads(original)
                mutated["checks"][category]["errors"][0]["observed"]["section_gpu_ms.loss"] = 123.0
                reject(mutated)
        else:
            mutated = json.loads(original)
            error = graph_scaling._graph_timing_error(0, row["measurement_facts"]["gpu_time"])
            mutated["checks"][category] = {"state": "error", "errors": [error]}
            reject(mutated)
    summary_path.write_text(original, encoding="utf-8")
    graph_scaling._verify_graph_failure_output(result_dir=result, config=config)
