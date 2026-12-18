"""Exercise vision result I/O with real long Windows paths on the host."""

from __future__ import annotations

import os
import json
import builtins
import hashlib
import inspect
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from experiments import outputs, runner
from experiments import training
from experiments.config import load_toml, resolve_extends, serialize_resolved_toml_utf8, validate_resolved_config
from experiments.workloads import _reference, scientific_snapshot_writer
from experiments.workloads import cifar10, fashion_mnist, mnist
from tests.experiments.test_training_sections import _Workload, _recorder


@pytest.fixture
def long_result(tmp_path: Path) -> Path:
    """Create a real result directory with long absolute input and index paths."""

    if os.name != "nt":
        pytest.skip("requires Windows extended-length paths")
    result = tmp_path / ("long_result_" + "a" * 140)
    os.makedirs(outputs._os_path(result))
    assert len(str(result / "resolved.toml")) > 260
    assert len(str(result / "snapshots" / "index.json")) > 260
    return result


def test_worker_reads_real_long_resolved_input_before_cuda(
    long_result: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate real worker input before a sentinel stops telemetry and CUDA work."""

    source = Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml")
    document = resolve_extends(source, load_toml(source))
    resolved = long_result / "resolved.toml"
    outputs.write_atomic(resolved, serialize_resolved_toml_utf8(document))
    outputs.write_ordinary_status(long_result, outputs.initial_ordinary_status())
    observed: list[tuple[Any, ...]] = []

    class ReachedMetadata(Exception):
        """Stop before metadata accesses GPU telemetry."""

    def stop(config: Any, result_dir: Path, status: Any, bindings: Any) -> None:
        observed.append((config, result_dir, status, bindings))
        raise ReachedMetadata

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("worker reached a GPU-sensitive downstream call")

    monkeypatch.setattr(runner, "_ordinary_terminal_metadata", stop)
    monkeypatch.setattr(outputs, "_collect_gpu_runtime_context", forbidden)
    monkeypatch.setattr(_reference, "seed_process", forbidden)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", forbidden)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", forbidden)
    monkeypatch.setattr(runner, "_build_workload", forbidden)
    with pytest.raises(ReachedMetadata):
        runner.run_worker(resolved_toml=resolved, result_dir=long_result,
                          evidence_mode="canonical", source_config=source)
    assert len(observed) == 1
    config, result_dir, status, bindings = observed[0]
    assert config.raw == document
    assert config.source_config == source
    assert result_dir == long_result
    assert status == outputs.initial_ordinary_status()
    assert bindings == {}


@pytest.mark.parametrize("case", ["mismatch", "missing_toml", "malformed_toml",
                                  "missing_status", "malformed_status"])
def test_worker_rejects_invalid_long_input_before_metadata(
    long_result: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    """Keep invalid worker inputs from reaching metadata or modifying the result."""

    source = Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml")
    document = resolve_extends(source, load_toml(source))
    resolved = long_result / "resolved.toml"
    if case != "missing_toml":
        data = b"invalid = [\n" if case == "malformed_toml" else serialize_resolved_toml_utf8(document)
        outputs.write_atomic(resolved, data)
    if case == "malformed_status":
        outputs.write_atomic(long_result / "status.json", b"{invalid")
    elif case != "missing_status":
        outputs.write_ordinary_status(long_result, outputs.initial_ordinary_status())
    if case == "mismatch":
        resolved = long_result / "other.toml"
    before = {name: open(outputs._os_path(long_result / name), "rb").read()
              for name in ("status.json", "resolved.toml")
              if os.path.isfile(outputs._os_path(long_result / name))}

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("invalid worker input reached downstream setup")

    for name in ("_ordinary_terminal_metadata", "_diagnostic_terminal_metadata",
                 "_preflight_lowrank_memory_fit", "_preflight_native_cuda_runtime", "_build_workload"):
        monkeypatch.setattr(runner, name, forbidden)
    monkeypatch.setattr(outputs, "_collect_gpu_runtime_context", forbidden)
    monkeypatch.setattr(_reference, "seed_process", forbidden)
    expected = {
        "mismatch": (runner.ConfigError, "worker resolved_toml"),
        "missing_toml": (runner.ConfigError, "config file does not exist"),
        "malformed_toml": (runner.ConfigError, "invalid TOML"),
        "missing_status": (outputs.ExistingResultError, "missing required status.json"),
        "malformed_status": (json.JSONDecodeError, "Expecting property name"),
    }
    error, message = expected[case]
    with pytest.raises(error, match=message):
        runner.run_worker(resolved_toml=resolved, result_dir=long_result,
                          evidence_mode="canonical", source_config=source)
    after = {name: open(outputs._os_path(long_result / name), "rb").read()
             for name in ("status.json", "resolved.toml")
             if os.path.isfile(outputs._os_path(long_result / name))}
    assert after == before


@pytest.mark.parametrize("long_path", [False, True])
@pytest.mark.parametrize("case", ["ordinary", "diagnostic", "missing", "malformed", "invalid"])
def test_status_reader_and_worker_errors(
    tmp_path: Path, long_result: Path, long_path: bool, case: str,
) -> None:
    """Keep status errors and diagnostic-only status distinct at both path lengths."""

    root = long_result if long_path else tmp_path
    path = root / "status.json"
    if case == "ordinary":
        outputs.write_ordinary_status(root, outputs.initial_ordinary_status())
    elif case == "diagnostic":
        payload = {"format": "cat_status", "state": "completed", "completed_global_step": -1,
                   "failure_stage": None, "failed_section": None,
                   "exception_type": None, "exception_message": None}
        outputs.write_json_atomic(path, payload)
    elif case == "malformed":
        outputs.write_atomic(path, b"{invalid")
    elif case == "invalid":
        outputs.write_atomic(path, b"{}")
    before = None
    if case != "missing":
        with open(outputs._os_path(path), "rb") as stream:
            before = stream.read()
    if case in {"ordinary", "diagnostic"}:
        assert isinstance(outputs.load_diagnostic_status(root), outputs.DiagnosticResultStatus)
        status = runner._verify_worker_resolved_input(root / "resolved.toml", root)
        expected = outputs.OrdinaryResultStatus if case == "ordinary" else outputs.DiagnosticResultStatus
        assert isinstance(status, expected)
    elif case == "missing":
        for reader in (outputs.load_diagnostic_status,
                       lambda directory: runner._verify_worker_resolved_input(directory / "resolved.toml", directory)):
            with pytest.raises(outputs.ExistingResultError, match="missing required status.json") as error:
                reader(root)
            assert isinstance(error.value.__cause__, FileNotFoundError)
    elif case == "malformed":
        for reader in (outputs.load_diagnostic_status,
                       lambda directory: runner._verify_worker_resolved_input(directory / "resolved.toml", directory)):
            with pytest.raises(json.JSONDecodeError):
                reader(root)
    else:
        with pytest.raises(outputs.ExistingResultError, match="invalid status.json schema keys") as error:
            runner._verify_worker_resolved_input(root / "resolved.toml", root)
        assert isinstance(error.value.__cause__, outputs.ExistingResultError)
        with pytest.raises(outputs.ExistingResultError, match="invalid status.json schema keys"):
            outputs.load_diagnostic_status(root)
    if before is not None:
        with open(outputs._os_path(path), "rb") as stream:
            assert stream.read() == before
    else:
        assert not os.path.exists(outputs._os_path(path))


@pytest.mark.parametrize("long_path", [False, True])
def test_status_read_permission_error_is_not_retried(
    tmp_path: Path, long_result: Path, long_path: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Propagate the original status read error without running either validator."""

    root = long_result if long_path else tmp_path
    outputs.write_ordinary_status(root, outputs.initial_ordinary_status())
    original_open = builtins.open
    failure = PermissionError("status read denied")

    def deny(path: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(path, (str, os.PathLike)) and os.path.basename(os.fspath(path)) == "status.json":
            raise failure
        return original_open(path, *args, **kwargs)

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("status validation ran after read failure")

    monkeypatch.setattr(builtins, "open", deny)
    for name in ("_validate_ordinary_status_payload", "_validate_diagnostic_status_payload"):
        monkeypatch.setattr(outputs, name, forbidden)
        monkeypatch.setattr(runner, name, forbidden, raising=False)
    for reader in (outputs.load_diagnostic_status,
                   lambda directory: runner._verify_worker_resolved_input(directory / "resolved.toml", directory)):
        with pytest.raises(PermissionError) as error:
            reader(root)
        assert error.value is failure


def test_status_validator_environment_error_is_not_retried(
    long_result: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve an environmental validator failure without diagnostic fallback."""

    outputs.write_ordinary_status(long_result, outputs.initial_ordinary_status())
    failure = outputs.ExistingResultError("cannot validate status")
    failure.__cause__ = ImportError("recording unavailable")

    def fail(*args: Any, **kwargs: Any) -> None:
        raise failure

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("diagnostic validation followed an environment failure")

    monkeypatch.setattr(outputs, "_validate_ordinary_status_payload", fail)
    monkeypatch.setattr(outputs, "_validate_diagnostic_status_payload", forbidden)
    monkeypatch.setattr(runner, "_validate_ordinary_status_payload", fail, raising=False)
    monkeypatch.setattr(runner, "_validate_diagnostic_status_payload", forbidden, raising=False)
    with pytest.raises(outputs.ExistingResultError) as error:
        runner._verify_worker_resolved_input(long_result / "resolved.toml", long_result)
    assert error.value is failure
    assert isinstance(error.value.__cause__, ImportError)


@pytest.mark.parametrize("case", ["missing", "malformed"])
def test_status_read_or_parse_failure_skips_validators(
    long_result: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    """Do not interpret unreadable status as a different status type."""

    if case == "malformed":
        outputs.write_atomic(long_result / "status.json", b"{invalid")

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("status validation ran after read or parse failure")

    for name in ("_validate_ordinary_status_payload", "_validate_diagnostic_status_payload"):
        monkeypatch.setattr(outputs, name, forbidden)
        monkeypatch.setattr(runner, name, forbidden, raising=False)
    error = outputs.ExistingResultError if case == "missing" else json.JSONDecodeError
    with pytest.raises(error):
        runner._verify_worker_resolved_input(long_result / "resolved.toml", long_result)


@pytest.mark.parametrize("family,prefix", [("linear_mnist", "mnist_linear"),
                                           ("fashion_linear", "fashion_linear"),
                                           ("cifar10_resnet18", "cifar10_resnet18")])
def test_two_real_snapshots_and_completions_on_long_path(
    long_result: Path, monkeypatch: pytest.MonkeyPatch, family: str, prefix: str,
) -> None:
    """Write two snapshots and record each completion on the real long path."""

    source = Path("configs/test-suite") / family / "baseline_torch/experiment.toml"
    document = resolve_extends(source, load_toml(source))
    config = validate_resolved_config(document, source_config=source)
    model = torch.nn.Linear(1, 1, bias=False)
    writer = scientific_snapshot_writer(config=config, model=model, planned_optimizer_steps=4,
                                        name_prefix=prefix, evaluation_role_prefix=f"{prefix}_checkpoint")
    recorder = _recorder(long_result, event_capacity=4, config=config)
    for step in (2, 4):
        with torch.no_grad():
            model.weight.fill_(step)
        entry = writer(result_dir=long_result, global_step=step, epoch=f"epoch_{step // 2}",
                       resolved_toml_sha256="a" * 64, cumulative_training_wall_time_seconds=1.0)
        recorder._last_flushed_completed_step = step
        recorder.record_snapshot_completion(entry, completed_global_step=step,
                                            checkpoint_id=f"epoch_{step // 2}",
                                            cumulative_training_wall_time_seconds=float(step),
                                            checkpoint_artifact_completion_elapsed_seconds=0.1,
                                            runtime=None)
    with open(outputs._os_path(long_result / "snapshots" / "index.json"), encoding="utf-8") as stream:
        rows = json.load(stream)["snapshots"]
    assert [row["step"] for row in rows] == [2, 4]
    assert set(training._snapshot_completion_rows(long_result)) == {(2, "epoch_1"), (4, "epoch_2")}
    assert set(training._snapshot_index_rows(long_result)) == {row["path"] for row in rows}
    assert runner._confirmed_snapshot_prefix_or_none(long_result, RuntimeError()) == 4
    assert recorder._snapshot_provenance_updates()["heldout_snapshot_index"]["snapshot_count"] == 2
    for row in rows:
        path = long_result / row["path"]
        assert len(str(path)) > 260
        assert os.stat(outputs._os_path(path)).st_size == row["byte_length"]
        assert outputs.sha256_file(path) == row["sha256"]
        with open(outputs._os_path(path), "rb") as stream:
            payload = torch.load(stream, map_location="cpu", weights_only=False)
        assert payload["model_state"]["weight"].item() == row["step"]
    module, constructor = {
        "linear_mnist": (mnist, mnist._mnist_checkpoint_evaluator),
        "fashion_linear": (fashion_mnist, fashion_mnist._fashion_mnist_checkpoint_evaluator),
        "cifar10_resnet18": (cifar10, cifar10._cifar10_checkpoint_evaluator),
    }[family]
    monkeypatch.setattr(module, "_evaluate", lambda current, *_: {
        "validation_accuracy": 0.5, "validation_cross_entropy": float(current.weight.item())})
    with torch.no_grad():
        model.weight.fill_(9)
    model.eval()
    workload = SimpleNamespace(model=model, evaluation_loader=None, train_loader=[0, 1])
    evaluator = constructor(config=config, workload=workload, schedule={2: "epoch_1", 4: "epoch_2"})
    metadata = SimpleNamespace(provenance={"resolved_toml_sha256": "a" * 64})
    result = evaluator(result_dir=long_result, terminal_metadata=metadata, completed_steps=4)
    assert [row["checkpoint_validation_cross_entropy"] for row in result["_checkpoint_metric_rows"]] == [2, 4]
    assert model.weight.item() == 9 and not model.training


def test_reserve_long_result_once(long_result: Path) -> None:
    """Reserve a long result directory without replacing an existing directory."""

    destination = long_result / "experiment__0123456789abcdef"
    assert outputs.reserve_result_directory(destination) == destination
    with pytest.raises(outputs.ExistingResultError):
        outputs.reserve_result_directory(destination)


def test_long_result_containment_and_reuse(long_result: Path) -> None:
    """Validate a completed result through real containment and reuse checks."""
    from experiments.workloads import vision_config_steps_per_epoch

    source = Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml")
    document = deepcopy(resolve_extends(source, load_toml(source)))
    document["training"]["max_steps"] = 1
    document["data"]["subset"] = {"train_examples": 257, "val_examples": 2,
                                  "selection": "first_after_seeded_shuffle"}
    config = validate_resolved_config(document, source_config=source)
    assert vision_config_steps_per_epoch(config) == 2
    required = runner._ordinary_required_artifacts_for_config(config)
    assert "snapshots/" not in required and "snapshots/index.json" not in required
    outputs.write_atomic(long_result / "resolved.toml", serialize_resolved_toml_utf8(document))
    digest = outputs.sha256_file(long_result / "resolved.toml")
    workload = _Workload(planned_steps=1)
    workload.model = torch.nn.Linear(1, 1)
    workload.train_loader = range(2)
    workload.evaluation_loader = ()
    mnist._with_mnist_checkpoints(config, workload, name_prefix=config.use_case.protocol_id)
    metadata = outputs.OrdinaryTerminalMetadata(
        status=outputs.initial_ordinary_status(), seed=0, device="cuda",
        provenance={"format_version": "cat_provenance_v1", "source_config": source.as_posix(),
                    "execution_identity": {"test": "host"}, "resolved_toml_sha256": digest},
    )
    recorder = _recorder(long_result, event_capacity=runner._ordinary_event_capacity(config, workload),
                         workload=workload, config=config)
    training.run_training(workload=workload, batches=[0], recorder=recorder, terminal_metadata=metadata,
                          planned_steps=1, snapshot_after_steps=workload.snapshot_after_steps,
                          snapshot_writer=workload.snapshot_writer)
    status = outputs.load_ordinary_status(long_result)
    assert status.state == "completed" and status.completed_global_step == 0
    with open(outputs._os_path(long_result / "steps.jsonl"), encoding="utf-8") as stream:
        steps = [json.loads(line) for line in stream]
    with open(outputs._os_path(long_result / "metrics.jsonl"), encoding="utf-8") as stream:
        metrics = [json.loads(line) for line in stream]
    assert [row["global_step"] for row in steps] == [0]
    assert metrics[-1]["row_type"] == "step_diagnostic" and metrics[-1]["completed_global_step"] == 1
    assert "checkpoint_id" not in metrics[-1]
    assert metrics[-1]["model_state_sha256"] == outputs._state_digest(workload.model.state_dict())
    assert all(len(str(long_result / name)) > 260 for name in required)
    def result_bytes() -> dict[str, bytes]:
        """Read every actual result file through the long-path boundary."""
        result = {}
        for name in outputs._actual_relative_files(long_result):
            with open(outputs._os_path(long_result / name), "rb") as stream:
                result[name] = stream.read()
        return result
    before = result_bytes()
    for _ in range(2):
        runner._preflight_vision_result_containment(long_result, required_artifacts=required)
        assert outputs.verify_ordinary_reusable_or_block(
            long_result, expected_digest=digest, expected_execution_identity={"test": "host"},
            required_artifacts=required,
        ) == long_result
        assert result_bytes() == before


@pytest.mark.parametrize("family", ["linear_mnist", "fashion_linear", "cifar10_resnet18"])
def test_long_snapshot_result_fresh_and_reuse(
    long_result: Path, monkeypatch: pytest.MonkeyPatch, family: str,
) -> None:
    """Verify actual snapshot evidence on both parent result paths."""
    source = Path("configs/test-suite") / family / "baseline_torch/experiment.toml"
    document = deepcopy(resolve_extends(source, load_toml(source)))
    document["data"]["subset"] = {"train_examples": document["data"]["batch_size"] + 1,
                                  "val_examples": 2, "selection": "first_after_seeded_shuffle"}
    identity = None
    execution = {"test": "host"}
    if family != "cifar10_resnet18":
        dataset = "FashionMNIST" if family == "fashion_linear" else "MNIST"
        data_root, identity = _long_vision_prepared(long_result.parent, dataset)
        document["data"]["root"] = data_root.relative_to(runner.REPO_ROOT).as_posix()
        document["data"]["prepared_manifest"] = (data_root / "manifest.json").relative_to(runner.REPO_ROOT).as_posix()
        execution["prepared_data_manifest_sha256"] = identity["manifest_sha256"]
    else:
        from tests.experiments.test_cifar_loaded_data_identity import _prepared_cifar
        data_root = long_result.parent / ("prepared_cifar_" + "c" * 120)
        identity = _prepared_cifar(data_root, type("CifarFixture", (), {}))
        document["data"]["root"] = data_root.relative_to(runner.REPO_ROOT).as_posix()
        document["data"]["prepared_manifest"] = (data_root / "manifest.json").relative_to(runner.REPO_ROOT).as_posix()
        execution["prepared_data_manifest_sha256"] = identity["manifest_sha256"]
    document["training"].update(max_steps=4, validation_max_batches=0)
    config = validate_resolved_config(document, source_config=source)
    result = long_result / "result"
    module = {"linear_mnist": mnist, "fashion_linear": fashion_mnist,
              "cifar10_resnet18": cifar10}[family]
    monkeypatch.setattr(runner, "load_toml", lambda *_: document)
    monkeypatch.setattr(runner, "resolve_extends", lambda *args: args[1])
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda *_: long_result)
    monkeypatch.setattr(runner, "_run_result_path", lambda *_, **__: result)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_: execution)
    monkeypatch.setattr(module, "_evaluate", lambda model, *_: {
        "validation_accuracy": 0.5, "validation_cross_entropy": float(model.weight.item())})
    order: list[str] = []
    for name in ("_preflight_vision_result_containment", "verify_ordinary_reusable_or_block",
                 "_validate_vision_snapshot_index"):
        original = getattr(runner, name)

        def record(*args: Any, _name: str = name, _original: Any = original, **kwargs: Any) -> Any:
            order.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(runner, name, record)
    launches: list[int] = []

    def worker(**kwargs: Any) -> None:
        launches.append(1)
        workload = _Workload(planned_steps=4)
        workload.model = torch.nn.Linear(1, 1, bias=False)
        workload.train_loader = range(2)
        workload.evaluation_loader = ()
        previous_update = workload.apply_update

        def update(selection: Any, exact: Any, estimate: Any, *, step: int) -> Any:
            with torch.no_grad():
                workload.model.weight.fill_(step + 1)
            return previous_update(selection, exact, estimate, step=step)

        workload.apply_update = update
        workload.evaluator = lambda: {"validation_accuracy": 0.5,
                                      "validation_cross_entropy": float(workload.model.weight.item())}
        if module is mnist:
            mnist._with_mnist_checkpoints(config, workload, name_prefix=config.use_case.protocol_id)
        elif module is fashion_mnist:
            fashion_mnist._with_fashion_mnist_checkpoints(config, workload, name_prefix=config.use_case.protocol_id)
        else:
            cifar10._with_cifar10_checkpoints(config, workload)
        digest = outputs.sha256_file(result / "resolved.toml")
        metadata = outputs.OrdinaryTerminalMetadata(
            status=outputs.load_ordinary_status(result), seed=config.experiment.seed, device="cuda",
            provenance={"format_version": "cat_provenance_v1", "resolved_toml_sha256": digest,
                        "source_config": source.as_posix(), "execution_identity": execution,
                        **({"vision_raw_data_identity": identity} if identity is not None else {}),
                        "result_path": result.relative_to(runner.REPO_ROOT).as_posix()})
        capacity = runner._ordinary_event_capacity(config, workload)
        recorder = _recorder(result, event_capacity=capacity, workload=workload, config=config)
        training.run_training(workload=workload, batches=list(range(4)), recorder=recorder,
                              terminal_metadata=metadata, planned_steps=4,
                              snapshot_after_steps=workload.snapshot_after_steps,
                              snapshot_writer=workload.snapshot_writer)

    monkeypatch.setattr(runner, "launch_fresh_worker", worker)
    assert runner.run_experiment(source, long_result) == result
    assert len(str(result / "snapshots" / "index.json")) > 260
    with open(outputs._os_path(result / "snapshots" / "index.json"), encoding="utf-8") as stream:
        rows = json.load(stream)["snapshots"]
    assert [row["step"] for row in rows] == [2, 4]
    for row in rows:
        path = result / row["path"]
        assert os.stat(outputs._os_path(path)).st_size == row["byte_length"]
        assert outputs.sha256_file(path) == row["sha256"]
        with open(outputs._os_path(path), "rb") as stream:
            payload = torch.load(stream, map_location="cpu", weights_only=False)
        assert payload["model_state"]["weight"].item() == row["step"]
    before = {name: outputs.sha256_file(result / name) for name in outputs._actual_relative_files(result)}
    assert runner.run_experiment(source, long_result) == result
    assert launches == [1]
    assert before == {name: outputs.sha256_file(result / name) for name in outputs._actual_relative_files(result)}
    assert order == ["_preflight_vision_result_containment", "verify_ordinary_reusable_or_block",
                     "_validate_vision_snapshot_index"] * 2


@pytest.mark.parametrize("exists", [False, True])
def test_heldout_evaluator_long_snapshot_boundary(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exists: bool,
        ) -> None:
    """Check the public held-out snapshot existence boundary without device work."""
    from experiments.errors import DataError

    directory = tmp_path / ("heldout_" + "b" * 140)
    os.makedirs(outputs._os_path(directory))
    snapshot = directory / "snapshot.pt"
    index = directory / "index.json"
    assert len(str(snapshot)) > 260
    if exists:
        with open(outputs._os_path(snapshot), "xb") as stream:
            stream.write(b"fixture snapshot")
    config = SimpleNamespace(use_case=SimpleNamespace(name="heldout_linear_mnist",
                                                     protocol_id="heldout_linear_mnist"))
    checks: list[Path] = []
    cuda_checks: list[bool] = []
    original = mnist.path_is_file
    def check(path: Path) -> bool:
        """Forward and record the exact existence check."""
        checks.append(path)
        return original(path)
    def cuda_available() -> bool:
        """Allow only the subsequent loader sentinel to be reached."""
        cuda_checks.append(True)
        return True
    class ReachedProducer(Exception):
        """Stop before the producer is loaded or device work begins."""
    def producer(received_config: Any, received_snapshot: Path,
                 received_index: Path, digest: str) -> None:
        """Verify the evaluator forwards the original binding."""
        assert received_config is config
        assert (received_snapshot, received_index, digest) == (snapshot, index, "digest")
        raise ReachedProducer
    monkeypatch.setattr(mnist, "path_is_file", check)
    monkeypatch.setattr(torch.cuda, "is_available", cuda_available)
    monkeypatch.setattr(mnist, "_load_and_verify_producer", producer)
    if exists:
        with pytest.raises(ReachedProducer):
            mnist.evaluate_heldout_linear_mnist(config, str(snapshot), str(index), "digest")
        assert cuda_checks == [True]
    else:
        with pytest.raises(DataError, match="^heldout snapshot missing$"):
            mnist.evaluate_heldout_linear_mnist(config, str(snapshot), str(index), "digest")
        assert cuda_checks == []
    assert checks == [snapshot]


def _long_vision_prepared(tmp_path: Path, dataset: str) -> tuple[Path, dict[str, Any]]:
    """Copy an authenticated small prepared fixture to a real long path."""
    from tests.experiments.test_vision_loaded_data_identity import _prepared

    short = tmp_path / "source"
    identity = _prepared(short, dataset, train_count=2, test_count=1)
    destination = tmp_path / ("prepared_" + "c" * 140)
    os.makedirs(outputs._os_path(destination))
    for relative in (*identity["raw_sha256"], f"{dataset}/provenance.json", "manifest.json"):
        source = short / relative
        target = destination / relative
        os.makedirs(outputs._os_path(target.parent), exist_ok=True)
        with open(outputs._os_path(source), "rb") as src, open(outputs._os_path(target), "xb") as dst:
            dst.write(src.read())
        assert len(str(target)) > 260
    return destination, identity


@pytest.mark.parametrize("dataset", ["MNIST", "FashionMNIST", "CIFAR10"])
@pytest.mark.parametrize("damage", ["none", "dataset", "manifest_digest", "raw_digest", "metadata", "alternate"])
def test_identity_long_prepared_files(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset: str, damage: str,
        ) -> None:
    """Check real prepared metadata and raw identity at long Windows paths."""
    from cat.common import CATConfigurationError
    from experiments.errors import ConfigError

    if dataset == "CIFAR10":
        root = tmp_path / ("prepared_" + "c" * 140)
        os.makedirs(outputs._os_path(root / dataset))
        paths = [*(f"cifar-10-batches-py/data_batch_{i}" for i in range(1, 6)),
                 "cifar-10-batches-py/test_batch", "cifar-10-batches-py/batches.meta"]
        raw = {name: "a" * 64 for name in paths}
        prepared = {"dataset": "cifar10", "torchvision_version": "fixture", "downloaded_file_digests": raw}
        relative = f"{dataset}/provenance.json"
        with open(outputs._os_path(root / relative), "xb") as stream:
            stream.write(json.dumps(prepared).encode("utf-8"))
        document = {"datasets": [{"name": "cifar10", "relative_paths": [*paths, relative],
                                   "sha256": {**raw, relative: "b" * 64}}]}
        with open(outputs._os_path(root / "manifest.json"), "xb") as stream:
            stream.write(json.dumps(document).encode("utf-8"))
        identity = None
    else:
        root, identity = _long_vision_prepared(tmp_path, dataset)
    manifest = root / "manifest.json"
    provenance = root / dataset / "provenance.json"
    with open(outputs._os_path(manifest), "rb") as stream:
        manifest_bytes = stream.read()
    with open(outputs._os_path(provenance), "rb") as stream:
        provenance_bytes = stream.read()
    data = SimpleNamespace(dataset=dataset, root=str(root), prepared_manifest=str(manifest))
    config = SimpleNamespace(data=data)
    converted: list[Path] = []
    original = runner._os_path
    def convert(path: Path) -> Any:
        """Record conversion without changing the filesystem boundary."""
        converted.append(path)
        return original(path)
    monkeypatch.setattr(runner, "_os_path", convert)
    monkeypatch.setattr(runner.importlib.metadata, "version", lambda _name: "fixture")
    try:
        if damage in {"dataset", "metadata"}:
            prepared = json.loads(provenance_bytes)
            prepared["dataset" if damage == "dataset" else "downloaded_file_digests"] = "invalid"
            with open(outputs._os_path(provenance), "wb") as stream:
                stream.write(json.dumps(prepared).encode("utf-8"))
        elif damage == "alternate" or (dataset == "CIFAR10" and damage == "manifest_digest"):
            document = json.loads(manifest_bytes)
            if damage == "alternate":
                document["datasets"][0]["relative_paths"][-1] = "alternate.json"
            else:
                first = next(iter(raw))
                document["datasets"][0]["sha256"][first] = "0" * 64
            with open(outputs._os_path(manifest), "wb") as stream:
                stream.write(json.dumps(document).encode("utf-8"))
        elif dataset == "CIFAR10" and damage == "raw_digest":
            prepared = json.loads(provenance_bytes)
            prepared["downloaded_file_digests"][next(iter(raw))] = "0" * 64
            with open(outputs._os_path(provenance), "wb") as stream:
                stream.write(json.dumps(prepared).encode("utf-8"))
        if damage in {"dataset", "metadata", "alternate"} or (dataset == "CIFAR10" and damage in {"manifest_digest", "raw_digest"}):
            with pytest.raises(ConfigError, match="prepared-data"):
                runner._ordinary_vision_data_provenance(config)
        else:
            facts = runner._ordinary_vision_data_provenance(config)
            assert facts["torchvision_version"] == "fixture"
        assert manifest in converted
        if damage == "alternate":
            assert provenance not in converted
        else:
            assert provenance in converted
        if identity is not None:
            if damage == "none":
                assert mnist._verify_vision_raw_data(config, dataset) == identity
            elif damage == "manifest_digest":
                with pytest.raises(CATConfigurationError):
                    mnist._verify_vision_raw_data(config, dataset, manifest_sha256="0" * 64)
            elif damage == "raw_digest":
                raw_path = root / next(iter(identity["raw_sha256"]))
                with open(outputs._os_path(raw_path), "r+b") as stream:
                    saved = stream.read(1)
                    stream.seek(0)
                    stream.write(bytes([saved[0] ^ 1]))
                    stream.flush()
                    try:
                        with pytest.raises(CATConfigurationError):
                            mnist._verify_vision_raw_data(config, dataset)
                    finally:
                        stream.seek(0)
                        stream.write(saved)
            elif damage in {"dataset", "metadata", "alternate"}:
                with pytest.raises(CATConfigurationError):
                    mnist._verify_vision_raw_data(config, dataset)
    finally:
        with open(outputs._os_path(manifest), "wb") as stream:
            stream.write(manifest_bytes)
        with open(outputs._os_path(provenance), "wb") as stream:
            stream.write(provenance_bytes)


@pytest.mark.parametrize("dataset", ["MNIST", "FashionMNIST"])
@pytest.mark.parametrize("mismatch", [False, True])
def test_identity_long_result_reuse(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset: str, mismatch: bool,
        ) -> None:
    """Check actual loaded identity against provenance on a long result path."""
    root, identity = _long_vision_prepared(tmp_path, dataset)
    result = tmp_path / ("result_" + "d" * 140)
    os.makedirs(outputs._os_path(result))
    provenance = result / "provenance.json"
    assert len(str(provenance)) > 260
    stored = deepcopy(identity)
    if mismatch:
        stored["dataset"] = "wrong"
    with open(outputs._os_path(provenance), "xb") as stream:
        stream.write(json.dumps({"vision_raw_data_identity": stored}).encode("utf-8"))
    config = SimpleNamespace(data=SimpleNamespace(dataset=dataset, root=str(root),
                                                  prepared_manifest=str(root / "manifest.json")))
    paths: list[Path] = []
    original = runner._os_path
    def convert(path: Path) -> Any:
        """Forward the actual long-path conversion."""
        paths.append(path)
        return original(path)
    monkeypatch.setattr(runner, "_os_path", convert)
    execution = {"prepared_data_manifest_sha256": identity["manifest_sha256"]}
    if mismatch:
        with pytest.raises(outputs.ExistingResultError, match="ordinary vision loaded-data identity is invalid"):
            runner._verify_ordinary_vision_loaded_identity(result, config, execution)
    else:
        runner._verify_ordinary_vision_loaded_identity(result, config, execution)
    assert provenance in paths


@pytest.mark.parametrize("dataset", ["MNIST", "FashionMNIST"])
def test_execution_identity_long_prepared_manifest(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset: str,
        ) -> None:
    """Collect a real long prepared-manifest digest and handle a missing manifest."""
    from cat.common import CATConfigurationError

    root, identity = _long_vision_prepared(tmp_path, dataset)
    manifest = root / "manifest.json"
    relative = manifest.relative_to(runner.REPO_ROOT).as_posix()
    calls: list[list[str]] = []
    def git(args: list[str], **kwargs: Any) -> Any:
        """Return fixed Git output for the two allowed read-only vectors."""
        assert kwargs == {"cwd": runner.REPO_ROOT, "check": True, "capture_output": True, "text": True, "timeout": 5}
        assert args in (["git", "rev-parse", "HEAD"], ["git", "status", "--porcelain=v2", "--untracked-files=no"])
        calls.append(args)
        return SimpleNamespace(stdout="fixture\n" if args[1] == "rev-parse" else "")
    monkeypatch.setattr(subprocess, "run", git)
    monkeypatch.setattr(outputs, "_collect_gpu_runtime_context", lambda: {"availability": "unavailable"})
    native = {"native_binary_sha256": None, "native_manifest_sha256": None, "native_build_identity_digest": None}
    monkeypatch.setattr(outputs, "_prepared_native_identity", lambda _root: native)
    checks: list[Path] = []
    hashes: list[Path] = []
    original_check, original_hash = outputs._path_is_file, outputs.sha256_file
    def check(path: Path) -> bool:
        """Forward the collector's file check."""
        checks.append(path)
        return original_check(path)
    def digest(path: Path) -> str:
        """Forward the collector's hash operation."""
        hashes.append(path)
        return original_hash(path)
    monkeypatch.setattr(outputs, "_path_is_file", check)
    monkeypatch.setattr(outputs, "sha256_file", digest)
    result = outputs.collect_ordinary_execution_identity(repo_root=runner.REPO_ROOT,
                                                         config={"data": {"prepared_manifest": relative}})
    assert result["prepared_data_manifest_sha256"] == identity["manifest_sha256"]
    assert manifest in checks and manifest in hashes
    assert all(result[name] is None for name in native)
    assert result["gpu_runtime_context"]["availability"] == "unavailable"
    assert calls == [["git", "rev-parse", "HEAD"], ["git", "status", "--porcelain=v2", "--untracked-files=no"]]
    missing = root / "missing-manifest.json"
    missing_result = outputs.collect_ordinary_execution_identity(
        repo_root=runner.REPO_ROOT,
        config={"data": {"prepared_manifest": missing.relative_to(runner.REPO_ROOT).as_posix()}},
    )
    assert missing_result["prepared_data_manifest_sha256"] is None
    assert missing in checks and missing not in hashes
    config = SimpleNamespace(data=SimpleNamespace(root=str(root), prepared_manifest=str(missing)))
    with pytest.raises(CATConfigurationError) as error:
        mnist._verify_vision_raw_data(config, dataset)
    assert isinstance(error.value.__cause__, FileNotFoundError)


@pytest.mark.parametrize("dataset", ["MNIST", "FashionMNIST"])
@pytest.mark.parametrize("exists", [False, True])
def test_long_vision_loader_manifest_gates(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset: str, exists: bool,
        ) -> None:
    """Exercise both real loader existence gates without loading dataset tensors."""
    from torchvision import datasets

    root, identity = _long_vision_prepared(tmp_path, dataset)
    manifest = root / ("manifest.json" if exists else "missing-manifest.json")
    config = SimpleNamespace(data=SimpleNamespace(root=str(root), prepared_manifest=str(manifest)),
                             experiment=SimpleNamespace(seed=0))
    checks: list[Path] = []
    original = mnist.path_is_file
    def check(path: Path) -> bool:
        """Forward the actual manifest existence check."""
        checks.append(path)
        return original(path)
    class ReachedData(Exception):
        """Stop before a real dataset is loaded."""
    def verify(received_config: Any, received_dataset: str) -> None:
        """Check the ordinary loader reached the verifier."""
        assert received_config is config and received_dataset == dataset
        raise ReachedData
    def construct(*args: Any, **kwargs: Any) -> None:
        """Stop held-out construction before real dataset loading."""
        assert kwargs["root"] == str(root)
        raise ReachedData
    monkeypatch.setattr(mnist, "path_is_file", check)
    monkeypatch.setattr(mnist, "_verify_vision_raw_data", verify)
    monkeypatch.setattr(datasets, "MNIST", construct)
    error = ReachedData if exists else FileNotFoundError
    with pytest.raises(error):
        mnist.build_linear_image_data(config, dataset_name=dataset)
    with pytest.raises(error):
        mnist._mnist_train_dataset(config, vision_raw_data_identity=identity)
    assert checks == [manifest, manifest]


def _long_heldout_producer(tmp_path: Path, missing: str | None = None) -> tuple[Any, Path, dict[str, Any]]:
    """Create a bound producer with authentic CPU snapshot bytes at a long path."""
    from tests.workloads.test_heldout_producer_identity import _producer_evidence

    prepared, identity = _long_vision_prepared(tmp_path, "MNIST")
    short = tmp_path / "producer_source"
    short.mkdir()
    consumer, snapshot, payload = _producer_evidence(short)
    producer = snapshot.parent.parent
    resolved = producer / "resolved.toml"
    text = resolved.read_text(encoding="utf-8")
    text = text.replace(short.relative_to(runner.REPO_ROOT).as_posix(),
                        prepared.relative_to(runner.REPO_ROOT).as_posix())
    resolved.write_text(text, encoding="utf-8")
    resolved_digest = outputs.sha256_file(resolved)
    payload["producer_resolved_toml_sha256"] = resolved_digest
    torch.save(payload, snapshot)
    index_path = snapshot.parent / "index.json"
    index = json.loads(index_path.read_bytes())
    index["resolved_toml_sha256"] = resolved_digest
    row = index["snapshots"][0]
    row["step"] = row["completed_optimizer_steps"]
    row["sha256"] = outputs.sha256_file(snapshot)
    row["byte_length"] = snapshot.stat().st_size
    index_path.write_text(json.dumps(index), encoding="utf-8")
    provenance_path = producer / "provenance.json"
    provenance = json.loads(provenance_path.read_bytes())
    provenance["resolved_toml_sha256"] = resolved_digest
    provenance["execution_identity"]["prepared_data_manifest_sha256"] = identity["manifest_sha256"]
    provenance["downloaded_file_digests"] = identity["raw_sha256"]
    provenance["vision_raw_data_identity"] = identity
    provenance["heldout_snapshot_index"]["sha256"] = outputs.sha256_file(index_path)
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
    destination = tmp_path / ("producer_" + "e" * 140)
    os.makedirs(outputs._os_path(destination / "snapshots"))
    for relative in ("status.json", "provenance.json", "resolved.toml", "snapshots/index.json",
                     "snapshots/epoch_001.pt"):
        if relative == missing:
            continue
        target = destination / relative
        with open(outputs._os_path(producer / relative), "rb") as src, open(outputs._os_path(target), "xb") as dst:
            dst.write(src.read())
        assert len(str(target)) > 260
    binding = {"path": (destination / "snapshots/index.json").relative_to(runner.REPO_ROOT).as_posix(),
               "sha256": outputs.sha256_file(index_path), "producer_resolved_toml_sha256": resolved_digest}
    return consumer, destination, binding


@pytest.mark.parametrize("damage", ["none", "missing_index", "missing_status", "missing_provenance",
                                    "missing_resolved", "missing_snapshot", "index_digest", "snapshot_size",
                                    "snapshot_digest", "identity", "resolved_binding", "escape"])
def test_heldout_long_producer_snapshot(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str,
        ) -> None:
    """Check long producer binding and actual authenticated snapshot loading."""
    from experiments.errors import DataError, EvidenceIntegrityError

    missing = {"missing_index": "snapshots/index.json", "missing_status": "status.json",
               "missing_provenance": "provenance.json", "missing_resolved": "resolved.toml",
               "missing_snapshot": "snapshots/epoch_001.pt"}.get(damage)
    config, root, binding = _long_heldout_producer(tmp_path, missing)
    index, snapshot, provenance = root / "snapshots/index.json", root / "snapshots/epoch_001.pt", root / "provenance.json"
    if damage == "index_digest":
        binding["sha256"] = "0" * 64
    if damage == "resolved_binding":
        binding["producer_resolved_toml_sha256"] = "0" * 64
    if damage in {"snapshot_size", "snapshot_digest", "escape"}:
        with open(outputs._os_path(index), "rb") as stream:
            data = json.load(stream)
        row = data["snapshots"][0]
        if damage == "snapshot_size":
            row["byte_length"] += 1
        elif damage == "snapshot_digest":
            row["sha256"] = "0" * 64
        else:
            row["path"] = "../outside.pt"
        with open(outputs._os_path(index), "wb") as stream:
            stream.write(json.dumps(data).encode("utf-8"))
        binding["sha256"] = outputs.sha256_file(index)
        with open(outputs._os_path(provenance), "rb") as stream:
            metadata = json.load(stream)
        metadata["heldout_snapshot_index"]["sha256"] = binding["sha256"]
        with open(outputs._os_path(provenance), "wb") as stream:
            stream.write(json.dumps(metadata).encode("utf-8"))
    if damage == "identity":
        with open(outputs._os_path(provenance), "rb") as stream:
            metadata = json.load(stream)
        metadata["vision_raw_data_identity"]["dataset"] = "wrong"
        with open(outputs._os_path(provenance), "wb") as stream:
            stream.write(json.dumps(metadata).encode("utf-8"))
    checks: list[Path] = []
    original_check = runner._path_is_file
    def check(path: Path) -> bool:
        """Record actual producer file checks."""
        checks.append(path)
        return original_check(path)
    monkeypatch.setattr(runner, "_path_is_file", check)
    if damage == "escape":
        outside = root.parent / "outside.pt"
        original_open = builtins.open
        sentinel = b"outside sentinel"
        with original_open(outputs._os_path(outside), "xb") as stream:
            stream.write(sentinel)
        attempted: list[Any] = []
        def guarded_open(path: Any, *args: Any, **kwargs: Any) -> Any:
            """Reject any attempt to open the escaped target."""
            if isinstance(path, (str, Path)) and os.path.normcase(os.fspath(path)) in {
                    os.path.normcase(os.fspath(outside)), os.path.normcase(outputs._os_path(outside))}:
                attempted.append(path)
                raise AssertionError("escaped snapshot was opened")
            return original_open(path, *args, **kwargs)
        monkeypatch.setattr(builtins, "open", guarded_open)
        with pytest.raises(AssertionError, match="escaped snapshot was opened"):
            open(outputs._os_path(outside), "rb")
        assert len(attempted) == 1
        attempted.clear()
        original_hash = runner.sha256_file
        hashed: list[Path] = []
        def guarded_hash(path: Path) -> str:
            """Record hashes while retaining the real implementation."""
            hashed.append(Path(path))
            return original_hash(path)
        monkeypatch.setattr(runner, "sha256_file", guarded_hash)
    original_load = torch.load
    loaded: list[bytes] = []
    def load(stream: Any, **kwargs: Any) -> Any:
        """Load authenticated bytes on CPU while retaining the real deserializer."""
        assert kwargs == {"map_location": "cuda", "weights_only": True}
        loaded.append(stream.getvalue())
        with open(outputs._os_path(snapshot), "rb") as source:
            assert loaded[-1] == source.read()
        return original_load(stream, map_location="cpu", weights_only=True)
    monkeypatch.setattr(torch, "load", load)
    if damage == "none":
        checks.clear()
        assert runner._heldout_snapshot_binding(config, {"producer_snapshot_index": binding}) == snapshot
        assert index in checks
        result = mnist._load_and_verify_producer(config, snapshot, index, binding["sha256"])
        assert result["snapshot"]["format"] == "cat_heldout_model_snapshot"
        assert len(loaded) == 1
    else:
        error = DataError if missing else EvidenceIntegrityError
        with pytest.raises(error):
            selected = runner._heldout_snapshot_binding(config, {"producer_snapshot_index": binding})
            mnist._load_and_verify_producer(config, selected, index, binding["sha256"])
        assert loaded == []
    assert index in checks
    if damage == "escape":
        assert attempted == []
        assert outside not in hashed
        with original_open(outputs._os_path(outside), "rb") as stream:
            assert stream.read() == sentinel


@pytest.mark.parametrize("case", ["complete", "missing"])
def test_long_diagnostic_completion_required_files(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
        ) -> None:
    """Check real completion ordering and missing-file status on long paths."""
    result = tmp_path / ("completion_" + "g" * 140)
    os.makedirs(outputs._os_path(result))
    required = outputs.diagnostic_required_artifacts(extra=(runner.INPUT_BINDINGS_FILENAME,))
    expected = set((*required, "provenance.json"))
    assert expected and all(len(str(result / name)) > 260 for name in expected)
    created: dict[str, bytes] = {}
    for name in required:
        if name == "provenance.json" or (case == "missing" and name == "diagnostic_truth.jsonl"):
            continue
        data = ("fixture " + name).encode("utf-8")
        with open(outputs._os_path(result / name), "xb") as stream:
            stream.write(data)
        created[name] = data
    status = outputs.initial_diagnostic_status()
    outputs.write_diagnostic_status(result, status)
    metadata = outputs.DiagnosticTerminalMetadata(
        status=status, seed=0, device="cuda", provenance={"test": "host"})
    checks: list[tuple[Path, bool]] = []
    writes: list[tuple[Path, tuple[str, ...]]] = []
    original_check, original_writer = outputs._path_is_file, outputs.write_artifact_hashes
    def check(path: Path) -> bool:
        """Record the real required-file check and its result."""
        value = original_check(path)
        checks.append((Path(path), value))
        return value
    def write(root: Path, paths: Any) -> Path:
        """Require all checks before forwarding the real inventory writer."""
        assert {(result / name, True) for name in expected} <= set(checks)
        writes.append((Path(root), tuple(paths)))
        return original_writer(root, paths)
    monkeypatch.setattr(outputs, "_path_is_file", check)
    monkeypatch.setattr(outputs, "write_artifact_hashes", write)
    checks.clear()
    returned = outputs.finalize_diagnostic_completed_result(result, metadata=metadata, required_artifacts=required)
    if case == "complete":
        assert len(writes) == 1 and writes[0][0] == result and set(writes[0][1]) == expected
        assert returned.state == outputs.load_diagnostic_status(result).state == "completed"
        inventory = outputs.load_artifact_hashes(result)
        assert {row.path for row in inventory} == expected
        assert "status.json" not in expected and "artifact_hashes.json" not in expected
        for row in inventory:
            with open(outputs._os_path(result / row.path), "rb") as stream:
                data = stream.read()
            assert row.byte_length == len(data) and row.sha256 == hashlib.sha256(data).hexdigest()
    else:
        assert returned.state == "failed" and outputs.load_diagnostic_status(result) == returned
        assert returned.failure_stage == "output" and returned.exception_type == "FileNotFoundError"
        assert "diagnostic_truth.jsonl" in returned.exception_message
        assert (result / "diagnostic_truth.jsonl", False) in checks
        assert {(result / name, True) for name in expected - {"diagnostic_truth.jsonl"}} <= set(checks)
        assert writes == [] and not original_check(result / "artifact_hashes.json")
    for name, data in created.items():
        with open(outputs._os_path(result / name), "rb") as stream:
            assert stream.read() == data


@pytest.mark.parametrize("case", ["stop", "missing", "malformed", "invalid", "complete"])
def test_heldout_worker_long_bindings_publication_reuse(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
        ) -> None:
    """Exercise long worker bindings and diagnostic publication on the host."""
    _, producer, binding = _long_heldout_producer(tmp_path)
    source = Path("configs/test-suite/heldout_linear_mnist/diagnostic/experiment.toml")
    document = resolve_extends(source, load_toml(source))
    result = tmp_path / ("diagnostic_" + "f" * 140)
    os.makedirs(outputs._os_path(result))
    resolved = result / "resolved.toml"
    outputs.write_atomic(resolved, serialize_resolved_toml_utf8(document))
    outputs.write_diagnostic_status(result, outputs.initial_diagnostic_status())
    bindings = result / runner.INPUT_BINDINGS_FILENAME
    if case != "missing":
        value = b"{" if case == "malformed" else json.dumps(
            {"producer_snapshot_index": {}} if case == "invalid" else {"producer_snapshot_index": binding}).encode("utf-8")
        outputs.write_atomic(bindings, value)
    converted: list[Path] = []
    original = runner._os_path
    def convert(path: Path) -> Any:
        """Observe the real worker binding path conversion."""
        converted.append(path)
        return original(path)
    monkeypatch.setattr(runner, "_os_path", convert)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_: {"test": "host"})
    class ReachedDiagnostic(Exception):
        """Stop the real worker before any diagnostic device work."""
    def stop(**kwargs: Any) -> None:
        """Check the actual producer binding at the worker boundary."""
        assert kwargs["snapshot_path"] == producer / "snapshots/epoch_001.pt"
        assert kwargs["index_path"] == producer / "snapshots/index.json"
        assert kwargs["index_sha256"] == binding["sha256"]
        raise ReachedDiagnostic("diagnostic sentinel")
    if case != "complete":
        monkeypatch.setattr(runner, "_run_heldout_gradient_diagnostic", stop)
        expected = {"stop": ReachedDiagnostic, "missing": runner.ConfigError,
                    "malformed": runner.ConfigError, "invalid": runner.ConfigError}[case]
        with pytest.raises(expected):
            runner.run_worker(resolved_toml=resolved, result_dir=result, evidence_mode="canonical",
                              source_config=source, bindings_path=bindings)
        status = outputs.load_diagnostic_status(result)
        assert status.state == ("failed" if case == "stop" else "running")
        if case == "stop":
            assert status.exception_type == "ReachedDiagnostic"
        assert bindings in converted
        return
    def evaluate(*args: Any) -> dict[str, Any]:
        """Supply host-only diagnostic facts to the real publisher."""
        assert Path(args[1]) == producer / "snapshots/epoch_001.pt"
        return {"draw_plan": {"format_version": "cat_heldout_draw_plan_v1", "rows": []},
                "active_set": {"active_indices": [0], "dormant_indices": [1]},
                "truth_rows": [{"truth_row_id": 0, "draw_id": 1, "truth_digest": "a" * 64,
                                "prediction_digest": "b" * 64, "sse": 0.0, "sst": 0.0,
                                "mse": 0.0, "mae": 0.0, "bias": 0.0}],
                "summary": {"snapshot_epoch": 1, "estimator": "zero", "conditional_mse": None,
                            "conditional_rmse": None, "conditional_mae": None, "conditional_bias": None,
                            "zero_fill_mse": None, "zero_fill_rmse": None, "zero_fill_mae": None,
                            "zero_fill_bias": None, "mean_fill_mse": None, "mean_fill_rmse": None,
                            "mean_fill_mae": None, "mean_fill_bias": None, "r2_hold": None,
                            "r2_applicability": "not_applicable", "r2_reason": "empty_dormant_set",
                            "gamma_active_contribution": 0.0, "gamma_dormant_contribution": 0.0,
                            "gamma_alignment": 0.0}}
    monkeypatch.setattr(mnist, "evaluate_heldout_linear_mnist", evaluate)
    file_checks: list[Path] = []
    directory_checks: list[tuple[Path, bool]] = []
    output_paths: list[tuple[Path, Any]] = []
    runner_paths: list[tuple[Path, Any]] = []
    opens: list[tuple[Any, Any, Any]] = []
    stats: list[Any] = []
    conversions_at_callsite: list[tuple[Any, int, Path, Any]] = []
    opens_at_callsite: list[tuple[Any, Any, Any]] = []
    stats_at_callsite: list[tuple[int, Any, Any]] = []
    inventory_calls: list[Path] = []
    inventory_callers: list[tuple[Any, Path]] = []
    verifier_code = outputs.verify_diagnostic_reusable_or_block.__code__
    original_inventory_loader = outputs.load_artifact_hashes
    loader_code = original_inventory_loader.__code__
    source_lines, first_line = inspect.getsourcelines(outputs.verify_diagnostic_reusable_or_block)
    size_lines = [first_line + offset for offset, line in enumerate(source_lines)
                  if "os.stat(_os_path(artifact))" in line]
    assert len(size_lines) == 2 and size_lines[0] < size_lines[1]
    original_file, original_dir = outputs._path_is_file, outputs._path_is_dir
    original_output_path, original_open, original_stat = outputs._os_path, builtins.open, os.stat
    def file_check(path: Path) -> bool:
        """Record and forward output file checks."""
        file_checks.append(Path(path))
        return original_file(path)
    def dir_check(path: Path) -> bool:
        """Record and forward output directory checks."""
        value = original_dir(path)
        directory_checks.append((Path(path), value))
        return value
    def output_path(path: Path) -> Any:
        """Record and forward output path conversion."""
        caller = sys._getframe(1)
        value = original_output_path(path)
        output_paths.append((Path(path), value))
        if caller.f_code in (verifier_code, loader_code):
            conversions_at_callsite.append((caller.f_code, caller.f_lineno, Path(path), value))
        return value
    def runner_path(path: Path) -> Any:
        """Record and forward worker path conversion."""
        value = convert(path)
        runner_paths.append((Path(path), value))
        return value
    def opened(path: Any, *args: Any, **kwargs: Any) -> Any:
        """Record and forward file opens with their mode and encoding."""
        mode = args[0] if args else kwargs.get("mode", "r")
        opens.append((path, mode, kwargs.get("encoding")))
        if sys._getframe(1).f_code is loader_code:
            opens_at_callsite.append((loader_code, path, mode))
        return original_open(path, *args, **kwargs)
    def stat(path: Any, *args: Any, **kwargs: Any) -> Any:
        """Record and forward stat without resolving paths."""
        caller = sys._getframe(1)
        stats.append(path)
        value = original_stat(path, *args, **kwargs)
        if caller.f_code is verifier_code:
            stats_at_callsite.append((caller.f_lineno, path, value))
        return value
    def load_inventory(path: Path) -> Any:
        """Record and forward the actual inventory loader."""
        inventory_calls.append(Path(path))
        inventory_callers.append((sys._getframe(1).f_code, Path(path)))
        return original_inventory_loader(path)
    monkeypatch.setattr(outputs, "_path_is_file", file_check)
    monkeypatch.setattr(outputs, "_path_is_dir", dir_check)
    monkeypatch.setattr(outputs, "_os_path", output_path)
    monkeypatch.setattr(runner, "_os_path", runner_path)
    monkeypatch.setattr(builtins, "open", opened)
    monkeypatch.setattr(os, "stat", stat)
    monkeypatch.setattr(outputs, "load_artifact_hashes", load_inventory)
    file_checks.clear()
    runner_paths.clear()
    opens.clear()
    runner.run_worker(resolved_toml=resolved, result_dir=result, evidence_mode="canonical",
                      source_config=source, bindings_path=bindings)
    required = outputs.diagnostic_required_artifacts(extra=(runner.INPUT_BINDINGS_FILENAME,))
    assert {result / name for name in (*required, "provenance.json")} <= set(file_checks)
    for name in ("diagnostic_truth.jsonl", "metrics.jsonl"):
        path = result / name
        assert len(str(path)) > 260
        assert outputs._path_is_file(path)
        with open(outputs._os_path(path), encoding="utf-8") as stream:
            assert stream.readline()
    assert outputs.load_diagnostic_status(result).state == "completed"
    assert bindings in converted
    with open(outputs._os_path(result / "diagnostic_truth.jsonl"), encoding="utf-8") as stream:
        assert json.loads(stream.readline())["truth_row_id"] == 0
    digest = outputs.sha256_file(resolved)
    expected_result = result.relative_to(runner.REPO_ROOT).as_posix()
    file_checks.clear()
    directory_checks.clear()
    output_paths.clear()
    opens.clear()
    stats.clear()
    conversions_at_callsite.clear()
    opens_at_callsite.clear()
    stats_at_callsite.clear()
    inventory_callers.clear()
    assert outputs.verify_diagnostic_reusable_or_block(
        result, expected_digest=digest, expected_execution_identity={"test": "host"},
        required_artifacts=required, expected_result_path=expected_result) == result
    assert (verifier_code, result) in inventory_callers
    inventory_path = result / "artifact_hashes.json"
    loader_values = [value for code, _, path, value in conversions_at_callsite
                     if code is loader_code and path == inventory_path]
    assert loader_values and (loader_code, loader_values[0], "r") in opens_at_callsite
    shared = result / "diagnostic_truth.jsonl"
    assert "diagnostic_truth.jsonl" in required
    for line in size_lines:
        values = [value for code, caller_line, path, value in conversions_at_callsite
                  if code is verifier_code and caller_line == line and path == shared]
        assert len(values) == 1
        assert any(caller_line == line and path == values[0] for caller_line, path, _ in stats_at_callsite)
    inventory = outputs.load_artifact_hashes(result)
    assert "diagnostic_truth.jsonl" in {row.path for row in inventory}
    assert {resolved, *(result / name for name in required),
            *(result / row.path for row in inventory)} <= set(file_checks)
    assert {(result / name, False) for name in ("timing", "gpu_time", "flop_counting", "profiler")} <= set(directory_checks)
    for name in ("provenance.json", "artifact_hashes.json"):
        path = result / name
        values = [value for original_path, value in output_paths if original_path == path]
        assert values and any(item[0] == values[0] and item[1] == "r" for item in opens)
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda *_: tmp_path)
    monkeypatch.setattr(runner, "_run_result_path", lambda *_, **__: result)
    monkeypatch.setattr(runner, "launch_fresh_worker", lambda **_: pytest.fail("worker relaunched"))
    original_binding = {"producer_snapshot_index": binding}
    def contents() -> dict[str, bytes]:
        """Read all test-owned result bytes through the long-path boundary."""
        result_bytes = {}
        for name in outputs._actual_relative_files(result):
            with open(outputs._os_path(result / name), "rb") as stream:
                result_bytes[name] = stream.read()
        return result_bytes
    before = contents()
    assert runner.run_experiment(source, tmp_path, artifact_bindings=original_binding) == result
    assert contents() == before
    for name in ("diagnostic_truth.jsonl", "artifact_hashes.json", "provenance.json",
                 "status.json", runner.INPUT_BINDINGS_FILENAME):
        path = result / name
        saved = before[name]
        try:
            if name == "artifact_hashes.json":
                inventory = json.loads(saved)
                inventory[0]["byte_length"] += 1
                changed = json.dumps(inventory).encode("utf-8")
            elif name == "status.json":
                status = json.loads(saved)
                status["state"] = "running"
                changed = json.dumps(status).encode("utf-8")
            else:
                changed = saved + b" "
            with open(outputs._os_path(path), "wb") as stream:
                stream.write(changed)
            damaged = contents()
            stats.clear()
            output_paths.clear()
            stats_at_callsite.clear()
            conversions_at_callsite.clear()
            with pytest.raises(outputs.ExistingResultError):
                runner.run_experiment(source, tmp_path, artifact_bindings=original_binding)
            if name == "artifact_hashes.json":
                affected = result / inventory[0]["path"]
                pairs = [(line, value) for code, line, original_path, value in conversions_at_callsite
                         if code is verifier_code and line in size_lines and original_path == affected]
                assert pairs and any(caller_line == line and path == value
                                     for line, value in pairs for caller_line, path, _ in stats_at_callsite)
            assert contents() == damaged
        finally:
            with open(outputs._os_path(path), "wb") as stream:
                stream.write(saved)
            assert contents() == before
    for number, damage in enumerate(("missing_inventory", "missing_required", "missing_additional",
                                     "unlisted", "forbidden", "malformed_inventory")):
        clone = tmp_path / ("clone_" + str(number) * 140)
        os.makedirs(outputs._os_path(clone))
        copied = dict(before)
        metadata = json.loads(copied["provenance.json"])
        metadata["result_path"] = clone.relative_to(runner.REPO_ROOT).as_posix()
        copied["provenance.json"] = json.dumps(metadata).encode("utf-8")
        inventory = json.loads(copied["artifact_hashes.json"])
        row = next(item for item in inventory if item["path"] == "provenance.json")
        row["byte_length"] = len(copied["provenance.json"])
        row["sha256"] = hashlib.sha256(copied["provenance.json"]).hexdigest()
        if damage == "missing_additional":
            inventory.append({"path": "additional.json", "byte_length": 2,
                              "sha256": hashlib.sha256(b"{}").hexdigest()})
        copied["artifact_hashes.json"] = b"{" if damage == "malformed_inventory" else json.dumps(inventory).encode("utf-8")
        omitted = {"missing_inventory": "artifact_hashes.json", "missing_required": "diagnostic_truth.jsonl"}.get(damage)
        for name, data in copied.items():
            if name == omitted:
                continue
            with open(outputs._os_path(clone / name), "xb") as stream:
                stream.write(data)
        if damage == "unlisted":
            with open(outputs._os_path(clone / "unlisted.json"), "xb") as stream:
                stream.write(b"{}")
        elif damage == "forbidden":
            os.makedirs(outputs._os_path(clone / "timing"))
        monkeypatch.setattr(runner, "_run_result_path", lambda *_, **__: clone)
        file_checks.clear()
        directory_checks.clear()
        inventory_calls.clear()
        expected = json.JSONDecodeError if damage == "malformed_inventory" else outputs.ExistingResultError
        with pytest.raises(expected):
            runner.run_experiment(source, tmp_path, artifact_bindings=original_binding)
        if damage == "missing_required":
            assert clone / "diagnostic_truth.jsonl" in file_checks
        elif damage == "missing_additional":
            assert clone / "additional.json" in file_checks
        elif damage == "forbidden":
            assert (clone / "timing", True) in directory_checks
        if damage == "malformed_inventory":
            assert clone in inventory_calls


def test_inventory_propagates_walk_errors(long_result: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Do not silently accept an incomplete file inventory after a walk error."""

    def failed_walk(*args: Any, **kwargs: Any) -> Any:
        callback = kwargs.get("onerror")
        if callback is not None:
            callback(PermissionError("inventory unavailable"))
        return iter(())

    monkeypatch.setattr(outputs.os, "walk", failed_walk)
    with pytest.raises(PermissionError, match="inventory unavailable"):
        outputs._actual_relative_files(long_result)


def test_long_result_rejects_lexical_escape(long_result: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject an indexed traversal before opening or hashing its target."""

    outside = long_result.parent / "outside.pt"
    outside.write_bytes(b"outside")
    outputs.write_json_atomic(long_result / "provenance.json", {})
    outputs.write_json_atomic(long_result / "snapshots" / "index.json", {
        "format": "cat_snapshot_index", "snapshots": [{"path": "../outside.pt"}]})
    original_open = builtins.open
    original_path_open = Path.open
    original_hash = outputs.sha256_file
    outside_name = os.path.normcase(os.path.realpath(str(outside)))

    def check(path: Any) -> None:
        if isinstance(path, (str, os.PathLike)):
            if os.path.normcase(os.path.realpath(os.fspath(path))) == outside_name:
                pytest.fail("outside target was read or hashed")

    def guarded_open(path: Any, *args: Any, **kwargs: Any) -> Any:
        check(path)
        return original_open(path, *args, **kwargs)

    def guarded_path_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        check(path)
        return original_path_open(path, *args, **kwargs)

    def guarded_hash(path: Any, *args: Any, **kwargs: Any) -> Any:
        check(path)
        return original_hash(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(Path, "open", guarded_path_open)
    monkeypatch.setattr(outputs, "sha256_file", guarded_hash)
    monkeypatch.setattr(runner, "sha256_file", guarded_hash)
    with pytest.raises(outputs.ExistingResultError):
        runner._preflight_vision_result_containment(long_result, required_artifacts=())


def _create_junction(link: Path, target: Path) -> None:
    """Create one real junction without requesting privileges or sending signals."""

    link_path = "\\\\?\\" + str(link.absolute())
    target_path = "\\\\?\\" + str(target.absolute())
    assert not any(char in link_path + target_path for char in '&|<>^%!"')
    process = subprocess.Popen(["cmd.exe", "/d", "/c", "mklink", "/J", link_path, target_path],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        stdout, stderr = process.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        pytest.fail(f"junction creation is still running: pid={process.pid}")
    assert process.returncode == 0, (process.returncode, stdout, stderr)
    assert os.path.isjunction(link_path)
    assert os.path.normcase(os.path.realpath(link_path, strict=True)) == (
        os.path.normcase(os.path.realpath(target_path, strict=True)))


@pytest.mark.parametrize("boundary", ["walk", "index"])
def test_real_long_junction_escape_before_outside_read(
    long_result: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str,
) -> None:
    """Reject a real junction during the walk or isolated index validation."""

    outside = tmp_path / "outside_junction"
    outside.mkdir()
    outside_file = outside / "outside.pt"
    outside_file.write_bytes(b"outside junction bytes")
    assert outside_file.read_bytes() == b"outside junction bytes"
    outputs.write_json_atomic(long_result / "provenance.json", {})
    snapshot_dir = long_result / "snapshots"
    os.makedirs(outputs._os_path(snapshot_dir))
    index = snapshot_dir / "index.json"
    outputs.write_json_atomic(index, {"format": "cat_snapshot_index",
                                      "snapshots": [{"path": "snapshots/escape/outside.pt"}]})
    link = snapshot_dir / "escape"
    assert len(str(link)) > 260 and len(str(index)) > 260
    _create_junction(link, outside)
    original_walk = os.walk
    original_open = builtins.open
    original_path_open = Path.open
    original_hash = outputs.sha256_file
    outside_resolved = os.path.normcase(os.path.realpath(outputs._os_path(outside), strict=True))
    index_reads: list[str] = []
    removed: list[str] = []

    def check(path: Any) -> None:
        if not isinstance(path, (str, os.PathLike)):
            return
        spelling = os.path.normcase(os.path.abspath(outputs._normal_path_text(os.fspath(path))))
        junction = os.path.normcase(str(link))
        if spelling == junction or spelling.startswith(junction + os.sep):
            pytest.fail("outside junction path was opened or hashed")
        extended = "\\\\?\\" + os.path.abspath(outputs._normal_path_text(os.fspath(path)))
        try:
            resolved = os.path.normcase(os.path.realpath(extended, strict=True))
        except OSError as error:
            pytest.fail(f"guard could not resolve an accessed path: {error}")
        if resolved == outside_resolved or resolved.startswith(outside_resolved + os.sep):
            pytest.fail("outside junction target was opened or hashed")
        if os.path.normcase(outputs._normal_path_text(os.fspath(path))) == os.path.normcase(str(index)):
            index_reads.append(str(path))

    def guarded_open(path: Any, *args: Any, **kwargs: Any) -> Any:
        check(path)
        return original_open(path, *args, **kwargs)

    def guarded_path_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        check(path)
        return original_path_open(path, *args, **kwargs)

    def guarded_hash(path: Any, *args: Any, **kwargs: Any) -> Any:
        check(path)
        return original_hash(path, *args, **kwargs)

    def filtered_walk(*args: Any, **kwargs: Any) -> Any:
        for current, directories, files in original_walk(*args, **kwargs):
            if (os.path.normcase(outputs._normal_path_text(current)) == os.path.normcase(str(snapshot_dir))
                    and "escape" in directories):
                directories.remove("escape")
                removed.append("escape")
            yield current, directories, files

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(Path, "open", guarded_path_open)
    monkeypatch.setattr(outputs, "sha256_file", guarded_hash)
    monkeypatch.setattr(runner, "sha256_file", guarded_hash)
    if boundary == "index":
        monkeypatch.setattr(os, "walk", filtered_walk)
    with pytest.raises(outputs.ExistingResultError):
        runner._preflight_vision_result_containment(long_result, required_artifacts=())
    if boundary == "walk":
        assert not index_reads
    else:
        assert removed == ["escape"] and len(index_reads) == 1


@pytest.mark.parametrize("kind", ["root", "root_artifact"])
def test_real_long_junction_rejects_root_escape(
    long_result: Path, tmp_path: Path, kind: str,
) -> None:
    """Reject a result or root artifact junction that points outside the result."""

    outside = tmp_path / "outside_root"
    outside.mkdir()
    if kind == "root":
        root = long_result / "result_link"
        _create_junction(root, outside)
    else:
        root = long_result
        outputs.write_json_atomic(root / "provenance.json", {})
        _create_junction(root / "metrics.jsonl", outside)
    with pytest.raises(outputs.ExistingResultError):
        runner._preflight_vision_result_containment(root, required_artifacts=())


@pytest.mark.parametrize("long_path", [False, True])
@pytest.mark.parametrize("case", ["contained_junction", "missing_snapshots", "resolution_error", "dangling"])
def test_vision_containment_resolution_controls(
    tmp_path: Path, long_result: Path, monkeypatch: pytest.MonkeyPatch, long_path: bool, case: str,
) -> None:
    """Preserve contained and absent paths while failing closed on resolution errors."""

    root = long_result if long_path else tmp_path
    outputs.write_json_atomic(root / "provenance.json", {})
    snapshots = root / "snapshots"
    if case != "missing_snapshots":
        os.makedirs(outputs._os_path(snapshots))
    if case == "contained_junction":
        inside = snapshots / "inside with spaces"
        os.makedirs(outputs._os_path(inside))
        if long_path:
            assert len(str(inside)) > 260
        _create_junction(snapshots / "link with spaces", inside)
    elif case in {"resolution_error", "dangling"}:
        original_realpath = os.path.realpath
        failure = PermissionError("resolution denied") if case == "resolution_error" else FileNotFoundError("dangling")

        def failed_resolution(path: Any, *args: Any, **kwargs: Any) -> str:
            logical = outputs._normal_path_text(os.fspath(path))
            if os.path.normcase(logical) == os.path.normcase(str(snapshots)):
                raise failure
            return original_realpath(path, *args, **kwargs)

        monkeypatch.setattr(os.path, "realpath", failed_resolution)
        with pytest.raises(outputs.ExistingResultError) as error:
            runner._preflight_vision_result_containment(root, required_artifacts=())
        assert error.value.__cause__ is failure
        return
    runner._preflight_vision_result_containment(root, required_artifacts=())


@pytest.mark.parametrize("kind", ["directory", "file"])
def test_long_result_rejects_real_escaping_link_before_read(
    long_result: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str,
) -> None:
    """Reject a real escaping snapshot link before accessing its target bytes."""

    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "outside.pt"
    outside_file.write_bytes(b"outside")
    outputs.write_json_atomic(long_result / "provenance.json", {})
    snapshot_dir = long_result / "snapshots"
    if kind == "file":
        os.makedirs(outputs._os_path(snapshot_dir))
        link = snapshot_dir / "outside.pt"
        outputs.write_json_atomic(snapshot_dir / "index.json", {
            "format": "cat_snapshot_index", "snapshots": [{"path": "snapshots/outside.pt"}]})
        target = outside_file
    else:
        link = snapshot_dir
        target = outside
    try:
        os.symlink(str(target), outputs._os_path(link), target_is_directory=kind == "directory")
    except OSError as exc:
        pytest.skip(f"real Windows link creation unavailable: {exc}")

    original_open = builtins.open
    original_path_open = Path.open
    original_hash = outputs.sha256_file
    escaped = os.path.normcase(os.path.realpath(outputs._os_path(target)))
    link_name = os.path.normcase(os.path.abspath(outputs._os_path(link)))
    accessed: list[str] = []

    def check(path: Any) -> None:
        if not isinstance(path, (str, os.PathLike)):
            return
        spelling = os.path.normcase(os.path.abspath(os.fspath(path)))
        resolved = os.path.normcase(os.path.realpath(os.fspath(path)))
        if (spelling == link_name or spelling.startswith(link_name + os.sep)
                or resolved == escaped or resolved.startswith(escaped + os.sep)):
            accessed.append(spelling)
            raise AssertionError("escaped target must not be read or hashed")

    def guarded_open(path: Any, *args: Any, **kwargs: Any) -> Any:
        check(path)
        return original_open(path, *args, **kwargs)

    def guarded_path_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        check(path)
        return original_path_open(path, *args, **kwargs)

    def guarded_hash(path: Any, *args: Any, **kwargs: Any) -> Any:
        check(path)
        return original_hash(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(Path, "open", guarded_path_open)
    monkeypatch.setattr(outputs, "sha256_file", guarded_hash)
    monkeypatch.setattr(runner, "sha256_file", guarded_hash)
    with pytest.raises(outputs.ExistingResultError):
        runner._preflight_vision_result_containment(long_result, required_artifacts=())
    assert accessed == []
