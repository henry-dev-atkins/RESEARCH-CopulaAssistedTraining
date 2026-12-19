"""Host checks for Student MNIST49 checkpoint scheduling and quality."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json
import hashlib
import struct

import pytest
import torch

from experiments.config import load_and_validate_config
from experiments.training import _vision_quality_errors
from experiments.workloads import is_vision_epoch_config, vision_config_steps_per_epoch, scientific_snapshot_writer
from experiments.workloads import mnist
from experiments.workloads.mnist import _mnist_checkpoint_schedule_for_steps
from experiments.measurements import UnifiedMeasurements
from experiments.training import CANONICAL_SECTION_IDS
from experiments import runner


BOUNDED = Path("configs/test-suite/non_gaussian/student_mnist49/reference_condition/experiment.toml")


@pytest.mark.parametrize("protocol", ["student_mnist49", "fashion_linear"])
@pytest.mark.parametrize("row_name", ["checkpoint", "terminal"])
@pytest.mark.parametrize("metric", ["accuracy", "cross_entropy"])
@pytest.mark.parametrize("damage", ["valid_nan", "valid_positive", "valid_negative", "code", "expected",
                                    "missing_raw", "raw_string", "bad_hex", "finite_bits", "classification",
                                    "sign", "range_bool", "range_inside", "range_cross_entropy",
                                    "valid_low", "valid_high"])
def test_vision_quality_error_observation(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, row_name: str,
        metric: str, damage: str) -> None:
    """Require factual invalid observations for each vision quality field."""
    config = SimpleNamespace(use_case=SimpleNamespace(protocol_id=protocol), source_config="config.toml",
        training=SimpleNamespace(epochs=2, max_steps=3),
        data=SimpleNamespace(batch_size=3, subset=SimpleNamespace(train_examples=5)))
    monkeypatch.setattr(runner, "load_ordinary_status", lambda root: SimpleNamespace(
        state="completed", completed_global_step=2))
    folder = tmp_path / "snapshots"
    folder.mkdir()
    snapshot = folder / "epoch.pt"
    snapshot.write_bytes(b"snapshot")
    digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    index = {"name": f"{protocol}_epoch_1", "evaluation_role": f"{protocol}_checkpoint_epoch_1",
             "step": 2, "epoch": 1, "snapshot_epoch": 1, "checkpoint_id": "epoch_1",
             "completed_global_step": 2, "completed_optimizer_steps": 2,
             "producer_result": tmp_path.as_posix(), "producer_config": "config.toml",
             "producer_resolved_toml_sha256": "digest", "path": "snapshots/epoch.pt",
             "snapshot_path": "snapshots/epoch.pt", "sha256": digest, "snapshot_sha256": digest,
             "byte_length": snapshot.stat().st_size, "cumulative_training_wall_time_seconds_at_checkpoint": 1.0}
    (folder / "index.json").write_text(json.dumps({"format": "cat_snapshot_index", "snapshots": [index]}))
    prefix = "test" if protocol == "student_mnist49" else "validation"
    checkpoint = {"row_type": "checkpoint", "checkpoint_id": "epoch_1", "completed_global_step": 2,
                  "snapshot_path": "snapshots/epoch.pt", "snapshot_sha256": digest,
                  "cumulative_training_wall_time_seconds_at_checkpoint": 1.0,
                  f"checkpoint_{prefix}_accuracy": 0.5, f"checkpoint_{prefix}_cross_entropy": 0.5}
    terminal = {"row_type": "checkpoint", "completed_global_step": 3,
                f"{prefix}_accuracy": 0.5, f"{prefix}_cross_entropy": 0.5}
    target = checkpoint if row_name == "checkpoint" else terminal
    field = ("checkpoint_" if row_name == "checkpoint" else "") + f"{prefix}_{metric}"
    target[field] = {"valid_positive": float("inf"), "valid_negative": float("-inf"),
                     "valid_low": -0.1 if metric == "accuracy" else float("nan"),
                     "valid_high": 1.1 if metric == "accuracy" else float("nan")}.get(damage, float("nan"))
    terminal, extra = _vision_quality_errors(terminal, {"_checkpoint_metric_rows": [checkpoint]}, 3)
    error = terminal.pop("_quality_errors")[0]
    if damage == "code":
        error["code"] = "fabricated"
    elif damage == "expected":
        error["expected"] = "anything"
    elif damage == "missing_raw":
        error["observed"].pop("raw")
    elif damage == "raw_string":
        error["observed"]["raw"] = "nan"
    elif damage == "bad_hex":
        error["observed"]["raw"]["float64_bits"] = "z" * 16
    elif damage == "finite_bits":
        error["observed"]["raw"]["float64_bits"] = struct.pack(">d", 0.5).hex()
    elif damage == "classification":
        error["observed"]["raw"]["classification"] = "positive_infinity"
    elif damage == "sign":
        error["observed"]["raw"] = {"classification": "negative_infinity",
                                    "float64_bits": struct.pack(">d", float("inf")).hex()}
    elif damage.startswith("range_"):
        error.update(code="accuracy_out_of_range", expected="[0, 1]")
        error["observed"]["raw"] = {"range_bool": True, "range_inside": 0.5,
                                    "range_cross_entropy": 1.5}[damage]
        if damage == "range_cross_entropy" and metric == "accuracy":
            error["observed"]["raw"] = 0.5
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in
        [*extra["_checkpoint_metric_rows"], terminal]))
    (tmp_path / "summary.json").write_text(json.dumps({"checks": {"quality": {"state": "error", "errors": [error]}}}))
    if damage.startswith("valid_"):
        runner._validate_vision_snapshot_index(tmp_path, config=config, resolved_digest="digest")
    else:
        with pytest.raises(runner.ExistingResultError):
            runner._validate_vision_snapshot_index(tmp_path, config=config, resolved_digest="digest")


@pytest.mark.parametrize("maximum,expected", [
    (257, {235: "epoch_1"}),
    (234, {}),
    (235, {235: "epoch_1"}),
    (0, {235 * epoch: f"epoch_{epoch}" for epoch in range(1, 11)}),
])
def test_student_epoch_schedule(maximum: int, expected: dict[int, str]) -> None:
    """Schedule only completed epochs, including an exact final boundary."""
    config = load_and_validate_config(BOUNDED)
    config = replace(config, training=replace(config.training, max_steps=maximum))
    assert is_vision_epoch_config(config)
    assert vision_config_steps_per_epoch(config) == 235
    assert _mnist_checkpoint_schedule_for_steps(config, 235) == expected


def test_student_nonfinite_quality_is_recorded() -> None:
    """Mark invalid test metrics in both checkpoint and terminal rows."""
    terminal, extra = _vision_quality_errors(
        {"test_accuracy": float("nan"), "test_cross_entropy": 1.0},
        {"_checkpoint_metric_rows": [{"checkpoint_id": "epoch_1", "completed_global_step": 235,
                                      "checkpoint_test_accuracy": 2.0,
                                      "checkpoint_test_cross_entropy": 1.0}]},
        257,
    )
    assert terminal["test_accuracy"] is None
    assert extra["_checkpoint_metric_rows"][0]["checkpoint_test_accuracy"] is None
    assert {error["field"] for error in terminal["_quality_errors"]} == {
        "test_accuracy", "checkpoint_test_accuracy"}


@pytest.mark.parametrize("metric", ["test_accuracy", "test_cross_entropy"])
@pytest.mark.parametrize("damage", ["valid", "field", "step_before", "step_after", "step_none",
                                    "step_bool", "step_float", "identity", "missing_identity",
                                    "generic", "missing", "finite"])
def test_student_terminal_quality_error_identity(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metric: str, damage: str) -> None:
    """Require each null to match its exact field, terminal identity and step."""
    config = load_and_validate_config(BOUNDED)
    config = replace(config, training=replace(config.training, max_steps=1))
    monkeypatch.setattr(runner, "load_ordinary_status", lambda root: SimpleNamespace(
        state="completed", completed_global_step=0))
    terminal, _ = _vision_quality_errors(
        {"test_accuracy": float("nan") if metric == "test_accuracy" else 0.5,
         "test_cross_entropy": float("nan") if metric == "test_cross_entropy" else 0.5}, {}, 1)
    errors = terminal.pop("_quality_errors")
    error = errors[0]
    if damage == "field":
        error["field"] = "checkpoint_" + metric
    elif damage.startswith("step_"):
        error["global_step"] = {"step_before": -1, "step_after": 1, "step_none": None,
                                "step_bool": False, "step_float": 0.0}[damage]
    elif damage == "identity":
        error["observed"]["checkpoint_id"] = "epoch_1"
    elif damage == "missing_identity":
        error["observed"] = {}
    elif damage == "generic":
        error["field"] = "loss"
    elif damage == "missing":
        errors.clear()
    elif damage == "finite":
        terminal[metric] = 0.5
        error["global_step"] = 1
    terminal.update(row_type="checkpoint", completed_global_step=1)
    (tmp_path / "metrics.jsonl").write_text(json.dumps(terminal) + "\n")
    (tmp_path / "summary.json").write_text(json.dumps({"checks": {"quality": {
        "state": "error" if errors else "ok", "errors": errors}}}))
    if damage == "valid":
        runner._validate_vision_snapshot_index(tmp_path, config=config, resolved_digest="digest")
    else:
        with pytest.raises(runner.ExistingResultError):
            runner._validate_vision_snapshot_index(tmp_path, config=config, resolved_digest="digest")


class HostEvent:
    """Provide a recorder event without a device."""

    def record(self) -> None:
        """Record no device event."""


def test_student_host_guard_blocks_device_and_allows_git() -> None:
    """Keep host test collection and execution away from GPU telemetry."""
    import os
    import subprocess

    if os.environ.get("CAT_TEST_HOST_ONLY") != "1":
        pytest.skip("requires opt-in host guard")
    assert torch.cuda.is_available.__name__ == "_host_cuda_unavailable"
    assert torch.cuda.is_available() is False
    with pytest.raises(RuntimeError, match="host-only"):
        torch.cuda.max_memory_allocated()
    with pytest.raises(AssertionError, match="host-only"):
        torch.cuda.get_device_properties(0)
    with pytest.raises(AssertionError, match="host-only"):
        subprocess.run(["nvidia-smi"], check=False)
    assert subprocess.run(["git", "rev-parse", "--is-inside-work-tree"],
                          check=True, capture_output=True, text=True).stdout.strip() == "true"


def test_student_host_guard_distinct_cuda_symbols() -> None:
    """Keep guarded CUDA names distinct and reject device operations."""
    import os

    if os.environ.get("CAT_TEST_HOST_ONLY") != "1":
        pytest.skip("requires opt-in host guard")
    names = ("is_available", "max_memory_allocated", "max_memory_reserved",
             "get_device_properties", "get_device_name", "current_device", "set_device",
             "device_count", "current_stream", "synchronize", "Event", "Stream",
             "reset_peak_memory_stats", "memory_allocated", "memory_reserved", "mem_get_info")
    operations = [getattr(torch.cuda, name) for name in names]
    assert len({id(operation) for operation in operations}) == len(operations)
    assert operations[0]() is False
    for operation in operations[1:3]:
        with pytest.raises(RuntimeError, match="host-only"):
            operation()
    for operation in operations[3:]:
        with pytest.raises(AssertionError, match="host-only"):
            operation()


def test_student_host_guard_real_dynamo_adamw() -> None:
    """Import real Dynamo and take an AdamW step under the host guard."""
    import os
    if os.environ.get("CAT_TEST_HOST_ONLY") != "1":
        pytest.skip("requires opt-in host guard")
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimiser = torch.optim.AdamW([parameter], lr=0.1)
    import torch._dynamo.trace_rules as trace_rules

    assert trace_rules.get_torch_obj_rule_map()
    parameter.grad = torch.ones_like(parameter)
    optimiser.step()
    assert parameter.item() < 1.0


def test_student_host_guard_real_recorder_memory(tmp_path: Path) -> None:
    """Record unavailable allocator peaks through real recorder finalisation."""
    import os
    from tests.experiments.test_training_sections import _recorder, _record_completed_step, _terminal_metadata

    if os.environ.get("CAT_TEST_HOST_ONLY") != "1":
        pytest.skip("requires opt-in host guard")
    recorder = _recorder(tmp_path, event_capacity=1)
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    recorder.end_trajectory(outcome="completed")
    recorder.finalize(terminal_metadata=_terminal_metadata(), terminal_metrics={})
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["peak_cuda_allocated_bytes"] is None
    assert summary["peak_cuda_reserved_bytes"] is None
    assert any(error["code"] == "cuda_peak_memory_unavailable"
               for error in summary["checks"]["memory"]["errors"])


def test_student_host_guard_rejects_cuda_allocations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject CUDA allocation before the lower device initialiser runs."""
    import os

    if os.environ.get("CAT_TEST_HOST_ONLY") != "1":
        pytest.skip("requires opt-in host guard")
    assert torch.cuda._lazy_init.__module__ == "tests.conftest"
    lower_calls = []
    def lower_initialiser() -> None:
        """Record and reject any attempt to enter device initialisation."""
        lower_calls.append(True)
        raise AssertionError("lower CUDA initialiser reached")
    monkeypatch.setattr(torch._C, "_cuda_init", lower_initialiser)
    with pytest.raises(AssertionError, match="host-only"):
        torch.empty(1, device="cuda")
    with pytest.raises(AssertionError, match="host-only"):
        torch.zeros(1).cuda()
    assert not lower_calls


@pytest.mark.parametrize("import_order", ["before", "after"])
def test_student_host_guard_stream_aliases(request: pytest.FixtureRequest,
                                           monkeypatch: pytest.MonkeyPatch,
                                           import_order: str) -> None:
    """Reject direct and captured stream operations without entering CUDA."""
    import importlib
    import os
    import sys
    import tests.conftest as shared

    if os.environ.get("CAT_TEST_HOST_ONLY") != "1":
        pytest.skip("requires opt-in host guard")
    module_name = "torch._dynamo.device_interface"
    if import_order == "after" and module_name in sys.modules:
        pytest.skip("requires a fresh process before Dynamo import")
    config = request.config
    if import_order == "before":
        importlib.import_module(module_name)
    shared.pytest_unconfigure(config)
    names = {"_set_stream_by_id": "_set_stream_by_id",
             "_exchange_device": "exchange_device",
             "_maybe_exchange_device": "maybe_exchange_device"}
    originals = {name: getattr(torch.cuda, name) for name in names}
    raw_original = torch._C._cuda_getCurrentRawStream
    entered = []

    def sentinel(*args: object, **kwargs: object) -> None:
        """Fail safely if a lower device operation is reached."""
        entered.append(True)
        raise AssertionError("device sentinel reached")

    inner = SimpleNamespace()
    try:
        with monkeypatch.context() as context:
            for name in names:
                context.setattr(torch.cuda, name, sentinel)
            context.setattr(torch._C, "_cuda_getCurrentRawStream", sentinel)
            if import_order == "before":
                interface = sys.modules[module_name]
                context.setattr(interface, "get_cuda_stream", sentinel)
                for alias in names.values():
                    context.setattr(interface.CudaInterface, alias, staticmethod(sentinel))
                context.setattr(interface.CudaInterface, "get_raw_stream", staticmethod(sentinel))
            shared.pytest_configure(inner)
            try:
                interface = importlib.import_module(module_name)
                calls = [(getattr(torch.cuda, name), (0, 0, 0) if name == "_set_stream_by_id" else (0,))
                         for name in names]
                calls += [(getattr(interface.CudaInterface, alias), args)
                          for alias, (_, args) in zip(names.values(), calls)]
                calls += [(torch._C._cuda_getCurrentRawStream, (0,)),
                          (interface.get_cuda_stream, (0,)),
                          (interface.CudaInterface.get_raw_stream, (0,))]
                assert len({id(operation) for operation, _ in calls[:3] + calls[-3:-2]}) == 4
                for operation, args in calls:
                    with pytest.raises(AssertionError, match="host-only"):
                        operation(*args)
                assert not entered
            finally:
                shared.pytest_unconfigure(inner)
            assert torch._C._cuda_getCurrentRawStream is sentinel
            assert interface.get_cuda_stream is sentinel
            assert interface.CudaInterface.get_raw_stream is sentinel
            assert isinstance(interface.CudaInterface.__dict__["get_raw_stream"], staticmethod)
            for name, alias in names.items():
                assert getattr(torch.cuda, name) is sentinel
                assert getattr(interface.CudaInterface, alias) is sentinel
                assert isinstance(interface.CudaInterface.__dict__[alias], staticmethod)
    finally:
        if import_order == "after" and module_name in sys.modules:
            interface = sys.modules[module_name]
            interface.get_cuda_stream = raw_original
            interface.CudaInterface.get_raw_stream = staticmethod(raw_original)
            for name, alias in names.items():
                setattr(interface.CudaInterface, alias, staticmethod(originals[name]))
        shared.pytest_configure(config)


def test_student_host_guard_restores_framework(request: pytest.FixtureRequest,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore guarded CUDA identities, Dynamo captures and ordinary setup."""
    import os
    import tests.conftest as shared
    import torch._dynamo.device_interface as device_interface
    import torch._dynamo.trace_rules as trace_rules

    if os.environ.get("CAT_TEST_HOST_ONLY") != "1":
        pytest.skip("requires opt-in host guard")
    config = request.config
    originals = dict(config._cat_cuda_originals)
    guarded = {name: getattr(torch.cuda, name) for name in originals}
    assert device_interface.CudaInterface.Event is torch.cuda.Event
    assert device_interface.CudaInterface.Stream is torch.cuda.Stream
    shared.pytest_unconfigure(config)
    try:
        for name, original in originals.items():
            assert getattr(torch.cuda, name) is original
            if name in device_interface.CudaInterface.__dict__:
                assert getattr(device_interface.CudaInterface, name) is original
        assert not set(guarded.values()).intersection(trace_rules.get_torch_obj_rule_map())
        assert isinstance(torch.cuda.Event, type)
        assert isinstance(torch.cuda.Stream, type)
        with monkeypatch.context() as context:
            context.delenv("CAT_TEST_HOST_ONLY")
            ordinary = SimpleNamespace()
            shared.pytest_configure(ordinary)
            assert not hasattr(ordinary, "_cat_host_guard")
            assert all(getattr(torch.cuda, name) is original for name, original in originals.items())
    finally:
        shared.pytest_configure(config)


@pytest.mark.parametrize("phase", ["fresh", "reuse"])
@pytest.mark.parametrize("row_name", ["checkpoint", "terminal"])
@pytest.mark.parametrize("metric", ["accuracy", "cross_entropy"])
@pytest.mark.parametrize("damage", ["valid", "code", "expected", "missing_raw", "raw_string",
                                    "bad_hex", "finite_bits", "classification", "sign", "range_bool",
                                    "range_inside", "range_cross_entropy", "field", "checkpoint", "step",
                                    "unrelated_only", "unrelated_before", "unrelated_after",
                                    "unrelated_finite", "finite"])
def test_student_connected_actual_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         phase: str, row_name: str, metric: str, damage: str) -> None:
    """Exercise real configuration, identity, worker and evaluation on the host."""
    import os
    from experiments import measurements, outputs
    from experiments.workloads import _reference
    from tests.experiments.test_training_sections import _Workload

    if os.environ.get("CAT_TEST_HOST_ONLY") != "1":
        pytest.skip("requires opt-in host guard")
    isolated_cache = tmp_path / "native_absent"
    assert not isolated_cache.exists()
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(isolated_cache))
    monkeypatch.setattr(outputs, "_collect_gpu_runtime_context", lambda: {
        "availability": "unavailable", "hardware_name": None, "gpu_uuid": None,
        "driver_version": None, "driver_max_cuda_version": None, "local_toolkit_cuda_version": None})
    monkeypatch.setattr(_reference, "seed_process", lambda config: None)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda config: None)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda config: None)
    events = []
    for name in ("verify_ordinary_reusable_or_block", "_verify_ordinary_vision_loaded_identity",
                 "_validate_vision_snapshot_index"):
        original = getattr(runner, name)
        def observe(*args: object, _name: str = name, _original: object = original, **kwargs: object) -> object:
            """Observe real verification without replacing its result."""
            events.append((_name, "entry"))
            try:
                value = _original(*args, **kwargs)
            except Exception:
                events.append((_name, "failure"))
                raise
            events.append((_name, "return"))
            return value
        monkeypatch.setattr(runner, name, observe)
    original_recorder = measurements.UnifiedMeasurements

    class HostRecorder(original_recorder):
        """Keep recorder logic and replace only its device event backend."""
        def __init__(self, *args: object, **kwargs: object) -> None:
            """Construct a real recorder using host-only event operations."""
            super().__init__(*args, **kwargs, event_factory=HostEvent,
                             synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0)

    monkeypatch.setattr(measurements, "UnifiedMeasurements", HostRecorder)

    def build(config: object, *, recorder_factory: object) -> object:
        """Build a host workload with the actual Student model and evaluator."""
        workload = _Workload(planned_steps=257)
        workload.model = mnist.StudentMNIST49Linear()
        workload.train_loader = range(235)
        workload.evaluation_loader = [(torch.zeros(2, 1, 28, 28), torch.tensor([0, 1]))]
        assert torch.isfinite(torch.tensor(mnist._evaluate(workload.model, workload.evaluation_loader, 0)[
            "validation_cross_entropy"]))
        with torch.no_grad():
            workload.model.linear.weight.fill_(float("nan"))
        assert not torch.isfinite(torch.tensor(mnist._evaluate(workload.model, workload.evaluation_loader, 0)[
            "validation_cross_entropy"]))
        assert workload.model.training
        parameters = _reference._model_parameter_provenance(
            workload.model, tuple(workload.model.named_parameters()))
        workload._model_provenance = {"class": type(workload.model).__qualname__,
                                      "parameters": parameters,
                                      "groups": [{"members": [item["name"] for item in parameters],
                                                  "kind": "test_no_update"}]}
        workload.metadata = {"vision_raw_data_identity": mnist._verify_vision_raw_data(config, "MNIST")}
        def evaluate() -> dict[str, float]:
            """Translate real evaluation values to the Student terminal fields."""
            values = mnist._evaluate(workload.model, workload.evaluation_loader, 0)
            return {"test_accuracy": values["validation_accuracy"],
                    "test_cross_entropy": values["validation_cross_entropy"]}
        workload.evaluator = evaluate
        return mnist._with_mnist_checkpoints(config, workload, name_prefix="student_mnist49")

    monkeypatch.setattr(runner, "_build_workload", build)
    def mutate(result: Path) -> None:
        """Change one quality error while keeping the real result and identities."""
        summary_path = result / "summary.json"
        metrics_path = result / "metrics.jsonl"
        summary = json.loads(summary_path.read_text())
        rows = [json.loads(line) for line in metrics_path.read_text().splitlines()]
        quality = [row for row in rows if row.get("row_type") == "checkpoint"]
        row = quality[0 if row_name == "checkpoint" else -1]
        checkpoint = "epoch_1" if row_name == "checkpoint" else "terminal"
        field = ("checkpoint_" if row_name == "checkpoint" else "") + "test_" + metric
        errors = summary["checks"]["quality"]["errors"]
        if metric == "accuracy":
            source = dict(row)
            source[field] = float("nan")
            if row_name == "checkpoint":
                terminal, extra = _vision_quality_errors({}, {"_checkpoint_metric_rows": [source]}, 257)
                row[field] = extra["_checkpoint_metric_rows"][0][field]
            else:
                terminal, _ = _vision_quality_errors(source, {}, 257)
                row[field] = terminal[field]
            errors.extend(terminal["_quality_errors"])
        error = next(item for item in errors if item["field"] == field
                     and item["observed"]["checkpoint_id"] == checkpoint)
        if damage == "code":
            error["code"] = "fabricated"
        elif damage == "expected":
            error["expected"] = "wrong"
        elif damage == "missing_raw":
            error["observed"].pop("raw")
        elif damage == "raw_string":
            error["observed"]["raw"] = "nan"
        elif damage == "bad_hex":
            error["observed"]["raw"]["float64_bits"] = "z" * 16
        elif damage == "finite_bits":
            error["observed"]["raw"]["float64_bits"] = struct.pack(">d", 0.5).hex()
        elif damage == "classification":
            error["observed"]["raw"]["classification"] = "positive_infinity"
        elif damage == "sign":
            error["observed"]["raw"] = {"classification": "negative_infinity",
                                         "float64_bits": struct.pack(">d", float("inf")).hex()}
        elif damage.startswith("range_"):
            error.update(code="accuracy_out_of_range", expected="[0, 1]")
            error["observed"]["raw"] = {"range_bool": True, "range_inside": 0.5,
                                        "range_cross_entropy": 1.5}[damage]
            if damage == "range_cross_entropy" and metric == "accuracy":
                error["observed"]["raw"] = 0.5
        elif damage == "field":
            error["field"] = "unrelated_field"
        elif damage == "checkpoint":
            error["observed"]["checkpoint_id"] = "other"
        elif damage == "step":
            error["global_step"] += 1
        elif damage == "finite":
            row[field] = 0.5
            error["global_step"] += 1
        elif damage.startswith("unrelated_"):
            other = {**error, "field": "unrelated_field", "observed": {"checkpoint_id": "other", "raw": 0}}
            if damage in {"unrelated_only", "unrelated_finite"}:
                errors.remove(error)
            if damage == "unrelated_finite":
                row[field] = 0.5
            if damage == "unrelated_before":
                errors.insert(0, other)
            else:
                errors.append(other)
        summary_path.write_text(json.dumps(summary))
        metrics_path.write_text("".join(json.dumps(item) + "\n" for item in rows))

    def worker(*, resolved_toml_path: Path, result_dir: Path, evidence_mode: str,
               source_config_path: Path, bindings_path: Path | None) -> None:
        """Run the real worker in process without creating a child process."""
        runner.run_worker(resolved_toml=resolved_toml_path, result_dir=result_dir,
                          evidence_mode=evidence_mode, source_config=source_config_path,
                          bindings_path=bindings_path)
        if phase == "fresh":
            mutate(result_dir)
    monkeypatch.setattr(runner, "launch_fresh_worker", worker)
    accepted = damage in {"valid", "unrelated_before", "unrelated_after", "unrelated_finite"}
    if phase == "reuse":
        result = runner.run_experiment(BOUNDED, tmp_path)
        mutate(result)
    events.clear()
    if not accepted:
        with pytest.raises(runner.ExistingResultError):
            runner.run_experiment(BOUNDED, tmp_path)
        assert events == [("verify_ordinary_reusable_or_block", "entry"),
                          ("verify_ordinary_reusable_or_block", "return"),
                          ("_verify_ordinary_vision_loaded_identity", "entry"),
                          ("_verify_ordinary_vision_loaded_identity", "return"),
                          ("_validate_vision_snapshot_index", "entry"),
                          ("_validate_vision_snapshot_index", "failure")]
        return
    result = runner.run_experiment(BOUNDED, tmp_path)
    provenance = json.loads((result / "provenance.json").read_text())
    summary = json.loads((result / "summary.json").read_text())
    assert summary["peak_cuda_allocated_bytes"] is None
    assert summary["peak_cuda_reserved_bytes"] is None
    assert any(item["code"] == "cuda_peak_memory_unavailable" for item in summary["checks"]["memory"]["errors"])
    assert not isolated_cache.exists()
    assert all(provenance["execution_identity"][name] is None for name in (
        "native_binary_sha256", "native_manifest_sha256", "native_build_identity_digest"))
    assert provenance["source_config"] == BOUNDED.as_posix()
    assert all(provenance["execution_identity"][name] for name in (
        "git_commit", "python_sources_sha256", "native_sources_sha256", "uv_lock_sha256"))
    assert provenance["execution_identity"]["prepared_data_manifest_sha256"] == hashlib.sha256(
        Path("data/manifest.json").read_bytes()).hexdigest()
    assert json.loads((result / "status.json").read_text())["completed_global_step"] == 256
    before = {path.relative_to(result): path.read_bytes() for path in result.rglob("*") if path.is_file()}
    assert runner.run_experiment(BOUNDED, tmp_path) == result
    assert not isolated_cache.exists()
    assert events[-6:] == [("verify_ordinary_reusable_or_block", "entry"),
                           ("verify_ordinary_reusable_or_block", "return"),
                           ("_verify_ordinary_vision_loaded_identity", "entry"),
                           ("_verify_ordinary_vision_loaded_identity", "return"),
                           ("_validate_vision_snapshot_index", "entry"),
                           ("_validate_vision_snapshot_index", "return")]
    assert before == {path.relative_to(result): path.read_bytes() for path in result.rglob("*") if path.is_file()}


def test_student_writer_evaluates_saved_models_and_validates_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Evaluate real saved states and validate their identities and test metrics."""
    config = load_and_validate_config(BOUNDED)
    config = replace(config, training=replace(config.training, max_steps=470))
    model = torch.nn.Linear(2, 2)
    estimator = SimpleNamespace(snapshot_state=lambda: {"value": model.weight.detach().clone()})
    writer = scientific_snapshot_writer(config=config, model=model, planned_optimizer_steps=470,
                                       runtime_getter=lambda: SimpleNamespace(estimator=estimator),
                                       name_prefix="student_mnist49",
                                       evaluation_role_prefix="student_mnist49_checkpoint")
    recorder = UnifiedMeasurements(tmp_path, event_capacity=470, event_factory=HostEvent,
                                   synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0,
                                   workload=SimpleNamespace(model=model))
    recorder.begin_trajectory()
    for step in range(1, 471):
        recorder.begin_step(step - 1)
        for section in CANONICAL_SECTION_IDS:
            recorder.begin_section(section, step - 1)
            recorder.end_section(section, step - 1, outcome="completed")
        recorder.end_step(step - 1, outcome="completed")
        recorder.record_completed_work(step=step - 1, examples=2)
        if step in (235, 470):
            with torch.no_grad():
                model.weight.copy_(torch.tensor([[float(step), 0.0], [0.0, float(step)]]))
                model.bias.zero_()
            boundary = recorder.snapshot_boundary()
            entry = writer(result_dir=tmp_path, global_step=step, epoch=f"epoch_{step // 235}",
                           resolved_toml_sha256="a" * 64, cumulative_training_wall_time_seconds=boundary)
            recorder.record_snapshot_completion(entry, completed_global_step=step,
                checkpoint_id=f"epoch_{step // 235}", cumulative_training_wall_time_seconds=boundary,
                checkpoint_artifact_completion_elapsed_seconds=0.1, runtime=None)
    model.eval()
    original = {key: value.clone() for key, value in model.state_dict().items()}
    batches = [(torch.tensor([[0.01, 0.0], [0.0, 0.01]]), torch.tensor([0, 1]))]
    evaluator = mnist._mnist_checkpoint_evaluator(config=config,
        workload=SimpleNamespace(model=model, evaluation_loader=batches),
        schedule={235: "epoch_1", 470: "epoch_2"})
    rows = evaluator(result_dir=tmp_path, terminal_metadata=SimpleNamespace(
        provenance={"resolved_toml_sha256": "a" * 64}), completed_steps=470)["_checkpoint_metric_rows"]
    index = json.loads((tmp_path / "snapshots" / "index.json").read_text())
    saved = [torch.load(tmp_path / row["path"], map_location="cpu", weights_only=False)
             for row in index["snapshots"]]
    assert saved[0]["estimator_state"]["value"][0, 0] == 235
    assert saved[1]["estimator_state"]["value"][0, 0] == 470
    assert [row["checkpoint_id"] for row in rows] == ["epoch_1", "epoch_2"]
    assert rows[0]["checkpoint_test_cross_entropy"] > rows[1]["checkpoint_test_cross_entropy"]
    assert all(row["checkpoint_test_accuracy"] == 1.0 for row in rows)
    assert not model.training
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, original[key])
    monkeypatch.setattr(runner, "load_ordinary_status", lambda root: SimpleNamespace(
        state="completed", completed_global_step=469))
    terminal = {"row_type": "checkpoint", "completed_global_step": 470,
                "test_accuracy": 1.0, "test_cross_entropy": 0.1}
    for row in rows:
        row["row_type"] = "checkpoint"
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in [*rows, terminal]))
    (tmp_path / "summary.json").write_text(json.dumps({"checks": {"quality": {"state": "ok", "errors": []}}}))
    runner._validate_vision_snapshot_index(tmp_path, config=config, resolved_digest="a" * 64)
    rows[0]["checkpoint_test_accuracy"] = None
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in [*rows, terminal]))
    with pytest.raises(runner.ExistingResultError, match="no relevant error"):
        runner._validate_vision_snapshot_index(tmp_path, config=config, resolved_digest="a" * 64)
    error = {"code": "nonfinite_quality", "global_step": 234, "field": "checkpoint_test_accuracy",
             "expected": "finite", "observed": {"checkpoint_id": "epoch_1", "raw": {
                 "classification": "nan", "float64_bits": struct.pack(">d", float("nan")).hex()}},
             "message": "invalid"}
    summary = {"checks": {"quality": {"state": "error", "errors": [error]}}}
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    runner._validate_vision_snapshot_index(tmp_path, config=config, resolved_digest="a" * 64)
    error["observed"]["checkpoint_id"] = "epoch_2"
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(runner.ExistingResultError, match="no relevant error"):
        runner._validate_vision_snapshot_index(tmp_path, config=config, resolved_digest="a" * 64)
    index_path = tmp_path / "snapshots" / "index.json"
    original_index = json.loads(index_path.read_text())
    for field in ("producer_result", "producer_config", "producer_resolved_toml_sha256"):
        damaged = json.loads(json.dumps(original_index))
        damaged["snapshots"][1][field] = "wrong"
        index_path.write_text(json.dumps(damaged))
        with monkeypatch.context() as guard:
            guard.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("loaded before identity validation"))
            with pytest.raises(ValueError, match="producer"):
                evaluator(result_dir=tmp_path, terminal_metadata=SimpleNamespace(
                    provenance={"resolved_toml_sha256": "a" * 64}), completed_steps=470)
    for damage in ("missing", "duplicate", "suffix", "escape"):
        damaged = json.loads(json.dumps(original_index))
        if damage == "missing":
            damaged["snapshots"].pop()
        elif damage == "duplicate":
            damaged["snapshots"].append(dict(damaged["snapshots"][0]))
        elif damage == "suffix":
            damaged["snapshots"][1]["step"] = 471
        else:
            damaged["snapshots"][0]["path"] = "../escape.pt"
        index_path.write_text(json.dumps(damaged))
        with pytest.raises(ValueError):
            evaluator(result_dir=tmp_path, terminal_metadata=SimpleNamespace(
                provenance={"resolved_toml_sha256": "a" * 64}), completed_steps=470)
    index_path.write_text(json.dumps(original_index))
    snapshot = tmp_path / original_index["snapshots"][0]["path"]
    snapshot.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="file evidence"):
        evaluator(result_dir=tmp_path, terminal_metadata=SimpleNamespace(
            provenance={"resolved_toml_sha256": "a" * 64}), completed_steps=470)


def test_student_builder_passes_snapshot_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Size the CAT recorder for the longest interval between snapshots."""
    config = load_and_validate_config(BOUNDED)
    monkeypatch.setattr(mnist, "_seed_process", lambda config: None)
    monkeypatch.setattr(mnist.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mnist, "_build_model_with_initialisation_stream", lambda *args, **kwargs: SimpleNamespace(train=lambda: None))
    monkeypatch.setattr(mnist, "build_student_mnist49_data", lambda config: (range(235), ()))
    monkeypatch.setattr(mnist, "_build_student_mnist49_geometry", lambda *args: None)
    monkeypatch.setattr(mnist, "ensure_lowrank_extension_loaded", lambda *args: None)
    monkeypatch.setattr(mnist.torch, "empty", lambda *args, **kwargs: None)
    monkeypatch.setattr(mnist.torch, "zeros", lambda *args, **kwargs: None)
    monkeypatch.setattr(mnist.torch, "full", lambda *args, **kwargs: None)
    captured = {}
    def capture(**kwargs: object) -> None:
        captured.update(kwargs)
        raise RuntimeError("captured")
    monkeypatch.setattr(mnist, "build_public_cat_step", capture)
    with pytest.raises(RuntimeError, match="captured"):
        mnist.build_student_mnist49_workload(config)
    assert captured["planned_steps"] == 257
    assert captured["event_capacity"] == 235


def test_student_public_builder_attaches_checkpoint_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Attach the scientific writer and post-training evaluator to Student workloads."""
    config = load_and_validate_config(BOUNDED)
    workload = SimpleNamespace(model=torch.nn.Linear(2, 2), train_loader=range(235),
                               evaluation_loader=[], metadata={"cat_runtime": None},
                               evaluator=lambda: {"test_accuracy": 0.5, "test_cross_entropy": 1.0})
    monkeypatch.setattr(mnist, "build_student_mnist49_workload", lambda *args, **kwargs: workload)
    result = mnist.build_mnist_workload(config)
    assert result.snapshot_after_steps == {235: "epoch_1"}
    assert callable(result.snapshot_writer)
    assert callable(result.evaluate_after_training_range)
    assert result.evaluator()["test_accuracy"] == 0.5


def test_student_loader_retains_short_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the actual loader with a canonical-sized in-memory dataset."""
    from torchvision import datasets

    class MemoryMNIST(torch.utils.data.Dataset):
        """Supply canonical member counts without reading external data."""
        def __init__(self, *, train: bool, **kwargs: object) -> None:
            self.count = 60000 if train else 10000

        def __len__(self) -> int:
            return self.count

        def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
            return torch.tensor(index), index % 10

    config = load_and_validate_config(BOUNDED)
    config = replace(config, data=replace(config.data, num_workers=0, pin_memory=False))
    monkeypatch.setattr(mnist, "_path_is_file", lambda path: True)
    monkeypatch.setattr(mnist, "_verify_vision_raw_data", lambda *args: {})
    monkeypatch.setattr(mnist, "_verify_vision_tensors", lambda *args, **kwargs: None)
    monkeypatch.setattr(datasets, "MNIST", MemoryMNIST)
    train, _ = mnist.build_student_mnist49_data(config)
    lengths = [len(target) for _, target in train]
    assert len(train) == vision_config_steps_per_epoch(config) == 235
    assert lengths == [256] * 234 + [96]


def test_student_worker_rejects_loader_length_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a Student loader that disagrees with the resolved epoch length."""
    from experiments.outputs import OrdinaryResultStatus
    from experiments.workloads import _reference

    config = load_and_validate_config(BOUNDED)
    status = OrdinaryResultStatus("cat_status_v1", "running", -1, None, None, None, None)
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *_: status)
    monkeypatch.setattr(runner, "load_toml", lambda *_: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(runner, "_load_bindings", lambda *_: {})
    monkeypatch.setattr(runner, "_ordinary_terminal_metadata", lambda *args: SimpleNamespace())
    monkeypatch.setattr(_reference, "seed_process", lambda *_: None)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *_: None)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *_: None)
    monkeypatch.setattr(runner, "_ordinary_recorder_factory", lambda *args: None)
    monkeypatch.setattr(runner, "_build_workload", lambda *args, **kwargs: SimpleNamespace(train_loader=range(234)))
    monkeypatch.setattr(runner, "_finalize_worker_failure", lambda *args, **kwargs: None)
    with pytest.raises(runner.ConfigError, match="loader length disagrees"):
        runner.run_worker(resolved_toml=tmp_path / "resolved.toml", result_dir=tmp_path,
                          evidence_mode="canonical")


@pytest.mark.parametrize("invalid", [False, True])
def test_student_fresh_and_reuse_validate_quality(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: bool) -> None:
    """Apply the same real Student validator after fresh execution and on reuse."""
    config = load_and_validate_config(BOUNDED)
    config = replace(config, training=replace(config.training, max_steps=1))
    result = tmp_path / "result"
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda *_: tmp_path)
    monkeypatch.setattr(runner, "_run_result_path", lambda *args, **kwargs: result)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **kwargs: {})
    monkeypatch.setattr(runner, "verify_ordinary_reusable_or_block", lambda root, **kwargs: root)
    monkeypatch.setattr(runner, "_verify_ordinary_vision_loaded_identity", lambda *args: None)
    monkeypatch.setattr(runner, "load_ordinary_status", lambda root: SimpleNamespace(
        state="completed", completed_global_step=0))
    def worker(**kwargs: object) -> None:
        """Publish an isolated host result without launching a device worker."""
        (result / "provenance.json").write_text("{}")
        (result / "summary.json").write_text(json.dumps({"checks": {"quality": {"state": "ok", "errors": []}}}))
        terminal = {"row_type": "checkpoint", "completed_global_step": 1,
                    "test_accuracy": None if invalid else 0.8, "test_cross_entropy": 0.5}
        (result / "metrics.jsonl").write_text(json.dumps(terminal) + "\n")
    monkeypatch.setattr(runner, "launch_fresh_worker", worker)
    if invalid:
        with pytest.raises(runner.ExistingResultError, match="no relevant error"):
            runner.run_experiment(BOUNDED, tmp_path)
        with pytest.raises(runner.ExistingResultError, match="no relevant error"):
            runner.run_experiment(BOUNDED, tmp_path)
    else:
        assert runner.run_experiment(BOUNDED, tmp_path) == result
        assert runner.run_experiment(BOUNDED, tmp_path) == result


@pytest.mark.parametrize("phase", ["fresh", "reuse"])
@pytest.mark.parametrize("metric", ["accuracy", "cross_entropy"])
@pytest.mark.parametrize("damage", ["valid", "field", "step"])
def test_student_saved_quality_fresh_and_reuse(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str, metric: str, damage: str) -> None:
    """Validate real saved checkpoints through both ordinary runner paths."""
    config = load_and_validate_config(BOUNDED)
    config = replace(config, training=replace(config.training, max_steps=471))
    result = tmp_path / "result"
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda *_: tmp_path)
    monkeypatch.setattr(runner, "_run_result_path", lambda *args, **kwargs: result)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **kwargs: {})
    monkeypatch.setattr(runner, "verify_ordinary_reusable_or_block", lambda root, **kwargs: root)
    monkeypatch.setattr(runner, "_verify_ordinary_vision_loaded_identity", lambda *args: None)
    monkeypatch.setattr(runner, "load_ordinary_status", lambda root: SimpleNamespace(
        state="completed", completed_global_step=470))

    def damage_summary() -> None:
        """Change one saved error while leaving all other evidence intact."""
        path = result / "summary.json"
        summary = json.loads(path.read_text())
        error = next(item for item in summary["checks"]["quality"]["errors"]
                     if item["observed"]["checkpoint_id"] == "epoch_1")
        if damage == "field":
            error["field"] = "test_" + metric
        elif damage == "step":
            error["global_step"] += 1
        path.write_text(json.dumps(summary))

    def worker(**kwargs: object) -> None:
        """Write actual snapshots and producer-shaped quality errors on the host."""
        model = torch.nn.Linear(2, 2)
        writer = scientific_snapshot_writer(config=config, model=model, planned_optimizer_steps=471,
                                           name_prefix="student_mnist49",
                                           evaluation_role_prefix="student_mnist49_checkpoint")
        recorder = UnifiedMeasurements(result, event_capacity=471, event_factory=HostEvent,
                                       synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0,
                                       workload=SimpleNamespace(model=model))
        digest = hashlib.sha256((result / "resolved.toml").read_bytes()).hexdigest()
        recorder.begin_trajectory()
        for step in range(1, 471):
            recorder.begin_step(step - 1)
            for section in CANONICAL_SECTION_IDS:
                recorder.begin_section(section, step - 1)
                recorder.end_section(section, step - 1, outcome="completed")
            recorder.end_step(step - 1, outcome="completed")
            recorder.record_completed_work(step=step - 1, examples=2)
            if step in (235, 470):
                boundary = recorder.snapshot_boundary()
                entry = writer(result_dir=result, global_step=step, epoch=f"epoch_{step // 235}",
                               resolved_toml_sha256=digest, cumulative_training_wall_time_seconds=boundary)
                recorder.record_snapshot_completion(entry, completed_global_step=step,
                    checkpoint_id=f"epoch_{step // 235}", cumulative_training_wall_time_seconds=boundary,
                    checkpoint_artifact_completion_elapsed_seconds=0.1, runtime=None)
        evaluator = mnist._mnist_checkpoint_evaluator(config=config,
            workload=SimpleNamespace(model=model, evaluation_loader=[
                (torch.tensor([[1.0, 0.0], [0.0, 1.0]]), torch.tensor([0, 1]))]),
            schedule={235: "epoch_1", 470: "epoch_2"})
        extra = evaluator(result_dir=result, terminal_metadata=SimpleNamespace(
            provenance={"resolved_toml_sha256": digest}), completed_steps=471)
        rows = extra["_checkpoint_metric_rows"]
        rows[0]["checkpoint_test_" + metric] = float("nan")
        rows[1]["checkpoint_test_accuracy"] = 2.0
        terminal, extra = _vision_quality_errors({"test_accuracy": 0.5, "test_cross_entropy": float("nan")},
                                                 extra, 471)
        errors = terminal.pop("_quality_errors")
        terminal.update(row_type="checkpoint", completed_global_step=471)
        for row in extra["_checkpoint_metric_rows"]:
            row["row_type"] = "checkpoint"
        (result / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in
            [*extra["_checkpoint_metric_rows"], terminal]))
        (result / "summary.json").write_text(json.dumps({"checks": {"quality": {
            "state": "error", "errors": errors}}}))
        (result / "provenance.json").write_text("{}")
        if phase == "fresh" and damage != "valid":
            damage_summary()

    monkeypatch.setattr(runner, "launch_fresh_worker", worker)
    if phase == "reuse":
        assert runner.run_experiment(BOUNDED, tmp_path) == result
        if damage != "valid":
            damage_summary()
    if damage == "valid":
        assert runner.run_experiment(BOUNDED, tmp_path) == result
        assert runner.run_experiment(BOUNDED, tmp_path) == result
    else:
        with pytest.raises(runner.ExistingResultError, match="no relevant error"):
            runner.run_experiment(BOUNDED, tmp_path)


@pytest.mark.parametrize("phase", ["fresh", "reuse"])
@pytest.mark.parametrize("row_name", ["checkpoint", "terminal"])
@pytest.mark.parametrize("metric", ["accuracy", "cross_entropy"])
@pytest.mark.parametrize("damage", [False, True])
def test_student_connected_result_quality(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str, row_name: str,
        metric: str, damage: bool) -> None:
    """Run real result and vision verification around real host-written snapshots."""
    from copy import deepcopy
    from experiments.config import load_toml, resolve_extends, validate_resolved_config
    from experiments.outputs import OrdinaryTerminalMetadata, load_ordinary_status
    from experiments.training import run_training
    from tests.experiments.test_training_sections import _Workload, _recorder
    from tests.experiments.test_vision_loaded_data_identity import _prepared

    source = BOUNDED
    document = deepcopy(resolve_extends(source, load_toml(source)))
    document["CAT"] = {"enabled": False}
    document["control"] = {"kind": "full_exact"}
    data_root = tmp_path / "data"
    identity = _prepared(data_root, "MNIST", train_count=2, test_count=1)
    document["data"].update(root=data_root.relative_to(runner.REPO_ROOT).as_posix(),
        prepared_manifest=(data_root / "manifest.json").relative_to(runner.REPO_ROOT).as_posix(),
        num_workers=0, pin_memory=False)
    document["training"]["max_steps"] = 257
    config = validate_resolved_config(document, source_config=source)
    result = tmp_path / "result"
    execution = {"test": "host", "prepared_data_manifest_sha256": identity["manifest_sha256"]}
    monkeypatch.setattr(runner, "load_toml", lambda *_: document)
    monkeypatch.setattr(runner, "resolve_extends", lambda *args: args[1])
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda *_: tmp_path)
    monkeypatch.setattr(runner, "_run_result_path", lambda *args, **kwargs: result)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **kwargs: execution)
    events = []
    for name in ("verify_ordinary_reusable_or_block", "_verify_ordinary_vision_loaded_identity",
                 "_validate_vision_snapshot_index"):
        original = getattr(runner, name)
        def observe(*args, _name=name, _original=original, **kwargs):
            events.append((_name, "entry"))
            try:
                value = _original(*args, **kwargs)
            except Exception:
                events.append((_name, "failure"))
                raise
            events.append((_name, "return"))
            return value
        monkeypatch.setattr(runner, name, observe)

    def corrupt() -> None:
        """Damage one error while preserving the other producer records."""
        path = result / "summary.json"
        summary = json.loads(path.read_text())
        identity_name = "epoch_1" if row_name == "checkpoint" else "terminal"
        field = ("checkpoint_" if row_name == "checkpoint" else "") + "test_" + metric
        error = next(item for item in summary["checks"]["quality"]["errors"]
                     if item["field"] == field and item["observed"]["checkpoint_id"] == identity_name)
        error["observed"]["raw"]["float64_bits"] = struct.pack(">d", 0.5).hex()
        path.write_text(json.dumps(summary))

    def worker(**kwargs: object) -> None:
        """Publish one host trajectory at the worker boundary."""
        workload = _Workload(planned_steps=257)
        workload.model = torch.nn.Linear(1, 1, bias=False)
        workload.train_loader = range(235)
        workload.evaluation_loader = ()
        workload.evaluator = lambda: {"test_accuracy": float("nan") if metric == "accuracy" else 1.1,
                                      "test_cross_entropy": float("nan") if metric == "cross_entropy" else 0.5}
        monkeypatch.setattr(mnist, "_evaluate", lambda *args: {
            "validation_accuracy": float("nan") if metric == "accuracy" else 0.5,
            "validation_cross_entropy": float("nan") if metric == "cross_entropy" else 0.5})
        mnist._with_mnist_checkpoints(config, workload, name_prefix="student_mnist49")
        digest = hashlib.sha256((result / "resolved.toml").read_bytes()).hexdigest()
        metadata = OrdinaryTerminalMetadata(status=load_ordinary_status(result), seed=config.experiment.seed,
            device="cuda", provenance={"format_version": "cat_provenance_v1", "resolved_toml_sha256": digest,
            "source_config": source.as_posix(), "execution_identity": execution,
            "vision_raw_data_identity": identity, "result_path": result.relative_to(runner.REPO_ROOT).as_posix()})
        recorder = _recorder(result, event_capacity=runner._ordinary_event_capacity(config, workload),
                             workload=workload, config=config)
        run_training(workload=workload, batches=list(range(257)), recorder=recorder,
                     terminal_metadata=metadata, planned_steps=257,
                     snapshot_after_steps=workload.snapshot_after_steps, snapshot_writer=workload.snapshot_writer)
        if damage and phase == "fresh":
            corrupt()

    monkeypatch.setattr(runner, "launch_fresh_worker", worker)
    if phase == "reuse":
        assert runner.run_experiment(source, tmp_path) == result
        if damage:
            corrupt()
    start = len(events)
    if damage:
        with pytest.raises(runner.ExistingResultError, match="no relevant error"):
            runner.run_experiment(source, tmp_path)
        assert events[start:] == [("verify_ordinary_reusable_or_block", "entry"),
                                  ("verify_ordinary_reusable_or_block", "return"),
                                  ("_verify_ordinary_vision_loaded_identity", "entry"),
                                  ("_verify_ordinary_vision_loaded_identity", "return"),
                                  ("_validate_vision_snapshot_index", "entry"),
                                  ("_validate_vision_snapshot_index", "failure")]
    else:
        assert runner.run_experiment(source, tmp_path) == result
        before = {path.relative_to(result): path.read_bytes() for path in result.rglob("*") if path.is_file()}
        assert runner.run_experiment(source, tmp_path) == result
        assert before == {path.relative_to(result): path.read_bytes() for path in result.rglob("*") if path.is_file()}
        assert events[start:start + 6] == [("verify_ordinary_reusable_or_block", "entry"),
                                          ("verify_ordinary_reusable_or_block", "return"),
                                          ("_verify_ordinary_vision_loaded_identity", "entry"),
                                          ("_verify_ordinary_vision_loaded_identity", "return"),
                                          ("_validate_vision_snapshot_index", "entry"),
                                          ("_validate_vision_snapshot_index", "return")]
