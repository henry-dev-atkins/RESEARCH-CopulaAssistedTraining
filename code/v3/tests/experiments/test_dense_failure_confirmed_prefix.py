"""CPU worker checks for host-dense confirmed failure prefixes."""

from pathlib import Path
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import json
import hashlib

import pytest

from experiments import measurements, outputs, runner, training
from experiments.config import load_and_validate_config
from experiments.workloads import synthetic
from tests.experiments.test_synthetic_stream_publication import make_workload, prepare_worker
from tests.experiments.test_training_sections import _record_completed_step, _recorder


@pytest.mark.parametrize("native", [False, True])
def test_substituted_builder_does_not_bind_generated_reader(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, native: bool,
        ) -> None:
    """The worker does not infer builder identity from the generated model."""
    config, workload = make_workload(monkeypatch, "synthetic_gradient_variance")
    del workload._generated_dense_builder
    prepare_worker(monkeypatch, tmp_path, config, workload, fail=True)
    submitted = []
    if native:
        workload.native_control = SimpleNamespace(
            commit=lambda step: submitted.append(step),
            report=lambda: {"completed_global_step": len(submitted), "first_failed_step": -1,
                            "runtime_error": None, "estimator_error": None},
        )
    initialiser = measurements.UnifiedMeasurements.__init__
    recorders = []

    def initialise(self: object, *args: object, **kwargs: object) -> None:
        initialiser(self, *args, **kwargs)
        recorders.append(self)

    monkeypatch.setattr(measurements.UnifiedMeasurements, "__init__", initialise)
    with pytest.raises(RuntimeError, match="injected training failure"):
        runner.run_worker(resolved_toml=tmp_path / "resolved.toml", result_dir=tmp_path,
                          evidence_mode="canonical", source_config=config.source_config)
    recorder = recorders[0]
    assert recorder._generated_dense_reader is None
    assert recorder._native_dense_report_bound is native
    assert outputs.load_ordinary_status(tmp_path).completed_global_step == (11 if native else -1)


@pytest.mark.parametrize("protocol", [
    "synthetic_gradient_variance", "synthetic_gradient_quadratic",
    "synthetic_gradient_toeplitz", "synthetic_heavy_tail_copula",
])
@pytest.mark.parametrize("join_mode", ["success", "first_failure", "later_failure"])
def test_worker_uses_actual_generated_dispatch(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, protocol: str, join_mode: str,
        ) -> None:
    """Worker dispatch reaches the real builder before confirming dense work."""
    if protocol == "synthetic_heavy_tail_copula":
        config = load_and_validate_config(
            "configs/paper-suite/synthetic_heavy_tail_copula/baseline_full_exact/seed0/experiment.toml")
        raw = deepcopy(config.raw)
        raw["training"]["max_steps"] = 257
        config = replace(config, training=replace(config.training, max_steps=257), raw=raw)
        monkeypatch.setattr(synthetic, "_require_cuda_config", lambda _: None)
        monkeypatch.setattr(synthetic, "_torch_device", lambda _: synthetic.torch.device("cpu"))
        workload = runner._build_workload(config)
    else:
        config, workload = make_workload(monkeypatch, protocol)
    dispatch = runner._build_workload
    builder = synthetic.build_generated_gradient_workload
    prepare_worker(monkeypatch, tmp_path, config, workload)
    monkeypatch.setattr(runner, "_build_workload", dispatch)
    calls = []
    events = []
    recorders = []
    trained = []
    initialiser = measurements.UnifiedMeasurements.__init__
    bind = measurements.UnifiedMeasurements.bind_generated_dense_reader
    run_training = training.run_training

    def initialise(self: object, *args: object, **kwargs: object) -> None:
        """Record successful and failed substituted CPU joins."""
        initialiser(self, *args, **kwargs)
        recorders.append(self)

        def join() -> None:
            attempts = sum(event[0] == "join" for event in events) + 1
            events.append(("join", attempts))
            if join_mode == "first_failure" or (join_mode == "later_failure" and attempts > 1):
                raise RuntimeError("CPU join failure")
            events.append(("joined", attempts))

        self.synchronizer = join

    def bind_reader(self: object, reader: object) -> None:
        """Observe reads of the real generated submission counter."""
        def read() -> int:
            value = reader()
            events.append(("read", value))
            return value
        bind(self, read)

    def train(**kwargs: object) -> object:
        """Record worker workload identity while keeping real training."""
        trained.append(kwargs["workload"])
        return run_training(**kwargs)

    monkeypatch.setattr(measurements.UnifiedMeasurements, "__init__", initialise)
    monkeypatch.setattr(measurements.UnifiedMeasurements, "bind_generated_dense_reader", bind_reader)
    monkeypatch.setattr(training, "run_training", train)

    def build(*args: object, **kwargs: object) -> object:
        built = builder(*args, **kwargs)
        calls.append(built)
        move = built.data_to_device

        def fail_input(batch: object, *, step: int) -> object:
            if join_mode == "later_failure" and step == 6:
                recorders[0].snapshot_boundary()
            if step == 12:
                raise RuntimeError("real builder failure")
            return move(batch, step=step)

        built.data_to_device = fail_input
        return built

    monkeypatch.setattr(synthetic, "build_generated_gradient_workload", build)
    with pytest.raises(RuntimeError, match="real builder failure") as error:
        runner.run_worker(resolved_toml=tmp_path / "resolved.toml", result_dir=tmp_path,
                          evidence_mode="canonical", source_config=config.source_config)
    assert len(calls) == 1
    assert trained == calls
    if join_mode == "success":
        assert events == [("join", 1), ("joined", 1), ("read", 12)]
        expected = 11
    elif join_mode == "first_failure":
        assert events == [("join", 1)]
        expected = -1
    else:
        assert events == [("join", 1), ("joined", 1), ("read", 6), ("join", 2)]
        expected = 5
    if join_mode != "success":
        assert any("CPU join failure" in note for note in error.value.__notes__)
    assert outputs.load_ordinary_status(tmp_path).completed_global_step == expected


@pytest.mark.parametrize("failure_step", [0, 12])
@pytest.mark.parametrize("protocol", [
    "synthetic_gradient_variance", "synthetic_gradient_quadratic",
    "synthetic_gradient_toeplitz", "synthetic_heavy_tail_copula",
])
def test_host_dense_failure_publishes_last_confirmed_step(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure_step: int, protocol: str,
        ) -> None:
    """Failed input movement preserves the joined prefix before the failed step."""
    if protocol == "synthetic_heavy_tail_copula":
        source = Path("configs/paper-suite/synthetic_heavy_tail_copula/baseline_full_exact/seed0/experiment.toml")
        config = load_and_validate_config(source)
        raw = deepcopy(config.raw)
        raw["training"]["max_steps"] = 257
        config = replace(config, training=replace(config.training, max_steps=257), raw=raw)
        monkeypatch.setattr(synthetic, "_require_cuda_config", lambda _: None)
        monkeypatch.setattr(synthetic, "_torch_device", lambda _: synthetic.torch.device("cpu"))
        workload = runner._build_workload(config)
    else:
        config, workload = make_workload(monkeypatch, protocol)
    dispatch = runner._build_workload
    builder = synthetic.build_generated_gradient_workload
    prepare_worker(monkeypatch, tmp_path, config, workload)
    monkeypatch.setattr(runner, "_build_workload", dispatch)
    built = []

    def build(*args: object, **kwargs: object) -> object:
        """Inject input failure into the actual generated builder result."""
        instance = builder(*args, **kwargs)
        built.append(instance)
        move = instance.data_to_device

        def fail_input(batch: object, *, step: int) -> object:
            if step == failure_step:
                raise RuntimeError("dense input failure")
            return move(batch, step=step)

        instance.data_to_device = fail_input
        return instance

    monkeypatch.setattr(synthetic, "build_generated_gradient_workload", build)
    with pytest.raises(RuntimeError, match="dense input failure"):
        runner.run_worker(resolved_toml=tmp_path / "resolved.toml", result_dir=tmp_path,
                          evidence_mode="canonical", source_config=config.source_config)
    status = outputs.load_ordinary_status(tmp_path)
    assert status.state == "failed"
    assert status.completed_global_step == failure_step - 1
    assert status.exception_message == "dense input failure"
    assert len(built) == 1


@pytest.mark.parametrize("mode,expected", [("report", 5), ("unavailable", -1), ("malformed", -1),
                                          ("first_join", -1), ("earlier_join", 5)])
def test_native_control_owns_worker_failure_prefix(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str, expected: int,
        ) -> None:
    """Native control wins even when the workload has generated-builder identity."""
    config, workload = make_workload(monkeypatch, "synthetic_gradient_variance")
    prepare_worker(monkeypatch, tmp_path, config, workload)
    commits = []
    joins = []
    reads = []

    def report() -> dict[str, object]:
        assert joins
        reads.append(len(commits))
        if mode == "unavailable":
            raise RuntimeError("native report unavailable")
        if mode == "malformed":
            return {"completed_global_step": 6}
        return {"completed_global_step": min(len(commits), 6), "first_failed_step": -1,
                "runtime_error": None, "estimator_error": None}

    workload.native_control = SimpleNamespace(commit=commits.append, report=report)
    initialiser = measurements.UnifiedMeasurements.__init__
    recorders = []

    def initialise(self: object, *args: object, **kwargs: object) -> None:
        initialiser(self, *args, **kwargs)
        recorders.append(self)

        def join() -> None:
            joins.append(1)
            if mode == "first_join" or (mode == "earlier_join" and len(joins) > 1):
                raise RuntimeError("native join failure")

        self.synchronizer = join

    monkeypatch.setattr(measurements.UnifiedMeasurements, "__init__", initialise)
    move = workload.data_to_device

    def fail_input(batch: object, *, step: int) -> object:
        if mode == "earlier_join" and step == 6:
            recorders[0].snapshot_boundary()
        if step == 12:
            raise RuntimeError("native input failure")
        return move(batch, step=step)

    workload.data_to_device = fail_input
    with pytest.raises(RuntimeError, match="native input failure") as error:
        runner.run_worker(resolved_toml=tmp_path / "resolved.toml", result_dir=tmp_path,
                          evidence_mode="canonical", source_config=config.source_config)
    assert recorders[0]._native_dense_report_bound
    assert recorders[0]._generated_dense_reader is None
    assert outputs.load_ordinary_status(tmp_path).completed_global_step == expected
    if mode == "first_join":
        assert reads == []
    if mode in {"first_join", "earlier_join"}:
        assert any("native join failure" in note for note in error.value.__notes__)
    if mode == "unavailable":
        assert reads and any("native report unavailable" in note for note in error.value.__notes__)
    if mode == "malformed":
        assert reads and any("missing required fields" in note for note in error.value.__notes__)


@pytest.mark.parametrize("mode", ["success", "after_join", "after_write", "completion", "final"])
def test_generated_snapshot_worker_boundaries(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str,
        ) -> None:
    """Use the real two-boundary writer and worker with CPU event substitution."""
    config = load_and_validate_config(
        "configs/test-suite/non_gaussian/synthetic_heavy_tail_copula/snapshot_baseline_two_boundaries/experiment.toml")
    monkeypatch.setattr(synthetic, "_require_cuda_config", lambda _: None)
    monkeypatch.setattr(synthetic, "_torch_device", lambda _: synthetic.torch.device("cpu"))
    dispatch = runner._build_workload
    builder = synthetic.build_generated_gradient_workload
    workload = dispatch(config)
    prepare_worker(monkeypatch, tmp_path, config, workload)
    monkeypatch.setattr(runner, "_build_workload", dispatch)
    joins = []
    boundary_events = []
    built = []
    written = []
    completed = []
    recorders = []
    initialiser = measurements.UnifiedMeasurements.__init__
    completion = measurements.UnifiedMeasurements.record_snapshot_completion

    def initialise(self: object, *args: object, **kwargs: object) -> None:
        initialiser(self, *args, **kwargs)
        recorders.append(self)

        def join() -> None:
            joins.append(1)
            boundary_events.append(("join", len(joins)))
            if mode in {"after_join", "after_write", "completion"} and len(joins) > 1:
                raise RuntimeError("snapshot cleanup join failed")
            boundary_events.append(("joined", len(joins)))

        self.synchronizer = join

    def build(*args: object, **kwargs: object) -> object:
        instance = builder(*args, **kwargs)
        built.append(instance)
        writer = instance.snapshot_writer

        def write(**values: object) -> object:
            step = values["global_step"]
            boundary_events.append(("write", step))
            if mode == "after_join" and step == 256:
                raise RuntimeError("snapshot after_join failure")
            entry = writer(**values)
            written.append(entry)
            if (mode == "after_write" and step == 256) or (mode == "final" and step == 512):
                raise RuntimeError(f"snapshot {mode} failure")
            return entry

        instance.snapshot_writer = write
        return instance

    def record(self: object, entry: object, **kwargs: object) -> None:
        if mode == "completion" and kwargs["completed_global_step"] == 256:
            raise RuntimeError("snapshot completion failure")
        completion(self, entry, **kwargs)
        boundary_events.append(("completion", kwargs["completed_global_step"]))
        completed.append((entry, kwargs["completed_global_step"], self._generated_dense_confirmed,
                          kwargs["checkpoint_id"]))

    monkeypatch.setattr(measurements.UnifiedMeasurements, "__init__", initialise)
    monkeypatch.setattr(measurements.UnifiedMeasurements, "record_snapshot_completion", record)
    monkeypatch.setattr(synthetic, "build_generated_gradient_workload", build)
    if mode == "success":
        runner.run_worker(resolved_toml=tmp_path / "resolved.toml", result_dir=tmp_path,
                          evidence_mode="canonical", source_config=config.source_config)
        assert outputs.load_ordinary_status(tmp_path).completed_global_step == 511
        assert len(joins) == 2
    else:
        with pytest.raises(RuntimeError, match=f"snapshot {mode} failure") as error:
            runner.run_worker(resolved_toml=tmp_path / "resolved.toml", result_dir=tmp_path,
                              evidence_mode="canonical", source_config=config.source_config)
        assert outputs.load_ordinary_status(tmp_path).completed_global_step == (511 if mode == "final" else 255)
        if mode != "final":
            assert any("snapshot cleanup join failed" in note for note in error.value.__notes__)
        assert len(joins) == 2
    assert len(built) == 1
    index = tmp_path / "snapshots" / "index.json"
    rows = json.loads(index.read_text(encoding="utf-8"))["snapshots"] if index.exists() else []
    assert len(rows) == len(written)
    assert len(completed) == (2 if mode == "success" else 1 if mode == "final" else 0)
    for entry, prefix, confirmed, checkpoint_id in completed:
        matches = [row for row in rows if row["path"] == entry["path"]]
        assert len(matches) == 1
        row = matches[0]
        path = Path(row["path"])
        assert not path.is_absolute() and ".." not in path.parts and path.parts[0] == "snapshots"
        data = (tmp_path / path).read_bytes()
        assert row["path"] == entry["path"]
        assert row["sha256"] == entry["sha256"] == hashlib.sha256(data).hexdigest()
        assert row["byte_length"] == entry["byte_length"] == len(data)
        assert row["checkpoint_id"] == checkpoint_id
        assert row["completed_global_step"] == row["completed_optimizer_steps"] == row["step"] == prefix == confirmed
    completed_paths = {entry["path"] for entry, *_ in completed}
    for row in rows:
        if row["path"] not in completed_paths:
            assert "completed_global_step" not in row
    if mode == "success":
        assert [prefix for _, prefix, _, _ in completed] == [256, 512]
        assert boundary_events == [("join", 1), ("joined", 1), ("write", 256),
                                   ("completion", 256), ("join", 2), ("joined", 2),
                                   ("write", 512), ("completion", 512)]
    elif mode == "final":
        assert [prefix for _, prefix, _, _ in completed] == [256]
        assert boundary_events == [("join", 1), ("joined", 1), ("write", 256),
                                   ("completion", 256), ("join", 2), ("joined", 2),
                                   ("write", 512)]
    else:
        assert boundary_events[0:2] == [("join", 1), ("joined", 1)]
        assert boundary_events[-1] == ("join", 2)


@pytest.mark.parametrize("route,expected", [("heavy_tail", -1), ("federated", -1)])
def test_real_worker_and_training_exclude_cat_with_cpu_doubles(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, route: str, expected: int,
        ) -> None:
    """Real dispatch and training use supplied CAT evidence with recorder and workload doubles."""
    from experiments.workloads import federated

    _, workload = make_workload(monkeypatch, "synthetic_gradient_variance")
    source = ("configs/test-suite/federated_cifar10_resnet18/reference_condition/experiment.toml"
              if route == "federated" else
              "configs/test-suite/non_gaussian/synthetic_heavy_tail_copula/snapshot_zero/experiment.toml")
    config = load_and_validate_config(source)
    del workload._generated_dense_builder
    events = []

    class CPURecorderDouble:
        """Record host calls without CUDA events, joins or scientific capture."""

        def __init__(self) -> None:
            self.config = config
            self._generated_dense_reader = None

        def bind_generated_dense_reader(self, reader: object) -> None:
            events.append("generated_bind")
            self._generated_dense_reader = reader

        def bind_execution_report(self, reader: object) -> None:
            events.append("report_bind")
            self.report_reader = reader

        def begin_trajectory(self) -> None:
            events.append("begin")

        def abort_active_ranges(self) -> None:
            events.append("abort")

        def end_trajectory(self, *, outcome: str) -> None:
            events.append(("end", outcome))

    recorder = CPURecorderDouble()

    def cat_step(batch: object, *, global_step: int) -> object:
        events.append(("step", global_step))
        raise RuntimeError("excluded CAT step failure")

    def report() -> dict[str, object]:
        events.append("report")
        return {"completed_global_step": -1, "first_failed_step": -1,
                "runtime_error": None, "estimator_error": None}

    workload.cat_step = SimpleNamespace(recorder=recorder, step=cat_step, report=report)
    workload.cat_recorder = recorder
    workload.snapshot_after_steps = {}
    dispatch = runner._build_workload
    prepare_worker(monkeypatch, tmp_path, config, workload)
    if route == "federated":
        workload.metadata["vision_raw_data_identity"] = {
            "dataset": "CIFAR10",
            "manifest_sha256": "a" * 64,
            "raw_sha256": {
                **{f"cifar-10-batches-py/data_batch_{index}": "b" * 64 for index in range(1, 6)},
                "cifar-10-batches-py/test_batch": "b" * 64,
                "cifar-10-batches-py/batches.meta": "b" * 64,
            },
        }
        monkeypatch.setattr(
            runner,
            "collect_ordinary_execution_identity",
            lambda **kwargs: {"identity": "host-test", "prepared_data_manifest_sha256": "a" * 64},
        )
    monkeypatch.setattr(runner, "_build_workload", dispatch)
    builder_calls = []

    def build(*args: object, **kwargs: object) -> object:
        """Replace the selected CUDA workload builder with the CPU workload double."""
        builder_calls.append(args[0])
        return workload

    monkeypatch.setattr(federated if route == "federated" else synthetic,
                        "build_federated_workload" if route == "federated" else "build_generated_gradient_workload",
                        build)
    real_training = training.run_training

    def train(**kwargs: object) -> object:
        """Observe the worker entering real training with the supplied recorder."""
        assert kwargs["workload"] is workload and kwargs["recorder"] is recorder
        events.append("training")
        return real_training(**kwargs)

    monkeypatch.setattr(training, "run_training", train)
    with pytest.raises(RuntimeError, match="excluded CAT step failure"):
        runner.run_worker(resolved_toml=tmp_path / "resolved.toml", result_dir=tmp_path,
                          evidence_mode="canonical", source_config=config.source_config)
    assert builder_calls == [config]
    assert events == ["training", "report", "report_bind", "begin", ("step", 0),
                      "abort", ("end", "failed")]
    assert recorder._generated_dense_reader is None
    assert outputs.load_ordinary_status(tmp_path).completed_global_step == expected


@pytest.mark.parametrize("earlier_join", [False, True])
def test_failed_cleanup_join_preserves_only_earlier_confirmation(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, earlier_join: bool,
        ) -> None:
    """A failed cleanup join cannot confirm the submitted suffix."""
    config, workload = make_workload(monkeypatch, "synthetic_gradient_variance")
    prepare_worker(monkeypatch, tmp_path, config, workload)
    initialiser = measurements.UnifiedMeasurements.__init__
    recorders = []

    def initialise(self: object, *args: object, **kwargs: object) -> None:
        initialiser(self, *args, **kwargs)
        recorders.append(self)
        joins = 0

        def join() -> None:
            nonlocal joins
            joins += 1
            if joins > int(earlier_join):
                raise RuntimeError("join failure")

        self.synchronizer = join

    monkeypatch.setattr(measurements.UnifiedMeasurements, "__init__", initialise)
    move = workload.data_to_device

    def fail_input(batch: object, *, step: int) -> object:
        if earlier_join and step == 6:
            recorders[0].snapshot_boundary()
        if step == 12:
            raise RuntimeError("dense input failure")
        return move(batch, step=step)

    workload.data_to_device = fail_input
    with pytest.raises(RuntimeError, match="dense input failure") as error:
        runner.run_worker(resolved_toml=tmp_path / "resolved.toml", result_dir=tmp_path,
                          evidence_mode="canonical", source_config=config.source_config)
    assert any("join failure" in note for note in error.value.__notes__)
    status = outputs.load_ordinary_status(tmp_path)
    assert status.completed_global_step == (5 if earlier_join else -1)


def test_retention_failure_keeps_joined_execution_prefix(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        ) -> None:
    """Failure to retain measurement rows cannot erase a confirmed update."""
    config, workload = make_workload(monkeypatch, "synthetic_gradient_variance")
    prepare_worker(monkeypatch, tmp_path, config, workload, fail=True)

    def fail_flush(*args: object, **kwargs: object) -> None:
        raise RuntimeError("retention failure")

    monkeypatch.setattr(measurements.UnifiedMeasurements, "_flush_completed_prefix", fail_flush)
    with pytest.raises(RuntimeError, match="injected training failure") as error:
        runner.run_worker(resolved_toml=tmp_path / "resolved.toml", result_dir=tmp_path,
                          evidence_mode="canonical", source_config=config.source_config)
    assert any("retention failure" in note for note in error.value.__notes__)
    assert outputs.load_ordinary_status(tmp_path).completed_global_step == 11


@pytest.mark.parametrize("boundary", ["checkpoint", "temporal", "final"])
def test_existing_joins_confirm_before_row_retention(tmp_path: Path, boundary: str) -> None:
    """An existing boundary joins before it reads and stores execution evidence."""
    events = []
    recorder = _recorder(tmp_path, event_capacity=2)
    recorder.synchronizer = lambda: events.append("join")

    def read() -> int:
        events.append("read")
        return 1

    recorder.bind_generated_dense_reader(read)
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    assert events == []
    if boundary == "checkpoint":
        recorder.record_diagnostic_metric_row({"completed_global_step": 1})
    elif boundary == "temporal":
        with pytest.raises(RuntimeError, match="not finite"):
            recorder.materialize_temporal_losses(0, 1)
    else:
        recorder.end_trajectory(outcome="completed")
    assert events == ["join", "read"]
    assert recorder._generated_dense_confirmed == 1


def test_failed_report_keeps_prior_prefix(tmp_path: Path) -> None:
    """A later failed reader cannot replace the previous joined prefix."""
    recorder = _recorder(tmp_path, event_capacity=2)
    count = 0

    def read() -> int:
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("report failure")
        return 1

    recorder.bind_generated_dense_reader(read)
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    recorder.snapshot_boundary()
    with pytest.raises(RuntimeError, match="report failure"):
        recorder.end_trajectory(outcome="failed")
    assert recorder._generated_dense_confirmed == 1
