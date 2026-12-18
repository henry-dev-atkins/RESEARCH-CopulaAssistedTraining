"""CPU-only checks for CIFAR extension student checkpoint routing."""

from dataclasses import replace
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experiments import runner
from experiments.config import load_and_validate_config, load_toml, resolve_extends, validate_resolved_config
from experiments.outputs import _os_path
from experiments.workloads import is_vision_epoch_config, vision_config_steps_per_epoch
from experiments.workloads import cifar10
from experiments.protocols import validate_protocol_table
from cat.common import derive_seed


ROOT = Path(__file__).resolve().parents[2]


def _student_result_path(tmp_path: Path, family: str) -> Path:
    """Choose a test-owned result path that exercises Windows long snapshot paths."""

    name = "result"
    if os.name == "nt" and family == "cifar10_loss_sampling":
        snapshot = tmp_path.resolve() / name / "snapshots" / "cifar10_loss_sampling_epoch_1_step_000000000002.pt"
        name += "x" * max(34, 261 - len(str(snapshot)))
        assert len(name) <= 255
        assert len(str(tmp_path.resolve() / name / "snapshots" / snapshot.name)) > 260
    return tmp_path / name


@pytest.fixture
def cpu_builder(monkeypatch):
    """Build public student routes with host-only boundary substitutions."""
    no_op = lambda *args, **kwargs: None
    for name in ("seed_process", "require_cuda_config", "_require_cifar_extension_native_ops"):
        monkeypatch.setattr(cifar10, name, no_op)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", no_op)
    original_fork_rng = torch.random.fork_rng
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: original_fork_rng(devices=[]))
    seeds = []
    def cpu_seed(seed):
        seeds.append(seed)
        return torch.default_generator.manual_seed(seed)
    monkeypatch.setattr(torch, "manual_seed", cpu_seed)
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    for name in ("empty", "zeros"):
        factory = getattr(torch, name)
        def cpu_factory(*args, _factory=factory, **kwargs):
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return _factory(*args, **kwargs)
        monkeypatch.setattr(torch, name, cpu_factory)
    monkeypatch.setattr(cifar10, "CIFAR10ResNet18", lambda: torch.nn.Linear(1, 1))
    class HostLoader(list):
        """Expose identity at the isolated builder boundary."""

        vision_raw_data_identity = {"fixture": True}

    loader = HostLoader([(torch.zeros(1, 1), torch.zeros(1, dtype=torch.int64))])
    monkeypatch.setattr(cifar10, "build_cifar10_data", lambda config: (loader, loader))
    monkeypatch.setattr(cifar10, "_build_cuda_sampling_data", lambda config: (
        loader, loader, SimpleNamespace(policy=config.protocol.values["sampler"],
                                        setup_record={"policy": config.protocol.values["sampler"]},
                                        root_seed=config.experiment.seed, example_count=1,
                                        epoch_count=1, draws_per_epoch=1)))
    geometry = SimpleNamespace(entries=[], parameters=(), offsets=(), total_coordinates=1, units=[])
    monkeypatch.setattr(cifar10, "_baseline_geometry", lambda *args, **kwargs: geometry)
    monkeypatch.setattr(cifar10, "planned_steps", lambda *args: 1)
    monkeypatch.setattr(cifar10, "_allocate_cifar10_cudnn_workspace", lambda *args: (None, None))
    monkeypatch.setattr(cifar10, "build_native_full_control_state", lambda *args, **kwargs: SimpleNamespace(optimizer_applier="native"))
    latch = torch.zeros((), dtype=torch.int32, device="cpu")
    estimator_latch = torch.zeros((), dtype=torch.int32, device="cpu")
    selector = SimpleNamespace(fatal_selector_status=latch, root_seed=0,
                               geometry=SimpleNamespace(candidate_indices=range(10)),
                               active_ratio=0.1, active_count=None, warmup_steps=0,
                               selector_name="random_sparse_architectural", selector_unit="resnet_natural_component")
    cat_step = SimpleNamespace(optimiser="cat", selector=selector,
                               estimator=SimpleNamespace(fatal_estimator_status=estimator_latch))
    monkeypatch.setattr(cifar10, "build_public_cat_step", lambda *args, **kwargs: cat_step)
    monkeypatch.setattr(cifar10, "ReferenceOptimiser", lambda *args, **kwargs: "reference")
    monkeypatch.setattr(cifar10, "_cifar_resnet18_graph_digest", lambda model: "graph")
    for name in ("_model_applier_provenance", "_model_reference_provenance"):
        monkeypatch.setattr(cifar10, name, lambda *args: {})
    teacher = torch.nn.Linear(1, 1).requires_grad_(False).eval()
    teacher_calls = []
    monkeypatch.setattr(cifar10, "_load_verified_teacher", lambda config: teacher_calls.append(config) or teacher)

    def build(extension, route, variant=None, config=None, loader_size=1):
        family = "cifar10_kd" if extension == "knowledge_distillation" else "cifar10_loss_sampling"
        prefix = variant or ("no_kd" if extension == "knowledge_distillation" else "uniform_sampler")
        suffix = {"dense": "baseline_torch", "native": "baseline_cpp", "cat": "cat_ar0p1_lre_random_gradient_cpp"}[route]
        if config is None:
            config = load_and_validate_config(ROOT / "configs/paper-suite" / family / f"{prefix}_{suffix}" / "seed0/experiment.toml")
        loader[:] = [(torch.zeros(1, 1), torch.zeros(1, dtype=torch.int64)) for _ in range(loader_size)]
        if prefix == "kd":
            values = dict(config.protocol.values, teacher_path="teacher.pt", teacher_sha256="0" * 64)
            protocol = validate_protocol_table(config.protocol.protocol_id, values)
            config = replace(config, protocol=protocol)
        before = len(teacher_calls)
        seed_start = len(seeds)
        try:
            workload = (cifar10.build_knowledge_distillation_workload(config) if extension == "knowledge_distillation"
                        else cifar10.build_loss_prioritised_sampling_workload(config))
        finally:
            assert seeds[seed_start:] == [derive_seed(config.experiment.seed, "model_initialisation")]
        return config, workload, cat_step, latch, len(teacher_calls) - before
    return build


def test_cpu_builder_restores_rng_on_success_and_failure(cpu_builder, monkeypatch):
    """Restore CPU RNG state after both normal and failed student construction."""

    before = torch.random.get_rng_state().clone()
    _, workload, _, _, _ = cpu_builder("knowledge_distillation", "dense", "no_kd")
    assert next(workload.model.parameters()).device.type == "cpu"
    assert torch.equal(torch.random.get_rng_state(), before)

    failure = RuntimeError("student construction failure")
    def fail():
        raise failure
    monkeypatch.setattr(cifar10, "CIFAR10ResNet18", fail)
    before = torch.random.get_rng_state().clone()
    with pytest.raises(RuntimeError) as caught:
        cpu_builder("knowledge_distillation", "dense", "no_kd")
    assert caught.value is failure
    assert torch.equal(torch.random.get_rng_state(), before)


@pytest.mark.parametrize("variant", ["no_kd", "kd", "uniform_sampler", "loss_prioritised_sampler"])
@pytest.mark.parametrize("route", ["dense", "cat"])
def test_public_builder_fixture_control(cpu_builder, variant, route):
    """Prove that the host fixture reaches the intended public route."""
    extension = "knowledge_distillation" if variant in {"kd", "no_kd"} else "loss_sampling"
    config, workload, cat_step, latch, teacher_calls = cpu_builder(extension, route, variant)
    assert workload.metadata["extension"] == extension
    assert len(workload.train_loader) == 1
    assert next(workload.model.parameters()).device.type == "cpu"
    assert teacher_calls == (variant == "kd")
    assert workload.cat_step is (cat_step if route == "cat" else None)
    if route == "cat":
        assert workload.cat_step.selector.fatal_selector_status is latch
    if extension == "loss_sampling":
        assert workload.metadata["sampling_policy"] == config.protocol.values["sampler"]


@pytest.mark.parametrize("variant", ["no_kd", "kd", "uniform_sampler", "loss_prioritised_sampler"])
@pytest.mark.parametrize("route", ["dense", "cat"])
def test_public_builders_attach_epoch_checkpoints(cpu_builder, variant, route):
    """Public student builders attach completed-epoch checkpoint hooks."""
    extension = "knowledge_distillation" if variant in {"kd", "no_kd"} else "loss_sampling"
    config, workload, _, _, _ = cpu_builder(extension, route, variant)
    assert workload.snapshot_after_steps == {step: f"epoch_{step}" for step in range(1, config.training.epochs + 1)}
    assert workload.snapshot_writer is not None


@pytest.mark.parametrize("path,expected", [
    ("configs/paper-suite/cifar10_kd/no_kd_baseline_cpp/seed0/experiment.toml", 98),
    ("configs/paper-suite/cifar10_loss_sampling/uniform_sampler_baseline_torch/seed0/experiment.toml", 391),
    ("configs/paper-suite/cifar10_loss_sampling/loss_prioritised_sampler_baseline_torch/seed0/experiment.toml", 391),
    ("configs/test-suite/cifar10_kd/baseline_torch/experiment.toml", 2),
    ("configs/test-suite/cifar10_loss_sampling/baseline_torch/experiment.toml", 391),
])
def test_extension_epoch_contract(path, expected):
    """Resolve each student epoch from its data and sampler card."""
    config = load_and_validate_config(ROOT / path)
    assert vision_config_steps_per_epoch(config) == expected


@pytest.mark.parametrize("extension", ["knowledge_distillation", "loss_sampling"])
@pytest.mark.parametrize("route", ["dense", "native", "cat"])
def test_extension_builder_attaches_epoch_checkpoints(cpu_builder, extension: str, route: str) -> None:
    """Each actual extension builder returns the completed epoch schedule."""
    config, workload, _, _, _ = cpu_builder(extension, route)
    assert workload.snapshot_after_steps == {step: f"epoch_{step}" for step in range(1, config.training.epochs + 1)}
    assert callable(workload.evaluate_after_training_range)


@pytest.mark.parametrize("path,expected", [
    ("configs/paper-suite/cifar10_kd/no_kd_baseline_cpp/seed0/experiment.toml", 98),
    ("configs/paper-suite/cifar10_loss_sampling/uniform_sampler_baseline_torch/seed0/experiment.toml", 391),
    ("configs/paper-suite/cifar10_loss_sampling/loss_prioritised_sampler_baseline_torch/seed0/experiment.toml", 391),
    ("configs/test-suite/cifar10_kd/baseline_torch/experiment.toml", 2),
    ("configs/test-suite/cifar10_loss_sampling/baseline_torch/experiment.toml", 391),
])
def test_extension_epoch_length_uses_resolved_sampler(path: str, expected: int) -> None:
    """Resolve paper and bounded epoch lengths from the actual input card."""
    config = load_and_validate_config(ROOT / path)
    assert vision_config_steps_per_epoch(config) == expected


@pytest.mark.parametrize("maximum,required", [(1, False), (2, True), (3, True)])
def test_extension_artifacts_follow_completed_epochs(maximum: int, required: bool) -> None:
    """Require the index only after a full bounded KD student epoch."""
    config = load_and_validate_config(ROOT / "configs/test-suite/cifar10_kd/baseline_torch/experiment.toml")
    config = replace(config, training=replace(config.training, max_steps=maximum))
    artifacts = runner._ordinary_required_artifacts_for_config(config)
    assert ("snapshots/index.json" in artifacts) is required


def test_teacher_keeps_distinct_snapshot_contract():
    config = load_and_validate_config(ROOT / "configs/paper-suite/cifar10_kd/teacher_prerequisite/seed0/experiment.toml")
    assert is_vision_epoch_config(config)
    assert vision_config_steps_per_epoch(config) == 98
    artifacts = runner._ordinary_required_artifacts_for_config(config)
    assert "snapshots/index.json" in artifacts
    assert "snapshots/teacher_final.pt" not in artifacts
    partial = replace(config, training=replace(config.training, max_steps=97))
    assert "snapshots/index.json" not in runner._ordinary_required_artifacts_for_config(partial)


def test_bounded_uniform_uses_subset():
    source = ROOT / "configs/test-suite/cifar10_loss_sampling/baseline_torch/experiment.toml"
    document = deepcopy(resolve_extends(source, load_toml(source)))
    document["protocol"]["sampler"] = "uniform"
    config = validate_resolved_config(document, source_config=source)
    assert vision_config_steps_per_epoch(config) == (config.data.subset.train_examples + config.data.batch_size - 1) // config.data.batch_size


@pytest.mark.parametrize("variant", ["no_kd", "kd", "uniform_sampler", "loss_prioritised_sampler"])
def test_public_builder_file_backed_checkpoints(cpu_builder, monkeypatch, tmp_path: Path, variant: str) -> None:
    """Run the public builder's real checkpoint hooks through a host recorder."""
    _exercise_public_checkpoints(cpu_builder, monkeypatch, tmp_path, variant)


def _exercise_public_checkpoints(cpu_builder, monkeypatch, tmp_path: Path, variant: str, hook: str = "") -> None:
    """Exercise real checkpoint hooks, optionally removing one after setup."""
    from experiments.outputs import OrdinaryTerminalMetadata, initial_ordinary_status
    from experiments.training import run_training
    from tests.experiments.test_training_sections import _Workload, _recorder

    extension = "knowledge_distillation" if variant in {"no_kd", "kd"} else "loss_sampling"
    family = "cifar10_kd" if extension == "knowledge_distillation" else "cifar10_loss_sampling"
    source = ROOT / "configs/paper-suite" / family / f"{variant}_baseline_torch/seed0/experiment.toml"
    config = load_and_validate_config(source)
    config = replace(config, training=replace(config.training, max_steps=5))
    config, workload, _, _, _ = cpu_builder(extension, "dense", variant, config=config, loader_size=2)
    assert workload.snapshot_after_steps == {2: "epoch_1", 4: "epoch_2"}
    initial_bias = workload.model.bias.detach().clone()
    def require_writer(writer):
        assert callable(writer)
    require_writer(workload.snapshot_writer)
    with pytest.raises(AssertionError):
        require_writer(None)

    result = _student_result_path(tmp_path, family)
    result.mkdir()
    (result / "resolved.toml").write_text('schema_version = "1.1"\n', encoding="utf-8")
    digest = hashlib.sha256((result / "resolved.toml").read_bytes()).hexdigest()
    metadata = OrdinaryTerminalMetadata(
                status=initial_ordinary_status(), seed=config.experiment.seed, device="cuda",
                provenance={"format_version": "cat_provenance_v1", "resolved_toml_sha256": digest,
                            "source_config": source.as_posix(), "execution_identity": {"test": "host"}},
                )
    harness = _Workload(planned_steps=5)
    for name in ("data_to_device", "forward", "loss", "acquire_exact", "prepare_optimizer_state"):
        setattr(workload, name, getattr(harness, name))
    workload.step_flops = None
    workload.completed_work_counts = None
    def update(selection, exact, estimate, *, step):
        with torch.no_grad():
            workload.model.weight.fill_(step + 1)
        return harness.apply_update(selection, exact, estimate, step=step)
    workload.apply_update = update
    values = []
    def quality(model, loader, limit):
        value = float(model.weight.detach().item())
        values.append(value)
        return {"validation_accuracy": value / 10, "validation_cross_entropy": value}
    monkeypatch.setattr(cifar10, "_evaluate", quality)
    capacity = runner._ordinary_event_capacity(config, workload)
    recorder = _recorder(
        result,
        event_capacity=2 if hook == "writer" else capacity,
        workload=workload,
        config=config,
    )
    if hook == "writer":
        assert capacity == 5
        workload.snapshot_writer = None
        assert workload.snapshot_writer is None
        with pytest.raises(RuntimeError, match="^ordinary event ring slot 0 still holds unflushed step 0 with capacity 2$"):
            run_training(workload=workload, batches=list(range(5)), recorder=recorder, terminal_metadata=metadata,
                         planned_steps=5, snapshot_after_steps=workload.snapshot_after_steps,
                         snapshot_writer=workload.snapshot_writer)
        assert float(workload.model.weight.detach().item()) == 2.0
        assert torch.equal(workload.model.bias.detach(), initial_bias)
        assert not (result / "snapshots/index.json").exists()
        return
    elif hook == "evaluator":
        from experiments.workloads import _empty_after_training_range
        workload.evaluate_after_training_range = _empty_after_training_range
    run_training(workload=workload, batches=list(range(5)), recorder=recorder, terminal_metadata=metadata,
                 planned_steps=5, snapshot_after_steps=workload.snapshot_after_steps,
                 snapshot_writer=workload.snapshot_writer)
    assert values == ([5.0] if hook == "evaluator" else [5.0, 2.0, 4.0])
    assert workload.model.training
    assert float(workload.model.weight.detach().item()) == 5.0
    assert torch.equal(workload.model.bias.detach(), initial_bias)
    index = json.loads((result / "snapshots/index.json").read_text())
    rows = index["snapshots"]
    assert [row["name"] for row in rows] == [f"{family}_epoch_1", f"{family}_epoch_2"]
    assert [row["evaluation_role"] for row in rows] == [f"{family}_checkpoint_epoch_1", f"{family}_checkpoint_epoch_2"]
    for row, value in zip(rows, (2.0, 4.0), strict=True):
        snapshot_path = result / row["path"]
        if os.name == "nt" and family == "cifar10_loss_sampling":
            assert len(str(snapshot_path.resolve())) > 260
        state = torch.load(_os_path(snapshot_path), map_location="cpu", weights_only=False)["model_state"]
        assert float(state["weight"].item()) == value
        assert torch.equal(state["bias"], initial_bias)
    metrics = [json.loads(line) for line in (result / "metrics.jsonl").read_text().splitlines()]
    checkpoints = [row for row in metrics if row.get("checkpoint_id")]
    if hook == "evaluator":
        assert [row["checkpoint_id"] for row in checkpoints] == ["epoch_1", "epoch_2"]
        assert all("checkpoint_validation_cross_entropy" not in row for row in checkpoints)
        assert workload.evaluate_after_training_range(result_dir=result, terminal_metadata=metadata,
                                                       completed_steps=5) == {}
        return
    assert [row["checkpoint_id"] for row in checkpoints] == ["epoch_1", "epoch_2"]
    assert [row["sha256"] for row in checkpoints] == [row["sha256"] for row in rows]
    assert [row["checkpoint_validation_cross_entropy"] for row in checkpoints] == [2.0, 4.0]
    def require_checkpoint_metrics(output):
        assert [row["checkpoint_id"] for row in output.get("_checkpoint_metric_rows", ())] == ["epoch_1", "epoch_2"]
    require_checkpoint_metrics(workload.evaluate_after_training_range(result_dir=result, terminal_metadata=metadata,
                                                                      completed_steps=5))
    with pytest.raises(AssertionError):
        require_checkpoint_metrics((lambda **kwargs: {})(result_dir=result, terminal_metadata=metadata, completed_steps=5))
    assert float(workload.model.weight.detach().item()) == 5.0
    assert torch.equal(workload.model.bias.detach(), initial_bias)
    assert workload.model.training


@pytest.mark.parametrize("family", ["cifar10_kd", "cifar10_loss_sampling"])
def test_worker_rejects_student_loader_length(monkeypatch, tmp_path: Path, family: str) -> None:
    """Reject a student loader mismatch before provenance and training."""
    from experiments import workloads
    from experiments.outputs import initial_ordinary_status
    from experiments.workloads import _reference

    config = load_and_validate_config(ROOT / "configs/test-suite" / family / "baseline_torch/experiment.toml")
    expected = vision_config_steps_per_epoch(config)
    status = initial_ordinary_status()
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *args: status)
    monkeypatch.setattr(runner, "load_toml", lambda *args: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(runner, "_load_bindings", lambda *args: {})
    monkeypatch.setattr(runner, "_ordinary_terminal_metadata", lambda *args: object())
    monkeypatch.setattr(_reference, "seed_process", lambda *args: None)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *args: None)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *args: None)
    monkeypatch.setattr(runner, "_ordinary_recorder_factory", lambda *args: None)
    failures = []
    monkeypatch.setattr(runner, "_finalize_worker_failure", lambda *args, **kwargs: failures.append(kwargs["exception"]))

    class ReachedProvenance(Exception):
        """Show that the loader guard accepted a matching length."""

    class Workload:
        """Expose a host loader and stop at model provenance access."""
        def __init__(self, length: int) -> None:
            self.train_loader = range(length)
        @property
        def model(self):
            raise ReachedProvenance()

    current = [Workload(expected - 1)]
    monkeypatch.setattr(runner, "_build_workload", lambda *args, **kwargs: current[0])
    def run_and_check_mismatch():
        try:
            runner.run_worker(
                resolved_toml=tmp_path / "resolved.toml",
                result_dir=tmp_path,
                evidence_mode="canonical",
                source_config=config.source_config,
            )
        except Exception as exc:
            assert isinstance(exc, runner.ConfigError)
            assert str(exc) == "vision training loader length disagrees with resolved data"
            return
        pytest.fail("worker accepted a mismatched loader")
    run_and_check_mismatch()
    assert isinstance(failures[-1], runner.ConfigError)
    current[0] = Workload(expected)
    with pytest.raises(ReachedProvenance):
        runner.run_worker(
            resolved_toml=tmp_path / "resolved.toml",
            result_dir=tmp_path,
            evidence_mode="canonical",
            source_config=config.source_config,
        )
    current[0] = Workload(expected - 1)
    with monkeypatch.context() as control:
        control.setattr(workloads, "is_vision_epoch_config", lambda config: False)
        with pytest.raises(AssertionError):
            run_and_check_mismatch()


@pytest.mark.parametrize("family", ["cifar10_kd", "cifar10_loss_sampling"])
@pytest.mark.parametrize("maximum,damage,phase", [
    (1, None, None), (2, None, None), (5, None, None),
    *[(5, damage, phase) for damage in ("missing_index", "missing_snapshot", "changed_snapshot", "prefix", "step", "digest", "duplicate", "reordered") for phase in ("fresh", "reuse")],
])
def test_student_result_fresh_reuse(tmp_path, monkeypatch, family, maximum, damage, phase):
    """Run real host recording and verify fresh and reused student evidence."""
    from experiments.outputs import OrdinaryTerminalMetadata, load_ordinary_status
    from experiments.training import run_training
    from tests.experiments.test_training_sections import _Workload, _recorder
    from tests.experiments.test_cifar_loaded_data_identity import _prepared_cifar

    source = Path("configs/test-suite") / family / "baseline_torch/experiment.toml"
    document = deepcopy(resolve_extends(source, load_toml(source)))
    data_root = tmp_path / "data"
    data_root.mkdir()
    expected = _prepared_cifar(data_root, SimpleNamespace())
    document["data"]["root"] = data_root.relative_to(runner.REPO_ROOT).as_posix()
    document["data"]["prepared_manifest"] = (data_root / "manifest.json").relative_to(runner.REPO_ROOT).as_posix()
    document["data"]["subset"]["train_examples"] = document["data"]["batch_size"] + 1
    document["training"].update(max_steps=maximum, validation_max_batches=0)
    if family == "cifar10_kd":
        document["protocol"]["objective"] = "supervised"
        document["training"]["loss"] = "label_smoothed_cross_entropy"
    else:
        document["protocol"]["sampler"] = "uniform"
    config = validate_resolved_config(document, source_config=source)
    loaded_identity = cifar10._verify_cifar_raw_data(config)
    assert loaded_identity == expected
    manifest_digest = hashlib.sha256((runner.REPO_ROOT / config.data.prepared_manifest).read_bytes()).hexdigest()
    assert manifest_digest == loaded_identity["manifest_sha256"]
    execution_identity = {"test": "host", "prepared_data_manifest_sha256": manifest_digest}
    setup = None
    if family == "cifar10_loss_sampling":
        n = config.data.subset.train_examples
        setup = {
            "policy": "uniform", "boundary": "host work and completed device operations",
            "image_label": {"image_bytes": n * 3072, "label_bytes": n * 8, "bytes": n * 3080,
                            "elapsed_seconds": 0.0, "transfer_occurred": True},
            "stable_ids": {"bytes": n * 8, "elapsed_seconds": 0.0, "transfer_occurred": True},
            "augmentation_plan": {"bytes": config.training.epochs * n * 3,
                                  "elapsed_seconds": 0.0, "transfer_occurred": False},
            "seed_table": {"status": "not_applicable"}, "measurement_errors": [],
        }
    result = _student_result_path(tmp_path, family)
    monkeypatch.setattr(runner, "load_toml", lambda *_: document)
    monkeypatch.setattr(runner, "resolve_extends", lambda *args: args[1])
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda *_: tmp_path)
    monkeypatch.setattr(runner, "_run_result_path", lambda *_, **__: result)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_: execution_identity)
    real_identity_verifier = runner._verify_ordinary_vision_loaded_identity
    identity_returns = []
    def verify_identity(*args, **kwargs):
        result = real_identity_verifier(*args, **kwargs)
        identity_returns.append(1)
        return result
    monkeypatch.setattr(runner, "_verify_ordinary_vision_loaded_identity", verify_identity)
    evaluations = []
    def quality(model, loader, limit):
        value = float(model.weight.detach().item())
        evaluations.append(value)
        return {"validation_accuracy": value / 10, "validation_cross_entropy": value}
    monkeypatch.setattr(cifar10, "_evaluate", quality)

    def damage_result():
        index_path = result / "snapshots/index.json"
        index = json.loads(index_path.read_text())
        row = index["snapshots"][0]
        if damage == "missing_index":
            index_path.rename(result / "snapshots/index.saved")
        elif damage == "missing_snapshot":
            path = result / row["path"]
            if os.name == "nt" and family == "cifar10_loss_sampling":
                assert len(str(path.resolve())) > 260
            os.rename(_os_path(path), _os_path(result / "snapshots/snapshot.saved"))
        elif damage == "changed_snapshot":
            path = result / row["path"]
            if os.name == "nt" and family == "cifar10_loss_sampling":
                assert len(str(path.resolve())) > 260
            with open(_os_path(path), "rb") as stream:
                content = stream.read()
            with open(_os_path(path), "wb") as stream:
                stream.write(content + b"damage")
        else:
            if damage == "prefix":
                row["name"] = "wrong_epoch_1"
            elif damage == "step":
                row["step"] = 1
            elif damage == "digest":
                row["sha256"] = "0" * 64
            elif damage == "duplicate":
                index["snapshots"].append(dict(row))
            elif damage == "reordered":
                index["snapshots"].reverse()
            index_path.write_text(json.dumps(index))

    calls = []
    def worker(**kwargs):
        calls.append(1)
        workload = _Workload(planned_steps=maximum)
        workload.model = torch.nn.Linear(1, 1, bias=False)
        workload.train_loader = range(2)
        workload.evaluation_loader = ()
        previous_update = workload.apply_update
        def update(selection, exact, estimate, *, step):
            with torch.no_grad():
                workload.model.weight.fill_(step + 1)
            return previous_update(selection, exact, estimate, step=step)
        workload.apply_update = update
        workload.evaluator = lambda: quality(workload.model, None, 0)
        cifar10._with_cifar10_checkpoints(config, workload, name_prefix=family)
        digest = hashlib.sha256((result / "resolved.toml").read_bytes()).hexdigest()
        metadata = OrdinaryTerminalMetadata(
            status=load_ordinary_status(result), seed=config.experiment.seed, device="cuda",
            provenance={"format_version": "cat_provenance_v1", "resolved_toml_sha256": digest,
                        "source_config": source.as_posix(), "execution_identity": execution_identity,
                        "vision_raw_data_identity": loaded_identity,
                        **({"cifar_sampling_setup": setup} if setup is not None else {}),
                        "result_path": result.relative_to(runner.REPO_ROOT).as_posix()},
        )
        capacity = runner._ordinary_event_capacity(config, workload)
        recorder = _recorder(result, event_capacity=capacity, workload=workload, config=config)
        run_training(workload=workload, batches=list(range(maximum)), recorder=recorder,
                     terminal_metadata=metadata, planned_steps=maximum,
                     snapshot_after_steps=workload.snapshot_after_steps, snapshot_writer=workload.snapshot_writer)
        assert float(workload.model.weight.detach().item()) == maximum
        assert workload.model.training
        if phase == "fresh":
            damage_result()

    monkeypatch.setattr(runner, "launch_fresh_worker", worker)
    if phase == "fresh":
        with pytest.raises(runner.ExistingResultError):
            runner.run_experiment(source, tmp_path)
    else:
        assert runner.run_experiment(source, tmp_path) == result
        if phase == "reuse":
            damage_result()
            with pytest.raises(runner.ExistingResultError):
                runner.run_experiment(source, tmp_path)
        else:
            assert runner.run_experiment(source, tmp_path) == result
            assert evaluations == [float(maximum), *[float(step) for step in range(2, maximum + 1, 2)]]
            rows = [json.loads(line) for line in (result / "metrics.jsonl").read_text().splitlines()]
            assert [row["completed_global_step"] for row in rows if row.get("checkpoint_id")] == list(range(2, maximum + 1, 2))
    assert len(calls) == 1
    if damage is None:
        assert len(identity_returns) == 2
        provenance = json.loads((result / "provenance.json").read_bytes())
        assert provenance["vision_raw_data_identity"] == loaded_identity
        assert provenance["execution_identity"]["prepared_data_manifest_sha256"] == manifest_digest
        assert provenance.get("cifar_sampling_setup") == setup


def test_student_reuse_rejects_missing_sampling_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject missing simulated setup evidence without launching another worker."""
    family = "cifar10_loss_sampling"
    test_student_result_fresh_reuse(tmp_path, monkeypatch, family, 2, None, None)
    result = _student_result_path(tmp_path, family)
    source = Path("configs/test-suite") / family / "baseline_torch/experiment.toml"
    provenance_path = result / "provenance.json"
    original = provenance_path.read_bytes()
    provenance = json.loads(original)
    assert provenance.pop("cifar_sampling_setup")
    def unexpected_launch(**kwargs):
        pytest.fail("reuse launched another worker")
    monkeypatch.setattr(runner, "launch_fresh_worker", unexpected_launch)
    try:
        provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
        with pytest.raises(runner.ExistingResultError, match="CIFAR sampling setup or resolved configuration is missing or invalid"):
            runner.run_experiment(source, tmp_path)
    finally:
        provenance_path.write_bytes(original)
    assert runner.run_experiment(source, tmp_path) == result


@pytest.mark.parametrize("family", ["cifar10_kd", "cifar10_loss_sampling"])
@pytest.mark.parametrize("damage,reason", [
    ("prefix", "identity does not match"),
    ("step", "identity does not match"),
    ("digest", "file evidence is invalid"),
    ("duplicate", "does not match the required schedule"),
    ("reordered", "identity does not match"),
])
def test_student_vision_validator_rejects_mutated_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                       family: str, damage: str, reason: str) -> None:
    """Reject each damaged index at the vision validator itself."""
    original = runner._validate_vision_snapshot_index
    calls = []

    def observe(root, *, config, resolved_digest):
        calls.append((root, config, resolved_digest))
        return original(root, config=config, resolved_digest=resolved_digest)

    monkeypatch.setattr(runner, "_validate_vision_snapshot_index", observe)
    test_student_result_fresh_reuse(tmp_path, monkeypatch, family, 5, None, None)
    assert len(calls) == 2
    result, config, digest = calls[0]
    original(result, config=config, resolved_digest=digest)
    index_path = result / "snapshots/index.json"
    with open(_os_path(index_path), encoding="utf-8") as stream:
        index = json.load(stream)
    row = index["snapshots"][0]
    if damage == "prefix":
        row["name"] = "wrong_epoch_1"
    elif damage == "step":
        row["step"] = 1
    elif damage == "digest":
        row["sha256"] = "0" * 64
    elif damage == "duplicate":
        index["snapshots"].append(dict(row))
    else:
        index["snapshots"].reverse()
    with open(_os_path(index_path), "w", encoding="utf-8") as stream:
        json.dump(index, stream)
    with pytest.raises(runner.ExistingResultError, match=reason):
        original(result, config=config, resolved_digest=digest)


@pytest.mark.parametrize("family", ["cifar10_kd", "cifar10_loss_sampling"])
@pytest.mark.parametrize("phase", ["fresh", "reuse"])
@pytest.mark.parametrize("sentinel", [False, True])
def test_student_vision_validator_fresh_and_reuse_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         family: str, phase: str, sentinel: bool) -> None:
    """Verify both result paths call the real validator after generic verification."""
    original = runner._validate_vision_snapshot_index
    calls = []

    class ReachedValidator(Exception):
        """Identify the controlled validator boundary."""

    def observe(root, *, config, resolved_digest):
        calls.append((root, config, resolved_digest))
        if sentinel and len(calls) == (1 if phase == "fresh" else 2):
            raise ReachedValidator()
        return original(root, config=config, resolved_digest=resolved_digest)

    monkeypatch.setattr(runner, "_validate_vision_snapshot_index", observe)
    if sentinel:
        with pytest.raises(ReachedValidator):
            test_student_result_fresh_reuse(tmp_path, monkeypatch, family, 5, None, None)
    else:
        test_student_result_fresh_reuse(tmp_path, monkeypatch, family, 5, None, None)
    assert len(calls) == (1 if sentinel and phase == "fresh" else 2)
    for root, config, digest in calls:
        assert root == _student_result_path(tmp_path, family)
        assert config.use_case.protocol_id == family
        assert digest == hashlib.sha256((root / "resolved.toml").read_bytes()).hexdigest()


@pytest.mark.parametrize("variant", ["no_kd", "uniform_sampler"])
@pytest.mark.parametrize("hook", ["writer", "evaluator"])
def test_public_builder_missing_checkpoint_hook_detected(cpu_builder, monkeypatch: pytest.MonkeyPatch,
                                                        tmp_path: Path, variant: str, hook: str) -> None:
    """Exercise missing hooks through the real host training harness."""
    control = tmp_path / "control"
    control.mkdir()
    _exercise_public_checkpoints(cpu_builder, monkeypatch, control, variant)
    faulty = tmp_path / "faulty"
    faulty.mkdir()
    _exercise_public_checkpoints(cpu_builder, monkeypatch, faulty, variant, hook)
