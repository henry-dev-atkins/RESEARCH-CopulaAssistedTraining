"""CPU checks for the canonical CIFAR teacher checkpoint contract."""

from contextlib import nullcontext
from copy import deepcopy
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from experiments.config import load_toml, resolve_extends, serialize_resolved_toml_utf8, validate_resolved_config
from experiments.workloads import is_vision_epoch_config, vision_config_steps_per_epoch
from experiments.workloads import cifar10


ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "configs/paper-suite/cifar10_kd/teacher_prerequisite/seed0/experiment.toml"


def _host_teacher(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, epochs: int, maximum: int,
                  model_factory: Any = None, model_provenance: Any = None,
                  data_root: Path | None = None) -> tuple[Any, Any]:
    """Build the real teacher route with bounded host-only device boundaries."""
    document = deepcopy(resolve_extends(PAPER, load_toml(PAPER)))
    document["training"].update(epochs=epochs, max_steps=maximum)
    document["data"]["subset"] = {"train_examples": 1025, "val_examples": 2,
                                   "selection": "first_after_seeded_shuffle"}
    if data_root is not None:
        document["data"]["root"] = data_root.relative_to(ROOT).as_posix()
        document["data"]["prepared_manifest"] = (data_root / "manifest.json").relative_to(ROOT).as_posix()
    source = tmp_path / "test-suite" / "teacher" / "experiment.toml"
    source.parent.mkdir(parents=True)
    source.write_bytes(serialize_resolved_toml_utf8(document))
    config = validate_resolved_config(document, source_config=source.relative_to(ROOT))
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.zeros((1025, 1)), torch.zeros(1025, dtype=torch.int64)),
        batch_size=512, drop_last=False, num_workers=0,
    )
    loader.vision_raw_data_identity = {"fixture": True}
    assert len(loader) == 3
    def no_op(*args: Any, **kwargs: Any) -> None:
        """Ignore CUDA-only setup in the host fixture."""

        del args, kwargs
    monkeypatch.setattr(cifar10, "require_cuda_config", no_op)
    monkeypatch.setattr(cifar10, "seed_process", no_op)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", no_op)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr(torch, "manual_seed", no_op)
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: nullcontext())
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(cifar10, "CIFAR10ResNet34", model_factory or (lambda: torch.nn.Linear(1, 1)))
    monkeypatch.setattr(cifar10, "build_cifar10_data", lambda *args, **kwargs: (loader, loader))
    monkeypatch.setattr(cifar10, "_baseline_geometry", lambda *args, **kwargs: SimpleNamespace(total_coordinates=2))
    monkeypatch.setattr(cifar10, "ReferenceOptimiser", lambda *args, **kwargs: object())
    monkeypatch.setattr(cifar10, "_model_reference_provenance", lambda *args: model_provenance or {})
    workload = cifar10.build_knowledge_distillation_workload(config)
    assert next(workload.model.parameters()).device.type == "cpu"
    return config, workload


def _host_teacher_prepared(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                           epochs: int, maximum: int) -> tuple[Any, Any, dict[str, Any]]:
    """Build a teacher with test-owned prepared identity for public result checks."""
    from tests.experiments.test_cifar_loaded_data_identity import _prepared_cifar

    data_root = tmp_path / "data"
    data_root.mkdir()
    expected = _prepared_cifar(data_root, SimpleNamespace())
    config, workload = _host_teacher(monkeypatch, tmp_path, epochs, maximum, data_root=data_root)
    identity = cifar10._verify_cifar_raw_data(config)
    assert identity == expected
    assert identity["manifest_sha256"] == hashlib.sha256((ROOT / config.data.prepared_manifest).read_bytes()).hexdigest()
    return config, workload, identity


def _publish_one_epoch_teacher(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                               model_factory: Any, model_provenance: dict[str, Any],
                               completions: list[Any] | None = None) -> tuple[Any, Any, Path]:
    """Publish a complete bounded teacher through the real writer and recorder."""
    from experiments import runner
    from experiments.outputs import OrdinaryTerminalMetadata, initial_ordinary_status
    from experiments.training import run_training
    from tests.experiments.test_training_sections import _Workload, _recorder

    config, workload = _host_teacher(monkeypatch, tmp_path, 1, 3, model_factory, model_provenance)
    assert vision_config_steps_per_epoch(config) == len(workload.train_loader) == 3
    result = tmp_path / "result"
    result.mkdir()
    resolved = serialize_resolved_toml_utf8(config.raw)
    (result / "resolved.toml").write_bytes(resolved)
    metadata = OrdinaryTerminalMetadata(
        status=initial_ordinary_status(), seed=0, device="cuda",
        provenance={"format_version": "cat_provenance_v1", "source_config": config.source_config.as_posix(),
                    "source_toml_sha256": hashlib.sha256((ROOT / config.source_config).read_bytes()).hexdigest(),
                    "resolved_toml_sha256": hashlib.sha256(resolved).hexdigest(), "seed": 0,
                    "model": model_provenance, "execution_identity": {"test": "host"}},
    )
    harness = _Workload(planned_steps=3)
    for name in ("data_to_device", "forward", "loss", "acquire_exact", "prepare_optimizer_state", "apply_update"):
        setattr(workload, name, getattr(harness, name))
    workload.step_flops = None
    workload.completed_work_counts = None
    monkeypatch.setattr(cifar10, "_evaluate", lambda *args: {"validation_accuracy": 0.75,
                                                             "validation_cross_entropy": 0.5})
    recorder = _recorder(result, event_capacity=runner._ordinary_event_capacity(config, workload),
                         workload=workload, config=config)
    writer = workload.snapshot_writer
    def capture_completion(**kwargs: Any) -> Any:
        entry = writer(**kwargs)
        if completions is not None:
            completions.append(entry)
        return entry
    run_training(workload=workload, batches=list(range(3)), recorder=recorder,
                 terminal_metadata=metadata, planned_steps=3,
                 snapshot_after_steps=workload.snapshot_after_steps, snapshot_writer=capture_completion)
    return config, workload, result


@pytest.mark.parametrize("epochs,maximum,expected", [
    (3, 0, {3: "epoch_1", 6: "epoch_2", 9: "epoch_3"}),
    (3, 6, {3: "epoch_1", 6: "epoch_2"}),
    (3, 5, {3: "epoch_1"}),
    (3, 2, {}),
])
def test_teacher_public_builder_bounded_epoch_schedule(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, epochs: int, maximum: int, expected: dict[int, str],
) -> None:
    """Build the actual teacher with a validated three-batch bounded input."""
    config, workload = _host_teacher(monkeypatch, tmp_path, epochs, maximum)
    assert is_vision_epoch_config(config)
    assert vision_config_steps_per_epoch(config) == len(workload.train_loader) == 3
    assert workload.snapshot_after_steps == expected
    assert callable(workload.snapshot_writer)
    assert callable(workload.evaluate_after_training_range)


def test_teacher_paper_epoch_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve all 200 paper epochs from the configured CIFAR data."""
    config = validate_resolved_config(resolve_extends(PAPER, load_toml(PAPER)), source_config=PAPER)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.zeros((50000, 1)), torch.zeros(50000, dtype=torch.int64)),
        batch_size=512, drop_last=False, num_workers=0,
    )
    loader.vision_raw_data_identity = {"fixture": True}
    def no_op(*args: Any, **kwargs: Any) -> None:
        """Ignore CUDA-only setup in the host fixture."""

        del args, kwargs
    monkeypatch.setattr(cifar10, "require_cuda_config", no_op)
    monkeypatch.setattr(cifar10, "seed_process", no_op)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", no_op)
    monkeypatch.setattr(torch, "manual_seed", no_op)
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: nullcontext())
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(cifar10, "CIFAR10ResNet34", lambda: torch.nn.Linear(1, 1))
    monkeypatch.setattr(cifar10, "build_cifar10_data", lambda *args, **kwargs: (loader, loader))
    monkeypatch.setattr(cifar10, "_baseline_geometry", lambda *args, **kwargs: SimpleNamespace(total_coordinates=2))
    monkeypatch.setattr(cifar10, "ReferenceOptimiser", lambda *args, **kwargs: object())
    monkeypatch.setattr(cifar10, "_model_reference_provenance", lambda *args: {})
    workload = cifar10.build_knowledge_distillation_workload(config)
    assert is_vision_epoch_config(config)
    assert vision_config_steps_per_epoch(config) == len(loader) == 98
    assert config.training.epochs == 200
    assert vision_config_steps_per_epoch(config) * config.training.epochs == 19600
    assert workload.snapshot_after_steps == {98 * epoch: f"epoch_{epoch}" for epoch in range(1, 201)}
    assert callable(workload.snapshot_writer) and callable(workload.evaluate_after_training_range)


@pytest.mark.parametrize("maximum,completed_epochs", [(6, 2), (5, 1), (2, 0)])
def test_teacher_recorded_epoch_evaluation_and_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, maximum: int, completed_epochs: int,
) -> None:
    """Record actual checkpoint files and verify the confirmed teacher prefix."""
    from experiments import runner
    from experiments.outputs import OrdinaryTerminalMetadata, _os_path, _state_digest, initial_ordinary_status, load_ordinary_status
    from experiments.training import run_training
    from tests.experiments.test_training_sections import _Workload, _recorder

    config, workload = _host_teacher(monkeypatch, tmp_path, 2, maximum)
    schedule = {3 * epoch: f"epoch_{epoch}" for epoch in range(1, completed_epochs + 1)}
    assert workload.snapshot_after_steps == schedule
    result = tmp_path / "result"
    result.mkdir()
    resolved = serialize_resolved_toml_utf8(config.raw)
    (result / "resolved.toml").write_bytes(resolved)
    resolved_digest = hashlib.sha256(resolved).hexdigest()
    source_digest = hashlib.sha256((ROOT / config.source_config).read_bytes()).hexdigest()
    metadata = OrdinaryTerminalMetadata(
        status=initial_ordinary_status(), seed=config.experiment.seed, device="cuda",
        provenance={"format_version": "cat_provenance_v1", "source_config": config.source_config.as_posix(),
                    "source_toml_sha256": source_digest, "resolved_toml_sha256": resolved_digest,
                    "seed": config.experiment.seed, "execution_identity": {"test": "host"}},
    )
    harness = _Workload(planned_steps=maximum)
    for name in ("data_to_device", "forward", "loss", "acquire_exact", "prepare_optimizer_state"):
        setattr(workload, name, getattr(harness, name))
    workload.step_flops = None
    workload.completed_work_counts = None
    def update(selection: Any, exact: Any, estimate: Any, *, step: int) -> Any:
        with torch.no_grad():
            workload.model.weight.fill_(step + 1)
        return harness.apply_update(selection, exact, estimate, step=step)
    workload.apply_update = update
    observed: list[float] = []
    def quality(model: Any, loader: Any, limit: int) -> dict[str, float]:
        value = float(model.weight.detach().item())
        observed.append(value)
        return {"validation_accuracy": value / 10, "validation_cross_entropy": value}
    monkeypatch.setattr(cifar10, "_evaluate", quality)
    recorder = _recorder(result, event_capacity=runner._ordinary_event_capacity(config, workload),
                         workload=workload, config=config)
    run_training(workload=workload, batches=list(range(maximum)), recorder=recorder,
                 terminal_metadata=metadata, planned_steps=maximum, snapshot_after_steps=schedule,
                 snapshot_writer=workload.snapshot_writer)
    assert observed == [float(maximum), *[float(3 * epoch) for epoch in range(1, completed_epochs + 1)]]
    assert workload.model.training and float(workload.model.weight.detach().item()) == maximum
    status = load_ordinary_status(result)
    assert status.state == "completed" and status.completed_global_step == maximum - 1
    provenance = json.loads((result / "provenance.json").read_bytes())
    if not completed_epochs:
        assert not (result / "snapshots").exists()
        assert "teacher_final_snapshot" not in provenance
        return
    index = json.loads((result / "snapshots/index.json").read_bytes())
    rows = index["snapshots"]
    assert [row["checkpoint_id"] for row in rows] == [f"epoch_{epoch}" for epoch in range(1, completed_epochs + 1)]
    for epoch, row in enumerate(rows, start=1):
        path = result / row["path"]
        assert row["name"] == f"cifar10_kd_epoch_{epoch}"
        assert row["completed_optimizer_steps"] == row["step"]
        assert row["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        snapshot = torch.load(_os_path(path), map_location="cpu", weights_only=False)
        assert float(snapshot["model_state"]["weight"].item()) == 3 * epoch
        assert row["model_state_sha256"] == _state_digest(snapshot["model_state"])
    if completed_epochs == config.training.epochs:
        final = provenance["teacher_final_snapshot"]
        assert final == {"path": rows[-1]["path"], "byte_length": rows[-1]["byte_length"],
                         "sha256": rows[-1]["sha256"], "model_state_sha256": rows[-1]["model_state_sha256"],
                         "source_config_sha256": source_digest, "producer_resolved_toml_sha256": resolved_digest,
                         "final_successful_step_count": 6, "epoch": 2}
        runner._validate_vision_snapshot_index(result, config=config, resolved_digest=resolved_digest)
        consumer = SimpleNamespace(
                protocol=SimpleNamespace(values={"teacher_path": str(result / final["path"]),
                                                 "teacher_sha256": final["sha256"]}),
            experiment=SimpleNamespace(seed=config.experiment.seed), source_config=config.source_config,
        )
        teacher = cifar10._load_verified_teacher(consumer)
        assert not teacher.training
        assert all(not parameter.requires_grad and parameter.device.type == "cpu" for parameter in teacher.parameters())
        for key, value in workload.model.state_dict().items():
            assert torch.equal(teacher.state_dict()[key], value)
    else:
        assert "teacher_final_snapshot" not in provenance


@pytest.mark.parametrize("field", ["path", "byte_length", "sha256", "model_state_sha256",
                                   "source_config_sha256", "producer_resolved_toml_sha256",
                                   "final_successful_step_count", "epoch"])
@pytest.mark.parametrize("damage", ["missing", "wrong_type", "changed"])
def test_teacher_final_provenance_rejected_by_both_consumers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, damage: str,
) -> None:
    """Reject each incorrect final binding before constructing a student teacher."""
    from experiments import runner
    from experiments.outputs import ExistingResultError

    test_teacher_recorded_epoch_evaluation_and_provenance(tmp_path, monkeypatch, 6, 2)
    result = tmp_path / "result"
    provenance_path = result / "provenance.json"
    provenance = json.loads(provenance_path.read_bytes())
    final = provenance["teacher_final_snapshot"]
    snapshot_path = result / final["path"]
    consumer = SimpleNamespace(
        protocol=SimpleNamespace(values={"teacher_path": str(snapshot_path),
                                         "teacher_sha256": final["sha256"]}),
        experiment=SimpleNamespace(seed=0), source_config=Path("configs/test-suite/cifar10_kd/experiment.toml"),
    )
    config = validate_resolved_config(load_toml(result / "resolved.toml"),
                                      source_config=Path(provenance["source_config"]))
    if damage == "missing":
        del final[field]
    elif damage == "wrong_type":
        final[field] = []
    elif field in {"byte_length", "final_successful_step_count", "epoch"}:
        final[field] += 1
    elif field == "path":
        final[field] = "snapshots/not-the-final.pt"
    else:
        final[field] = "0" * 64
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
    with pytest.raises(ExistingResultError):
        runner._validate_vision_snapshot_index(result, config=config,
                                               resolved_digest=provenance["resolved_toml_sha256"])
    monkeypatch.setattr(cifar10, "CIFAR10ResNet34", lambda: pytest.fail("teacher constructed"))
    with pytest.raises(RuntimeError):
        cifar10._load_verified_teacher(consumer)


@pytest.mark.parametrize("damage", ["missing", "extra", "reordered", "duplicate", "epoch", "step",
                                   "escape", "bytes", "digest"])
def test_teacher_checkpoint_mutations_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str,
) -> None:
    """Reject damaged canonical rows at the actual vision validator boundary."""
    from experiments import runner
    from experiments.outputs import ExistingResultError

    test_teacher_recorded_epoch_evaluation_and_provenance(tmp_path, monkeypatch, 6, 2)
    result = tmp_path / "result"
    provenance = json.loads((result / "provenance.json").read_bytes())
    config = validate_resolved_config(load_toml(result / "resolved.toml"),
                                      source_config=Path(provenance["source_config"]))
    index_path = result / "snapshots/index.json"
    index = json.loads(index_path.read_bytes())
    rows = index["snapshots"]
    if damage == "missing":
        rows.pop()
    elif damage == "extra":
        rows.append({**rows[-1], "checkpoint_id": "epoch_3"})
    elif damage == "reordered":
        rows.reverse()
    elif damage == "duplicate":
        rows.append(dict(rows[-1]))
    elif damage == "epoch":
        rows[-1]["snapshot_epoch"] += 1
    elif damage == "step":
        rows[-1]["completed_optimizer_steps"] += 1
    elif damage == "escape":
        rows[-1]["path"] = "../outside.pt"
        rows[-1]["snapshot_path"] = "../outside.pt"
    elif damage == "digest":
        rows[-1]["sha256"] = "0" * 64
    else:
        path = result / rows[-1]["path"]
        with path.open("ab") as stream:
            stream.write(b"damage")
    index_path.write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(ExistingResultError):
        runner._validate_vision_snapshot_index(result, config=config,
                                               resolved_digest=provenance["resolved_toml_sha256"])


def test_teacher_notebook_binds_the_actual_final_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass the completed teacher through the notebook and runner binding boundary."""
    from experiments import runner
    from experiments.outputs import _os_path, load_ordinary_status, sha256_file

    test_teacher_recorded_epoch_evaluation_and_provenance(tmp_path, monkeypatch, 6, 2)
    result = tmp_path / "result"
    notebook = json.loads((ROOT / "notebooks/use_cases/cifar10_kd.ipynb").read_bytes())
    functions = []
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        parsed = ast.parse("".join(cell["source"]))
        functions.extend(node for node in parsed.body
                         if isinstance(node, ast.FunctionDef) and node.name == "teacher_snapshot_binding")
    assert len(functions) == 1
    namespace: dict[str, Any] = {"Path": Path, "json": json, "sha256_file": sha256_file,
                                 "_os_path": _os_path, "load_ordinary_status": load_ordinary_status,
                                 "load_toml": load_toml, "validate_resolved_config": validate_resolved_config,
                                 "_validate_vision_snapshot_index": runner._validate_vision_snapshot_index}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "notebook", "exec"), namespace)
    binding = namespace["teacher_snapshot_binding"](result)
    index = json.loads((result / "snapshots/index.json").read_bytes())
    row = index["snapshots"][-1]
    resolved = hashlib.sha256((result / "resolved.toml").read_bytes()).hexdigest()
    assert binding == {"teacher_snapshot": {"path": (result / row["path"]).relative_to(ROOT).as_posix(),
                                            "sha256": row["sha256"],
                                            "producer_resolved_toml_sha256": resolved}}
    checked = runner._validate_artifact_bindings(binding)
    source = ROOT / "configs/test-suite/cifar10_kd/baseline_torch/experiment.toml"
    document = resolve_extends(source, load_toml(source))
    document["protocol"]["objective"] = "knowledge_distillation"
    bound = runner._bind_prerequisite_artifacts(document, checked)
    assert bound["protocol"]["teacher_path"] == binding["teacher_snapshot"]["path"]
    assert bound["protocol"]["teacher_sha256"] == row["sha256"]


@pytest.mark.parametrize("failure", ["construction", "before_write", "after_write", "status_write"])
def test_teacher_final_provenance_failure_preserves_worker_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    """Keep the recorded prefix and expose publication errors through the real worker."""
    from experiments import measurements, outputs, runner
    from experiments.outputs import OrdinaryTerminalMetadata, initial_ordinary_status, load_ordinary_status
    from experiments.workloads import _reference
    from tests.experiments.test_training_sections import _Event, _Workload

    config, workload, loaded_identity = _host_teacher_prepared(monkeypatch, tmp_path, 1, 3)
    workload.train_loader.vision_raw_data_identity = loaded_identity
    workload.metadata["vision_raw_data_identity"] = loaded_identity
    assert workload.train_loader.vision_raw_data_identity == workload.metadata["vision_raw_data_identity"]
    assert loaded_identity["manifest_sha256"] == hashlib.sha256(
        (ROOT / config.data.prepared_manifest).read_bytes()
    ).hexdigest()
    result = tmp_path / "result"
    result.mkdir()
    resolved = serialize_resolved_toml_utf8(config.raw)
    (result / "resolved.toml").write_bytes(resolved)
    status = initial_ordinary_status()
    outputs.write_ordinary_status(result, status)
    metadata = OrdinaryTerminalMetadata(
        status=status, seed=0, device="cuda",
        provenance={"format_version": "cat_provenance_v1", "source_config": config.source_config.as_posix(),
                    "source_toml_sha256": hashlib.sha256((ROOT / config.source_config).read_bytes()).hexdigest(),
                    "resolved_toml_sha256": hashlib.sha256(resolved).hexdigest(), "seed": 0,
                    "execution_identity": {"test": "host",
                                           "prepared_data_manifest_sha256": loaded_identity["manifest_sha256"]}},
    )
    workload._model_provenance = {"class": type(workload.model).__qualname__, "parameters": ["p"], "groups": ["g"]}
    harness = _Workload(planned_steps=3)
    for name in ("data_to_device", "forward", "loss", "acquire_exact", "prepare_optimizer_state", "apply_update"):
        setattr(workload, name, getattr(harness, name))
    workload.step_flops = None
    workload.completed_work_counts = None
    monkeypatch.setattr(cifar10, "_evaluate", lambda *args: {"validation_accuracy": 0.75,
                                                              "validation_cross_entropy": 0.5})
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *args: status)
    monkeypatch.setattr(runner, "load_toml", lambda *args: config.raw)
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(runner, "_ordinary_terminal_metadata", lambda *args: metadata)
    monkeypatch.setattr(runner, "_ordinary_rng_record", lambda *args: {})
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *args: None)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *args: None)
    monkeypatch.setattr(runner, "_ordinary_recorder_factory", lambda *args: None)
    monkeypatch.setattr(runner, "_build_workload", lambda *args, **kwargs: workload)
    monkeypatch.setattr(runner, "_training_batches", lambda *args: range(3))
    monkeypatch.setattr(_reference, "seed_process", lambda *args: None)
    class HostMeasurements(measurements.UnifiedMeasurements):
        """Use real recording with host-only timing events."""

        def __init__(self, root: Path, **kwargs: Any) -> None:
            """Forward the worker's recorder options with host event operations."""
            super().__init__(root, event_factory=_Event, synchronizer=lambda: None,
                             elapsed_ms=lambda _start, _end: 1.0, **kwargs)

    monkeypatch.setattr(measurements, "UnifiedMeasurements", HostMeasurements)
    primary = RuntimeError("injected teacher provenance failure")
    secondary = OSError("injected failure status publication")
    if failure == "construction":
        def fail_construction(*args: Any, **kwargs: Any) -> Any:
            """Fail before final provenance is constructed."""
            raise primary
        monkeypatch.setattr(cifar10, "verified_teacher_final_snapshot", fail_construction)
    else:
        write_provenance = outputs.write_provenance
        def fail_publication(root: Any, provenance: Any) -> Any:
            """Fail on either side of the actual provenance write."""
            if failure == "after_write":
                write_provenance(root, provenance)
            raise primary
        monkeypatch.setattr(outputs, "write_provenance", fail_publication)
        if failure == "status_write":
            def fail_status(*args: Any, **kwargs: Any) -> Any:
                """Expose the status publication error as the primary error cause."""
                raise secondary
            monkeypatch.setattr(runner, "finalize_ordinary_failed_result", fail_status)
    with pytest.raises(RuntimeError) as caught:
        runner.run_worker(resolved_toml=result / "resolved.toml", result_dir=result,
                          evidence_mode="canonical", source_config=config.source_config)
    assert caught.value is primary
    if failure == "status_write":
        assert caught.value.__cause__ is secondary
        assert load_ordinary_status(result).state != "completed"
    else:
        assert load_ordinary_status(result).state == "failed"
    index = json.loads((result / "snapshots/index.json").read_bytes())
    assert len(index["snapshots"]) == 1
    assert (result / index["snapshots"][0]["path"]).is_file()
    provenance = result / "provenance.json"
    assert provenance.exists() == (failure == "after_write")


@pytest.mark.parametrize("damage", ["none", "fresh", "reuse"])
def test_teacher_final_provenance_fresh_and_reuse_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str,
) -> None:
    """Validate canonical teacher identity on both fresh results and reuse."""
    from experiments import runner
    from experiments.outputs import OrdinaryTerminalMetadata, load_ordinary_status
    from experiments.training import run_training
    from tests.experiments.test_training_sections import _Workload, _recorder

    config, workload, loaded_identity = _host_teacher_prepared(monkeypatch, tmp_path, 1, 3)
    result = tmp_path / "result"
    source = config.source_config
    identity = {"test": "host", "prepared_data_manifest_sha256": loaded_identity["manifest_sha256"]}
    monkeypatch.setattr(runner, "_repo_relative_file", lambda *_: source)
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda *_: tmp_path)
    monkeypatch.setattr(runner, "_run_result_path", lambda *args, **kwargs: result)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **kwargs: identity)
    monkeypatch.setattr(cifar10, "_evaluate", lambda *args: {"validation_accuracy": 0.75,
                                                              "validation_cross_entropy": 0.5})
    real_identity_validator = runner._verify_ordinary_vision_loaded_identity
    identity_returns: list[Path] = []
    def validate_identity(root: Path, *args: Any, **kwargs: Any) -> Any:
        value = real_identity_validator(root, *args, **kwargs)
        identity_returns.append(root)
        return value
    monkeypatch.setattr(runner, "_verify_ordinary_vision_loaded_identity", validate_identity)
    original_validator = runner._validate_vision_snapshot_index
    validations: list[Path] = []
    def validate(root: Path, **kwargs: Any) -> None:
        """Record each dispatch while retaining actual teacher validation."""
        validations.append(root)
        original_validator(root, **kwargs)
    monkeypatch.setattr(runner, "_validate_vision_snapshot_index", validate)
    original_provenance: list[bytes] = []
    def corrupt() -> None:
        """Change test-owned final provenance and retain its original bytes."""
        path = result / "provenance.json"
        original_provenance.append(path.read_bytes())
        document = json.loads(original_provenance[-1])
        document["teacher_final_snapshot"]["epoch"] += 1
        path.write_text(json.dumps(document), encoding="utf-8")
    calls: list[int] = []
    def worker(**kwargs: Any) -> None:
        """Publish the real teacher evidence without starting a worker process."""
        calls.append(1)
        harness = _Workload(planned_steps=3)
        for name in ("data_to_device", "forward", "loss", "acquire_exact", "prepare_optimizer_state", "apply_update"):
            setattr(workload, name, getattr(harness, name))
        workload.step_flops = None
        workload.completed_work_counts = None
        resolved_digest = hashlib.sha256((result / "resolved.toml").read_bytes()).hexdigest()
        metadata = OrdinaryTerminalMetadata(
            status=load_ordinary_status(result), seed=0, device="cuda",
            provenance={"format_version": "cat_provenance_v1", "source_config": source.as_posix(),
                        "source_toml_sha256": hashlib.sha256((ROOT / source).read_bytes()).hexdigest(),
                        "resolved_toml_sha256": resolved_digest, "seed": 0, "execution_identity": identity,
                        "vision_raw_data_identity": loaded_identity,
                        "result_path": result.relative_to(ROOT).as_posix()},
        )
        recorder = _recorder(result, event_capacity=runner._ordinary_event_capacity(config, workload),
                             workload=workload, config=config)
        run_training(workload=workload, batches=list(range(3)), recorder=recorder,
                     terminal_metadata=metadata, planned_steps=3,
                     snapshot_after_steps=workload.snapshot_after_steps, snapshot_writer=workload.snapshot_writer)
        if damage == "fresh":
            corrupt()
    monkeypatch.setattr(runner, "launch_fresh_worker", worker)
    try:
        if damage == "fresh":
            with pytest.raises(runner.ExistingResultError):
                runner.run_experiment(source, tmp_path)
        else:
            assert runner.run_experiment(source, tmp_path) == result
            if damage == "reuse":
                corrupt()
                with pytest.raises(runner.ExistingResultError):
                    runner.run_experiment(source, tmp_path)
            else:
                assert runner.run_experiment(source, tmp_path) == result
        assert calls == [1]
        assert validations == [result] * (1 if damage == "fresh" else 2)
        assert identity_returns == [result] * len(validations)
    finally:
        if original_provenance:
            (result / "provenance.json").write_bytes(original_provenance[0])


@pytest.mark.parametrize("phase", ["fresh", "reuse"])
@pytest.mark.parametrize("damage", ["missing", "extra", "reordered", "duplicate", "step", "digest", "bytes", "escape"])
def test_teacher_snapshot_mutations_fresh_and_reuse_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str, damage: str,
) -> None:
    """Reject each damaged teacher snapshot record through the actual parent path."""
    from experiments import runner
    from experiments.outputs import OrdinaryTerminalMetadata, load_ordinary_status
    from experiments.training import run_training
    from tests.experiments.test_training_sections import _Workload, _recorder

    config, workload, loaded_identity = _host_teacher_prepared(monkeypatch, tmp_path, 2, 6)
    result = tmp_path / "result"
    source = config.source_config
    identity = {"test": "host", "prepared_data_manifest_sha256": loaded_identity["manifest_sha256"]}
    monkeypatch.setattr(runner, "_repo_relative_file", lambda *_: source)
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda *_: tmp_path)
    monkeypatch.setattr(runner, "_run_result_path", lambda *args, **kwargs: result)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **kwargs: identity)
    monkeypatch.setattr(cifar10, "_evaluate", lambda *args: {"validation_accuracy": 0.75,
                                                              "validation_cross_entropy": 0.5})
    containment = runner._preflight_vision_result_containment
    validator = runner._validate_vision_snapshot_index
    real_identity_validator = runner._verify_ordinary_vision_loaded_identity
    boundaries: list[str] = []
    def check_containment(root: Path, **kwargs: Any) -> None:
        """Observe the real preflight before it examines result paths."""
        boundaries.append("containment")
        containment(root, **kwargs)
    def check_snapshots(root: Path, **kwargs: Any) -> None:
        """Observe the real validator without replacing its decisions."""
        boundaries.append("snapshots")
        validator(root, **kwargs)
    def check_identity(root: Path, *args: Any, **kwargs: Any) -> Any:
        value = real_identity_validator(root, *args, **kwargs)
        boundaries.append("identity")
        return value
    monkeypatch.setattr(runner, "_preflight_vision_result_containment", check_containment)
    monkeypatch.setattr(runner, "_validate_vision_snapshot_index", check_snapshots)
    monkeypatch.setattr(runner, "_verify_ordinary_vision_loaded_identity", check_identity)
    originals: dict[Path, bytes] = {}
    def corrupt() -> None:
        """Mutate fixture-owned evidence and retain the exact original bytes."""
        index_path = result / "snapshots/index.json"
        originals[index_path] = index_path.read_bytes()
        document = json.loads(originals[index_path])
        rows = document["snapshots"]
        assert len(rows) == 2
        if damage == "missing":
            rows.pop()
        elif damage == "extra":
            rows.append({**rows[-1], "checkpoint_id": "epoch_3"})
        elif damage == "reordered":
            rows.reverse()
        elif damage == "duplicate":
            rows[1] = dict(rows[0])
        elif damage == "step":
            rows[-1]["completed_optimizer_steps"] += 1
        elif damage == "digest":
            rows[-1]["sha256"] = rows[-1]["snapshot_sha256"] = "0" * 64
        elif damage == "escape":
            rows[-1]["path"] = rows[-1]["snapshot_path"] = "../outside.pt"
        else:
            path = result / rows[-1]["path"]
            originals[path] = path.read_bytes()
            path.write_bytes(originals[path] + b"damage")
        index_path.write_text(json.dumps(document), encoding="utf-8")
    calls: list[int] = []
    def worker(**kwargs: Any) -> None:
        """Publish two real epoch snapshots without launching a child."""
        calls.append(1)
        harness = _Workload(planned_steps=6)
        for name in ("data_to_device", "forward", "loss", "acquire_exact", "prepare_optimizer_state", "apply_update"):
            setattr(workload, name, getattr(harness, name))
        workload.step_flops = None
        workload.completed_work_counts = None
        digest = hashlib.sha256((result / "resolved.toml").read_bytes()).hexdigest()
        metadata = OrdinaryTerminalMetadata(
            status=load_ordinary_status(result), seed=0, device="cuda",
            provenance={"format_version": "cat_provenance_v1", "source_config": source.as_posix(),
                        "source_toml_sha256": hashlib.sha256((ROOT / source).read_bytes()).hexdigest(),
                        "resolved_toml_sha256": digest, "seed": 0, "execution_identity": identity,
                        "vision_raw_data_identity": loaded_identity,
                        "result_path": result.relative_to(ROOT).as_posix()},
        )
        recorder = _recorder(result, event_capacity=runner._ordinary_event_capacity(config, workload),
                             workload=workload, config=config)
        run_training(workload=workload, batches=list(range(6)), recorder=recorder,
                     terminal_metadata=metadata, planned_steps=6,
                     snapshot_after_steps=workload.snapshot_after_steps, snapshot_writer=workload.snapshot_writer)
        if phase == "fresh":
            corrupt()
    monkeypatch.setattr(runner, "launch_fresh_worker", worker)
    try:
        if phase == "reuse":
            assert runner.run_experiment(source, tmp_path) == result
            assert boundaries == ["containment", "identity", "snapshots"]
            corrupt()
        with pytest.raises(runner.ExistingResultError):
            runner.run_experiment(source, tmp_path)
        expected = (["containment", "identity", "snapshots"] if phase == "reuse" else []) + ["containment"]
        if damage in {"reordered", "step"}:
            expected.extend(["identity", "snapshots"])
        assert boundaries == expected
        assert calls == [1]
    finally:
        for path, content in originals.items():
            path.write_bytes(content)
