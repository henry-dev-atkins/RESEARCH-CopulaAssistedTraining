"""Ordinary terminal status uses zero-based confirmed step ordinals."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cat.common import CATConfigurationError
from experiments import runner, training
from experiments.measurements import UnifiedMeasurements
from experiments.outputs import (
    OrdinaryTerminalMetadata, initial_ordinary_status, load_ordinary_status,
    sha256_file, write_ordinary_status,
)
from experiments import workloads
from experiments.workloads import _reference, cifar10


class _Event:
    def record(self) -> None:
        pass


@pytest.mark.parametrize(
    "ordinal,round_id,prefix",
    [(-1, -1, {"0": 0, "1": 0, "2": 0, "3": 0}),
     (5, 1, {"0": 2, "1": 2, "2": 0, "3": 0})],
)
def test_federated_status_preserves_committed_boundary(
    tmp_path: Path, ordinal: int, round_id: int, prefix: dict[str, int]
) -> None:
    """The status retains the last barrier and each committed client prefix."""

    status = {
        "format": "cat_status",
        "state": "failed",
        "completed_global_step": ordinal,
        "completed_round": round_id,
        "client_local_prefix": prefix,
        "failure_stage": "training",
        "failed_section": None,
        "exception_type": "ValueError",
        "exception_message": "failed round",
    }
    (tmp_path / "status.json").write_text(json.dumps(status), encoding="utf-8")
    loaded = load_ordinary_status(tmp_path)
    write_ordinary_status(tmp_path, loaded)
    assert json.loads((tmp_path / "status.json").read_text(encoding="utf-8")) == status


@pytest.mark.skip(reason="federated workstream is deferred")
@pytest.mark.parametrize("cat_enabled", [False, True])
def test_federated_failure_keeps_uncommitted_local_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cat_enabled: bool,
) -> None:
    """A failed round retains local facts without advancing the barrier."""

    status = initial_ordinary_status()
    source_config = tmp_path / "source.toml"
    source_config.write_text("seed = 0\n", encoding="utf-8")
    config = SimpleNamespace(use_case=SimpleNamespace(protocol_id="federated_cifar10_resnet18"), cat=None)
    model = torch.nn.Linear(1, 1)
    recorder = UnifiedMeasurements(
        tmp_path, event_capacity=3, config=config,
        workload=SimpleNamespace(model=model), event_factory=_Event,
        synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0,
    )
    cat_step = SimpleNamespace(recorder=recorder, report=lambda: {"completed_global_step": 2}) if cat_enabled else None
    rows = [
        {"record_ordinal": 0, "physical_step": 0, "row_type": "training_step", "global_step": 0, "client_id": 0, "round_id": 0, "local_step": 0},
        {"record_ordinal": 1, "physical_step": 1, "row_type": "training_step", "global_step": 0, "client_id": 1, "round_id": 0, "local_step": 0},
        {"record_ordinal": 3, "physical_step": 2, "row_type": "training_step", "global_step": 1, "client_id": 0, "round_id": 1, "local_step": 1},
    ]
    workload = SimpleNamespace(
        cat_step=cat_step, metadata={}, train_loader=[], model=model,
        _model_provenance={"class": type(model).__qualname__, "parameters": ["weight"], "groups": [0]},
        federated_evidence=lambda: {
            "completed_global_step": 2, "completed_round": 0,
            "client_local_prefix": {"0": 1, "1": 1, "2": 0, "3": 0}, "training_rows": rows,
        },
    )
    metadata = SimpleNamespace(status=status, seed=0, device="cuda", provenance={})
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *args: status)
    monkeypatch.setattr(runner, "load_toml", lambda *args: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(runner, "_is_heldout_gradient", lambda *args: False)
    monkeypatch.setattr(runner, "_load_bindings", lambda *args: {})
    monkeypatch.setattr(runner, "_ordinary_terminal_metadata", lambda *args: metadata)
    monkeypatch.setattr(_reference, "seed_process", lambda *args: None)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *args: None)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *args: None)
    monkeypatch.setattr(runner, "_ordinary_recorder_factory", lambda *args: None)
    monkeypatch.setattr(runner, "_build_workload", lambda *args, **kwargs: workload)
    monkeypatch.setattr(runner, "_ordinary_rng_record", lambda *args: {})
    monkeypatch.setattr(runner, "_training_batches", lambda *args: ())
    monkeypatch.setattr(runner, "_close_workload_data_loaders", lambda *args: None)
    monkeypatch.setattr(training, "_planned_optimizer_steps", lambda *args: 4)
    original_init = UnifiedMeasurements.__init__
    constructed = []

    def host_init(self, *args, **kwargs):
        kwargs.update(event_factory=_Event, synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0)
        original_init(self, *args, **kwargs)
        constructed.append(self)

    monkeypatch.setattr(UnifiedMeasurements, "__init__", host_init)

    def fail(**kwargs: object) -> None:
        actual_recorder = recorder if cat_enabled else constructed[-1]
        actual_recorder.begin_trajectory()
        for step in range(3):
            actual_recorder.begin_step(step)
            for section in training.CANONICAL_SECTION_IDS:
                actual_recorder.begin_section(section, step)
                actual_recorder.end_section(section, step, outcome="completed")
            actual_recorder.end_step(step, outcome="completed")
            actual_recorder.record_completed_work(step=step, examples=1)
        actual_recorder.end_trajectory(outcome="failed")
        raise ValueError("failed round")

    monkeypatch.setattr(training, "run_training", fail)
    with pytest.raises(ValueError, match="failed round"):
        runner.run_worker(resolved_toml=tmp_path / "resolved.toml", result_dir=tmp_path,
                          evidence_mode="canonical", source_config=source_config)
    payload = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert (payload["completed_global_step"], payload["completed_round"], payload["client_local_prefix"]) == (
        2, 0, {"0": 1, "1": 1, "2": 0, "3": 0},
    )
    written = [json.loads(line) for line in (tmp_path / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    local = [row for row in written if row["row_type"] == "training_step"]
    assert [(row["record_ordinal"], row["client_id"], row["local_step"]) for row in local] == [
        (0, 0, 0), (1, 1, 0), (3, 0, 1),
    ]
    assert all("step_gpu_ms" in row for row in local)
    assert not (tmp_path / "summary.json").exists()


@pytest.mark.parametrize("steps,protocol,expected", [(1, "mnist_linear", 0), (3, "mnist_linear", 2)])
def test_terminal_status_and_metric_counts(tmp_path: Path, steps: int, protocol: str, expected: int) -> None:
    (tmp_path / "resolved.toml").write_text("seed = 0\n", encoding="utf-8")
    parameter = torch.nn.Parameter(torch.ones(1))
    config = SimpleNamespace(use_case=SimpleNamespace(protocol_id=protocol))
    recorder = UnifiedMeasurements(
        tmp_path, event_capacity=steps, config=config,
        workload=SimpleNamespace(model=SimpleNamespace(parameters=lambda: iter((parameter,)))),
        event_factory=_Event, synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0,
    )
    recorder.begin_trajectory()
    for step in range(steps):
        recorder.begin_step(step)
        for section in training.CANONICAL_SECTION_IDS:
            recorder.begin_section(section, step)
            recorder.end_section(section, step, outcome="completed")
        recorder.end_step(step, outcome="completed")
        recorder.record_completed_work(step=step, examples=1)
    recorder.end_trajectory(outcome="completed")
    metadata = OrdinaryTerminalMetadata(
        status=initial_ordinary_status(), seed=0, device="cuda",
        provenance={"format_version": "cat_provenance_v1p8", "source_config": "test.toml",
                    "resolved_toml_sha256": "a" * 64, "execution_identity": {"test": "ordinal"}},
    )
    recorder.finalize(terminal_metadata=metadata, terminal_metrics={})
    assert load_ordinary_status(tmp_path).completed_global_step == expected
    metrics = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert metrics[-1]["completed_global_step"] == steps


@pytest.mark.skip(reason="status ordinal fixture requires a CUDA-backed production recorder")
@pytest.mark.parametrize("reported,protocol,expected", [(-1, "mnist_linear", -1), (0, "mnist_linear", 0), (2, "mnist_linear", 2)])
def test_cat_failure_ordinal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reported: int, protocol: str, expected: int) -> None:
    status = initial_ordinary_status()
    source_config = tmp_path / "source.toml"
    source_config.write_text("seed = 0\n", encoding="utf-8")
    config = SimpleNamespace(use_case=SimpleNamespace(protocol_id=protocol), cat=None)
    cat_step = SimpleNamespace(recorder=SimpleNamespace(), report=lambda: {"completed_global_step": reported})
    model = torch.nn.Linear(1, 1)
    workload = SimpleNamespace(
        cat_step=cat_step, metadata={}, train_loader=[], model=model,
        _model_provenance={"class": type(model).__qualname__, "parameters": ["weight"], "groups": [0]},
    )
    metadata = SimpleNamespace(status=status, seed=0, device="cuda", provenance={})
    if protocol == "mnist_linear":
        from experiments.workloads import mnist
        from tests.experiments.test_vision_loaded_data_identity import _config, _prepared
        data_root = tmp_path / "prepared"
        data_root.mkdir()
        identity = _prepared(data_root, "MNIST")
        data_config = _config(data_root, "MNIST")
        train, _ = mnist.build_linear_image_data(data_config, dataset_name="MNIST")
        config.data = data_config.data
        workload.train_loader = train
        workload.metadata["vision_raw_data_identity"] = train.vision_raw_data_identity
        metadata.provenance["execution_identity"] = {"prepared_data_manifest_sha256": identity["manifest_sha256"]}
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *args: status)
    monkeypatch.setattr(runner, "load_toml", lambda *args: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(runner, "_is_heldout_gradient", lambda *args: False)
    monkeypatch.setattr(runner, "_load_bindings", lambda *args: {})
    monkeypatch.setattr(runner, "_ordinary_terminal_metadata", lambda *args: metadata)
    monkeypatch.setattr(_reference, "seed_process", lambda *args: None)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *args: None)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *args: None)
    monkeypatch.setattr(runner, "_ordinary_recorder_factory", lambda *args: None)
    monkeypatch.setattr(runner, "_build_workload", lambda *args, **kwargs: workload)
    monkeypatch.setattr(workloads, "vision_config_steps_per_epoch", lambda *args: len(workload.train_loader))
    monkeypatch.setattr(runner, "_ordinary_rng_record", lambda *args: {})
    monkeypatch.setattr(runner, "_training_batches", lambda *args: ())
    monkeypatch.setattr(runner, "_close_workload_data_loaders", lambda *args: None)
    monkeypatch.setattr(training, "_planned_optimizer_steps", lambda *args: 3)
    def fail(**kwargs: object) -> None:
        raise ValueError("training failure")
    monkeypatch.setattr(training, "run_training", fail)
    with pytest.raises(ValueError, match="training failure"):
        runner.run_worker(resolved_toml=tmp_path / "resolved.toml", result_dir=tmp_path,
                          evidence_mode="canonical", source_config=source_config)
    assert load_ordinary_status(tmp_path).completed_global_step == expected


@pytest.mark.skip(reason="knowledge-distillation workstream is deferred")
def test_cifar_teacher_status_ordinal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Load a valid three-step teacher only with the final step ordinal."""
    from contextlib import nullcontext
    from tests.experiments.test_cifar_teacher_epoch_checkpoints import _publish_one_epoch_teacher

    factory = cifar10.CIFAR10ResNet34
    producer, workload, result = _publish_one_epoch_teacher(monkeypatch, tmp_path, factory, {})
    provenance = json.loads((result / "provenance.json").read_text(encoding="utf-8"))
    final = provenance["teacher_final_snapshot"]
    snapshot = result / final["path"]
    assert producer.experiment.seed == provenance["seed"] == 0
    status = load_ordinary_status(result)
    assert status.completed_global_step == 2
    config = SimpleNamespace(protocol=SimpleNamespace(values={
        "teacher_snapshot_path": str(snapshot), "teacher_snapshot_sha256": final["sha256"],
    }), experiment=SimpleNamespace(seed=0), source_config="test-suite/test.toml")
    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "current_device", lambda: calls.append("device") or 0)
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: calls.append("fork") or nullcontext())
    monkeypatch.setattr(torch, "manual_seed", lambda *args: calls.append("seed"))
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda *args: calls.append("cuda_seed"))
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: calls.append("placement") or self)
    teacher = cifar10._load_verified_teacher(config)
    assert not teacher.training
    assert all(not parameter.requires_grad and parameter.device.type == "cpu" for parameter in teacher.parameters())
    assert calls == ["device", "fork", "seed", "cuda_seed", "placement"]
    for name, value in teacher.state_dict().items():
        torch.testing.assert_close(value, workload.model.state_dict()[name], rtol=0, atol=0)
    write_ordinary_status(result, replace(status, completed_global_step=3))
    monkeypatch.setattr(cifar10, "CIFAR10ResNet34", lambda: pytest.fail("teacher constructed"))
    with pytest.raises(CATConfigurationError, match="status completed_global_step"):
        cifar10._load_verified_teacher(config)
