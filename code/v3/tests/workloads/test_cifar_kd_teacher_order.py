"""Host checks for teacher verification before CIFAR student construction."""

from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from cat.common import derive_seed
from experiments.config import load_and_validate_config
from experiments.protocols import validate_protocol_table
from experiments.workloads import cifar10
from tests.experiments.test_cifar_teacher_epoch_checkpoints import _publish_one_epoch_teacher


ROOT = Path(__file__).resolve().parents[2]


class StudentReached(Exception):
    """Stop the builder before allocating a student on CUDA."""


@pytest.fixture
def host_only_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deny process, network and native loading before the teacher is published."""
    import socket
    import subprocess

    def denied(*args: object, **kwargs: object) -> None:
        raise AssertionError("unsafe host fixture operation")

    monkeypatch.setattr(subprocess, "Popen", denied)
    monkeypatch.setattr(subprocess, "run", denied)
    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket, "create_connection", denied)
    from torch.utils import cpp_extension

    monkeypatch.setattr(cpp_extension, "load", denied)
    monkeypatch.setattr(cpp_extension, "load_inline", denied)
    monkeypatch.setattr(torch.ops, "load_library", denied)


def _config(path: str, seed: int = 0):
    """Load a declared student config and select its root seed."""
    config = load_and_validate_config(ROOT / path)
    return replace(config, experiment=replace(config.experiment, seed=seed))


def _host_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep reached device and seed setup on the host."""
    monkeypatch.setattr(cifar10, "require_cuda_config", lambda *args: None)
    monkeypatch.setattr(cifar10, "seed_process", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda *args: None)
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(torch, "manual_seed", lambda seed: torch.default_generator.manual_seed(seed))
    original_fork = torch.random.fork_rng
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: original_fork(devices=[]))


def _published_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Publish real bounded evidence and bind the student to its final snapshot."""
    with monkeypatch.context() as fixture_patch:
        _, workload, result = _publish_one_epoch_teacher(
            fixture_patch, tmp_path, lambda: torch.nn.Linear(1, 1), {}
        )
        expected = {name: value.detach().clone() for name, value in workload.model.state_dict().items()}
    final = json.loads((result / "provenance.json").read_text(encoding="utf-8"))["teacher_final_snapshot"]
    config = _config("configs/test-suite/cifar10_kd/baseline_torch/experiment.toml")
    values = dict(config.protocol.values, teacher_path=str(result / final["path"]),
                  teacher_sha256=final["sha256"])
    card = validate_protocol_table(config.protocol.protocol_id, values)
    return replace(config, protocol=card), expected


def test_kd_verified_teacher_precedes_student(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                               host_only_boundaries: None) -> None:
    """The real authenticated teacher is frozen before the student constructor."""
    config, expected = _published_config(monkeypatch, tmp_path)
    _host_boundaries(monkeypatch)
    monkeypatch.setattr(cifar10, "CIFAR10ResNet34", lambda: torch.nn.Linear(1, 1))
    actual_loader = cifar10._load_verified_teacher
    teachers = []
    def load_teacher(config):
        teacher = actual_loader(config)
        teachers.append(teacher)
        return teacher
    def student():
        assert len(teachers) == 1, "verified teacher must precede student"
        teacher = teachers[0]
        assert not teacher.training
        assert all(not parameter.requires_grad for parameter in teacher.parameters())
        assert all(torch.equal(teacher.state_dict()[name], value) for name, value in expected.items())
        raise StudentReached
    monkeypatch.setattr(cifar10, "_load_verified_teacher", load_teacher)
    monkeypatch.setattr(cifar10, "CIFAR10ResNet18", student)
    with pytest.raises(StudentReached):
        cifar10.build_knowledge_distillation_workload(config)
    assert len(teachers) == 1


def test_kd_teacher_failure_prevents_student(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                              host_only_boundaries: None) -> None:
    """An invalid bound digest fails before student construction."""
    config, _ = _published_config(monkeypatch, tmp_path)
    values = dict(config.protocol.values, teacher_sha256="0" * 64)
    config = replace(config, protocol=validate_protocol_table(config.protocol.protocol_id, values))
    _host_boundaries(monkeypatch)
    calls = []
    monkeypatch.setattr(cifar10, "CIFAR10ResNet18", lambda: calls.append(True) or torch.nn.Linear(1, 1))
    with pytest.raises(cifar10.CATConfigurationError, match="final provenance"):
        cifar10.build_knowledge_distillation_workload(config)
    assert calls == []


@pytest.mark.parametrize("path,builder", [
    ("configs/paper-suite/cifar10_kd/no_kd_baseline_torch/seed0/experiment.toml", "kd"),
    ("configs/test-suite/cifar10_loss_sampling/baseline_torch/experiment.toml", "sampling"),
])
def test_no_teacher_for_non_kd_routes(monkeypatch: pytest.MonkeyPatch, path: str, builder: str) -> None:
    """Non-KD public routes reach the student without loading a teacher."""
    config = _config(path)
    _host_boundaries(monkeypatch)
    monkeypatch.setattr(cifar10, "_load_verified_teacher", lambda config: pytest.fail("teacher loaded"))
    def student():
        raise StudentReached
    monkeypatch.setattr(cifar10, "CIFAR10ResNet18", student)
    with pytest.raises(StudentReached):
        if builder == "kd":
            cifar10.build_knowledge_distillation_workload(config)
        else:
            cifar10.build_loss_prioritised_sampling_workload(config)


def test_student_initialisation_stream_independent_of_teacher(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real CPU RNG forks isolate the student from teacher random draws."""
    real_fork = torch.random.fork_rng
    assert torch.random.fork_rng is real_fork
    _host_boundaries(monkeypatch)
    seeds = []
    def seed(value):
        seeds.append(value)
        return torch.default_generator.manual_seed(value)
    monkeypatch.setattr(torch, "manual_seed", seed)
    def teacher(config):
        torch.rand(17)
        return torch.nn.Linear(1, 1).requires_grad_(False).eval()
    monkeypatch.setattr(cifar10, "_load_verified_teacher", teacher)
    captured = []
    def student():
        captured.append(torch.nn.Linear(4, 2).weight.detach().clone())
        raise StudentReached
    monkeypatch.setattr(cifar10, "CIFAR10ResNet18", student)
    kd = _config("configs/test-suite/cifar10_kd/baseline_torch/experiment.toml")
    no_kd = _config("configs/paper-suite/cifar10_kd/no_kd_baseline_torch/seed0/experiment.toml")
    for config in (kd, no_kd, replace(no_kd, experiment=replace(no_kd.experiment, seed=1))):
        before = torch.random.get_rng_state().clone()
        with pytest.raises(StudentReached):
            cifar10.build_knowledge_distillation_workload(config)
        # The controlled teacher draws outside its own fork. Compare fork restoration
        # independently in the non-KD arms where no other draws occur.
        if config is not kd:
            assert torch.equal(torch.random.get_rng_state(), before)
    assert seeds == [derive_seed(0, "model_initialisation"), derive_seed(0, "model_initialisation"),
                     derive_seed(1, "model_initialisation")]
    assert torch.equal(captured[0], captured[1])
    assert not torch.equal(captured[1], captured[2])
