"""CPU checks for terminal MNIST parameter-state evidence."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experiments.config import load_and_validate_config
from experiments.measurements import UnifiedMeasurements
from experiments.training import run_training
from experiments.workloads import mnist


def _digest(model: torch.nn.Module) -> str:
    """Independently encode the model state using the snapshot digest format."""

    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(f"{tensor.dtype}|{tuple(tensor.shape)}".encode("utf-8") + b"\0")
        digest.update(tensor.numpy().tobytes(order="C"))
    return digest.hexdigest()


@pytest.mark.parametrize(
    ("config_path", "model_type"),
    [
        ("configs/test-suite/mnist_convnet/baseline_cpp/experiment.toml", mnist.MNISTConvNet),
        ("configs/test-suite/mnist_convnet/baseline_torch/experiment.toml", mnist.MNISTConvNet),
        ("configs/test-suite/mnist_mlp/baseline_cpp/experiment.toml", mnist.MNISTMLP),
        ("configs/test-suite/mnist_mlp/baseline_torch/experiment.toml", mnist.MNISTMLP),
        ("configs/test-suite/linear_mnist/reference_condition/experiment.toml", mnist.MNISTLinear),
    ],
)
def test_terminal_metrics_include_actual_final_model_state(config_path: str, model_type: type) -> None:
    """The real terminal evaluator reports the current model without changing it."""

    config = load_and_validate_config(config_path)
    model = model_type()
    model.train()
    batches = [(torch.zeros(2, 1, 28, 28), torch.tensor([0, 1]))]
    workload = SimpleNamespace(
        model=model, train_loader=range(235), evaluation_loader=batches, metadata={},
        evaluator=lambda: mnist._evaluate(model, batches, 1),
    )
    mnist._with_mnist_checkpoints(config, workload, name_prefix="mnist_test")
    if model_type is not mnist.MNISTLinear:
        assert config.training.max_steps == 32
        assert workload.snapshot_after_steps == {}
    before = {name: value.clone() for name, value in model.state_dict().items()}
    metrics = workload.evaluator()
    assert metrics["model_state_sha256"] == _digest(model)
    assert 0 <= metrics["validation_accuracy"] <= 1
    assert metrics["validation_cross_entropy"] >= 0
    assert model.training
    assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())
    with torch.no_grad():
        next(model.parameters()).add_(0.25)
    changed = workload.evaluator()
    assert changed["model_state_sha256"] == _digest(model)
    assert changed["model_state_sha256"] != metrics["model_state_sha256"]


@pytest.mark.parametrize("later_update", [False, True])
def test_terminal_digest_describes_final_state_after_snapshot(tmp_path: Path, later_update: bool) -> None:
    """A terminal snapshot matches, while an earlier snapshot remains unchanged."""

    config = load_and_validate_config("configs/test-suite/mnist_mlp/baseline_torch/experiment.toml")
    model = mnist.MNISTMLP()
    batches = [(torch.zeros(2, 1, 28, 28), torch.tensor([0, 1]))]
    workload = SimpleNamespace(
        model=model, train_loader=range(235), evaluation_loader=batches, metadata={},
        evaluator=lambda: mnist._evaluate(model, batches, 1),
    )
    mnist._with_mnist_checkpoints(config, workload, name_prefix="mnist_test")
    entry = workload.snapshot_writer(
        result_dir=tmp_path, global_step=1, epoch="epoch_1",
        resolved_toml_sha256="digest", cumulative_training_wall_time_seconds=1.0,
    )
    indexed = json.loads((tmp_path / "snapshots" / "index.json").read_text(encoding="utf-8"))
    assert indexed["snapshots"][0]["model_state_sha256"] == entry["model_state_sha256"]
    if later_update:
        with torch.no_grad():
            next(model.parameters()).add_(0.25)
    terminal = workload.evaluator()["model_state_sha256"]
    assert terminal == _digest(model)
    assert (terminal == entry["model_state_sha256"]) is (not later_update)


def _run_prefix_control(tmp_path: Path, *, failed: bool) -> None:
    """Run one host CAT step and check evaluation follows confirmation."""
    from experiments.config import serialize_resolved_toml_utf8
    from experiments.outputs import sha256_file
    from experiments.training import CANONICAL_SECTION_IDS
    from tests.experiments.test_outputs import _HostEvent, _elapsed_ms, _terminal_metadata

    class Recorder(UnifiedMeasurements):
        def bind_cat_runtime(self, runtime: object) -> None:
            """The fake CAT runtime has no device-owned state."""

        def record_completed_cat_step(self, **kwargs: object) -> None:
            """The fake runtime has no completed step to record."""

        def record_language_activity(self, *args: object, **kwargs: object) -> None:
            """The image fixture has no language activity."""

        def record_final_runtime_evidence(self, *args: object, **kwargs: object) -> None:
            """The fake CAT runtime has no estimator diagnostics."""

    config = load_and_validate_config("configs/test-suite/mnist_mlp/baseline_torch/experiment.toml")
    model = mnist.MNISTMLP()
    batches = [(torch.zeros(2, 1, 28, 28), torch.tensor([0, 1]))]
    calls: list[bool] = []

    def evaluate() -> dict:
        calls.append(True)
        return dict(mnist._evaluate(model, batches, 1))

    workload = SimpleNamespace(model=model, train_loader=range(235), evaluation_loader=batches,
                               metadata={}, evaluator=evaluate)
    mnist._with_mnist_checkpoints(config, workload, name_prefix="mnist_test")
    (tmp_path / "resolved.toml").write_bytes(serialize_resolved_toml_utf8(config.raw))
    recorder = Recorder(tmp_path, event_capacity=1, config=config, workload=workload,
                        event_factory=_HostEvent, synchronizer=lambda: None, elapsed_ms=_elapsed_ms)
    metadata = _terminal_metadata(sha256_file(tmp_path / "resolved.toml"))

    class Cat:
        last_selection = None
        last_estimate = None
        last_flop_facts = None

        def __init__(self) -> None:
            """Bind the same recorder used by the training loop."""
            self.recorder = recorder

        def step(self, batch: object, *, global_step: int) -> SimpleNamespace:
            """Record a real host step and mutate its model."""
            self.recorder.begin_step(global_step)
            for section in CANONICAL_SECTION_IDS:
                self.recorder.begin_section(section, global_step)
                self.recorder.end_section(section, global_step, outcome="completed")
            with torch.no_grad():
                next(model.parameters()).add_(1)
            self.recorder.end_step(global_step, outcome="completed")
            return SimpleNamespace(prediction=None, loss=None)

        def report(self) -> dict:
            """Report the confirmed or failed prefix."""
            return {"completed_global_step": -1 if failed else 0, "first_failed_step": 0 if failed else -1,
                    "runtime_error": None, "estimator_error": 1 if failed else None}

    before = _digest(model)
    if failed:
        with pytest.raises(RuntimeError, match="CAT trajectory failed"):
            run_training(workload=workload, batches=batches, recorder=recorder, cat_step=Cat(),
                         planned_steps=1, terminal_metadata=metadata)
        assert not calls
        assert not (tmp_path / "metrics.jsonl").exists()
    else:
        run_training(workload=workload, batches=batches, recorder=recorder, cat_step=Cat(),
                     planned_steps=1, terminal_metadata=metadata)
        assert calls == [True]
        assert recorder._ended
    assert _digest(model) != before


def test_failed_prefix_does_not_evaluate_mutated_model(tmp_path: Path) -> None:
    """A failed CAT report prevents terminal metrics for a mutated suffix."""
    _run_prefix_control(tmp_path, failed=True)


def test_successful_prefix_evaluates_after_closure(tmp_path: Path) -> None:
    """A confirmed CAT prefix reaches terminal evaluation after closure."""
    _run_prefix_control(tmp_path, failed=False)
