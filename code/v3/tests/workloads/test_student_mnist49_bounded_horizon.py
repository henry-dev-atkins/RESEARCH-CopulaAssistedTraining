"""Check the Student-MNIST49 bounded scale using the real parser and guard."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cat.common import CATConfigurationError
from experiments.config import ConfigError, load_and_validate_config, load_toml, validate_resolved_config
from experiments.runner import _training_batches
from experiments.workloads import mnist
from experiments.workloads.mnist import _require_student_mnist49_config


BOUNDED = Path("configs/test-suite/non_gaussian/student_mnist49/reference_condition/experiment.toml")
PAPER = Path(
    "configs/paper-suite/student_mnist49/"
    "cat_ar0p1_student_t_copula_random_sparse_architectural_linear_row_gradient_cpp/seed0/experiment.toml"
)


def test_bounded_config_has_declared_horizon_and_scientific_card() -> None:
    """Keep the paper condition while allowing one update after the warmup."""
    bounded = load_and_validate_config(BOUNDED)
    paper = load_and_validate_config(PAPER)
    assert bounded.training.max_steps == 257
    assert paper.training.max_steps == 0
    assert replace(bounded.training, max_steps=0) == paper.training
    for field in ("data", "model", "optimizer", "cat", "use_case"):
        assert getattr(bounded, field) == getattr(paper, field)
    assert bounded.data.dataset == "MNIST"
    assert bounded.data.subset is None
    assert bounded.data.batch_size == bounded.data.eval_batch_size == 256
    assert bounded.cat.warmup_steps == 256
    assert bounded.optimizer.rule == "sgd"
    assert (60000 + bounded.data.batch_size - 1) // bounded.data.batch_size == 235
    assert bounded.training.max_steps - bounded.cat.warmup_steps == 1
    assert bounded.training.max_steps <= bounded.training.epochs * 235


@pytest.mark.parametrize("epochs,max_steps", [(10, 257), (2, 0), (2, 257), (10, 0)])
def test_parser_accepts_valid_bounded_training_scales(epochs: int, max_steps: int) -> None:
    """Parse reduced scales and the uncapped scale for the bounded route."""
    document = load_toml(BOUNDED)
    document["training"]["epochs"] = epochs
    document["training"]["max_steps"] = max_steps
    config = validate_resolved_config(document, source_config=BOUNDED)
    assert (config.training.epochs, config.training.max_steps) == (epochs, max_steps)


@pytest.mark.parametrize("epochs,max_steps", [(10, 257), (2, 0), (2, 257), (10, 0)])
def test_guard_accepts_valid_training_scales(epochs: int, max_steps: int) -> None:
    """Accept reduced scales and the uncapped scale at the workload boundary."""
    config = load_and_validate_config(BOUNDED)
    config = replace(config, training=replace(config.training, epochs=epochs, max_steps=max_steps))
    _require_student_mnist49_config(config)


@pytest.mark.parametrize("epochs,max_steps", [(2, 0), (10, 257), (2, 257)])
def test_guard_rejects_shortened_paper_scales(epochs: int, max_steps: int) -> None:
    """Keep paper sources at ten epochs and no step cap."""
    config = load_and_validate_config(PAPER)
    config = replace(config, training=replace(config.training, epochs=epochs, max_steps=max_steps))
    with pytest.raises(CATConfigurationError, match="training metadata"):
        _require_student_mnist49_config(config)


def test_guard_accepts_full_paper_scale() -> None:
    """Accept the complete uncapped paper source."""
    _require_student_mnist49_config(load_and_validate_config(PAPER))


@pytest.mark.parametrize("field,value", [
    ("epochs", 0), ("epochs", -1), ("epochs", True), ("epochs", 1.5),
    ("max_steps", -1), ("max_steps", True), ("max_steps", 1.5),
])
def test_guard_rejects_invalid_training_scalars(field: str, value: object) -> None:
    """Reject invalid horizon scalars directly at the workload guard."""
    config = load_and_validate_config(BOUNDED)
    config = replace(config, training=replace(config.training, **{field: value}))
    with pytest.raises(CATConfigurationError, match="training metadata"):
        _require_student_mnist49_config(config)


@pytest.mark.parametrize("source", [None, 123, "", Path(".")])
def test_guard_rejects_invalid_source_identity(source: object) -> None:
    """Reject absent or malformed source identities with a configuration error."""
    config = replace(load_and_validate_config(PAPER), source_config=source)
    with pytest.raises(CATConfigurationError, match="source"):
        _require_student_mnist49_config(config)


def test_guard_rejects_missing_source_identity() -> None:
    """Reject a configuration that has no source identity."""
    config = load_and_validate_config(PAPER)
    fields = vars(config).copy()
    del fields["source_config"]
    with pytest.raises(CATConfigurationError, match="source"):
        _require_student_mnist49_config(SimpleNamespace(**fields))


def test_guard_rejects_more_than_ten_epochs() -> None:
    """Keep the full protocol's ten-epoch upper limit."""
    config = load_and_validate_config(PAPER)
    config = replace(config, training=replace(config.training, epochs=11))
    with pytest.raises(CATConfigurationError, match="training metadata"):
        _require_student_mnist49_config(config)


@pytest.mark.parametrize("epochs,max_steps", [(11, 0), (2, 0), (10, 257)])
def test_parser_rejects_invalid_or_shortened_paper_scales(epochs: int, max_steps: int) -> None:
    """Keep the paper configuration at ten uncapped epochs."""
    document = load_toml(PAPER)
    document["training"]["epochs"] = epochs
    document["training"]["max_steps"] = max_steps
    with pytest.raises(ConfigError, match="training."):
        validate_resolved_config(document, source_config=PAPER)


def test_parser_rejects_bounded_epochs_above_ten() -> None:
    """Reject bounded runs that exceed the paper epoch limit."""
    document = load_toml(BOUNDED)
    document["training"]["epochs"] = 11
    with pytest.raises(ConfigError, match="training.epochs"):
        validate_resolved_config(document, source_config=BOUNDED)


@pytest.mark.parametrize("field,value", [("epochs", 0), ("epochs", True), ("max_steps", -1), ("max_steps", 1.5)])
def test_parser_rejects_invalid_training_scales(field: str, value: object) -> None:
    """Keep production scalar validation for reduced training scales."""
    document = load_toml(BOUNDED)
    document["training"][field] = value
    with pytest.raises(ConfigError, match=f"training.{field}"):
        validate_resolved_config(document, source_config=BOUNDED)


@pytest.mark.parametrize("field,value", [("batch_size", 128), ("eval_batch_size", 128)])
def test_guard_rejects_changed_batch_sizes(field: str, value: int) -> None:
    """Preserve the canonical batch sizes for shortened training."""
    config = load_and_validate_config(BOUNDED)
    config = replace(config, data=replace(config.data, **{field: value}))
    with pytest.raises(CATConfigurationError, match="batch_size"):
        _require_student_mnist49_config(config)


@pytest.mark.parametrize("epochs,max_steps,expected", [(10, 257, 257), (1, 257, 235), (2, 0, 470)])
def test_runner_respects_effective_training_horizon(epochs: int, max_steps: int, expected: int) -> None:
    """Count batches from the actual runner with a repeatable CPU loader."""
    config = load_and_validate_config(PAPER)
    config = replace(config, training=replace(config.training, epochs=epochs, max_steps=max_steps))
    assert len(list(_training_batches(range(235), config))) == expected


@pytest.mark.parametrize("epochs,max_steps,expected", [(10, 257, 257), (1, 257, 235), (2, 0, 470)])
def test_student_builder_passes_effective_horizon_to_cat(
        monkeypatch: pytest.MonkeyPatch, epochs: int, max_steps: int, expected: int,
        ) -> None:
    """Capture the real builder's CAT argument using CPU-only boundary substitutes."""
    config = load_and_validate_config(BOUNDED)
    config = replace(config, training=replace(config.training, epochs=epochs, max_steps=max_steps))
    monkeypatch.setattr(mnist, "_seed_process", lambda config: None)
    monkeypatch.setattr(mnist.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mnist, "_build_model_with_initialisation_stream", lambda *args, **kwargs: FakeModel())
    from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader
    monkeypatch.setattr(mnist, "build_student_mnist49_data", lambda config: (VerifiedTestLoader(range(235)), ()))
    monkeypatch.setattr(mnist, "_build_student_mnist49_geometry", lambda *args: None)
    monkeypatch.setattr(mnist, "ensure_lowrank_extension_loaded", lambda *args: None)
    monkeypatch.setattr(mnist.torch, "empty", lambda *args, **kwargs: None)
    monkeypatch.setattr(mnist.torch, "zeros", lambda *args, **kwargs: None)
    monkeypatch.setattr(mnist.torch, "full", lambda *args, **kwargs: None)
    captured: list[int] = []

    def capture_cat_step(**kwargs: Any) -> Any:
        """Capture the horizon before any CAT or CUDA construction."""
        captured.append(kwargs["planned_steps"])
        raise CapturedHorizon

    monkeypatch.setattr(mnist, "build_public_cat_step", capture_cat_step)
    with pytest.raises(CapturedHorizon):
        mnist.build_student_mnist49_workload(config)
    assert captured == [expected]


class CapturedHorizon(Exception):
    """Stop the builder after capturing its CAT horizon."""


class FakeModel:
    """Provide the model boundary without allocating a CUDA model."""

    def train(self) -> None:
        """Accept the builder's training-mode call."""
