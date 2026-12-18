"""Check the full temporal-fill configuration at the public parser boundary."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from experiments.config import (
    ConfigError,
    load_and_validate_config,
    load_toml,
    resolve_extends,
    validate_resolved_config,
)


SOURCE = Path("configs/diagnostics/temporal_fill/linear_mnist/ema/seed0/experiment.toml")

EXPECTED_SCIENTIFIC_ERRORS = {
    ("data", "batch_size"): "temporal-fill requires data.batch_size=256",
    ("model", "input_dim"): "temporal-fill requires model.input_dim=784",
    ("model", "output_dim"): "temporal-fill requires model.output_dim=10",
    ("model", "bias"): "mnist_linear requires model.bias=True; received False",
    ("model", "activation"): "mnist_linear requires model.activation='none'; received 'relu'",
    ("model", "hidden_dims"): "temporal-fill requires model.hidden_dims=[]",
    ("training", "epochs"): "mnist_linear requires training.epochs=10; received 11",
    ("training", "precision", "policy"): "[mnist_linear] requires precision policy 'fp32'",
    ("training", "allow_tf32"): "training.allow_tf32 must be false",
    ("training", "loss"): "temporal-fill requires training.loss='cross_entropy'",
    ("optimizer", "rule"): "temporal-fill requires optimizer.rule='momentum'",
    ("optimizer", "learning_rate"): "temporal-fill requires optimizer.learning_rate=1.0",
    ("optimizer", "momentum"): "temporal-fill requires optimizer.momentum=0.9",
    ("optimizer", "weight_decay"): "mnist_linear requires optimizer.weight_decay=0.0; received 0.01",
    ("optimizer", "grad_clip_norm"): "mnist_linear requires optimizer.grad_clip_norm=0.0; received 1.0",
    ("experiment", "seed"): "temporal-fill requires experiment.seed in {0,1,2}",
}


def _document() -> dict[str, Any]:
    """Load a fresh copy of the resolved full scientific diagnostic."""

    return deepcopy(dict(resolve_extends(SOURCE, load_toml(SOURCE))))


def _change(document: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    """Replace one nested configuration value in a resolved document."""

    table = document
    for key in path[:-1]:
        table = table[key]
    table[path[-1]] = value


def test_full_temporal_fill_accepts_declared_settings() -> None:
    """Accept the unmodified full temporal-fill diagnostic."""

    validate_resolved_config(_document(), source_config=SOURCE)


@pytest.mark.parametrize("path,value", [
    pytest.param(("data", "batch_size"), 128, id="batch_size"),
    pytest.param(("model", "input_dim"), 783, id="input_dim"),
    pytest.param(("model", "output_dim"), 11, id="output_dim"),
    pytest.param(("model", "bias"), False, id="bias"),
    pytest.param(("model", "activation"), "relu", id="activation"),
    pytest.param(("model", "hidden_dims"), (128,), id="hidden_dims"),
    pytest.param(("training", "epochs"), 11, id="epochs"),
    pytest.param(("training", "precision", "policy"), "fp16_mixed_static", id="precision"),
    pytest.param(("training", "allow_tf32"), True, id="tf32"),
    pytest.param(("training", "loss"), "mean_squared_error", id="loss"),
    pytest.param(("optimizer", "rule"), "sgd", id="optimizer_rule"),
    pytest.param(("optimizer", "learning_rate"), 0.5, id="learning_rate"),
    pytest.param(("optimizer", "momentum"), 0.5, id="momentum"),
    pytest.param(("optimizer", "weight_decay"), 0.01, id="weight_decay"),
    pytest.param(("optimizer", "grad_clip_norm"), 1.0, id="gradient_clipping"),
    pytest.param(("experiment", "seed"), 3, id="seed_outside_declared_set"),
])
def test_full_temporal_fill_rejects_changed_scientific_settings(path: tuple[str, ...], value: Any) -> None:
    """Reject each independently changed full-diagnostic scientific setting."""

    document = _document()
    _change(document, path, value)
    if path == ("optimizer", "rule"):
        del document["optimizer"]["momentum"]
    elif path == ("optimizer", "weight_decay"):
        document["optimizer"]["weight_decay_mode"] = "coupled"
        document["optimizer"]["weight_decay_scope"] = "exact_plus_estimated_stream"
    elif path == ("optimizer", "grad_clip_norm"):
        document["optimizer"]["grad_clip_scope"] = "exact_plus_estimated_stream"
    with pytest.raises(ConfigError) as caught:
        validate_resolved_config(document, source_config=SOURCE)
    assert str(caught.value) == EXPECTED_SCIENTIFIC_ERRORS[path]


@pytest.mark.parametrize("estimator", ["last_exact", "cumulative_mean", "ema", "max_lookback_mean"])
def test_temporal_estimators_require_temporal_diagnostic(estimator: str) -> None:
    """Accept each temporal estimator in its diagnostic and reject diagnostic absence."""

    document = _document()
    document["CAT"]["estimator"]["name"] = estimator
    validate_resolved_config(document, source_config=SOURCE)
    del document["diagnostic"]
    with pytest.raises(ConfigError) as caught:
        validate_resolved_config(document, source_config=SOURCE)
    assert str(caught.value) == "temporal estimators require diagnostic.kind='linear_mnist_temporal_fill'"


@pytest.mark.parametrize("path,value,expected", [
    pytest.param(("CAT", "warmup_steps"), 33, "temporal-fill requires warmup_steps=32", id="warmup"),
    pytest.param(("CAT", "active_ratio"), 0.2, "temporal-fill requires active_ratio=0.1", id="ratio"),
    pytest.param(("CAT", "selector", "name"), "cyclic",
                 "temporal-fill requires selector.name='random_sparse_architectural' and selector.unit='linear_row'",
                 id="selector"),
    pytest.param(("CAT", "closure"), "gradient", "temporal-fill requires closure='None'", id="closure"),
    pytest.param(("CAT", "compute_level"), "cpp_kernel",
                 "temporal-fill requires compute_level='dense'", id="compute"),
])
def test_full_temporal_fill_preserves_existing_cat_restrictions(
        path: tuple[str, ...], value: Any, expected: str) -> None:
    """Retain the existing CAT restrictions on the full diagnostic."""

    document = _document()
    _change(document, path, value)
    with pytest.raises(ConfigError) as caught:
        validate_resolved_config(document, source_config=SOURCE)
    if path == ("CAT", "selector", "name"):
        assert "cyclic selector" in str(caught.value) or str(caught.value) == expected
        document["CAT"]["estimator"] = {"name": "zero"}
        document["CAT"].pop("distribution", None)
        with pytest.raises(ConfigError, match="temporal-fill requires selector.name="):
            validate_resolved_config(document, source_config=SOURCE)
    else:
        assert str(caught.value) == expected


@pytest.mark.parametrize("path,value,expected", [
    pytest.param(("data", "dataset"), "FashionMNIST",
                 "mnist_linear requires data.dataset='MNIST'; received 'FashionMNIST'", id="dataset"),
    pytest.param(("model", "name"), "mlp",
                 "temporal-fill requires model.name='linear_classifier'", id="model"),
])
def test_full_temporal_fill_rejects_wrong_dataset_and_model(
        path: tuple[str, ...], value: str, expected: str) -> None:
    """Reject a different dataset or model for the full diagnostic."""

    document = _document()
    _change(document, path, value)
    with pytest.raises(ConfigError) as caught:
        validate_resolved_config(document, source_config=SOURCE)
    assert str(caught.value) == expected


@pytest.mark.parametrize("estimator", [
    "zero", "lowrank_diagonal", "last_exact", "cumulative_mean", "ema", "max_lookback_mean",
])
def test_full_temporal_fill_accepts_all_declared_estimators(estimator: str) -> None:
    """Accept each actual seed-zero full diagnostic and retain its estimator."""

    path = Path("configs/diagnostics/temporal_fill/linear_mnist") / estimator / "seed0/experiment.toml"
    config = load_and_validate_config(path)
    assert config.diagnostic.kind == "linear_mnist_temporal_fill"
    assert config.cat.estimator["name"] == estimator


@pytest.mark.parametrize("estimator", ["last_exact", "cumulative_mean", "ema", "max_lookback_mean"])
def test_temporal_estimators_reject_other_diagnostic(estimator: str) -> None:
    """Reject each temporal estimator under another ordinary diagnostic."""

    document = _document()
    document["CAT"]["estimator"]["name"] = estimator
    validate_resolved_config(document, source_config=SOURCE)
    document["diagnostic"]["kind"] = "linear_mnist_history"
    with pytest.raises(ConfigError) as caught:
        validate_resolved_config(document, source_config=SOURCE)
    assert str(caught.value) == "temporal estimators require diagnostic.kind='linear_mnist_temporal_fill'"


@pytest.mark.parametrize("condition,estimator", [
    ("cat_ar0p1_zero_random_gradient_cpp", "zero"),
    ("cat_ar0p1_lre_random_gradient_cpp", "lowrank_diagonal"),
])
def test_non_temporal_zero_and_lowrank_remain_valid(condition: str, estimator: str) -> None:
    """Accept ordinary Zero and LowRank routes without the temporal diagnostic."""

    path = Path("configs/test-suite/linear_mnist") / condition / "experiment.toml"
    config = load_and_validate_config(path)
    assert config.diagnostic is None
    assert config.cat.estimator["name"] == estimator
