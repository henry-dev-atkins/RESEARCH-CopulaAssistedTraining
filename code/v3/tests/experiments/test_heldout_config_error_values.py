"""Check held-out diagnostic configuration errors and declared consumers."""

from pathlib import Path
from typing import Any

import pytest

from experiments.config import ConfigError, load_toml, resolve_extends, validate_resolved_config


ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "configs/paper-suite/diagnostics/heldout_gradient/linear_mnist_dense"
TEST = ROOT / "configs/test-suite/heldout_linear_mnist/diagnostic/experiment.toml"
EPOCHS = (1, 2, 5, 9, 10)
ESTIMATORS = ("zero", "lowrank_diagonal", "history_svd_ridge")


def _paper_path(epoch: int, estimator: str, seed: int) -> Path:
    """Return the declared paper consumer path for an epoch, estimator and seed."""

    return PAPER / f"epoch_{epoch:03d}" / estimator / f"seed{seed}" / "experiment.toml"


def _document(path: Path) -> dict[str, Any]:
    """Read an independent resolved held-out configuration."""

    return dict(resolve_extends(path, load_toml(path)))


INVALID_NUMBERS = (True, "invalid", float("nan"), float("inf"), float("-inf"), 10**400, -(10**400))
INVALID_CASES = [
    ("lowrank_diagonal", "selector", "invalid"),
    ("lowrank_diagonal", "selector", True),
    ("lowrank_diagonal", "estimator", "invalid"),
    ("lowrank_diagonal", "estimator", True),
    ("lowrank_diagonal", "estimator", {"name": "zero"}),
    ("lowrank_diagonal", "estimator", ({"name": "zero"},)),
]
for field, invalid in (
        ("snapshot_epoch", 3),
        ("work_gradient_count", 255),
        ("holdout_gradient_count", 255),
        ("active_ratio", 0.2),
        ("rank", 15),
        ("ridge", 1e-5),
        ("history_length", 255),
        ):
    method = "history_svd_ridge" if field == "history_length" else "lowrank_diagonal"
    INVALID_CASES.extend((method, field, value) for value in (invalid, *INVALID_NUMBERS))


@pytest.mark.parametrize("estimator,field,value", INVALID_CASES)
def test_heldout_invalid_values_report_field_and_value(estimator: str, field: str, value: Any) -> None:
    """Invalid held-out fields identify the actual rejected value."""

    path = _paper_path(1, estimator, 0)
    document = _document(path)
    document["diagnostic"]["heldout_gradient"][field] = value
    with pytest.raises(ConfigError) as caught:
        validate_resolved_config(document, source_config=path)
    assert f"diagnostic.heldout_gradient.{field}" in str(caught.value)
    assert repr(value) in str(caught.value)


@pytest.mark.parametrize("value,normalised", [("wrong", "wrong"), (True, True), ([1, 2], (1, 2))])
def test_heldout_non_table_reports_field_and_value(value: Any, normalised: Any) -> None:
    """A non-table held-out value reports its parsed value and field."""

    path = _paper_path(1, "zero", 0)
    document = _document(path)
    document["diagnostic"]["heldout_gradient"] = value
    with pytest.raises(ConfigError) as caught:
        validate_resolved_config(document, source_config=path)
    assert "diagnostic.heldout_gradient" in str(caught.value)
    assert repr(normalised) in str(caught.value)


@pytest.mark.parametrize("estimator,field,value", [
    ("zero", "rank", 16),
    ("zero", "ridge", 1e-6),
    ("zero", "history_length", 256),
    ("lowrank_diagonal", "history_length", 256),
    ("zero", "unexpected", "invalid"),
])
def test_heldout_inapplicable_and_unknown_fields_report_values(estimator: str, field: str, value: Any) -> None:
    """An extra estimator field reports its path and supplied value."""

    path = _paper_path(1, estimator, 0)
    document = _document(path)
    document["diagnostic"]["heldout_gradient"][field] = value
    with pytest.raises(ConfigError) as caught:
        validate_resolved_config(document, source_config=path)
    assert f"diagnostic.heldout_gradient.{field}" in str(caught.value)
    assert repr(value) in str(caught.value)


@pytest.mark.parametrize("estimator,field", [
    ("zero", "selector"),
    ("lowrank_diagonal", "rank"),
    ("lowrank_diagonal", "ridge"),
    ("history_svd_ridge", "history_length"),
])
def test_heldout_missing_fields_remain_errors(estimator: str, field: str) -> None:
    """Omitted required fields remain configuration errors."""

    path = _paper_path(1, estimator, 0)
    document = _document(path)
    del document["diagnostic"]["heldout_gradient"][field]
    with pytest.raises(ConfigError) as caught:
        validate_resolved_config(document, source_config=path)
    assert field in str(caught.value)


@pytest.mark.parametrize("epoch,estimator,seed", [
    (epoch, estimator, seed)
    for epoch in EPOCHS for estimator in ESTIMATORS for seed in range(3)
])
def test_heldout_declared_configs_remain_valid(epoch: int, estimator: str, seed: int) -> None:
    """All paper consumers and the bounded test consumer retain their identities."""

    paths = [_paper_path(epoch, estimator, seed)]
    if (epoch, estimator, seed) == (1, "lowrank_diagonal", 0):
        paths.append(TEST)
    for path in paths:
        config = validate_resolved_config(_document(path), source_config=path)
        assert config.experiment.seed == seed
        assert config.diagnostic.heldout_gradient.snapshot_epoch == epoch
        assert config.diagnostic.heldout_gradient.estimator == estimator
