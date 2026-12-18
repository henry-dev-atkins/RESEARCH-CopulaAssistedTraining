"""Check the held-out diagnostic's fixed estimator numbers at the parser boundary."""

from pathlib import Path
from typing import Any

import pytest

from experiments.config import ConfigError, load_toml, resolve_extends, validate_resolved_config


ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "configs/paper-suite/diagnostics/heldout_gradient/linear_mnist_dense"
TEST = ROOT / "configs/test-suite/heldout_linear_mnist/diagnostic/experiment.toml"
EPOCHS = (1, 2, 5, 9, 10)
ESTIMATORS = ("zero", "lowrank_diagonal", "history_svd_ridge")
PAPER_CASES = [
    (epoch, estimator, seed)
    for epoch in EPOCHS
    for estimator in ESTIMATORS
    for seed in range(3)
]


def _paper_path(epoch: int, estimator: str, seed: int) -> Path:
    """Return the literal paper diagnostic path for one declared condition."""

    return PAPER / f"epoch_{epoch:03d}" / estimator / f"seed{seed}" / "experiment.toml"


def _document(path: Path) -> dict[str, Any]:
    """Load one real diagnostic document for independent mutation."""

    return dict(resolve_extends(path, load_toml(path)))


@pytest.mark.parametrize("epoch,estimator,seed", PAPER_CASES)
def test_all_paper_diagnostics_preserve_estimator_numbers(epoch: int, estimator: str, seed: int) -> None:
    """Each of the 45 declared conditions parses with its fixed estimator identity."""

    path = _paper_path(epoch, estimator, seed)
    config = validate_resolved_config(_document(path), source_config=path)
    heldout = config.diagnostic.heldout_gradient

    assert config.experiment.seed == seed
    assert heldout.snapshot_epoch == epoch
    assert heldout.estimator == estimator
    assert heldout.rank == (None if estimator == "zero" else 16)
    assert heldout.ridge == (None if estimator == "zero" else 1e-6)
    assert heldout.history_length == (256 if estimator == "history_svd_ridge" else None)


def test_bounded_test_suite_consumer_preserves_estimator_numbers() -> None:
    """A test-suite consumer retains the same LowRank settings as paper consumers."""

    config = validate_resolved_config(_document(TEST), source_config=TEST)
    heldout = config.diagnostic.heldout_gradient
    assert config.experiment.seed == 0
    assert heldout.snapshot_epoch == 1
    assert heldout.estimator == "lowrank_diagonal"
    assert heldout.rank == 16
    assert heldout.ridge == 1e-6
    assert heldout.history_length is None


@pytest.mark.parametrize("estimator", ("lowrank_diagonal", "history_svd_ridge"))
@pytest.mark.parametrize("field,value", [
    ("rank", 15), ("rank", True), ("rank", "16"), ("rank", 16.5),
    ("rank", float("nan")), ("rank", float("inf")),
    ("ridge", 1e-5), ("ridge", True), ("ridge", "1e-6"),
    ("ridge", float("nan")), ("ridge", float("inf")),
])
def test_learned_diagnostics_reject_invalid_numbers(estimator: str, field: str, value: Any) -> None:
    """Both learned methods reject changed or invalid rank and ridge values."""

    path = TEST if estimator == "lowrank_diagonal" else _paper_path(1, estimator, 0)
    document = _document(path)
    document["diagnostic"]["heldout_gradient"][field] = value
    with pytest.raises(ConfigError, match=field):
        validate_resolved_config(document, source_config=path)


@pytest.mark.parametrize("estimator", ("lowrank_diagonal", "history_svd_ridge"))
@pytest.mark.parametrize("value", (10**400, -(10**400)), ids=("positive", "negative"))
def test_heldout_ridge_rejects_unrepresentable_integer(estimator: str, value: int) -> None:
    """Reject oversized ridge integers with the diagnostic field's error."""

    path = TEST if estimator == "lowrank_diagonal" else _paper_path(1, estimator, 0)
    document = _document(path)
    document["diagnostic"]["heldout_gradient"]["ridge"] = value
    with pytest.raises(ConfigError, match=r"diagnostic\.heldout_gradient\.ridge"):
        validate_resolved_config(document, source_config=path)


@pytest.mark.parametrize("value", [255, True, "256", 256.5, float("nan"), float("inf")])
def test_history_rejects_invalid_history_length(value: Any) -> None:
    """History length is the specified integer, without implicit conversion."""

    path = _paper_path(1, "history_svd_ridge", 0)
    document = _document(path)
    document["diagnostic"]["heldout_gradient"]["history_length"] = value
    with pytest.raises(ConfigError, match="history_length"):
        validate_resolved_config(document, source_config=path)


@pytest.mark.parametrize("estimator,field", [
    ("lowrank_diagonal", "rank"), ("lowrank_diagonal", "ridge"),
    ("history_svd_ridge", "rank"), ("history_svd_ridge", "ridge"),
    ("history_svd_ridge", "history_length"),
])
def test_learned_diagnostics_require_estimator_fields(estimator: str, field: str) -> None:
    """Required estimator fields cannot be omitted."""

    path = TEST if estimator == "lowrank_diagonal" else _paper_path(1, estimator, 0)
    document = _document(path)
    document["diagnostic"]["heldout_gradient"].pop(field)
    with pytest.raises(ConfigError, match=field):
        validate_resolved_config(document, source_config=path)


@pytest.mark.parametrize("estimator,field,value", [
    ("zero", "rank", 16), ("zero", "ridge", 1e-6),
    ("zero", "history_length", 256), ("lowrank_diagonal", "history_length", 256),
])
def test_diagnostics_reject_inapplicable_estimator_fields(estimator: str, field: str, value: Any) -> None:
    """Zero and LowRank reject fields belonging to another method."""

    path = _paper_path(1, estimator, 0)
    document = _document(path)
    document["diagnostic"]["heldout_gradient"][field] = value
    with pytest.raises(ConfigError, match=field):
        validate_resolved_config(document, source_config=path)
