"""Parser contracts for held-out producer snapshot ownership."""

from pathlib import Path
from typing import Any

import pytest

from experiments.config import ConfigError, load_toml, resolve_extends, validate_resolved_config
from experiments.workloads.mnist import _heldout_snapshot_steps


ROOT = Path(__file__).resolve().parents[2]
TEST_PRODUCER = ROOT / "configs/test-suite/heldout_linear_mnist/producer/experiment.toml"
PAPER_PRODUCERS = tuple(
    ROOT / f"configs/paper-suite/linear_mnist/heldout_producer/seed{seed}/experiment.toml"
    for seed in range(3)
)
CONSUMER = ROOT / "configs/test-suite/heldout_linear_mnist/diagnostic/experiment.toml"
ORDINARY = ROOT / "configs/test-suite/linear_mnist/baseline_torch/experiment.toml"


def _document(path: Path) -> dict[str, Any]:
    """Resolve one literal repository configuration into a mutable document."""

    return dict(resolve_extends(path, load_toml(path)))


@pytest.mark.parametrize("path", [TEST_PRODUCER, *PAPER_PRODUCERS])
@pytest.mark.parametrize("missing", ["both", "role", "epochs", "empty_role"])
def test_producer_requires_explicit_snapshot_contract(path: Path, missing: str) -> None:
    """Each producer must declare the role and its nonempty epoch list."""

    document = _document(path)
    training = document["training"]
    if missing == "both":
        training.pop("snapshot_role")
        training.pop("snapshot_epochs")
    elif missing == "role":
        training.pop("snapshot_role")
    elif missing == "epochs":
        training.pop("snapshot_epochs")
    else:
        training["snapshot_role"] = ""
        training.pop("snapshot_epochs")

    with pytest.raises(ConfigError, match="snapshot"):
        validate_resolved_config(document, source_config=path)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_paper_producer_declares_exact_snapshot_epochs(seed: int) -> None:
    """Each full producer retains the declared same-seed checkpoint inventory."""

    path = PAPER_PRODUCERS[seed]
    config = validate_resolved_config(_document(path), source_config=path)

    assert config.experiment.seed == seed
    assert config.control.kind == "producer"
    assert config.cat is None
    assert config.training.snapshot_role == "heldout_gradient_producer"
    assert config.training.snapshot_epochs == (1, 2, 5, 9, 10)


def test_bounded_producer_schedules_selected_epochs() -> None:
    """A shortened producer binds only its declared epochs to real loader length."""

    document = _document(TEST_PRODUCER)
    document["training"]["epochs"] = 2
    document["training"]["snapshot_epochs"] = [1, 2]
    document["training"]["max_steps"] = 0
    config = validate_resolved_config(document, source_config=TEST_PRODUCER)

    assert config.control.kind == "producer"
    assert config.training.snapshot_epochs == (1, 2)
    assert _heldout_snapshot_steps(config, [None, None, None]) == {3: 1, 6: 2}


def test_nonproducer_control_cannot_claim_snapshot_role() -> None:
    """A baseline control cannot advertise producer-owned snapshot epochs."""

    document = _document(TEST_PRODUCER)
    document["control"]["kind"] = "baseline_torch"

    with pytest.raises(ConfigError, match="snapshot"):
        validate_resolved_config(document, source_config=TEST_PRODUCER)


def test_nonproducer_ordinary_route_does_not_require_snapshots() -> None:
    """A normal linear MNIST baseline remains valid without producer fields."""

    config = validate_resolved_config(_document(ORDINARY), source_config=ORDINARY)

    assert config.control.kind == "baseline_torch"
    assert config.training.snapshot_role == ""
    assert config.training.snapshot_epochs is None


def test_heldout_consumer_remains_a_separate_closed_diagnostic() -> None:
    """The held-out consumer has no ordinary training or control table."""

    config = validate_resolved_config(_document(CONSUMER), source_config=CONSUMER)

    assert config.diagnostic.kind == "heldout_gradient"
    assert config.training is None
    assert config.control is None
