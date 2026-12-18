"""Focused regression tests for F-006 selector validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from cat import SelectorOptions
from experiments.config import ConfigError, load_toml, validate_resolved_config
from experiments.protocols import validate_factual_config


CAT_CONFIG = Path(
    "configs/test-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/experiment.toml"
)
PAPER_HORIZON_CONFIG = Path(
    "configs/paper-suite/synthetic_gradient_toeplitz/zero/seed0/experiment.toml"
)


@pytest.mark.parametrize(
    "unit",
    ("coordinate", "linear_row", "quantum_parameter", "vine_d8_window"),
)
def test_random_selector_rejects_non_flat_parameter_units(unit: str) -> None:
    """The random selector accepts only the flat-parameter coordinate surface."""

    document = dict(load_toml(CAT_CONFIG))
    document["CAT"]["selector"]["name"] = "random"
    document["CAT"]["selector"]["unit"] = unit

    with pytest.raises(ConfigError, match="flat_parameter"):
        validate_resolved_config(
            document,
            source_config=CAT_CONFIG,
        )


def test_random_selector_accepts_flat_parameter_unit() -> None:
    """The random selector accepts the flat-parameter coordinate surface."""

    selector = SelectorOptions(name="random", unit="flat_parameter")

    assert selector.name == "random"
    assert selector.unit == "flat_parameter"


def test_paper_suite_rejects_shortened_fixed_horizon() -> None:
    """Paper routes cannot be silently turned into bounded diagnostic runs."""

    document = dict(load_toml(PAPER_HORIZON_CONFIG))
    document["training"] = dict(document["training"])
    document["training"]["max_steps"] = 1

    with pytest.raises(ConfigError, match="requires training.max_steps=2304"):
        validate_resolved_config(document, source_config=PAPER_HORIZON_CONFIG)


def test_test_suite_retains_bounded_horizon_support() -> None:
    """Explicit test-suite routes may keep their short validation horizon."""

    document = dict(load_toml(CAT_CONFIG))
    document["training"] = dict(document["training"])
    document["training"]["max_steps"] = 1

    validate_resolved_config(document, source_config=CAT_CONFIG)


def test_paper_suite_path_traversal_does_not_enable_bounded_horizon() -> None:
    """A lexical test-suite prefix cannot authorise a paper document."""

    document = dict(load_toml(PAPER_HORIZON_CONFIG))
    document["training"] = dict(document["training"])
    document["training"]["max_steps"] = 1
    traversed = Path(
        "configs/test-suite/../paper-suite/synthetic_gradient_toeplitz/zero/seed0/experiment.toml"
    )

    with pytest.raises(ConfigError, match="requires training.max_steps=2304"):
        validate_resolved_config(document, source_config=traversed)


def test_factual_horizon_bypass_requires_a_boolean() -> None:
    """The factual validator rejects truthy non-Boolean bypass values."""

    document = load_toml(PAPER_HORIZON_CONFIG)

    with pytest.raises(TypeError, match="allow_bounded must be a bool"):
        validate_factual_config(
            "synthetic_gradient_toeplitz",
            data=document["data"],
            model=document["model"],
            training=document["training"],
            optimizer=document["optimizer"],
            allow_bounded="false",  # type: ignore[arg-type]
        )
