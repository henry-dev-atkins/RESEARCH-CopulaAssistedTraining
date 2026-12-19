"""Regression coverage for the complete WikiText model card."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from cat.common import CATConfigurationError
from experiments.config import load_and_validate_config
from experiments.workloads import wikitext2


ROUTE = Path("configs/test-suite/transformer_wikitext2/reference_condition/experiment.toml")


@pytest.mark.parametrize(
    ("field", "value"),
    [("input_dim", 7), ("output_dim", 11), ("activation", "relu"), ("bias", False)],
)
def test_wikitext_rejects_mutated_model_card(field: str, value: object) -> None:
    config = load_and_validate_config(ROUTE)
    assert config.model is not None
    mutated = replace(config, model=replace(config.model, **{field: value}))

    with pytest.raises(CATConfigurationError, match="model card"):
        wikitext2._require_wikitext_config(
            mutated,
            expected_protocol="transformer_wikitext2",
        )


def test_wikitext_accepts_declared_full_model_card() -> None:
    config = load_and_validate_config(ROUTE)
    wikitext2._require_wikitext_config(config, expected_protocol="transformer_wikitext2")
