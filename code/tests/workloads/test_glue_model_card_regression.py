"""Regression coverage for fixed BERT/GLUE model cards."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from cat.common import CATConfigurationError
from experiments import config as config_schema, runner
from experiments.workloads.glue import _require_glue_config


ROUTES = (
    Path("configs/test-suite/bert_glue_full/reference_condition/experiment.toml"),
    Path("configs/test-suite/bert_glue_houlsby_peft/reference_condition/experiment.toml"),
)


@pytest.mark.parametrize("path", ROUTES)
@pytest.mark.parametrize(
    ("field", "value"),
    [("input_dim", 999), ("hidden_dims", [1]), ("activation", "relu"), ("bias", False), ("output_dim", 9)],
)
def test_glue_rejects_model_card_mutation(path: Path, field: str, value: object) -> None:
    config = config_schema.load_and_validate_config(path)
    model = replace(config.model, **{field: tuple(value) if field == "hidden_dims" else value})
    config = replace(config, model=model)

    with pytest.raises(CATConfigurationError, match="model"):
        _require_glue_config(config, expected_protocol=config.use_case.protocol_id)


@pytest.mark.parametrize("path", ROUTES)
def test_glue_declared_model_cards_are_accepted(path: Path) -> None:
    config = config_schema.load_and_validate_config(path)
    _require_glue_config(config, expected_protocol=config.use_case.protocol_id)
