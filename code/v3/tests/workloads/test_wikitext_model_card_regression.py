"""Regression coverage for WikiText protocol-to-model binding."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from cat.common import CATConfigurationError
from experiments.config import load_and_validate_config
from experiments.workloads import wikitext2


CONFIG = Path("configs/test-suite/transformer_wikitext2/reference_condition/experiment.toml")


def test_transformer_rejects_moe_model_identity() -> None:
    config = load_and_validate_config(CONFIG)
    mutated = replace(config, model=replace(config.model, name="wikitext2_moe"))

    with pytest.raises(CATConfigurationError, match="model card"):
        wikitext2._require_wikitext_config(
            mutated,
            expected_protocol="transformer_wikitext2",
        )


def test_transformer_rejects_non_fp16_precision() -> None:
    config = load_and_validate_config(CONFIG)
    mutated = replace(
        config,
        training=replace(
            config.training,
            precision=replace(config.training.precision, policy="fp32"),
        ),
    )

    with pytest.raises(CATConfigurationError, match="FP16 mixed static"):
        wikitext2._require_wikitext_config(
            mutated,
            expected_protocol="transformer_wikitext2",
        )
