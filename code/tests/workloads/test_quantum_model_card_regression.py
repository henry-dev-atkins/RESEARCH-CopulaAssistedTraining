"""Regression coverage for quantum protocol and model-card binding."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from cat.common import CATConfigurationError
from experiments.config import load_and_validate_config
from experiments.workloads.quantum import _require_vqc120_config, _require_vqc252_config


VQC120_CONFIG = Path(
    "configs/test-suite/synthetic_binary_vqc120/reference_condition/experiment.toml"
)
VQC252_CONFIG = Path("configs/test-suite/quantum_vqc/reference_condition/experiment.toml")


def test_vqc120_rejects_wrong_input_geometry() -> None:
    config = load_and_validate_config(VQC120_CONFIG)
    mutated = replace(config, model=replace(config.model, input_dim=99))

    with pytest.raises(CATConfigurationError, match="fixed model card"):
        _require_vqc120_config(mutated)


def test_vqc252_rejects_wrong_use_case_name() -> None:
    config = load_and_validate_config(VQC252_CONFIG)
    mutated = replace(
        config,
        use_case=replace(config.use_case, name="quantum_vqc_vine_252"),
    )

    with pytest.raises(CATConfigurationError, match="use_case.name"):
        _require_vqc252_config(mutated)


def test_quantum_model_cards_are_accepted_when_declared() -> None:
    _require_vqc120_config(load_and_validate_config(VQC120_CONFIG))
    _require_vqc252_config(load_and_validate_config(VQC252_CONFIG))
