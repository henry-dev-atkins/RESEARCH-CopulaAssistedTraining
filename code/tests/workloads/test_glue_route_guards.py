"""Regression coverage for pinned BERT checkpoint identity."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from cat.common import CATConfigurationError
from experiments.config import load_and_validate_config
from experiments.workloads.glue import _require_glue_config


CONFIG = Path("configs/test-suite/bert_glue_full/reference_condition/experiment.toml")


def test_glue_rejects_unpinned_checkpoint_revision() -> None:
    config = load_and_validate_config(CONFIG)
    invalid_protocol = object.__new__(type(config.protocol))
    object.__setattr__(invalid_protocol, "protocol_id", config.protocol.protocol_id)
    values = dict(config.protocol.values)
    values["checkpoint_revision"] = "wrong-revision"
    object.__setattr__(invalid_protocol, "values", values)
    object.__setattr__(invalid_protocol, "digest", config.protocol.digest)
    mutated = copy.copy(config)
    object.__setattr__(mutated, "protocol", invalid_protocol)

    with pytest.raises(CATConfigurationError, match="checkpoint_revision"):
        _require_glue_config(mutated, expected_protocol="bert_glue_full")


def test_glue_accepts_declared_checkpoint_identity() -> None:
    _require_glue_config(load_and_validate_config(CONFIG), expected_protocol="bert_glue_full")
