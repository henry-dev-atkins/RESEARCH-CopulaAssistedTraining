"""Regression coverage for the Student-MNIST49 route card."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from cat.common import CATConfigurationError
from experiments.config import load_and_validate_config, load_toml, validate_resolved_config
from experiments.workloads.mnist import _require_student_mnist49_config


ROUTE = Path(
    "configs/paper-suite/student_mnist49/"
    "cat_ar0p1_student_t_copula_random_sparse_architectural_linear_row_gradient_cpp/"
    "seed0/experiment.toml"
)


def test_student_mnist49_rejects_mutated_student_t_nu() -> None:
    document = load_toml(ROUTE)
    document["CAT"]["distribution"]["student_t_copula"]["nu"] = 3
    config = validate_resolved_config(document, source_config=ROUTE)

    with pytest.raises(CATConfigurationError, match="fixed Student-t copula card"):
        _require_student_mnist49_config(config)


def test_student_mnist49_accepts_declared_student_t_card() -> None:
    config = load_and_validate_config(ROUTE)
    _require_student_mnist49_config(config)


def test_student_mnist49_guard_rejects_mutated_teacher_style_model() -> None:
    config = load_and_validate_config(ROUTE)
    assert config.model is not None
    with pytest.raises(CATConfigurationError):
        _require_student_mnist49_config(
            replace(config, model=replace(config.model, output_dim=9))
        )
