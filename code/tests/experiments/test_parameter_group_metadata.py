"""Direct checks for workload-owned positional decay metadata."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from types import SimpleNamespace

from cat.common import CATConfigurationError
from experiments.workloads._reference import (
    _baseline_geometry,
    explicit_parameter_group_membership,
    decay_parameter_projection,
    trainable_spans,
)


class _RoleModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(4, 3)
        self.linear = nn.Linear(3, 2)
        self.norm = nn.LayerNorm(2)


class _UnknownOwner(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.parameter = nn.Parameter(torch.ones(2))


class _ConflictingAlias(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        parameter = nn.Parameter(torch.ones(2, 2))
        self.linear = nn.Linear(2, 2, bias=False)
        self.linear.weight = parameter
        self.normaliser = nn.LayerNorm(2, elementwise_affine=False)
        self.normaliser.register_parameter("weight", parameter)


class _TiedAlias(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        first = nn.Linear(2, 2, bias=False)
        second = nn.Linear(2, 2, bias=False)
        second.weight = first.weight
        self.first = first
        self.second = second


def test_module_owned_roles_are_positional() -> None:
    model = _RoleModel()

    assert explicit_parameter_group_membership(model) == (True, True, False, False, False)
    entries, _, _, _ = trainable_spans(
        model,
        "role-test",
        explicit_parameter_group_membership(model),
    )
    assert tuple(entry.parameter_group for entry in entries) == (
        "decay",
        "decay",
        "no_decay",
        "no_decay",
        "no_decay",
    )


def test__baseline_geometry_keeps_explicit_positional_decay_roles() -> None:
    """Baseline maps keep the same setup-owned roles as CAT maps."""

    model = _RoleModel()
    config = SimpleNamespace(
        use_case=SimpleNamespace(name="role-test", protocol_id="role-test-v1")
    )

    parameter_map = _baseline_geometry(model, config, model_name="role-model")

    assert tuple(entry.parameter_group for entry in parameter_map.entries) == (
        "decay",
        "decay",
        "no_decay",
        "no_decay",
        "no_decay",
    )


def test_unknown_trainable_owner_fails() -> None:
    with pytest.raises(CATConfigurationError, match="Unknown trainable parameter owner"):
        explicit_parameter_group_membership(_UnknownOwner())


def test_conflicting_tied_roles_fail() -> None:
    with pytest.raises(CATConfigurationError, match="conflicting decay roles"):
        explicit_parameter_group_membership(_ConflictingAlias())


def test_alias_roles_are_checked_against_the_first_owner() -> None:
    model = _TiedAlias()
    membership = explicit_parameter_group_membership(model)
    entries, _, _, _ = trainable_spans(model, "role-test", membership)

    assert entries[0].aliases == ("second.weight",)


def _projection_map(*groups: str) -> SimpleNamespace:
    return SimpleNamespace(
        entries=tuple(
            SimpleNamespace(
                requires_grad=True,
                cat_managed=True,
                parameter_group=group,
                flat_start=index * 2,
                flat_stop=(index + 1) * 2,
            )
            for index, group in enumerate(groups)
        )
    )


def test_declared_projection_requires_a_proper_nonempty_subset() -> None:
    parameter_map = _projection_map("decay", "no_decay")

    membership, groups = decay_parameter_projection(parameter_map, "declared_parameter_group")

    assert membership == (True, False)
    assert groups == (("0", 1.0), ("1", 0.0))
    with pytest.raises(CATConfigurationError, match="declared_parameter_group is empty"):
        decay_parameter_projection(_projection_map("no_decay", "no_decay"), "declared_parameter_group")
    with pytest.raises(CATConfigurationError, match="Use all_trainable"):
        decay_parameter_projection(_projection_map("decay", "decay"), "declared_parameter_group")


def test_all_trainable_requires_managed_parameters() -> None:
    membership, _ = decay_parameter_projection(_projection_map("no_decay"), "all_trainable")

    assert membership == (True,)
    with pytest.raises(CATConfigurationError, match="at least one managed parameter"):
        decay_parameter_projection(_projection_map(), "all_trainable")


def test_projection_records_ordered_parameter_roles() -> None:
    parameter_map = _projection_map("decay", "no_decay")

    _, groups = decay_parameter_projection(parameter_map, "declared_parameter_group")

    assert groups == (("0", 1.0), ("1", 0.0))


@pytest.mark.parametrize("scope", ("none", "active_only", "exact_plus_estimated_stream", "all_trainable"))
def test_full_exact_scopes_keep_one_stable_complete_parameter_group(scope: str) -> None:
    """Non-declared scopes retain every managed parameter in flat-map order."""

    parameter_map = _projection_map("decay", "no_decay", "no_decay")

    membership, groups = decay_parameter_projection(parameter_map, scope)

    expected_membership = (False, False, False) if scope == "none" else (True, True, True)
    assert membership == expected_membership
    assert groups == tuple((str(index), float(value)) for index, value in enumerate(expected_membership))
