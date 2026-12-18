"""Private CAT geometry contracts."""

from __future__ import annotations

import pytest
import torch

from cat.coordinates import _prepare_geometry
from experiments.workloads.cifar10 import CIFAR10ResNet18


def test_attention_geometry_requires_explicit_head_count() -> None:
    """Linear widths do not determine a model's attention head count."""
    model = torch.nn.Module()
    model.attention = torch.nn.Module()
    for name in ("query", "key", "value", "output"):
        setattr(model.attention, name, torch.nn.Linear(64, 64))
    model.cuda()
    with pytest.raises(ValueError, match="head"):
        _prepare_geometry(model, torch.device("cuda:0"), selector_unit="attention_head")


def test_geometry_keeps_large_row_domains_compact() -> None:
    """Setup keeps ranges rather than one Python integer for each coordinate."""
    from cat.index_domain import _CompactIndexDomain as CompactIndexDomain

    model = torch.nn.Linear(1024, 8).cuda()
    geometry = _prepare_geometry(model, torch.device("cuda:0"), selector_unit="linear_row")
    assert isinstance(geometry.trainable_indices, CompactIndexDomain)
    assert isinstance(geometry.candidate_indices, CompactIndexDomain)
    assert all(isinstance(unit.flat_indices, CompactIndexDomain) for unit in geometry.units)


@pytest.mark.cuda
def test_residual_selection_uses_only_declared_identity_skip_blocks() -> None:
    """Residual CAT selection owns identity-skip blocks 0, 1, 3, 5 and 7."""

    model = CIFAR10ResNet18().cuda()
    geometry = _prepare_geometry(
        model,
        torch.device("cuda:0"),
        selector_unit="residual_block",
    )

    assert tuple(unit.unit_id for unit in geometry.units) == (
        "residual_block:stage1:0",
        "residual_block:stage1:1",
        "residual_block:stage2:1",
        "residual_block:stage3:1",
        "residual_block:stage4:1",
    )

def test_geometry_rejects_cpu_configured_device_before_parameter_acceptance() -> None:
    """CAT setup rejects a CPU configured device before managing parameters."""

    model = torch.nn.Linear(2, 1)

    with pytest.raises(ValueError, match="CUDA"):
        _prepare_geometry(model, torch.device("cpu"), selector_unit="flat_parameter")


def test_geometry_preserves_duplicate_parameter_order_and_allocates_once() -> None:
    """Setup records parameters in registration order, including aliases."""

    shared = torch.nn.Parameter(torch.ones(2))
    model = torch.nn.Module()
    model.register_parameter("first", shared)
    model.register_parameter("second", shared)
    model.cuda()

    geometry = _prepare_geometry(model, torch.device("cuda:0"), selector_unit="flat_parameter")

    assert tuple(name for name, _ in geometry.parameters) == ("first",)
    assert geometry.offsets == ((0, 2),)
    assert geometry.total == 2
    assert geometry.active_indices.tolist() == [0, 1]
    assert geometry.exact_values.shape == (2,)
    assert tuple(unit.family for unit in geometry.units) == ("flat_parameter",) * 2


def test_geometry_rejects_partial_shared_storage_overlap() -> None:
    """Distinct overlapping views cannot receive separate coordinate owners."""

    storage = torch.nn.Parameter(torch.ones(4, device="cuda:0"))
    model = torch.nn.Module()
    model.register_parameter("first", torch.nn.Parameter(storage[:3].detach()))
    model.register_parameter("second", torch.nn.Parameter(storage[1:].detach()))

    with pytest.raises(ValueError, match="overlap"):
        _prepare_geometry(model, torch.device("cuda:0"), selector_unit="flat_parameter")


def test_geometry_rejects_empty_and_zero_size_parameters() -> None:
    """Empty and zero-sized parameter shapes cannot define CAT coordinates."""

    for parameter in (
        torch.nn.Parameter(torch.empty(0, device="cuda:0")),
        torch.nn.Parameter(torch.empty((2, 0), device="cuda:0")),
    ):
        model = torch.nn.Module()
        model.register_parameter("parameter", parameter)

        with pytest.raises(ValueError, match="non-empty positive shape"):
            _prepare_geometry(model, torch.device("cuda:0"), selector_unit="flat_parameter")


def test_geometry_rejects_views_outside_storage_bounds() -> None:
    """A parameter whose metadata exceeds its storage cannot own coordinates."""

    parameter = torch.nn.Parameter(torch.ones(4, device="cuda:0"))
    parameter.untyped_storage().resize_(parameter.element_size())
    model = torch.nn.Module()
    model.register_parameter("parameter", parameter)

    with pytest.raises(ValueError, match="storage bounds"):
        _prepare_geometry(model, torch.device("cuda:0"), selector_unit="flat_parameter")


@pytest.mark.parametrize(
    ("parameter", "message"),
    [
        (torch.nn.Parameter(torch.ones(2, dtype=torch.float64, device="cuda:0")), "FP32"),
        (
            torch.nn.Parameter(torch.ones((2, 3), device="cuda:0").transpose(0, 1)),
            "contiguous",
        ),
    ],
)
def test_geometry_rejects_invalid_dtype_and_stride(
    parameter: torch.nn.Parameter,
    message: str,
) -> None:
    """Managed coordinates require contiguous FP32 parameter storage."""

    model = torch.nn.Module()
    model.register_parameter("parameter", parameter)

    with pytest.raises(ValueError, match=message):
        _prepare_geometry(model, torch.device("cuda:0"), selector_unit="flat_parameter")


def test_geometry_rejects_mixed_managed_parameter_dtypes() -> None:
    model = torch.nn.Module()
    model.register_parameter("fp32", torch.nn.Parameter(torch.ones(2, dtype=torch.float32, device="cuda:0")))
    model.register_parameter("fp64", torch.nn.Parameter(torch.ones(2, dtype=torch.float64, device="cuda:0")))

    with pytest.raises(ValueError, match="FP32"):
        _prepare_geometry(model, torch.device("cuda:0"), selector_unit="flat_parameter")


def test_geometry_rejects_exact_aliases_with_inconsistent_gradient_metadata() -> None:
    """Exact aliases must agree on whether their shared storage is trainable."""

    shared = torch.nn.Parameter(torch.ones(2, device="cuda:0"))
    model = torch.nn.Module()
    model.register_parameter("trainable", shared)
    model.register_parameter("frozen_alias", torch.nn.Parameter(shared.detach(), requires_grad=False))

    with pytest.raises(ValueError, match="requires_grad metadata"):
        _prepare_geometry(model, torch.device("cuda:0"), selector_unit="flat_parameter")


def test_geometry_preserves_registration_order_and_cumulative_offsets() -> None:
    """Distinct parameters retain registration order and row-major cumulative offsets."""

    model = torch.nn.Module()
    model.register_parameter("second", torch.nn.Parameter(torch.ones(3, device="cuda:0")))
    model.register_parameter("first", torch.nn.Parameter(torch.ones(2, device="cuda:0")))

    geometry = _prepare_geometry(model, torch.device("cuda:0"), selector_unit="flat_parameter")

    assert tuple(name for name, _ in geometry.parameters) == ("second", "first")
    assert geometry.offsets == ((0, 3), (3, 5))
    assert geometry.total == 5
    assert geometry.units[0].flat_indices == (0,)
    assert geometry.units[-1].flat_indices == (4,)


def test_flat_parameter_units_follow_row_major_scalar_order() -> None:
    model = torch.nn.Module()
    model.register_parameter("matrix", torch.nn.Parameter(torch.ones((2, 3), device="cuda:0")))

    geometry = _prepare_geometry(model, torch.device("cuda:0"), selector_unit="flat_parameter")

    assert tuple(unit.flat_indices for unit in geometry.units) == tuple((index,) for index in range(6))


def test_geometry_excludes_frozen_parameters_from_candidates() -> None:
    """Frozen parameters remain outside the CAT coordinate domain."""

    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1))
    model[0].weight.requires_grad_(False)
    model.cuda()

    geometry = _prepare_geometry(model, torch.device("cuda:0"), selector_unit="linear_row")

    assert len(geometry.trainable_indices) == model[0].bias.numel() + sum(
        parameter.numel() for parameter in model[1].parameters()
    )
    assert geometry.forced_indices == (0, 1)
    assert geometry.candidate_indices == (2, 3, 4)


def test_geometry_builds_linear_rows_with_bias_coordinates() -> None:
    """Each Linear output row owns its weight row and matching bias scalar."""

    model = torch.nn.Linear(3, 2).cuda()
    geometry = _prepare_geometry(model, torch.device("cuda:0"), selector_unit="linear_row")

    assert [unit.family for unit in geometry.units] == ["linear_row", "linear_row"]
    assert geometry.units[0].flat_indices == (0, 1, 2, 6)
    assert geometry.units[1].flat_indices == (3, 4, 5, 7)


def test_geometry_builds_biasless_linear_rows() -> None:
    """A biasless Linear still exposes one unit for each output row."""

    model = torch.nn.Linear(3, 2, bias=False).cuda()
    geometry = _prepare_geometry(model, torch.device("cuda:0"), selector_unit="linear_row")

    assert [unit.flat_indices for unit in geometry.units] == [(0, 1, 2), (3, 4, 5)]


def test_convnet_natural_components_cover_each_trainable_coordinate_once() -> None:
    """Natural vision units use concrete channel and row ownership in flat order."""

    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 2, kernel_size=3),
        torch.nn.ReLU(),
        torch.nn.Conv2d(2, 3, kernel_size=1, bias=False),
        torch.nn.Flatten(),
        torch.nn.Linear(3, 2),
    ).cuda()

    geometry = _prepare_geometry(
        model,
        torch.device("cuda:0"),
        selector_unit="convnet_natural_component",
    )

    assert tuple(unit.family for unit in geometry.units) == (
        "conv_out_channel",
        "conv_out_channel",
        "conv_out_channel",
        "conv_out_channel",
        "conv_out_channel",
        "linear_row",
        "linear_row",
    )
    owned = [coordinate for unit in geometry.units for coordinate in unit.flat_indices]
    assert len(owned) == geometry.total
    assert sorted(owned) == list(range(geometry.total))
    assert len(set(owned)) == geometry.total
    assert geometry.candidate_indices == geometry.trainable_indices


def test_linear_row_units_cover_each_retained_coordinate_once_with_frozen_parameters() -> None:
    """Linear-row ownership covers each retained scalar exactly once after freezing a parameter."""

    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1)).cuda()
    model[0].weight.requires_grad_(False)

    geometry = _prepare_geometry(model, torch.device("cuda:0"), selector_unit="linear_row")
    owned = [coordinate for unit in geometry.units for coordinate in unit.flat_indices]

    assert sorted(owned) == list(geometry.candidate_indices)
    assert len(owned) == len(set(owned)) == len(geometry.candidate_indices)


def test_geometry_keeps_layer_operations_in_one_compact_flat_coordinate_order() -> None:
    """Layer units expose global flat coordinates while exact buffers use compact positions."""

    model = torch.nn.Sequential(
        torch.nn.Linear(2, 2),
        torch.nn.Linear(2, 1),
    ).cuda()

    geometry = _prepare_geometry(model, torch.device("cuda:0"), selector_unit="linear_row")

    assert geometry.offsets == ((0, 4), (4, 6), (6, 8), (8, 9))
    assert geometry.units[0].flat_indices == (0, 1, 4)
    assert geometry.units[1].flat_indices == (2, 3, 5)
    assert geometry.units[2].flat_indices == (6, 7, 8)
    assert geometry.exact_values.shape == (geometry.total,)
    assert geometry.active_indices.shape == (geometry.total,)


def test_geometry_allocates_one_capacity_backed_workspace_for_each_coordinate_role() -> None:
    """Setup sizes persistent selection, dormant and exact-value storage from validated geometry."""

    model = torch.nn.Linear(4, 3).cuda()
    geometry = _prepare_geometry(model, torch.device("cuda:0"), selector_unit="linear_row")

    assert geometry.active_indices.numel() == geometry.total_coordinates
    assert geometry.dormant_indices.numel() == geometry.total_coordinates
    assert geometry.exact_values.numel() == geometry.total_coordinates
    assert geometry.active_count.numel() == 1
    assert geometry.dormant_count.numel() == 1
    assert geometry.active_indices.data_ptr() != geometry.dormant_indices.data_ptr()
    assert geometry.active_indices.data_ptr() != geometry.exact_values.data_ptr()
    assert geometry.dormant_indices.data_ptr() != geometry.exact_values.data_ptr()


@pytest.mark.parametrize("active_count, expected_windows", [(2, 7), (4, 5)])
def test_geometry_builds_only_protocol_d8_widths(
    active_count: int,
    expected_windows: int,
) -> None:
    """D8 windows use the validated protocol width and non-wrapping starts."""

    model = torch.nn.ParameterList([torch.nn.Parameter(torch.ones(8, device="cuda:0"))])
    geometry = _prepare_geometry(
        model,
        torch.device("cuda:0"),
        selector_unit="vine_d8_window",
        active_count=active_count,
    )

    assert len(geometry.units) == expected_windows
    assert geometry.units[0].flat_indices == tuple(range(active_count))
    assert geometry.units[-1].flat_indices == tuple(range(8 - active_count, 8))


@pytest.mark.parametrize("active_count", [None, 0, 1, 3, 5, 0.5])
def test_geometry_rejects_invalid_protocol_d8_width(active_count: object) -> None:
    """D8 geometry rejects absent, ratio and unsupported active widths."""

    model = torch.nn.ParameterList([torch.nn.Parameter(torch.ones(8, device="cuda:0"))])

    with pytest.raises(ValueError, match="active_count"):
        _prepare_geometry(
            model,
            torch.device("cuda:0"),
            selector_unit="vine_d8_window",
            active_count=active_count,
        )


@pytest.mark.cuda
def test_geometry_allocates_persistent_buffers_on_configured_cuda_device() -> None:
    """Managed geometry and its buffers use the configured CUDA device."""

    model = torch.nn.Linear(3, 2).cuda()
    geometry = _prepare_geometry(model, torch.device("cuda:0"), selector_unit="linear_row")

    assert all(parameter.device.type == "cuda" for _, parameter in geometry.parameters)
    assert geometry.active_indices.device.type == "cuda"
    assert geometry.exact_values.device.type == "cuda"
