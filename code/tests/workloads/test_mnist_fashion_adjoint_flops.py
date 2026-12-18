"""Host checks for MNIST and Fashion image FLOP accounting."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cat.flops import PartialStepFlops, StepFlops
from experiments.config import load_toml, resolve_extends, validate_resolved_config
from experiments.workloads import fashion_mnist, mnist


@pytest.fixture
def _missing_activity_host_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject network, subprocess and native loading during the host provider checks."""
    import socket
    import subprocess

    def denied(*args: object, **kwargs: object) -> None:
        """Fail when a host provider check reaches an unsafe operation."""
        raise AssertionError("host provider check forbids network, subprocess and native loading")

    monkeypatch.setattr(subprocess, "Popen", denied)
    monkeypatch.setattr(subprocess, "run", denied)
    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)
    monkeypatch.setattr(socket, "create_connection", denied)
    monkeypatch.setattr(mnist, "ensure_lowrank_extension_loaded", denied)
    monkeypatch.setattr(mnist, "require_registered_ops", denied)


def _config(name: str):
    """Load the resolved baseline configuration for one image protocol."""
    path = Path(f"configs/test-suite/{name}/baseline_torch/experiment.toml")
    return validate_resolved_config(resolve_extends(path, load_toml(path)), source_config=path)


def _model(name: str):
    """Construct the real CPU model for an image protocol."""
    return {
        "mnist_mlp": mnist.MNISTMLP,
        "fashion_mlp": fashion_mnist.FashionMNISTMLP,
        "mnist_convnet": mnist.MNISTConvNet,
        "fashion_convnet": fashion_mnist.FashionMNISTConvNet,
    }[name]()


def _dense_ledger(name: str, batch: int, gradient: bool):
    """Obtain the real provider ledger for a full-active CPU model."""
    if gradient:
        path = Path(f"configs/paper-suite/{name}/cat_ar0p5_zero_random_gradient_cpp/seed0/experiment.toml")
        config = validate_resolved_config(resolve_extends(path, load_toml(path)), source_config=path)
    else:
        config = _config(name)
    model = _model(name)
    geometry = mnist._build_vision_geometry(model, config)
    runtime = None
    selection = None
    if gradient:
        runtime = SimpleNamespace(
            selector=SimpleNamespace(selection_is_full_active=lambda _step: True),
            estimator=SimpleNamespace(options=SimpleNamespace(name="zero")),
        )
        selection = SimpleNamespace(diagnostics=SimpleNamespace(
            active_count_device=geometry.total_coordinates,
            dormant_count_device=0,
            selected_unit_ids=tuple(unit.unit_id for unit in geometry.units),
        ))
    result = mnist._vision_image_flop_provider(
        config=config, model=model, geometry=geometry, step=0, examples=batch,
        runtime=runtime, selection=selection, estimate=None,
    )
    return model, result


def _expected_gradient(model, batch: int, selected_ids: tuple[str, ...]) -> int:
    """Count image adjoints and the selected parameter gradients independently."""
    rows = {name: sum(unit.startswith(f"{name}:linear_row:") for unit in selected_ids)
            for name in ("fc1", "fc2", "fc3")}
    channels = {name: sum(unit.startswith(f"{name}:conv_out_channel:") for unit in selected_ids)
                for name in ("conv1", "conv2")}
    if isinstance(model, mnist.MNISTMLP):
        parameters = sum(rows[name] * (2 * batch * layer.in_features + batch - 1)
                         for name, layer in (("fc1", model.fc1), ("fc2", model.fc2), ("fc3", model.fc3)))
        adjoints = 2 * batch * 10 * 64 + batch * 64 + 2 * batch * 64 * 128 + batch * 128
    else:
        parameters = (channels["conv1"] * (2 * batch * 28 * 28 * 9 + batch * 28 * 28 - 1)
                      + channels["conv2"] * (2 * batch * 14 * 14 * 16 * 9 + batch * 14 * 14 - 1)
                      + rows["fc1"] * (2 * batch * 1568 + batch - 1)
                      + rows["fc2"] * (2 * batch * 64 + batch - 1))
        adjoints = (2 * batch * 10 * 64 + batch * 64 + 2 * batch * 64 * 1568
                    + 2 * batch * 32 * 14 * 14 * 16 * 9
                    + batch * 32 * 14 * 14 + batch * 16 * 28 * 28)
    return parameters + adjoints + 20 * batch


@pytest.mark.parametrize("name", ["linear_mnist", "fashion_linear", "mnist_mlp", "fashion_mlp",
                                  "mnist_convnet", "fashion_convnet"])
@pytest.mark.parametrize("missing", ["selection", "diagnostics"])
@pytest.mark.parametrize("estimator", ["zero", "lowrank_diagonal"])
def test_image_missing_selection_partial_flops(name: str, missing: str, estimator: str,
                                                _missing_activity_host_guard: None) -> None:
    """Keep independent work without inventing image selector membership."""
    folder = ("cat_ar0p5_zero_random_gradient_cpp" if estimator == "zero" else
              "cat_ar0p1_lre_random_gradient_tensor")
    path = Path(f"configs/paper-suite/{name}/{folder}/seed0/experiment.toml")
    config = validate_resolved_config(resolve_extends(path, load_toml(path)), source_config=path)
    if name in {"linear_mnist", "fashion_linear"}:
        model = mnist.MNISTLinear() if name == "linear_mnist" else fashion_mnist.FashionMNISTLinear()
        geometry = mnist._build_linear_geometry(model, config)
        provider = mnist._linear_image_flop_provider
        loss, query, selected = "cross_entropy_loss", "estimator_query", "selected_linear_gradient"
    else:
        model = _model(name)
        geometry = mnist._build_vision_geometry(model, config)
        provider = mnist._vision_image_flop_provider
        prefix = "vision_mlp" if name.endswith("mlp") else "vision_convnet"
        loss, query, selected = f"{prefix}_loss", f"{prefix}_estimator_query", f"{prefix}_selected_gradient"
    runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda _step: False),
                              estimator=SimpleNamespace(options=SimpleNamespace(name=estimator)))
    selection = None if missing == "selection" else SimpleNamespace(diagnostics=None)
    row = provider(config=config, model=model, geometry=geometry, step=0, examples=1,
                   runtime=runtime, selection=selection, estimate=None)
    assert isinstance(row, PartialStepFlops)
    assert row.operation_flops[loss] > 0
    if estimator == "zero":
        assert row.operation_flops[query] == 0
    assert selected not in row.operation_flops
    assert row.section_flops["exact_values"] is None
    assert any(section == "exact_values" for _, section, _ in row.missing_components)


@pytest.mark.parametrize("missing", ["active", "dormant"])
@pytest.mark.parametrize("full", [False, True])
def test_linear_partial_counts_do_not_become_complete(
        missing: str, full: bool, _missing_activity_host_guard: None,
        ) -> None:
    """A full-active predicate cannot replace either observed count or membership."""
    path = Path("configs/test-suite/linear_mnist/cat_ar0p1_zero_random_gradient_cpp/experiment.toml")
    config = validate_resolved_config(resolve_extends(path, load_toml(path)), source_config=path)
    model = mnist.MNISTLinear()
    geometry = mnist._build_linear_geometry(model, config)
    runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda _step: full),
                              estimator=SimpleNamespace(options=SimpleNamespace(name="zero")))
    selection = SimpleNamespace(diagnostics=SimpleNamespace(
        active_count_device=None if missing == "active" else geometry.total_coordinates,
        dormant_count_device=None if missing == "dormant" else 0,
        selected_unit_ids=None,
    ))
    row = mnist._linear_image_flop_provider(config=config, model=model, geometry=geometry,
                                           step=0, examples=1, runtime=runtime,
                                           selection=selection, estimate=None)
    assert isinstance(row, PartialStepFlops)
    assert any(value is None for value in row.section_flops.values())
    assert row.operation_flops["cross_entropy_loss"] > 0


@pytest.mark.parametrize("name", ["mnist_mlp", "fashion_mlp", "mnist_convnet", "fashion_convnet"])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("route", ["baseline_torch", "baseline_cpp", "cat_cpp", "cat_tensor"])
@pytest.mark.parametrize("full", [False, True])
def test_vision_softmax_recomputation_routes(name: str, batch: int, route: str, full: bool) -> None:
    """Count recomputation on each actual image route for full and selected budgets."""
    if route == "baseline_torch":
        config = _config(name)
    else:
        folder = {"baseline_cpp": "baseline_cpp", "cat_cpp": "cat_ar0p5_zero_random_gradient_cpp",
                  "cat_tensor": "cat_ar0p1_lre_random_gradient_tensor"}[route]
        path = Path(f"configs/paper-suite/{name}/{folder}/seed0/experiment.toml")
        config = validate_resolved_config(resolve_extends(path, load_toml(path)), source_config=path)
    model = _model(name)
    geometry = mnist._build_vision_geometry(model, config)
    all_ids = tuple(unit.unit_id for unit in geometry.units)
    runtime = selection = None
    if route.startswith("cat_"):
        unit = geometry.units[0]
        selected = all_ids if full else (unit.unit_id,)
        diagnostics = SimpleNamespace(
            active_count_device=geometry.total_coordinates if full else unit.coordinate_cost,
            dormant_count_device=0 if full else geometry.total_coordinates - unit.coordinate_cost,
            selected_unit_ids=selected,
            lre_observe_facts={"retained_rank": 0, "projection_count": 1,
                               "rank_truncation_step_count": 0, "diagonal_projection_counts": (0,)},
            lre_query_facts={"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
                             "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
                             "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0})
        selection = SimpleNamespace(diagnostics=diagnostics)
        runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda _step: full),
            estimator=SimpleNamespace(options=SimpleNamespace(name="lowrank_diagonal" if route == "cat_tensor" else "zero"),
                                      settings={"projection_ridge": 1e-6}))
    else:
        selected = all_ids
    ledger = mnist._vision_image_flop_provider(config=config, model=model, geometry=geometry, step=0,
                                                examples=batch, runtime=runtime, selection=selection, estimate=None)
    prefix = "vision_mlp" if isinstance(model, mnist.MNISTMLP) else "vision_convnet"
    assert isinstance(ledger, StepFlops)
    assert ledger.operation_flops[f"{prefix}_selected_gradient"] == (
        _expected_gradient(model, batch, selected) + (0 if route == "baseline_torch" else 39 * batch))
    assert ledger.operation_flops[f"{prefix}_loss"] == 41 * batch
    assert ledger.step_flops == sum(ledger.section_flops.values())


@pytest.mark.parametrize("name", ["mnist_mlp", "fashion_mlp", "mnist_convnet", "fashion_convnet"])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("native", [False, True])
def test_vision_softmax_complete_production_binding(monkeypatch: pytest.MonkeyPatch, name: str,
                                                    batch: int, native: bool) -> None:
    """Check complete counts through the real baseline workload callback."""
    from tests.workloads.test_vision_pinned_baseline import _workload

    config, workload, _ = _workload(monkeypatch, name, native=native)
    geometry = mnist._build_vision_geometry(workload.model, config)
    ids = tuple(unit.unit_id for unit in geometry.units)
    ledger = workload.step_flops(step=0, examples=batch, runtime=None, selection=None, estimate=None)
    prefix = "vision_mlp" if isinstance(workload.model, mnist.MNISTMLP) else "vision_convnet"
    assert isinstance(ledger, StepFlops)
    assert ledger.operation_flops[f"{prefix}_selected_gradient"] == (
        _expected_gradient(workload.model, batch, ids) + (39 * batch if native else 0))
    assert ledger.operation_flops[f"{prefix}_loss"] == 41 * batch
    assert ledger.section_flops["exact_values"] == ledger.operation_flops[f"{prefix}_selected_gradient"]
    assert ledger.step_flops == sum(ledger.section_flops.values())


def test_deferred_vision_provider_preserves_recorded_sparse_activity() -> None:
    """Deferred CAT FLOP accounting must use recorded counts without a runtime object."""
    path = Path("configs/paper-suite/fashion_convnet/cat_ar0p1_lre_max_var_gradient_cpp/seed0/experiment.toml")
    config = validate_resolved_config(resolve_extends(path, load_toml(path)), source_config=path)
    model = _model("fashion_convnet")
    geometry = mnist._build_vision_geometry(model, config)
    selected = (geometry.units[0].unit_id,)
    facts = SimpleNamespace(
        active_count_device=geometry.units[0].coordinate_cost,
        dormant_count_device=geometry.total_coordinates - geometry.units[0].coordinate_cost,
        selected_unit_ids=selected,
        lre_observe_facts={
            "retained_rank": 16,
            "projection_count": 1,
            "rank_truncation_step_count": 0,
            "diagonal_projection_counts": (0,),
        },
        lre_query_facts={
            "rescue_count": 0,
            "eigen_floor_rescue_count": 0,
            "jitter_retry_count": 0,
            "rescue_arithmetic_flops": 0,
            "active_diagonal_clamp_count": 0,
            "conditional_variance_roundoff_clamp_count": 0,
            "psd_jitter_used_last": 0.0,
        },
    )
    sparse = mnist._vision_image_flop_provider(
        config=config, model=model, geometry=geometry, step=32, examples=1,
        runtime=None, selection=SimpleNamespace(diagnostics=facts), estimate=None,
    )
    dense_facts = SimpleNamespace(
        active_count_device=geometry.total_coordinates,
        dormant_count_device=0,
        selected_unit_ids=tuple(unit.unit_id for unit in geometry.units),
        lre_observe_facts=facts.lre_observe_facts,
        lre_query_facts=facts.lre_query_facts,
    )
    dense = mnist._vision_image_flop_provider(
        config=config, model=model, geometry=geometry, step=0, examples=1,
        runtime=None, selection=SimpleNamespace(diagnostics=dense_facts), estimate=None,
    )
    assert isinstance(sparse, StepFlops)
    assert isinstance(dense, StepFlops)
    assert sparse.operation_flops["vision_convnet_selected_gradient"] < (
        dense.operation_flops["vision_convnet_selected_gradient"]
    )


@pytest.mark.parametrize("name", ["mnist_mlp", "fashion_mlp", "mnist_convnet", "fashion_convnet"])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("gradient", [False, True])
def test_vision_loss_logit_adjoint_accounting(name: str, batch: int, gradient: bool) -> None:
    """Count the cross-entropy adjoint once along with all selected gradients."""
    model, result = _dense_ledger(name, batch, gradient)
    if isinstance(model, mnist.MNISTMLP):
        params = sum(2 * batch * layer.in_features * layer.out_features + layer.out_features * (batch - 1)
                     for layer in (model.fc1, model.fc2, model.fc3))
        adjoints = 2 * batch * 10 * 64 + batch * 64 + 2 * batch * 64 * 128 + batch * 128
        prefix = "vision_mlp"
    else:
        params = (16 * (2 * batch * 28 * 28 * 9 + batch * 28 * 28 - 1)
                  + 32 * (2 * batch * 14 * 14 * 16 * 9 + batch * 14 * 14 - 1)
                  + 2 * batch * 1568 * 64 + 64 * (batch - 1)
                  + 2 * batch * 64 * 10 + 10 * (batch - 1))
        adjoints = (2 * batch * 10 * 64 + batch * 64 + 2 * batch * 64 * 1568
                    + 2 * batch * 32 * 14 * 14 * 16 * 9
                    + batch * 32 * 14 * 14 + batch * 16 * 28 * 28)
        prefix = "vision_convnet"
    assert isinstance(result, StepFlops)
    assert result.operation_flops[f"{prefix}_selected_gradient"] == params + adjoints + 2 * batch * 10 + (39 * batch if gradient else 0)
    assert result.operation_flops[f"{prefix}_loss"] == 41 * batch
    assert result.step_flops == sum(result.section_flops.values())


@pytest.mark.parametrize("name", ["mnist_convnet", "fashion_convnet"])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("gradient", [False, True])
def test_convnet_no_image_input_adjoint_accounting(name: str, batch: int, gradient: bool) -> None:
    """The ConvNet exact-values count ends at the first convolution output."""
    model, result = _dense_ledger(name, batch, gradient)
    image = torch.zeros(batch, 1, 28, 28)
    assert image.requires_grad is False
    params = (16 * (2 * batch * 28 * 28 * 9 + batch * 28 * 28 - 1)
              + 32 * (2 * batch * 14 * 14 * 16 * 9 + batch * 14 * 14 - 1)
              + 2 * batch * 1568 * 64 + 64 * (batch - 1)
              + 2 * batch * 64 * 10 + 10 * (batch - 1))
    adjoints = (2 * batch * 10 * 64 + batch * 64 + 2 * batch * 64 * 1568
                + 2 * batch * 32 * 14 * 14 * 16 * 9
                + batch * 32 * 14 * 14 + batch * 16 * 28 * 28)
    assert isinstance(model, mnist.MNISTConvNet)
    assert result.operation_flops["vision_convnet_selected_gradient"] == params + adjoints + 2 * batch * 10 + (39 * batch if gradient else 0)


def _closure_result(name: str, count: int, compute: str = "tensor", batch: int = 1,
                    geometry_object: bool = False, proof: bool | str = False):
    """Exercise the real selected-channel forward and its host FLOP provider."""
    path = Path(f"configs/paper-suite/{name}/cat_ar0p5_lre_random_parameter_{compute}/seed0/experiment.toml")
    config = validate_resolved_config(resolve_extends(path, load_toml(path)), source_config=path)
    model = _model(name)
    geometry = mnist._build_vision_geometry(model, config)
    expected_channels = (1, 7, 29) if count == 3 else tuple(range(count))
    by_id = {unit.unit_id: unit for unit in geometry.units}
    expected_ids = tuple(f"conv2:conv_out_channel:{channel}" for channel in expected_channels)
    units = tuple(by_id[unit_id] for unit_id in expected_ids)
    active = torch.tensor(sorted((*geometry.forced_indices, *(i for unit in units for i in unit.flat_indices))),
                          dtype=torch.int64)
    state = {}
    images = torch.zeros(batch, 1, 28, 28)
    logits = mnist._forward_convnet_with_parameter_closure(
        model, images, state, active, torch.tensor(active.numel()),
        tuple((entry.name, entry.offset_start, entry.offset_end) for entry in geometry.entries))
    assert logits.shape == (batch, 10)
    assert state["parameter_closure_channels"].numel() == count
    assert state["parameter_closure_columns"].numel() == 49 * count
    assert state["parameter_closure_channels"].tolist() == list(expected_channels)
    assert state["parameter_closure_columns"].tolist() == [
        49 * channel + pixel for channel in expected_channels for pixel in range(49)]
    if count == 32:
        assert state["parameter_closure_columns"].numel() == 1568
    else:
        assert count < 32
    runtime = SimpleNamespace(
        selector=SimpleNamespace(selection_is_full_active=lambda _step: count == 32),
        estimator=SimpleNamespace(options=SimpleNamespace(name="lowrank_diagonal"),
                                  settings={"projection_ridge": 1e-6}),
    )
    selection = SimpleNamespace(diagnostics=SimpleNamespace(
        active_count_device=active.numel(), dormant_count_device=geometry.total_coordinates - active.numel(),
        selected_unit_ids=tuple(unit.unit_id for unit in units),
        lre_observe_facts={"retained_rank": 0, "projection_count": 1,
                           "rank_truncation_step_count": 0, "diagonal_projection_counts": (0,)},
        lre_query_facts={"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
                         "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
                         "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0}))
    assert selection.diagnostics.selected_unit_ids == expected_ids
    binding = ({"geometry": geometry} if geometry_object else {
        "geometry": None, "coordinate_count": geometry.total_coordinates,
        "unit_ids": tuple(unit.unit_id for unit in geometry.units),
        "component_families": tuple(unit.family for unit in geometry.units)})
    return mnist._vision_image_flop_provider(
        config=config, model=model, step=0, examples=batch,
        runtime=runtime, selection=selection, estimate=None,
        flop_facts=({"vision_closure_valid": proof != "invalid",
                     "vision_closure_channels": count + int(proof == "mismatched")} if proof else None),
        **binding)


@pytest.mark.parametrize("name", ["mnist_convnet", "fashion_convnet"])
@pytest.mark.parametrize("count", [1, 3, 32])
@pytest.mark.parametrize("compute", ["tensor", "cpp"])
@pytest.mark.parametrize("batch", [1, 2])
def test_parameter_closure_selected_shapes_are_partial(name: str, count: int, compute: str, batch: int) -> None:
    """Selected closure counts forward operations and leaves acquisition partial."""
    result = _closure_result(name, count, compute, batch)
    assert isinstance(result, PartialStepFlops)
    assert "vision_convnet_conv2_forward" not in result.operation_flops
    assert "vision_convnet_fc1_forward" not in result.operation_flops
    assert result.section_flops["forward"] is None
    assert result.section_flops["exact_values"] is None
    assert {item[0] for item in result.missing_components} == {"vision_parameter_closure_forward", "vision_parameter_closure_exact_values"}
    assert result.operation_flops["vision_convnet_conv1_forward"] == batch * (2 * 28 * 28 * 16 * 9 + 28 * 28 * 16)
    assert result.operation_flops["vision_convnet_fc2_forward"] == batch * (2 * 64 * 10 + 10)
    assert result.operation_flops["vision_convnet_loss"] == 41 * batch
    assert result.operation_flops["vision_convnet_logit_backward"] == 20 * batch
    assert result.operation_flops["vision_convnet_softmax_recomputation"] == 39 * batch
    assert result.operation_sections["vision_convnet_softmax_recomputation"] == "exact_values"
    assert result.operation_sections["vision_convnet_conv1_forward"] == "forward"
    assert result.operation_sections["vision_convnet_fc2_forward"] == "forward"
    assert result.operation_sections["vision_convnet_loss"] == "loss"
    assert result.operation_sections["vision_convnet_logit_backward"] == "exact_values"
    for section in ("data_to_device", "select_active", "loss", "prepare_exact_values",
                    "estimate_dormant", "optimizer_state", "apply_update", "observe_active"):
        assert result.section_flops[section] is not None
    assert result.physical_norm_flops == 0
    assert isinstance(_dense_ledger(name, 1, False)[1], StepFlops)


@pytest.mark.parametrize("name", ["mnist_convnet", "fashion_convnet"])
@pytest.mark.parametrize("compute", ["tensor", "cpp"])
@pytest.mark.parametrize("count", [3, 32])
def test_parameter_closure_valid_geometry_object(name: str, compute: str, count: int) -> None:
    """A valid geometry object and the production catalogue yield identical facts."""
    result = _closure_result(name, count, compute, geometry_object=True)
    bound = _closure_result(name, count, compute)
    assert isinstance(result, PartialStepFlops) and isinstance(bound, PartialStepFlops)
    assert "vision_convnet_conv2_forward" not in result.operation_flops
    assert "vision_convnet_fc1_forward" not in result.operation_flops
    assert result.section_flops["forward"] is None
    assert result.section_flops["exact_values"] is None
    assert {item[0] for item in result.missing_components} == {"vision_parameter_closure_forward", "vision_parameter_closure_exact_values"}
    assert result.operation_flops["vision_convnet_loss"] == 41
    assert result.operation_flops["vision_convnet_logit_backward"] == 20
    assert result.operation_flops["vision_convnet_softmax_recomputation"] == 39
    assert result.operation_sections["vision_convnet_softmax_recomputation"] == "exact_values"
    assert result.operation_flops == bound.operation_flops
    assert result.operation_sections == bound.operation_sections
    assert result.section_flops == bound.section_flops
    assert result.missing_components == bound.missing_components
    assert result.physical_norm_flops == bound.physical_norm_flops == 0


@pytest.mark.parametrize("name", ["mnist_convnet", "fashion_convnet"])
@pytest.mark.parametrize("compute", ["tensor", "cpp"])
@pytest.mark.parametrize("batch", [1, 2])
def test_parameter_closure_production_binding(name: str, compute: str, batch: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """The workload captures the exact host catalogue handed to its real callback."""
    from cat.index_domain import compact_domain

    path = Path(f"configs/paper-suite/{name}/cat_ar0p5_lre_random_parameter_{compute}/seed0/experiment.toml")
    config = validate_resolved_config(resolve_extends(path, load_toml(path)), source_config=path)
    model = _model(name)
    geometry = mnist._build_vision_geometry(model, config)
    pairs = tuple(model.named_parameters())
    offsets = tuple((entry.offset_start, entry.offset_end) for entry in geometry.entries)
    ids = tuple(unit.unit_id for unit in geometry.units)
    families = tuple(unit.family for unit in geometry.units)
    runs = tuple(compact_domain(unit.flat_indices).descriptor() for unit in geometry.units)
    forced = compact_domain(geometry.forced_indices).descriptor()
    assert tuple(name for name, _ in pairs) == tuple(entry.name for entry in geometry.entries)
    assert len(ids) == len(set(ids)) == len(families) == 32
    assert set(ids) == {f"conv2:conv_out_channel:{index}" for index in range(32)}
    assert set(families) == {"conv_out_channel"}
    assert offsets[-1][1] == geometry.total_coordinates
    sentinel = object()
    reached = []
    native = []
    original_zeros = torch.zeros
    original_tensor = torch.tensor
    original_to = torch.Tensor.to
    selector_status = original_zeros((), dtype=torch.int32)
    estimator_status = original_zeros((), dtype=torch.int32)
    assert selector_status is not estimator_status

    def zeros(*args, **kwargs):
        """Substitute the single builder status scalar and preserve all other calls."""
        if args == ((),) and kwargs == {"dtype": torch.int32, "device": "cuda"}:
            reached.append("status")
            return original_zeros((), dtype=torch.int32)
        return original_zeros(*args, **kwargs)

    def tensor(*args, **kwargs):
        """Keep setup-only closure metadata on the host for this builder fixture."""
        if kwargs.get("device") == "cuda":
            kwargs = {**kwargs, "device": "cpu"}
        return original_tensor(*args, **kwargs)

    def to_host(value, *args, **kwargs):
        """Substitute the closure metadata upload without changing tensor values."""
        if kwargs.get("device") == "cuda":
            kwargs = {**kwargs, "device": "cpu"}
        return original_to(value, *args, **kwargs)

    def constructor(**kwargs):
        """Pass host catalogue tuples to the workload's actual callback."""
        assert kwargs["model"] is model
        binder = kwargs["bind_coordinate_data"]
        assert callable(binder)
        assert binder(pairs, offsets, ids, families, runs, forced) is None
        reached.append("binding")
        return SimpleNamespace(_selector=SimpleNamespace(fatal_selector_status=selector_status),
                               _estimator=SimpleNamespace(fatal_estimator_status=estimator_status),
                               optimiser=sentinel)

    def provenance(actual_model, owner):
        """Substitute provenance only for the host constructor sentinel."""
        assert actual_model is model and owner is sentinel
        reached.append("provenance")
        return {}

    class Loader(list):
        """Provide the loader identity required by the real workload builder."""
        vision_raw_data_identity = {"fixture": "host"}

    loader = Loader([(torch.zeros(1, 1, 28, 28), torch.zeros(1, dtype=torch.long))])
    monkeypatch.setattr(mnist, "_seed_process", lambda _config: None)
    monkeypatch.setattr(mnist, "_build_model_with_initialisation_stream", lambda *args, **kwargs: model)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "zeros", zeros)
    monkeypatch.setattr(torch, "tensor", tensor)
    monkeypatch.setattr(torch.Tensor, "to", to_host)
    monkeypatch.setattr(torch.ops.CAT, "vision_closure_membership_out", lambda *args: None, raising=False)
    monkeypatch.setattr(mnist, "build_public_cat_step", constructor)
    monkeypatch.setattr(mnist, "_model_applier_provenance", provenance)
    monkeypatch.setattr(mnist, "ensure_lowrank_extension_loaded", lambda *args: native.append("load"))
    monkeypatch.setattr(mnist, "require_registered_ops", lambda ops: native.append(tuple(ops)))
    workload = mnist.build_vision_image_workload(
        config, dataset_name="MNIST" if name == "mnist_convnet" else "FashionMNIST",
        model_factory=type(model), data_builder=lambda _config: (loader, loader), allowed_use_cases={name})
    assert workload.cat_step._selector.fatal_selector_status is selector_status
    assert workload.cat_step._estimator.fatal_estimator_status is estimator_status
    assert reached == ["status", "status", "binding", "provenance"]
    if compute == "cpp":
        assert native == ["load", ("conv2d_selected_output_channel_backward_values", "linear_selected_backward_values")]
    else:
        assert native == []
    bound = workload.step_flops.keywords
    assert bound["geometry"] is None and bound["model"] is model and bound["config"] is config
    assert bound["coordinate_count"] == offsets[-1][1]
    assert bound["unit_ids"] == ids and bound["component_families"] == families
    assert bound["closure_state"]["closure_owners"].numel() == geometry.total_coordinates
    assert bound["closure_state"]["closure_sizes"].tolist() == [unit.coordinate_cost for unit in geometry.units]
    assert bound["closure_state"]["closure_forced"] == len(geometry.forced_indices)
    diagnostics = SimpleNamespace(
        active_count_device=len(geometry.forced_indices) + len(geometry.units[0].flat_indices),
        dormant_count_device=geometry.total_coordinates - len(geometry.forced_indices) - len(geometry.units[0].flat_indices),
        selected_unit_ids=(ids[0],),
        lre_observe_facts={"retained_rank": 0, "projection_count": 1, "rank_truncation_step_count": 0,
                           "diagonal_projection_counts": (0,)},
        lre_query_facts={"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
                         "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
                         "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0})
    runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda _step: False),
                              estimator=SimpleNamespace(options=SimpleNamespace(name="lowrank_diagonal"),
                                                        settings={"projection_ridge": 1e-6}))
    result = workload.step_flops(step=0, examples=batch, runtime=runtime,
                                 selection=SimpleNamespace(diagnostics=diagnostics), estimate=None)
    assert isinstance(result, PartialStepFlops)
    assert "vision_convnet_conv2_forward" not in result.operation_flops
    assert "vision_convnet_fc1_forward" not in result.operation_flops
    assert result.section_flops["forward"] is None and result.section_flops["exact_values"] is None
    assert {item[0] for item in result.missing_components} >= {
        "vision_parameter_closure_forward", "vision_parameter_closure_exact_values"}
    assert result.operation_flops["vision_convnet_loss"] == 41 * batch
    result = workload.step_flops(step=0, examples=batch, runtime=runtime,
                                 selection=SimpleNamespace(diagnostics=diagnostics), estimate=None,
                                 flop_facts={"vision_closure_valid": True, "vision_closure_channels": 1})
    assert result.operation_flops["vision_convnet_conv2_forward"] == batch * (2 * 14 * 14 * 16 * 9 + 14 * 14)
    assert result.operation_flops["vision_convnet_fc1_forward"] == batch * (2 * 49 * 64 + 64)
    assert result.operation_flops["vision_convnet_loss"] == 41 * batch
    assert result.operation_flops["vision_convnet_logit_backward"] == 20 * batch
    assert result.operation_flops["vision_convnet_softmax_recomputation"] == 39 * batch
    assert result.operation_sections["vision_convnet_softmax_recomputation"] == "exact_values"
    assert result.section_flops["exact_values"] is not None


@pytest.mark.parametrize("name", ["mnist_convnet", "fashion_convnet"])
@pytest.mark.parametrize("compute", ["tensor", "cpp"])
@pytest.mark.parametrize("dense,damage", [
    (dense, damage)
    for dense in (False, True)
    for damage in ("missing_ids", "empty_ids", "bad_id", "duplicate_id", "unknown_selected",
                   "duplicate_selected", "missing_families", "bad_family", "short_families")
    if not dense or damage not in {"unknown_selected", "duplicate_selected"}
])
def test_parameter_closure_invalid_production_catalogue(name: str, compute: str, dense: bool, damage: str) -> None:
    """Invalid captured identities keep forward evidence incomplete without failing the step."""
    path = Path(f"configs/paper-suite/{name}/cat_ar0p5_lre_random_parameter_{compute}/seed0/experiment.toml")
    config = validate_resolved_config(resolve_extends(path, load_toml(path)), source_config=path)
    model = _model(name)
    geometry = mnist._build_vision_geometry(model, config)
    ids = tuple(unit.unit_id for unit in geometry.units)
    families = tuple(unit.family for unit in geometry.units)
    selected = (ids[0],)
    kwargs = {"unit_ids": ids, "component_families": families}
    if damage == "missing_ids":
        del kwargs["unit_ids"]
    elif damage == "empty_ids":
        kwargs["unit_ids"] = ()
    elif damage == "bad_id":
        kwargs["unit_ids"] = ("malformed", *ids[1:])
    elif damage == "duplicate_id":
        kwargs["unit_ids"] = (ids[0], ids[0], *ids[2:])
    elif damage == "unknown_selected":
        selected = ("conv2:conv_out_channel:99",)
    elif damage == "duplicate_selected":
        selected = (ids[0], ids[0])
    elif damage == "missing_families":
        del kwargs["component_families"]
    elif damage == "bad_family":
        kwargs["component_families"] = ("malformed", *families[1:])
    else:
        kwargs["component_families"] = families[:-1]
    diagnostics = SimpleNamespace(
        active_count_device=len(geometry.forced_indices) + len(geometry.units[0].flat_indices),
        dormant_count_device=geometry.total_coordinates - len(geometry.forced_indices) - len(geometry.units[0].flat_indices),
        selected_unit_ids=selected,
        lre_observe_facts={"retained_rank": 0, "projection_count": 1, "rank_truncation_step_count": 0,
                           "diagonal_projection_counts": (0,)},
        lre_query_facts={"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
                         "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
                         "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0})
    runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda _step: dense),
                              estimator=SimpleNamespace(options=SimpleNamespace(name="lowrank_diagonal"),
                                                        settings={"projection_ridge": 1e-6}))
    result = mnist._vision_image_flop_provider(
        config=config, model=model, geometry=None, coordinate_count=geometry.total_coordinates,
        step=0, examples=1, runtime=runtime, selection=SimpleNamespace(diagnostics=diagnostics),
        estimate=None, **kwargs)
    assert isinstance(result, PartialStepFlops)
    assert result.section_flops["forward"] is None and result.section_flops["exact_values"] is None
    assert {item[0] for item in result.missing_components} == {
        "vision_parameter_closure_forward", "vision_parameter_closure_exact_values"}
    assert result.operation_flops["vision_convnet_loss"] == 41
    assert result.operation_flops["vision_convnet_logit_backward"] == 20


def test_parameter_closure_deferred_forward_prefix(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real prefix materialiser counts each owned historical selector mask."""
    from functools import partial
    from experiments.metrics.timing import _DeferredStepFlops, _DeviceStepActivity
    from tests.experiments.test_measurement_contracts import _host_retry_recorder

    name = "mnist_convnet"
    path = Path(f"configs/paper-suite/{name}/cat_ar0p5_lre_random_parameter_tensor/seed0/experiment.toml")
    config = validate_resolved_config(resolve_extends(path, load_toml(path)), source_config=path)
    model = _model(name)
    geometry = mnist._build_vision_geometry(model, config)
    ids = tuple(unit.unit_id for unit in geometry.units)
    families = tuple(unit.family for unit in geometry.units)
    recorder = _host_retry_recorder(4)
    recorder.result_dir = tmp_path
    recorder._slot_steps = {step: step for step in range(4)}
    recorder._last_flushed_completed_step = 0
    recorder._step_outcomes = {0: "completed", 1: "completed", 2: "completed", 3: "failed"}
    recorder._pending_completed_work = {step: (0, 0) for step in range(3)}
    recorder._device_step_activity = {}
    recorder._step_activity = {}
    recorder._calculated_flop_rows = []
    recorder._flushed_step_rows = {}
    recorder._training_flops = 0
    recorder._lowrank_flop_error = None
    recorder._completed_examples = recorder._completed_tokens = 0
    recorder.execution_report_reader = None
    recorder._native_dense_report_bound = False
    recorder._selected_unit_mask_snapshots = torch.zeros(4, 32)
    recorder._active_count_snapshots = torch.zeros(4, dtype=torch.int64)
    recorder._dormant_count_snapshots = torch.zeros(4, dtype=torch.int64)
    recorder._lre_observe_facts_by_step = {step: {"retained_rank": 0, "projection_count": 1,
        "rank_truncation_step_count": 0, "diagonal_projection_counts": (0,)} for step in range(4)}
    recorder._lre_query_facts_by_step = {step: {"rescue_count": 0, "eigen_floor_rescue_count": 0,
        "jitter_retry_count": 0, "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
        "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0} for step in range(4)}
    released = []
    recorder._step_recorder = SimpleNamespace(release_slot=lambda slot: released.append(slot))
    monkeypatch.setattr(recorder, "_materialize_deferred_selected_energy_rows", lambda steps: None)
    monkeypatch.setattr(recorder, "_store_flushed_step", lambda step: None)
    runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda step: step == 2),
                              estimator=SimpleNamespace(options=SimpleNamespace(name="lowrank_diagonal"),
                                                        settings={"projection_ridge": 1e-6}))
    provider = partial(mnist._vision_image_flop_provider, config=config, model=model, geometry=None,
                       coordinate_count=geometry.total_coordinates, unit_ids=ids, component_families=families)
    calls = []

    def observed_provider(**kwargs):
        """Record the reconstructed IDs before calling the real provider."""
        calls.append((kwargs["step"], kwargs["selection"].diagnostics.selected_unit_ids))
        return provider(**kwargs)

    recorder._deferred_calculated_step_flops = []
    source = torch.zeros(32)
    for step, count in enumerate((1, 3, 32, 2)):
        source.zero_()
        source[:count] = 1
        recorder._selected_unit_mask_snapshots[step].copy_(source)
        active = len(geometry.forced_indices) + sum(len(unit.flat_indices) for unit in geometry.units[:count])
        recorder._active_count_snapshots[step] = active
        recorder._dormant_count_snapshots[step] = geometry.total_coordinates - active
        recorder._device_step_activity[step] = _DeviceStepActivity(
            active_count_slot=step, dormant_count_slot=step, selected_index_slot=None,
            selected_unit_mask_slot=step, whole_unit_overshoot_slot=None,
            unsupported_count_names=(), unsupported_aggregate_names=(), aggregate_selector_kind="conv_out_channel",
            aggregate_ids_selected=(), aggregate_unit_ids=ids, aggregate_budget_overshoot_reason="none",
            aggregate_minimum_constraint_applied=False, forced_count=len(geometry.forced_indices),
            total_count=geometry.total_coordinates, candidate_count=geometry.total_coordinates-len(geometry.forced_indices),
            requested_active_ratio=None, requested_active_count=None, flat_indices_selected=(), unit_count=32,
            host_selected_unit_count=None, host_whole_unit_overshoot=0, warmup_step=step == 2, full_active=step == 2)
        recorder._deferred_calculated_step_flops.append(_DeferredStepFlops(
            step=step, examples=1, selection=SimpleNamespace(diagnostics=SimpleNamespace()),
            estimate=None, step_flops_provider=observed_provider))
    source.zero_()
    recorder._flush_completed_prefix(3, synchronize=False)
    assert calls == [(0, ids[:1]), (1, ids[:3]), (2, ids)]
    assert released == [0, 1, 2]
    assert [item.step for item in recorder._deferred_calculated_step_flops] == [3]
    assert recorder._slot_steps == {3: 3}
    assert all("vision_convnet_conv2_forward" not in row["operation_flops"] and
               row["section_flops"]["forward"] is None for row in recorder._calculated_flop_rows)
    assert all(row["step_flops"] is None and row["training_flops"] is None
               for row in recorder._calculated_flop_rows)
    assert all(row["operation_flops"]["vision_convnet_softmax_recomputation"] == 39
               and row["operation_sections"]["vision_convnet_softmax_recomputation"] == "exact_values"
               and row["section_flops"]["exact_values"] is None for row in recorder._calculated_flop_rows)
    assert {error["global_step"] for error in recorder._flop_measurement_errors
            if error["code"] == "missing_flop_component"
            and error["field"] == "vision_parameter_closure_exact_values"} == {0, 1, 2}


@pytest.mark.parametrize("proof,source,failed", [
    ("missing", "recorder", "none"), ("invalid", "recorder", "none"),
    ("mismatched", "recorder", "none"),
    *((proof, source, failed) for proof in ("valid", "invalid")
      for source in ("provider", "recorder") for failed in ("query", "observe", "both")),
])
def test_closure_proof_failed_publication_and_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    proof: str, source: str, failed: str) -> None:
    """Keep proved and partial rows through real publication and a failed transaction."""
    import socket
    import subprocess
    import torch.utils.cpp_extension
    from experiments import outputs, runner, training
    from experiments.measurements import UnifiedMeasurements
    from functools import partial
    from cat.flops import LowRankFlopFactError
    from tests.workloads.test_vision_closure_membership import _closure_host_case
    from tests.experiments.test_partial_flop_transaction_publication import _Transaction, _transaction

    def denied(*args, **kwargs):
        """Reject unsafe host-test boundaries."""
        raise AssertionError("unsafe host fixture operation")
    monkeypatch.setattr(torch.cuda, "_lazy_init", denied)
    monkeypatch.setattr(subprocess, "Popen", denied)
    monkeypatch.setattr(subprocess, "run", denied)
    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket, "create_connection", denied)
    monkeypatch.setattr(torch.utils.cpp_extension, "load", denied)
    monkeypatch.setattr(torch.utils.cpp_extension, "load_inline", denied)
    monkeypatch.setattr(torch.ops, "load_library", denied)
    original_empty = torch.empty

    def host_empty(*args, **kwargs):
        """Keep recorder preallocation on CPU in this host-only publication test."""
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", host_empty)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *args, **kwargs: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *args, **kwargs: 0)
    config, model, geometry, runtime, selection = _closure_host_case("mnist_convnet", "tensor", (1, 7, 29))
    original_sections = mnist._cat_estimator_sections
    def sections(**kwargs):
        """Inject errors into the actual provider calculation boundary."""
        part = kwargs.get("only")
        if source == "provider" and (failed == part or failed == "both"):
            raise LowRankFlopFactError(f"{part} sentinel")
        return original_sections(**kwargs)
    monkeypatch.setattr(mnist, "_cat_estimator_sections", sections)
    original_record = UnifiedMeasurements.record_calculated_step_flops
    def record(self, **kwargs):
        """Stage actual image inputs for the real deferred recorder."""
        if kwargs["step"] != 1:
            return original_record(self, **kwargs)
        self._step_activity[1] = {"cat_warmup_step": False, "requested_active_count": None,
            "realised_candidate_coordinate_count": geometry.total_coordinates - len(geometry.forced_indices),
            "realised_selected_candidate_coordinate_count": selection.diagnostics.active_count_device - len(geometry.forced_indices),
            "functional_active_ratio": selection.diagnostics.active_count_device / geometry.total_coordinates,
            "realised_active_coordinate_count": selection.diagnostics.active_count_device,
            "realised_dormant_coordinate_count": geometry.total_coordinates - selection.diagnostics.active_count_device,
            "realised_forced_coordinate_count": len(geometry.forced_indices),
            "aggregate_ids_selected": selection.diagnostics.selected_unit_ids}
        self._lre_observe_fact_steps.add(1)
        self._lre_observe_facts_by_step[1] = selection.diagnostics.lre_observe_facts
        self._lre_query_facts_by_step[1] = selection.diagnostics.lre_query_facts
        self._lre_query_required_by_step = {1: True}
        self._lre_query_errors_by_step = {1: "query sentinel"} if source == "recorder" and failed in ("query", "both") else {}
        self._lre_observe_errors_by_step = {1: "observe sentinel"} if source == "recorder" and failed in ("observe", "both") else {}
        kwargs.update(runtime=runtime, selection=selection,
                      step_flops_provider=partial(mnist._vision_image_flop_provider,
                                                  config=config, model=model, geometry=geometry))
        original_record(self, **kwargs)
        self._lre_observe_fact_steps.discard(1)
        if proof != "missing":
            self._deferred_calculated_step_flops[-1].host_flop_facts.update({
                "vision_closure_valid": proof != "invalid",
                "vision_closure_channels": 4 if proof == "mismatched" else 3})
        self.workload.calls.append((1, selection))
    monkeypatch.setattr(UnifiedMeasurements, "record_calculated_step_flops", record)
    complete_root = tmp_path / "complete"
    _, facts = _transaction(complete_root, "immediate", "complete")
    rows = [json.loads(line) for line in (complete_root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = json.loads((complete_root / "summary.json").read_text(encoding="utf-8"))
    metrics = [json.loads(line) for line in (complete_root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    checkpoints = [row for row in metrics if row["row_type"] == "checkpoint"]
    assert [row["completed_global_step"] for row in checkpoints] == [1, 2, 3]
    index = json.loads((complete_root / "snapshots/index.json").read_text(encoding="utf-8"))
    indexed = index["snapshots"]
    assert [(row["checkpoint_id"], row["path"], row["sha256"]) for row in checkpoints] == [
        (row["checkpoint_id"], row["path"], row["sha256"]) for row in indexed
    ]
    assert summary["final_quality"]["completed_global_step"] == 3
    assert summary["final_quality"]["validation_accuracy"] == 0.5
    assert checkpoints[0]["cumulative_training_flops_at_checkpoint"] is not None
    assert all(row["cumulative_training_flops_at_checkpoint"] is None for row in checkpoints[1:])
    assert rows[1]["operation_flops"]["vision_convnet_loss"] == 41
    assert rows[1]["operation_flops"]["vision_convnet_fc2_forward"] == 1290
    assert rows[1]["physical_norm_flops"] == 0
    assert rows[1]["step_flops"] is None and summary["flops"]["training_flops"] is None
    lowrank_errors = [item for item in summary["checks"]["flops"]["errors"]
                      if item["code"] == "missing_lowrank_flop_facts"]
    expected_errors = []
    for part, section in (("query", "estimate_dormant"), ("observe", "observe_active")):
        if failed in (part, "both"):
            expected_errors.append({"code": "missing_lowrank_flop_facts", "global_step": 1,
                "field": f"section_flops.{section}", "expected": "complete LowRank FLOP facts",
                "observed": None, "message": f"{part} sentinel"})
    assert lowrank_errors == expected_errors
    if proof != "valid":
        assert rows[1]["section_flops"]["forward"] is None
        assert rows[1]["section_flops"]["exact_values"] is None
        assert {item["field"] for item in summary["checks"]["flops"]["errors"]} >= {
            "vision_parameter_closure_forward", "vision_parameter_closure_exact_values"}
    if failed == "both":
        assert {(item["field"], item["message"]) for item in summary["checks"]["flops"]["errors"]
                if item["code"] == "missing_lowrank_flop_facts"} == {
                    ("section_flops.estimate_dormant", "query sentinel"),
                    ("section_flops.observe_active", "observe sentinel")}
    reuse = {"expected_digest": facts["digest"], "expected_execution_identity": facts["identity"],
             "required_artifacts": facts["required"]}
    before_complete = {path.relative_to(complete_root): path.read_bytes()
                       for path in complete_root.rglob("*") if path.is_file()}
    assert outputs.verify_ordinary_reusable_or_block(complete_root, **reuse) == complete_root
    assert before_complete == {path.relative_to(complete_root): path.read_bytes()
                               for path in complete_root.rglob("*") if path.is_file()}

    original_acquire = _Transaction.acquire_exact
    def fail_later(self, selection, loss, *, step):
        """Fail the third submitted transaction after two successful updates."""
        if step == 2:
            raise RuntimeError("failed suffix sentinel")
        return original_acquire(self, selection, loss, step=step)
    monkeypatch.setattr(_Transaction, "acquire_exact", fail_later)
    captured = {}
    original_training = training.run_training
    def capture_training(**kwargs):
        """Retain the real recorder after failed training closes its prefix."""
        captured.update(kwargs)
        return original_training(**kwargs)
    monkeypatch.setattr(training, "run_training", capture_training)
    failed_root = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="failed suffix sentinel") as failure:
        _transaction(failed_root, "immediate", "complete")
    recorder = captured["recorder"]
    assert [row["global_step"] for row in recorder._calculated_flop_rows] == [0, 1]
    assert all(error["global_step"] != 2 for error in recorder._flop_measurement_errors)
    runner._finalize_worker_failure(failed_root, status=captured["terminal_metadata"].status,
        exception=failure.value, completed_global_step=2)
    assert outputs.load_ordinary_status(failed_root).state == "failed"
    snapshots = json.loads((failed_root / "snapshots/index.json").read_text(encoding="utf-8"))["snapshots"]
    assert [item["completed_global_step"] for item in snapshots] == [1, 2]
    failed_steps = [json.loads(line) for line in (failed_root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["global_step"] for row in failed_steps] == [0, 1]
    assert not (failed_root / "metrics.jsonl").exists()
    before = {path.relative_to(failed_root): path.read_bytes() for path in failed_root.rglob("*") if path.is_file()}
    with pytest.raises(outputs.ExistingResultError):
        outputs.verify_ordinary_reusable_or_block(failed_root, **reuse)
    assert before == {path.relative_to(failed_root): path.read_bytes() for path in failed_root.rglob("*") if path.is_file()}


def test_parameter_closure_partial_recorder_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Publish the real provider result through the real host recorder and finaliser."""
    from experiments import outputs
    from tests.experiments.test_partial_flop_transaction_publication import _Transaction, _transaction
    import socket
    import subprocess
    import torch.utils.cpp_extension

    def denied(*args, **kwargs):
        """Reject device, network, process and native build operations."""
        raise AssertionError("unsafe host fixture operation")
    monkeypatch.setattr(torch.cuda, "_lazy_init", denied)
    monkeypatch.setattr(subprocess, "Popen", denied)
    monkeypatch.setattr(subprocess, "run", denied)
    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket, "create_connection", denied)
    monkeypatch.setattr(torch.utils.cpp_extension, "load", denied)
    monkeypatch.setattr(torch.utils.cpp_extension, "load_inline", denied)
    monkeypatch.setattr(torch.ops, "load_library", denied)
    original_empty = torch.empty

    def host_empty(*args, **kwargs):
        """Keep recorder preallocation on CPU in this host-only publication test."""
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", host_empty)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *args, **kwargs: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *args, **kwargs: 0)

    original = _Transaction.step_flops

    def provider(self, *, step, selection, **kwargs):
        """Supply the real vision ledger at the transaction's middle step."""
        if self.kind in {"vision", "vision_complete"} and step == 1:
            self.calls.append((step, selection))
            return _closure_result("mnist_convnet", 1, geometry_object=self.kind == "vision_complete",
                                   proof=self.kind == "vision_complete")
        return original(self, step=step, selection=selection, **kwargs)

    monkeypatch.setattr(_Transaction, "step_flops", provider)
    _, control = _transaction(tmp_path / "c", "immediate", "complete")
    root = tmp_path / "r"
    _, facts = _transaction(root, "immediate", "vision")
    complete_root = tmp_path / "v"
    _, complete_facts = _transaction(complete_root, "immediate", "vision_complete")
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    steps = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    control_steps = [json.loads(line) for line in (tmp_path / "c" / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert control_steps[1]["step_flops"] is not None
    assert steps[1]["step_flops"] is None
    assert "vision_convnet_conv2_forward" not in steps[1]["operation_flops"]
    assert "vision_convnet_fc1_forward" not in steps[1]["operation_flops"]
    assert steps[1]["section_flops"]["forward"] is None
    assert steps[1]["section_flops"]["exact_values"] is None
    assert steps[1]["section_flops"]["loss"] == 41
    assert steps[1]["section_flops"]["apply_update"] == _closure_result("mnist_convnet", 1).section_flops["apply_update"]
    assert steps[1]["physical_norm_flops"] == 0
    assert summary["flops"]["training_flops"] is None
    assert {error["field"] for error in summary["checks"]["flops"]["errors"]} == {
        "vision_parameter_closure_forward", "vision_parameter_closure_exact_values"}
    assert all(error["code"] == "missing_flop_component" for error in summary["checks"]["flops"]["errors"])
    assert summary["checks"]["quality"]["state"] == "ok"
    assert summary["checks"]["wall_time"]["state"] == "ok"
    assert summary["checks"]["gpu_time"]["state"] == "ok"
    assert outputs.load_ordinary_status(root).state == "completed"
    complete_summary = json.loads((complete_root / "summary.json").read_text(encoding="utf-8"))
    complete_steps = [json.loads(line) for line in (complete_root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert complete_steps[1]["step_flops"] == _closure_result("mnist_convnet", 1, geometry_object=True, proof=True).step_flops
    assert complete_summary["flops"]["training_flops"] == sum(row["step_flops"] for row in complete_steps)
    assert complete_summary["checks"]["flops"]["state"] == "ok"
    for result_root, data in ((root, facts), (tmp_path / "c", control), (complete_root, complete_facts)):
        assert outputs.verify_ordinary_reusable_or_block(
            result_root, expected_digest=data["digest"], expected_execution_identity=data["identity"],
            required_artifacts=data["required"]) == result_root
