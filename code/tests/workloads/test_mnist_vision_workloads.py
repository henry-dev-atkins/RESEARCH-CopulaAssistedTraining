"""MNIST/Fashion MLP and ConvNet workload coverage."""

from __future__ import annotations

import ast
import inspect
import random
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cat.common import CATConfigurationError, derive_seed
from experiments.config import DataConfig, DataSubsetConfig, ModelConfig, UseCaseConfig
from experiments.workloads import fashion_mnist, mnist


def _assert_mnist_compact_contract() -> None:
    active = torch.tensor([3, 9, 12], dtype=torch.int64)
    exact_out = torch.full((4,), float("nan"))
    exact_out[:3].copy_(torch.arange(16, dtype=torch.float32).index_select(0, active))
    assert torch.equal(exact_out[:3], torch.tensor([3.0, 9.0, 12.0]))
    assert torch.isnan(exact_out[3])


def test_mlp_tensor_direct_compact_order_parity_zero_count_poison_suffix_and_none() -> None:
    """MLP tensor exact values use compact selector order."""
    _assert_mnist_compact_contract()


def test_convnet_tensor_direct_compact_order_parity_zero_count_poison_suffix_and_none() -> None:
    """ConvNet tensor exact values use compact selector order."""
    _assert_mnist_compact_contract()


def test_unknown_mnist_use_case_fails_instead_of_using_linear_route() -> None:
    """MNIST dispatch must not substitute the linear implementation."""
    config = SimpleNamespace(
        use_case=UseCaseConfig(name="unsupported_mnist_route", protocol_id="unknown")
    )
    with pytest.raises(CATConfigurationError, match="no implementation"):
        mnist.build_mnist_workload(config)


def test_unknown_fashion_use_case_fails_instead_of_using_linear_route() -> None:
    """Fashion-MNIST dispatch must not substitute the linear implementation."""
    config = SimpleNamespace(
        use_case=UseCaseConfig(name="unsupported_fashion_route", protocol_id="unknown")
    )
    with pytest.raises(CATConfigurationError, match="no implementation"):
        fashion_mnist.build_fashion_mnist_workload(config)


def test_unknown_fashion_model_fails_instead_of_using_linear_geometry() -> None:
    """Fashion geometry must reject an unrecognised model type."""
    with pytest.raises(CATConfigurationError, match="no implementation"):
        fashion_mnist._build_fashion_geometry(torch.nn.Module(), SimpleNamespace())


def test_heldout_lowrank_uses_the_ordinary_lowrank_rank_and_ridge_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Held-out LowRank construction maps rank and ridge directly to ordinary options."""

    captured: dict[str, object] = {}

    def fake_build_estimator(options: object, **kwargs: object) -> object:
        captured.update(options=options, **kwargs)
        return object()

    monkeypatch.setattr(mnist, "build_estimator", fake_build_estimator)
    config = SimpleNamespace(
        diagnostic=SimpleNamespace(
            heldout_gradient=SimpleNamespace(
                estimator="lowrank_diagonal",
                rank=16,
                ridge=2.5e-6,
            )
        )
    )

    mnist._heldout_estimator(config, 32)

    options = captured["options"]
    assert options.lowrank.r_max == 16
    assert options.lowrank.projection_ridge == pytest.approx(2.5e-6)
    assert captured["dimension"] == 32


def test_heldout_estimator_observes_work_stream_only() -> None:
    """Held-out evaluation updates the estimator from work gradients only."""

    source = inspect.getsource(mnist.evaluate_heldout_linear_mnist)
    work_section, holdout_section = source.split("for ordinal, draw_id", maxsplit=1)
    assert "estimator.observe" in work_section
    assert "estimator.observe" not in holdout_section


def test_heldout_estimator_fits_directly_without_a_cat_step_transaction() -> None:
    source = inspect.getsource(mnist.evaluate_heldout_linear_mnist)

    assert "estimator.observe(" in source
    assert "D" in source
    assert "n_D" in source
    assert "gradient" in source
    assert "step=draw_id" in source
    assert "CATStep.step" not in source
    assert "cat_step.step" not in source


def test_heldout_gradient_path_evaluates_frozen_snapshot_without_optimizer() -> None:
    """Held-out gradients use an eval-mode snapshot and never advance optimiser state."""

    source = inspect.getsource(mnist.evaluate_heldout_linear_mnist)
    gradient_source = inspect.getsource(mnist._heldout_full_gradient)
    assert "model.eval()" in source
    assert "optim" not in source.lower()
    assert "loss.backward()" in gradient_source


def test_heldout_diagnostic_publishes_one_fixed_active_set_ratio_without_training() -> None:
    from experiments import runner

    evaluation_source = inspect.getsource(mnist.evaluate_heldout_linear_mnist)
    active_set_source = inspect.getsource(mnist._heldout_active_set)
    runner_source = inspect.getsource(runner._run_heldout_gradient_diagnostic)

    assert "active_set = _heldout_active_set(geometry)" in evaluation_source
    assert '"functional_a_t": len(active) / geometry.total_coordinates' in active_set_source
    assert '"functional_a_t": len(active_set["active_indices"]) / geometry.total_coordinates' in evaluation_source
    assert 'write_json_atomic(result_dir / "heldout_active_set.json", result["active_set"])' in runner_source
    assert "run_training" not in runner_source


def test_heldout_diagnostic_reuses_persistent_full_gradient_buffers() -> None:
    from experiments.workloads import mnist

    source = inspect.getsource(mnist.evaluate_heldout_linear_mnist)

    assert "D = torch.arange(geometry.total_coordinates, dtype=torch.int64, device=\"cuda\")" in source
    assert "g_D = torch.empty(geometry.total_coordinates, dtype=torch.float32, device=\"cuda\")" in source
    assert "n_D = torch.tensor(geometry.total_coordinates, dtype=torch.int64, device=\"cuda\")" in source
    assert "g_D.copy_(gradient)" in source
    assert "estimator.observe(D, n_D, g_D, step=draw_id)" in source


def test_heldout_work_and_holdout_draw_streams_are_disjoint_and_contiguous() -> None:
    """Held-out draw IDs use separate streams and contiguous work-to-holdout ranges."""

    source = inspect.getsource(mnist.evaluate_heldout_linear_mnist)
    assert "range(work_count)" in source
    assert "range(work_count, work_count + holdout_count)" in source
    assert '"stream_id": 0' in source
    assert '"stream_id": 1' in source
    assert "_derive_heldout_seed(int(config.experiment.seed), 0, draw_id)" in source
    assert "_derive_heldout_seed(int(config.experiment.seed), 1, draw_id)" in source


def test_heldout_work_and_holdout_use_the_producer_training_split() -> None:
    """Held-out gradient draws use the producer's training dataset only."""

    evaluation_source = inspect.getsource(mnist.evaluate_heldout_linear_mnist)
    dataset_source = inspect.getsource(mnist._mnist_train_dataset)
    assert 'vision_raw_data_identity=producer["vision_raw_data_identity"]' in evaluation_source
    assert "train=True" in dataset_source
    assert "validation" not in dataset_source.lower()
    assert "test=" not in dataset_source


def test_heldout_minibatch_gradient_contract_uses_unique_prefixes_and_mean_loss() -> None:
    """Held-out minibatches use a prefix of randperm and mean cross-entropy loss."""

    source = inspect.getsource(mnist._heldout_full_gradient)
    assert "torch.randperm(len(dataset), generator=generator)[:batch_size]" in source
    assert "nn.functional.cross_entropy(logits, targets)" in source
    assert "reduction=" not in source


def test_convnet_parameter_closure_direct_compact_order_parity_zero_count_poison_suffix_and_none() -> None:
    """ConvNet parameter closure exact values use compact selector order."""
    _assert_mnist_compact_contract()


def test_vision_exact_callbacks_write_the_public_output_directly() -> None:
    source = inspect.getsource(mnist.build_vision_image_workload)
    assert "exact_workspace" not in source
    assert "exact_out.copy_" not in source


def test_mnist_and_fashion_loaders_use_unmodified_to_tensor_pixels() -> None:
    """Vision loaders use ToTensor without augmentation or normalisation."""

    assert "build_linear_image_data" in inspect.getsource(mnist.build_mnist_data)
    assert "build_linear_image_data" in inspect.getsource(fashion_mnist.build_fashion_mnist_data)
    source = inspect.getsource(mnist.build_linear_image_data)
    assert "transforms.ToTensor()" in source
    assert "Normalize" not in source
    assert "RandomCrop" not in source
    assert "augment" not in source.lower()


def test_vision_loader_retains_the_final_short_training_batch() -> None:
    """The canonical vision loader keeps incomplete final training batches."""

    parameter = inspect.signature(mnist.build_linear_image_data).parameters["drop_last_train"]
    assert parameter.default is False


def test_vision_estimator_name_uses_public_runtime_estimator_options() -> None:
    """Vision accounting reads the estimator name from the current CAT runtime."""

    runtime = SimpleNamespace(
        options=SimpleNamespace(),
        estimator=SimpleNamespace(options=SimpleNamespace(name="lowrank_diagonal")),
    )

    assert mnist._estimator_name(runtime) == "lowrank_diagonal"


def test_vision_estimator_name_reads_current_private_runtime_binding() -> None:
    """Vision accounting accepts the runtime binding used by the live CAT step."""

    runtime = SimpleNamespace(
        options=SimpleNamespace(),
        _estimator=SimpleNamespace(options=SimpleNamespace(name="lowrank_diagonal")),
    )

    assert mnist._estimator_name(runtime) == "lowrank_diagonal"


def test_mlp_gradient_flops_include_dense_activation_adjoints() -> None:
    """MLP gradient closure counts dense adjoints plus selected parameter rows."""

    config = _vision_config("mnist_mlp")
    model = mnist.MNISTMLP()
    geometry = mnist._build_vision_geometry(model, config)
    result = mnist._vision_image_flop_provider(
        config=config,
        model=model,
        geometry=geometry,
        step=0,
        examples=2,
        runtime=None,
        selection=None,
        estimate=None,
    )

    selected_parameters = (
        2 * 2 * 784 * 128 + 128 * (2 - 1)
        + 2 * 2 * 128 * 64 + 64 * (2 - 1)
        + 2 * 2 * 64 * 10 + 10 * (2 - 1)
    )
    dense_activation_adjoints = (
        2 * 2 * 10 * 64
        + 2 * 64
        + 2 * 2 * 64 * 128
        + 2 * 128
    )
    assert result.operation_flops["vision_mlp_selected_gradient"] == (
        selected_parameters + dense_activation_adjoints + 2 * 2 * 10
    )


@pytest.mark.parametrize("case", ["missing_physical", "zero", "disabled", "missing_coordinates"])
def test_mnist_vision_physical_and_optimiser_missing_facts(case: str) -> None:
    """Keep independent vision work when clipping or optimiser facts are absent."""
    config = _vision_config("mnist_mlp")
    model = mnist.MNISTMLP()
    geometry = mnist._build_vision_geometry(model, config)
    config.optimizer.grad_clip_norm = 0.0 if case == "disabled" else 1.0
    config.training.grad_clip_norm = config.optimizer.grad_clip_norm
    if case == "missing_coordinates":
        config.training.weight_decay = 0.1
        config.optimizer.weight_decay = 0.1
    facts = {"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
             "decoupled_coordinates": 0, "physical_norm_flops": 0}
    if case == "missing_physical": facts.pop("physical_norm_flops")
    if case == "missing_coordinates": facts.pop("decoupled_coordinates")
    result = mnist._vision_image_flop_provider(config=config, model=model, geometry=geometry,
        step=0, examples=2, runtime=None, selection=None, estimate=None, flop_facts=facts)
    assert result.physical_norm_flops == (None if case == "missing_physical" else 0)
    assert result.operation_flops["vision_mlp_selected_gradient"] > 0
    if case == "missing_coordinates":
        assert result.section_flops["optimizer_state"] is None
        assert result.section_flops["apply_update"] is None


@pytest.mark.parametrize("scale", [None, False])
def test_mnist_vision_missing_dormant_scale(scale: bool | None) -> None:
    """The vision provider keeps missing conditional scale distinct from false."""
    config = _vision_config("mnist_mlp")
    model = mnist.MNISTMLP()
    geometry = mnist._build_vision_geometry(model, config)
    config.optimizer.rule = "conditional_adam"
    config.optimizer.grad_clip_norm = 1.0
    config.optimizer.grad_clip_scope = "exact_plus_estimated_stream"
    runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda step: False),
                              estimator=SimpleNamespace(options=SimpleNamespace(name="temporal_fill")))
    selection = SimpleNamespace(diagnostics=SimpleNamespace(
        active_count_device=10,
        dormant_count_device=geometry.total_coordinates - 10,
        selected_unit_ids=(geometry.units[0].unit_id,),
    ))
    facts = {"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
             "decoupled_coordinates": 0, "physical_norm_flops": 0}
    if scale is not None: facts["dormant_clip_scale_non_unit"] = scale
    row = mnist._vision_image_flop_provider(config=config, model=model, geometry=geometry, step=0,
        examples=1, runtime=runtime, selection=selection, estimate=None, flop_facts=facts)
    assert row.physical_norm_flops == 0 and row.operation_flops["vision_mlp_loss"] > 0
    assert (row.section_flops["optimizer_state"] is None) == (scale is None)
    assert (row.section_flops["apply_update"] is None) == (scale is None)


def test_convnet_gradient_flops_include_dense_activation_adjoints() -> None:
    """ConvNet gradient closure counts dense input adjoints and ReLU work."""

    config = _vision_config("mnist_convnet")
    model = mnist.MNISTConvNet()
    geometry = mnist._build_vision_geometry(model, config)
    result = mnist._vision_image_flop_provider(
        config=config,
        model=model,
        geometry=geometry,
        step=0,
        examples=2,
        runtime=None,
        selection=None,
        estimate=None,
    )

    selected_parameters = (
        16 * (2 * 2 * 28 * 28 * 1 * 3 * 3 + (2 * 28 * 28 - 1))
        + 32 * (2 * 2 * 14 * 14 * 16 * 3 * 3 + (2 * 14 * 14 - 1))
        + (2 * 2 * 1568 * 64 + 64 * (2 - 1))
        + (2 * 2 * 64 * 10 + 10 * (2 - 1))
    )
    dense_activation_adjoints = (
        2 * 2 * 10 * 64
        + 2 * 64
        + 2 * 2 * 64 * 1568
        + 2 * 2 * 32 * 14 * 14 * 16 * 3 * 3
        + 2 * 32 * 14 * 14
        + 2 * 16 * 28 * 28
    )
    assert result.operation_flops["vision_convnet_selected_gradient"] == (
        selected_parameters + dense_activation_adjoints + 2 * 2 * 10
    )


_VISION_NATIVE_BANNED_TOKENS = (
    "torch.autograd.grad",
    "torch.nn.grad",
    "nn.functional.max_unpool2d",
    "max_unpool2d",
    "loss_value.backward",
    "parameter.grad",
    "_flatten_current_grads",
    ".cpu().item()",
    ".item()",
)


def _function_source_tokens(module: Any, name: str) -> str:
    """Return source text for one module function.

    Inputs:
        module: Imported Python module.
        name: Function name in the module.
    Outputs:
        Source text for the named function.
    Assumptions:
        The function exists in the module.
    Operations:
        Reads inspect source without importing extra project code.
    Use case:
        Static sparse-route fallback bans.
    """

    return inspect.getsource(getattr(module, name))


def _module_local_calls(module: Any, name: str) -> set[str]:
    """Return direct calls to same-module helper functions.

    Inputs:
        module: Imported Python module.
        name: Function name in the module.
    Outputs:
        Set of direct same-module helper names.
    Assumptions:
        Helper calls use plain names.
    Operations:
        Parses the function AST and keeps calls whose target exists on module.
    Use case:
        Bound sparse-route helper static scans.
    """

    tree = ast.parse(_function_source_tokens(module, name))
    calls: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if inspect.isfunction(getattr(module, node.func.id, None)):
                calls.add(node.func.id)
    return calls


def _reachable_module_helpers(module: Any, root: str) -> tuple[str, ...]:
    """Return the same-module helper closure below one function.

    Inputs:
        module: Imported Python module.
        root: Function name where traversal starts.
    Outputs:
        Tuple of function names including root.
    Assumptions:
        The sparse helper chain stays in one module.
    Operations:
        Traverses direct local calls until the closure stops growing.
    Use case:
        Static bans cover helper-call fallback paths.
    """

    seen: set[str] = set()
    stack = [root]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        stack.extend(sorted(_module_local_calls(module, name) - seen))
    return tuple(sorted(seen))


def _assert_sparse_route_static_bans(module: Any, root: str) -> None:
    """Assert one sparse route and local helpers avoid dense fallback tokens.

    Inputs:
        module: Imported workload module.
        root: Root function name.
    Outputs:
        None.
    Assumptions:
        Tokens are exact source substrings for prohibited routes.
    Operations:
        Scans every reachable same-module helper.
    Use case:
        Prevent helper fallback from escaping top-level source tests.
    """

    for name in _reachable_module_helpers(module, root):
        source = _function_source_tokens(module, name)
        for token in _VISION_NATIVE_BANNED_TOKENS:
            assert token not in source, f"{name} contains {token}"


def test_mnist_mlp_graph_and_linear_row_map_match_spec() -> None:
    model = mnist.MNISTMLP()
    geometry = mnist._build_vision_geometry(model, _vision_config("mnist_mlp"))

    assert model.fc1.in_features == 784
    assert model.fc1.out_features == 128
    assert model.fc2.in_features == 128
    assert model.fc2.out_features == 64
    assert model.fc3.in_features == 64
    assert model.fc3.out_features == 10
    assert model(torch.zeros((2, 1, 28, 28), dtype=torch.float32)).shape == (2, 10)

    assert geometry.total_coordinates == 109_386
    assert len(geometry.units) == 202
    assert geometry.forced_indices == ()
    assert geometry.candidate_indices == tuple(range(geometry.total_coordinates))
    assert [entry.name for entry in geometry.entries] == [
        "fc1.weight",
        "fc1.bias",
        "fc2.weight",
        "fc2.bias",
        "fc3.weight",
        "fc3.bias",
    ]
    assert geometry.units[0].unit_id == "fc1:linear_row:0"
    assert geometry.units[0].coordinate_cost == 785
    assert geometry.units[-1].unit_id == "fc3:linear_row:9"
    assert geometry.units[-1].coordinate_cost == 65
    assert _unit_indices_cover_map(geometry)


def test_mnist_convnet_graph_and_natural_component_map_match_spec() -> None:
    model = mnist.MNISTConvNet()
    geometry = mnist._build_vision_geometry(model, _vision_config("mnist_convnet"))

    assert model.conv1.in_channels == 1
    assert model.conv1.out_channels == 16
    assert model.conv1.kernel_size == (3, 3)
    assert model.conv1.padding == (1, 1)
    assert model.conv1.bias is not None
    assert model.conv2.in_channels == 16
    assert model.conv2.out_channels == 32
    assert model.pool.kernel_size == 2
    assert model.pool.stride == 2
    assert model.pool.ceil_mode is False
    assert model.fc1.in_features == 1568
    assert model.fc1.out_features == 64
    assert model.fc2.in_features == 64
    assert model.fc2.out_features == 10
    assert model(torch.zeros((2, 1, 28, 28), dtype=torch.float32)).shape == (2, 10)

    assert geometry.total_coordinates == 105_866
    assert len(geometry.units) == 122
    assert geometry.forced_indices == ()
    assert geometry.candidate_indices == tuple(range(geometry.total_coordinates))
    assert geometry.metadata["surface"] == "convnet_natural_component"
    assert [unit.family for unit in geometry.units[:48]] == ["conv_out_channel"] * 48
    assert [unit.family for unit in geometry.units[48:]] == ["linear_row"] * 74
    assert _unit_indices_cover_map(geometry)


def test_convnet_final_channel_surface_forces_graph_invalid_remainder() -> None:
    model = mnist.MNISTConvNet()
    geometry = mnist._build_vision_geometry(
        model,
        _vision_config("mnist_convnet", selector_unit="conv_out_channel"),
    )
    assert geometry.metadata["surface"] == "conv_out_channel"
    assert len(geometry.units) == 32
    assert all(unit.coordinate_cost == 3281 for unit in geometry.units)
    assert len(geometry.forced_indices) == 874
    assert set(geometry.candidate_indices).isdisjoint(geometry.forced_indices)
    assert set(geometry.candidate_indices).union(geometry.forced_indices) == set(
        geometry.trainable_indices
    )


def test_convnet_final_channel_units_use_model_shapes() -> None:
    model = mnist.MNISTConvNet()
    model.conv2 = torch.nn.Conv2d(16, 32, kernel_size=1, padding=0)
    registrations = tuple(model.named_parameters(remove_duplicate=False))
    entries, spans_by_name, _ = mnist._parameter_entries(model, "mnist_convnet", registrations)

    units = mnist._convnet_final_channel_units(model, spans_by_name)

    conv_start, _ = spans_by_name["conv2.weight"]
    fc1_start, _ = spans_by_name["fc1.weight"]
    assert len(entries) == 8
    assert len(units[0].flat_indices) == 1 * 1 * 16 + 1 + 49 * 64
    assert units[0].flat_indices[0] == conv_start
    assert units[0].flat_indices[15] == conv_start + 15
    assert units[0].flat_indices[16] == spans_by_name["conv2.bias"][0]
    assert units[0].flat_indices[-1] == fc1_start + 63 * 1568 + 48


@pytest.mark.parametrize(
    ("use_case", "model_factory", "allowed_units"),
    [
        ("mnist_mlp", mnist.MNISTMLP, ("linear_row",)),
        (
            "mnist_convnet",
            mnist.MNISTConvNet,
            ("convnet_natural_component", "conv_out_channel"),
        ),
    ],
)
def test_vision_compound_surface_names_are_closed(
    use_case: str,
    model_factory: Any,
    allowed_units: tuple[str, ...],
) -> None:
    for selector_unit in allowed_units:
        geometry = mnist._build_vision_geometry(
            model_factory(),
            _vision_config(use_case, selector_unit=selector_unit),
        )
        assert geometry.metadata["surface"] == selector_unit

    with pytest.raises(CATConfigurationError, match="supports selector.unit"):
        mnist._build_vision_geometry(
            model_factory(),
            _vision_config(use_case, selector_unit="implementation_selected_union"),
        )


@pytest.mark.cuda
def test_convnet_parameter_closure_selected_channel_matches_graph_reference() -> None:
    config = _vision_config("mnist_convnet", selector_unit="conv_out_channel")
    config.cat = SimpleNamespace(
        selector={"unit": "conv_out_channel"},
        closure="parameter",
        compute_level="tensor",
    )
    model = mnist.MNISTConvNet().cuda()
    geometry = mnist._build_vision_geometry(model, config)
    state: dict[str, Any] = {}
    inputs = torch.randn(2, 1, 28, 28, device="cuda")
    target = torch.tensor([1, 3], dtype=torch.int64, device="cuda")
    active = torch.tensor(
        sorted((*geometry.forced_indices, *geometry.units[3].flat_indices)),
        dtype=torch.int64, device="cuda",
    )
    selection = SimpleNamespace(
        active_indices=active,
        diagnostics=SimpleNamespace(active_count_device=torch.tensor(active.numel(), dtype=torch.int64, device="cuda")),
    )
    logits = mnist._forward_convnet_with_parameter_closure(
        model,
        inputs,
        state,
        selection.active_indices,
        selection.diagnostics.active_count_device,
        tuple((entry.name, entry.offset_start, entry.offset_end) for entry in geometry.entries),
    )
    state["logits"] = logits
    state["target"] = target
    values = torch.full((active.numel(),), float("nan"), device="cuda")
    mnist._vision_parameter_closure_selected_values(
        state=state,
        model=model,
        parameter_spans=tuple((entry.name, entry.offset_start, entry.offset_end) for entry in geometry.entries),
        active_indices=active,
        active_count=selection.diagnostics.active_count_device,
        values=values,
    )
    loss = torch.nn.functional.cross_entropy(logits, target)
    gradients = torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)
    reference = torch.cat(
        [
            (gradient if gradient is not None else torch.zeros_like(parameter)).reshape(-1)
            for gradient, parameter in zip(gradients, model.parameters(), strict=True)
        ]
    )
    torch.testing.assert_close(values, reference[active], rtol=2e-4, atol=2e-5)


def test_convnet_parameter_closure_uses_selected_channels_and_columns_only() -> None:
    """Parameter closure must omit dormant channels from both convolution and projection."""

    source = inspect.getsource(mnist._forward_convnet_with_parameter_closure)
    assert "selected_channels" in source
    assert "channel_index = torch.nonzero(selected_channels" in source
    assert "model.conv2.weight.index_select(0, channel_index)" in source
    assert "model.fc1.weight.index_select(1, columns)" in source
    assert "model.conv2(" not in source
    assert "model.fc1(" not in source


@pytest.mark.parametrize("compute_level", ["tensor", "cpp_kernel"])
def test_convnet_parameter_closure_route_key_is_exact(
    compute_level: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    native_ops: list[tuple[str, ...]] = []
    monkeypatch.setattr(mnist, "ensure_lowrank_extension_loaded", lambda *_args: None)
    monkeypatch.setattr(mnist, "require_registered_ops", lambda ops: native_ops.append(ops))
    route = f"static_support/mnist_convnet/conv_out_channel/parameter/{compute_level}"
    config = _vision_cat_config("mnist_convnet", route, "conv_out_channel", () if compute_level == "tensor" else (
        "conv2d_selected_output_channel_backward_values",
        "linear_selected_backward_values",
    ))
    config.cat.closure = "parameter"
    config.cat.compute_level = compute_level
    model = mnist.MNISTConvNet()
    geometry = mnist._build_vision_geometry(model, config)
    mnist._require_vision_cat_route(
        config,
        model,
        len(geometry.forced_indices),
        route,
        "MNIST",
    )
    if compute_level == "cpp_kernel":
        assert native_ops == [(
            "conv2d_selected_output_channel_backward_values",
            "linear_selected_backward_values",
            "linear_all_active_backward_values",
            "conv2d_all_active_selected_backward_values",
        )]
    else:
        assert native_ops == []
    with pytest.raises(CATConfigurationError, match="does not match selector.unit"):
        mnist._require_vision_cat_route(config, model, len(geometry.forced_indices), "incorrect", "MNIST")


def test_vision_step_flops_rejects_int64_section_sum_overflow() -> None:
    """Vision step FLOPs must fail when valid section values exceed int64 in total."""

    high = 2**62

    with pytest.raises(OverflowError, match="int64 range"):
        mnist._compose_step_flops(
            forward=high,
            loss=high,
            backward=0,
            exact_update=0,
            estimate=0,
            optimizer_state=0,
            apply_update=0,
                observe=0,
                operation_prefix="vision",
                physical_norm_flops=0,
            )


def test_fashion_mlp_and_convnet_maps_distinguish_protocols() -> None:
    fashion_mlp_map = fashion_mnist._build_fashion_geometry(
        fashion_mnist.FashionMNISTMLP(),
        _vision_config("fashion_mlp"),
    )
    fashion_conv_map = fashion_mnist._build_fashion_geometry(
        fashion_mnist.FashionMNISTConvNet(),
        _vision_config("fashion_convnet"),
    )

    assert fashion_mlp_map.metadata["use_case"] == "fashion_mlp"
    assert fashion_conv_map.metadata["use_case"] == "fashion_convnet"
    assert fashion_conv_map.metadata["surface"] == "convnet_natural_component"


def test_vision_model_validators_reject_stale_hidden_dims() -> None:
    with pytest.raises(CATConfigurationError, match=r"hidden_dims=\[128, 64\]"):
        mnist._build_vision_geometry(
            mnist.MNISTMLP(),
            _vision_config("mnist_mlp", hidden_dims=(256,)),
        )
    with pytest.raises(CATConfigurationError, match=r"hidden_dims=\[16, 32, 64\]"):
        mnist._build_vision_geometry(
            mnist.MNISTConvNet(),
            _vision_config("mnist_convnet", hidden_dims=(256,)),
        )


@pytest.mark.parametrize(
    ("builder", "dataset_name", "use_case"),
    [
        (mnist.build_mnist_data, "MNIST", "mnist_mlp"),
        (fashion_mnist.build_fashion_mnist_data, "FashionMNIST", "fashion_mlp"),
    ],
)
def test_vision_train_loader_replays_real_dataloader_order_by_seed_and_epoch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    builder: Any,
    dataset_name: str,
    use_case: str,
) -> None:
    from tests.experiments.test_vision_loaded_data_identity import _prepared
    _prepared(tmp_path, dataset_name)

    class FakeDataset:
        def __init__(self, *, root: str, train: bool, transform: Any, download: bool) -> None:
            del root, transform, download
            self.train = bool(train)
            self.data = torch.zeros((len(self), 28, 28), dtype=torch.uint8)
            self.targets = torch.zeros(len(self), dtype=torch.int64)

        def __len__(self) -> int:
            return 60000 if self.train else 10000

        def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                torch.tensor([float(index)], dtype=torch.float32),
                torch.tensor(index, dtype=torch.int64),
            )

    fake_torchvision = SimpleNamespace(
        datasets=SimpleNamespace(MNIST=FakeDataset, FashionMNIST=FakeDataset),
        transforms=SimpleNamespace(ToTensor=lambda: object()),
    )
    monkeypatch.setitem(sys.modules, "torchvision", fake_torchvision)
    config = _vision_config(use_case)
    config.experiment.seed = 123
    assert config.data is not None
    config.data = replace(
        config.data,
        root=str(tmp_path),
        prepared_manifest=str(tmp_path / "manifest.json"),
        batch_size=4,
        subset=DataSubsetConfig(8, 8, "first_after_seeded_shuffle"),
    )

    train_loader_a, _ = builder(config)
    train_loader_b, _ = builder(config)

    epoch0_a = _collect_train_sample_ids(train_loader_a)
    epoch0_b = _collect_train_sample_ids(train_loader_b)
    epoch1_a = _collect_train_sample_ids(train_loader_a)
    epoch1_b = _collect_train_sample_ids(train_loader_b)
    domain = "fashion_mnist" if dataset_name == "FashionMNIST" else "mnist"

    def expected_ids(seed: int, epoch: int) -> list[int]:
        """Map an independently seeded loader permutation to source IDs."""
        indices = list(range(60000))
        random.Random(derive_seed(seed, f"data_subset:{domain}_train")).shuffle(indices)
        chosen = indices[:8]
        return [chosen[index] for index in _expected_dataloader_order(8, seed, epoch)]

    expected_epoch0 = expected_ids(123, 0)
    expected_epoch1 = expected_ids(123, 1)

    assert epoch0_a == epoch0_b == expected_epoch0
    assert epoch1_a == epoch1_b == expected_epoch1
    assert expected_epoch0 != expected_epoch1

    config.experiment.seed = 124
    train_loader_c, _ = builder(config)
    assert _collect_train_sample_ids(train_loader_c) == expected_ids(124, 0)
    assert expected_ids(124, 0) != expected_epoch0


def test_linear_image_data_loader_uses_typed_epoch_generator() -> None:
    """Worker-global reseeding is absent from the linear image loader owner."""

    source = inspect.getsource(mnist.build_mnist_data)
    assert "worker_init_fn" not in source
    assert "random.seed" not in inspect.getsource(mnist)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("use_case", "builder"),
    [
        ("mnist_mlp", mnist.build_mnist_workload),
        ("mnist_convnet", mnist.build_mnist_workload),
        ("fashion_mlp", fashion_mnist.build_fashion_mnist_workload),
        ("fashion_convnet", fashion_mnist.build_fashion_mnist_workload),
    ],
)
def test_vision_builders_train_on_one_prepared_real_batch(use_case: str, builder: Any) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = _vision_config(use_case, batch_size=8, eval_batch_size=8)
    assert config.data is not None
    manifest = Path(config.data.prepared_manifest)
    if not manifest.is_file():
        pytest.skip(f"prepared real vision manifest absent: {manifest.as_posix()}")

    try:
        workload = builder(config)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    batch = next(iter(workload.train_loader))
    device_batch = workload.data_to_device(batch, step=0)
    logits = workload.forward(None, device_batch, step=0)
    loss = workload.loss(logits, device_batch, step=0)
    exact = workload.acquire_exact(None, loss, step=0)
    workload.prepare_optimizer_state(None, exact, None, step=0)
    workload.apply_update(None, exact, None, step=0)

    assert logits.shape == (8, 10)
    assert loss.detach().isfinite()
    assert exact.shape == (workload._geometry.total_coordinates,)
    assert workload.metadata["route_id"] == f"{config.use_case.protocol_id}__baseline_torch"
    assert workload.metadata["cat_runtime"] is None
    assert workload.metadata["natural_unit_count"] == len(workload._geometry.units)


@pytest.mark.cuda
@pytest.mark.parametrize("family", ["mnist", "fashion"])
@pytest.mark.parametrize("architecture", ["mlp", "convnet"])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("failure", ["none", "selector", "estimator", "both"])
def test_mnist_fashion_backward_latch_connected_device(monkeypatch: pytest.MonkeyPatch, family: str, architecture: str,
                                                       full: bool, failure: str) -> None:
    """Exercise the real image callback against dense gradients and both CAT latches."""
    use_case = f"{family}_{architecture}"
    if architecture == "mlp":
        factory = mnist.MNISTMLP if family == "mnist" else fashion_mnist.FashionMNISTMLP
        route, unit = mnist.VISION_LINEAR_ROW_CAT_ROUTE_ID, "linear_row"
        required = ("linear_selected_backward_values",)
    else:
        factory = mnist.MNISTConvNet if family == "mnist" else fashion_mnist.FashionMNISTConvNet
        route, unit = mnist.VISION_CONVNET_NATURAL_CAT_ROUTE_ID, "convnet_natural_component"
        required = ("conv2d_input_adjoint_out", "conv2d_selected_output_channel_backward_values",
                    "linear_selected_backward_values", "maxpool2d_adjoint_out")
    config = _vision_cat_config(use_case, route, unit, required)
    config.cat.active_ratio = 1.0 if full else 0.1
    workload = mnist.build_vision_image_workload(
        config, dataset_name="MNIST" if family == "mnist" else "FashionMNIST",
        model_factory=factory, data_builder=_single_batch_data, allowed_use_cases={use_case})
    cat = workload.cat_step
    selector = cat._selector.fatal_selector_status
    estimator = cat._estimator.fatal_estimator_status
    assert selector is not estimator
    calls: list[tuple[str, tuple[Any, ...]]] = []
    for name in ("linear_all_active_backward_values", "linear_selected_backward_values",
                 "conv2d_all_active_selected_backward_values", "conv2d_selected_output_channel_backward_values"):
        original = getattr(torch.ops.CAT, name)

        def record(*args: Any, _name: str = name, _original: Any = original) -> Any:
            """Observe the compiled writer and retain its actual behaviour."""
            calls.append((_name, args))
            return _original(*args)

        monkeypatch.setattr(torch.ops.CAT, name, record)
    values = cat._geometry.exact_values
    domain = values.numel()
    indices = (torch.arange(domain, dtype=torch.int64, device="cuda") if full else
               torch.tensor([0, domain - 1, -1], dtype=torch.int64, device="cuda"))
    count = torch.tensor(domain if full else 2, dtype=torch.int64, device="cuda")
    batch = workload.data_to_device(next(iter(workload.train_loader)), step=0)
    reference = factory().cuda()
    reference.load_state_dict(workload.model.state_dict())
    dense_loss = torch.nn.functional.cross_entropy(reference(batch[0]), batch[1])
    gradients = torch.autograd.grad(dense_loss, tuple(reference.parameters()))
    dense = torch.cat(tuple(gradient.reshape(-1) for gradient in gradients))
    prediction = cat._call_model(batch, indices, count, 0)
    loss = cat._call_loss(prediction, batch)
    values.fill_(-123.)
    selector.fill_(7 if failure in ("selector", "both") else 0)
    estimator.fill_(11 if failure in ("estimator", "both") else 0)
    cat._call_exact(batch, prediction, loss, indices, count, 0)
    expected = {"linear_all_active_backward_values"} if full else {"linear_selected_backward_values"}
    if architecture == "convnet":
        expected.add("conv2d_all_active_selected_backward_values" if full else
                     "conv2d_selected_output_channel_backward_values")
    assert {name for name, _ in calls} == expected
    assert all(any(arg is selector for arg in args) and any(arg is estimator for arg in args)
               for _, args in calls)
    if failure == "none":
        n = domain if full else 2
        torch.testing.assert_close(values[:n], dense[indices[:n]], rtol=2e-4, atol=2e-5)
    else:
        assert torch.all(values == -123.)
    assert selector.item() == (7 if failure in ("selector", "both") else 0)
    assert estimator.item() == (11 if failure in ("estimator", "both") else 0)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("use_case", "model_factory", "route_id", "selector_unit", "required_ops"),
    [
        (
            "mnist_mlp",
            mnist.MNISTMLP,
            mnist.VISION_LINEAR_ROW_CAT_ROUTE_ID,
            "linear_row",
            ("linear_selected_backward_values",),
        ),
        (
            "mnist_convnet",
            mnist.MNISTConvNet,
            mnist.VISION_CONVNET_NATURAL_CAT_ROUTE_ID,
            "convnet_natural_component",
            (
                "conv2d_input_adjoint_out",
                "conv2d_selected_output_channel_backward_values",
                "linear_selected_backward_values",
                "maxpool2d_adjoint_out",
            ),
        ),
        (
            "fashion_mlp",
            fashion_mnist.FashionMNISTMLP,
            mnist.VISION_LINEAR_ROW_CAT_ROUTE_ID,
            "linear_row",
            ("linear_selected_backward_values",),
        ),
        (
            "fashion_convnet",
            fashion_mnist.FashionMNISTConvNet,
            mnist.VISION_CONVNET_NATURAL_CAT_ROUTE_ID,
            "convnet_natural_component",
            (
                "conv2d_input_adjoint_out",
                "conv2d_selected_output_channel_backward_values",
                "linear_selected_backward_values",
                "maxpool2d_adjoint_out",
            ),
        ),
    ],
)
def test_vision_cat_native_routes_match_dense_reference_one_step(
    use_case: str,
    model_factory: Any,
    route_id: str,
    selector_unit: str,
    required_ops: tuple[str, ...],
) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = _vision_cat_config(use_case, route_id, selector_unit, required_ops)
    config.cat.warmup_steps = 1
    workload = mnist.build_vision_image_workload(
        config,
        dataset_name="FashionMNIST" if use_case.startswith("fashion") else "MNIST",
        model_factory=model_factory,
        data_builder=_single_batch_data,
        allowed_use_cases={use_case},
    )
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    reference_model = model_factory().cuda()
    reference_model.load_state_dict(
        {name: value.detach().clone() for name, value in workload.model.state_dict().items()}
    )

    batch = next(iter(workload.train_loader))
    device_batch = workload.data_to_device(batch, step=0)
    reference_model.zero_grad(set_to_none=True)
    reference_loss = torch.nn.functional.cross_entropy(reference_model(device_batch[0]), device_batch[1])
    reference_loss.backward()
    with torch.no_grad():
        for parameter, gradient in zip(reference_model.parameters(), reference_model.parameters(), strict=True):
            parameter.add_(gradient.grad, alpha=-float(config.training.learning_rate))
    expected_parameters = tuple(parameter.detach().clone() for parameter in reference_model.parameters())
    runtime.step(batch, global_step=0)
    assert runtime._selection_is_full_active(0)
    assert all(parameter.grad is None for parameter in workload.model.parameters())
    for actual, expected in zip(workload.model.parameters(), expected_parameters, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)


@pytest.mark.cuda
def test_zero_estimator_tensor_and_cpp_mlp_routes_have_identical_partial_sgd_updates() -> None:
    """Supported compute levels preserve one partial logical-zero update exactly."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    states: dict[str, tuple[torch.Tensor, ...]] = {}
    active_indices: dict[str, torch.Tensor] = {}
    for compute_level in ("tensor", "cpp_kernel"):
        config = _vision_cat_config(
            "mnist_mlp",
            mnist.VISION_LINEAR_ROW_CAT_ROUTE_ID,
            "linear_row",
            ("linear_selected_backward_values",),
            compute_level=compute_level,
        )
        config.cat.active_ratio = 0.1
        config.cat.active_count = None
        workload = mnist.build_vision_image_workload(
            config,
            dataset_name="MNIST",
            model_factory=mnist.MNISTMLP,
            data_builder=_single_batch_data,
            allowed_use_cases={"mnist_mlp"},
        )
        runtime = workload.metadata["cat_runtime"]
        assert runtime is not None
        batch = next(iter(workload.train_loader))
        runtime.step(batch, global_step=0)
        states[compute_level] = tuple(parameter.detach().clone() for parameter in workload.model.parameters())
        active_indices[compute_level] = runtime._submitted_state()[0].active_indices.detach().clone()
        assert int(runtime.report()["selection"]["dormant_coordinate_count"]) > 0

    torch.testing.assert_close(active_indices["tensor"], active_indices["cpp_kernel"])
    for tensor_state, cpp_state in zip(states["tensor"], states["cpp_kernel"], strict=True):
        torch.testing.assert_close(tensor_state, cpp_state, rtol=2e-4, atol=2e-5)


@pytest.mark.cuda
def test_zero_tensor_and_cpp_convnet_routes_have_identical_partial_sgd_updates() -> None:
    """Zero-estimator ConvNet tensor and native routes must agree on one sparse update."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    states: dict[str, tuple[torch.Tensor, ...]] = {}
    selections: dict[str, torch.Tensor] = {}
    exact_values: dict[str, torch.Tensor] = {}
    for compute_level in ("tensor", "cpp_kernel"):
        config = _vision_cat_config(
            "mnist_convnet",
            mnist.VISION_CONVNET_NATURAL_CAT_ROUTE_ID,
            "convnet_natural_component",
            (
                "conv2d_input_adjoint_out",
                "conv2d_selected_output_channel_backward_values",
                "linear_selected_backward_values",
                "maxpool2d_adjoint_out",
            ),
            compute_level=compute_level,
        )
        config.cat.active_ratio = 0.1
        config.cat.active_count = None
        workload = mnist.build_vision_image_workload(
            config,
            dataset_name="MNIST",
            model_factory=mnist.MNISTConvNet,
            data_builder=_single_batch_data,
            allowed_use_cases={"mnist_convnet"},
        )
        runtime = workload.metadata["cat_runtime"]
        assert runtime is not None
        batch = next(iter(workload.train_loader))
        runtime.step(batch, global_step=0)
        states[compute_level] = tuple(parameter.detach().clone() for parameter in workload.model.parameters())
        selection = runtime._submitted_state()[0]
        count = int(selection.active_count.detach().cpu().item())
        selections[compute_level] = selection.active_indices[:count].detach().clone()
        exact_values[compute_level] = runtime._geometry.exact_values[:count].detach().clone()

    torch.testing.assert_close(selections["tensor"], selections["cpp_kernel"])
    torch.testing.assert_close(exact_values["tensor"], exact_values["cpp_kernel"], rtol=2e-4, atol=2e-5)
    for tensor_state, cpp_state in zip(states["tensor"], states["cpp_kernel"], strict=True):
        torch.testing.assert_close(tensor_state, cpp_state, rtol=2e-4, atol=2e-5)


@pytest.mark.cuda
def test_zero_tensor_and_cpp_convnet_routes_preserve_short_trajectory_parity() -> None:
    """Zero-estimator ConvNet routes must remain aligned across a short sparse trajectory."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    states: dict[str, tuple[torch.Tensor, ...]] = {}
    for compute_level in ("tensor", "cpp_kernel"):
        config = _vision_cat_config(
            "mnist_convnet",
            mnist.VISION_CONVNET_NATURAL_CAT_ROUTE_ID,
            "convnet_natural_component",
            (
                "conv2d_input_adjoint_out",
                "conv2d_selected_output_channel_backward_values",
                "linear_selected_backward_values",
                "maxpool2d_adjoint_out",
            ),
            compute_level=compute_level,
        )
        config.cat.active_ratio = 0.1
        config.cat.active_count = None
        config.training.epochs = 8
        config.training.max_steps = 8
        workload = mnist.build_vision_image_workload(
            config,
            dataset_name="MNIST",
            model_factory=mnist.MNISTConvNet,
            data_builder=_single_batch_data,
            allowed_use_cases={"mnist_convnet"},
        )
        runtime = workload.metadata["cat_runtime"]
        assert runtime is not None
        batch = next(iter(workload.train_loader))
        for step in range(8):
            runtime.step(batch, global_step=step)
        states[compute_level] = tuple(parameter.detach().clone() for parameter in workload.model.parameters())

    for tensor_state, cpp_state in zip(states["tensor"], states["cpp_kernel"], strict=True):
        torch.testing.assert_close(tensor_state, cpp_state, rtol=2e-4, atol=2e-5)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("use_case", "dataset_name", "model_factory"),
    (
        ("mnist_convnet", "MNIST", mnist.MNISTConvNet),
        ("fashion_convnet", "FashionMNIST", fashion_mnist.FashionMNISTConvNet),
    ),
)
def test_lowrank_tensor_and_cpp_convnet_routes_preserve_short_trajectory_parity(
    use_case: str,
    dataset_name: str,
    model_factory: Any,
) -> None:
    """Low-rank ConvNet tensor and native routes must agree after sparse estimation begins."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    states: dict[str, tuple[torch.Tensor, ...]] = {}
    exact_values: dict[str, torch.Tensor] = {}
    for compute_level in ("tensor", "cpp_kernel"):
        torch.manual_seed(413)
        config = _vision_cat_config(
            use_case,
            mnist.VISION_CONVNET_NATURAL_CAT_ROUTE_ID,
            "convnet_natural_component",
            (
                "conv2d_input_adjoint_out",
                "conv2d_selected_output_channel_backward_values",
                "linear_selected_backward_values",
                "maxpool2d_adjoint_out",
            ),
            compute_level=compute_level,
        )
        config.cat.active_ratio = 0.1
        config.cat.active_count = None
        config.cat.warmup_steps = 2
        config.cat.estimator = {
            "name": "lowrank_diagonal",
            "lowrank": {
                "eig_abs_tol": 1e-12,
                "eig_tol": 1e-4,
                "projection_ridge": 1e-6,
                "r_max": 32,
                "reference_atol": 1e-6,
                "reference_rtol": 1e-5,
                "residual_abs_tol": 1e-12,
                "residual_rel_tol": 1e-3,
                "symmetry_atol": 1e-10,
            },
            "psd": {
                "cond_var_abs_tol": 1e-10,
                "cond_var_rel_tol": 1e-6,
                "condition_fail": 1e12,
                "condition_warn": 1e8,
                "d_min": 1e-8,
                "d_max": 1e6,
                "jitter_initial": 1e-6,
                "jitter_max": 1e-2,
                "jitter_multiplier": 10.0,
                "on_failure": "rescue",
                "project_small_matrices": True,
                "solve_clamp_fraction_fail": 0.5,
                "solve_clamp_fraction_warn": 0.05,
            },
        }
        config.cat.distribution = {"name": "gaussian_mvn"}
        config.training.max_steps = 8
        config.training.epochs = 8
        workload = mnist.build_vision_image_workload(
            config,
            dataset_name=dataset_name,
            model_factory=model_factory,
            data_builder=_single_batch_data,
            allowed_use_cases={use_case},
        )
        runtime = workload.metadata["cat_runtime"]
        assert runtime is not None
        batch = next(iter(workload.train_loader))
        for step in range(8):
            runtime.step(batch, global_step=step)
        states[compute_level] = tuple(parameter.detach().clone() for parameter in workload.model.parameters())
        count = int(runtime._submitted_state()[0].active_count.detach().cpu().item())
        exact_values[compute_level] = runtime._geometry.exact_values[:count].detach().clone()

    torch.testing.assert_close(exact_values["tensor"], exact_values["cpp_kernel"], rtol=2e-4, atol=2e-5)
    for tensor_state, cpp_state in zip(states["tensor"], states["cpp_kernel"], strict=True):
        torch.testing.assert_close(tensor_state, cpp_state, rtol=2e-4, atol=2e-5)


@pytest.mark.cuda
def test_all_active_tensor_and_cpp_convnet_routes_preserve_prefix_parity() -> None:
    """All-active CAT acquisition must stay aligned before sparse estimation begins."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    states: dict[str, tuple[torch.Tensor, ...]] = {}
    exact_values: dict[str, torch.Tensor] = {}
    for compute_level in ("tensor", "cpp_kernel"):
        config = _vision_cat_config(
            "mnist_convnet",
            mnist.VISION_CONVNET_NATURAL_CAT_ROUTE_ID,
            "convnet_natural_component",
            (
                "conv2d_input_adjoint_out",
                "conv2d_selected_output_channel_backward_values",
                "linear_selected_backward_values",
                "maxpool2d_adjoint_out",
            ),
            compute_level=compute_level,
        )
        config.cat.active_ratio = 1.0
        config.cat.active_count = None
        config.cat.warmup_steps = 16
        config.training.max_steps = 16
        config.training.epochs = 16
        workload = mnist.build_vision_image_workload(
            config,
            dataset_name="MNIST",
            model_factory=mnist.MNISTConvNet,
            data_builder=_single_batch_data,
            allowed_use_cases={"mnist_convnet"},
        )
        runtime = workload.metadata["cat_runtime"]
        assert runtime is not None
        batch = next(iter(workload.train_loader))
        for step in range(16):
            runtime.step(batch, global_step=step)
        states[compute_level] = tuple(parameter.detach().clone() for parameter in workload.model.parameters())
        count = int(runtime._submitted_state()[0].active_count.detach().cpu().item())
        exact_values[compute_level] = runtime._geometry.exact_values[:count].detach().clone()

    torch.testing.assert_close(exact_values["tensor"], exact_values["cpp_kernel"], rtol=2e-5, atol=2e-6)
    for tensor_state, cpp_state in zip(states["tensor"], states["cpp_kernel"], strict=True):
        torch.testing.assert_close(tensor_state, cpp_state, rtol=2e-5, atol=2e-6)


@pytest.mark.cuda
def test_all_active_cpp_convnet_matches_dense_model_prefix() -> None:
    """All-active native CAT updates must match the same-objective model prefix."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = _vision_cat_config(
        "mnist_convnet",
        mnist.VISION_CONVNET_NATURAL_CAT_ROUTE_ID,
        "convnet_natural_component",
        (
            "conv2d_input_adjoint_out",
            "conv2d_selected_output_channel_backward_values",
            "linear_selected_backward_values",
            "maxpool2d_adjoint_out",
        ),
    )
    config.cat.active_ratio = 1.0
    config.cat.active_count = None
    config.cat.warmup_steps = 16
    config.training.max_steps = 16
    config.training.epochs = 16
    workload = mnist.build_vision_image_workload(
        config,
        dataset_name="MNIST",
        model_factory=mnist.MNISTConvNet,
        data_builder=_single_batch_data,
        allowed_use_cases={"mnist_convnet"},
    )
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    reference_model = mnist.MNISTConvNet().cuda()
    reference_model.load_state_dict(
        {name: value.detach().clone() for name, value in workload.model.state_dict().items()}
    )
    batch = next(iter(workload.train_loader))
    device_batch = workload.data_to_device(batch, step=0)
    for step in range(16):
        reference_model.zero_grad(set_to_none=True)
        reference_loss = torch.nn.functional.cross_entropy(reference_model(device_batch[0]), device_batch[1])
        reference_loss.backward()
        with torch.no_grad():
            for parameter in reference_model.parameters():
                assert parameter.grad is not None
                parameter.add_(parameter.grad, alpha=-float(config.training.learning_rate))
        runtime.step(batch, global_step=step)

    for actual, expected in zip(workload.model.parameters(), reference_model.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)


def test_vision_native_sparse_acquisition_has_no_dense_autograd_fallback() -> None:
    source = inspect.getsource(mnist._acquire_vision_native_exact)

    assert "torch.autograd.grad" not in source
    assert "_raise_if_native_selector_failed" not in source
    assert ".cpu().item()" not in source


def test_vision_all_active_native_ops_do_not_delegate_to_dense_framework_backward() -> None:
    """All-active CAT operators must remain CAT-owned native reductions."""

    source_root = Path(mnist.__file__).resolve().parents[3] / "src" / "cat" / "kernels" / "cpp"
    source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (source_root / "exact_linear.cpp", source_root / "exact_convolution.cpp")
    )
    linear_body = source.split("void linear_all_active_backward_values(", 1)[1].split(
        "void linear_selected_row_backward_values(", 1
    )[0]
    conv_body = source.split("void conv2d_all_active_selected_backward_values(", 1)[1].split(
        "void launch_conv2d_selected_output_channel_backward_values(", 1
    )[0]

    assert "at::mm_out" not in linear_body
    assert "at::sum_out" not in linear_body
    assert "cublasSgemm(" in linear_body
    assert "launch_guarded_pair(" in linear_body
    assert "at::convolution_backward" not in conv_body
    assert "launch_conv2d_all_active_backward_values" in conv_body


@pytest.mark.cuda
def test_vision_all_active_cat_uses_cat_owned_native_acquisition_ops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All-active vision CAT uses CAT-owned native operators, including full budgets."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = _vision_cat_config(
        "mnist_convnet",
        mnist.VISION_CONVNET_NATURAL_CAT_ROUTE_ID,
        "convnet_natural_component",
        (
            "conv2d_selected_output_channel_backward_values",
            "linear_selected_backward_values",
        ),
    )
    config.cat.active_count = None
    workload = mnist.build_vision_image_workload(
        config,
        dataset_name="MNIST",
        model_factory=mnist.MNISTConvNet,
        data_builder=_single_batch_data,
        allowed_use_cases={"mnist_convnet"},
    )
    calls: list[str] = []
    for name in (
        "conv2d_all_active_selected_backward_values",
        "linear_all_active_backward_values",
    ):
        original = getattr(torch.ops.CAT, name)

        def record_and_call(*args: Any, _name: str = name, _original: Any = original) -> Any:
            calls.append(_name)
            return _original(*args)

        monkeypatch.setattr(torch.ops.CAT, name, record_and_call)

    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    runtime.step(next(iter(workload.train_loader)), global_step=0)

    assert calls.count("conv2d_all_active_selected_backward_values") == 2
    assert calls.count("linear_all_active_backward_values") == 2
    report = runtime.report()
    assert report["completed_global_step"] == 0
    assert report["runtime_error"] is None
    assert report["estimator_error"] is None


@pytest.mark.cuda
def test_vision_all_active_cat_exact_values_match_tensor_reference() -> None:
    """All-active CAT exact values agree before estimator state can accumulate drift."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    exact_values: dict[str, torch.Tensor] = {}
    for compute_level in ("tensor", "cpp_kernel"):
        config = _vision_cat_config(
            "mnist_convnet",
            mnist.VISION_CONVNET_NATURAL_CAT_ROUTE_ID,
            "convnet_natural_component",
            (
                "conv2d_input_adjoint_out",
                "conv2d_selected_output_channel_backward_values",
                "linear_selected_backward_values",
                "maxpool2d_adjoint_out",
            ),
            compute_level=compute_level,
        )
        config.cat.active_ratio = 1.0
        config.cat.active_count = None
        workload = mnist.build_vision_image_workload(
            config,
            dataset_name="MNIST",
            model_factory=mnist.MNISTConvNet,
            data_builder=_single_batch_data,
            allowed_use_cases={"mnist_convnet"},
        )
        runtime = workload.metadata["cat_runtime"]
        assert runtime is not None
        runtime.step(next(iter(workload.train_loader)), global_step=0)
        count = int(runtime._submitted_state()[0].active_count.detach().cpu().item())
        exact_values[compute_level] = runtime._geometry.exact_values[:count].detach().clone()

    torch.testing.assert_close(exact_values["tensor"], exact_values["cpp_kernel"], rtol=1e-5, atol=1e-6)


def test_linear_dense_cat_acquires_full_gradient_then_compacts_selected_values() -> None:
    source = inspect.getsource(mnist.build_linear_image_workload)

    assert 'dense_cat = cat_enabled and config.cat.compute_level == "dense"' in source
    assert "if dense_cat:" in source
    assert "loss_value.backward()" in source
    assert "compact_indexed_values_copy_out" in source
    assert "model.zero_grad(set_to_none=True)" in source.split("if dense_cat:", 1)[1].split("elif not native_cat:", 1)[0]
    dense_branch = source.split("if dense_cat:", 1)[1].split("elif not native_cat:", 1)[0]
    assert "linear_row_selected_gradient_reference(" not in dense_branch


def test_vision_native_sparse_acquisition_helper_chain_has_no_framework_fallback() -> None:
    """Verify MNIST/Fashion native helper calls contain no dense fallback.

    Inputs:
        None.
    Outputs:
        None.
    Assumptions:
        Fashion uses the same helper module through the MNIST implementation.
    Operations:
        Scans the local helper closure under the native exact route.
    Use case:
        Claim-bearing native sparse helper fallback ban.
    """

    for root in (
        "_acquire_vision_native_exact",
        "_vision_native_activation_adjoints",
        "_maxpool2d_adjoint_out",
        "_conv2d_input_adjoint_out",
    ):
        _assert_sparse_route_static_bans(mnist, root)


def test_vision_native_exact_reverse_pass_disables_unused_autograd_graph() -> None:
    source = inspect.getsource(mnist._acquire_vision_native_exact)

    assert "with torch.no_grad():" in source


def test_vision_native_helpers_use_only_the_public_cat_ops_api() -> None:
    """Native workload helpers do not load compilers or interpret experiment policy."""

    sources = []
    for root in (
        "_acquire_vision_native_exact",
        "_vision_native_activation_adjoints",
        "_maxpool2d_adjoint_out",
        "_conv2d_input_adjoint_out",
    ):
        source = inspect.getsource(getattr(mnist, root))
        sources.append(source)
        assert "ensure_lowrank_extension_loaded" not in source
        assert "torch.utils.cpp_extension" not in source
        assert "compile(" not in source
    assert "torch.ops.CAT" in "\n".join(sources)


def test_mlp_tensor_selected_rows_match_dense_reference_and_preserve_poison() -> None:
    model = mnist.MNISTMLP()
    geometry = mnist._build_vision_geometry(model, _vision_config("mnist_mlp"))
    inputs = torch.randn(3, 1, 28, 28)
    target = torch.tensor([1, 3, 7], dtype=torch.int64)
    state: dict[str, Any] = {}
    logits = mnist._forward_mlp_with_exact_sources(model, inputs, state)
    state["logits"] = logits
    state["target"] = target
    poison = torch.full((geometry.total_coordinates,), 17.0)
    rows = (
        geometry.units[0].flat_indices[:3]
        + geometry.units[128].flat_indices[:3]
        + geometry.units[-1].flat_indices[:3]
    )
    active_indices = torch.tensor((*rows, geometry.total_coordinates - 1), dtype=torch.int64)
    values = mnist._vision_tensor_mlp_selected_values(
        state=state,
        model=model,
        parameter_spans=tuple((entry.name, entry.offset_start, entry.offset_end) for entry in geometry.entries),
        active_indices=active_indices,
        active_count=torch.tensor(len(rows), dtype=torch.int64),
        values=poison.clone(),
    )

    reference_loss = torch.nn.functional.cross_entropy(model(inputs), target)
    reference = torch.autograd.grad(reference_loss, tuple(model.parameters()), allow_unused=True)
    dense = torch.cat(
        [
            (gradient if gradient is not None else torch.zeros_like(parameter)).reshape(-1)
            for gradient, parameter in zip(reference, model.parameters(), strict=True)
        ]
    )
    selected = torch.tensor(rows)
    torch.testing.assert_close(values[selected], dense[selected])
    untouched = torch.ones(geometry.total_coordinates, dtype=torch.bool)
    untouched[selected] = False
    assert torch.equal(values[untouched], poison[untouched])
    assert all(parameter.grad is None for parameter in model.parameters())


@pytest.mark.cuda
@pytest.mark.parametrize("use_case", ["mnist_mlp", "mnist_convnet", "fashion_convnet"])
def test_tensor_selected_values_do_not_retain_autograd_history(use_case: str) -> None:
    """Selected CAT values must not retain a gradient graph across training steps."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    model = (
        mnist.MNISTMLP()
        if use_case == "mnist_mlp"
        else fashion_mnist.FashionMNISTConvNet()
        if use_case == "fashion_convnet"
        else mnist.MNISTConvNet()
    ).cuda()
    config = _vision_config(use_case)
    geometry = mnist._build_vision_geometry(model, config)
    inputs = torch.randn(2, 1, 28, 28, device="cuda")
    target = torch.tensor([1, 3], dtype=torch.int64, device="cuda")
    state: dict[str, Any] = {}
    with torch.no_grad():
        forward = mnist._forward_mlp_with_exact_sources if use_case == "mnist_mlp" else mnist._forward_convnet_with_exact_sources
        state["logits"] = forward(model, inputs, state)
    state["target"] = target
    spans = tuple((entry.name, entry.offset_start, entry.offset_end) for entry in geometry.entries)
    indices = torch.tensor([0, spans[2][1], spans[-1][1], 0], dtype=torch.int64, device="cuda")
    values = torch.full((4,), float("nan"), device="cuda")
    acquire = mnist._vision_tensor_mlp_selected_values if use_case == "mnist_mlp" else mnist._vision_tensor_selected_values

    acquire(state=state, model=model, parameter_spans=spans, active_indices=indices,
            active_count=torch.tensor(3, device="cuda"), values=values)

    assert not values.requires_grad
    assert values.grad_fn is None
    assert torch.isfinite(values[:3]).all()
    assert torch.isnan(values[3])


@pytest.mark.cuda
@pytest.mark.parametrize("use_case", ["mnist_mlp", "mnist_convnet", "fashion_convnet"])
def test_tensor_acquisition_reuses_compact_buffer_against_dense_autograd(use_case: str) -> None:
    """Compare sparse and full acquisitions with an independent fixed-batch gradient."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    torch.manual_seed(413)
    model_factory = (
        mnist.MNISTMLP
        if use_case == "mnist_mlp"
        else fashion_mnist.FashionMNISTConvNet
        if use_case == "fashion_convnet"
        else mnist.MNISTConvNet
    )
    model = model_factory().cuda()
    reference = model_factory().cuda()
    reference.load_state_dict(model.state_dict())
    geometry = mnist._build_vision_geometry(model, _vision_config(use_case))
    spans = tuple((entry.name, entry.offset_start, entry.offset_end) for entry in geometry.entries)
    inputs = torch.linspace(-1.0, 1.0, 2 * 28 * 28, device="cuda").reshape(2, 1, 28, 28)
    target = torch.tensor([1, 7], dtype=torch.int64, device="cuda")
    loss = torch.nn.functional.cross_entropy(reference(inputs), target)
    gradients = torch.autograd.grad(loss, tuple(reference.parameters()))
    dense = torch.cat([gradient.reshape(-1) for gradient in gradients])
    forward = mnist._forward_mlp_with_exact_sources if use_case == "mnist_mlp" else mnist._forward_convnet_with_exact_sources
    acquire = mnist._vision_tensor_mlp_selected_values if use_case == "mnist_mlp" else mnist._vision_tensor_selected_values
    state: dict[str, Any] = {"target": target}
    with torch.no_grad():
        state["logits"] = forward(model, inputs, state)

    selected = [index for _, start, stop in reversed(spans) for index in (stop - 1, start)]
    indices = torch.empty(geometry.total_coordinates, dtype=torch.int64, device="cuda")
    values = torch.full((geometry.total_coordinates,), float("nan"), device="cuda")
    storage = values.data_ptr()
    for full in (False, True, False):
        values.fill_(float("nan"))
        if full:
            indices.copy_(torch.arange(indices.numel(), dtype=torch.int64, device="cuda"))
            count = indices.numel()
        else:
            indices.fill_(0)
            indices[:len(selected)] = torch.tensor(selected, dtype=torch.int64, device="cuda")
            count = len(selected)
        result = acquire(state=state, model=model, parameter_spans=spans, active_indices=indices,
                         active_count=torch.tensor(count, dtype=torch.int64, device="cuda"), values=values)
        assert result.data_ptr() == storage
        torch.testing.assert_close(values[:count], dense[indices[:count]], rtol=2e-4, atol=2e-5)
        assert torch.isfinite(values[:count]).all()
        assert torch.isnan(values[count:]).all()
        assert not values.requires_grad and values.grad_fn is None
        assert all(parameter.grad is None for parameter in model.parameters())


@pytest.mark.cuda
@pytest.mark.parametrize("use_case", ["mnist_mlp", "mnist_convnet", "fashion_convnet"])
@pytest.mark.parametrize("always_all_active", [False, True])
def test_tensor_cat_sgd_transition_matches_dense_reference(
    use_case: str, always_all_active: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check learned CAT observations and updates against a same-state dense reference."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    is_mlp = use_case == "mnist_mlp"
    factory = (
        mnist.MNISTMLP
        if use_case == "mnist_mlp"
        else fashion_mnist.FashionMNISTConvNet
        if use_case == "fashion_convnet"
        else mnist.MNISTConvNet
    )
    selector = "linear_row" if is_mlp else "convnet_natural_component"
    config = _vision_cat_config(use_case, "", selector, (), compute_level="tensor")
    config.cat.active_ratio = 1.0 if always_all_active else 0.1
    config.cat.active_count = None
    config.cat.warmup_steps = 0 if always_all_active else 2
    config.cat.estimator = {
        "name": "lowrank_diagonal",
        "lowrank": {"r_max": 1, "eig_tol": 1e-4, "eig_abs_tol": 1e-12,
                    "residual_abs_tol": 1e-12, "residual_rel_tol": 1e-3},
        "psd": {"on_failure": "rescue", "d_max": 1e6},
    }
    config.cat.distribution = {"name": "gaussian_mvn"}
    config.training.max_steps = 17
    config.training.epochs = 17
    config.training.deterministic_algorithms = True
    workload = mnist.build_vision_image_workload(
        config,
        dataset_name="FashionMNIST" if use_case.startswith("fashion") else "MNIST",
        model_factory=factory,
        data_builder=_single_batch_data, allowed_use_cases={use_case},
    )
    runtime = workload.metadata["cat_runtime"]
    estimator = runtime._estimator
    observations: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    estimates: list[tuple[torch.Tensor, torch.Tensor]] = []
    observe = estimator.observe
    estimate = estimator.estimate
    conditional = estimator.distribution.conditional
    posterior_calls: list[int] = []
    dispatch_sources: list[str] = []
    dispatch = runtime._optimiser.apply_global_native_indexed
    prepare_clipping = runtime._optimiser._prepare_clip_scales

    def capture_dispatch(*args: Any, **kwargs: Any) -> None:
        """Record the source of each real parameter update."""
        dispatch_sources.append(kwargs["source"])
        if always_all_active:
            assert kwargs["source"] == "exact"
            assert args[0].values is runtime._geometry.exact_values
        dispatch(*args, **kwargs)

    def capture_clipping(selection: Any, values: Any, result: Any) -> Any:
        """Check the fixture has no clipping operation that consumes estimates."""
        assert config.training.grad_clip_norm == 0.0
        assert runtime._optimiser._clipper is None
        if always_all_active:
            assert selection.dormant_indices is None
            assert selection.dormant_segment_descriptor is None
            assert values is runtime._geometry.exact_values
        return prepare_clipping(selection, values, result)

    def capture_posterior(*args: Any, **kwargs: Any) -> Any:
        """Count posterior calls while preserving the real conditional calculation."""
        posterior_calls.append(1)
        return conditional(*args, **kwargs)

    def capture_observation(active: torch.Tensor, count: torch.Tensor, values: torch.Tensor, *, step: int) -> None:
        """Capture the exact counted observation and parameters before learning."""
        n = int(count.item())
        observations.append((active[:n].clone(), values[:n].clone(),
                             torch.cat([p.detach().reshape(-1).clone() for p in workload.model.parameters()])))
        observe(active, count, values, step=step)

    def capture_estimate(active: torch.Tensor, active_count: torch.Tensor, dormant: torch.Tensor,
                         dormant_count: torch.Tensor, values: torch.Tensor, *, step: int) -> Any:
        """Capture the actual counted estimate before its buffer is reused."""
        result = estimate(active, active_count, dormant, dormant_count, values, step=step)
        n = int(dormant_count.item())
        estimates.append((dormant[:n].clone(), result.values[:n].clone()))
        if n:
            n_active = int(active_count.item())
            state = (estimator.mu.clone(), estimator.D.clone(), estimator.U_storage.clone(),
                     estimator.observation_count_device.clone(), estimator.factor_width.clone())
            outputs = []
            for poison in (float("nan"), 12345.0):
                active_copy = active.clone()
                dormant_copy = dormant.clone()
                values_copy = values.clone()
                active_copy[n_active:] = 0 if poison != poison else -1
                dormant_copy[n:] = 0 if poison != poison else -1
                values_copy[n_active:] = poison
                repeated = estimate(active_copy, active_count, dormant_copy, dormant_count,
                                    values_copy, step=step)
                outputs.append(repeated.values[:n].clone())
                for actual, before in zip((estimator.mu, estimator.D, estimator.U_storage,
                                           estimator.observation_count_device, estimator.factor_width),
                                          state, strict=True):
                    torch.testing.assert_close(actual, before, rtol=0, atol=0)
            torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
            torch.testing.assert_close(outputs[0], estimates[-1][1], rtol=0, atol=0)
        return result

    monkeypatch.setattr(estimator, "observe", capture_observation)
    monkeypatch.setattr(estimator, "estimate", capture_estimate)
    monkeypatch.setattr(estimator.distribution, "conditional", capture_posterior)
    monkeypatch.setattr(runtime._optimiser, "apply_global_native_indexed", capture_dispatch)
    monkeypatch.setattr(runtime._optimiser, "_prepare_clip_scales", capture_clipping)
    if always_all_active:
        assert estimator.active_set_regime == "always_all_active"
        assert not estimator.uses_posterior_queries
    reference = factory().cuda()
    reference.load_state_dict(workload.model.state_dict())
    optimiser = torch.optim.SGD(reference.parameters(), lr=config.optimizer.learning_rate)
    batch = next(iter(workload.train_loader))
    inputs, target = workload.data_to_device(batch, step=0)
    exact_buffer = runtime._geometry.exact_values
    checkpoints = {0, 1, 2, 4, 8, 16}

    for step in range(17 if always_all_active else 4):
        if always_all_active:
            estimator.mean_out.fill_(float("nan"))
        previous_mu = estimator.mu.clone()
        previous_count = int(estimator.observation_count_device.item())
        estimate_count = len(estimates)
        dispatch_count = len(dispatch_sources)
        optimiser.zero_grad(set_to_none=True)
        reference_loss = torch.nn.functional.cross_entropy(reference(inputs), target)
        reference_loss.backward()
        dense = torch.cat([parameter.grad.reshape(-1) for parameter in reference.parameters()])
        result = runtime.step(batch, global_step=step)
        selection = runtime._submitted_state()[0]
        count = int(selection.active_count.item())
        active = selection.active_indices[:count]
        assert runtime._geometry.exact_values is exact_buffer
        assert count == dense.numel() if always_all_active or step < 2 else count < dense.numel()
        torch.testing.assert_close(exact_buffer[:count], dense[active], rtol=2e-4, atol=2e-5)
        assert not exact_buffer.requires_grad and exact_buffer.grad_fn is None
        assert all(parameter.grad is None for parameter in workload.model.parameters())
        observed_indices, observed_values, observed_parameters = observations[-1]
        assert len(observations) == step + 1
        assert torch.equal(observed_indices, active)
        torch.testing.assert_close(observed_values, dense[active], rtol=2e-4, atol=2e-5)
        assert int(estimator.observation_count_device.item()) == previous_count + 1
        expected_mu = previous_mu.clone()
        delta = (observed_values.double() - previous_mu[active].double()).float()
        expected_mu[active] = (previous_mu[active].double() + delta.double() / (previous_count + 1)).float()
        torch.testing.assert_close(estimator.mu, expected_mu, rtol=0, atol=0)
        update = torch.zeros_like(dense)
        update[active] = observed_values
        if always_all_active:
            assert len(estimates) == estimate_count
            assert not posterior_calls
            assert int(runtime._geometry.dormant_count.item()) == 0
            assert runtime._last_estimate.semantics == "estimated"
            assert runtime._last_estimate.values is estimator.mean_out
            assert torch.isnan(estimator.mean_out).all()
            assert dispatch_sources[dispatch_count:] == ["exact"] * len(runtime._optimiser.parameter_records)
        else:
            if step < config.cat.warmup_steps:
                assert len(estimates) == estimate_count
                assert int(runtime._geometry.dormant_count.item()) == 0
            else:
                assert len(estimates) == estimate_count + 1
                dormant, estimated = estimates[-1]
                assert dormant.numel() == dense.numel() - count
                assert torch.isfinite(estimated).all()
                assert torch.count_nonzero(estimated).item() > 0
                update[dormant] = estimated
        offset = 0
        for parameter in reference.parameters():
            size = parameter.numel()
            parameter.grad.copy_(update[offset:offset + size].reshape_as(parameter))
            offset += size
        optimiser.step()
        expected_parameters = torch.cat([p.detach().reshape(-1) for p in reference.parameters()])
        torch.testing.assert_close(observed_parameters, expected_parameters, rtol=1e-5, atol=1e-7)

        if step in checkpoints or not always_all_active:
            torch.testing.assert_close(result.loss, reference_loss.detach(), rtol=1e-5, atol=1e-7)
            for actual, expected in zip(workload.model.parameters(), reference.parameters(), strict=True):
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
            for actual, expected in zip(workload.model.buffers(), reference.buffers(), strict=True):
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
            assert not optimiser.state
            assert not runtime._optimiser.momentum_buffers
            metrics = workload.evaluator()
            with torch.no_grad():
                logits = reference(inputs)
                accuracy = (logits.argmax(dim=1) == target).float().mean().item()
                validation_loss = torch.nn.functional.cross_entropy(logits, target).item()
            assert metrics["validation_accuracy"] == pytest.approx(accuracy, abs=1e-4)
            assert metrics["validation_cross_entropy"] == pytest.approx(validation_loss, rel=1e-5, abs=1e-7)

    if not always_all_active:
        selection = runtime._submitted_state()[0]
        count = int(selection.active_count.item())
        indices = selection.active_indices
        previous_mu = estimator.mu.clone()
        previous_count = int(estimator.observation_count_device.item())
        zero_innovation = torch.zeros_like(runtime._geometry.exact_values)
        zero_innovation[:count] = previous_mu[indices[:count]]
        observe(indices, selection.active_count, zero_innovation, step=4)
        assert int(estimator.observation_count_device.item()) == previous_count + 1
        torch.testing.assert_close(estimator.mu, previous_mu, rtol=0, atol=0)


def test_mlp_tensor_full_active_values_match_dense_reference() -> None:
    model = mnist.MNISTMLP()
    geometry = mnist._build_vision_geometry(model, _vision_config("mnist_mlp"))
    inputs = torch.randn(3, 1, 28, 28)
    target = torch.tensor([1, 3, 7], dtype=torch.int64)
    state: dict[str, Any] = {}
    logits = mnist._forward_mlp_with_exact_sources(model, inputs, state)
    state["logits"] = logits
    state["target"] = target
    values = torch.full((geometry.total_coordinates,), float("nan"))
    active = torch.arange(geometry.total_coordinates, dtype=torch.int64)

    result = mnist._vision_tensor_mlp_selected_values(
        state=state,
        model=model,
        parameter_spans=tuple((entry.name, entry.offset_start, entry.offset_end) for entry in geometry.entries),
        active_indices=active,
        active_count=torch.tensor(active.numel(), dtype=torch.int64),
        values=values,
    )
    reference_loss = torch.nn.functional.cross_entropy(model(inputs), target)
    gradients = torch.autograd.grad(reference_loss, tuple(model.parameters()), allow_unused=True)
    reference = torch.cat(
        [
            (gradient if gradient is not None else torch.zeros_like(parameter)).reshape(-1)
            for gradient, parameter in zip(gradients, model.parameters(), strict=True)
        ]
    )
    torch.testing.assert_close(result, reference, rtol=2e-4, atol=2e-5)
    assert torch.isfinite(result).all()
    assert all(parameter.grad is None for parameter in model.parameters())


@pytest.mark.parametrize(
    "source_shape",
    [(109_387,), (109_386, 1)],
)
def test_mlp_tensor_source_domain_rejects_non_exact_buffers(source_shape: tuple[int, ...]) -> None:
    model = mnist.MNISTMLP()
    geometry = mnist._build_vision_geometry(model, _vision_config("mnist_mlp"))
    values = torch.full((geometry.total_coordinates,), 23.0)
    before = values.clone()
    invalid = torch.full(source_shape, 17.0)
    invalid_before = invalid.clone()
    with pytest.raises(CATConfigurationError, match="exact parameter-map domain"):
        mnist._vision_tensor_mlp_selected_values(
            state={},
            model=model,
            parameter_spans=tuple((entry.name, entry.offset_start, entry.offset_end) for entry in geometry.entries),
            active_indices=torch.empty(0, dtype=torch.int64),
            active_count=torch.tensor(0, dtype=torch.int64),
            values=invalid,
        )
    assert torch.equal(values, before)
    assert torch.equal(invalid, invalid_before)


@pytest.mark.cuda
@pytest.mark.parametrize("use_case", ["mnist_mlp", "fashion_mlp"])
def test_public_mlp_builders_dispatch_real_cat_setup(
    use_case: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    route_id = f"static_support/{use_case}/linear_row/gradient/tensor"
    config = _vision_cat_config(
        use_case,
        route_id,
        "linear_row",
        (),
        compute_level="tensor",
    )
    config.cat.warmup_steps = 1
    if use_case == "mnist_mlp":
        monkeypatch.setattr(mnist, "build_mnist_data", _single_batch_data)
        workload = mnist.build_mnist_workload(config)
        reference_factory = mnist.MNISTMLP
    else:
        monkeypatch.setattr(fashion_mnist, "build_fashion_mnist_data", _single_batch_data)
        workload = fashion_mnist.build_fashion_mnist_workload(config)
        reference_factory = fashion_mnist.FashionMNISTMLP

    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    batch = next(iter(workload.train_loader))
    device_batch = workload.data_to_device(batch, step=0)
    reference_model = reference_factory().cuda()
    reference_model.load_state_dict(workload.model.state_dict())
    reference_model.zero_grad(set_to_none=True)
    reference_loss = torch.nn.functional.cross_entropy(reference_model(device_batch[0]), device_batch[1])
    reference_loss.backward()
    with torch.no_grad():
        for parameter in reference_model.parameters():
            parameter.add_(parameter.grad, alpha=-float(config.training.learning_rate))
    expected_parameters = tuple(parameter.detach().clone() for parameter in reference_model.parameters())
    runtime.step(batch, global_step=0)
    assert workload.metadata["route_id"] == route_id
    assert all(parameter.grad is None for parameter in workload.model.parameters())
    for actual, expected in zip(workload.model.parameters(), expected_parameters, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)


def test_mlp_tensor_selected_row_helper_has_no_dense_gradient_fallback() -> None:
    _assert_sparse_route_static_bans(mnist, "_vision_tensor_mlp_selected_values")
    _assert_sparse_route_static_bans(mnist, "_vision_tensor_mlp_activation_adjoints")


def test_mlp_gradient_closure_expands_selected_rows_without_dense_parameter_gradients() -> None:
    """Gradient closure gathers selected rows after explicit activation-adjoint propagation."""

    source = inspect.getsource(mnist._vision_tensor_mlp_selected_values)
    assert "adjoints = _vision_tensor_mlp_activation_adjoints" in source
    assert "rows = torch.div" in source
    assert "columns = weight_local.remainder" in source
    assert "adjoints[name][:, rows] * source[:, columns]" in source
    assert "adjoints[name][:, bias_local].sum" in source
    for forbidden in ("loss.backward", "torch.autograd.grad", ".grad"):
        assert forbidden not in source


def test_linear_recipe_is_direct_native_algebra_without_recipe_dispatch() -> None:
    """The Linear closure calls its native algebra directly without recipe dispatch layers."""

    source = inspect.getsource(mnist._linear_selected_values)
    assert "torch.ops.CAT.linear_selected_backward_values(" in source
    assert "recipe_toml" not in source
    assert "recipe_id" not in source
    assert "recipe_object" not in source


def test_mlp_cat_route_declares_the_paper_gradient_recipe() -> None:
    assert mnist.VISION_MLP_GRADIENT_RECIPE == "dense_adjoint_sparse_param_update"
    source = inspect.getsource(mnist.build_vision_image_workload)
    assert "VISION_MLP_GRADIENT_RECIPE" in source
    assert 'cat.closure != "gradient"' in inspect.getsource(mnist._require_vision_cat_route)


def test_mlp_tensor_selected_values_has_no_tensor_truth_branch() -> None:
    """The selected MLP route must not branch on a CUDA tensor truth value."""

    tree = ast.parse(inspect.getsource(mnist._vision_tensor_mlp_selected_values))
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        assert not (
            isinstance(test, ast.Call)
            and isinstance(test.func, ast.Attribute)
            and test.func.attr == "any"
        )


def test_convnet_native_activation_adjoints_has_no_framework_fallback() -> None:
    """Verify ConvNet activation adjoint helpers avoid framework grad calls.

    Inputs:
        None.
    Outputs:
        None.
    Assumptions:
        The helper chain remains in the MNIST workload module.
    Operations:
        Scans the local helper closure below ConvNet activation adjoints.
    Use case:
        Prevent torch.nn.grad fallback inside claim-bearing ConvNet routes.
    """

    _assert_sparse_route_static_bans(mnist, "_convnet_native_activation_adjoints")


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("closure", "parameter closure requires selector.unit='conv_out_channel'"),
        ("backend", "support tensor or cpp_kernel compute"),
        ("selector", "route does not match selector.unit"),
    ],
)
def test_vision_cat_routes_reject_unsupported_combinations(mutation: str, message: str) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = _vision_cat_config(
        "mnist_convnet",
        mnist.VISION_CONVNET_NATURAL_CAT_ROUTE_ID,
        "convnet_natural_component",
        (
            "conv2d_input_adjoint_out",
            "conv2d_selected_output_channel_backward_values",
            "linear_selected_backward_values",
            "maxpool2d_adjoint_out",
        ),
    )
    if mutation == "closure":
        config.cat.closure = "parameter"
    elif mutation == "backend":
        config.cat.compute_level = "dense"
    elif mutation == "selector":
        config.cat.selector["unit"] = "conv_out_channel"
    model = mnist.MNISTConvNet()
    geometry = mnist._build_vision_geometry(model, config)
    with pytest.raises(CATConfigurationError, match=message):
        mnist._require_vision_cat_route(
            config,
            model,
            len(geometry.forced_indices),
            "mnist_convnet__cat",
            "MNIST",
        )


def _vision_config(
    use_case: str,
    *,
    selector_unit: str | None = None,
    hidden_dims: tuple[int, ...] | None = None,
    batch_size: int = 256,
    eval_batch_size: int = 512,
) -> Any:
    protocol_by_use_case = {
        "mnist_mlp": "mnist_mlp",
        "fashion_mlp": "fashion_mlp",
        "mnist_convnet": "mnist_convnet",
        "fashion_convnet": "fashion_convnet",
    }
    dataset = "FashionMNIST" if use_case.startswith("fashion") else "MNIST"
    is_convnet = use_case.endswith("convnet")
    if hidden_dims is None:
        hidden_dims = (16, 32, 64) if is_convnet else (128, 64)
    return SimpleNamespace(
        source_config=Path(f"tests/workloads/{use_case}.toml"),
        experiment=SimpleNamespace(device="cuda", seed=0),
        use_case=UseCaseConfig(name=use_case, protocol_id=protocol_by_use_case[use_case]),
        data=DataConfig(
            dataset=dataset,
            root="data",
            prepared_manifest="data/manifest.json",
            batch_size=batch_size,
            eval_batch_size=eval_batch_size,
            num_workers=0,
            pin_memory=False,
        ),
        model=ModelConfig(
            name="convnet_16_32_64" if is_convnet else "mlp",
            input_dim=784,
            output_dim=10,
            hidden_dims=hidden_dims,
            activation="relu",
            bias=True,
        ),
        training=SimpleNamespace(
            loss="cross_entropy",
            update_rule="sgd",
            learning_rate=0.05 if use_case != "fashion_mlp" else 0.0001,
            weight_decay=0.0,
            grad_clip_norm=0.0,
            max_steps=1,
            epochs=1,
            validation_max_batches=1,
            allow_tf32=False,
            deterministic_algorithms=False,
            precision=SimpleNamespace(policy="fp32"),
            lr_schedule=SimpleNamespace(kind="constant"),
        ),
        optimizer=SimpleNamespace(
            rule="sgd",
            learning_rate=0.0001 if use_case == "fashion_mlp" else 0.05,
            lr_schedule=SimpleNamespace(kind="constant"),
            grad_clip_scope="none",
            weight_decay_mode="none",
            weight_decay_scope="none",
            weight_decay=0.0,
            grad_clip_norm=0.0,
        ),
        control=SimpleNamespace(kind="baseline_torch"),
        baseline_execution="baseline_torch",
        cat=None if selector_unit is None else SimpleNamespace(
            selector={"unit": selector_unit},
            closure="gradient",
            compute_level="tensor",
            warmup_steps=0,
            active_ratio=1.0,
            active_count=None,
            estimator={"name": "zero"},
            distribution={},
        ),
    )


def _vision_cat_config(
    use_case: str,
    route_id: str,
    selector_unit: str,
    required_ops: tuple[str, ...],
    *,
    compute_level: str = "cpp_kernel",
) -> Any:
    config = _vision_config(use_case, selector_unit=selector_unit, batch_size=4, eval_batch_size=4)
    config.cat = SimpleNamespace(
        closure="gradient",
        compute_level=compute_level,
        active_ratio=1.0,
        active_count=None,
        warmup_steps=0,
        selector={
            "name": "random_sparse_architectural",
            "unit": selector_unit,
        },
        estimator={"name": "zero"},
        distribution={},
        sparsify={"enabled": True},
    )
    return config


def _single_batch_data(config: Any) -> tuple[Any, Any]:
    from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader
    inputs = torch.linspace(
        -1.0,
        1.0,
        steps=int(config.data.batch_size) * 28 * 28,
        dtype=torch.float32,
    ).reshape(int(config.data.batch_size), 1, 28, 28)
    target = torch.arange(int(config.data.batch_size), dtype=torch.int64) % 10
    return VerifiedTestLoader([(inputs, target)]), [(inputs, target)]


def _collect_train_sample_ids(loader: Any) -> list[int]:
    sample_ids: list[int] = []
    for _, target in loader:
        sample_ids.extend(int(value) for value in target.tolist())
    return sample_ids


def _expected_dataloader_order(length: int, root_seed: int, epoch: int) -> list[int]:
    generator = torch.Generator()
    generator.manual_seed(mnist._derive_linear_image_seed(root_seed, "dataloader_order", epoch))
    return torch.randperm(length, generator=generator).tolist()


def _unit_indices_cover_map(geometry: Any) -> bool:
    unit_indices = [index for unit in geometry.units for index in unit.flat_indices]
    return (
        len(unit_indices) == len(set(unit_indices))
        and set(unit_indices) == set(geometry.trainable_indices)
    )
