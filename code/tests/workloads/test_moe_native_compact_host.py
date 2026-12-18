"""Host diagnostics for the native MoE gradient-closure dispatch."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from experiments.config import load_and_validate_config
from experiments.workloads import wikitext2


ROOT = Path(__file__).resolve().parents[2]


def test_shared_linear_compact_latches_and_spans_host() -> None:
    """Check the shared ABI and distinct compact ordinals for separated spans."""
    bindings = (ROOT / "src/cat/kernels/cpp/bindings.cpp").read_text(encoding="utf-8")
    schema = bindings.split('"linear_selected_backward_values(', 1)[1].split(') -> ()"', 1)[0]
    assert "fatal_selector_status" in schema
    assert "fatal_estimator_status" in schema
    indices = [1, 4, 5, 11, 14, 18]
    weight_positions = [i for i, flat in enumerate(indices) if 4 <= flat < 6]
    bias_positions = [i for i, flat in enumerate(indices) if 14 <= flat < 16]
    assert weight_positions == [1, 2]
    assert bias_positions == [4]


def test_selected_linear_kernel_bounded_spans_host() -> None:
    """Inspect the real selected kernel and launch without loading native code."""
    source = (ROOT / "src/cat/kernels/cuda/exact_acquisition.cu").read_text(encoding="utf-8")
    start = source.index("__global__ void selected_linear_kernel")
    kernel = source[start:source.index("__global__ void validate_all_active_linear_kernel", start)]
    start = source.index("void launch_linear_selected_backward_values")
    launch = source[start:source.index("void launch_linear_all_active_bias_and_validate", start)]
    assert "linear_lower_bound(active_indices, count, start)" in kernel
    assert "linear_lower_bound(active_indices, count, stop)" in kernel
    assert "for (long long pos = first + blockIdx.x; pos < last; pos += count_stride)" in kernel
    assert "values_out[pos]" in kernel
    assert "fatal_selector_status" in kernel and "fatal_estimator_status" in kernel
    assert "std::min(active_capacity, static_cast<long long>(kMaxSelectedLinearBlocks))" in launch
    assert "for (int span = 0; span < (has_bias ? 2 : 1); ++span)" in launch


def test_shared_graph_writers_use_compact_positions_and_both_latches_host() -> None:
    """Check shared attention and FFN writers use compact positions and both owners."""
    bindings = (ROOT / "src/cat/kernels/cpp/bindings.cpp").read_text(encoding="utf-8")
    for name in ("attention_head_backward_values_out", "ffn_block_backward_values_out"):
        schema = bindings.split(f'"{name}(', 1)[1].split(') -> ()"', 1)[0]
        assert "fatal_selector_status" in schema
        assert "fatal_estimator_status" in schema
        assert "coordinate_count" in schema
    source = (ROOT / "src/cat/kernels/cuda/exact_acquisition.cu").read_text(encoding="utf-8")
    start = source.index("__global__ void selected_graph_kernel")
    end = source.index("template <typename input_t, typename grad_t, bool mixed>\nvoid launch_selected_graph_values", start)
    kernel = source[start:end]
    assert "values_out[pos]" in kernel
    assert "values_out[flat]" not in kernel
    assert "fatal_selector_status" in kernel and "fatal_estimator_status" in kernel


@pytest.mark.parametrize("name,operator", [("layers.0.attention.query", "attention_head_backward_values_out"),
                                             ("layers.0.ffn.linear1", "ffn_block_backward_values_out")])
def test_shared_graph_writer_call_uses_compact_destination_host(
        monkeypatch: pytest.MonkeyPatch, name: str, operator: str) -> None:
    """Capture the real shared writer call with non-prefix compact coordinates."""
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(torch.ops.CAT, operator, lambda *args: calls.append(args), raising=False)
    module = torch.nn.Linear(2, 2)
    indices = torch.tensor([1, 4, 7])
    count = torch.tensor(3)
    selector = torch.zeros((), dtype=torch.int32)
    estimator = torch.zeros((), dtype=torch.int32)
    output = torch.empty(3)
    wikitext2._emit_linear_parameter_values(
        module=module, source=torch.ones(2, 2), output_adjoint=torch.ones(2, 2),
        name=name, native_names={name}, active_indices=indices, active_count=count,
        fatal_selector_status=selector, fatal_estimator_status=estimator, values=output,
        spans={f"{name}.weight": (2, 6), f"{name}.bias": (6, 8)},
        copy_native_full_parameters=False, use_native_selected_ops=True,
        active_prefix=None, active_prefix_mask=None,
    )
    assert len(calls) == 1
    assert calls[0][2] is indices and calls[0][3] is count and calls[0][4] == 8
    assert calls[0][-3] is selector and calls[0][-2] is estimator and calls[0][-1] is output


def test_tied_embedding_writer_checks_both_latches_before_count_host() -> None:
    """Check tied-embedding validation and output use both distinct fatal roots."""
    bindings = (ROOT / "src/cat/kernels/cpp/bindings.cpp").read_text(encoding="utf-8")
    schema = bindings.split('"tied_embedding_backward_values_out(', 1)[1].split(') -> ()"', 1)[0]
    assert "fatal_selector_status" in schema and "fatal_estimator_status" in schema
    source = (ROOT / "src/cat/kernels/cuda/exact_acquisition.cu").read_text(encoding="utf-8")
    start = source.index("__global__ void tied_embedding_validate_active_kernel")
    end = source.index("void launch_tied_embedding_backward_values_out", start)
    kernels = source[start:end]
    assert kernels.index("*fatal_estimator_status != 0") < kernels.index("const long long count = *active_count")
    assert "values_out[ordinal]" in kernels


def test_tied_embedding_finite_values_do_not_write_selector_latch_host() -> None:
    """Keep finite-value failure ownership in exact-value preparation."""
    source = (ROOT / "src/cat/kernels/cuda/exact_acquisition.cu").read_text(encoding="utf-8")
    start = source.index("__global__ void tied_embedding_validate_token_kernel")
    end = source.index("void launch_tied_embedding_backward_values_out", start)
    launch_end = source.index("}  // namespace cat::embedding", end)
    assert "tied_embedding_validate_float_kernel" not in source[start:launch_end]
    assert "set_first_error(fatal_status, 754)" not in source


def test_native_moe_scratch_initialisation_is_latch_guarded_host() -> None:
    """Check native routed scratch initialisation uses both owner latches."""
    source = (ROOT / "src/experiments/workloads/wikitext2.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "_moe_ffn_adjoint")
    calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == "moe_guarded_scratch_zero_out"]
    assert len(calls) == 1
    operands = [ast.unparse(arg) for arg in calls[0].args]
    assert operands == ["source_adjoint", "weight_adjoint_output", "router_output_adjoint",
                        "fatal_selector_status", "fatal_estimator_status"]
    bindings = (ROOT / "src/cat/kernels/cpp/bindings.cpp").read_text(encoding="utf-8")
    assert '"moe_guarded_scratch_zero_out(' in bindings
    cuda = (ROOT / "src/cat/kernels/cuda/exact_acquisition.cu").read_text(encoding="utf-8")
    start = cuda.index("__global__ void moe_guarded_scratch_zero_kernel")
    kernel = cuda[start:cuda.index("__global__ void moe_merge_route_status_kernel", start)]
    assert kernel.index("*fatal_selector_status != 0 || *fatal_estimator_status != 0") < kernel.index("source[pos] =")
    assert "weights[pos - source_size] =" in kernel
    assert "router[pos - source_size - weights_size] =" in kernel


def test_native_moe_adjoint_scratch_is_route_sized(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide one reusable scratch pair for sequential expert adjoints."""
    for name, value in {"_D_MODEL": 16, "_HEAD_COUNT": 4, "_HEAD_WIDTH": 4,
                        "_FFN_WIDTH": 64, "_VOCABULARY_SIZE": 23,
                        "_SEQUENCE_LENGTH": 4}.items():
        monkeypatch.setattr(wikitext2, name, value)
    rng_state = torch.random.get_rng_state()
    try:
        torch.random.default_generator.manual_seed(19)
        model = wikitext2.WikiText2MoE(root_seed=7, batch_size=1)
    finally:
        torch.random.set_rng_state(rng_state)
    layers = [layer.ffn for layer in model.layers if isinstance(layer.ffn, wikitext2._Top2MoEFFN)]
    assert len(layers) == 2
    assert all(ffn.expert_pre_adjoint_scratch is None for ffn in layers)
    assert all(ffn.expert_output_adjoint_scratch is None for ffn in layers)
    model.prepare_native_expert_gradient_scratch()
    for ffn in layers:
        capacity = ffn.route_positions_workspace.shape[1]
        assert ffn.expert_pre_adjoint_scratch.shape == (capacity, 64)
        assert ffn.expert_output_adjoint_scratch.shape == (capacity, 16)
        assert ffn.expert_pre_adjoint_scratch.dtype == torch.float32
        assert ffn.expert_output_adjoint_scratch.dtype == torch.float32
    assert layers[0].expert_pre_adjoint_scratch is layers[1].expert_pre_adjoint_scratch
    assert layers[0].expert_output_adjoint_scratch is layers[1].expert_output_adjoint_scratch


def test_native_moe_gradient_branch_no_full_parameter_work() -> None:
    """All routed experts get input adjoints without full parameter outputs."""
    source = (ROOT / "src/experiments/workloads/wikitext2.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "_moe_ffn_adjoint")
    native = next(node for node in ast.walk(function) if isinstance(node, ast.If)
                  and ast.unparse(node.test) == "state.get('native_dispatch', False)")
    expert_loop = next(node for node in native.body if isinstance(node, ast.For)
                       and ast.unparse(node.iter) == "enumerate(ffn.experts)")
    call = next(node.value for node in expert_loop.body if isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == "moe_expert_backward_out")
    schema_source = (ROOT / "src/cat/kernels/cpp/bindings.cpp").read_text(encoding="utf-8")
    schema = schema_source.split('"moe_expert_backward_out(', 1)[1].split(') -> ()"', 1)[0]
    fields = schema.replace('"', '').replace('\n', ' ').split(',')
    gradient_outputs = [index for index, field in enumerate(fields) if "_gradient_out" in field]
    assert len(call.args) == len(fields)
    assert any("source_adjoint_out" in field for field in fields)
    assert any("route_weight_adjoint_out" in field for field in fields)
    assert any(ast.unparse(arg) == "source_adjoint" for arg in call.args)
    assert any(ast.unparse(arg) == "weight_adjoint_output" for arg in call.args)
    assert not gradient_outputs, "native gradient closure requests four full expert parameter outputs"


def test_native_moe_all_active_branch_preserves_route_count_for_expert_values() -> None:
    """Expert values retain the device route count needed to bound their work."""
    source = (ROOT / "src/experiments/workloads/wikitext2.py").read_text(encoding="utf-8")
    branch = source[source.index("def _moe_ffn_adjoint"):]
    assert "torch.ops.CAT.moe_all_active_expert_backward_values_from_state_out" in branch
    assert "torch.ops.CAT.moe_active_expert_backward_values_from_state_out" in branch
    assert "ffn.route_counts_device[expert_id]" in branch


def test_native_moe_expert_workspace_exposes_padded_all_active_work() -> None:
    """Keep the fixed routed workspace visible as the performance boundary."""
    source = (ROOT / "src/experiments/workloads/wikitext2.py").read_text(encoding="utf-8")
    start = source.index("class _Top2MoEFFN")
    end = source.index("class WikiText2Transformer", start)
    section = source[start:end]
    assert "max_tokens = int(batch_size) * _SEQUENCE_LENGTH" in section
    assert "max_route_slots = max_tokens * 2" in section
    assert "route_positions_workspace" in section
    assert "route_counts_device" in section

    exact = source[source.index("def _moe_ffn_adjoint"):]
    assert "moe_all_active_expert_backward_values_from_state_out" in exact
    assert "ffn.route_counts_device[expert_id]" in exact


def test_wikitext_full_native_exact_still_selects_coordinate_reduction_family() -> None:
    """Full-domain Linear gradients use one dense producer for attention and FFN layers."""
    source = (ROOT / "src/experiments/workloads/wikitext2.py").read_text(encoding="utf-8")
    start = source.index("def _wikitext_native_exact")
    end = source.index("def transformer_selected_backward_values", start)
    exact = source[start:end]
    assert "copy_native_full_parameters: bool = False" in exact
    assert "use_native_selected_ops=True" in exact
    assert "copy_native_full_parameters=copy_native_full_parameters" in exact

    emit_start = source.index("def _emit_linear_parameter_values")
    emit_end = source.index("def _emit_compact_linear_parameter_values", emit_start)
    emit = source[emit_start:emit_end]
    assert "if copy_native_full_parameters:" in emit
    assert "torch.ops.CAT.linear_all_active_backward_values" in emit
    assert emit.index("if copy_native_full_parameters:") < emit.index("if not use_native_selected_ops:")
    assert '"attention_head_backward_values_out"' in emit
    assert '"ffn_block_backward_values_out"' in emit


@pytest.mark.parametrize("all_experts", [False, True], ids=["top_two", "all_four"])
def test_native_gradient_closure_does_not_request_full_expert_gradients(
        monkeypatch: pytest.MonkeyPatch, all_experts: bool) -> None:
    """Capture routed-adjoint operands from both real MoE layers on host tensors."""
    for name, value in {"_D_MODEL": 16, "_HEAD_COUNT": 4, "_HEAD_WIDTH": 4,
                        "_FFN_WIDTH": 64, "_VOCABULARY_SIZE": 23,
                        "_SEQUENCE_LENGTH": 4}.items():
        monkeypatch.setattr(wikitext2, name, value)
    rng_state = torch.random.get_rng_state()
    try:
        torch.random.default_generator.manual_seed(19)
        model = wikitext2.WikiText2MoE(root_seed=7, batch_size=2, all_experts=all_experts)
    finally:
        torch.random.set_rng_state(rng_state)
    model.eval()
    model.prepare_native_expert_gradient_scratch()
    calls: list[tuple[object, ...]] = []
    reductions: list[tuple[object, ...]] = []
    route_weight_workspaces: list[torch.Tensor] = []

    def capture(*args: object) -> None:
        """Record native operation operands without executing a device kernel."""
        calls.append(args)

    def router_adjoint(**kwargs: object) -> torch.Tensor:
        """Stop at the unrelated router parameter boundary."""
        return torch.zeros_like(kwargs["source"])

    monkeypatch.setattr(torch.ops.CAT, "moe_expert_backward_out", capture, raising=False)
    monkeypatch.setattr(torch.ops.CAT, "moe_guarded_scratch_zero_out",
                        lambda source, weights, router, selector, estimator:
                        (source.zero_(), weights.zero_(), router.zero_()), raising=False)
    monkeypatch.setattr(torch.ops.CAT, "moe_active_expert_backward_values_from_state_out",
                        lambda *args: reductions.append(args), raising=False)
    monkeypatch.setattr(wikitext2, "_emit_linear_parameter_values", router_adjoint)
    selector_latch = torch.zeros((), dtype=torch.int32)
    estimator_latch = torch.zeros((), dtype=torch.int32)
    selected = torch.tensor([0])
    count = torch.tensor(1)
    compact_output = torch.zeros(1)
    for layer_index, layer in enumerate(model.layers):
        ffn = layer.ffn
        if not isinstance(ffn, wikitext2._Top2MoEFFN):
            continue
        monkeypatch.setattr(ffn.residual_dropout, "backward_out", lambda gradient: gradient)
        with torch.no_grad():
            ffn(torch.zeros((1, 4, 16)), global_step=0)
        ffn.native_state["native_dispatch"] = True
        route_weight_workspaces.append(ffn.native_state["routed_weight_adjoint_workspace"])
        spans: dict[str, tuple[int, int]] = {}
        native_names: set[str] = set()
        offset = 0
        for expert_id, expert in enumerate(ffn.experts):
            for transform in ("linear1", "linear2"):
                name = f"layers.{layer_index}.ffn.experts.{expert_id}.{transform}"
                native_names.add(name)
                module = getattr(expert, transform)
                for parameter_name, parameter in module.named_parameters():
                    spans[f"{name}.{parameter_name}"] = (offset, offset + parameter.numel())
                    offset += parameter.numel()
        wikitext2._moe_ffn_adjoint(
            layer_index=layer_index, ffn=ffn, output_adjoint=torch.zeros((1, 4, 16)),
            native_names=native_names, active_indices=selected, active_count=count,
            fatal_selector_status=selector_latch, fatal_estimator_status=estimator_latch, values=compact_output,
            spans=spans, copy_native_full_parameters=False, use_native_selected_ops=True,
            active_prefix=None, active_prefix_mask=None, native_mixed=False,
        )
    assert len(calls) == 8
    assert len(reductions) == 16
    for call in calls:
        assert call[13] is selector_latch and call[14] is estimator_latch
    for layer_index, workspace in enumerate(route_weight_workspaces):
        for call in calls[layer_index * 4:(layer_index + 1) * 4]:
            route_output = call[16]
            route_weights = call[9]
            expected_view = workspace.narrow(0, 0, route_weights.shape[0])
            assert route_weights.shape == (4, 4 if all_experts else 2)
            assert route_output.shape == (4, 4)
            assert route_output.is_contiguous()
            assert route_output.shape[1] >= route_weights.shape[1]
            assert workspace.shape[0] > route_output.shape[0]
            assert route_output is not workspace
            assert route_output.untyped_storage().data_ptr() == workspace.untyped_storage().data_ptr()
            assert route_output.storage_offset() == expected_view.storage_offset()
            assert route_output.stride() == expected_view.stride()
    source = (ROOT / "src/experiments/workloads/wikitext2.py").read_text(encoding="utf-8")
    assert 'weight_adjoint = weight_adjoint_output.narrow(1, 0, route_width)' in source
    for call in reductions:
        assert call[2] is selected and call[3] is count and call[-1] is compact_output
        assert call[-3] is selector_latch and call[-2] is estimator_latch


@pytest.mark.parametrize("operand", ["output", "selector_latch", "estimator_latch", "indices", "count"])
def test_native_gradient_callback_passes_caller_output_and_root_latches(
        monkeypatch: pytest.MonkeyPatch, operand: str) -> None:
    """Capture independent operands from the actual callback for a real MoE model."""
    for name, value in {"_D_MODEL": 16, "_HEAD_COUNT": 4, "_HEAD_WIDTH": 4,
                        "_FFN_WIDTH": 64, "_VOCABULARY_SIZE": 23,
                        "_SEQUENCE_LENGTH": 4}.items():
        monkeypatch.setattr(wikitext2, name, value)
    rng_state = torch.random.get_rng_state()
    try:
        torch.random.default_generator.manual_seed(19)
        model = wikitext2.WikiText2MoE(root_seed=7, batch_size=1)
    finally:
        torch.random.set_rng_state(rng_state)
    config = load_and_validate_config("configs/test-suite/moe_wikitext2/native_reference_condition/experiment.toml")
    assert config.cat.compute_level == "cpp_kernel"
    assert config.cat.closure == "gradient"
    assert config.cat.selector["unit"] == "expert"
    assert isinstance(model, wikitext2.WikiText2MoE)
    source = (ROOT / "src/experiments/workloads/wikitext2.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    callback = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                    and node.name == "acquire_exact")
    module = ast.fix_missing_locations(ast.Module(body=[callback], type_ignores=[]))
    selector_latch = torch.zeros((), dtype=torch.int32)
    estimator_latch = torch.zeros((), dtype=torch.int32)
    output = torch.empty(2)
    indices = torch.tensor([1, 3])
    count = torch.tensor(2)
    selection = SimpleNamespace(active_indices=indices, diagnostics=SimpleNamespace(active_count_device=count))
    selector = SimpleNamespace(fatal_selector_status=selector_latch,
                               selection_is_full_active=lambda step: False)
    runtime = SimpleNamespace(selector=selector, estimator=SimpleNamespace(fatal_estimator_status=estimator_latch))
    seen: dict[str, object] = {}

    class Captured(Exception):
        """Stop at the native acquisition boundary."""

    def capture(**kwargs: object) -> None:
        """Record actual callback operands without executing native code."""
        seen.update(kwargs)
        raise Captured

    namespace = {
        "Any": object, "torch": torch, "baseline_cpp": False, "native_cat": True,
        "state": {"native_values": torch.empty(4), "candidate_linear_names": ()},
        "runtime": runtime, "geometry": SimpleNamespace(parameters=(), offsets=()),
        "model": model, "config": config, "loss_scale": lambda config: 1.0,
        "_wikitext_native_exact": capture,
    }
    exec(compile(module, str(ROOT / "src/experiments/workloads/wikitext2.py"), "exec"), namespace)
    with pytest.raises(Captured):
        namespace["acquire_exact"](selection, torch.tensor(0.0), exact_out=output, step=0)
    if operand == "output":
        assert seen["exact_out"] is output
    elif operand == "selector_latch":
        assert any(value is selector_latch for value in seen.values())
    elif operand == "estimator_latch":
        assert any(value is estimator_latch for value in seen.values())
    elif operand == "indices":
        assert seen["active_indices"] is indices
    else:
        assert seen["active_count"] is count


@pytest.mark.parametrize("model_type", [wikitext2.WikiText2Transformer, wikitext2.WikiText2MoE])
@pytest.mark.parametrize("route", ["selected", "all_active", "baseline"])
@pytest.mark.parametrize("supplied", [False, True])
def test_native_callback_destination_and_roots_host(
        monkeypatch: pytest.MonkeyPatch, model_type: type, route: str, supplied: bool) -> None:
    """Check native callback destinations and owner roots before the native boundary."""
    for name, value in {"_D_MODEL": 16, "_HEAD_COUNT": 4, "_HEAD_WIDTH": 4,
                        "_FFN_WIDTH": 64, "_VOCABULARY_SIZE": 23,
                        "_SEQUENCE_LENGTH": 4}.items():
        monkeypatch.setattr(wikitext2, name, value)
    rng_state = torch.random.get_rng_state()
    try:
        model = model_type(root_seed=7, batch_size=1)
    finally:
        torch.random.set_rng_state(rng_state)
    source = (ROOT / "src/experiments/workloads/wikitext2.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    callback = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                    and node.name == "acquire_exact")
    module = ast.fix_missing_locations(ast.Module(body=[callback], type_ignores=[]))
    selector_latch = torch.zeros((), dtype=torch.int32)
    estimator_latch = torch.zeros((), dtype=torch.int32)
    indices = torch.tensor([1, 3])
    count = torch.tensor(2)
    selection = SimpleNamespace(active_indices=indices, diagnostics=SimpleNamespace(active_count_device=count))
    selector = SimpleNamespace(fatal_selector_status=selector_latch, active_indices_buffer=indices,
                               selection_is_full_active=lambda step: route == "all_active")
    runtime = SimpleNamespace(selector=selector, estimator=SimpleNamespace(fatal_estimator_status=estimator_latch))
    control = SimpleNamespace(all_indices=indices, all_count_device=count,
                              fatal_selector_status=selector_latch, fatal_estimator_status=estimator_latch)
    destination = torch.full((2,), 7.0)
    internal = destination if not supplied else torch.full((2,), 8.0)
    seen: dict[str, object] = {}

    class Captured(Exception):
        """Stop at the native acquisition boundary."""

    def capture(**kwargs: object) -> None:
        """Capture the real callback arguments without loading the extension."""
        seen.update(kwargs)
        raise Captured

    namespace = {
        "Any": object, "torch": torch, "baseline_cpp": route == "baseline",
        "native_cat": route != "baseline", "runtime": runtime,
        "state": {"exact_out": internal, "native_values": torch.empty(4),
                  "native_control": control, "candidate_linear_names": ()},
        "geometry": SimpleNamespace(parameters=(), offsets=()), "model": model,
        "config": object(), "loss_scale": lambda config: 1.0,
        "_candidate_linear_names": lambda *args, **kwargs: (), "_wikitext_native_exact": capture,
    }
    exec(compile(module, str(ROOT / "src/experiments/workloads/wikitext2.py"), "exec"), namespace)
    with pytest.raises(Captured):
        namespace["acquire_exact"](selection, torch.tensor(0.0),
                                   exact_out=destination if supplied else None, step=0)
    assert seen["exact_out"] is destination
    assert seen["active_indices"] is indices and seen["active_count"] is count
    assert seen["fatal_selector_status"] is selector_latch
    assert seen["fatal_estimator_status"] is estimator_latch
    assert torch.equal(destination, torch.full_like(destination, 7.0))
