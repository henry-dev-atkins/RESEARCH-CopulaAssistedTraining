"""Native non-linear exact-acquisition parity tests."""

from __future__ import annotations

import os
import re
import inspect
from pathlib import Path

import pytest
import torch

from cat.common import derive_seed
from cat.kernels import build
from cat.kernels.registration import require_registered_ops


pytestmark = pytest.mark.cuda


_CLAIM_BEARING_CPP_BODIES = (
    "linear_selected_row_backward_values",
    "linear_full_row_backward_values",
    "linear_selected_backward_values",
    "conv2d_selected_output_channel_backward_values",
    "conv2d_input_adjoint_out",
    "conv2d_selected_input_adjoint_out",
    "maxpool2d_adjoint_out",
    "maxpool2d_selected_adjoint_out",
    "batchnorm2d_selected_affine_backward_values",
    "batchnorm2d_input_adjoint_out",
    "attention_head_backward_values_out",
    "ffn_block_backward_values_out",
    "moe_active_expert_backward_values_from_state_out",
    "moe_all_active_expert_backward_values_from_state_out",
    "embedding_selected_backward_values_out",
    "residual_block_forward_out",
    "residual_block_backward_values_out",
)

_ALLOWED_CPP_AT_TOKENS = {
    "at::Tensor",
    "at::kFloat",
    "at::kHalf",
    "at::kLong",
    "at::kInt",
    "at::kDouble",
    "at::cuda::getCurrentCUDAStream",
}

_FORBIDDEN_CPP_BODY_METHOD_TOKENS = (
    ".copy_(",
    ".to(",
    ".view(",
    ".reshape(",
    ".transpose(",
    ".narrow(",
    ".mean(",
    ".sum(",
    ".pow(",
    ".scatter_(",
    ".index_select(",
    ".gather(",
    ".unsqueeze(",
    ".sort(",
    ".argsort(",
    ".unique(",
    ".nonzero(",
    ".isin(",
    ".cpu(",
    ".item(",
    "convolution_backward",
    "conv_transpose",
)


def _load_native() -> Path:
    return build.ensure_lowrank_extension_loaded(
        ".",
        os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"),
    )


def _active_indices(selected: list[int], capacity: int) -> tuple[torch.Tensor, torch.Tensor]:
    active = torch.zeros(capacity, dtype=torch.int64, device="cuda")
    active[: len(selected)].copy_(torch.tensor(selected, dtype=torch.int64, device="cuda"))
    return active, torch.tensor(len(selected), dtype=torch.int64, device="cuda")


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("latched", ["none", "selector", "estimator", "both"])
def test_batchnorm_input_adjoint_parity_and_latches(batch: int, latched: str) -> None:
    """Compare the guarded input adjoint with training BatchNorm autograd."""
    _load_native()
    x = torch.randn(batch, 3, 4, 4, device="cuda", requires_grad=True)
    weight = torch.randn(3, device="cuda")
    mean = x.detach().mean(dim=(0, 2, 3))
    invstd = torch.rsqrt(x.detach().var(dim=(0, 2, 3), unbiased=False) + 1e-5)
    dy = torch.randn_like(x)
    reference = torch.nn.functional.batch_norm(x, None, None, weight, None, True, 0.1, 1e-5)
    expected, = torch.autograd.grad(reference, x, dy)
    output = torch.full_like(x, -123.0)
    selector = torch.tensor(int(latched in ("selector", "both")), dtype=torch.int32, device="cuda")
    estimator = torch.tensor(int(latched in ("estimator", "both")), dtype=torch.int32, device="cuda")
    torch.ops.CAT.batchnorm2d_input_adjoint_out(x.detach(), dy, weight, mean, invstd,
                                               selector, estimator, output)
    if latched == "none":
        torch.testing.assert_close(output, expected, rtol=1e-4, atol=1e-5)
    else:
        torch.testing.assert_close(output, torch.full_like(output, -123.0))


@pytest.mark.parametrize("operand", range(8))
def test_batchnorm_input_adjoint_rejects_cross_device_operand(operand: int) -> None:
    """Every tensor must share the input device before the native launch."""
    _load_native()
    if torch.cuda.device_count() < 2:
        pytest.skip("Two CUDA devices are required for the cross-device check.")
    x = torch.ones(2, 3, 2, 2, device="cuda:0")
    operands = [x, x.clone(), torch.ones(3, device="cuda:0"),
                torch.zeros(3, device="cuda:0"), torch.ones(3, device="cuda:0"),
                torch.zeros((), dtype=torch.int32, device="cuda:0"),
                torch.zeros((), dtype=torch.int32, device="cuda:0"),
                torch.full_like(x, -123.)]
    operands[operand] = operands[operand].to("cuda:1")
    with pytest.raises(RuntimeError, match="device"):
        torch.ops.CAT.batchnorm2d_input_adjoint_out(*operands)
    assert torch.all(operands[7] == -123.)


@pytest.mark.parametrize("alias", ["latches", "input_output"])
def test_batchnorm_input_adjoint_rejects_overlapping_storage(alias: str) -> None:
    """Reject aliased writable storage before any protected value changes."""
    _load_native()
    x = torch.ones(2, 3, 2, 2, device="cuda")
    selector = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator = selector if alias == "latches" else torch.zeros_like(selector)
    output = x if alias == "input_output" else torch.full_like(x, -123.)
    before = output.clone()
    with pytest.raises(RuntimeError, match="overlap"):
        torch.ops.CAT.batchnorm2d_input_adjoint_out(
            x, x.clone(), torch.ones(3, device="cuda"), torch.zeros(3, device="cuda"),
            torch.ones(3, device="cuda"), selector, estimator, output)
    assert torch.equal(output, before)
    assert selector.item() == 0 and estimator.item() == 0


@pytest.mark.parametrize(("operation", "name"), [
    ("conv", "conv2d_selected_output_channel_backward_values"),
    ("conv_all", "conv2d_all_active_selected_backward_values"),
    ("batchnorm", "batchnorm2d_selected_affine_backward_values"),
    ("linear_all", "linear_all_active_backward_values"),
    ("conv_input", "conv2d_input_adjoint_out"),
    ("conv_input_selected", "conv2d_selected_input_adjoint_out"),
    ("pool", "maxpool2d_adjoint_out"),
    ("pool_selected", "maxpool2d_selected_adjoint_out"),
])
def test_vision_backward_rejects_each_cross_device_operand(
    monkeypatch: pytest.MonkeyPatch, operation: str, name: str,
) -> None:
    """Check every tensor operand at each changed vision boundary."""
    _load_native()
    if torch.cuda.device_count() < 2:
        pytest.skip("Two CUDA devices are required for the cross-device check.")
    native = getattr(torch.ops.CAT, name)
    calls = []

    def check_devices(*args: object) -> object:
        """Try each operand on the other device before the real reference call."""
        calls.append(1)
        for index, operand in enumerate(args):
            if not isinstance(operand, torch.Tensor):
                continue
            moved = list(args)
            moved[index] = operand.to("cuda:1")
            with pytest.raises(RuntimeError, match="device"):
                native(*moved)
        return native(*args)

    monkeypatch.setattr(torch.ops.CAT, name, check_devices)
    test_vision_backward_latch_matrix_device(operation, "none")
    assert calls == [1]


@pytest.mark.parametrize("operation", ["conv", "batchnorm"])
@pytest.mark.parametrize("case", ["empty", "invalid_count", "overlap"])
def test_selected_vision_acquisition_count_and_overlap(operation: str, case: str) -> None:
    """Protect compact output for empty, invalid and overlapping selection metadata."""
    _load_native()
    inputs = torch.ones((2, 1, 2, 2), device="cuda")
    grad = torch.ones_like(inputs)
    indices = torch.full((3,), -1, dtype=torch.int64, device="cuda")
    count = torch.tensor(4 if case == "invalid_count" else 0, dtype=torch.int64, device="cuda")
    selector = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator = selector if case == "overlap" else torch.zeros_like(selector)
    output = torch.full((3,), -123., device="cuda")
    if operation == "conv":
        native = torch.ops.CAT.conv2d_selected_output_channel_backward_values
        args = (inputs, grad, indices, count, 2, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1,
                True, selector, estimator, output)
    else:
        native = torch.ops.CAT.batchnorm2d_selected_affine_backward_values
        args = (inputs, grad, torch.zeros(1, device="cuda"), torch.ones(1, device="cuda"),
                indices, count, 2, 0, 1, 1, selector, estimator, output)
    if case == "overlap":
        with pytest.raises(RuntimeError, match="overlap"):
            native(*args)
    else:
        native(*args)
    assert torch.all(output == -123.)
    assert selector.item() != 0 if case == "invalid_count" else selector.item() == 0
    assert estimator.item() == 0


@pytest.mark.parametrize("operation", ["conv", "conv_all", "batchnorm", "linear_all",
                                       "conv_input", "conv_input_selected", "pool", "pool_selected"])
@pytest.mark.parametrize("failure", ["none", "selector", "estimator", "both", "earlier"])
def test_vision_backward_latch_matrix_device(operation: str, failure: str) -> None:
    """Exercise native vision writers after both clear and failed root latches."""
    _load_native()
    selector = torch.tensor(int(failure in ("selector", "both")) * 7, dtype=torch.int32, device="cuda")
    estimator = torch.tensor(int(failure in ("estimator", "both")) * 11, dtype=torch.int32, device="cuda")
    if failure == "earlier":
        torch.ops.CAT.validate_exact_values_out(torch.tensor([float("nan")], device="cuda"),
                                              torch.tensor(1, dtype=torch.int64, device="cuda"),
                                              selector, estimator)
    x = torch.tensor([[[[1., 2.], [3., 4.]]]], device="cuda", requires_grad=True)
    weight = torch.tensor([[[[2.]]]], device="cuda", requires_grad=True)
    dy = torch.tensor([[[[1., 2.], [-1., 3.]]]], device="cuda")
    indices = torch.tensor([0, 1, -1], dtype=torch.int64, device="cuda")
    count = torch.tensor(2, dtype=torch.int64, device="cuda")
    if operation in ("conv", "conv_all"):
        output = torch.full((3,), -123., device="cuda")
        if operation == "conv":
            torch.ops.CAT.conv2d_selected_output_channel_backward_values(
                x.detach(), dy, indices, count, 2, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1,
                True, selector, estimator, output)
        else:
            torch.ops.CAT.conv2d_all_active_selected_backward_values(
                x.detach(), dy, weight.detach(), 2, 0, 1, 1, 1, 0, 0, 1, 1, 1,
                True, selector, estimator, output)
        expected = torch.stack(((x.detach() * dy).sum(), dy.sum()))
    elif operation == "batchnorm":
        output = torch.full((3,), -123., device="cuda")
        mean = x.detach().mean().reshape(1)
        invstd = torch.rsqrt(x.detach().var(unbiased=False) + 1e-5).reshape(1)
        torch.ops.CAT.batchnorm2d_selected_affine_backward_values(
            x.detach(), dy, mean, invstd, indices, count, 2, 0, 1, 1, selector, estimator, output)
        expected = torch.stack(((((x.detach() - mean) * invstd) * dy).sum(), dy.sum()))
    elif operation == "linear_all":
        output = torch.full((3,), -123., device="cuda")
        linear_x = x.detach().reshape(4, 1)
        linear_dy = dy.reshape(4, 1)
        torch.ops.CAT.linear_all_active_backward_values(linear_x, linear_dy, 2, 0, 1,
                                                        True, selector, estimator, output)
        expected = torch.stack(((linear_x * linear_dy).sum(), linear_dy.sum()))
    elif operation in ("conv_input", "conv_input_selected"):
        output = torch.full_like(x, -123.)
        if operation == "conv_input":
            torch.ops.CAT.conv2d_input_adjoint_out(dy, weight.detach(), 1, 1, 2, 2,
                                                   1, 1, 0, 0, 1, 1, 1, selector, estimator, output)
        else:
            channels = torch.tensor([0], dtype=torch.int64, device="cuda")
            torch.ops.CAT.conv2d_selected_input_adjoint_out(dy, weight.detach(), channels, 1, 1, 2, 2,
                                                            1, 1, 0, 0, 1, 1, 1, 1,
                                                            selector, estimator, output)
        expected = dy * weight.detach()
    else:
        output = torch.full_like(x, -123.)
        pooled, pool_indices = torch.nn.functional.max_pool2d(x, 2, return_indices=True)
        upstream = torch.ones_like(pooled)
        if operation == "pool":
            torch.ops.CAT.maxpool2d_adjoint_out(upstream, pool_indices, 1, 1, 2, 2, 2, 2, 2, 2,
                                               0, 0, selector, estimator, output)
        else:
            channels = torch.tensor([0], dtype=torch.int64, device="cuda")
            torch.ops.CAT.maxpool2d_selected_adjoint_out(upstream, pool_indices, channels, 1, 1, 2, 2,
                                                        2, 2, 2, 2, 0, 0, selector, estimator, output)
        expected, = torch.autograd.grad(pooled, x, upstream)
    if failure == "none":
        torch.testing.assert_close(output.flatten()[:expected.numel()], expected.flatten(), rtol=1e-5, atol=1e-6)
        assert torch.all(output.flatten()[expected.numel():] == -123.)
        assert selector.item() == 0 and estimator.item() == 0
    else:
        assert torch.all(output == -123.)
        assert estimator.item() == (11 if failure in ("estimator", "both") else 0)
        assert selector.item() == (7 if failure in ("selector", "both") else (0 if failure == "estimator" else selector.item()))
        if failure == "earlier":
            assert selector.item() != 0


def _counted_indices(selected: list[int], capacity: int) -> tuple[torch.Tensor, torch.Tensor]:
    indices = torch.zeros(capacity, dtype=torch.int64, device="cuda")
    indices[: len(selected)].copy_(torch.tensor(selected, dtype=torch.int64, device="cuda"))
    return indices, torch.tensor(len(selected), dtype=torch.int64, device="cuda")


def _cpp_function_body(source: str, name: str) -> str:
    match = re.search(rf"\bvoid\s+{re.escape(name)}\s*\(", source)
    assert match is not None, f"missing C++ body for {name}"
    brace = source.find("{", match.end())
    assert brace >= 0, f"missing C++ body opener for {name}"
    depth = 0
    for index in range(brace, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[brace : index + 1]
    raise AssertionError(f"missing C++ body closer for {name}")


def test_claim_bearing_cpp_bodies_are_launcher_glue_without_framework_fallback() -> None:
    source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in Path("src/cat/kernels/cpp").glob("exact_*.cpp")
    )
    for name in _CLAIM_BEARING_CPP_BODIES:
        body = _cpp_function_body(source, name)
        at_tokens = set(re.findall(r"\bat::(?:cuda::)?[A-Za-z_][A-Za-z_0-9]*", body))
        forbidden_at_tokens = at_tokens - _ALLOWED_CPP_AT_TOKENS
        assert not forbidden_at_tokens, f"{name} contains forbidden at:: tokens {sorted(forbidden_at_tokens)!r}"
        for token in _FORBIDDEN_CPP_BODY_METHOD_TOKENS:
            assert token not in body, f"{name} contains forbidden token {token!r}"


def test_cifar_native_exact_route_uses_compact_selected_operations() -> None:
    """The heterogeneous vision route writes selected values through native compact producers."""

    from experiments.workloads import cifar10

    source = inspect.getsource(cifar10._acquire_cifar10_native_exact)
    assert "torch.ops.CAT.conv2d_selected_output_channel_backward_values" in source
    assert "torch.ops.CAT.linear_selected_backward_values" in source
    assert "torch.autograd.grad" not in source
    assert "parameters_to_vector" not in source
    assert "full_gradient" not in source


def test_cifar_native_exact_route_does_not_materialise_a_full_parameter_gradient() -> None:
    """The mixed Conv2d/BatchNorm/Linear route consumes counted compact positions directly."""

    from experiments.workloads import cifar10

    source = inspect.getsource(cifar10._acquire_cifar10_native_exact)
    assert "active_indices: torch.Tensor" in source
    assert "active_count: torch.Tensor" in source
    assert "torch.ops.CAT" in source
    assert "torch.nn.utils.parameters_to_vector" not in source
    assert "torch.autograd.grad" not in source


def test_nonlinear_native_registration_presence() -> None:
    _load_native()
    require_registered_ops(
        (
            "linear_selected_backward_values",
            "conv2d_selected_output_channel_backward_values",
            "conv2d_input_adjoint_out",
            "conv2d_selected_input_adjoint_out",
            "maxpool2d_adjoint_out",
            "maxpool2d_selected_adjoint_out",
            "batchnorm2d_selected_affine_backward_values",
        )
    )


def test_selector_select_out_records_selected_mask_and_whole_unit_overshoot() -> None:
    _load_native()
    trainable = torch.arange(6, dtype=torch.int64, device="cuda")
    forced = torch.empty(0, dtype=torch.int64, device="cuda")
    candidates = torch.arange(6, dtype=torch.int64, device="cuda")
    candidate_unit_ids = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64, device="cuda")
    unit_offsets = torch.tensor([0, 3, 6], dtype=torch.int64, device="cuda")
    unit_indices = torch.arange(6, dtype=torch.int64, device="cuda")
    unit_costs = torch.tensor([3, 3], dtype=torch.int64, device="cuda")
    unit_strata = torch.full((2,), -1, dtype=torch.int64, device="cuda")
    parameter_starts = torch.tensor([0], dtype=torch.int64, device="cuda")
    parameter_stops = torch.tensor([6], dtype=torch.int64, device="cuda")
    variance = torch.tensor([1.0, 1.0, 1.0, 4.0, 4.0, 4.0], device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    active = torch.empty(6, dtype=torch.int64, device="cuda")
    dormant = torch.empty(6, dtype=torch.int64, device="cuda")
    active_count = torch.zeros((), dtype=torch.int64, device="cuda")
    dormant_count = torch.zeros((), dtype=torch.int64, device="cuda")
    unit_scores = torch.empty(2, dtype=torch.float64, device="cuda")
    unit_keys = torch.empty(2, dtype=torch.int64, device="cuda")
    unit_order = torch.empty(2, dtype=torch.int64, device="cuda")
    selected_unit_mask = torch.empty(2, dtype=torch.float32, device="cuda")
    operation_counts = torch.zeros(8, dtype=torch.int64, device="cuda")
    requested_variance_mass = torch.zeros((), dtype=torch.float64, device="cuda")
    selected_variance_mass = torch.zeros((), dtype=torch.float64, device="cuda")
    whole_unit_overshoot = torch.zeros((), dtype=torch.int64, device="cuda")
    active_parameter_descriptors = torch.zeros((1, 2), dtype=torch.int64, device="cuda")
    dormant_parameter_descriptors = torch.zeros((1, 2), dtype=torch.int64, device="cuda")
    active_owner_descriptors = torch.zeros((1, 2), dtype=torch.int64, device="cuda")
    dormant_owner_descriptors = torch.zeros((1, 2), dtype=torch.int64, device="cuda")
    active_forced_gradient_descriptors = torch.zeros((1, 2), dtype=torch.int64, device="cuda")
    dormant_forced_gradient_descriptors = torch.zeros((1, 2), dtype=torch.int64, device="cuda")
    active_exact_pack_descriptors = torch.zeros((1, 2), dtype=torch.int64, device="cuda")
    dormant_exact_pack_descriptors = torch.zeros((1, 2), dtype=torch.int64, device="cuda")
    active_schedule_digest_state = torch.zeros(4, dtype=torch.int64, device="cuda")
    scan_blocks = (candidates.numel() + 255) // 256
    scan_block_sums = torch.empty(scan_blocks, dtype=torch.int64, device="cuda")
    scan_block_offsets = torch.empty(scan_blocks, dtype=torch.int64, device="cuda")

    torch.ops.CAT.selector_select_out(
        trainable,
        forced,
        candidates,
        candidate_unit_ids,
        unit_offsets,
        unit_indices,
        unit_costs,
        unit_strata,
        parameter_starts,
        parameter_stops,
        variance,
        3,
        0,
        0,
        4,
        derive_seed(123, "selector", 0),
        0,
        fatal,
        torch.zeros((), dtype=torch.int32, device="cuda"),
        active,
        dormant,
        active_count,
        dormant_count,
        unit_scores,
        unit_keys,
        unit_order,
        selected_unit_mask,
        operation_counts,
        requested_variance_mass,
        selected_variance_mass,
        whole_unit_overshoot,
        active_parameter_descriptors,
        dormant_parameter_descriptors,
        active_owner_descriptors,
        dormant_owner_descriptors,
        active_forced_gradient_descriptors,
        dormant_forced_gradient_descriptors,
        active_exact_pack_descriptors,
        dormant_exact_pack_descriptors,
        active_schedule_digest_state,
        scan_block_sums,
        scan_block_offsets,
    )
    torch.cuda.synchronize()

    assert int(fatal.detach().cpu()) == 0
    assert selected_unit_mask.detach().cpu().tolist() == [1.0, 1.0]
    assert int(whole_unit_overshoot.detach().cpu().item()) == 2
    assert operation_counts.detach().cpu().tolist()[:5] == [2, 2, 2, 6, 0]
    assert active[: int(active_count.detach().cpu().item())].detach().cpu().tolist() == list(range(6))
    assert int(dormant_count.detach().cpu().item()) == 0
    assert active_parameter_descriptors.detach().cpu().tolist() == [[0, 6]]
    assert dormant_parameter_descriptors.detach().cpu().tolist() == [[0, 0]]
    assert active_owner_descriptors.detach().cpu().tolist() == [[0, 6]]
    assert dormant_owner_descriptors.detach().cpu().tolist() == [[0, 0]]
    assert active_forced_gradient_descriptors.detach().cpu().tolist() == [[0, 6]]
    assert dormant_forced_gradient_descriptors.detach().cpu().tolist() == [[0, 0]]
    assert active_exact_pack_descriptors.detach().cpu().tolist() == [[0, 6]]
    assert dormant_exact_pack_descriptors.detach().cpu().tolist() == [[0, 0]]


def test_exact_value_status_8_belongs_only_to_prepare_validation(repository_root) -> None:
    """The fixed finite-value validator owns status 8 while acquisition routes use other failures."""

    source = (repository_root / "src" / "cat" / "kernels" / "cuda" / "exact_acquisition.cu").read_text(
        encoding="utf-8"
    )
    validator_start = source.index("__global__ void validate_exact_values_kernel")
    validator = source[validator_start:source.index("}  // namespace cat::linear", validator_start)]
    assert "set_first_error(fatal_selector_status, 8)" in validator
    selected_start = source.index("void launch_linear_selected_row_backward_values")
    selected = source[selected_start:source.index("void launch_linear_full_row_backward_values", selected_start)]
    assert "set_first_error(fatal_selector_status, 8)" not in selected


def test_graph_acquisition_defers_nonfinite_detection_to_prepare_validation() -> None:
    """Native graph acquisition must leave non-finite exact values for status 8 validation."""

    _load_native()
    source = torch.tensor([[float("nan")]], dtype=torch.float32, device="cuda")
    upstream = torch.tensor([[1.0]], dtype=torch.float32, device="cuda")
    active, active_count = _active_indices([0], 2)
    values_out = torch.full((2,), 777.0, dtype=torch.float32, device="cuda")
    fatal_selector = torch.zeros((), dtype=torch.int32, device="cuda")
    fatal_estimator = torch.zeros((), dtype=torch.int32, device="cuda")

    torch.ops.CAT.attention_head_backward_values_out(
        source,
        upstream,
        active,
        active_count,
        2,
        0,
        1,
        1,
        1,
        True,
        fatal_selector,
        fatal_estimator,
        values_out,
    )
    torch.ops.CAT.validate_exact_values_out(
        values_out,
        active_count,
        fatal_selector,
        fatal_estimator,
    )
    torch.cuda.synchronize()

    assert int(fatal_selector.item()) == 8


def test_vision_compact_producers_partition_native_output() -> None:
    """Selected Linear values occupy counted positions rather than global offsets."""
    _load_native()
    source = torch.tensor([[1., 2., 3.], [4., 5., 6.]], device="cuda")
    upstream = torch.tensor([[2., 3.], [4., 5.]], device="cuda")
    active = torch.tensor([2, 7, -99, -99, -99, -99, -99, -99], device="cuda")
    count = torch.tensor(2, device="cuda")
    output = torch.full((8,), 77., device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    fatal_estimator = torch.zeros((), dtype=torch.int32, device="cuda")
    torch.ops.CAT.linear_selected_backward_values(source, upstream, active, count,
        8, 0, 6, 2, 3, True, fatal, fatal_estimator, output)
    torch.cuda.synchronize()
    assert fatal.item() == 0
    torch.testing.assert_close(output[:2], torch.tensor([30., 8.], device="cuda"))
    assert torch.all(output[2:] == 77.)


def test_generic_linear_selected_backward_values_matches_cuda_autograd() -> None:
    _load_native()
    generator = torch.Generator(device="cuda")
    generator.manual_seed(1234)
    batch, in_features, out_features = 5, 7, 4
    weight_start = 3
    bias_start = weight_start + out_features * in_features
    capacity = bias_start + out_features + 5
    input_tensor = torch.randn((batch, in_features), dtype=torch.float32, device="cuda", generator=generator)
    weight = torch.randn(
        (out_features, in_features),
        dtype=torch.float32,
        device="cuda",
        generator=generator,
        requires_grad=True,
    )
    bias = torch.randn(
        (out_features,),
        dtype=torch.float32,
        device="cuda",
        generator=generator,
        requires_grad=True,
    )
    upstream = torch.randn((batch, out_features), dtype=torch.float32, device="cuda", generator=generator)

    output = torch.nn.functional.linear(input_tensor, weight, bias)
    output.backward(upstream)
    reference = torch.full((capacity,), 777.0, dtype=torch.float32, device="cuda")
    reference[weight_start:bias_start].copy_(weight.grad.reshape(-1))
    reference[bias_start : bias_start + out_features].copy_(bias.grad)

    selected = [weight_start, weight_start + in_features + 2, bias_start + 3]
    active, active_count = _active_indices(selected, capacity)
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    fatal_estimator = torch.zeros((), dtype=torch.int32, device="cuda")
    values_out = torch.full((capacity,), 777.0, dtype=torch.float32, device="cuda")

    torch.ops.CAT.linear_selected_backward_values(
        input_tensor.detach(),
        upstream.contiguous(),
        active,
        active_count,
        capacity,
        weight_start,
        bias_start,
        out_features,
        in_features,
        True,
        fatal,
        fatal_estimator,
        values_out,
    )
    torch.cuda.synchronize()

    assert int(fatal.detach().cpu()) == 0
    torch.testing.assert_close(
        values_out.narrow(0, 0, len(selected)),
        reference.index_select(0, torch.tensor(selected, dtype=torch.int64, device="cuda")),
        rtol=1e-5,
        atol=1e-6,
    )
    assert torch.all(values_out[len(selected):] == 777.0)


def test_linear_selected_backward_values_preserves_small_sum_after_large_terms() -> None:
    """The native Linear acquisition must preserve a small residual after cancellation."""

    _load_native()
    input_tensor = torch.ones((34, 1), dtype=torch.float32, device="cuda")
    upstream = torch.ones((34, 1), dtype=torch.float32, device="cuda")
    upstream[0, 0] = 1.0e8
    upstream[-1, 0] = -1.0e8
    active, active_count = _active_indices([0], 2)
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    fatal_estimator = torch.zeros((), dtype=torch.int32, device="cuda")
    values_out = torch.full((2,), 777.0, dtype=torch.float32, device="cuda")

    torch.ops.CAT.linear_selected_backward_values(
        input_tensor,
        upstream,
        active,
        active_count,
        2,
        0,
        1,
        1,
        1,
        True,
        fatal,
        fatal_estimator,
        values_out,
    )
    torch.cuda.synchronize()

    assert int(fatal.detach().cpu()) == 0
    torch.testing.assert_close(values_out[0], torch.tensor(32.0, device="cuda"), rtol=0.0, atol=0.0)


def test_linear_all_active_backward_values_matches_dense_weight_and_preserves_bias_sum() -> None:
    """The weight uses dense GPU GEMM while native bias retains its accurate sum."""

    _load_native()
    input_tensor = torch.ones((34, 1), dtype=torch.float32, device="cuda")
    upstream = torch.ones((34, 1), dtype=torch.float32, device="cuda")
    upstream[0, 0] = 1.0e8
    upstream[-1, 0] = -1.0e8
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    values_out = torch.full((2,), 777.0, dtype=torch.float32, device="cuda")

    torch.ops.CAT.linear_all_active_backward_values(
        input_tensor,
        upstream,
        2,
        0,
        1,
        True,
        fatal,
        torch.zeros_like(fatal),
        values_out,
    )
    torch.cuda.synchronize()

    assert int(fatal.detach().cpu()) == 0
    torch.testing.assert_close(values_out[0], (upstream.T @ input_tensor)[0, 0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(values_out[1], torch.tensor(32.0, device="cuda"), rtol=0.0, atol=0.0)


def test_moe_all_active_expert_backward_values_uses_device_route_count() -> None:
    """The full expert producer ignores padded routed rows without reading the count on the host."""

    _load_native()
    inputs = torch.arange(20, dtype=torch.float32, device="cuda").reshape(5, 4)
    grad_output = torch.arange(15, dtype=torch.float32, device="cuda").reshape(5, 3)
    inputs[3:] = 1000.0
    grad_output[3:] = 2000.0
    route_count = torch.tensor(3, dtype=torch.int64, device="cuda")
    selector_status = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator_status = torch.zeros_like(selector_status)
    values = torch.full((12 + 3,), 777.0, dtype=torch.float32, device="cuda")

    torch.ops.CAT.moe_all_active_expert_backward_values_from_state_out(
        inputs, grad_output, route_count, values.numel(), 0, 12, 3, 4, True,
        selector_status, estimator_status, values,
    )
    torch.cuda.synchronize()

    assert selector_status.item() == 0
    assert estimator_status.item() == 0
    torch.testing.assert_close(values[:12].reshape(3, 4), grad_output[:3].T @ inputs[:3])
    torch.testing.assert_close(values[12:], grad_output[:3].sum(dim=0))


def test_linear_all_active_backward_values_matches_dense_classifier_weight() -> None:
    """Batch-two FP32 classifier weights match the independent GPU matrix reduction."""

    _load_native()
    torch.manual_seed(151)
    inputs = torch.randn((2, 512), dtype=torch.float32, device="cuda")
    grad_output = torch.randn((2, 10), dtype=torch.float32, device="cuda")
    weight_count = grad_output.size(1) * inputs.size(1)
    values = torch.full((weight_count + 10,), float("nan"), device="cuda")
    selector_status = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator_status = torch.zeros_like(selector_status)

    torch.ops.CAT.linear_all_active_backward_values(
        inputs, grad_output, values.numel(), 0, weight_count, True,
        selector_status, estimator_status, values,
    )
    torch.cuda.synchronize()

    assert selector_status.item() == 0
    assert estimator_status.item() == 0
    assert torch.equal(values[:weight_count].reshape(10, 512), grad_output.T @ inputs)
    torch.testing.assert_close(values[weight_count:], grad_output.sum(dim=0), rtol=1e-5, atol=1e-7)


def test_linear_all_active_backward_values_keeps_failed_output_unchanged() -> None:
    """Either device latch blocks compact writes after native Linear work."""

    _load_native()
    inputs = torch.ones((2, 3), device="cuda")
    grad_output = torch.ones((2, 2), device="cuda")
    for selector_code, estimator_code in ((17, 0), (0, 19)):
        selector_status = torch.tensor(selector_code, dtype=torch.int32, device="cuda")
        estimator_status = torch.tensor(estimator_code, dtype=torch.int32, device="cuda")
        values = torch.full((8,), 777.0, device="cuda")
        torch.ops.CAT.linear_all_active_backward_values(
            inputs, grad_output, 8, 0, 6, True,
            selector_status, estimator_status, values,
        )
        torch.cuda.synchronize()
        assert selector_status.item() == selector_code
        assert estimator_status.item() == estimator_code
        assert torch.all(values == 777.0)


def test_linear_all_active_backward_values_latches_nonfinite_inputs() -> None:
    """Either nonfinite Linear operand retains native error code 103."""

    _load_native()
    for bad_input in (True, False):
        inputs = torch.ones((2, 3), device="cuda")
        grad_output = torch.ones((2, 2), device="cuda")
        if bad_input:
            inputs[0, 0] = float("nan")
        else:
            grad_output[0, 0] = float("nan")
        selector_status = torch.zeros((), dtype=torch.int32, device="cuda")
        estimator_status = torch.zeros_like(selector_status)
        values = torch.full((8,), 777.0, device="cuda")
        torch.ops.CAT.linear_all_active_backward_values(
            inputs, grad_output, 8, 0, 6, True,
            selector_status, estimator_status, values,
        )
        torch.cuda.synchronize()
        assert selector_status.item() == 103
        assert estimator_status.item() == 0
        assert torch.all(values == 777.0)


@pytest.mark.parametrize("shape", ((2, 4, 8, 8), (2, 64, 32, 32)))
def test_batchnorm_all_active_affine_values_match_autograd_and_preserve_latches(
    shape: tuple[int, int, int, int],
) -> None:
    """Saved cuDNN statistics produce exact affine values in guarded CAT output."""

    _load_native()
    torch.manual_seed(153)
    inputs = torch.randn(shape, device="cuda")
    channels = shape[1]
    weight = torch.randn((channels,), device="cuda", requires_grad=True)
    bias = torch.randn((channels,), device="cuda", requires_grad=True)
    running_mean = torch.zeros((channels,), device="cuda")
    running_var = torch.ones((channels,), device="cuda")
    output, mean, invstd, reserve = torch.ops.aten.cudnn_batch_norm(
        inputs, weight, bias, running_mean, running_var, True, 0.1, 1e-5,
    )
    grad_output = torch.randn_like(output)
    expected_weight, expected_bias = torch.autograd.grad(
        output, (weight, bias), grad_output,
    )
    for selector_code, estimator_code in ((0, 0), (17, 0), (0, 19)):
        selector_status = torch.tensor(selector_code, dtype=torch.int32, device="cuda")
        estimator_status = torch.tensor(estimator_code, dtype=torch.int32, device="cuda")
        values = torch.full((2 * channels + 2,), 777.0, device="cuda")
        torch.ops.CAT.batchnorm2d_all_active_backward_values(
            inputs, grad_output, weight.detach(), mean, invstd, reserve,
            2 * channels + 2, 1, channels + 1, channels, 1e-5,
            selector_status, estimator_status, values,
        )
        torch.cuda.synchronize()
        assert selector_status.item() == selector_code
        assert estimator_status.item() == estimator_code
        if selector_code or estimator_code:
            assert torch.all(values == 777.0)
        else:
            torch.testing.assert_close(values[1:channels + 1], expected_weight, rtol=1e-5, atol=1e-7)
            torch.testing.assert_close(values[channels + 1:2 * channels + 1], expected_bias,
                                       rtol=1e-5, atol=1e-7)
            assert values[0].item() == values[2 * channels + 1].item() == 777.0


def test_conv2d_selected_output_channel_backward_values_matches_cuda_autograd() -> None:
    _load_native()
    generator = torch.Generator(device="cuda")
    generator.manual_seed(4321)
    conv = torch.nn.Conv2d(
        2,
        3,
        kernel_size=(3, 2),
        stride=(2, 1),
        padding=(1, 0),
        dilation=(1, 1),
        groups=1,
        bias=True,
    ).cuda()
    input_tensor = torch.randn((4, 2, 5, 4), dtype=torch.float32, device="cuda", generator=generator)
    upstream = torch.randn(
        (4, 3, 3, 3),
        dtype=torch.float32,
        device="cuda",
        generator=generator,
    )
    output = conv(input_tensor)
    assert output.shape == upstream.shape
    output.backward(upstream)

    weight_start = 11
    bias_start = weight_start + conv.weight.numel()
    capacity = bias_start + conv.bias.numel() + 7
    reference = torch.full((capacity,), -19.0, dtype=torch.float32, device="cuda")
    reference[weight_start:bias_start].copy_(conv.weight.grad.reshape(-1))
    reference[bias_start : bias_start + conv.bias.numel()].copy_(conv.bias.grad)
    selected = [
        weight_start,
        weight_start + 1,
        weight_start + 2,
        weight_start + conv.weight[1].numel() + 3,
        weight_start + conv.weight[1].numel() + 7,
        weight_start + 2 * conv.weight[1].numel() + 5,
        weight_start + 2 * conv.weight[1].numel() + 10,
        weight_start + conv.weight.numel() - 1,
        bias_start,
        bias_start + 1,
        bias_start + 2,
    ]
    active, active_count = _active_indices(selected, capacity)
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    values_out = torch.full((capacity,), -19.0, dtype=torch.float32, device="cuda")

    torch.ops.CAT.conv2d_selected_output_channel_backward_values(
        input_tensor.detach(),
        upstream.contiguous(),
        active,
        active_count,
        capacity,
        weight_start,
        bias_start,
        conv.out_channels,
        conv.kernel_size[0],
        conv.kernel_size[1],
        conv.stride[0],
        conv.stride[1],
        conv.padding[0],
        conv.padding[1],
        conv.dilation[0],
        conv.dilation[1],
        conv.groups,
        True,
        fatal,
        torch.zeros_like(fatal),
        values_out,
    )
    torch.cuda.synchronize()

    assert int(fatal.detach().cpu()) == 0
    selected_tensor = torch.tensor(selected, dtype=torch.int64, device="cuda")
    torch.testing.assert_close(
        values_out.narrow(0, 0, len(selected)),
        reference.index_select(0, selected_tensor),
        rtol=1e-5,
        atol=1e-6,
    )
    assert torch.all(values_out[len(selected):] == -19.0)


@pytest.mark.parametrize(
    ("conv_kwargs", "input_shape"),
    [
        ({"kernel_size": 3, "stride": 1, "padding": 1, "dilation": 1, "groups": 1}, (2, 4, 6, 5)),
        ({"kernel_size": (3, 2), "stride": (2, 1), "padding": (1, 0), "dilation": 1, "groups": 1}, (2, 4, 7, 5)),
        ({"kernel_size": 2, "stride": 1, "padding": 0, "dilation": 2, "groups": 1}, (2, 4, 6, 6)),
        ({"kernel_size": 3, "stride": 1, "padding": 1, "dilation": 1, "groups": 2}, (2, 4, 5, 5)),
    ],
)
def test_conv2d_input_adjoint_out_matches_cuda_autograd(
    conv_kwargs: dict[str, object],
    input_shape: tuple[int, int, int, int],
) -> None:
    """Conv2d input adjoint writes caller storage and matches CUDA autograd."""

    _load_native()
    generator = torch.Generator(device="cuda")
    generator.manual_seed(5432)
    conv = torch.nn.Conv2d(4, 6, bias=False, **conv_kwargs).cuda()
    input_tensor = torch.randn(input_shape, dtype=torch.float32, device="cuda", generator=generator, requires_grad=True)
    output = conv(input_tensor)
    upstream = torch.randn(output.shape, dtype=torch.float32, device="cuda", generator=generator)
    output.backward(upstream)
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    actual = torch.full(input_shape, -123.0, dtype=torch.float32, device="cuda")

    torch.ops.CAT.conv2d_input_adjoint_out(
        upstream.contiguous(),
        conv.weight.detach().contiguous(),
        input_shape[0],
        input_shape[1],
        input_shape[2],
        input_shape[3],
        conv.stride[0],
        conv.stride[1],
        conv.padding[0],
        conv.padding[1],
        conv.dilation[0],
        conv.dilation[1],
        conv.groups,
        fatal,
        torch.zeros_like(fatal),
        actual,
    )
    torch.cuda.synchronize()

    assert int(fatal.detach().cpu()) == 0
    torch.testing.assert_close(actual, input_tensor.grad, rtol=1e-5, atol=2e-7)


def test_conv2d_input_adjoint_out_preserves_small_sum_after_large_terms() -> None:
    """The native input adjoint must preserve a small residual after large terms cancel."""

    _load_native()
    weight = torch.ones((34, 1, 1, 1), dtype=torch.float32, device="cuda")
    upstream = torch.ones((1, 34, 1, 1), dtype=torch.float32, device="cuda")
    upstream[:, 0, 0, 0] = 1.0e8
    upstream[:, -1, 0, 0] = -1.0e8
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    actual = torch.full((1, 1, 1, 1), -123.0, dtype=torch.float32, device="cuda")

    torch.ops.CAT.conv2d_input_adjoint_out(
        upstream,
        weight,
        1,
        1,
        1,
        1,
        1,
        1,
        0,
        0,
        1,
        1,
        1,
        fatal,
        torch.zeros_like(fatal),
        actual,
    )
    torch.cuda.synchronize()

    assert int(fatal.detach().cpu()) == 0
    torch.testing.assert_close(actual, torch.full_like(actual, 32.0), rtol=0.0, atol=0.0)


def test_conv2d_all_active_backward_values_preserves_cat_native_cancellation() -> None:
    """The all-active CAT Conv2d operation must preserve cancellation residuals."""

    _load_native()
    input_tensor = torch.ones((34, 1, 1, 1), dtype=torch.float32, device="cuda")
    upstream = torch.ones((34, 34, 1, 1), dtype=torch.float32, device="cuda")
    upstream[0, 0, 0, 0] = 1.0e8
    upstream[-1, 0, 0, 0] = -1.0e8
    weight = torch.ones((34, 1, 1, 1), dtype=torch.float32, device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    values_out = torch.full((68,), 777.0, dtype=torch.float32, device="cuda")

    torch.ops.CAT.conv2d_all_active_selected_backward_values(
        input_tensor,
        upstream,
        weight,
        68,
        0,
        34,
        1,
        1,
        0,
        0,
        1,
        1,
        1,
        True,
        fatal,
        torch.zeros_like(fatal),
        values_out,
    )
    torch.cuda.synchronize()

    assert int(fatal.detach().cpu()) == 0
    torch.testing.assert_close(values_out[0], torch.tensor(32.0, device="cuda"), rtol=0.0, atol=0.0)
    torch.testing.assert_close(values_out[34], torch.tensor(32.0, device="cuda"), rtol=0.0, atol=0.0)


def test_conv2d_input_adjoint_out_rejects_bad_shape_and_device() -> None:
    """Conv2d input adjoint rejects unsupported tensor locations and geometry."""

    _load_native()
    grad_output = torch.randn((1, 2, 3, 3), dtype=torch.float32, device="cuda")
    weight = torch.randn((2, 1, 3, 3), dtype=torch.float32, device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    actual = torch.empty((1, 1, 5, 5), dtype=torch.float32, device="cuda")

    with pytest.raises(RuntimeError, match="CUDA tensor"):
        torch.ops.CAT.conv2d_input_adjoint_out(
            grad_output.cpu(),
            weight,
            1,
            1,
            5,
            5,
            1,
            1,
            0,
            0,
            1,
            1,
            1,
            fatal,
            torch.zeros_like(fatal),
            actual,
        )
    with pytest.raises(RuntimeError, match="input_adjoint_out shape mismatch"):
        torch.ops.CAT.conv2d_input_adjoint_out(
            grad_output,
            weight,
            1,
            1,
            6,
            5,
            1,
            1,
            0,
            0,
            1,
            1,
            1,
            fatal,
            torch.zeros_like(fatal),
            actual,
        )
    with pytest.raises(RuntimeError, match="grad_output has incorrect rank"):
        torch.ops.CAT.conv2d_input_adjoint_out(
            grad_output.reshape(1, 18),
            weight,
            1,
            1,
            5,
            5,
            1,
            1,
            0,
            0,
            1,
            1,
            1,
            fatal,
            torch.zeros_like(fatal),
            actual,
        )
    with pytest.raises(RuntimeError, match="grad_output has incorrect dtype"):
        torch.ops.CAT.conv2d_input_adjoint_out(
            grad_output.to(torch.float64),
            weight,
            1,
            1,
            5,
            5,
            1,
            1,
            0,
            0,
            1,
            1,
            1,
            fatal,
            torch.zeros_like(fatal),
            actual,
        )
    with pytest.raises(RuntimeError, match="weight grouped input channel mismatch"):
        torch.ops.CAT.conv2d_input_adjoint_out(
            grad_output,
            weight,
            1,
            2,
            5,
            5,
            1,
            1,
            0,
            0,
            1,
            1,
            1,
            fatal,
            torch.zeros_like(fatal),
            torch.empty((1, 2, 5, 5), dtype=torch.float32, device="cuda"),
        )
    with pytest.raises(RuntimeError, match="CUDA tensor"):
        torch.ops.CAT.conv2d_input_adjoint_out(
            grad_output,
            weight,
            1,
            1,
            5,
            5,
            1,
            1,
            0,
            0,
            1,
            1,
            1,
            fatal.cpu(),
            torch.zeros_like(fatal),
            actual,
        )
    with pytest.raises(RuntimeError, match="conv2d output spatial dimensions must be positive"):
        torch.ops.CAT.conv2d_input_adjoint_out(
            grad_output,
            torch.randn((2, 1, 9, 9), dtype=torch.float32, device="cuda"),
            1,
            1,
            2,
            2,
            1,
            1,
            0,
            0,
            1,
            1,
            1,
            fatal,
            torch.zeros_like(fatal),
            torch.empty((1, 1, 2, 2), dtype=torch.float32, device="cuda"),
        )


@pytest.mark.parametrize(
    ("kernel_size", "stride", "padding", "input_tensor"),
    [
        (
            2,
            2,
            0,
            torch.tensor(
                [[[[1.0, 2.0, 0.0, 3.0], [4.0, 8.0, 1.0, 5.0], [2.0, 3.0, 9.0, 1.0], [0.0, 7.0, 6.0, 4.0]]]],
                dtype=torch.float32,
            ),
        ),
        (
            2,
            1,
            0,
            torch.tensor(
                [[[[1.0, 1.0, 1.0], [1.0, 5.0, 1.0], [1.0, 1.0, 1.0]]]],
                dtype=torch.float32,
            ),
        ),
    ],
)
def test_maxpool2d_adjoint_out_matches_cuda_autograd(
    kernel_size: int,
    stride: int,
    padding: int,
    input_tensor: torch.Tensor,
) -> None:
    """MaxPool2d adjoint writes caller storage and matches CUDA autograd."""

    _load_native()
    input_cuda = input_tensor.cuda().requires_grad_(True)
    pooled, indices = torch.nn.functional.max_pool2d(
        input_cuda,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        return_indices=True,
    )
    upstream = torch.arange(
        1,
        pooled.numel() + 1,
        dtype=torch.float32,
        device="cuda",
    ).reshape_as(pooled)
    pooled.backward(upstream)
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    actual = torch.full_like(input_cuda, -17.0)
    pointer = actual.data_ptr()

    torch.ops.CAT.maxpool2d_adjoint_out(
        upstream.contiguous(),
        indices.contiguous(),
        input_cuda.size(0),
        input_cuda.size(1),
        input_cuda.size(2),
        input_cuda.size(3),
        kernel_size,
        kernel_size,
        stride,
        stride,
        padding,
        padding,
        fatal,
        torch.zeros_like(fatal),
        actual,
    )
    torch.cuda.synchronize()

    assert actual.data_ptr() == pointer
    assert int(fatal.detach().cpu()) == 0
    torch.testing.assert_close(actual, input_cuda.grad, rtol=1e-5, atol=1e-6)
    assert torch.all(actual[input_cuda.grad == 0] == 0)


def test_maxpool2d_adjoint_out_rejects_bad_inputs() -> None:
    """MaxPool2d adjoint rejects unsupported tensors and bad descriptors."""

    _load_native()
    grad_output = torch.ones((1, 1, 2, 2), dtype=torch.float32, device="cuda")
    indices = torch.tensor([[[[0, 1], [2, 3]]]], dtype=torch.int64, device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    actual = torch.empty((1, 1, 4, 4), dtype=torch.float32, device="cuda")

    with pytest.raises(RuntimeError, match="grad_output has incorrect rank"):
        torch.ops.CAT.maxpool2d_adjoint_out(
            grad_output.reshape(1, 4),
            indices,
            1,
            1,
            4,
            4,
            2,
            2,
            2,
            2,
            0,
            0,
            fatal,
            torch.zeros_like(fatal),
            actual,
        )
    with pytest.raises(RuntimeError, match="grad_output has incorrect dtype"):
        torch.ops.CAT.maxpool2d_adjoint_out(
            grad_output.to(torch.float64),
            indices,
            1,
            1,
            4,
            4,
            2,
            2,
            2,
            2,
            0,
            0,
            fatal,
            torch.zeros_like(fatal),
            actual,
        )
    with pytest.raises(RuntimeError, match="indices has incorrect dtype"):
        torch.ops.CAT.maxpool2d_adjoint_out(
            grad_output,
            indices.to(torch.int32),
            1,
            1,
            4,
            4,
            2,
            2,
            2,
            2,
            0,
            0,
            fatal,
            torch.zeros_like(fatal),
            actual,
        )
    with pytest.raises(RuntimeError, match="CUDA tensor"):
        torch.ops.CAT.maxpool2d_adjoint_out(
            grad_output.cpu(),
            indices,
            1,
            1,
            4,
            4,
            2,
            2,
            2,
            2,
            0,
            0,
            fatal,
            torch.zeros_like(fatal),
            actual,
        )
    with pytest.raises(RuntimeError, match="maxpool2d adjoint output shape mismatch"):
        torch.ops.CAT.maxpool2d_adjoint_out(
            grad_output,
            indices,
            1,
            1,
            5,
            4,
            2,
            2,
            2,
            2,
            0,
            0,
            fatal,
            torch.zeros_like(fatal),
            actual,
        )

    bad_indices = indices.clone()
    bad_indices[0, 0, 0, 0] = 16
    torch.ops.CAT.maxpool2d_adjoint_out(
        grad_output,
        bad_indices,
        1,
        1,
        4,
        4,
        2,
        2,
        2,
        2,
        0,
        0,
        fatal,
        torch.zeros_like(fatal),
        actual,
    )
    torch.cuda.synchronize()

    assert int(fatal.detach().cpu()) != 0


def test_conv2d_selected_input_adjoint_out_matches_dense_reference() -> None:
    """Selected compact output channels produce the full input adjoint."""

    _load_native()
    generator = torch.Generator(device="cuda")
    generator.manual_seed(9123)
    input_shape = (1, 3, 5, 5)
    selected = torch.tensor([1, 5], dtype=torch.int64, device="cuda")
    weight_selected = torch.randn((2, 3, 3, 3), device="cuda", generator=generator)
    grad_selected = torch.randn((1, 2, 5, 5), device="cuda", generator=generator)
    dense_weight = torch.zeros((6, 3, 3, 3), device="cuda")
    dense_weight.index_copy_(0, selected, weight_selected)
    dense_grad = torch.zeros((1, 6, 5, 5), device="cuda")
    dense_grad.index_copy_(1, selected, grad_selected)
    reference = torch.nn.grad.conv2d_input(
        input_shape,
        dense_weight,
        dense_grad,
        padding=1,
    )
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    actual = torch.full(input_shape, -23.0, device="cuda")
    pointer = actual.data_ptr()
    torch.ops.CAT.conv2d_selected_input_adjoint_out(
        grad_selected,
        weight_selected,
        selected,
        1,
        3,
        5,
        5,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        6,
        fatal,
        torch.zeros_like(fatal),
        actual,
    )
    torch.cuda.synchronize()
    assert actual.data_ptr() == pointer
    assert int(fatal.detach().cpu()) == 0
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)


def test_conv2d_selected_input_adjoint_out_preserves_small_sum_after_large_terms() -> None:
    """The selected input adjoint must preserve a small residual after cancellation."""

    _load_native()
    selected = torch.arange(34, dtype=torch.int64, device="cuda")
    weight_selected = torch.ones((34, 1, 1, 1), dtype=torch.float32, device="cuda")
    grad_selected = torch.ones((1, 34, 1, 1), dtype=torch.float32, device="cuda")
    grad_selected[:, 0, 0, 0] = 1.0e8
    grad_selected[:, -1, 0, 0] = -1.0e8
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    actual = torch.full((1, 1, 1, 1), -123.0, dtype=torch.float32, device="cuda")

    torch.ops.CAT.conv2d_selected_input_adjoint_out(
        grad_selected,
        weight_selected,
        selected,
        1,
        1,
        1,
        1,
        1,
        1,
        0,
        0,
        1,
        1,
        1,
        34,
        fatal,
        torch.zeros_like(fatal),
        actual,
    )
    torch.cuda.synchronize()

    assert int(fatal.detach().cpu()) == 0
    torch.testing.assert_close(actual, torch.full_like(actual, 32.0), rtol=0.0, atol=0.0)


def test_attention_head_backward_values_preserves_small_sum_after_large_terms() -> None:
    """The shared Transformer graph acquisition must preserve cancellation residuals."""

    _load_native()
    input_tensor = torch.ones((34, 1), dtype=torch.float32, device="cuda")
    upstream = torch.ones((34, 1), dtype=torch.float32, device="cuda")
    upstream[0, 0] = 1.0e8
    upstream[-1, 0] = -1.0e8
    active = torch.zeros(1, dtype=torch.int64, device="cuda")
    active_count = torch.ones((), dtype=torch.int64, device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    values_out = torch.full((2,), 777.0, dtype=torch.float32, device="cuda")

    torch.ops.CAT.attention_head_backward_values_out(
        input_tensor,
        upstream,
        active,
        active_count,
        2,
        0,
        1,
        1,
        1,
        True,
        fatal,
        torch.zeros((), dtype=torch.int32, device="cuda"),
        values_out,
    )
    torch.cuda.synchronize()

    assert int(fatal.detach().cpu()) == 0
    torch.testing.assert_close(values_out[0], torch.tensor(32.0, device="cuda"), rtol=0.0, atol=0.0)


def test_maxpool2d_selected_adjoint_out_matches_scatter_reference() -> None:
    """Selected pooling planes scatter saved indices into caller-provided storage."""

    _load_native()
    generator = torch.Generator(device="cuda")
    generator.manual_seed(9124)
    input_tensor = torch.randn((1, 4, 4, 4), device="cuda", generator=generator)
    pooled, indices = torch.nn.functional.max_pool2d(input_tensor, 2, 2, return_indices=True)
    selected = torch.tensor([1, 3], dtype=torch.int64, device="cuda")
    grad_selected = torch.randn((1, 2, 2, 2), device="cuda", generator=generator)
    indices_selected = indices.index_select(1, selected)
    reference = torch.zeros_like(input_tensor)
    reference_flat = reference.view(1, -1)
    plane = input_tensor.shape[-2] * input_tensor.shape[-1]
    selected_flat = selected.view(1, 2, 1).expand_as(indices_selected.view(1, 2, -1))
    linear_indices = selected_flat * plane + indices_selected.view(1, 2, -1)
    reference_flat.scatter_add_(1, linear_indices.reshape(1, -1), grad_selected.reshape(1, -1))
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    actual = torch.full_like(input_tensor, -29.0)
    pointer = actual.data_ptr()
    torch.ops.CAT.maxpool2d_selected_adjoint_out(
        grad_selected,
        indices_selected,
        selected,
        1,
        4,
        4,
        4,
        2,
        2,
        2,
        2,
        0,
        0,
        fatal,
        torch.zeros_like(fatal),
        actual,
    )
    torch.cuda.synchronize()
    assert actual.data_ptr() == pointer
    assert int(fatal.detach().cpu()) == 0
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("operation", ["conv", "pool"])
def test_selected_adjoint_zero_selection_clears_output(operation: str) -> None:
    """A valid empty selection writes a complete zero output without a zero grid launch."""

    _load_native()
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    if operation == "conv":
        selected = torch.empty((0,), dtype=torch.int64, device="cuda")
        grad = torch.empty((1, 0, 5, 5), dtype=torch.float32, device="cuda")
        weight = torch.empty((0, 3, 3, 3), dtype=torch.float32, device="cuda")
        actual = torch.full((1, 3, 5, 5), -7.0, device="cuda")
        torch.ops.CAT.conv2d_selected_input_adjoint_out(
            grad, weight, selected, 1, 3, 5, 5, 1, 1, 1, 1, 1, 1, 1, 6, fatal, torch.zeros_like(fatal),  actual
        )
    else:
        selected = torch.empty((0,), dtype=torch.int64, device="cuda")
        grad = torch.empty((1, 0, 2, 2), dtype=torch.float32, device="cuda")
        indices = torch.empty((1, 0, 2, 2), dtype=torch.int64, device="cuda")
        actual = torch.full((1, 4, 4, 4), -7.0, device="cuda")
        torch.ops.CAT.maxpool2d_selected_adjoint_out(
            grad, indices, selected, 1, 4, 4, 4, 2, 2, 2, 2, 0, 0, fatal, torch.zeros_like(fatal),  actual
        )
    torch.cuda.synchronize()
    assert int(fatal.detach().cpu()) == 0
    assert torch.count_nonzero(actual).item() == 0


@pytest.mark.parametrize("operation", ["conv", "pool"])
@pytest.mark.parametrize("bad_selection", [[1, 1], [3, 1], [8]])
def test_selected_adjoint_invalid_selection_preserves_poison(operation: str, bad_selection: list[int]) -> None:
    """Duplicate, unsorted and out-of-range channels set fatal status before writes."""

    _load_native()
    selected = torch.tensor(bad_selection, dtype=torch.int64, device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    if operation == "conv":
        grad = torch.ones((1, len(bad_selection), 5, 5), device="cuda")
        weight = torch.ones((len(bad_selection), 3, 3, 3), device="cuda")
        actual = torch.full((1, 3, 5, 5), -41.0, device="cuda")
        torch.ops.CAT.conv2d_selected_input_adjoint_out(
            grad, weight, selected, 1, 3, 5, 5, 1, 1, 1, 1, 1, 1, 1, 6, fatal, torch.zeros_like(fatal),  actual
        )
    else:
        grad = torch.ones((1, len(bad_selection), 2, 2), device="cuda")
        indices = torch.zeros((1, len(bad_selection), 2, 2), dtype=torch.int64, device="cuda")
        actual = torch.full((1, 4, 4, 4), -41.0, device="cuda")
        torch.ops.CAT.maxpool2d_selected_adjoint_out(
            grad, indices, selected, 1, 4, 4, 4, 2, 2, 2, 2, 0, 0, fatal, torch.zeros_like(fatal),  actual
        )
    torch.cuda.synchronize()
    assert int(fatal.detach().cpu()) != 0
    assert torch.all(actual == -41.0)


def test_maxpool2d_selected_adjoint_out_invalid_index_preserves_poison() -> None:
    _load_native()
    selected = torch.tensor([1, 3], dtype=torch.int64, device="cuda")
    grad = torch.ones((1, 2, 2, 2), device="cuda")
    indices = torch.zeros((1, 2, 2, 2), dtype=torch.int64, device="cuda")
    indices[0, 1, 1, 1] = 16
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    actual = torch.full((1, 4, 4, 4), -43.0, device="cuda")
    torch.ops.CAT.maxpool2d_selected_adjoint_out(
        grad, indices, selected, 1, 4, 4, 4, 2, 2, 2, 2, 0, 0, fatal, torch.zeros_like(fatal),  actual
    )
    torch.cuda.synchronize()
    assert int(fatal.detach().cpu()) != 0
    assert torch.all(actual == -43.0)


@pytest.mark.parametrize("operation", ["conv", "pool"])
def test_selected_adjoint_preset_fatal_is_sticky_noop(operation: str) -> None:
    _load_native()
    fatal = torch.tensor(77, dtype=torch.int32, device="cuda")
    if operation == "conv":
        selected = torch.tensor([1], dtype=torch.int64, device="cuda")
        grad = torch.ones((1, 1, 5, 5), device="cuda")
        weight = torch.ones((1, 3, 3, 3), device="cuda")
        actual = torch.full((1, 3, 5, 5), -47.0, device="cuda")
        torch.ops.CAT.conv2d_selected_input_adjoint_out(
            grad, weight, selected, 1, 3, 5, 5, 1, 1, 1, 1, 1, 1, 1, 6, fatal, torch.zeros_like(fatal),  actual
        )
    else:
        selected = torch.tensor([1], dtype=torch.int64, device="cuda")
        grad = torch.ones((1, 1, 2, 2), device="cuda")
        indices = torch.zeros((1, 1, 2, 2), dtype=torch.int64, device="cuda")
        actual = torch.full((1, 4, 4, 4), -47.0, device="cuda")
        torch.ops.CAT.maxpool2d_selected_adjoint_out(
            grad, indices, selected, 1, 4, 4, 4, 2, 2, 2, 2, 0, 0, fatal, torch.zeros_like(fatal),  actual
        )
    torch.cuda.synchronize()
    assert int(fatal.detach().cpu()) == 77
    assert torch.all(actual == -47.0)


def test_selected_adjoint_dispatch_rejects_host_or_transformed_inputs() -> None:
    """Selected dispatch validates ownership and layout before launching CUDA work."""

    convolution_source = Path("src/cat/kernels/cpp/exact_convolution.cpp").read_text(encoding="utf-8")
    pooling_source = Path("src/cat/kernels/cpp/exact_pooling.cpp").read_text(encoding="utf-8")
    conv_body = _cpp_function_body(convolution_source, "conv2d_selected_input_adjoint_out")
    pool_body = _cpp_function_body(pooling_source, "maxpool2d_selected_adjoint_out")
    for body, tensors in (
        (conv_body, ("grad_output_selected", "weight_selected", "selected_channels", "fatal_selector_status", "output")),
        (pool_body, ("grad_output_selected", "indices_selected", "selected_channels", "fatal_selector_status", "output")),
    ):
        for tensor in tensors:
            assert f'require_cuda_contiguous({tensor},' in body
            assert f'require_same_device(grad_output_selected, {tensor}, "{tensor}")' in body or tensor == "grad_output_selected"
    assert "conv2d_selected_input_adjoint_out" in convolution_source
    assert "maxpool2d_selected_adjoint_out" in pooling_source
    assert ".cpu(" not in conv_body and ".cpu(" not in pool_body
    assert ".to(" not in conv_body and ".to(" not in pool_body


def test_transformer_and_moe_dispatchers_validate_before_launch() -> None:
    """Transformer and MoE native launches enforce all static input contracts first."""

    source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in Path("src/cat/kernels/cpp").glob("exact_*.cpp")
    )
    shared_validation = _cpp_function_body(source, "validate_selected_graph_inputs")
    moe_body = _cpp_function_body(source, "moe_active_expert_backward_values_from_state_out")
    for body in (shared_validation, moe_body):
        assert "require_cuda_contiguous" in body or "require_graph_operand" in body
        if body is moe_body:
            assert "require_parameter_spans(coordinate_count" in body
            assert "values_out.numel() >= active_indices.numel()" in body
            assert "require_scalar(route_count" in body
            assert "require_scalar(fatal_estimator_status" in body
        else:
            assert "require_parameter_spans(coordinate_count" in body
            assert "values_out.numel() >= active_indices.numel()" in body
        assert "require_same_device" in body
        assert "require_no_overlap" in body or "require_mutable_disjoint" in body
        launch_name = "launch_moe_active_expert_backward_values_from_state_out" if body is moe_body else ""
        if launch_name:
            assert body.index("require_same_device") < body.index(launch_name)
    for name in ("attention_head_backward_values_out", "ffn_block_backward_values_out"):
        body = _cpp_function_body(source, name)
        assert "validate_selected_graph_inputs" in body
        assert "require_mutable_disjoint" in body
        assert body.index("require_mutable_disjoint") < body.index("launch_")


def test_channel_ordinal_counter_uses_unsigned_cuda_atomic_storage() -> None:
    """Keep the public int64 count ABI while using unsigned CUDA atomics."""

    source = Path("src/cat/kernels/cuda/exact_acquisition.cu").read_text(encoding="utf-8")
    kernel_start = source.index("__global__ void conv_out_channel_ordinals_kernel")
    launch_start = source.index("void launch_conv_out_channel_ordinals_from_parameter_map_out")
    kernel = source[kernel_start:launch_start]
    launch = source[launch_start:source.index("}  // namespace cat::convolution", launch_start)]
    assert "unsigned long long* output_count" in kernel
    assert "*output_count = 0ULL" in kernel
    assert "atomicAdd(output_count, 1ULL)" in kernel
    assert "reinterpret_cast<unsigned long long*>(selected_channel_count.data_ptr<int64_t>())" in launch


def test_all_active_native_launches_cover_each_parameter_span() -> None:
    """All-active CAT kernels must not serialise the whole model behind a 65,535-block cap."""

    source = Path("src/cat/kernels/cuda/exact_acquisition.cu").read_text(encoding="utf-8")
    linear_start = source.index("void launch_linear_all_active_bias_and_validate")
    linear_body = source[linear_start : source.index("\n}", linear_start) + 2]
    assert "extent = std::max(input.numel(), grad_output.numel())" in linear_body
    for launch_name in ("launch_conv2d_all_active_backward_values",):
        start = source.index(f"void {launch_name}")
        body = source[start : source.index("\n}", start) + 2]
        assert "work_start" in body
        assert "work_stop" in body
        assert "std::min(coordinate_count, static_cast<int64_t>(65535))" not in body



@pytest.mark.parametrize("selected_offsets", [(0, 2), (5,), (0, 2, 5)])
def test_batchnorm2d_selected_affine_backward_values_matches_cuda_autograd(
        selected_offsets: tuple[int, ...]) -> None:
    _load_native()
    generator = torch.Generator(device="cuda")
    generator.manual_seed(5678)
    channels = 4
    input_tensor = torch.randn((3, channels, 5, 2), dtype=torch.float32, device="cuda", generator=generator)
    weight = torch.randn((channels,), dtype=torch.float32, device="cuda", generator=generator, requires_grad=True)
    bias = torch.randn((channels,), dtype=torch.float32, device="cuda", generator=generator, requires_grad=True)
    upstream = torch.randn(input_tensor.shape, dtype=torch.float32, device="cuda", generator=generator)
    running_mean = torch.zeros(channels, dtype=torch.float32, device="cuda")
    running_var = torch.ones(channels, dtype=torch.float32, device="cuda")

    output = torch.nn.functional.batch_norm(
        input_tensor,
        running_mean,
        running_var,
        weight,
        bias,
        training=True,
        momentum=0.1,
        eps=1e-5,
    )
    output.backward(upstream)
    mean = input_tensor.mean(dim=(0, 2, 3), keepdim=True)
    variance = input_tensor.var(dim=(0, 2, 3), unbiased=False, keepdim=True)
    invstd = torch.rsqrt(variance + 1e-5).reshape(-1).contiguous()

    weight_start = 2
    bias_start = weight_start + channels
    capacity = bias_start + channels + 3
    reference = torch.full((capacity,), 41.0, dtype=torch.float32, device="cuda")
    reference[weight_start:bias_start].copy_(weight.grad)
    reference[bias_start : bias_start + channels].copy_(bias.grad)
    selected = sorted(
        (
            *(weight_start + offset for offset in selected_offsets),
            *(bias_start + offset for offset in selected_offsets),
        )
    )
    active, active_count = _active_indices(selected, capacity)
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    fatal_estimator = torch.zeros((), dtype=torch.int32, device="cuda")
    values_out = torch.full((capacity,), 41.0, dtype=torch.float32, device="cuda")

    torch.ops.CAT.batchnorm2d_selected_affine_backward_values(
        input_tensor.contiguous(),
        upstream.contiguous(),
        mean.reshape(-1).contiguous(),
        invstd,
        active,
        active_count,
        capacity,
        weight_start,
        bias_start,
        channels,
        fatal,
        fatal_estimator,
        values_out,
    )
    torch.cuda.synchronize()

    assert int(fatal.detach().cpu()) == 0
    selected_tensor = torch.tensor(selected, dtype=torch.int64, device="cuda")
    torch.testing.assert_close(
        values_out.narrow(0, 0, len(selected)),
        reference.index_select(0, selected_tensor),
        rtol=1e-5,
        atol=1e-7,
    )
    assert torch.all(values_out[len(selected):] == 41.0)


def test_nonlinear_native_acquisition_rejects_cpu_inputs() -> None:
    _load_native()
    input_tensor = torch.randn((1, 1, 3, 3), dtype=torch.float32, device="cuda")
    grad_output = torch.randn((1, 1, 3, 3), dtype=torch.float32, device="cuda")
    active, active_count = _active_indices([0], 4)
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    values_out = torch.zeros(4, dtype=torch.float32, device="cuda")

    with pytest.raises(RuntimeError, match="CUDA tensor"):
        torch.ops.CAT.conv2d_selected_output_channel_backward_values(
            input_tensor.cpu(),
            grad_output,
            active,
            active_count,
            int(values_out.numel()),
            0,
            9,
            1,
            3,
            3,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            True,
            fatal,
            torch.zeros_like(fatal),
            values_out,
        )


def test_conv2d_selected_output_channel_backward_values_rejects_impossible_geometry() -> None:
    _load_native()
    input_tensor = torch.randn((1, 1, 2, 2), dtype=torch.float32, device="cuda")
    grad_output = torch.randn((1, 1, 1, 1), dtype=torch.float32, device="cuda")
    active, active_count = _active_indices([0], 1)
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    values_out = torch.zeros(1, dtype=torch.float32, device="cuda")

    with pytest.raises(RuntimeError, match="conv2d output spatial dimensions must be positive"):
        torch.ops.CAT.conv2d_selected_output_channel_backward_values(
            input_tensor,
            grad_output,
            active,
            active_count,
            int(values_out.numel()),
            0,
            1,
            1,
            5,
            5,
            1,
            1,
            0,
            0,
            1,
            1,
            1,
            False,
            fatal,
            torch.zeros_like(fatal),
            values_out,
        )


def test_conv2d_selected_output_channel_backward_values_rejects_grad_output_spatial_mismatch() -> None:
    _load_native()
    input_tensor = torch.randn((1, 1, 5, 5), dtype=torch.float32, device="cuda")
    grad_output = torch.randn((1, 1, 4, 3), dtype=torch.float32, device="cuda")
    active, active_count = _active_indices([0], 9)
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    values_out = torch.full((9,), -3.0, dtype=torch.float32, device="cuda")

    with pytest.raises(RuntimeError, match="grad_output spatial shape mismatch"):
        torch.ops.CAT.conv2d_selected_output_channel_backward_values(
            input_tensor,
            grad_output,
            active,
            active_count,
            int(values_out.numel()),
            0,
            9,
            1,
            3,
            3,
            1,
            1,
            0,
            0,
            1,
            1,
            1,
            True,
            fatal,
            torch.zeros_like(fatal),
            values_out,
        )
    assert torch.all(values_out == -3.0)


def test_linear_selected_backward_values_rejects_malformed_descriptor() -> None:
    _load_native()
    input_tensor = torch.randn((2, 3), dtype=torch.float32, device="cuda")
    grad_output = torch.randn((2, 2), dtype=torch.float32, device="cuda")
    active, active_count = _active_indices([0], 8)
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    fatal_estimator = torch.zeros((), dtype=torch.int32, device="cuda")
    values_out = torch.zeros(8, dtype=torch.float32, device="cuda")

    with pytest.raises(RuntimeError, match="input feature count mismatch"):
        torch.ops.CAT.linear_selected_backward_values(
            input_tensor,
            grad_output,
            active,
            active_count,
            int(values_out.numel()),
            0,
            8,
            2,
            4,
            False,
            fatal,
            fatal_estimator,
            values_out,
        )


def test_batchnorm2d_selected_affine_backward_values_rejects_malformed_descriptor() -> None:
    _load_native()
    normalized_input = torch.randn((2, 3, 4, 4), dtype=torch.float32, device="cuda")
    grad_output = torch.randn((2, 3, 4, 4), dtype=torch.float32, device="cuda")
    active, active_count = _active_indices([0], 6)
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    values_out = torch.zeros(6, dtype=torch.float32, device="cuda")

    with pytest.raises(RuntimeError, match="channel count mismatch"):
        torch.ops.CAT.batchnorm2d_selected_affine_backward_values(
            normalized_input,
            grad_output,
            torch.zeros(3, dtype=torch.float32, device="cuda"),
            torch.ones(3, dtype=torch.float32, device="cuda"),
            active,
            active_count,
            int(values_out.numel()),
            0,
            3,
            4,
            fatal,
            torch.zeros_like(fatal),
            values_out,
        )
