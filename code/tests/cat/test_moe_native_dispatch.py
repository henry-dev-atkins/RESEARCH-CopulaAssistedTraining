"""CUDA tests for fixed-capacity native MoE expert dispatch."""

from __future__ import annotations

import os

import pytest
import torch

from cat.kernels.build import ensure_lowrank_extension_loaded


def _splitmix64(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
    return (value ^ (value >> 31)) & ((1 << 64) - 1)


@pytest.mark.cuda
def test_moe_expert_dispatch_matches_reference_and_preserves_unused_suffix() -> None:
    """Native dispatch matches one expert and preserves untouched workspace rows."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    ensure_lowrank_extension_loaded(".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"))
    device = torch.device("cuda")
    tokens, input_width, hidden_width, capacity = 4, 3, 5, 6
    generator = torch.Generator(device=device).manual_seed(17)
    input_value = torch.randn((tokens, input_width), generator=generator, device=device)
    positions = torch.tensor([0, 2, 1, -9, -9, -9], device=device, dtype=torch.long)
    ranks = torch.tensor([0, 1, 0, -9, -9, -9], device=device, dtype=torch.long)
    route_count = torch.tensor(3, device=device, dtype=torch.long)
    route_weights = torch.softmax(torch.randn((tokens, 2), generator=generator, device=device), dim=1)
    linear1_weight = torch.randn((hidden_width, input_width), generator=generator, device=device)
    linear1_bias = torch.randn(hidden_width, generator=generator, device=device)
    linear2_weight = torch.randn((input_width, hidden_width), generator=generator, device=device)
    linear2_bias = torch.randn(input_width, generator=generator, device=device)
    probability = 0.1
    seed = 123
    fatal_status = torch.zeros((), dtype=torch.int32, device=device)
    input_out = torch.full((capacity, input_width), 91.0, device=device)
    pre_gelu = torch.full((capacity, hidden_width), 91.0, device=device)
    mask = torch.full((capacity, hidden_width), 7, dtype=torch.uint8, device=device)
    dropped = torch.full((capacity, hidden_width), 91.0, device=device)
    values = torch.full((capacity, input_width), 91.0, device=device)
    mixed = torch.zeros((tokens, input_width), device=device)

    torch.ops.CAT.moe_expert_dispatch_out(
        input_value,
        positions,
        ranks,
        route_count,
        route_weights,
        linear1_weight,
        linear1_bias,
        linear2_weight,
        linear2_bias,
        probability,
        seed,
        fatal_status,
        input_out,
        pre_gelu,
        mask,
        dropped,
        values,
        mixed,
    )
    assert int(fatal_status.item()) == 0

    expected_pre = torch.zeros_like(pre_gelu)
    expected_input = torch.zeros_like(input_out)
    expected_mask = torch.zeros_like(mask)
    expected_dropped = torch.zeros_like(dropped)
    expected_values = torch.zeros_like(values)
    expected_mixed = torch.zeros_like(mixed)
    keep = 1.0 - probability
    for slot in range(3):
        token = int(positions[slot].item())
        rank = int(ranks[slot].item())
        pre = linear1_weight @ input_value[token] + linear1_bias
        expected_input[slot] = input_value[token]
        expected_pre[slot] = pre
        gelu = torch.nn.functional.gelu(pre, approximate="none")
        for hidden in range(hidden_width):
            bits = _splitmix64(seed ^ (slot * hidden_width + hidden) * 0xD2B74407B1CE6E93)
            uniform = ((bits >> 40) & 0xFFFFFF) / float(1 << 24)
            active = uniform < keep
            expected_mask[slot, hidden] = int(active)
            expected_dropped[slot, hidden] = gelu[hidden] / keep if active else 0.0
        expected_values[slot] = linear2_weight @ expected_dropped[slot] + linear2_bias
        expected_mixed[token] += route_weights[token, rank] * expected_values[slot]

    assert torch.allclose(pre_gelu[:3], expected_pre[:3], rtol=0.0, atol=2e-5)
    assert torch.allclose(input_out[:3], expected_input[:3], rtol=0.0, atol=0.0)
    assert torch.equal(mask[:3], expected_mask[:3])
    assert torch.allclose(dropped[:3], expected_dropped[:3], rtol=0.0, atol=2e-5)
    assert torch.allclose(values[:3], expected_values[:3], rtol=0.0, atol=2e-5)
    assert torch.allclose(mixed, expected_mixed, rtol=0.0, atol=2e-5)
    assert torch.equal(pre_gelu[3:], torch.full_like(pre_gelu[3:], 91.0))
    assert torch.equal(input_out[3:], torch.full_like(input_out[3:], 91.0))
    assert torch.equal(mask[3:], torch.full_like(mask[3:], 7))
    assert torch.equal(dropped[3:], torch.full_like(dropped[3:], 91.0))
    assert torch.equal(values[3:], torch.full_like(values[3:], 91.0))


@pytest.mark.cuda
def test_moe_expert_backward_matches_autograd_for_fixed_route_prefix() -> None:
    """Native backward matches autograd while ignoring the capacity suffix."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    ensure_lowrank_extension_loaded(".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"))
    device = torch.device("cuda")
    tokens, input_width, hidden_width, capacity, route_width = 4, 3, 5, 6, 2
    generator = torch.Generator(device=device).manual_seed(19)
    input_value = torch.randn((tokens, input_width), generator=generator, device=device)
    positions = torch.tensor([0, 2, 1, -9, -9, -9], device=device, dtype=torch.long)
    ranks = torch.tensor([0, 1, 0, -9, -9, -9], device=device, dtype=torch.long)
    route_count = torch.tensor(3, device=device, dtype=torch.long)
    route_weights = torch.softmax(
        torch.randn((tokens, route_width), generator=generator, device=device), dim=1
    )
    linear1_weight = torch.randn((hidden_width, input_width), generator=generator, device=device, requires_grad=True)
    linear1_bias = torch.randn(hidden_width, generator=generator, device=device, requires_grad=True)
    linear2_weight = torch.randn((input_width, hidden_width), generator=generator, device=device, requires_grad=True)
    linear2_bias = torch.randn(input_width, generator=generator, device=device, requires_grad=True)
    status = torch.zeros((), dtype=torch.int32, device=device)
    packed_input = torch.full((capacity, input_width), 91.0, device=device)
    pre_gelu = torch.zeros((capacity, hidden_width), device=device)
    mask = torch.ones((capacity, hidden_width), dtype=torch.uint8, device=device)
    dropped = torch.zeros((capacity, hidden_width), device=device)
    values = torch.zeros((capacity, input_width), device=device)
    mixed = torch.zeros((tokens, input_width), device=device)
    torch.ops.CAT.moe_expert_dispatch_out(
        input_value,
        positions,
        ranks,
        route_count,
        route_weights,
        linear1_weight.detach(),
        linear1_bias.detach(),
        linear2_weight.detach(),
        linear2_bias.detach(),
        0.1,
        77,
        status,
        packed_input,
        pre_gelu,
        mask,
        dropped,
        values,
        mixed,
    )
    residual_adjoint = torch.randn((tokens, input_width), generator=generator, device=device)
    compact_input = input_value[positions[:3]].detach().requires_grad_()
    reference_pre = compact_input @ linear1_weight.t() + linear1_bias
    reference_dropped = torch.nn.functional.gelu(reference_pre, approximate="none") * (mask[:3].float() / 0.9)
    reference_output = reference_dropped @ linear2_weight.t() + linear2_bias
    reference_loss = (
        reference_output
        * residual_adjoint[positions[:3]]
        * route_weights[positions[:3], ranks[:3]].unsqueeze(1)
    ).sum()
    reference_gradients = torch.autograd.grad(
        reference_loss,
        (compact_input, linear1_weight, linear1_bias, linear2_weight, linear2_bias),
    )
    source_adjoint = torch.zeros_like(residual_adjoint)
    route_weight_adjoint = torch.zeros_like(route_weights)
    linear1_weight_gradient = torch.zeros_like(linear1_weight)
    linear1_bias_gradient = torch.zeros_like(linear1_bias)
    linear2_weight_gradient = torch.zeros_like(linear2_weight)
    linear2_bias_gradient = torch.zeros_like(linear2_bias)
    pre_adjoint = torch.empty_like(pre_gelu)
    output_adjoint = torch.empty_like(packed_input)
    estimator_status = torch.zeros_like(status)
    torch.ops.CAT.moe_expert_backward_out(
        packed_input,
        pre_gelu,
        mask,
        dropped,
        values,
        residual_adjoint,
        positions,
        ranks,
        route_count,
        route_weights,
        linear1_weight.detach(),
        linear2_weight.detach(),
        0.1,
        status,
        estimator_status,
        source_adjoint,
        route_weight_adjoint,
        pre_adjoint,
        output_adjoint,
    )
    for source, gradient, weight_gradient, bias_gradient in (
        (packed_input, pre_adjoint, linear1_weight_gradient, linear1_bias_gradient),
        (dropped, output_adjoint, linear2_weight_gradient, linear2_bias_gradient),
    ):
        weight_count = weight_gradient.numel()
        coordinate_count = weight_count + bias_gradient.numel()
        indices = torch.arange(coordinate_count, dtype=torch.int64, device=device)
        count = torch.tensor(coordinate_count, dtype=torch.int64, device=device)
        compact = torch.empty(coordinate_count, device=device)
        torch.ops.CAT.moe_active_expert_backward_values_from_state_out(
            source, gradient, indices, count, route_count, coordinate_count,
            0, weight_count, bias_gradient.numel(), source.shape[1], True,
            status, estimator_status, compact,
        )
        weight_gradient.copy_(compact[:weight_count].reshape_as(weight_gradient))
        bias_gradient.copy_(compact[weight_count:])
    assert int(status.item()) == 0
    assert torch.allclose(source_adjoint[positions[:3]], reference_gradients[0], rtol=0.0, atol=2e-5)
    assert torch.allclose(linear1_weight_gradient, reference_gradients[1], rtol=0.0, atol=2e-5)
    assert torch.allclose(linear1_bias_gradient, reference_gradients[2], rtol=0.0, atol=2e-5)
    assert torch.allclose(linear2_weight_gradient, reference_gradients[3], rtol=0.0, atol=2e-5)
    assert torch.allclose(linear2_bias_gradient, reference_gradients[4], rtol=0.0, atol=2e-5)
    assert torch.allclose(
        route_weight_adjoint[positions[:3], ranks[:3]],
        (residual_adjoint[positions[:3]] * values[:3]).sum(dim=1),
        rtol=0.0,
        atol=2e-5,
    )
