"""Direct CUDA parity checks for the fixed identity residual operation pair."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from cat.kernels import build


pytestmark = pytest.mark.cuda

PRODUCTION_SITE_SHAPES = (
    (64, 32, 32),
    (64, 32, 32),
    (128, 16, 16),
    (256, 8, 8),
    (512, 4, 4),
)
COMPACT_SITE_SHAPES = ((2, 2, 2),) * 5


def _load_native() -> None:
    build.ensure_lowrank_extension_loaded(
        ".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions")
    )


def _buffers(n: int = 2, channels: int = 2, height: int = 3, width: int = 3):
    shape = (n, channels, height, width)
    input_tensor = torch.randn(shape, dtype=torch.float32, device="cuda")
    conv1 = torch.randn((channels, channels, 3, 3), dtype=torch.float32, device="cuda")
    conv2 = torch.randn_like(conv1)
    bn1_weight = torch.randn(channels, dtype=torch.float32, device="cuda")
    bn1_bias = torch.randn(channels, dtype=torch.float32, device="cuda")
    bn2_weight = torch.randn(channels, dtype=torch.float32, device="cuda")
    bn2_bias = torch.randn(channels, dtype=torch.float32, device="cuda")
    mean1 = torch.randn(channels, dtype=torch.float32, device="cuda")
    var1 = torch.rand(channels, dtype=torch.float32, device="cuda") + 0.5
    mean2 = torch.randn_like(mean1)
    var2 = torch.rand_like(var1) + 0.5
    states = [torch.full(shape, -19.0, device="cuda") for _ in range(6)]
    stats = [torch.full((2 * channels,), -23.0, device="cuda") for _ in range(2)]
    output = torch.full(shape, -29.0, device="cuda")
    return (input_tensor, conv1, conv2, bn1_weight, bn1_bias, bn2_weight, bn2_bias,
            mean1, var1, mean2, var2, states, stats, output)


def _forward(args, mask, site_ordinal: int = 0, *, active: bool = False):
    (input_tensor, conv1, conv2, bn1_weight, bn1_bias, bn2_weight, bn2_bias,
     mean1, var1, mean2, var2, states, stats, output) = args
    count = torch.tensor(input_tensor.size(0), dtype=torch.int64, device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    operation = (
        torch.ops.CAT.residual_block_forward_active_out
        if active
        else torch.ops.CAT.residual_block_forward_out
    )
    operation(
        input_tensor, mask, site_ordinal, count, conv1, bn1_weight, bn1_bias, mean1, var1,
        conv2, bn2_weight, bn2_bias, mean2, var2, 1e-5, 0.1, output,
        states[0], states[1], states[2], states[3], states[4], states[5], stats[0], stats[1], fatal
    )
    torch.cuda.synchronize()
    return count, fatal


@pytest.mark.parametrize("site_ordinal", range(5))
def test_residual_forward_matches_training_batchnorm_and_running_variance(site_ordinal: int) -> None:
    _load_native()
    channels, height, width = COMPACT_SITE_SHAPES[site_ordinal]
    assert all(
        production % compact == 0
        for production, compact in zip(PRODUCTION_SITE_SHAPES[site_ordinal], (channels, height, width))
    )
    args = _buffers(channels=channels, height=height, width=width)
    mask = torch.zeros(5, dtype=torch.float32, device="cuda")
    mask[site_ordinal] = 1.0
    count, fatal = _forward(args, mask, site_ordinal)
    assert int(fatal.cpu()) == 0
    (input_tensor, conv1, conv2, bn1_weight, bn1_bias, bn2_weight, bn2_bias,
     mean1, var1, mean2, var2, states, stats, output) = args
    first = torch.nn.functional.conv2d(input_tensor, conv1, padding=1)
    first = torch.nn.functional.batch_norm(first, mean1.clone(), var1.clone(), bn1_weight, bn1_bias, True, 0.1, 1e-5)
    second = torch.nn.functional.conv2d(torch.relu(first), conv2, padding=1)
    second = torch.nn.functional.batch_norm(second, mean2.clone(), var2.clone(), bn2_weight, bn2_bias, True, 0.1, 1e-5)
    assert torch.allclose(output, torch.relu(second + input_tensor), rtol=2e-4, atol=2e-4)
    assert torch.equal(count, torch.tensor(input_tensor.size(0), device="cuda"))
    assert torch.allclose(states[1], first, rtol=2e-4, atol=2e-4)
    assert torch.allclose(states[4], second, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("site_ordinal", range(5))
def test_residual_active_forward_matches_training_batchnorm_and_running_variance(
        site_ordinal: int) -> None:
    """The CAT-owned active residual forward matches the independent reference."""
    _load_native()
    channels, height, width = COMPACT_SITE_SHAPES[site_ordinal]
    args = _buffers(channels=channels, height=height, width=width)
    mask = torch.zeros(5, dtype=torch.float32, device="cuda")
    mask[site_ordinal] = 1.0
    count, fatal = _forward(args, mask, site_ordinal, active=True)
    assert int(fatal.cpu()) == 0
    (input_tensor, conv1, conv2, bn1_weight, bn1_bias, bn2_weight, bn2_bias,
     mean1, var1, mean2, var2, states, _stats, output) = args
    first = torch.nn.functional.conv2d(input_tensor, conv1, padding=1)
    first = torch.nn.functional.batch_norm(first, mean1.clone(), var1.clone(), bn1_weight, bn1_bias, True, 0.1, 1e-5)
    second = torch.nn.functional.conv2d(torch.relu(first), conv2, padding=1)
    second = torch.nn.functional.batch_norm(second, mean2.clone(), var2.clone(), bn2_weight, bn2_bias, True, 0.1, 1e-5)
    assert torch.allclose(output, torch.relu(second + input_tensor), rtol=2e-4, atol=2e-4)
    assert torch.equal(count, torch.tensor(input_tensor.size(0), device="cuda"))
    assert torch.allclose(states[1], first, rtol=2e-4, atol=2e-4)
    assert torch.allclose(states[4], second, rtol=2e-4, atol=2e-4)


def test_residual_negative_add_masks_identity_gradient() -> None:
    _load_native()
    args = _buffers(n=2, channels=2, height=2, width=2)
    (input_tensor, conv1, conv2, bn1_weight, bn1_bias, bn2_weight, bn2_bias,
     _mean1, _var1, _mean2, _var2, states, stats, output) = args
    input_tensor.fill_(1.0)
    conv1.zero_()
    conv2.zero_()
    bn1_weight.fill_(1.0)
    bn1_bias.zero_()
    bn2_weight.fill_(1.0)
    bn2_bias.fill_(-2.0)
    count, fatal = _forward(args, torch.ones(5, dtype=torch.float32, device="cuda"))
    assert int(fatal.cpu()) == 0
    assert torch.any(states[5] < 0)
    assert torch.all(output == 0)

    channels = input_tensor.shape[1]
    conv1_start = 0
    conv2_start = conv1.numel()
    bn1w_start = conv2_start + conv2.numel()
    bn1b_start = bn1w_start + channels
    bn2w_start = bn1b_start + channels
    bn2b_start = bn2w_start + channels
    active_indices = torch.tensor([bn2b_start], dtype=torch.int64, device="cuda")
    active_count = torch.ones((), dtype=torch.int64, device="cuda")
    input_grad = torch.full_like(input_tensor, 19.0)
    values_out = torch.full((bn2b_start + channels,), 23.0, device="cuda")
    backward_fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    torch.ops.CAT.residual_block_backward_values_out(
        torch.ones_like(output), input_tensor, torch.ones(5, dtype=torch.float32, device="cuda"), 0,
        count, conv1, conv2, bn1_weight, bn2_weight, states[0], states[1], states[2],
        states[3], states[4], states[5], stats[0], stats[1], active_indices, active_count,
        bn2b_start + bn2_weight.numel(),
        conv1_start, conv2_start, bn1w_start, bn1b_start, bn2w_start, bn2b_start,
        torch.empty(2 * input_tensor.numel(), device="cuda"),
        torch.empty(4 * input_tensor.size(1), device="cuda", dtype=torch.float64),
        input_grad, values_out, backward_fatal, torch.zeros_like(backward_fatal),
    )
    torch.cuda.synchronize()
    assert int(backward_fatal.cpu()) == 0
    assert torch.all(input_grad == 0)


def test_residual_zero_mask_is_device_identity_and_preserves_branch_buffers() -> None:
    _load_native()
    args = _buffers()
    before = [tensor.clone() for tensor in args[11] + args[12]] + [args[9].clone(), args[10].clone()]
    _, fatal = _forward(args, torch.zeros(5, dtype=torch.float32, device="cuda"))
    assert int(fatal.cpu()) == 0
    assert torch.equal(args[13], args[0])
    for actual, expected in zip(args[11] + args[12], before[:8]):
        assert torch.equal(actual, expected)
    assert torch.equal(args[9], before[8])
    assert torch.equal(args[10], before[9])


def test_residual_source_has_direct_device_mask_and_unbiased_update() -> None:
    source = Path("src/cat/kernels/cuda/exact_acquisition.cu").read_text(encoding="utf-8")
    body = source[source.index("namespace cat::residual {"):source.index("}  // namespace cat::residual")]
    assert "active_mask[site]" in body
    assert "count - 1" in body
    assert "atomicCAS(status, 0" in body
    assert "torch" not in body
    assert "cat::selected::lower_bound(indices, *count, starts[span])" in body
    assert "__shared__ float partials[256];" in body
    assert "const int pblocks = static_cast<int>(active_indices.numel());" in body
    assert "static_cast<long long>(blockIdx.x) >= *count" in body


@pytest.mark.cuda
@pytest.mark.parametrize("selector_code,estimator_code", [(0, 0), (7, 0), (0, 11), (7, 11)])
def test_residual_backward_latch_matrix_device(selector_code: int, estimator_code: int) -> None:
    """Preserve poisoned residual outputs and workspaces after either root failure."""
    _load_native()
    args = _buffers(n=2, channels=2, height=2, width=2)
    (inputs, conv1, conv2, bn1_weight, bn1_bias, bn2_weight, bn2_bias,
     mean1, var1, mean2, var2, states, stats, output) = args
    mask = torch.ones(5, dtype=torch.float32, device="cuda")
    count, forward_status = _forward(args, mask)
    assert int(forward_status.cpu()) == 0
    channels = inputs.shape[1]
    starts = [0, conv1.numel(), conv1.numel() + conv2.numel()]
    starts.extend([starts[-1] + channels, starts[-1] + 2 * channels, starts[-1] + 3 * channels])
    domain = starts[-1] + channels
    indices = torch.tensor([starts[0], starts[3], -1], dtype=torch.int64, device="cuda")
    active_count = torch.tensor(2, dtype=torch.int64, device="cuda")
    backward = torch.full((2 * inputs.numel(),), 19., device="cuda")
    reduction = torch.full((4 * channels,), 23., dtype=torch.float64, device="cuda")
    input_grad = torch.full_like(inputs, 29.)
    values = torch.full((indices.numel(),), 31., device="cuda")
    selector = torch.tensor(selector_code, dtype=torch.int32, device="cuda")
    estimator = torch.tensor(estimator_code, dtype=torch.int32, device="cuda")
    torch.ops.CAT.residual_block_backward_values_out(
        torch.ones_like(output), inputs, mask, 0, count, conv1, conv2, bn1_weight, bn2_weight,
        *states, *stats, indices, active_count, domain, *starts, backward, reduction,
        input_grad, values, selector, estimator,
    )
    torch.cuda.synchronize()
    assert selector.item() == selector_code and estimator.item() == estimator_code
    if selector_code or estimator_code:
        assert torch.all(backward == 19.) and torch.all(reduction == 23.)
        assert torch.all(input_grad == 29.) and torch.all(values == 31.)
    else:
        x = inputs.detach().clone().requires_grad_()
        w1 = conv1.detach().clone().requires_grad_()
        b1 = bn1_bias.detach().clone().requires_grad_()
        first = torch.nn.functional.conv2d(x, w1, padding=1)
        first = torch.nn.functional.batch_norm(first, mean1.clone(), var1.clone(), bn1_weight, b1, True, 0.1, 1e-5)
        second = torch.nn.functional.conv2d(torch.relu(first), conv2, padding=1)
        second = torch.nn.functional.batch_norm(second, mean2.clone(), var2.clone(), bn2_weight, bn2_bias, True, 0.1, 1e-5)
        dense_output = torch.relu(second + x)
        dense_x, dense_w1, dense_b1 = torch.autograd.grad(dense_output.sum(), (x, w1, b1))
        torch.testing.assert_close(input_grad, dense_x, rtol=2e-4, atol=2e-4)
        torch.testing.assert_close(values[:2], torch.stack((dense_w1.flatten()[0], dense_b1[0])), rtol=2e-4, atol=2e-4)
        assert values[2].item() == 31.


@pytest.mark.cuda
def test_residual_backward_rejects_each_cross_device_operand(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject each residual tensor on a different device before mutation."""
    _load_native()
    if torch.cuda.device_count() < 2:
        pytest.skip("Two CUDA devices are required for the cross-device check.")
    native = torch.ops.CAT.residual_block_backward_values_out
    calls = []

    def check_devices(*args: object) -> object:
        calls.append(1)
        for index, operand in enumerate(args):
            if isinstance(operand, torch.Tensor):
                moved = list(args)
                moved[index] = operand.to("cuda:1")
                with pytest.raises(RuntimeError, match="device"):
                    native(*moved)
        return native(*args)

    monkeypatch.setattr(torch.ops.CAT, "residual_block_backward_values_out", check_devices)
    test_residual_backward_latch_matrix_device(0, 0)
    assert calls == [1]


@pytest.mark.cuda
@pytest.mark.parametrize("fault", ["invalid_count", "overlap"])
def test_residual_backward_rejects_bad_metadata_before_later_write(fault: str) -> None:
    """Keep all residual destinations unchanged after a malformed prefix or overlapping latches."""
    _load_native()
    args = _buffers(n=2, channels=2, height=2, width=2)
    inputs, conv1, conv2, bn1_weight, _, bn2_weight, _, _, _, _, _, states, stats, output = args
    mask = torch.ones(5, dtype=torch.float32, device="cuda")
    count, _ = _forward(args, mask)
    channels = inputs.size(1)
    starts = [0, conv1.numel(), conv1.numel() + conv2.numel()]
    starts.extend([starts[-1] + channels, starts[-1] + 2 * channels, starts[-1] + 3 * channels])
    domain = starts[-1] + channels
    indices = torch.tensor([0, -1], dtype=torch.int64, device="cuda")
    active_count = torch.tensor(3 if fault == "invalid_count" else 1, dtype=torch.int64, device="cuda")
    backward = torch.full((2 * inputs.numel(),), 19., device="cuda")
    reduction = torch.full((4 * channels,), 23., dtype=torch.float64, device="cuda")
    input_grad = torch.full_like(inputs, 29.)
    values = torch.full((2,), 31., device="cuda")
    selector = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator = selector if fault == "overlap" else torch.zeros_like(selector)
    operands = (torch.ones_like(output), inputs, mask, 0, count, conv1, conv2,
                bn1_weight, bn2_weight, *states, *stats, indices, active_count,
                domain, *starts, backward, reduction, input_grad, values, selector, estimator)
    if fault == "overlap":
        with pytest.raises(RuntimeError):
            torch.ops.CAT.residual_block_backward_values_out(*operands)
    else:
        torch.ops.CAT.residual_block_backward_values_out(*operands)
        active_count.fill_(1)
        torch.ops.CAT.residual_block_backward_values_out(*operands)
    torch.cuda.synchronize()
    assert torch.all(backward == 19.) and torch.all(reduction == 23.)
    assert torch.all(input_grad == 29.) and torch.all(values == 31.)
    if fault == "invalid_count":
        assert selector.item() != 0 and estimator.item() == 0


def test_residual_backward_bn2_affine_and_input_match_dense_autograd() -> None:
    _load_native()
    args = _buffers(n=2, channels=2, height=2, width=2)
    (input_tensor, conv1, conv2, bn1_weight, bn1_bias, bn2_weight, bn2_bias,
     mean1, var1, mean2, var2, states, stats, output) = args
    saved_mean1, saved_var1 = mean1.clone(), var1.clone()
    saved_mean2, saved_var2 = mean2.clone(), var2.clone()
    count, fatal = _forward(args, torch.ones(5, dtype=torch.float32, device="cuda"))
    assert int(fatal.cpu()) == 0

    grad_output = torch.randn_like(output)
    input_ref = input_tensor.detach().clone().requires_grad_()
    conv1_ref = conv1.detach().clone().requires_grad_()
    conv2_ref = conv2.detach().clone().requires_grad_()
    bn1w_ref = bn1_weight.detach().clone().requires_grad_()
    bn1b_ref = bn1_bias.detach().clone().requires_grad_()
    bn2w_ref = bn2_weight.detach().clone().requires_grad_()
    bn2b_ref = bn2_bias.detach().clone().requires_grad_()
    first = torch.nn.functional.conv2d(input_ref, conv1_ref, padding=1)
    first = torch.nn.functional.batch_norm(first, saved_mean1, saved_var1, bn1w_ref, bn1b_ref, True, 0.1, 1e-5)
    second = torch.nn.functional.conv2d(torch.relu(first), conv2_ref, padding=1)
    second = torch.nn.functional.batch_norm(second, saved_mean2, saved_var2, bn2w_ref, bn2b_ref, True, 0.1, 1e-5)
    dense_output = torch.relu(second + input_ref)
    torch.autograd.backward(dense_output, grad_output)

    conv1_start = 0
    conv2_start = conv1.numel() + 7
    bn1w_start = conv2_start + conv2.numel() + 5
    bn1b_start = bn1w_start + bn1_weight.numel() + 3
    bn2w_start = bn1b_start + bn1_bias.numel() + 4
    bn2b_start = bn2w_start + bn2_weight.numel() + 2
    active_indices = torch.tensor(
        [bn2w_start + i for i in range(bn2_weight.numel())]
        + [bn2b_start + i for i in range(bn2_bias.numel())],
        dtype=torch.int64,
        device="cuda",
    )
    active_count = torch.tensor(active_indices.numel(), dtype=torch.int64, device="cuda")
    input_grad = torch.empty_like(input_tensor)
    values_out = torch.full((bn2b_start + bn2_bias.numel(),), -17.0, device="cuda")
    backward_fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    torch.ops.CAT.residual_block_backward_values_out(
        grad_output, input_tensor, torch.ones(5, dtype=torch.float32, device="cuda"), 0,
        count, conv1, conv2, bn1_weight, bn2_weight, states[0], states[1], states[2],
        states[3], states[4], states[5], stats[0], stats[1], active_indices, active_count,
        bn2b_start + bn2_weight.numel(),
        conv1_start, conv2_start, bn1w_start, bn1b_start, bn2w_start, bn2b_start,
        torch.empty(2 * input_tensor.numel(), device="cuda"),
        torch.empty(4 * input_tensor.size(1), device="cuda", dtype=torch.float64),
        input_grad, values_out, backward_fatal, torch.zeros_like(backward_fatal),
    )
    torch.cuda.synchronize()
    assert int(backward_fatal.cpu()) == 0
    torch.testing.assert_close(input_grad, input_ref.grad, rtol=3e-3, atol=3e-3)
    torch.testing.assert_close(values_out[:bn2_weight.numel()], bn2w_ref.grad, rtol=3e-3, atol=3e-3)
    torch.testing.assert_close(values_out[bn2_weight.numel():2 * bn2_weight.numel()], bn2b_ref.grad, rtol=3e-3, atol=3e-3)


def test_residual_backward_preserves_parameter_span_gap() -> None:
    _load_native()
    args = _buffers(n=2, channels=2, height=2, width=2)
    count, fatal = _forward(args, torch.ones(5, dtype=torch.float32, device="cuda"))
    assert int(fatal.cpu()) == 0
    (input_tensor, conv1, conv2, bn1_weight, _bn1_bias, bn2_weight, _bn2_bias,
     _mean1, _var1, _mean2, _var2, states, stats, output) = args
    conv1_start = 0
    conv2_start = conv1.numel() + 7
    bn1w_start = conv2_start + conv2.numel() + 5
    bn1b_start = bn1w_start + bn1_weight.numel() + 3
    bn2w_start = bn1b_start + bn1_weight.numel() + 4
    bn2b_start = bn2w_start + bn2_weight.numel() + 2
    gap_index = conv1.numel() + 1
    active_indices = torch.tensor([gap_index], dtype=torch.int64, device="cuda")
    active_count = torch.ones((), dtype=torch.int64, device="cuda")
    input_grad = torch.full_like(input_tensor, 23.0)
    values_out = torch.full((bn2b_start + bn2_weight.numel(),), 31.0, device="cuda")
    backward_fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    torch.ops.CAT.residual_block_backward_values_out(
        torch.ones_like(output), input_tensor, torch.ones(5, dtype=torch.float32, device="cuda"), 0,
        count, conv1, conv2, bn1_weight, bn2_weight, states[0], states[1], states[2],
        states[3], states[4], states[5], stats[0], stats[1], active_indices, active_count,
        bn2b_start + bn2_weight.numel(),
        conv1_start, conv2_start, bn1w_start, bn1b_start, bn2w_start, bn2b_start,
        torch.empty(2 * input_tensor.numel(), device="cuda"),
        torch.empty(4 * input_tensor.size(1), device="cuda", dtype=torch.float64),
        input_grad, values_out, backward_fatal, torch.zeros_like(backward_fatal),
    )
    torch.cuda.synchronize()
    assert int(backward_fatal.cpu()) == 0
    assert torch.all(values_out == 31.0)
    assert torch.isfinite(input_grad).all()


def test_residual_backward_direct_conv1_and_conv2_coordinates_are_strict() -> None:
    """The capacity dispatch returns strict CAT-owned values for both convolution spans."""
    _load_native()
    args = _buffers(n=2, channels=2, height=2, width=2)
    (input_tensor, conv1, conv2, bn1_weight, bn1_bias, bn2_weight, bn2_bias,
     mean1, var1, mean2, var2, states, stats, output) = args
    saved_mean1, saved_var1 = mean1.clone(), var1.clone()
    saved_mean2, saved_var2 = mean2.clone(), var2.clone()
    count, fatal = _forward(args, torch.ones(5, dtype=torch.float32, device="cuda"))
    assert int(fatal.cpu()) == 0

    torch.manual_seed(7)
    grad_output = torch.randn_like(output)
    input_ref = input_tensor.detach().clone().requires_grad_()
    conv1_ref = conv1.detach().clone().requires_grad_()
    conv2_ref = conv2.detach().clone().requires_grad_()
    bn1w_ref = bn1_weight.detach().clone().requires_grad_()
    bn1b_ref = bn1_bias.detach().clone().requires_grad_()
    bn2w_ref = bn2_weight.detach().clone().requires_grad_()
    bn2b_ref = bn2_bias.detach().clone().requires_grad_()
    first = torch.nn.functional.conv2d(input_ref, conv1_ref, padding=1)
    first = torch.nn.functional.batch_norm(first, saved_mean1, saved_var1, bn1w_ref, bn1b_ref, True, 0.1, 1e-5)
    second = torch.nn.functional.conv2d(torch.relu(first), conv2_ref, padding=1)
    second = torch.nn.functional.batch_norm(second, saved_mean2, saved_var2, bn2w_ref, bn2b_ref, True, 0.1, 1e-5)
    torch.autograd.backward(torch.relu(second + input_ref), grad_output)

    conv1_start = 0
    conv2_start = conv1.numel()
    bn1w_start = conv2_start + conv2.numel()
    bn1b_start = bn1w_start + bn1_weight.numel()
    bn2w_start = bn1b_start + bn1_bias.numel()
    bn2b_start = bn2w_start + bn2_weight.numel()
    active_indices = torch.tensor(
        [conv1_start, conv2_start + 9, -999, -999], dtype=torch.int64, device="cuda")
    active_count = torch.tensor(2, dtype=torch.int64, device="cuda")
    input_grad = torch.empty_like(input_tensor)
    values_out = torch.full((bn2b_start + bn2_bias.numel(),), 37.0, device="cuda")
    backward_fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    torch.ops.CAT.residual_block_backward_values_out(
        grad_output, input_tensor, torch.ones(5, dtype=torch.float32, device="cuda"), 0,
        count, conv1, conv2, bn1_weight, bn2_weight, states[0], states[1], states[2],
        states[3], states[4], states[5], stats[0], stats[1], active_indices, active_count,
        bn2b_start + bn2_weight.numel(),
        conv1_start, conv2_start, bn1w_start, bn1b_start, bn2w_start, bn2b_start,
        torch.empty(2 * input_tensor.numel(), device="cuda"),
        torch.empty(4 * input_tensor.size(1), device="cuda", dtype=torch.float64),
        input_grad, values_out, backward_fatal, torch.zeros_like(backward_fatal),
    )
    torch.cuda.synchronize()
    assert int(backward_fatal.cpu()) == 0
    torch.testing.assert_close(values_out[0], conv1_ref.grad.flatten()[0], rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(values_out[1], conv2_ref.grad.flatten()[9], rtol=1e-5, atol=1e-7)
    assert torch.all(values_out[2:] == 37.0)
