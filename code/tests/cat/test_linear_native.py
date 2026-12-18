"""Native Linear-MNIST selected-row registration and math tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from cat.kernels import build
from cat.kernels.registration import require_registered_ops


pytestmark = pytest.mark.cuda


def test_linear_selected_kernel_uses_bounded_grid_stride() -> None:
    source = Path("src/cat/kernels/cuda/exact_acquisition.cu").read_text()
    kernel_start = source.index("__global__ void selected_linear_kernel")
    kernel_end = source.index("}  // namespace", kernel_start)
    kernel = source[kernel_start:kernel_end]
    launch_start = source.index("void launch_linear_selected_backward_values")
    launch_end = source.index("__global__ void linear_selected_input_adjoint_kernel", launch_start)
    launch = source[launch_start:launch_end]

    assert "const long long count_stride = static_cast<long long>(gridDim.x);" in kernel
    assert "linear_lower_bound(active_indices, count, start)" in kernel
    assert "linear_lower_bound(active_indices, count, stop)" in kernel
    assert "for (long long pos = first + blockIdx.x; pos < last; pos += count_stride)" in kernel
    assert "values_out[pos]" in kernel
    assert "kMaxSelectedLinearBlocks" in launch
    assert "std::min(active_capacity, static_cast<long long>(kMaxSelectedLinearBlocks))" in launch


def test_linear_all_active_native_weight_and_bias_paths_are_guarded() -> None:
    source = Path("src/cat/kernels/cuda/exact_acquisition.cu").read_text()
    kernel_start = source.index("__global__ void validate_all_active_linear_kernel")
    kernel_end = source.index("}  // namespace", kernel_start)
    kernel = source[kernel_start:kernel_end]
    launch_start = source.index("void launch_linear_all_active_bias_and_validate")
    launch_end = source.index("__global__ void linear_selected_input_adjoint_kernel", launch_start)
    launch = source[launch_start:launch_end]
    cpp = Path("src/cat/kernels/cpp/exact_linear.cpp").read_text()
    body = cpp.split("void linear_all_active_backward_values(", 1)[1].split(
        "void linear_selected_row_backward_values(", 1
    )[0]

    assert "set_first_error(selector_status, 103)" in kernel
    assert "all_active_linear_bias_kernel" in kernel
    assert "validate_all_active_linear_kernel<<<" in launch
    assert "cublasSgemm(" in body
    assert "launch_guarded_pair(" in body


def _load_native() -> Path:
    return build.ensure_lowrank_extension_loaded(
        ".",
        os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"),
    )


@pytest.mark.parametrize(
    ("active_value", "dormant_value", "selector_error", "estimator_error", "expected"),
    [(4, 4, 9, 0, (0, 0, 9)), (4, 4, 0, 35, (0, 0, 0)),
     (0, 0, 0, 0, (0, 0, 8)), (3, 4, 0, 0, (0, 0, 8)),
     (9, -1, 0, 0, (0, 0, 8)), (4, 4, 0, 0, (4, 4, 0))],
)
def test_cuda_student_warmup_guard_host_count_gate(
    active_value: int, dormant_value: int, selector_error: int, estimator_error: int,
    expected: tuple[int, int, int],
) -> None:
    """The native gate preserves counts and errors while admitting valid partitions."""
    _load_native()
    active = torch.tensor(active_value, dtype=torch.int64, device="cuda")
    dormant = torch.tensor(dormant_value, dtype=torch.int64, device="cuda")
    selector = torch.tensor(selector_error, dtype=torch.int32, device="cuda")
    estimator = torch.tensor(estimator_error, dtype=torch.int32, device="cuda")
    admitted_active = torch.full_like(active, -1)
    admitted_dormant = torch.full_like(dormant, -1)
    completed = torch.full_like(active, 4)
    failed = torch.full_like(active, -1)
    torch.ops.CAT.host_estimator_count_gate_out(
        active, dormant, 8, selector, estimator, admitted_active, admitted_dormant
    )
    torch.ops.CAT.commit_cat_step_out(selector, estimator, completed, failed, 5)
    torch.cuda.synchronize()
    assert (admitted_active.item(), admitted_dormant.item(), selector.item()) == expected
    assert (active.item(), dormant.item(), estimator.item()) == (active_value, dormant_value, estimator_error)
    assert (completed.item(), failed.item()) == ((4, 5) if expected[2] or estimator_error else (5, -1))


@pytest.mark.parametrize("invalid", ["dtype", "device", "shape", "alias"])
def test_cuda_student_warmup_guard_host_count_gate_rejects_invalid_operands(invalid: str) -> None:
    """Reject malformed and overlapping operands before the native gate launch."""
    _load_native()
    active = torch.tensor(4, dtype=torch.int64, device="cuda")
    dormant = torch.tensor(4, dtype=torch.int64, device="cuda")
    selector = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator = torch.zeros_like(selector)
    admitted_active = torch.empty_like(active)
    admitted_dormant = torch.empty_like(active)
    if invalid == "dtype":
        active = active.to(torch.float32)
    elif invalid == "device":
        active = active.cpu()
    elif invalid == "shape":
        active = torch.empty(2, dtype=torch.int64, device="cuda")
    else:
        admitted_active = active
    with pytest.raises(RuntimeError):
        torch.ops.CAT.host_estimator_count_gate_out(
            active, dormant, 8, selector, estimator, admitted_active, admitted_dormant
        )


def test_native_registration_includes_lowrank_and_linear() -> None:
    binary = _load_native()
    require_registered_ops(
        (
            "linear_selected_row_backward_values",
            "linear_full_row_backward_values",
        )
    )
    schema = str(torch.ops.CAT.linear_selected_row_backward_values.default._schema)
    assert schema.startswith("CAT::linear_selected_row_backward_values(")
    assert "residual_workspace" in schema
    full_schema = str(torch.ops.CAT.linear_full_row_backward_values.default._schema)
    assert full_schema.startswith("CAT::linear_full_row_backward_values(")
    assert "residual_workspace" in full_schema
    assert "cat_lowrank_native_" in binary.parent.name
    assert binary.is_file()


def test_linear_selected_row_backward_values_matches_cuda_dense_reference() -> None:
    _load_native()
    generator = torch.Generator(device="cuda")
    generator.manual_seed(123)
    input_flat = torch.randn((4, 784), dtype=torch.float32, device="cuda", generator=generator)
    logits = torch.randn((4, 10), dtype=torch.float32, device="cuda", generator=generator)
    target = torch.tensor([0, 3, 9, 1], dtype=torch.int64, device="cuda")
    residual_workspace = torch.empty((4, 10), dtype=torch.float32, device="cuda")
    selected = torch.tensor([0, 783, 784, 4000, 7840, 7849], dtype=torch.int64, device="cuda")
    active_indices = torch.zeros(7850, dtype=torch.int64, device="cuda")
    active_indices[: selected.numel()].copy_(selected)
    active_count = torch.tensor(selected.numel(), dtype=torch.int64, device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    values_out = torch.full((7850,), -12345.0, dtype=torch.float32, device="cuda")

    torch.ops.CAT.linear_selected_row_backward_values(
        input_flat,
        logits,
        target,
        residual_workspace,
        active_indices,
        active_count,
        fatal,
        torch.zeros_like(fatal),
        values_out,
    )
    torch.cuda.synchronize()

    dense_logits = logits.detach().clone().requires_grad_(True)
    dense_loss = torch.nn.functional.cross_entropy(dense_logits, target)
    (grad_logits,) = torch.autograd.grad(dense_loss, dense_logits)
    weight_grad = grad_logits.transpose(0, 1).matmul(input_flat)
    bias_grad = grad_logits.sum(dim=0)
    dense_reference = torch.cat((weight_grad.reshape(-1), bias_grad))
    residual_reference = (
        torch.softmax(logits.detach(), dim=1)
        - torch.nn.functional.one_hot(target, num_classes=logits.shape[1]).to(torch.float32)
    ) / input_flat.shape[0]

    assert int(fatal.detach().cpu()) == 0
    torch.testing.assert_close(
        residual_workspace,
        residual_reference,
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        values_out[:selected.numel()],
        dense_reference.index_select(0, selected),
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize("features", [49, 784])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("selector_before,estimator_before,earlier", [
    (0, 0, False), (8, 0, False), (0, 35, False), (8, 35, False), (0, 0, True),
])
def test_linear_row_latch_matrix_device(features: int, full: bool, selector_before: int,
                                        estimator_before: int, earlier: bool) -> None:
    """Keep row outputs and residuals unchanged when either owner latch is preset."""
    _load_native()
    inputs = torch.randn((3, features), device="cuda")
    logits = torch.randn((3, 10), device="cuda")
    labels = torch.tensor([0, 2, 4], device="cuda")
    domain = 10 * features + 10
    indices = torch.tensor([0, features - 1, domain - 1], dtype=torch.int64, device="cuda")
    count = torch.tensor(3, dtype=torch.int64, device="cuda")
    residual = torch.full((3, 10), -17.0, device="cuda")
    output = torch.full((domain,), -23.0, device="cuda")
    selector = torch.tensor(selector_before, dtype=torch.int32, device="cuda")
    estimator = torch.tensor(estimator_before, dtype=torch.int32, device="cuda")
    if earlier:
        torch.ops.CAT.validate_exact_values_out(torch.tensor([float("nan")], device="cuda"),
                                              torch.tensor(1, dtype=torch.int64, device="cuda"),
                                              selector, estimator)
    if full:
        torch.ops.CAT.linear_full_row_backward_values(inputs, logits, labels, residual, selector, estimator, output)
    else:
        torch.ops.CAT.linear_selected_row_backward_values(inputs, logits, labels, residual, indices, count,
                                                           selector, estimator, output)
    if selector_before or estimator_before or earlier:
        assert torch.all(residual == -17.0) and torch.all(output == -23.0)
    else:
        delta = (logits.softmax(1) - torch.nn.functional.one_hot(labels, 10)) / 3
        dense = torch.cat(((delta.T @ inputs).flatten(), delta.sum(0)))
        expected = dense if full else dense[indices]
        torch.testing.assert_close(output[:expected.numel()], expected, rtol=1e-5, atol=1e-6)
        if not full:
            assert torch.all(output[expected.numel():] == -23.0)
    assert int(selector) != 0 if earlier else int(selector) == selector_before
    assert int(estimator) == estimator_before


@pytest.mark.parametrize("full", [False, True])
def test_linear_row_rejects_each_cross_device_operand(monkeypatch: pytest.MonkeyPatch, full: bool) -> None:
    """Every row operand shares the input device, including both latches."""
    _load_native()
    if torch.cuda.device_count() < 2:
        pytest.skip("Two CUDA devices are required for the cross-device check.")
    name = "linear_full_row_backward_values" if full else "linear_selected_row_backward_values"
    native = getattr(torch.ops.CAT, name)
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

    monkeypatch.setattr(torch.ops.CAT, name, check_devices)
    test_linear_row_latch_matrix_device(49, full, 0, 0, False)
    assert calls == [1]


@pytest.mark.parametrize("count_value", [0, 4])
def test_linear_selected_row_empty_and_invalid_count(count_value: int) -> None:
    """Ignore poisoned tails and preserve output on empty or invalid counts."""
    _load_native()
    inputs = torch.ones((2, 49), device="cuda")
    logits = torch.zeros((2, 10), device="cuda")
    labels = torch.tensor([0, 1], device="cuda")
    residual = torch.full((2, 10), -17., device="cuda")
    indices = torch.full((3,), -1, dtype=torch.int64, device="cuda")
    count = torch.tensor(count_value, dtype=torch.int64, device="cuda")
    selector = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator = torch.zeros_like(selector)
    output = torch.full((3,), -23., device="cuda")
    torch.ops.CAT.linear_selected_row_backward_values(inputs, logits, labels, residual, indices, count,
                                                       selector, estimator, output)
    assert torch.all(output == -23.)
    if count_value:
        assert selector.item() != 0
        assert torch.all(residual == -17.)
    else:
        assert selector.item() == 0
    assert estimator.item() == 0


def test_linear_selected_row_backward_values_accepts_49_features() -> None:
    """Verify selected-row CUDA math for a non-MNIST feature count."""
    _load_native()
    generator = torch.Generator(device="cuda")
    generator.manual_seed(124)
    input_flat = torch.randn((4, 49), dtype=torch.float32, device="cuda", generator=generator)
    logits = torch.randn((4, 10), dtype=torch.float32, device="cuda", generator=generator)
    target = torch.tensor([0, 3, 9, 1], dtype=torch.int64, device="cuda")
    residual_workspace = torch.empty((4, 10), dtype=torch.float32, device="cuda")
    selected = torch.tensor([0, 48, 49, 249, 490, 499], dtype=torch.int64, device="cuda")
    active_indices = torch.zeros(500, dtype=torch.int64, device="cuda")
    active_indices[: selected.numel()].copy_(selected)
    active_count = torch.tensor(selected.numel(), dtype=torch.int64, device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    values_out = torch.full((500,), -12345.0, dtype=torch.float32, device="cuda")

    torch.ops.CAT.linear_selected_row_backward_values(
        input_flat,
        logits,
        target,
        residual_workspace,
        active_indices,
        active_count,
        fatal,
        torch.zeros_like(fatal),
        values_out,
    )
    torch.cuda.synchronize()

    dense_logits = logits.detach().clone().requires_grad_(True)
    dense_loss = torch.nn.functional.cross_entropy(dense_logits, target)
    (grad_logits,) = torch.autograd.grad(dense_loss, dense_logits)
    weight_grad = grad_logits.transpose(0, 1).matmul(input_flat)
    bias_grad = grad_logits.sum(dim=0)
    dense_reference = torch.cat((weight_grad.reshape(-1), bias_grad))

    assert int(fatal.detach().cpu()) == 0
    torch.testing.assert_close(
        values_out[:selected.numel()],
        dense_reference.index_select(0, selected),
        rtol=1e-5,
        atol=1e-6,
    )


def test_linear_selected_row_backward_values_matches_full_domain_cuda_reference() -> None:
    _load_native()
    generator = torch.Generator(device="cuda")
    generator.manual_seed(321)
    input_flat = torch.randn((3, 784), dtype=torch.float32, device="cuda", generator=generator)
    logits = torch.randn((3, 10), dtype=torch.float32, device="cuda", generator=generator)
    target = torch.tensor([2, 5, 7], dtype=torch.int64, device="cuda")
    residual_workspace = torch.empty((3, 10), dtype=torch.float32, device="cuda")
    active_indices = torch.arange(7850, dtype=torch.int64, device="cuda")
    active_count = torch.tensor(7850, dtype=torch.int64, device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    values_out = torch.full((7850,), float("nan"), dtype=torch.float32, device="cuda")

    torch.ops.CAT.linear_selected_row_backward_values(
        input_flat,
        logits,
        target,
        residual_workspace,
        active_indices,
        active_count,
        fatal,
        torch.zeros_like(fatal),
        values_out,
    )
    torch.cuda.synchronize()

    dense_logits = logits.detach().clone().requires_grad_(True)
    dense_loss = torch.nn.functional.cross_entropy(dense_logits, target)
    (grad_logits,) = torch.autograd.grad(dense_loss, dense_logits)
    weight_grad = grad_logits.transpose(0, 1).matmul(input_flat)
    bias_grad = grad_logits.sum(dim=0)
    dense_reference = torch.cat((weight_grad.reshape(-1), bias_grad))

    assert int(fatal.detach().cpu()) == 0
    torch.testing.assert_close(values_out, dense_reference, rtol=1e-5, atol=1e-6)


def test_linear_full_row_backward_values_accepts_49_features() -> None:
    """Verify full-row CUDA math for a non-MNIST feature count."""
    _load_native()
    generator = torch.Generator(device="cuda")
    generator.manual_seed(655)
    input_flat = torch.randn((5, 49), dtype=torch.float32, device="cuda", generator=generator)
    logits = torch.randn((5, 10), dtype=torch.float32, device="cuda", generator=generator)
    target = torch.tensor([2, 5, 7, 1, 0], dtype=torch.int64, device="cuda")
    residual_workspace = torch.empty((5, 10), dtype=torch.float32, device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    values_out = torch.full((500,), -999.0, dtype=torch.float32, device="cuda")

    torch.ops.CAT.linear_full_row_backward_values(
        input_flat,
        logits,
        target,
        residual_workspace,
        fatal,
        torch.zeros_like(fatal),
        values_out,
    )
    torch.cuda.synchronize()

    dense_logits = logits.detach().clone().requires_grad_(True)
    dense_loss = torch.nn.functional.cross_entropy(dense_logits, target)
    (grad_logits,) = torch.autograd.grad(dense_loss, dense_logits)
    weight_grad = grad_logits.transpose(0, 1).matmul(input_flat)
    bias_grad = grad_logits.sum(dim=0)
    dense_reference = torch.cat((weight_grad.reshape(-1), bias_grad))

    assert int(fatal.detach().cpu()) == 0
    assert torch.all(values_out != -999.0)
    torch.testing.assert_close(values_out, dense_reference, rtol=1e-5, atol=1e-6)


def test_linear_full_row_backward_values_matches_cuda_dense_reference() -> None:
    _load_native()
    generator = torch.Generator(device="cuda")
    generator.manual_seed(654)
    input_flat = torch.randn((5, 784), dtype=torch.float32, device="cuda", generator=generator)
    logits = torch.randn((5, 10), dtype=torch.float32, device="cuda", generator=generator)
    target = torch.tensor([2, 5, 7, 1, 0], dtype=torch.int64, device="cuda")
    residual_workspace = torch.empty((5, 10), dtype=torch.float32, device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    values_out = torch.full((7850,), -999.0, dtype=torch.float32, device="cuda")

    torch.ops.CAT.linear_full_row_backward_values(
        input_flat,
        logits,
        target,
        residual_workspace,
        fatal,
        torch.zeros_like(fatal),
        values_out,
    )
    torch.cuda.synchronize()

    dense_logits = logits.detach().clone().requires_grad_(True)
    dense_loss = torch.nn.functional.cross_entropy(dense_logits, target)
    (grad_logits,) = torch.autograd.grad(dense_loss, dense_logits)
    weight_grad = grad_logits.transpose(0, 1).matmul(input_flat)
    bias_grad = grad_logits.sum(dim=0)
    dense_reference = torch.cat((weight_grad.reshape(-1), bias_grad))

    assert int(fatal.detach().cpu()) == 0
    assert torch.all(values_out != -999.0)
    torch.testing.assert_close(values_out, dense_reference, rtol=1e-5, atol=1e-6)


def test_linear_selected_row_backward_values_rejects_cpu_and_bad_shapes() -> None:
    _load_native()
    input_flat = torch.randn((2, 784), dtype=torch.float32, device="cuda")
    logits = torch.randn((2, 10), dtype=torch.float32, device="cuda")
    target = torch.tensor([0, 1], dtype=torch.int64, device="cuda")
    residual_workspace = torch.empty((2, 10), dtype=torch.float32, device="cuda")
    active_indices = torch.arange(7850, dtype=torch.int64, device="cuda")
    active_count = torch.tensor(1, dtype=torch.int64, device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    values_out = torch.zeros(7850, dtype=torch.float32, device="cuda")

    with pytest.raises(RuntimeError, match="CUDA tensor"):
        torch.ops.CAT.linear_selected_row_backward_values(
            input_flat.cpu(),
            logits,
            target,
            residual_workspace,
            active_indices,
            active_count,
            fatal,
            torch.zeros_like(fatal),
            values_out,
        )
    with pytest.raises(RuntimeError, match="positive feature count"):
        torch.ops.CAT.linear_selected_row_backward_values(
            input_flat[:, :0].contiguous(),
            logits,
            target,
            residual_workspace,
            active_indices,
            active_count,
            fatal,
            torch.zeros_like(fatal),
            values_out,
        )


def test_linear_selected_row_backward_values_rejects_insufficient_capacity() -> None:
    """Reject output smaller than the index capacity and admit compact storage."""
    _load_native()
    input_flat = torch.randn((2, 49), dtype=torch.float32, device="cuda")
    logits = torch.randn((2, 10), dtype=torch.float32, device="cuda")
    target = torch.tensor([0, 1], dtype=torch.int64, device="cuda")
    residual_workspace = torch.empty((2, 10), dtype=torch.float32, device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    active_count = torch.tensor(1, dtype=torch.int64, device="cuda")

    with pytest.raises(RuntimeError, match="values_out capacity is smaller than active_indices"):
        torch.ops.CAT.linear_selected_row_backward_values(
            input_flat,
            logits,
            target,
            residual_workspace,
            torch.zeros(500, dtype=torch.int64, device="cuda"),
            active_count,
            fatal,
            torch.zeros_like(fatal),
            torch.zeros(499, dtype=torch.float32, device="cuda"),
        )
    compact = torch.full((1,), float("nan"), device="cuda")
    torch.ops.CAT.linear_selected_row_backward_values(
        input_flat, logits, target, residual_workspace,
        torch.tensor([499], dtype=torch.int64, device="cuda"), active_count, fatal, torch.zeros_like(fatal), compact)
    expected = (logits.softmax(1)[:, 9] - (target == 9).to(logits.dtype)).mean()
    torch.testing.assert_close(compact[0], expected)
    assert int(fatal) == 0


def test_linear_full_row_backward_values_rejects_insufficient_capacity() -> None:
    """Verify dispatcher rejects full-row buffers that cannot hold the domain."""
    _load_native()
    input_flat = torch.randn((2, 49), dtype=torch.float32, device="cuda")
    logits = torch.randn((2, 10), dtype=torch.float32, device="cuda")
    target = torch.tensor([0, 1], dtype=torch.int64, device="cuda")
    residual_workspace = torch.empty((2, 10), dtype=torch.float32, device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")

    with pytest.raises(RuntimeError, match="values_out capacity is insufficient"):
        torch.ops.CAT.linear_full_row_backward_values(
            input_flat,
            logits,
            target,
            residual_workspace,
            fatal,
            torch.zeros_like(fatal),
            torch.zeros(499, dtype=torch.float32, device="cuda"),
        )


def test_linear_selected_row_backward_values_does_not_touch_unselected_poison() -> None:
    _load_native()
    input_flat = torch.ones((2, 784), dtype=torch.float32, device="cuda")
    logits = torch.zeros((2, 10), dtype=torch.float32, device="cuda")
    target = torch.tensor([0, 1], dtype=torch.int64, device="cuda")
    selected = torch.tensor([1, 7842], dtype=torch.int64, device="cuda")
    active_indices = torch.zeros(7850, dtype=torch.int64, device="cuda")
    active_indices[:2].copy_(selected)
    active_count = torch.tensor(2, dtype=torch.int64, device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    poison = 8765.0
    values_out = torch.full((7850,), poison, dtype=torch.float32, device="cuda")
    residual_workspace = torch.empty((2, 10), dtype=torch.float32, device="cuda")

    torch.ops.CAT.linear_selected_row_backward_values(
        input_flat,
        logits,
        target,
        residual_workspace,
        active_indices,
        active_count,
        fatal,
        torch.zeros_like(fatal),
        values_out,
    )
    torch.cuda.synchronize()

    assert int(fatal.detach().cpu()) == 0
    assert torch.all(values_out[selected.numel():] == poison)
    assert torch.all(values_out[:selected.numel()] != poison)


def test_linear_selected_row_backward_values_reports_malformed_device_values() -> None:
    _load_native()
    input_flat = torch.ones((2, 784), dtype=torch.float32, device="cuda")
    logits = torch.zeros((2, 10), dtype=torch.float32, device="cuda")
    target = torch.tensor([0, 11], dtype=torch.int64, device="cuda")
    residual_workspace = torch.empty((2, 10), dtype=torch.float32, device="cuda")
    active_indices = torch.arange(7850, dtype=torch.int64, device="cuda")
    active_count = torch.tensor(1, dtype=torch.int64, device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    values_out = torch.full((7850,), 123.0, dtype=torch.float32, device="cuda")

    torch.ops.CAT.linear_selected_row_backward_values(
        input_flat,
        logits,
        target,
        residual_workspace,
        active_indices,
        active_count,
        fatal,
        torch.zeros_like(fatal),
        values_out,
    )
    torch.cuda.synchronize()

    assert int(fatal.detach().cpu()) == 102
    assert torch.all(values_out == 123.0)


def test_linear_selected_row_backward_values_does_not_regress_to_serial_launch(repository_root) -> None:
    source = (
        repository_root / "src" / "cat" / "kernels" / "cuda" / "exact_acquisition.cu"
    ).read_text(encoding="utf-8")

    assert "selected_row_kernel<<<1, 1" not in source
    assert "selected_row_kernel<<<static_cast<unsigned int>(std::max(1LL, active_capacity)), kThreads" in source
    assert "full_row_values_kernel<<<static_cast<unsigned int>(coordinate_count), kThreads" in source


def test_linear_selected_row_backward_values_consumes_mean_normalised_residual(repository_root) -> None:
    source = (
        repository_root / "src" / "cat" / "kernels" / "cuda" / "exact_acquisition.cu"
    ).read_text(encoding="utf-8")
    selected_kernel = source[source.index("__global__ void selected_row_kernel") : source.index(
        "}  // namespace", source.index("__global__ void selected_row_kernel")
    )]

    assert "residual_workspace" in selected_kernel
    assert "partial[0] / static_cast<double>(batch_size)" not in selected_kernel
    assert "logits" not in selected_kernel
    assert "target" not in selected_kernel
    assert "exp(" not in selected_kernel
    assert "denom" not in selected_kernel
    assert "softmax" not in selected_kernel
    launch = source[source.index("void launch_linear_selected_row_backward_values") :]
    assert launch.index("full_row_residual_kernel<<<") < launch.index("selected_row_kernel<<<")
    assert "full_row_residual_kernel<<<static_cast<unsigned int>(batch_size)" in launch
    assert "at::empty_like(logits)" not in source


def test_transformer_selected_native_load_policy_preserves_fp32_and_unscales_mixed_once(
    repository_root,
) -> None:
    """Transformer native loads round mixed operands only and leave FP32 unchanged."""

    source = (
        repository_root / "src" / "cat" / "kernels" / "cuda" / "exact_acquisition.cu"
    ).read_text(encoding="utf-8")
    attention = source[source.index("namespace cat::attention") : source.index("namespace cat::moe")]
    moe = source[source.index("namespace cat::moe") : source.index("namespace cat::dropout")]
    for section in (attention, moe):
        assert "load_policy_operand<float>" in section
        assert "mixed ? __half2float(__float2half(values[index])) : values[index]" in section
        assert "kHalfUnscale" in section
    assert "launch_selected_graph_values<float, float, false>" in attention
    assert "launch_selected_expert_values<float, float, false>" in moe
    assert "1.0f);" in attention
    assert "1.0f);" in moe


def test_transformer_selected_graph_kernel_bounds_full_active_launches(repository_root) -> None:
    """Full-active Transformer CAT must use bounded native launches with grid-stride work."""

    source = (
        repository_root / "src" / "cat" / "kernels" / "cuda" / "exact_acquisition.cu"
    ).read_text(encoding="utf-8")
    graph_kernel = source[source.index("__global__ void selected_graph_kernel") : source.index(
        "template <typename input_t, typename grad_t, bool mixed>\nvoid launch_selected_graph_values",
        source.index("__global__ void selected_graph_kernel"),
    )]
    launch_start = source.index("void launch_selected_graph_values(\n")
    launch = source[launch_start : source.index("}  // namespace cat::attention", launch_start)]

    assert "const long long count_stride = static_cast<long long>(gridDim.x);" in graph_kernel
    assert "for (long long pos = blockIdx.x; pos < count; pos += count_stride)" in graph_kernel
    assert "kMaxSelectedGraphBlocks" in launch
    assert "std::min(active_capacity, static_cast<long long>(kMaxSelectedGraphBlocks))" in launch
