"""Deterministic step-seeded dropout operation tests."""

from __future__ import annotations

import inspect
import os

import pytest
import torch

from cat.kernels.build import ensure_lowrank_extension_loaded
from experiments.workloads import StepSeededDropout


pytestmark = pytest.mark.cuda


@pytest.fixture(autouse=True)
def _load_native_dropout_ops() -> None:
    ensure_lowrank_extension_loaded(
        ".",
        os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"),
    )


def test_step_seeded_dropout_replays_one_deterministic_step_mask() -> None:
    first = StepSeededDropout(
        probability=0.5,
        root_seed=7,
        stable_module_id=3,
        maximum_shape=(2, 3),
    ).cuda()
    second = StepSeededDropout(
        probability=0.5,
        root_seed=7,
        stable_module_id=3,
        maximum_shape=(2, 3),
    ).cuda()
    first_value = torch.ones((2, 3), dtype=torch.float32, device="cuda", requires_grad=True)
    second_value = torch.ones((2, 3), dtype=torch.float32, device="cuda", requires_grad=True)
    first_out = first(first_value, global_step=5)
    second_out = second(second_value, global_step=5)
    first_out.backward(torch.ones_like(first_out))
    second_out.backward(torch.ones_like(second_out))

    assert torch.equal(first_out, second_out)
    assert torch.equal(first_value.grad, first_out.detach())
    assert torch.equal(second_value.grad, second_out.detach())


def test_step_seeded_dropout_uses_only_draw_ordinal_zero() -> None:
    source = inspect.getsource(StepSeededDropout._step_seed)

    assert "call_index" not in source
    assert ",\n            0,\n" in source


def test_step_seeded_dropout_requires_explicit_step_and_checks_shape() -> None:
    module = StepSeededDropout(
        probability=0.5,
        root_seed=1,
        stable_module_id=1,
        maximum_shape=(1, 1),
    ).cuda()
    with pytest.raises(RuntimeError, match="exceeds declared maximum_shape"):
        module(torch.ones((2, 1), dtype=torch.float32, device="cuda"), global_step=0)


def test_step_seeded_dropout_explicit_backward_reuses_forward_mask_once() -> None:
    module = StepSeededDropout(
        probability=0.5,
        root_seed=11,
        stable_module_id=5,
        maximum_shape=(2, 2),
    ).cuda()
    value = torch.ones((2, 2), dtype=torch.float32, device="cuda")
    output = module(value, global_step=3)
    explicit = module.backward_out(torch.ones_like(output))

    assert torch.equal(explicit, output)

    output = module(value, global_step=4)
    module.backward_out(torch.ones_like(output))


def test_step_seeded_dropout_has_no_prepare_or_finish_lifecycle() -> None:
    source = inspect.getsource(StepSeededDropout)

    assert "prepare_step" not in source
    assert "finish_step" not in source
    assert "bind_execution_context" not in source


def test_step_seeded_dropout_uses_setup_owned_buffers() -> None:
    module = StepSeededDropout(
        probability=0.5,
        root_seed=17,
        stable_module_id=2,
        maximum_shape=(2, 2),
    ).cuda()
    assert module.mask_buffer is not None
    assert module.output_buffer is not None
    assert module.backward_buffer is not None
    assert module.mask_buffer.dtype == torch.uint8
    mask_ptr = module.mask_buffer.data_ptr()
    output_ptr = module.output_buffer.data_ptr()
    backward_ptr = module.backward_buffer.data_ptr()

    value = torch.ones((2, 2), dtype=torch.float32, device="cuda", requires_grad=True)
    output = module(value, global_step=0)
    output.backward(torch.ones_like(output))

    assert module.mask_buffer.data_ptr() == mask_ptr
    assert module.output_buffer.data_ptr() == output_ptr
    assert module.backward_buffer.data_ptr() == backward_ptr


def test_native_dropout_contract_uses_uint8_mask_and_fp32_payloads() -> None:
    schema = str(torch.ops.CAT.seeded_dropout_backward_out.default._schema)
    assert schema.startswith("CAT::seeded_dropout_backward_out(")
    assert "float probability" in schema

    input_value = torch.ones((2, 2), dtype=torch.float32, device="cuda")
    count = torch.tensor(input_value.numel(), dtype=torch.int64, device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    mask = torch.empty((2, 2), dtype=torch.uint8, device="cuda")
    output = torch.empty_like(input_value)
    torch.ops.CAT.seeded_dropout_out(input_value, 0.5, 23, count, fatal, mask, output)
    gradient = torch.ones_like(input_value)
    gradient_out = torch.empty_like(input_value)
    torch.ops.CAT.seeded_dropout_backward_out(gradient, mask, 0.5, count, fatal, gradient_out)

    assert mask.dtype == torch.uint8
    assert torch.equal(output, gradient_out)


def test_native_dropout_contract_uses_uint8_mask_and_fp16_payloads() -> None:
    input_value = torch.ones((2, 2), dtype=torch.float16, device="cuda")
    count = torch.tensor(input_value.numel(), dtype=torch.int64, device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    mask = torch.empty((2, 2), dtype=torch.uint8, device="cuda")
    output = torch.empty_like(input_value)
    torch.ops.CAT.seeded_dropout_out(input_value, 0.5, 23, count, fatal, mask, output)
    gradient = torch.ones_like(input_value)
    gradient_out = torch.empty_like(input_value)
    torch.ops.CAT.seeded_dropout_backward_out(gradient, mask, 0.5, count, fatal, gradient_out)

    assert mask.dtype == torch.uint8
    assert output.dtype == torch.float16
    assert gradient_out.dtype == torch.float16
    assert torch.equal(output, gradient_out)


def test_step_seeded_dropout_supports_fp16_setup_owned_buffers() -> None:
    module = StepSeededDropout(
        probability=0.5,
        root_seed=23,
        stable_module_id=2,
        maximum_shape=(2, 2),
    ).cuda()
    value = torch.ones((2, 2), dtype=torch.float16, device="cuda", requires_grad=True)
    output = module(value, global_step=0)
    output.backward(torch.ones_like(output))

    assert output.dtype == torch.float16
    assert value.grad is not None
    assert value.grad.dtype == torch.float16
    assert module.mask_buffer.dtype == torch.uint8
    assert module.output_buffer_fp16.data_ptr() == output.data_ptr()


def test_step_seeded_dropout_has_no_hidden_contiguous_allocation_path() -> None:
    source = inspect.getsource(StepSeededDropout.forward)
    source += inspect.getsource(StepSeededDropout.backward_out)

    assert ".contiguous(" not in source
    assert "torch.empty(" not in source
    assert "empty_like(" not in source


def test_step_seeded_dropout_rejects_non_contiguous_backward_gradient() -> None:
    module = StepSeededDropout(
        probability=0.5,
        root_seed=19,
        stable_module_id=2,
        maximum_shape=(2, 2),
    ).cuda()
    value = torch.ones((2, 2), dtype=torch.float32, device="cuda")
    output = module(value, global_step=0)
    gradient = torch.ones((2, 2), dtype=torch.float32, device="cuda").t()

    with pytest.raises(RuntimeError, match="gradient must be contiguous"):
        module.backward_out(gradient)


def test_step_seeded_dropout_fails_when_native_support_is_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    module = StepSeededDropout(
        probability=0.5,
        root_seed=17,
        stable_module_id=2,
        maximum_shape=(2, 2),
    ).cuda()
    monkeypatch.setattr(torch.ops.CAT, "seeded_dropout_out", None)

    with pytest.raises(RuntimeError, match="requires native CAT dropout support"):
        module(torch.ones((2, 2), dtype=torch.float32, device="cuda"), global_step=0)
