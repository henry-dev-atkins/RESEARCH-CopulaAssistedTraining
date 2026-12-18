"""Direct dense path guard tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from cat.common import CATConfigurationError
from cat.dense_guard import DenseGuard
from cat.diagnostics import DensePathGuard


def _require_cuda() -> None:
    """Require the declared CUDA test device instead of substituting CPU."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")


def _guard() -> tuple[DenseGuard, DensePathGuard]:
    _require_cuda()
    counter = DenseGuard()
    return counter, DensePathGuard(
        counter,
        fixture_id="unit",
        enable_allocator_history=False,
        enable_native_cuda_api=False,
    )


def _selection(domain_size: int = 4) -> SimpleNamespace:
    return SimpleNamespace(domain_size=domain_size)


def test_dense_path_guard_rejects_ambient_verification_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Native verification must be selected by an explicit Boolean."""

    monkeypatch.setenv("CAT_VERIFY_CUDA_API", "1")
    counter = DenseGuard()
    with pytest.raises(CATConfigurationError, match="enable_native_cuda_api"):
        DensePathGuard(counter, fixture_id="unit", enable_native_cuda_api=None)  # type: ignore[arg-type]
    assert DensePathGuard(counter, fixture_id="unit", enable_native_cuda_api=False).enable_native_cuda_api is False


def test_dense_path_guard_restores_tensor_methods_after_nested_exit() -> None:
    """Nested guards with one fixture identity share and then restore one patch."""

    counter = DenseGuard()
    original_to, original_cpu = torch.Tensor.to, torch.Tensor.cpu
    outer = DensePathGuard(counter, fixture_id="unit", enable_allocator_history=False,
                           enable_native_cuda_api=False)
    inner = DensePathGuard(counter, fixture_id="unit", enable_allocator_history=False,
                           enable_native_cuda_api=False)
    with outer:
        patched_to, patched_cpu = torch.Tensor.to, torch.Tensor.cpu
        with inner:
            assert torch.Tensor.to is patched_to
            assert torch.Tensor.cpu is patched_cpu
        assert torch.Tensor.to is patched_to
    assert torch.Tensor.to is original_to
    assert torch.Tensor.cpu is original_cpu


def test_dense_path_guard_rejects_conflicting_nested_patch() -> None:
    """A second fixture cannot take ownership of active Tensor hooks."""

    counter = DenseGuard()
    outer = DensePathGuard(counter, fixture_id="outer", enable_allocator_history=False,
                           enable_native_cuda_api=False)
    inner = DensePathGuard(counter, fixture_id="inner", enable_allocator_history=False,
                           enable_native_cuda_api=False)
    with outer:
        with pytest.raises(CATConfigurationError, match="different fixture identities"):
            with inner:
                pass


@pytest.mark.parametrize(
    ("body", "counter"),
    (
        (lambda x: x.item(), "per_step_host_scalar_read_count"),
        (lambda x: x.to("cpu"), "cpu_or_implicit_transfer_count"),
    ),
)
def test_dense_path_guard_catches_scalar_reads_and_cpu_transfers(body, counter: str) -> None:
    dense_guard, path_guard = _guard()
    tensor = torch.ones((), device="cuda")

    with pytest.raises(CATConfigurationError, match="violated dense guard"):
        with path_guard:
            body(tensor)

    assert dense_guard.summary()[counter] == 1


def test_dense_path_guard_catches_global_concat_then_sort() -> None:
    dense_guard, path_guard = _guard()

    with pytest.raises(CATConfigurationError, match="violated dense guard"):
        with path_guard:
            torch.sort(torch.cat((torch.tensor([2], device="cuda"), torch.tensor([1], device="cuda"))))

    assert dense_guard.summary()["global_concat_sort_split_count"] == 1


@pytest.mark.parametrize(
    "body",
    (
        lambda x: torch.sort(x),
        lambda x: torch.argsort(x),
        lambda x: torch.unique(x),
        lambda x: torch.isin(x, x),
        lambda x: torch.nonzero(x > 0),
    ),
)
def test_dense_path_guard_catches_post_selection_membership_and_sort(body) -> None:
    dense_guard, path_guard = _guard()
    tensor = torch.tensor([2, 1, 3, 0], device="cuda")

    with pytest.raises(CATConfigurationError, match="violated dense guard"):
        with path_guard:
            path_guard.note_active_selection(_selection(tensor.numel()))
            body(tensor)

    assert dense_guard.summary()["post_selection_membership_or_sort_count"] == 1


def test_dense_path_guard_catches_full_domain_boolean_mask_after_selection() -> None:
    dense_guard, path_guard = _guard()
    tensor = torch.arange(4, device="cuda")

    with pytest.raises(CATConfigurationError, match="violated dense guard"):
        with path_guard:
            path_guard.note_active_selection(_selection(tensor.numel()))
            tensor[tensor >= 0]

    assert dense_guard.summary()["full_domain_mask_count"] == 1
