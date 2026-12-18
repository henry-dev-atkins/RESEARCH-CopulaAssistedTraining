"""Confirmed-prefix evidence for temporal-fill dense acquisition."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from experiments.metrics.evidence import runtime_checkpoint_evidence


def _runtime(history: list[int]) -> SimpleNamespace:
    """Build host-only temporal evidence with the supplied acquisition history."""

    return SimpleNamespace(
        estimator=object(),
        _temporal_fill_report={
            "dense_exact_gradient_materialised_count": 0,
            "temporal_fill_truth_firewall_passed": True,
        },
        _temporal_fill_dense_gradient_steps=history,
    )


def test_report_filters_acquisitions_by_confirmed_prefix() -> None:
    """A report counts only acquisitions before its exclusive boundary."""

    empty = runtime_checkpoint_evidence(_runtime([]), completed_global_step=3, checkpoint_id=None)
    assert empty["temporal_fill_report"]["dense_exact_gradient_materialised_count"] == 0
    runtime = _runtime([0, 1, 3])
    for boundary, expected in ((0, 0), (2, 2), (3, 2), (4, 3)):
        report = runtime_checkpoint_evidence(runtime, completed_global_step=boundary, checkpoint_id=None)
        assert report["temporal_fill_report"]["dense_exact_gradient_materialised_count"] == expected


def test_report_keeps_prior_evidence_immutable() -> None:
    """Later acquisition cannot change a previously returned evidence snapshot."""

    runtime = _runtime([0])
    prior = runtime_checkpoint_evidence(runtime, completed_global_step=1, checkpoint_id=None)
    runtime._temporal_fill_dense_gradient_steps.append(1)
    later = runtime_checkpoint_evidence(runtime, completed_global_step=2, checkpoint_id=None)
    assert prior["temporal_fill_report"]["dense_exact_gradient_materialised_count"] == 1
    assert later["temporal_fill_report"]["dense_exact_gradient_materialised_count"] == 2
    assert prior["temporal_fill_report"]["temporal_fill_truth_firewall_passed"] is True


@pytest.mark.parametrize("history", [[-1], [0, 0], [2, 1], [True], [1.0]])
def test_report_rejects_invalid_step_history(history: list[int]) -> None:
    """Invalid acquisition ordinals cannot produce factual prefix counts."""

    with pytest.raises((ValueError, RuntimeError)):
        runtime_checkpoint_evidence(_runtime(history), completed_global_step=3, checkpoint_id=None)


def _real_mnist_workload() -> object:
    """Build the real temporal-fill workload with prepared data and no loader workers."""

    from dataclasses import replace
    from pathlib import Path

    from experiments.config import load_and_validate_config
    from experiments.workloads import mnist

    config = load_and_validate_config(Path(
        "configs/diagnostics/temporal_fill/linear_mnist/zero/seed0/experiment.toml"
    ))
    config = replace(config, data=replace(config.data, num_workers=0))
    return mnist.build_linear_image_workload(
        config,
        dataset_name="MNIST",
        model_factory=mnist.MNISTLinear,
        allowed_use_cases={"linear_mnist"},
    )


@pytest.mark.cuda
@pytest.mark.skip(reason="Independent CUDA safety audit required")
def test_cuda_real_callback_early_return_and_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Count only completed dense acquisitions from the real MNIST callback."""

    import torch

    workload = _real_mnist_workload()
    runtime = workload.cat_step
    batch = workload.data_to_device(next(iter(workload.train_loader)), step=0)
    indices = torch.arange(7850, dtype=torch.int64, device="cuda")
    count = torch.tensor(1, dtype=torch.int64, device="cuda")
    selection = SimpleNamespace(
        active_indices=indices,
        diagnostics=SimpleNamespace(active_count_device=count),
    )
    exact_out = torch.empty(7850, dtype=torch.float32, device="cuda")
    prediction = workload.forward(selection, batch, step=0)
    loss = workload.loss(prediction, batch, step=0)
    workload.acquire_exact(selection, loss.detach(), step=0, exact_out=exact_out)
    assert runtime._temporal_fill_dense_gradient_steps == []

    def fail_backward(self: torch.Tensor, *args: object, **kwargs: object) -> None:
        """Inject an acquisition failure before any backward operation."""

        raise RuntimeError("injected backward failure")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "backward", fail_backward)
        with pytest.raises(RuntimeError, match="injected backward failure"):
            workload.acquire_exact(selection, loss, step=0, exact_out=exact_out)
    assert runtime._temporal_fill_dense_gradient_steps == []

    workload.acquire_exact(selection, loss, step=0, exact_out=exact_out)
    assert runtime._temporal_fill_dense_gradient_steps == [0]


@pytest.mark.cuda
@pytest.mark.skip(reason="Independent CUDA safety audit required")
def test_cuda_real_mnist_intermediate_confirmed_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare confirmed-prefix evidence with successful real callback backward calls."""

    import sys

    import torch

    workload = _real_mnist_workload()
    runtime = workload.cat_step
    original_backward = torch.Tensor.backward
    successful_steps: list[int] = []

    def record_backward(self: torch.Tensor, *args: object, **kwargs: object) -> None:
        """Record the callback ordinal only after the actual backward returns."""

        caller = sys._getframe(1)
        original_backward(self, *args, **kwargs)
        if caller.f_code.co_name == "cat_exact":
            successful_steps.append(caller.f_locals["step"])

    monkeypatch.setattr(torch.Tensor, "backward", record_backward)
    batches = iter(workload.train_loader)
    runtime.step(next(batches), global_step=0)
    runtime.step(next(batches), global_step=1)
    torch.cuda.current_stream().synchronize()
    report = runtime.report()
    assert report["completed_global_step"] == 1
    assert report["first_failed_step"] == -1
    assert report["runtime_error"] is None
    assert report["estimator_error"] is None
    prior = runtime_checkpoint_evidence(runtime, completed_global_step=2, checkpoint_id=None)

    runtime.step(next(batches), global_step=2)
    torch.cuda.current_stream().synchronize()
    report = runtime.report()
    assert report["completed_global_step"] == 2
    assert report["first_failed_step"] == -1
    assert report["runtime_error"] is None
    assert report["estimator_error"] is None
    prefix_two = runtime_checkpoint_evidence(runtime, completed_global_step=2, checkpoint_id=None)
    prefix_three = runtime_checkpoint_evidence(runtime, completed_global_step=3, checkpoint_id=None)
    assert successful_steps == [0, 1, 2]
    field = "dense_exact_gradient_materialised_count"
    assert prior["temporal_fill_report"][field] == 2
    assert prefix_two["temporal_fill_report"][field] == sum(step < 2 for step in successful_steps) == 2
    assert prefix_three["temporal_fill_report"][field] == sum(step < 3 for step in successful_steps) == 3
