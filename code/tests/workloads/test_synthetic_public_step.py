"""Focused public CAT integration proof for the generated-gradient workload."""

from __future__ import annotations

import inspect
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from cat import CATOptions
from cat.options import ConstantSchedule, OptimizerOptions

from experiments.config import load_and_validate_config
from experiments.workloads import synthetic
from experiments.workloads import _reference


def _short_cat_config(repository_root: Path) -> Any:
    """Return the real generated-gradient CAT config shortened to one step."""

    config = load_and_validate_config(
        repository_root / "configs/test-suite/synthetic_gradient/reference_condition/experiment.toml"
    )
    return replace(
        config,
        cat=replace(config.cat, warmup_steps=0),
        raw={**config.raw, "test_only_shortened_trajectory": True},
        training=replace(
            config.training,
            max_steps=1,
            update_rule=config.optimizer.rule,
            learning_rate=config.optimizer.learning_rate,
            weight_decay=config.optimizer.weight_decay,
            grad_clip_norm=config.optimizer.grad_clip_norm,
        ),
    )


@pytest.mark.cuda
def test_generated_gradient_public_cat_step_executes_one_cuda_step(repository_root: Path) -> None:
    """Build one public CATStep and complete its first generated-gradient transaction."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")

    workload = synthetic.build_generated_gradient_workload(_short_cat_config(repository_root))
    assert workload.cat_step is not None

    batch = next(iter(workload.train_loader))
    device_batch = workload.data_to_device(batch, step=0)
    outputs = workload.cat_step.step(device_batch, global_step=0)
    torch.cuda.synchronize()

    assert outputs.global_step == 0
    assert outputs.prediction is None
    assert outputs.loss is None
    assert workload.cat_step.report()["completed_global_step"] == 0
    assert all(parameter.device.type == "cuda" for parameter in workload.model.parameters())


def test_generated_gradient_public_step_has_no_legacy_cat_runtime_symbols() -> None:
    """Keep this slice independent from the deleted cat.cat runtime surface."""

    source = inspect.getsource(synthetic.build_generated_gradient_workload)
    forbidden = ("cat" + ".cat", "CAT" + "Runtime", "apply_" + "CAT")
    assert all(symbol not in source for symbol in forbidden)


def test_public_cat_step_forwards_original_selection_tensors(monkeypatch: pytest.MonkeyPatch) -> None:
    """The public adapter passes CAT-owned tensors without constructing a selection object."""

    captured: dict[str, Any] = {}
    active_indices = torch.tensor([3, 5, 7], dtype=torch.int64)
    active_count = torch.tensor(2, dtype=torch.int64)

    def forward_fn(batch: Any, *, active_indices: Any, active_count: Any, step: int) -> str:
        captured["forward"] = (batch, active_indices, active_count, step)
        return "prediction"

    def exact_fn(
        loss: Any,
        *,
        active_indices: Any,
        active_count: Any,
        exact_out: Any,
        step: int,
    ) -> None:
        captured["exact"] = (
            loss,
            active_indices,
            active_count,
            step,
        )
        exact_out.zero_()

    def fake_build_cat_step(model: Any, **kwargs: Any) -> Any:
        captured["model"] = model
        captured.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(
        _reference,
        "public_cat_options",
        lambda _config: (
            CATOptions(seed=0, closure="gradient", compute_level="tensor", planned_steps=1, active_count=1,
                       optimizer=OptimizerOptions(
                           rule="sgd", learning_rate=0.1, weight_decay=0.0,
                           weight_decay_mode="none", weight_decay_scope="none",
                           grad_clip_norm=0.0, grad_clip_scope="none", momentum=None,
                           beta1=None, beta2=None, eps=None, lr_schedule=ConstantSchedule(),
                       )),
            object(),
            object(),
            object(),
        ),
    )
    monkeypatch.setattr(_reference, "build_cat_step", fake_build_cat_step)
    _reference.build_public_cat_step(
        config=object(),
        model=torch.nn.Linear(1, 1),
        forward_fn=forward_fn,
        loss_fn=lambda prediction, batch, *, step: torch.tensor(0.0),
        exact_fn=exact_fn,
        planned_steps=1,
    )

    batch = object()
    prediction = captured["model"](
        batch,
        active_indices=active_indices,
        active_count=active_count,
        global_step=4,
        recorder=None,
    )
    exact_out = torch.zeros(8)
    captured["exact_values_fn"](
        batch,
        prediction,
        object(),
        active_indices=active_indices,
        active_count=active_count,
        exact_out=exact_out,
        global_step=4,
        recorder=None,
    )

    assert captured["forward"][0] is batch
    assert captured["forward"][1] is active_indices
    assert captured["forward"][2] is active_count
    assert captured["forward"][3] == 4
    assert captured["exact"][1] is active_indices
    assert captured["exact"][2] is active_count
    assert captured["exact"][3:] == (4,)
