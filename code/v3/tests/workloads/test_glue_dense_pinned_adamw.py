"""CPU controls for the ordinary GLUE optimiser boundary."""

from __future__ import annotations

import copy
import json
import os
import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from cat.common import derive_seed
from cat.flops import PartialStepFlops
from experiments.config import load_and_validate_config
from experiments import outputs
from experiments.training import _run_step_transaction, resolve_training_step
from experiments.workloads import _reference, glue
from tests.experiments import test_partial_flop_transaction_publication as publication_fixture


@pytest.fixture
def cpu_seed_boundary(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Substitute CPU-only seeding and restore both caller RNG states."""
    saved_cpu = torch.random.get_rng_state().clone()
    saved_python = random.getstate()
    real_fork_rng = torch.random.fork_rng
    calls: list[tuple[str, int]] = []

    def cpu_manual_seed(seed: int) -> torch.Generator:
        """Seed the actual CPU default generator."""
        calls.append(("torch", int(seed)))
        return torch.random.default_generator.manual_seed(int(seed))

    def cpu_seed_process(config: Any) -> None:
        """Seed the fixture's Python and CPU streams from the config."""
        root = int(config.experiment.seed)
        calls.append(("process", root))
        random.seed(derive_seed(root, "python"))
        cpu_manual_seed(derive_seed(root, "torch_cpu"))

    def cpu_fork_rng(*args: Any, **kwargs: Any) -> Any:
        """Allow the two expected fork calls without accessing a device."""
        if args or set(kwargs) != {"devices"} or kwargs["devices"] not in ([], [0]):
            raise AssertionError("unexpected fork_rng request")
        return real_fork_rng(devices=[])

    try:
        with monkeypatch.context() as patch:
            patch.setattr(glue, "seed_process", cpu_seed_process)
            patch.setattr(torch, "manual_seed", cpu_manual_seed)
            patch.setattr(torch.random, "fork_rng", cpu_fork_rng)
            patch.setattr(torch.cuda, "current_device", lambda: 0)
            yield calls
    finally:
        torch.random.set_rng_state(saved_cpu)
        random.setstate(saved_python)
        assert torch.equal(torch.random.get_rng_state(), saved_cpu)
        assert random.getstate() == saved_python


def test_glue_cpu_seed_boundary_restores_state(cpu_seed_boundary: Any) -> None:
    """Seed both CPU streams without using a device seed API."""
    config = load_and_validate_config(
        "configs/paper-suite/bert_glue_full/sst2_baseline_torch/seed0/experiment.toml"
    )
    root = int(config.experiment.seed)
    glue.seed_process(config)
    actual_python = random.random()
    actual_torch = torch.rand(3)
    expected_python = random.Random(derive_seed(root, "python")).random()
    generator = torch.Generator().manual_seed(derive_seed(root, "torch_cpu"))
    assert actual_python == expected_python
    torch.testing.assert_close(actual_torch, torch.rand(3, generator=generator))
    assert cpu_seed_boundary == [("process", root), ("torch", derive_seed(root, "torch_cpu"))]


@pytest.mark.parametrize("kind", ["full", "peft"])
def test_glue_public_builder_binds_real_pinned_optimizer(
        monkeypatch: pytest.MonkeyPatch, cpu_seed_boundary: Any, kind: str) -> None:
    """Trace the real public BERT builder to its real pinned optimiser."""
    family = "bert_glue_full" if kind == "full" else "bert_glue_houlsby_peft"
    config = load_and_validate_config(f"configs/paper-suite/{family}/sst2_baseline_torch/seed0/experiment.toml")
    config = replace(config, data=replace(config.data, batch_size=1, eval_batch_size=1,
                                          num_workers=0, pin_memory=False),
                     training=replace(config.training, max_steps=3))
    glue._require_glue_config(config, expected_protocol=family)
    loader = [None, None, None]
    setup_calls: list[str] = []
    monkeypatch.setattr(glue, "_glue_checkpoint_dir", lambda _config: None)
    monkeypatch.setattr(glue, "require_cuda_config", lambda *_args: setup_calls.append("cuda_config"))
    monkeypatch.setattr(glue, "ensure_lowrank_extension_loaded", lambda *_args: setup_calls.append("extension"))
    monkeypatch.setattr(glue, "require_registered_ops", lambda *_args: setup_calls.append("registered_ops"))
    monkeypatch.setattr(glue, "build_glue_data", lambda _config: (loader, loader))
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self, *args, **kwargs: self)
    calls: list[Any] = []
    actual_builder = _reference.build_dense_optimiser
    if hasattr(glue, "build_dense_optimiser"):
        assert glue.build_dense_optimiser is actual_builder

    def spy(*args: Any, **kwargs: Any) -> Any:
        """Capture and return the real pinned optimiser result."""
        result = actual_builder(*args, **kwargs)
        calls.append((args, kwargs, result))
        return result

    monkeypatch.setattr(glue, "build_dense_optimiser", spy, raising=False)
    import transformers.utils as transformer_utils
    import transformers.utils.import_utils as transformer_import_utils

    torchvision_modules_before = {
        name for name in sys.modules if name == "torchvision" or name.startswith("torchvision.")
    }

    def no_torchvision() -> bool:
        """Declare the optional vision backend unavailable for this text-only test."""
        return False

    for module in (transformer_utils, transformer_import_utils):
        monkeypatch.setattr(module, "is_torchvision_available", no_torchvision)
        monkeypatch.setattr(module, "is_torchvision_v2_available", no_torchvision)
        assert module.is_torchvision_available is no_torchvision
        assert module.is_torchvision_v2_available is no_torchvision
    _, error_message = transformer_import_utils.BACKENDS_MAPPING["torchvision"]
    monkeypatch.setitem(transformer_import_utils.BACKENDS_MAPPING, "torchvision", (no_torchvision, error_message))
    assert transformer_import_utils.BACKENDS_MAPPING["torchvision"] == (no_torchvision, error_message)
    builder = glue.build_bert_glue_workload if kind == "full" else glue.build_houlsby_peft_workload
    workload = builder(config)
    from transformers import BertModel

    assert isinstance(workload.model.bert, BertModel)
    assert len(workload.model.bert.encoder.layer) == 12
    torchvision_modules_after = {
        name for name in sys.modules if name == "torchvision" or name.startswith("torchvision.")
    }
    assert torchvision_modules_after <= torchvision_modules_before
    assert len(calls) == 1
    optimiser, tag, spans = calls[0][2]
    assert workload.optimiser is optimiser
    assert isinstance(optimiser, torch.optim.AdamW)
    assert tag == "torch_pinned_optimiser_v1"
    assert setup_calls == ["cuda_config", "extension", "registered_ops"]
    assert cpu_seed_boundary.count(("process", int(config.experiment.seed))) == 1
    assert ("torch", derive_seed(int(config.experiment.seed), "model_initialisation")) in cpu_seed_boundary
    assert isinstance(workload.model, glue.BERTGlueModel if kind == "full" else glue.BERTGlueHoulsbyPEFT)
    assert len(workload.model.bert.encoder.layer) == 12
    assert workload.model.bert.config.hidden_size == 768
    if kind == "peft":
        assert len(workload.model.adapters) == 24
        assert all(not parameter.requires_grad for parameter in workload.model.bert.parameters())
        assert all(parameter not in optimiser.state for parameter in workload.model.bert.parameters())
    named = tuple(name for name, parameter in workload.model.named_parameters() if parameter.requires_grad)
    assert tuple(span.name for span in spans) == named == tuple(optimiser.cat_parameter_names)
    assert len(optimiser.param_groups) == 2
    assert {group["weight_decay"] for group in optimiser.param_groups} == {0.0, 0.01}
    assert all(group["foreach"] is False and group["fused"] is False for group in optimiser.param_groups)
    for span in spans:
        state = optimiser.state[span.parameter]
        assert span.parameter.grad is not None and span.parameter.grad.device.type == "cpu"
        assert state["exp_avg"].device.type == state["exp_avg_sq"].device.type == "cpu"
        assert state["step"].device.type == "cpu" and state["step"].item() == 0
    assert [group["members"] for group in workload._model_provenance["groups"]] == [
        [span.name for span in spans if any(span.parameter is parameter for parameter in group["params"])]
        for group in optimiser.param_groups
    ]


@pytest.mark.parametrize("kind", ["full", "peft"])
@pytest.mark.parametrize("step", [0, 2])
def test_glue_dense_provider_publishes_bert_ledger(kind: str, step: int) -> None:
    """Call the real provider independently of callbacks using synthetic facts."""
    family = "bert_glue_full" if kind == "full" else "bert_glue_houlsby_peft"
    config = load_and_validate_config(
        f"configs/paper-suite/{family}/sst2_baseline_torch/seed0/experiment.toml"
    )
    result = glue._glue_flop_provider(
        config=config,
        coordinate_count=20 if kind == "peft" else 10,
        trainable_count=10,
        component_ids=(),
        peft=kind == "peft",
        step=step,
        examples=1,
        runtime=None,
        selection=None,
        estimate=None,
        flop_facts={"coupled_active_coordinates": 0,
                    "coupled_dormant_coordinates": 0,
                    "decoupled_coordinates": 6,
                    "physical_norm_flops": 19},
    )
    assert isinstance(result, glue.StepFlops)
    assert result.section_flops["exact_values"] > 0
    assert result.section_flops["forward"] > 0
    assert result.section_flops["optimizer_state"] > 0
    assert result.section_flops["apply_update"] > 0
    assert result.section_flops["loss"] == glue.cross_entropy_forward_flops(1, glue.BERT_CLASS_COUNT)
    assert result.physical_norm_flops == 19


@pytest.mark.parametrize("batch", [1, 3])
def test_glue_peft_forward_ledger_includes_exact_gelu(batch: int) -> None:
    """Keep BERT GELU work explicit while retaining adapter forward work."""
    ledgers = {}
    for kind, family in (("full", "bert_glue_full"), ("peft", "bert_glue_houlsby_peft")):
        config = load_and_validate_config(
            f"configs/paper-suite/{family}/sst2_baseline_torch/seed0/experiment.toml"
        )
        ledgers[kind] = glue._glue_flop_provider(
            config=config, coordinate_count=20 if kind == "peft" else 10,
            trainable_count=10, component_ids=(), peft=kind == "peft", step=0,
            examples=batch, runtime=None, selection=None, estimate=None,
            flop_facts={"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
                        "decoupled_coordinates": 6, "physical_norm_flops": 19},
        )
        ledger = ledgers[kind]
        assert isinstance(ledger, glue.StepFlops)
        assert ledger.operation_sections["glue_forward_non_gelu"] == "forward"
        assert ledger.section_flops["forward"] > 0
        assert ledger.section_flops["exact_values"] > 0
        assert ledger.section_flops["loss"] == glue.cross_entropy_forward_flops(batch, 2)
        assert ledger.physical_norm_flops == 19
        assert ledger.operation_flops["glue_exact_gelu_forward"] > 0

    tokens = batch * 128
    actual_adapter_work = (ledgers["peft"].operation_flops["glue_forward_non_gelu"]
                           - ledgers["full"].operation_flops["glue_forward_non_gelu"])
    assert actual_adapter_work > 0
    assert ledgers["peft"].operation_flops["glue_exact_gelu_forward"] == ledgers["full"].operation_flops[
        "glue_exact_gelu_forward"
    ]


def test_glue_cat_callbacks_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retain CAT update ownership and its selected estimator FLOP path."""
    import inspect
    from tests.workloads.test_glue_workload import test_glue_dormant_semantics_use_public_runtime_estimator_name

    source = inspect.getsource(glue._build_workload)
    assert "forward_fn=cat_forward" in source
    assert "exact_fn=cat_exact" in source
    assert "GLUE CAT updates are owned by CATStep." in source
    test_glue_dormant_semantics_use_public_runtime_estimator_name(monkeypatch)


@pytest.mark.parametrize("replacement", ["parameter", "storage", "unchanged"])
@pytest.mark.parametrize("boundary", ["forward", "acquire", "prepare", "apply"])
def test_glue_dense_rejects_changed_binding_at_each_boundary(
        monkeypatch: pytest.MonkeyPatch, cpu_seed_boundary: Any, replacement: str, boundary: str) -> None:
    """Reject changed setup bindings before each ordinary mutation boundary."""
    class SmallClassifier(torch.nn.Module):
        """Use real forward and backward while counting model calls."""

        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(3, 2)
            self.forward_calls = 0

        def forward(self, batch: dict[str, torch.Tensor], *, global_step: int) -> torch.Tensor:
            self.forward_calls += 1
            return self.linear(batch["features"])

    config = load_and_validate_config(
        "configs/paper-suite/bert_glue_full/sst2_baseline_torch/seed0/experiment.toml"
    )
    config = replace(config, data=replace(config.data, batch_size=1, eval_batch_size=1,
                                          num_workers=0, pin_memory=False),
                     training=replace(config.training, max_steps=3))
    loader = [None, None, None]
    monkeypatch.setattr(glue, "require_cuda_config", lambda *_args: None)
    monkeypatch.setattr(glue, "ensure_lowrank_extension_loaded", lambda *_args: None)
    monkeypatch.setattr(glue, "require_registered_ops", lambda *_args: None)
    monkeypatch.setattr(glue, "build_glue_data", lambda _config: (loader, loader))
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self, *args, **kwargs: self)
    workload = glue._build_workload(config, SmallClassifier)
    optimiser = workload.optimiser
    original = workload.model.linear.weight
    parameters = tuple(workload.model.parameters())
    for parameter in parameters:
        parameter.grad.fill_(3.0)
    batch = {"features": torch.tensor([[1.0, -2.0, 0.5]]), "labels": torch.tensor([1])}
    calls = {"step": 0, "backward": 0}
    real_step = optimiser.step

    def counted_step(*args: Any, **kwargs: Any) -> Any:
        """Count actual optimiser steps while retaining the real operation."""
        calls["step"] += 1
        return real_step(*args, **kwargs)

    monkeypatch.setattr(optimiser, "step", counted_step)
    prediction = loss = gradients = None

    def run_forward() -> None:
        nonlocal prediction, loss
        prediction = workload.forward(None, batch, step=0)
        loss = workload.loss(prediction, batch, step=0)
        loss.register_hook(lambda grad: calls.__setitem__("backward", calls["backward"] + 1))

    def acquire() -> None:
        nonlocal gradients
        gradients = workload.acquire_exact(None, loss, step=0)

    def prepare() -> None:
        workload.prepare_optimizer_state(None, gradients, None, step=0)

    def apply() -> Any:
        return workload.apply_update(None, gradients, None, step=0)

    actions = {"forward": run_forward, "acquire": acquire, "prepare": prepare, "apply": apply}
    ordered = ("forward", "acquire", "prepare", "apply")
    for name in ordered[:ordered.index(boundary)]:
        actions[name]()
    if replacement == "parameter":
        workload.model.linear.weight = torch.nn.Parameter(original.detach().clone())
    elif replacement == "storage":
        original.data = original.detach().clone()

    def snapshot() -> tuple[Any, ...]:
        """Capture setup owners, current registration and mutable optimiser facts."""
        tensors = (*parameters, workload.model.linear.weight)
        grads = tuple((id(p.grad), None if p.grad is None else p.grad.detach().clone()) for p in tensors)
        scratch = tuple(getattr(optimiser, name).clone() for name in
                        ("cat_partial_norms", "cat_total_norm", "cat_clip_scale", "cat_finite_flag"))
        return (tuple(p.detach().clone() for p in tensors), grads, copy.deepcopy(optimiser.state_dict()),
                scratch, torch.random.get_rng_state().clone(), workload.model.forward_calls,
                getattr(workload.model, "_native_state", None), dict(calls))

    def same(actual: Any, expected: Any) -> None:
        """Compare nested state without relying on tensor truth values."""
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        elif isinstance(expected, dict):
            assert actual.keys() == expected.keys()
            for key in expected:
                same(actual[key], expected[key])
        elif isinstance(expected, (tuple, list)):
            assert type(actual) is type(expected) and len(actual) == len(expected)
            for left, right in zip(actual, expected, strict=True):
                same(left, right)
        else:
            assert actual == expected

    if replacement != "unchanged":
        before = snapshot()
        with pytest.raises(glue.CATConfigurationError, match="(?i)(parameter|storage|binding|replac)"):
            actions[boundary]()
        same(snapshot(), before)
        assert calls["step"] == 0
    else:
        for name in ordered[ordered.index(boundary):]:
            actions[name]()
        assert calls == {"step": 1, "backward": 1}
        assert all(optimiser.state[p]["step"].item() == 1 for p in parameters)


def test_glue_dense_acquisition_accepts_transaction_signature(
        monkeypatch: pytest.MonkeyPatch, cpu_seed_boundary: Any) -> None:
    """Acquire actual dense gradients without a CAT-owned output buffer."""
    class SmallClassifier(torch.nn.Module):
        """Provide a small differentiable classifier for the GLUE callback."""

        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(3, 2)

        def forward(self, batch: dict[str, torch.Tensor], *, global_step: int) -> torch.Tensor:
            return self.linear(batch["features"])

    config = load_and_validate_config(
        "configs/paper-suite/bert_glue_full/sst2_baseline_torch/seed0/experiment.toml"
    )
    config = replace(config, data=replace(config.data, batch_size=1, eval_batch_size=1,
                                          num_workers=0, pin_memory=False),
                     training=replace(config.training, max_steps=3))
    loader = [None, None, None]
    monkeypatch.setattr(glue, "require_cuda_config", lambda *_args: None)
    monkeypatch.setattr(glue, "ensure_lowrank_extension_loaded", lambda *_args: None)
    monkeypatch.setattr(glue, "require_registered_ops", lambda *_args: None)
    monkeypatch.setattr(glue, "build_glue_data", lambda _config: (loader, loader))
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self, *args, **kwargs: self)
    workload = glue._build_workload(config, SmallClassifier)
    batch = {"features": torch.tensor([[1.0, -2.0, 0.5]]), "labels": torch.tensor([1])}
    prediction = workload.forward(None, batch, step=0)
    loss = workload.loss(prediction, batch, step=0)
    gradients = workload.acquire_exact(None, loss, step=0)
    parameters = tuple(workload.model.parameters())
    assert isinstance(gradients, tuple)
    assert len(gradients) == len(parameters)
    assert all(gradient is parameter.grad for gradient, parameter in zip(gradients, parameters, strict=True))
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert any(torch.count_nonzero(gradient) for gradient in gradients)


@pytest.mark.parametrize("kind", ["full", "peft", "conditional"])
def test_glue_dense_callbacks_match_adamw(
        monkeypatch: pytest.MonkeyPatch, cpu_seed_boundary: Any, kind: str) -> None:
    """Compare three real GLUE transactions with independent pinned AdamW."""
    class SmallGLUE(torch.nn.Module):
        """Keep a real adapter, classifier, normalisation and optional frozen backbone."""

        def __init__(self) -> None:
            super().__init__()
            self.backbone = torch.nn.Linear(3, glue.BERT_WIDTH)
            if kind == "peft":
                self.backbone.requires_grad_(False)
            self.adapter = glue.HoulsbyAdapter(stream_seed=31)
            self.norm = torch.nn.LayerNorm(glue.BERT_WIDTH)
            self.classifier = torch.nn.Linear(glue.BERT_WIDTH, 2)

        def forward(self, batch: dict[str, torch.Tensor], *, global_step: int) -> torch.Tensor:
            hidden = self.backbone(batch["features"])
            return self.classifier(self.norm(self.adapter(hidden)))

    class SectionRecorder:
        """Permit the actual transaction to execute its ordered section boundaries."""

        def begin_step(self, step: int) -> None:
            pass

        def end_step(self, step: int, *, outcome: str) -> None:
            pass

        def begin_section(self, section: str, step: int) -> None:
            pass

        def end_section(self, section: str, step: int, *, outcome: str) -> None:
            pass

        def write_value(self, name: str, value: Any) -> None:
            pass

        def record_calculated_step_flops(self, **kwargs: Any) -> None:
            pass

        def record_language_activity(self, *args: Any, **kwargs: Any) -> None:
            pass

        def record_completed_work(self, *args: Any, **kwargs: Any) -> None:
            pass

    family = "bert_glue_houlsby_peft" if kind == "peft" else "bert_glue_full"
    variant = "sst2_dense_conditional_adam" if kind == "conditional" else "sst2_baseline_torch"
    config = load_and_validate_config(f"configs/paper-suite/{family}/{variant}/seed0/experiment.toml")
    config = replace(config, data=replace(config.data, batch_size=1, eval_batch_size=1,
                                          num_workers=0, pin_memory=False),
                     training=replace(config.training, max_steps=3))
    loader = [None, None, None]
    monkeypatch.setattr(glue, "require_cuda_config", lambda *_args: None)
    monkeypatch.setattr(glue, "ensure_lowrank_extension_loaded", lambda *_args: None)
    monkeypatch.setattr(glue, "require_registered_ops", lambda *_args: None)
    monkeypatch.setattr(glue, "build_glue_data", lambda _config: (loader, loader))
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self, *args, **kwargs: self)
    workload = glue._build_workload(config, SmallGLUE)
    workload.data_to_device = lambda batch, *, step: batch
    oracle = copy.deepcopy(workload.model)
    named_oracle = tuple((name, p) for name, p in oracle.named_parameters() if p.requires_grad)
    decay = [p for name, p in named_oracle if name.endswith("weight") and p.ndim > 1]
    no_decay = [p for name, p in named_oracle if not (name.endswith("weight") and p.ndim > 1)]
    independent = torch.optim.AdamW(
        [{"params": decay, "weight_decay": config.optimizer.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=config.optimizer.learning_rate, betas=(config.optimizer.beta1, config.optimizer.beta2),
        eps=config.optimizer.eps, foreach=False, fused=False, capturable=False,
    )
    actual_parameters = tuple((name, p) for name, p in workload.model.named_parameters() if p.requires_grad)
    frozen_before = {name: p.detach().clone() for name, p in workload.model.named_parameters() if not p.requires_grad}
    captured: list[tuple[torch.Tensor, ...]] = []
    original_prepare = workload.prepare_optimizer_state

    def observe_prepare(selection: Any, exact: Any, estimate: Any, *, step: int) -> None:
        """Capture the actual pre-clipping gradients before real preparation."""
        captured.append(tuple(p.grad.detach().clone() for _, p in actual_parameters))
        original_prepare(selection, exact, estimate, step=step)

    workload.prepare_optimizer_state = observe_prepare
    recorder = SectionRecorder()
    resolved = resolve_training_step(config, workload, None, workload.optimiser)
    batch = {"features": torch.tensor([[2.0, -1.0, 0.5]]), "labels": torch.tensor([1])}
    gradient_ids = tuple(id(p.grad) for _, p in actual_parameters)
    scales: list[float] = []
    rates = (float(config.optimizer.learning_rate), float(config.optimizer.learning_rate), 0.0)
    for step, rate in enumerate(rates):
        independent.zero_grad(set_to_none=True)
        oracle_loss = torch.nn.functional.cross_entropy(oracle(batch, global_step=step), batch["labels"])
        oracle_loss.backward()
        oracle_gradients = tuple(p.grad.detach().clone() for _, p in named_oracle)
        norm = torch.linalg.vector_norm(torch.cat([g.flatten().double() for g in oracle_gradients])).item()
        scale = min(1.0, float(config.optimizer.grad_clip_norm) / (norm + 1e-12))
        scales.append(scale)
        for _, parameter in named_oracle:
            parameter.grad.mul_(scale)
        for group in independent.param_groups:
            group["lr"] = rate
        result = _run_step_transaction(workload=workload, batch=batch, step=step,
                                       recorder=recorder, resolved_step=resolved)
        independent.step()
        torch.testing.assert_close(result["loss"], oracle_loss)
        for (name, actual), (oracle_name, expected), before_clip, gradient in zip(
                actual_parameters, named_oracle, captured[-1], oracle_gradients, strict=True):
            assert name == oracle_name
            torch.testing.assert_close(before_clip, gradient, rtol=2e-5, atol=2e-6)
            torch.testing.assert_close(actual.grad, expected.grad, rtol=2e-5, atol=2e-6)
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
            for key in ("step", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(workload.optimiser.state[actual][key], independent.state[expected][key])
        assert tuple(id(p.grad) for _, p in actual_parameters) == gradient_ids
        assert all(group["lr"] == rate for group in workload.optimiser.param_groups)
    assert min(scales) < 1.0 and rates[-1] == 0.0 and rates[0] > 0.0
    assert isinstance(workload.optimiser, torch.optim.AdamW)
    assert workload._model_provenance["parameters"]
    for name, parameter in workload.model.named_parameters():
        if name in frozen_before:
            assert torch.equal(parameter, frozen_before[name]) and parameter.grad is None


@pytest.mark.parametrize("kind", ["full", "peft"])
def test_glue_dense_partial_flops_publication(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpu_seed_boundary: Any, kind: str) -> None:
    """Publish actual GLUE update facts through the existing small host fixture.

    The saved fixture configuration is MNIST and the model is a small GLUE-shaped
    classifier. The fixed BERT forward ledger is not that classifier's FLOP count.
    """
    family = "bert_glue_full" if kind == "full" else "bert_glue_houlsby_peft"
    config = load_and_validate_config(
        f"configs/paper-suite/{family}/sst2_baseline_torch/seed0/experiment.toml"
    )
    config = replace(config, data=replace(config.data, batch_size=1, eval_batch_size=1,
                                          num_workers=0, pin_memory=False),
                     training=replace(config.training, max_steps=3))
    probe = glue._glue_flop_provider(
        config=config, coordinate_count=20 if kind == "peft" else 10,
        trainable_count=10, component_ids=(), peft=kind == "peft", step=0,
        examples=1, runtime=None, selection=None, estimate=None,
        flop_facts={"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
                    "decoupled_coordinates": 6, "physical_norm_flops": 19},
    )
    assert isinstance(probe, glue.StepFlops)
    loader = [None, None, None]
    monkeypatch.setattr(glue, "require_cuda_config", lambda *_args: None)
    monkeypatch.setattr(glue, "ensure_lowrank_extension_loaded", lambda *_args: None)
    monkeypatch.setattr(glue, "require_registered_ops", lambda *_args: None)
    monkeypatch.setattr(glue, "build_glue_data", lambda _config: (loader, loader))
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self, *args, **kwargs: self)

    class SmallGLUE(torch.nn.Module):
        """Run a real classifier with an adapter and optional frozen backbone."""

        def __init__(self) -> None:
            super().__init__()
            self.backbone = torch.nn.Linear(1, glue.BERT_WIDTH)
            if kind == "peft":
                self.backbone.requires_grad_(False)
            self.adapter = glue.HoulsbyAdapter(stream_seed=31)
            self.norm = torch.nn.LayerNorm(glue.BERT_WIDTH)
            self.classifier = torch.nn.Linear(glue.BERT_WIDTH, 2)

        def forward(self, batch: dict[str, torch.Tensor], *, global_step: int) -> torch.Tensor:
            return self.classifier(self.norm(self.adapter(self.backbone(batch["features"]))))

    class GLUEProviderTransaction(publication_fixture._Transaction):
        """Use GLUE callbacks in the existing host transaction and recorder."""

        def __init__(self, fixture_kind: str) -> None:
            super().__init__(fixture_kind)
            self.glue_workload = glue._build_workload(config, SmallGLUE)
            self.model = self.glue_workload.model
            self.optimiser = self.glue_workload.optimiser
            self.completed_facts: list[Any] = []
            self.completed_fact_values: list[dict[str, int]] = []
            self.ledgers: list[Any] = []
            self.rates: list[float] = []

        def data_to_device(self, batch: Any, *, step: int) -> Any:
            return {"features": batch[0], "labels": torch.tensor([1], dtype=torch.int64)}

        def forward(self, selection: Any, batch: Any, *, step: int) -> Any:
            return self.glue_workload.forward(selection, batch, step=step)

        def loss(self, prediction: Any, batch: Any, *, step: int) -> Any:
            return self.glue_workload.loss(prediction, batch, step=step)

        def acquire_exact(self, selection: Any, loss: Any, *, step: int) -> Any:
            return self.glue_workload.acquire_exact(selection, loss, step=step)

        def prepare_optimizer_state(self, selection: Any, exact: Any, estimate: Any, *, step: int) -> None:
            self.glue_workload.prepare_optimizer_state(selection, exact, estimate, step=step)

        def apply_update(self, selection: Any, exact: Any, estimate: Any, *, step: int) -> Any:
            result = self.glue_workload.apply_update(selection, exact, estimate, step=step)
            self.completed_facts.append(result.flop_facts)
            self.completed_fact_values.append(dict(result.flop_facts))
            self.rates.append(float(self.optimiser.param_groups[0]["lr"]))
            return result

        def step_flops(self, *, step: int, selection: Any, **kwargs: Any) -> Any:
            self.calls.append((step, selection))
            assert kwargs["flop_facts"] == self.completed_fact_values[step]
            ledger = self.glue_workload.step_flops(step=step, selection=selection, **kwargs)
            self.ledgers.append(ledger)
            return ledger

    monkeypatch.setattr(publication_fixture, "_Transaction", GLUEProviderTransaction)
    original_preallocate = publication_fixture.UnifiedMeasurements._preallocate_selector_count_snapshots
    original_record = publication_fixture.UnifiedMeasurements.record_calculated_step_flops
    reached: list[int] = []

    def preallocate_host_snapshots(recorder: Any) -> None:
        """Install host storage to exercise the allocated-snapshot control path."""
        original_preallocate(recorder)
        recorder._dormant_clip_scale_snapshots = torch.empty(recorder.event_capacity, dtype=torch.bool)
        recorder._optimiser_fact_snapshots = torch.empty((recorder.event_capacity, 4), dtype=torch.int64)

    def record_with_host_snapshots(recorder: Any, **kwargs: Any) -> None:
        """Check actual producer facts and delegate to the real recorder."""
        assert recorder._dormant_clip_scale_snapshots is not None
        assert recorder._optimiser_fact_snapshots is not None
        assert all(type(value) is int for value in kwargs["flop_facts"].values())
        assert kwargs["flop_facts"] is recorder.workload.completed_facts[kwargs["step"]]
        assert kwargs["flop_facts"] == recorder.workload.completed_fact_values[kwargs["step"]]
        reached.append(kwargs["step"])
        original_record(recorder, **kwargs)

    monkeypatch.setattr(publication_fixture.UnifiedMeasurements, "_preallocate_selector_count_snapshots",
                        preallocate_host_snapshots)
    monkeypatch.setattr(publication_fixture.UnifiedMeasurements, "record_calculated_step_flops",
                        record_with_host_snapshots)
    root = tmp_path / "published"
    workload, result = publication_fixture._transaction(root, "immediate", "complete")
    assert reached == [0, 1, 2]
    assert [step for step, _ in workload.calls] == [0, 1, 2]
    assert len(workload.completed_facts) == 3 and all(facts is not None for facts in workload.completed_facts)
    assert workload.rates[0] > 0.0 and workload.rates[-1] == 0.0
    assert all(isinstance(ledger, glue.StepFlops) for ledger in workload.ledgers)
    trainable = tuple(p for p in workload.model.parameters() if p.requires_grad)
    expected_decay = sum(p.numel() for name, p in workload.model.named_parameters()
                         if p.requires_grad and name.endswith("weight") and p.ndim > 1)
    expected_norm = 2 * sum(p.numel() for p in trainable) + 2 * len(trainable)
    for ledger, facts in zip(workload.ledgers, workload.completed_facts, strict=True):
        assert ledger.section_flops["loss"] == glue.cross_entropy_forward_flops(1, glue.BERT_CLASS_COUNT)
        assert int(facts["coupled_active_coordinates"]) == 0
        assert int(facts["coupled_dormant_coordinates"]) == 0
        assert int(facts["decoupled_coordinates"]) == expected_decay
        assert int(facts["physical_norm_flops"]) == expected_norm
        assert ledger.physical_norm_flops == expected_norm
    assert outputs.load_ordinary_status(root).state == "completed"
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert summary["checks"]["quality"]["state"] == "ok"
    assert summary["checks"]["flops"]["state"] == "ok"
    assert summary["flops"]["training_flops"] is not None
    assert all(row["step_flops"] is not None for row in rows)
    assert all(row["section_flops"]["exact_values"] is not None for row in rows)
    assert all(row["section_flops"]["prepare_exact_values"] == 0 for row in rows)
    for row, ledger in zip(rows, workload.ledgers, strict=True):
        assert row["operation_flops"]["glue_forward_non_gelu"] == ledger.operation_flops["glue_forward_non_gelu"]
        assert row["operation_sections"]["glue_forward_non_gelu"] == "forward"
        assert row["section_flops"]["forward"] is not None
        assert row["section_flops"]["loss"] == glue.cross_entropy_forward_flops(1, glue.BERT_CLASS_COUNT)
    assert not summary["checks"]["flops"]["errors"]
    kwargs = {"expected_digest": result["digest"], "expected_execution_identity": result["identity"],
              "required_artifacts": result["required"]}
    def saved_bytes(directory: Path, name: str) -> bytes:
        """Read fixture-owned output with the existing Windows path conversion."""
        with open(outputs._os_path(directory / name), "rb") as stream:
            return stream.read()

    before = {name: saved_bytes(root, name) for name in outputs._actual_relative_files(root)}
    assert outputs.verify_ordinary_reusable_or_block(root, **kwargs) == root
    assert before == {name: saved_bytes(root, name) for name in before}
    damaged = tmp_path / "damaged"
    damaged.mkdir()
    for name, data in before.items():
        path = damaged / name
        os.makedirs(outputs._os_path(path.parent), exist_ok=True)
        with open(outputs._os_path(path), "xb") as stream:
            stream.write(data)
    summary["flops"]["training_flops"] = 1
    outputs.write_json_atomic(damaged / "summary.json", summary)
    with pytest.raises(outputs.ExistingResultError, match="FLOP"):
        outputs.verify_ordinary_reusable_or_block(damaged, **kwargs)
