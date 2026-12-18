"""CPU checks for the ordinary linear image optimiser owner."""

from __future__ import annotations

from pathlib import Path
from copy import deepcopy
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from experiments.config import load_and_validate_config
from experiments.workloads import fashion_mnist, mnist
from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader


def _workload(monkeypatch: pytest.MonkeyPatch, fashion: bool = False,
              heldout: bool = False, native: bool = False) -> tuple[Any, Any, Any]:
    """Construct the real workload with CPU setup allocations and fixed data."""
    path = ("configs/test-suite/heldout_linear_mnist/producer/experiment.toml" if heldout else
            "configs/test-suite/fashion_linear/baseline_torch/experiment.toml" if fashion else
            "configs/test-suite/linear_mnist/baseline_cpp/experiment.toml" if native else
            "configs/test-suite/linear_mnist/baseline_torch/experiment.toml")
    config = load_and_validate_config(Path(path))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mnist, "_seed_process", lambda config: None)
    monkeypatch.setattr(mnist, "_build_model_with_initialisation_stream", lambda factory, root_seed: factory())
    for name in ("empty", "zeros"):
        original = getattr(torch, name)

        def cpu_allocation(*args: Any, _original: Any = original, **kwargs: Any) -> Any:
            """Redirect setup allocations to CPU for this diagnostic."""
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return _original(*args, **kwargs)

        monkeypatch.setattr(torch, name, cpu_allocation)
    if native:
        sentinel = torch.zeros((), dtype=torch.int32)
        monkeypatch.setattr(mnist, "ensure_lowrank_extension_loaded", lambda *args: None)
        monkeypatch.setattr(mnist, "require_registered_ops", lambda *args: None)
        monkeypatch.setattr(mnist, "build_native_full_control_state", lambda *args, **kwargs:
                            SimpleNamespace(fatal_selector_status=sentinel, setup_latch=sentinel,
                                            fatal_estimator_status=torch.zeros((), dtype=torch.int32),
                                            optimizer_applier=object()))
        monkeypatch.setattr(mnist, "_model_applier_provenance", lambda model, owner: {})
    batch = (torch.linspace(-1, 1, 2 * 784).reshape(2, 1, 28, 28), torch.tensor([0, 1]))
    validation = [
        (torch.zeros(4, 1, 28, 28), torch.arange(4)),
        (torch.zeros(6, 1, 28, 28), torch.arange(4, 10)),
        (torch.zeros(2, 1, 28, 28), torch.tensor([0, 0])),
    ]
    train = VerifiedTestLoader([batch] * (235 if heldout else 1))
    workload = mnist.build_linear_image_workload(
        config, dataset_name="FashionMNIST" if fashion else "MNIST",
        model_factory=fashion_mnist.FashionMNISTLinear if fashion else mnist.MNISTLinear,
        data_builder=lambda config: (train, validation),
        allowed_use_cases={"heldout_linear_mnist" if heldout else "fashion_linear" if fashion else "linear_mnist"},
    )
    assert workload.metadata["vision_raw_data_identity"] is train.vision_raw_data_identity
    return config, workload, batch


def test_linear_baseline_owns_pinned_sgd_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """The actual ordinary workload owns an eagerly initialised pinned SGD."""

    _, workload, _ = _workload(monkeypatch)
    optimiser = getattr(workload, "optimiser", None)
    assert isinstance(optimiser, torch.optim.SGD)
    assert optimiser.defaults["foreach"] is False
    assert optimiser.defaults["fused"] is False
    assert all(parameter.grad is not None for parameter in workload.model.parameters())
    assert all("momentum_buffer" in optimiser.state[parameter] for parameter in workload.model.parameters())


@pytest.mark.parametrize("fashion", [False, True], ids=["momentum", "sgd"])
def test_optimizer_dispatch_and_flops_belong_to_apply_update(monkeypatch: pytest.MonkeyPatch, fashion: bool) -> None:
    """The actual optimiser arithmetic belongs to its measured owner section."""

    _, workload, batch = _workload(monkeypatch, fashion=fashion)
    calls: list[str] = []

    class Dispatch(TorchDispatchMode):
        """Record operations that the actual optimiser dispatches."""

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            calls.append(str(func))
            return func(*args, **(kwargs or {}))

    coordinates = sum(parameter.numel() for parameter in workload.model.parameters())
    for ordinal in (0, 1):
        prediction = workload.forward(None, batch, step=ordinal)
        loss = workload.loss(prediction, batch, step=ordinal)
        exact = workload.acquire_exact(None, loss, step=ordinal)
        calls.clear()
        with Dispatch():
            workload.prepare_optimizer_state(None, exact, None, step=ordinal)
        assert not any(name.startswith(("aten.mul_", "aten.add_")) for name in calls)
        calls.clear()
        with Dispatch():
            workload.apply_update(None, exact, None, step=ordinal)
        assert any(name.startswith("aten.mul_") for name in calls) is (not fashion)
        assert sum(name.startswith("aten.add_") for name in calls) == (2 if fashion else 4)
        ledger = workload.step_flops(step=ordinal, examples=2, runtime=None, selection=None, estimate=None)
        assert ledger.section_flops["optimizer_state"] == 0
        assert ledger.section_flops["apply_update"] == (2 if fashion else 4) * coordinates
        assert sum(ledger.section_flops.values()) == ledger.step_flops
        unchanged = workload.step_flops.func(**{**workload.step_flops.keywords, "pinned_optimizer": False},
                                              step=ordinal, examples=2, runtime=None, selection=None, estimate=None)
        assert ledger.step_flops == unchanged.step_flops
        assert all(value == unchanged.section_flops[name] for name, value in ledger.section_flops.items()
                   if name not in {"optimizer_state", "apply_update"})


@pytest.mark.parametrize("fashion", [False, True], ids=["momentum", "sgd"])
def test_trajectory_matches_independent_pytorch(monkeypatch: pytest.MonkeyPatch, fashion: bool) -> None:
    """Compare actual callback updates and optimiser state with independent SGD."""

    config, workload, batch = _workload(monkeypatch, fashion=fashion)
    owner = getattr(workload, "optimiser", None)
    assert isinstance(owner, torch.optim.SGD)
    oracle = deepcopy(workload.model)
    independent = torch.optim.SGD(
        oracle.parameters(), lr=float(config.optimizer.learning_rate),
        momentum=0.0 if fashion else float(config.optimizer.momentum), foreach=False, fused=False,
    )
    if not fashion:
        for parameter in oracle.parameters():
            independent.state[parameter]["momentum_buffer"] = torch.zeros_like(parameter)
    zero_grad_calls: list[bool] = []
    original_zero_grad = owner.zero_grad

    def zero_grad(*, set_to_none: bool = True) -> None:
        """Record the real gradient reset policy before invoking it."""
        zero_grad_calls.append(set_to_none)
        original_zero_grad(set_to_none=set_to_none)

    monkeypatch.setattr(owner, "zero_grad", zero_grad)
    gradients = tuple(parameter.grad for parameter in workload.model.parameters())
    validation = workload.evaluation_loader
    assert config.training.validation_max_batches == 2
    assert len(validation) == 3 and all(inputs is not batch[0] and labels is not batch[1]
                                         for inputs, labels in validation)

    def check_validation() -> None:
        """Compare the real evaluator with independently weighted validation counts."""
        parameters_before = tuple(parameter.detach().clone() for parameter in workload.model.parameters())
        gradient_values = tuple(gradient.detach().clone() for gradient in gradients)
        states_before = tuple({key: value.detach().clone() for key, value in owner.state[p].items()}
                              for p in workload.model.parameters())
        correct, total, loss_sum = 0, 0, 0.0
        oracle.eval()
        with torch.no_grad():
            for inputs, labels in validation[:config.training.validation_max_batches]:
                logits = oracle(inputs)
                correct += int((logits.argmax(1) == labels).sum())
                total += labels.numel()
                loss_sum += float(torch.nn.functional.cross_entropy(logits, labels, reduction="sum"))
            excluded_inputs, excluded_labels = validation[2]
            excluded_correct = int((oracle(excluded_inputs).argmax(1) == excluded_labels).sum())
        oracle.train()
        actual = workload.evaluator()
        assert workload.model.training
        assert total == 10 and correct == 1
        assert actual["validation_accuracy"] == correct / total
        assert actual["validation_accuracy"] != (correct + excluded_correct) / (total + excluded_labels.numel())
        assert actual["validation_cross_entropy"] == pytest.approx(loss_sum / total, rel=1e-6)
        with pytest.raises(AssertionError):
            assert actual["validation_accuracy"] == (correct + 1) / total
        for parameter, original, gradient, gradient_value, saved_state in zip(
                workload.model.parameters(), parameters_before, gradients, gradient_values, states_before, strict=True):
            torch.testing.assert_close(parameter, original, rtol=0, atol=0)
            assert parameter.grad is gradient
            torch.testing.assert_close(parameter.grad, gradient_value, rtol=0, atol=0)
            assert owner.state[parameter].keys() == saved_state.keys()
            for key, value in saved_state.items():
                torch.testing.assert_close(owner.state[parameter][key], value, rtol=0, atol=0)

    check_validation()
    for step in range(17):
        independent.zero_grad(set_to_none=False)
        expected_loss = torch.nn.functional.cross_entropy(oracle(batch[0]), batch[1])
        expected_loss.backward()
        prediction = workload.forward(None, batch, step=step)
        actual_loss = workload.loss(prediction, batch, step=step)
        exact = workload.acquire_exact(None, actual_loss, step=step)
        workload.prepare_optimizer_state(None, exact, None, step=step)
        if step in {0, 1, 2, 4, 8, 16}:
            torch.testing.assert_close(actual_loss, expected_loss)
            for actual, expected, initial in zip(workload.model.parameters(), oracle.parameters(), gradients, strict=True):
                assert actual.grad is initial
                torch.testing.assert_close(actual.grad, expected.grad)
        workload.apply_update(None, exact, None, step=step)
        independent.step()
        if step + 1 in {1, 2, 4, 8, 16}:
            check_validation()
        if step in {0, 1, 2, 4, 8, 16}:
            for actual, expected in zip(workload.model.parameters(), oracle.parameters(), strict=True):
                torch.testing.assert_close(actual, expected)
                if not fashion:
                    torch.testing.assert_close(owner.state[actual]["momentum_buffer"], independent.state[expected]["momentum_buffer"])
                else:
                    assert not owner.state[actual]
            assert torch.equal(workload.model(batch[0]).argmax(1), oracle(batch[0]).argmax(1))
    ledger = workload.step_flops(step=16, examples=2, runtime=None, selection=None, estimate=None)
    assert zero_grad_calls == [False] * 17
    coordinates = sum(parameter.numel() for parameter in workload.model.parameters())
    assert ledger.section_flops["optimizer_state"] == 0
    assert ledger.section_flops["apply_update"] == (2 if fashion else 4) * coordinates


def test_raw_reset_preserves_setup_owned_gradients(monkeypatch: pytest.MonkeyPatch) -> None:
    """The raw diagnostic restores values without replacing pinned gradient storage."""

    import experiments.training as training
    from validation import case_worker

    _, workload, batch = _workload(monkeypatch)
    original_gradients = tuple(parameter.grad for parameter in workload.model.parameters())
    raw = case_worker._RawWorkload.__new__(case_worker._RawWorkload)
    raw.config = object()
    raw.batch = batch
    raw.model_state = deepcopy(workload.model.state_dict())
    raw.gradients = {name: torch.zeros_like(parameter) for name, parameter in workload.model.named_parameters()}
    raw.training = True
    monkeypatch.setattr(torch.cuda, "Stream", lambda: SimpleNamespace())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(mnist, "build_mnist_workload", lambda config: workload)
    monkeypatch.setattr(training, "resolve_training_step", lambda *args: object())
    raw.reset()
    for parameter, original in zip(workload.model.parameters(), original_gradients, strict=True):
        assert parameter.grad is original


def test_real_dense_transaction_calls_one_pinned_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the real section transaction around the actual pinned optimiser."""

    from experiments import training

    config, workload, batch = _workload(monkeypatch)
    workload.data_to_device = lambda batch, step: batch
    calls: list[str] = []
    original_step = workload.optimiser.step

    def step(*args: Any, **kwargs: Any) -> Any:
        """Count the real optimiser call without replacing its implementation."""
        calls.append("step")
        return original_step(*args, **kwargs)

    monkeypatch.setattr(workload.optimiser, "step", step)

    class Recorder:
        """Capture the section order without allocating CUDA events."""

        def begin_step(self, ordinal: int) -> None:
            calls.append("begin_step")

        def end_step(self, ordinal: int, *, outcome: str) -> None:
            calls.append("end_step")

        def begin_section(self, section: str, ordinal: int) -> None:
            calls.append(section)

        def end_section(self, section: str, ordinal: int, *, outcome: str) -> None:
            pass

        def write_value(self, name: str, value: Any) -> None:
            pass

        def record_calculated_step_flops(self, **kwargs: Any) -> None:
            pass

        def record_language_activity(self, *args: Any, **kwargs: Any) -> None:
            pass

        def record_completed_work(self, **kwargs: Any) -> None:
            pass

    resolved = training.resolve_training_step(config, workload, None, workload.optimiser)
    training._run_step_transaction(workload=workload, batch=batch, step=0,
                                   recorder=Recorder(), resolved_step=resolved)
    assert calls.count("step") == 1
    assert calls.index("optimizer_state") < calls.index("apply_update") < calls.index("step")
    assert calls.index("step") < calls.index("observe_active")


def test_heldout_producer_uses_pinned_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    """The shared held-out producer executes and identifies the ordinary SGD owner."""

    config, workload, batch = _workload(monkeypatch, heldout=True)
    assert isinstance(workload.optimiser, torch.optim.SGD)
    assert workload.snapshot_after_steps == {235: 1, 470: 2, 1175: 5, 2115: 9, 2350: 10}
    assert workload._model_provenance["groups"][0]["rule"] == config.optimizer.rule
    loss = workload.loss(workload.forward(None, batch, step=0), batch, step=0)
    exact = workload.acquire_exact(None, loss, step=0)
    workload.prepare_optimizer_state(None, exact, None, step=0)
    assert workload.apply_update(None, exact, None, step=0).successful_commit
    ledger = workload.step_flops(step=0, examples=2, runtime=None, selection=None, estimate=None)
    assert ledger.section_flops["optimizer_state"] == 0
    assert ledger.section_flops["apply_update"] == 2 * sum(p.numel() for p in workload.model.parameters())


@pytest.mark.parametrize("cat", [False, True], ids=["native-formula", "cat-formula"])
def test_non_pinned_linear_ledger_preserves_existing_formula(monkeypatch: pytest.MonkeyPatch, cat: bool) -> None:
    """The ordinary attribution change does not alter CAT or native section totals."""

    from cat.flops import complete_linear_step_flops

    config, workload, _ = _workload(monkeypatch)
    runtime = (SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda step: True),
                               estimator=SimpleNamespace(options=SimpleNamespace(name="zero"))) if cat else None)
    selection = (SimpleNamespace(diagnostics=SimpleNamespace(
        active_count_device=workload._geometry.total_coordinates,
        dormant_count_device=0,
        selected_unit_ids=(),
    )) if cat else None)
    ledger = workload.step_flops.func(
        config=config, model=workload.model, geometry=workload._geometry,
        pinned_optimizer=False, step=0, examples=2, runtime=runtime, selection=selection, estimate=None,
    )
    expected = complete_linear_step_flops(batch=2, input_width=784, output_width=10, active_rows=10,
                                          estimator="zero", dense=True, bias=True,
                                          update_rule="momentum", mixed_precision_unscale=False,
                                          lowrank_rank=0)
    assert ledger == expected


def test_native_builder_keeps_native_ledger_and_no_pytorch_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    """The native route never selects the ordinary pinned ledger or owner."""

    from cat.flops import complete_linear_step_flops

    config, workload, batch = _workload(monkeypatch, native=True)
    assert workload.optimiser is None
    assert workload.step_flops.keywords["pinned_optimizer"] is False
    seen: list[tuple[torch.Tensor, torch.Tensor]] = []

    def capture(inputs: Any, logits: Any, target: Any, workspace: Any,
                latch: torch.Tensor, estimator: torch.Tensor, output: torch.Tensor) -> None:
        """Observe the actual latch passed to the native extension boundary."""
        seen.append((latch, estimator))
        output.zero_()

    monkeypatch.setattr(torch.ops.CAT, "linear_full_row_backward_values", capture, raising=False)
    prediction = workload.forward(None, batch, step=0)
    loss = workload.loss(prediction, batch, step=0)
    workload.acquire_exact(None, loss, step=0)
    assert len(seen) == 1
    assert seen[0][0] is workload.native_control.fatal_selector_status
    assert seen[0][0] is workload.native_control.setup_latch
    assert seen[0][1] is workload.native_control.fatal_estimator_status
    assert seen[0][0] is not seen[0][1]
    clone = seen[0][0].clone()
    assert torch.equal(clone, seen[0][0]) and clone is not seen[0][0]
    ledger = workload.step_flops(step=0, examples=2, runtime=None, selection=None, estimate=None)
    expected = complete_linear_step_flops(batch=2, input_width=784, output_width=10, active_rows=10,
                                          estimator="zero", dense=True, bias=True,
                                          update_rule=str(config.optimizer.rule), mixed_precision_unscale=False,
                                          lowrank_rank=0)
    assert ledger.operation_flops["linear_softmax_recomputation"] == 78
    assert ledger.operation_sections["linear_softmax_recomputation"] == "exact_values"
    assert {k: v for k, v in ledger.operation_flops.items() if k != "linear_softmax_recomputation"} == expected.operation_flops
    assert ledger.section_flops["exact_values"] == expected.section_flops["exact_values"] + 78
    assert all(ledger.section_flops[k] == v for k, v in expected.section_flops.items() if k != "exact_values")
    assert ledger.step_flops == expected.step_flops + 78
