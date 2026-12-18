"""Vision constructors share canonical coordinates and direct compact acquisition."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
import time

from experiments.config import load_and_validate_config
from experiments.config import validate_resolved_config
from experiments.workloads import cifar10, fashion_mnist, mnist
from cat.common import CATConfigurationError

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("extension", ("no_kd", "loss_prioritised"))
def test_cifar_extension_public_compact_acquisition(extension: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Full-model extension acquisition differentiates the actual supplied objective."""
    family = "cifar10_kd" if extension == "no_kd" else "cifar10_loss_sampling"
    condition = ("no_kd" if extension == "no_kd" else "loss_prioritised_sampler") + "_cat_ar0p1_zero_random_gradient_cpp"
    config = load_and_validate_config(Path("configs/paper-suite") / family / condition / "seed0/experiment.toml")
    config = replace(config, data=replace(config.data, batch_size=2, eval_batch_size=2, num_workers=0),
                     training=replace(config.training, max_steps=1, validation_max_batches=0),
                     cat=replace(config.cat, warmup_steps=0))
    inputs = torch.linspace(-0.5, 0.5, 2 * 3 * 32 * 32).reshape(2, 3, 32, 32)
    labels = torch.tensor([0, 7])
    observed = {"preparations": 0}
    build = cifar10.build_public_cat_step

    class ProvenanceLoader(list):
        """Small loader fixture retaining the current provenance contract."""

        vision_raw_data_identity = {"fixture": "compact-cifar"}

    def observe_build(**kwargs: Any) -> Any:
        """Observe the real once-prepared batch without creating an oracle batch."""
        prepare, forward, loss = kwargs["prepare_batch_fn"], kwargs["forward_fn"], kwargs["loss_fn"]

        def prepare_once(batch: Any, *, step: int) -> Any:
            """Delegate the single production materialisation."""
            observed["preparations"] += 1
            prepared = prepare(batch, step=step)
            observed["batch"] = prepared
            return prepared

        def forward_same(batch: Any, **fields: Any) -> Any:
            """Check identity at the actual graph input."""
            assert batch is observed["batch"]
            return forward(batch, **fields)

        def loss_same(prediction: Any, batch: Any, **fields: Any) -> Any:
            """Check identity at the actual objective input."""
            assert batch is observed["batch"]
            return loss(prediction, batch, **fields)

        kwargs.update(prepare_batch_fn=prepare_once, forward_fn=forward_same, loss_fn=loss_same)
        return build(**kwargs)

    monkeypatch.setattr(cifar10, "build_public_cat_step", observe_build)
    if extension == "no_kd":
        train = ProvenanceLoader([(inputs, labels)])
        evaluation = ProvenanceLoader([(inputs, labels)])
        monkeypatch.setattr(cifar10, "build_cifar10_data", lambda _: (train, evaluation))
        workload = cifar10.build_knowledge_distillation_workload(config)
    else:
        images = torch.arange(10 * 3 * 32 * 32).remainder(256).to(torch.uint8).reshape(10, 3, 32, 32)
        cifar10.ensure_lowrank_extension_loaded()
        controller = cifar10._CUDACIFARSamplingController(config, images, torch.arange(10), torch.arange(10))
        train = ProvenanceLoader([(0, 0, 2)])
        evaluation = ProvenanceLoader([(inputs, labels)])
        monkeypatch.setattr(cifar10, "_build_cuda_sampling_data",
                            lambda _: (train, evaluation, controller))
        workload = cifar10.build_loss_prioritised_sampling_workload(config)
    import inspect
    state = inspect.getclosurevars(workload.forward).nonlocals["state"]
    assert "native_values" not in state
    assert "coordinate_data" in state
    model = workload.model
    reference = cifar10.CIFAR10ResNet18().cuda().train()
    reference.load_state_dict(model.state_dict())
    captured = {}
    acquire = cifar10._acquire_cifar10_native_exact

    def capture(**kwargs: Any) -> None:
        """Observe the real direct-output computation and poisoned unused capacity."""
        indices, count, values = kwargs["active_indices"], kwargs["active_count"], kwargs["exact_out"]
        suffix = torch.arange(indices.numel(), device=indices.device) >= count
        indices.masked_fill_(suffix, -999)
        values.fill_(71)
        assert acquire(**kwargs) is None
        captured.update(indices=indices.clone(), count=count.clone(), values=values.clone(), suffix=suffix)

    monkeypatch.setattr(cifar10, "_acquire_cifar10_native_exact", capture)
    raw_batch = next(iter(workload.train_loader))
    outputs = workload.cat_step.step(raw_batch, global_step=0)
    assert observed["preparations"] == 1
    batch = observed["batch"]
    logits = reference(batch["inputs"])
    losses = torch.nn.functional.cross_entropy(logits, batch["labels"], reduction="none", label_smoothing=0.1)
    expected_loss = (losses * batch["sample_weight"]).mean() if extension != "no_kd" else losses.mean()
    expected_loss.backward()
    expected = torch.cat([parameter.grad.flatten() for parameter in reference.parameters()])
    torch.cuda.synchronize()
    torch.testing.assert_close(outputs.prediction, logits, rtol=4e-4, atol=4e-5)
    torch.testing.assert_close(outputs.loss, expected_loss, rtol=4e-4, atol=4e-5)
    count = int(captured["count"])
    active = captured["indices"][:count]
    torch.testing.assert_close(captured["values"][:count], expected.index_select(0, active), rtol=4e-4, atol=4e-5)
    assert torch.all(captured["values"][count:] == 71)
    assert torch.all(captured["indices"][count:] == -999)
    assert workload.cat_step.report()["completed_global_step"] == 0
    assert workload.cat_step.report()["runtime_error"] is None
    assert workload.cat_step.report()["estimator_error"] is None
    assert "native_residual_acquisition" not in state
    if extension == "loss_prioritised":
        assert controller.component_counters["ema_observations"] == 2


def test_public_cat_options_admit_parameter_and_preserve_rejections() -> None:
    """The public closure enum preserves every admitted literal and rejects other values."""
    from cat.options import CATOptions
    from cat.options import ConstantSchedule, OptimizerOptions

    optimizer = OptimizerOptions(
        rule="sgd", learning_rate=0.1, weight_decay=0.0, grad_clip_norm=0.0,
        weight_decay_mode="none", weight_decay_scope="none", grad_clip_scope="none",
        momentum=None, beta1=None, beta2=None, eps=None, lr_schedule=ConstantSchedule(),
    )

    for closure in ("None", "gradient", "parameter"):
        options = CATOptions(seed=0, closure=closure, compute_level="cpp_kernel", planned_steps=1,
                             active_ratio=0.1, optimizer=optimizer)
        assert options.closure == closure
    for closure in ("", "Parameter", "parameter ", "unsupported", None):
        with pytest.raises(ValueError, match="closure is unsupported"):
            CATOptions(seed=0, closure=closure, compute_level="cpp_kernel", planned_steps=1,
                       active_ratio=0.1, optimizer=optimizer)


@pytest.mark.parametrize("family", ("mnist_mlp", "mnist_convnet"))
def test_public_vision_parameter_route_rejections(family: str) -> None:
    """Actual constructors retain graph-specific parameter-closure rejection."""
    config = _config(family)
    config = replace(config, cat=replace(config.cat, closure="parameter"))
    message = "MLP routes support closure='gradient' only" if family == "mnist_mlp" else "parameter closure requires selector.unit='conv_out_channel'"
    with pytest.raises(CATConfigurationError, match=message):
        mnist.build_vision_image_workload(config, dataset_name="MNIST",
            model_factory=mnist.MNISTMLP if family == "mnist_mlp" else mnist.MNISTConvNet,
            data_builder=_numerical_data, allowed_use_cases={family})


def _config(family: str) -> Any:
    """Retain a real LRE paper condition with a bounded numerical horizon."""
    condition = "cat_ar0p1_lre_random_gradient_cpp"
    config = load_and_validate_config(Path("configs/paper-suite") / family / condition / "seed0/experiment.toml")
    data = replace(config.data, batch_size=2, eval_batch_size=2, num_workers=0, pin_memory=False)
    training = replace(config.training, max_steps=3, validation_max_batches=0)
    cat = replace(config.cat, warmup_steps=2)
    return replace(config, data=data, training=training, cat=cat)


def _numerical_data(config: Any) -> tuple[list, list]:
    """Supply deterministic numerical inputs without replacing model computation."""
    shape = (2, 3, 32, 32) if config.use_case.name == "cifar10_resnet18" else (2, 1, 28, 28)
    inputs = torch.linspace(-0.5, 0.5, steps=2 * shape[1] * shape[2] * shape[3]).reshape(shape)
    batch = (inputs, torch.tensor([0, 7], dtype=torch.int64))
    from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader
    if config.use_case.name == "cifar10_resnet18":
        return VerifiedTestLoader([batch]), VerifiedTestLoader([batch])
    return VerifiedTestLoader([batch]), [batch]


@pytest.mark.parametrize("family", ("mnist_mlp", "mnist_convnet"))
def test_tensor_runtime_isolation(family: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise real counted acquisition, validation, estimation and observation."""
    import inspect

    config = _config(family)
    config = replace(config, cat=replace(config.cat, compute_level="tensor", warmup_steps=2))
    factory = mnist.MNISTMLP if family == "mnist_mlp" else mnist.MNISTConvNet
    acquire_name = "_vision_tensor_mlp_selected_values" if family == "mnist_mlp" else "_vision_tensor_selected_values"
    acquire = getattr(mnist, acquire_name)
    source = inspect.getsource(acquire)
    assert "selected = active_indices" in source
    assert "active_count" in source
    assert all(forbidden not in source for forbidden in (".backward(", "autograd.grad(", "conv2d_weight(",
                                                         "_flatten_current_grads("))

    def run(suffix: float, change_active: bool) -> dict[str, Any]:
        """Run identical warmups and one sparse transaction with a modified borrowed buffer."""
        torch.manual_seed(413)
        workload = mnist.build_vision_image_workload(
            config, dataset_name="MNIST", model_factory=factory,
            data_builder=_numerical_data, allowed_use_cases={family},
        )
        runtime = workload.cat_step
        estimator = runtime._estimator
        initial = tuple(parameter.detach().clone() for parameter in workload.model.parameters())
        captured: dict[str, Any] = {"calls": 0}
        exact = runtime._exact_values_fn
        estimate = estimator.estimate
        observe = estimator.observe

        def selected(**fields: Any) -> torch.Tensor:
            """Delegate to the actual tensor selected-coordinate producer."""
            captured["calls"] += 1
            return acquire(**fields)

        def exact_with_suffix(*args: Any, **fields: Any) -> None:
            """Change only the borrowed capacity after real acquisition."""
            assert fields["exact_out"] is runtime._geometry.exact_values
            calls = captured["calls"]
            assert exact(*args, **fields) is None
            assert captured["calls"] == calls + 1
            if fields["global_step"] == 2:
                count = int(fields["active_count"].item())
                values = fields["exact_out"]
                assert 0 < count < values.numel()
                captured["acquired"] = values[:count].clone()
                values[count:] = suffix
                if change_active:
                    values[0] += 1.0
                captured["written"] = values[:count].clone()

        def estimated(active: torch.Tensor, count: torch.Tensor, dormant: torch.Tensor,
                      dormant_count: torch.Tensor, values: torch.Tensor, *, step: int) -> Any:
            """Capture the actual counted estimator input and result."""
            if step == 2:
                n, d = int(count.item()), int(dormant_count.item())
                captured["active"] = active[:n].clone()
                captured["estimate_input"] = values[:n].clone()
                captured["dormant"] = dormant[:d].clone()
                tail = values[n:]
                assert torch.isnan(tail).all() if suffix != suffix else (tail == suffix).all()
                assert int(runtime._selector.fatal_selector_status.item()) == 0
                assert int(estimator.fatal_estimator_status.item()) == 0
            result = estimate(active, count, dormant, dormant_count, values, step=step)
            if step == 2:
                captured["estimate"] = result.values[:d].clone()
            return result

        def observed(active: torch.Tensor, count: torch.Tensor, values: torch.Tensor, *, step: int) -> None:
            """Capture counted values before the estimator commits them."""
            if step == 2:
                n = int(count.item())
                captured["observe_active"] = active[:n].clone()
                captured["observe_input"] = values[:n].clone()
                tail = values[n:]
                assert torch.isnan(tail).all() if suffix != suffix else (tail == suffix).all()
            observe(active, count, values, step=step)

        def forbidden(*args: Any, **kwargs: Any) -> None:
            """Reject full backward and parameter-gradient operations in the tested path."""
            raise AssertionError("Tensor acquisition must not form full parameter gradients")

        with monkeypatch.context() as guard:
            guard.setattr(mnist, acquire_name, selected)
            guard.setattr(runtime, "_exact_values_fn", exact_with_suffix)
            guard.setattr(estimator, "estimate", estimated)
            guard.setattr(estimator, "observe", observed)
            guard.setattr(torch.Tensor, "backward", forbidden)
            guard.setattr(torch.autograd, "grad", forbidden)
            guard.setattr(torch.nn.grad, "conv2d_weight", forbidden)
            batch = next(iter(workload.train_loader))
            for step in range(3):
                if step == 2:
                    captured["before"] = tuple(p.detach().clone() for p in workload.model.parameters())
                    captured["pre_state"] = tuple(getattr(estimator, name).clone() for name in
                                                  ("mu", "D", "U_storage", "factor_width", "observation_count_device"))
                runtime.step(batch, global_step=step)
                assert all(parameter.grad is None for parameter in workload.model.parameters())
                if step < 2:
                    assert int(runtime._submitted_state()[0].active_count.item()) == sum(
                        parameter.numel() for parameter in workload.model.parameters()
                    )
        captured["initial"] = initial
        captured["parameters"] = tuple(p.detach().clone() for p in workload.model.parameters())
        captured["state"] = tuple(getattr(estimator, name).clone() for name in
                                  ("mu", "D", "U_storage", "factor_width", "observation_count_device"))
        captured["momentum"] = tuple(value.clone() for value in runtime._optimiser.momentum_buffers)
        captured["report"] = runtime.report()
        assert captured["calls"] == 3
        assert captured["report"]["completed_global_step"] == 2
        assert captured["report"]["runtime_error"] is None
        assert captured["report"]["estimator_error"] is None
        return captured

    nan = run(float("nan"), False)
    finite = run(12345.0, False)
    changed = run(12345.0, True)
    for name in ("initial", "before", "pre_state", "parameters", "state", "momentum"):
        for left, right in zip(nan[name], finite[name], strict=True):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
    for name in ("acquired", "written", "active", "estimate_input", "dormant", "estimate",
                 "observe_active", "observe_input"):
        torch.testing.assert_close(nan[name], finite[name], rtol=0, atol=0)
    for name in ("initial", "before", "pre_state"):
        for left, right in zip(finite[name], changed[name], strict=True):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
    torch.testing.assert_close(finite["active"], changed["active"], rtol=0, atol=0)
    torch.testing.assert_close(finite["acquired"], changed["acquired"], rtol=0, atol=0)
    assert changed["estimate_input"][0] != finite["estimate_input"][0]
    assert changed["observe_input"][0] != finite["observe_input"][0]
    before = torch.cat([p.flatten() for p in finite["before"]])
    control = torch.cat([p.flatten() for p in finite["parameters"]])
    perturbed = torch.cat([p.flatten() for p in changed["parameters"]])
    index = finite["active"][0]
    assert before[index] - control[index] != before[index] - perturbed[index]


def test_cifar_compute_level_controls_native_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tensor CAT avoids native setup while cpp_kernel performs it before construction."""
    source = Path("configs/test-suite/cifar10_resnet18/reference_condition/experiment.toml")
    base = load_and_validate_config(source)
    base = replace(
        base,
        data=replace(base.data, batch_size=2, eval_batch_size=2, num_workers=0, pin_memory=False),
        training=replace(base.training, max_steps=1, validation_max_batches=0),
        cat=replace(base.cat, warmup_steps=2),
    )
    calls = {"load": 0, "require": 0, "workspace": 0}

    def load_stub(*args: Any, **kwargs: Any) -> None:
        calls["load"] += 1

    def require_stub(*args: Any, **kwargs: Any) -> None:
        calls["require"] += 1
        raise RuntimeError("sentinel native preflight failure")

    def workspace_stub(model: Any, batch_sizes: tuple[int, ...]) -> tuple[torch.Tensor, dict]:
        del model, batch_sizes
        calls["workspace"] += 1
        return torch.empty(0, device="cuda"), {}

    monkeypatch.setattr(cifar10, "ensure_lowrank_extension_loaded", load_stub)
    monkeypatch.setattr(cifar10, "require_registered_ops", require_stub)
    monkeypatch.setattr(cifar10, "build_cifar10_data", _numerical_data)
    monkeypatch.setattr(
        cifar10,
        "_allocate_cifar10_cudnn_workspace",
        workspace_stub,
    )
    monkeypatch.setattr(cifar10, "_model_applier_provenance", lambda *args: {})

    def build_stub(**kwargs: Any) -> object:
        """Return a compact CAT stub with the current setup binding."""
        bindings = kwargs.get("setup_bindings")
        if isinstance(bindings, dict):
            bindings["cat_optimiser"] = object()
        return object()

    monkeypatch.setattr(cifar10, "build_public_cat_step", build_stub)

    tensor_config = replace(base, cat=replace(base.cat, compute_level="tensor"))
    cifar10.build_cifar10_workload(tensor_config)
    assert calls == {"load": 0, "require": 0, "workspace": 0}

    cpp_config = replace(base, cat=replace(base.cat, compute_level="cpp_kernel"))
    cifar10.build_cifar10_workload(cpp_config)
    assert calls == {"load": 1, "require": 0, "workspace": 1}


_PUBLIC_VISION_CASES = [
    (family, compute, "natural_gradient")
    for family in ("linear_mnist", "fashion_linear") for compute in ("dense", "tensor", "cpp")
] + [
    (family, compute, "natural_gradient")
    for family in ("mnist_mlp", "fashion_mlp") for compute in ("tensor", "cpp")
] + [
    (family, compute, graph)
    for family in ("mnist_convnet", "fashion_convnet") for compute in ("tensor", "cpp")
    for graph in ("natural_gradient", "channel_gradient", "channel_parameter")
] + [
    ("cifar10_resnet18", compute, graph)
    for compute in ("tensor", "cpp")
    for graph in ("natural_gradient", "residual_gradient", "residual_parameter")
]


@pytest.mark.parametrize("family,compute,graph", _PUBLIC_VISION_CASES,
                         ids=["-".join(case) for case in _PUBLIC_VISION_CASES])
def test_public_vision_compact_exact_matches_graph_oracle(
        family: str, compute: str, graph: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every admitted vision route completes full and sparse independently checked updates."""
    import copy

    condition = ("lr_1_" if family == "cifar10_resnet18" else "") + "cat_ar0p1_zero_random_gradient_cpp"
    source = Path("configs/paper-suite") / family / condition / "seed0/experiment.toml"
    card = load_and_validate_config(source)
    document = copy.deepcopy(card.raw)
    document["CAT"]["compute_level"] = "cpp_kernel" if compute == "cpp" else compute
    document["CAT"]["closure"] = "parameter" if graph.endswith("parameter") else "gradient"
    if graph.startswith("channel"):
        document["CAT"]["selector"]["unit"] = "conv_out_channel"
    elif graph.startswith("residual"):
        document["CAT"]["selector"]["unit"] = "residual_block"
    config = validate_resolved_config(document, source_config=source)
    config = replace(config, data=replace(config.data, batch_size=2, eval_batch_size=2, num_workers=0),
                     training=replace(config.training, max_steps=2, validation_max_batches=0),
                     cat=replace(config.cat, warmup_steps=1))
    module = cifar10 if family == "cifar10_resnet18" else mnist
    build = module.build_public_cat_step
    captured: dict[str, Any] = {}

    def observe_build(**kwargs: Any) -> Any:
        """Delegate real public callbacks and copy their actual compact output."""
        forward, exact = kwargs["forward_fn"], kwargs["exact_fn"]
        captured["exact_fn"] = exact

        def counted_forward(batch: Any, **fields: Any) -> Any:
            """Poison only unused capacity before the real graph executes."""
            active, count = fields["active_indices"], fields["active_count"]
            active.masked_fill_(torch.arange(active.numel(), device=active.device) >= count, -999)
            return forward(batch, **fields)

        def counted_exact(loss: torch.Tensor, **fields: Any) -> None:
            """Call the actual acquisition and retain test-owned comparison copies."""
            fields["exact_out"].fill_(71.)
            assert exact(loss, **fields) is None
            captured.update(active=fields["active_indices"].clone(), count=fields["active_count"].clone(),
                            values=fields["exact_out"].clone())

        kwargs.update(forward_fn=counted_forward, exact_fn=counted_exact)
        return build(**kwargs)

    monkeypatch.setattr(module, "build_public_cat_step", observe_build)
    if family == "cifar10_resnet18":
        monkeypatch.setattr(cifar10, "build_cifar10_data", _numerical_data)
        workload = cifar10.build_cifar10_workload(config)
    elif family.startswith("fashion"):
        monkeypatch.setattr(fashion_mnist, "build_fashion_mnist_data", _numerical_data)
        workload = fashion_mnist.build_fashion_mnist_workload(config)
    elif family == "linear_mnist":
        monkeypatch.setattr(mnist, "build_linear_image_data", lambda config, **_: _numerical_data(config))
        workload = mnist.build_mnist_workload(config)
    else:
        workload = mnist.build_vision_image_workload(config, dataset_name="MNIST",
            model_factory=mnist.MNISTMLP if family == "mnist_mlp" else mnist.MNISTConvNet,
            data_builder=_numerical_data, allowed_use_cases={family})
    reference = copy.deepcopy(workload.model)
    offsets: dict[str, tuple[int, int]] = {}
    cursor = 0
    for name, parameter in reference.named_parameters():
        offsets[name] = (cursor, cursor + parameter.numel())
        cursor += parameter.numel()
    batch = workload.data_to_device(next(iter(workload.train_loader)), step=0)
    momentum = torch.zeros(cursor, device="cuda")
    for step, size in enumerate((2, 1)):
        reference.load_state_dict(workload.model.state_dict())
        reference.zero_grad(set_to_none=True)
        before = torch.cat([parameter.detach().flatten() for parameter in reference.parameters()])
        inputs, labels = batch[0][:size], batch[1][:size]
        outputs = workload.cat_step.step((inputs, labels), global_step=step)
        torch.cuda.synchronize()
        count = int(captured["count"])
        active = captured["active"][:count]
        if graph == "channel_parameter":
            start, stop = offsets["conv2.weight"]
            channels = torch.unique((active[(active >= start) & (active < stop)] - start) // 144)
            columns = (channels[:, None] * 49 + torch.arange(49, device="cuda")).flatten()
            hidden = reference.pool(reference.relu(reference.conv1(inputs)))
            hidden = torch.nn.functional.conv2d(hidden, reference.conv2.weight[channels],
                reference.conv2.bias[channels], padding=reference.conv2.padding)
            hidden = reference.pool(reference.relu(hidden)).flatten(1)
            hidden = reference.relu(torch.nn.functional.linear(hidden, reference.fc1.weight[:, columns], reference.fc1.bias))
            logits = reference.fc2(hidden)
        elif graph == "residual_parameter":
            hidden = reference.relu(reference.stem_bn(reference.stem_conv(inputs)))
            for stage_id, stage in enumerate((reference.stage1, reference.stage2, reference.stage3, reference.stage4), 1):
                for block_id, block in enumerate(stage):
                    start, stop = offsets[f"stage{stage_id}.{block_id}.conv1.weight"]
                    if block.projection is not None or bool(((active >= start) & (active < stop)).any()):
                        hidden = block(hidden)
            logits = reference.fc(hidden.mean(dim=(2, 3)))
        else:
            logits = reference(inputs)
        expected_loss = torch.nn.functional.cross_entropy(logits, labels)
        expected_loss.backward()
        gradient = torch.cat([parameter.grad.flatten() if parameter.grad is not None
                              else torch.zeros_like(parameter).flatten() for parameter in reference.parameters()])
        tolerance = dict(rtol=4e-4, atol=4e-5) if family == "cifar10_resnet18" else dict(rtol=2e-4, atol=2e-5)
        torch.testing.assert_close(outputs.prediction, logits, **tolerance)
        torch.testing.assert_close(outputs.loss, expected_loss, **tolerance)
        torch.testing.assert_close(captured["values"][:count], gradient[active], **tolerance)
        assert torch.all(captured["values"][count:] == 71)
        assert torch.all(captured["active"][count:] == -999)
        update = torch.zeros_like(gradient)
        update[active] = gradient[active]
        if config.optimizer.rule == "momentum":
            momentum.mul_(float(config.optimizer.momentum)).add_(update)
            update = momentum
        actual = torch.cat([parameter.detach().flatten() for parameter in workload.model.parameters()])
        torch.testing.assert_close(actual, before - float(config.optimizer.learning_rate) * update, **tolerance)
        for actual_buffer, expected_buffer in zip(workload.model.buffers(), reference.buffers(), strict=True):
            torch.testing.assert_close(actual_buffer, expected_buffer, **tolerance)
        assert count == cursor if step == 0 else count < cursor
    assert workload.cat_step.report()["completed_global_step"] == 1
    assert workload.cat_step.report()["runtime_error"] is None
    assert workload.cat_step.report()["estimator_error"] is None
    empty_count = torch.zeros((), dtype=torch.int64, device="cuda")
    untouched = torch.full_like(captured["values"], 71.)
    assert captured["exact_fn"](outputs.loss, active_indices=captured["active"][:0], active_count=empty_count,
                                exact_out=untouched, step=1) is None
    assert torch.all(untouched == 71)


@pytest.mark.parametrize("family", ("linear_mnist", "mnist_mlp", "mnist_convnet", "fashion_linear",
                                    "fashion_mlp", "fashion_convnet", "cifar10_resnet18"))
def test_public_vision_owners_retain_canonical_binding(family: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Actual constructors retain the six canonical tuple identities before returning."""
    config = _config(family)
    module = cifar10 if family == "cifar10_resnet18" else mnist
    original = module.build_public_cat_step
    retained = []

    def build_bound(**kwargs: Any) -> Any:
        """Observe the real binder while preserving the real CAT constructor."""
        binder = kwargs.get("bind_coordinate_data")
        assert callable(binder), "Enabled vision setup must bind canonical coordinate tuples"

        def bind(*fields: tuple) -> None:
            """Record the same objects passed into the real workload binding."""
            retained.append(fields)
            assert binder(*fields) is None

        kwargs["bind_coordinate_data"] = bind
        return original(**kwargs)

    monkeypatch.setattr(module, "build_public_cat_step", build_bound)
    if family == "cifar10_resnet18":
        monkeypatch.setattr(cifar10, "build_cifar10_data", _numerical_data)
        workload = cifar10.build_cifar10_workload(config)
    elif family.startswith("fashion"):
        monkeypatch.setattr(fashion_mnist, "build_fashion_mnist_data", _numerical_data)
        workload = fashion_mnist.build_fashion_mnist_workload(config)
    elif family == "linear_mnist":
        monkeypatch.setattr(mnist, "build_linear_image_data", lambda config, **kwargs: _numerical_data(config))
        workload = mnist.build_mnist_workload(config)
    else:
        workload = mnist.build_vision_image_workload(config, dataset_name="MNIST",
            model_factory=mnist.MNISTMLP if family == "mnist_mlp" else mnist.MNISTConvNet,
            data_builder=_numerical_data, allowed_use_cases={family})
    assert len(retained) == 1
    pairs, offsets, ids, families, runs, forced = retained[0]
    geometry = workload.cat_step._geometry
    assert pairs is geometry.parameters and offsets is geometry.offsets
    assert ids is geometry.component_ids and families is geometry.component_families
    assert runs is geometry.component_runs and forced is geometry.forced_runs
    assert all(parameter is actual for (_, parameter), actual in zip(pairs, workload.model.parameters(), strict=True))
    assert workload.cat_step._estimator.r_max == 16
    import inspect
    state = inspect.getclosurevars(workload.forward).nonlocals["state"]
    assert all(actual is expected for actual, expected in zip(state["coordinate_data"], retained[0], strict=True))
    assert not {"native_values", "pending_update", "applied_update", "momentum_buffer", "optimizer_applier"}.intersection(state)


@pytest.mark.parametrize("family", ("linear_mnist", "mnist_mlp", "mnist_convnet", "fashion_linear", "fashion_mlp", "fashion_convnet"))
def test_vision_real_mnist_fashion_public_steps(family: str) -> None:
    """Run three public LRE steps using actual prepared MNIST or Fashion batches."""
    config = _config(family)
    workload = (fashion_mnist.build_fashion_mnist_workload(config) if family.startswith("fashion")
                else mnist.build_mnist_workload(config))
    before = tuple(parameter.detach().clone() for parameter in workload.model.parameters())
    batches = iter(workload.train_loader)
    losses = []
    for step in range(3):
        batch = workload.data_to_device(next(batches), step=step)
        losses.append(workload.cat_step.step(batch, global_step=step).loss.clone())
    torch.cuda.synchronize()
    report = workload.cat_step.report()
    assert report["completed_global_step"] == 2
    assert report["estimator_error"] is None and report["runtime_error"] is None
    assert torch.isfinite(torch.stack(losses)).all()
    assert all(torch.isfinite(parameter).all() for parameter in workload.model.parameters())
    assert any(not torch.equal(old, parameter) for old, parameter in zip(before, workload.model.parameters(), strict=True))


def test_mnist_mlp_public_native_steps() -> None:
    """Complete warmup and sparse native steps through the actual MLP workload."""
    config = _config("mnist_mlp")
    workload = mnist.build_vision_image_workload(config, dataset_name="MNIST",
        model_factory=mnist.MNISTMLP, data_builder=_numerical_data, allowed_use_cases={"mnist_mlp"})
    batch = workload.data_to_device(workload.train_loader[0], step=0)
    for ordinal in range(3):
        workload.cat_step.step(batch, global_step=ordinal)
    torch.cuda.synchronize()
    report = workload.cat_step.report()
    assert report["completed_global_step"] == 2
    assert report["estimator_error"] is None and report["runtime_error"] is None


@pytest.mark.parametrize("channels", ((0,), (1,), (15,), (30,), (31,), (0, 15, 31)))
@pytest.mark.parametrize("compute", ("tensor", "cpp"))
def test_convnet_channel_closure_uses_weight_bias_and_fc1_slices(channels: tuple[int, ...], compute: str) -> None:
    """Prove canonical channel slices and both exact producers against an independent graph."""
    from types import SimpleNamespace
    from cat.kernels.build import ensure_lowrank_extension_loaded

    if compute == "cpp":
        ensure_lowrank_extension_loaded()
    model = mnist.MNISTConvNet().cuda()
    reference = mnist.MNISTConvNet().cuda()
    reference.load_state_dict(model.state_dict())
    spans = []
    offset = 0
    for name, parameter in model.named_parameters():
        spans.append((name, offset, offset + parameter.numel()))
        offset += parameter.numel()
    spans = tuple(spans)
    assert model.conv2.weight.shape == (32, 16, 3, 3)
    assert model.fc1.in_features == 32 * 49
    expected_columns = [channel * 49 + pixel for channel in channels for pixel in range(49)]
    requested = []
    for name, start, stop in spans:
        if name == "conv2.weight":
            requested.extend(start + channel * 144 + index for channel in channels for index in range(144))
        elif name == "conv2.bias":
            requested.extend(start + channel for channel in channels)
        elif name == "fc1.weight":
            requested.extend(start + row * model.fc1.in_features + column
                             for row in range(model.fc1.out_features) for column in expected_columns)
        else:
            requested.extend(range(start, stop))
    requested.sort()
    active = torch.tensor([*requested, -999, -999, -999], device="cuda", dtype=torch.int64)
    count = torch.tensor(len(requested), device="cuda", dtype=torch.int64)
    selection = SimpleNamespace(active_indices=active, diagnostics=SimpleNamespace(active_count_device=count))
    inputs = torch.linspace(-0.7, 0.8, 2 * 28 * 28, device="cuda").reshape(2, 1, 28, 28)
    targets = torch.tensor([1, 3], device="cuda")
    state: dict[str, Any] = {}
    logits = mnist._forward_convnet_with_parameter_closure(
        model,
        inputs,
        state,
        selection.active_indices,
        selection.diagnostics.active_count_device,
        spans,
    )
    channel_tensor = torch.tensor(channels, device="cuda")
    column_tensor = torch.tensor(expected_columns, device="cuda")
    torch.testing.assert_close(state["parameter_closure_channels"], channel_tensor, rtol=0, atol=0)
    torch.testing.assert_close(state["parameter_closure_columns"], column_tensor, rtol=0, atol=0)
    hidden = reference.pool(reference.relu(reference.conv1(inputs)))
    hidden = torch.nn.functional.conv2d(hidden, reference.conv2.weight[channel_tensor],
                                        reference.conv2.bias[channel_tensor], padding=reference.conv2.padding)
    hidden = reference.pool(reference.relu(hidden)).flatten(1)
    hidden = reference.relu(torch.nn.functional.linear(hidden, reference.fc1.weight[:, column_tensor], reference.fc1.bias))
    expected_logits = reference.fc2(hidden)
    torch.testing.assert_close(logits, expected_logits, rtol=2e-4, atol=2e-5)
    torch.nn.functional.cross_entropy(expected_logits, targets).backward()
    expected = torch.cat([parameter.grad.reshape(-1) for parameter in reference.parameters()])
    state.update(logits=logits, target=targets)
    values = torch.full((active.numel(),), 71.0, device="cuda")
    fatal = torch.zeros((), device="cuda", dtype=torch.int32)
    fatal_estimator = torch.zeros((), device="cuda", dtype=torch.int32)
    assert fatal is not fatal_estimator
    fields = dict(state=state, model=model, parameter_spans=spans, active_indices=active, active_count=count, values=values)
    if compute == "cpp":
        mnist._vision_parameter_closure_native_exact(
            **fields, fatal_selector_status=fatal, fatal_estimator_status=fatal_estimator)
    else:
        mnist._vision_parameter_closure_selected_values(**fields)
    assert int(fatal.item()) == 0
    assert int(fatal_estimator.item()) == 0
    torch.testing.assert_close(values[:len(requested)], expected[active[:len(requested)]], rtol=2e-4, atol=2e-5)
    assert (values[len(requested):] == 71).all()
    assert active.numel() < offset
    values.fill_(71)
    count.zero_()
    if compute == "cpp":
        mnist._vision_parameter_closure_native_exact(
            **fields, fatal_selector_status=fatal, fatal_estimator_status=fatal_estimator)
    else:
        mnist._vision_parameter_closure_selected_values(**fields)
    assert (values == 71).all() and int(fatal.item()) == 0
    assert int(fatal_estimator.item()) == 0


@pytest.mark.parametrize("selected,seed", [((0,), 11), ((1,), 56), ((2,), 6),
                                          ((3,), 23), ((4,), 22), ((0, 2), 421)],
                         ids=("single0", "single1", "single2", "single3", "single4", "pair02"))
def test_resnet_residual_mask_uses_canonical_counted_storage(
        selected: tuple[int, ...], seed: int, monkeypatch: pytest.MonkeyPatch, record_property: Any) -> None:
    """Compare real counted-mask public updates with an independent full-width graph."""
    import inspect

    source = Path("configs/paper-suite/cifar10_resnet18/lr_1_cat_ar0p1_zero_random_gradient_cpp/seed0/experiment.toml")
    card = load_and_validate_config(source)
    document = dict(card.raw)
    document["CAT"] = dict(document["CAT"], closure="parameter",
                           selector=dict(document["CAT"]["selector"], unit="residual_block"))
    config = validate_resolved_config(document, source_config=source)
    # One scalar beyond the first whole-block cost selects the nonadjacent pair.
    budget = 1 if len(selected) == 1 else 2 * 64 * 64 * 3 * 3 + 4 * 64 + 1
    cat = replace(config.cat, warmup_steps=0, active_ratio=None, active_count=budget)
    config = replace(
        config,
        experiment=replace(config.experiment, seed=seed),
        data=replace(config.data, batch_size=2, eval_batch_size=2, num_workers=0, pin_memory=False),
        training=replace(config.training, max_steps=3, validation_max_batches=0),
        cat=cat,
    )
    monkeypatch.setattr(cifar10, "build_cifar10_data", _numerical_data)
    captured: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    predictions: list[torch.Tensor] = []
    binding: list[tuple] = []
    original_build = cifar10.build_public_cat_step

    def build_observed(**kwargs: Any) -> Any:
        """Observe actual public callbacks and preserve their output ownership."""
        original_exact, original_forward = kwargs["exact_fn"], kwargs["forward_fn"]
        original_bind = kwargs["bind_coordinate_data"]

        def bind(*fields: tuple) -> None:
            """Retain the actual canonical tuples for independent slice checks."""
            binding.append(fields)
            original_bind(*fields)

        def forward(batch: Any, **fields: Any) -> torch.Tensor:
            """Poison unused index capacity before calling the actual graph."""
            active, count = fields["active_indices"], fields["active_count"]
            ordinals = torch.arange(active.numel(), device=active.device)
            active.masked_fill_(ordinals >= count, -999)
            result = original_forward(batch, **fields)
            predictions.append(result.detach().clone())
            return result

        def exact(loss: torch.Tensor, **fields: Any) -> None:
            """Copy only real callback results into test-owned comparison storage."""
            fields["exact_out"].fill_(float("nan"))
            assert original_exact(loss, **fields) is None
            captured.append((fields["active_indices"].clone(), fields["active_count"].clone(),
                             fields["exact_out"].clone()))

        kwargs.update(bind_coordinate_data=bind, forward_fn=forward, exact_fn=exact)
        return original_build(**kwargs)

    monkeypatch.setattr(cifar10, "build_public_cat_step", build_observed)
    original_mask = cifar10._residual_mask_from_counted
    masks: list[torch.Tensor] = []

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        """Reject allocation and device-to-host reads within mask derivation."""
        raise AssertionError("Counted residual mask allocated or extracted a host value")

    def guarded_mask(*args: Any) -> torch.Tensor:
        """Run the actual mask body under a narrowly bounded hot-path guard."""
        with monkeypatch.context() as guard:
            for name in ("item", "cpu", "numpy", "tolist", "clone"):
                guard.setattr(torch.Tensor, name, forbidden)
            for name in ("empty", "empty_like", "zeros", "zeros_like", "ones", "ones_like", "tensor", "arange"):
                guard.setattr(torch, name, forbidden)
            result = original_mask(*args)
        masks.append(result.clone())
        return result

    monkeypatch.setattr(cifar10, "_residual_mask_from_counted", guarded_mask)
    started = time.perf_counter()
    workload = cifar10.build_cifar10_workload(config)
    record_property("constructor_seconds", time.perf_counter() - started)
    state = inspect.getclosurevars(workload.forward).nonlocals["state"]
    tensors = [value for key, value in state.items() if key.startswith("mask_") or key == "residual_mask"]
    for site in state["native_residual"]["sites"]:
        tensors.extend((site["backward_workspace"], site["reduction_workspace"]))
    pointers = tuple(value.data_ptr() for value in tensors)
    workspace_bytes = sum(site[name].numel() * site[name].element_size()
                          for site in state["native_residual"]["sites"]
                          for name in ("backward_workspace", "reduction_workspace"))
    assert workspace_bytes == 3_047_424
    assert 2 * 512 * 188416 * 4 + 4 * 1024 * 8 == 771_784_704
    record_property("workspace_bytes", workspace_bytes)
    assert len(binding) == 1 and len(binding[0][2]) == 5
    expected_mask = torch.tensor([float(index in selected) for index in range(5)], device="cuda")
    reference = cifar10.CIFAR10ResNet18().cuda().train()
    batch = workload.data_to_device(workload.train_loader[0], step=0)
    for step, size in enumerate((2, 1)):
        reference.load_state_dict(workload.model.state_dict())
        reference.zero_grad(set_to_none=True)
        inputs, target = batch[0][:size], batch[1][:size]
        outputs = reference.relu(reference.stem_bn(reference.stem_conv(inputs)))
        unit = 0
        for stage in (reference.stage1, reference.stage2, reference.stage3, reference.stage4):
            for block in stage:
                if block.projection is None:
                    if unit in selected:
                        outputs = block(outputs)
                    unit += 1
                else:
                    outputs = block(outputs)
        logits = reference.fc(outputs.mean(dim=(2, 3)))
        torch.nn.functional.cross_entropy(logits, target).backward()
        expected_gradient = torch.cat([parameter.grad.reshape(-1) if parameter.grad is not None
                                       else torch.zeros_like(parameter).reshape(-1)
                                       for parameter in reference.parameters()])
        before = torch.cat([parameter.detach().reshape(-1) for parameter in reference.parameters()])
        workload.cat_step.step((inputs, target), global_step=step)
        torch.cuda.synchronize()
        active, count, values = captured[-1]
        used = int(count.item())
        torch.testing.assert_close(masks[-1], expected_mask, rtol=0, atol=0)
        torch.testing.assert_close(predictions[-1], logits.detach(), rtol=4e-4, atol=4e-5)
        torch.testing.assert_close(values[:used], expected_gradient[active[:used]], rtol=4e-4, atol=4e-5)
        assert torch.isnan(values[used:]).all() and (active[used:] == -999).all()
        expected_update = before - float(config.optimizer.learning_rate) * expected_gradient
        actual = torch.cat([parameter.detach().reshape(-1) for parameter in workload.model.parameters()])
        torch.testing.assert_close(actual, expected_update, rtol=4e-4, atol=4e-5)
        assert tuple(value.data_ptr() for value in tensors) == pointers
    record_property("public_constructor_two_steps_seconds", time.perf_counter() - started)
    report = workload.cat_step.report()
    assert report["completed_global_step"] == 1
    assert report["estimator_error"] is None and report["runtime_error"] is None
