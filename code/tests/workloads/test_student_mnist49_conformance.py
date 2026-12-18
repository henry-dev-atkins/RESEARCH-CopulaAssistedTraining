"""Exact pooling, flat-map, budget and selected-gradient conformance for MNIST49."""

from __future__ import annotations

import inspect
import os

import pytest
import torch
import torch.nn.functional as F

from experiments.config import load_and_validate_config
from cat.kernels import build
from experiments.workloads import mnist
from experiments.workloads.mnist import (
    STUDENT_MNIST49_COORDINATES,
    StudentMNIST49Linear,
    _build_student_mnist49_geometry,
    linear_row_selected_gradient_reference,
)


def _config(repository_root):
    return load_and_validate_config(
        repository_root
        / "configs/test-suite/non_gaussian/student_mnist49/reference_condition/experiment.toml"
    )


@pytest.mark.cuda
@pytest.mark.parametrize("operation", ["update", "check"])
def test_student_warmup_rejects_each_cross_device_operand(operation: str) -> None:
    """Reject every warmup range operand on a different device."""
    build.ensure_lowrank_extension_loaded(".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"))
    if torch.cuda.device_count() < 2:
        pytest.skip("Two CUDA devices are required for the cross-device check.")
    minimum = torch.zeros(3, dtype=torch.float64, device="cuda:0")
    maximum = torch.ones(3, dtype=torch.float64, device="cuda:0")
    selector = torch.zeros((), dtype=torch.int32, device="cuda:0")
    estimator = torch.zeros_like(selector)
    operands = ([torch.ones(3, device="cuda:0"), minimum, maximum, selector, estimator]
                if operation == "update" else [minimum, maximum, selector, estimator])
    native = (torch.ops.CAT.warmup_range_update_out if operation == "update"
              else torch.ops.CAT.warmup_range_check_out)
    for index, operand in enumerate(operands):
        moved = operands.copy()
        moved[index] = operand.to("cuda:1")
        with pytest.raises(RuntimeError, match="device"):
            native(*moved)
    assert torch.equal(minimum, torch.zeros_like(minimum))
    assert torch.equal(maximum, torch.ones_like(maximum))
    assert selector.item() == 0 and estimator.item() == 0


@pytest.mark.cuda
@pytest.mark.parametrize("control", ["zero", "student_t_copula"])
@pytest.mark.parametrize("phase", ["warmup", "selected"])
@pytest.mark.parametrize("failure", ["none", "selector", "estimator", "both", "earlier"])
def test_student_row_and_warmup_latch_matrix_device(monkeypatch: pytest.MonkeyPatch,
                                                    control: str, phase: str, failure: str) -> None:
    """Exercise Student's real callback and range check using its root latches."""
    from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader

    path = (f"configs/paper-suite/student_mnist49/cat_ar0p1_{control}_"
            "random_sparse_architectural_linear_row_gradient_cpp/seed0/experiment.toml")
    config = load_and_validate_config(path)
    images = torch.rand((256, 1, 28, 28), generator=torch.Generator().manual_seed(71))
    batch_cpu = (images, torch.arange(256) % 10)
    loader = VerifiedTestLoader([batch_cpu] * (int(config.cat.warmup_steps) + 1))
    monkeypatch.setattr(mnist, "build_student_mnist49_data", lambda _config: (loader, [batch_cpu]))
    workload = mnist.build_student_mnist49_workload(config)
    cat = workload.cat_step
    selector = cat._selector.fatal_selector_status
    estimator = cat._estimator.fatal_estimator_status
    assert selector is not estimator
    guard = workload.metadata["student_warmup_range_guard"]
    state = dict(zip(guard.__code__.co_freevars, (cell.cell_contents for cell in guard.__closure__), strict=True))["state"]
    minimum, maximum = state["warmup_minimum"], state["warmup_maximum"]
    minimum.fill_(19.)
    maximum.fill_(23.)
    state["residual_workspace"].fill_(29.)
    values = cat._geometry.exact_values
    values.fill_(31.)
    indices = torch.tensor([0, 499, -1], dtype=torch.int64, device="cuda")
    count = torch.tensor(2, dtype=torch.int64, device="cuda")
    batch = workload.data_to_device(batch_cpu, step=0)
    step = 0 if phase == "warmup" else config.cat.warmup_steps
    prediction = cat._call_model(batch, indices, count, step)
    loss = cat._call_loss(prediction, batch)
    dense_loss = torch.nn.functional.cross_entropy(workload.model(batch[0]), batch[1])
    gradients = torch.autograd.grad(dense_loss, tuple(workload.model.parameters()))
    dense = torch.cat(tuple(gradient.reshape(-1) for gradient in gradients))
    selector.fill_(7 if failure in ("selector", "both") else 0)
    estimator.fill_(11 if failure in ("estimator", "both") else 0)
    if failure == "earlier":
        torch.ops.CAT.validate_exact_values_out(torch.tensor([float("nan")], device="cuda"),
                                              torch.tensor(1, dtype=torch.int64, device="cuda"),
                                              selector, estimator)
    cat._call_exact(batch, prediction, loss, indices, count, step)
    guard()
    if failure == "none":
        expected = dense if phase == "warmup" else dense[indices[:2]]
        torch.testing.assert_close(values[:expected.numel()], expected, rtol=1e-5, atol=1e-6)
    else:
        assert torch.all(values == 31.)
        assert torch.all(state["residual_workspace"] == 29.)
        assert torch.all(minimum == 19.) and torch.all(maximum == 23.)
    assert estimator.item() == (11 if failure in ("estimator", "both") else 0)
    if failure == "earlier":
        assert selector.item() != 0


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("selector_before", "estimator_before", "valid_range"),
    [(8, 0, False), (9, 0, False), (0, 35, False), (0, 0, True), (0, 0, False)],
)
def test_student_boundary_recorder_cuda_receipts_order(
    selector_before: int, estimator_before: int, valid_range: bool
) -> None:
    """Commit and copy both latches before checking the range on one CUDA stream."""
    build.ensure_lowrank_extension_loaded(".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"))
    selector = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator = torch.zeros_like(selector)
    selector_receipt = torch.empty_like(selector)
    estimator_receipt = torch.empty_like(estimator)
    completed = torch.full((), -1, dtype=torch.int64, device="cuda")
    first_failed = torch.full_like(completed, -1)
    minimum = torch.zeros(500, dtype=torch.float64, device="cuda")
    maximum = torch.full_like(minimum, 1 if valid_range else 0)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        torch.ops.CAT.commit_cat_step_out(selector, estimator, completed, first_failed, 255)
        selector.fill_(selector_before)
        estimator.fill_(estimator_before)
        selector_receipt.copy_(selector, non_blocking=True)
        estimator_receipt.copy_(estimator, non_blocking=True)
        torch.ops.CAT.warmup_range_check_out(minimum, maximum, selector, estimator)
    stream.synchronize()
    assert completed.item() == 255 and first_failed.item() == -1
    assert selector_receipt.item() == selector_before
    assert estimator_receipt.item() == estimator_before
    assert estimator.item() == estimator_before
    assert selector.item() == (selector_before or (0 if valid_range or estimator_before else 8))


@pytest.mark.cuda
@pytest.mark.parametrize("condition", ["valid", "constant", "nonfinite"])
def test_cuda_student_warmup_guard_extrema(condition: str) -> None:
    """Check all 500 device extrema after the final warmup observation."""
    build.ensure_lowrank_extension_loaded(".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"))
    minimum = torch.full((500,), float("inf"), dtype=torch.float64, device="cuda")
    maximum = torch.full((500,), -float("inf"), dtype=torch.float64, device="cuda")
    status = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator = torch.zeros_like(status)
    values = torch.empty(500, dtype=torch.float32, device="cuda")
    addresses = (minimum.data_ptr(), maximum.data_ptr())
    for step in range(256):
        values.fill_(step if condition == "valid" else 0)
        if condition == "nonfinite" and step == 255:
            values[499] = float("nan")
        torch.ops.CAT.warmup_range_update_out(values, minimum, maximum, status, estimator)
    torch.ops.CAT.warmup_range_check_out(minimum, maximum, status, estimator)
    torch.cuda.synchronize()
    assert addresses == (minimum.data_ptr(), maximum.data_ptr())
    assert status.item() == (0 if condition == "valid" else 8)
    if condition == "valid":
        assert torch.all(minimum == 0).item()
        assert torch.all(maximum == 255).item()


@pytest.mark.cuda
@pytest.mark.parametrize("operation,operand", [
    ("update", "values"), ("update", "minimum"), ("update", "maximum"),
    ("update", "selector"), ("update", "estimator"), ("check", "minimum"),
    ("check", "maximum"), ("check", "selector"), ("check", "estimator"),
])
def test_student_warmup_rejects_cross_device_operands(operation: str, operand: str) -> None:
    """Reject a warmup operand on a different device before native launch."""
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices")
    build.ensure_lowrank_extension_loaded(".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"))
    args = {
        "values": torch.zeros(500, dtype=torch.float32, device="cuda:0"),
        "minimum": torch.zeros(500, dtype=torch.float64, device="cuda:0"),
        "maximum": torch.ones(500, dtype=torch.float64, device="cuda:0"),
        "selector": torch.zeros((), dtype=torch.int32, device="cuda:0"),
        "estimator": torch.zeros((), dtype=torch.int32, device="cuda:0"),
    }
    args[operand] = args[operand].to("cuda:1")
    with pytest.raises(RuntimeError, match="device"):
        if operation == "update":
            torch.ops.CAT.warmup_range_update_out(args["values"], args["minimum"], args["maximum"],
                                                  args["selector"], args["estimator"])
        else:
            torch.ops.CAT.warmup_range_check_out(args["minimum"], args["maximum"],
                                                 args["selector"], args["estimator"])


@pytest.mark.cuda
@pytest.mark.parametrize("control", ["zero", "gaussian_lre", "student_t_copula"])
@pytest.mark.parametrize("condition", ["valid", "constant", "nonfinite"])
def test_cuda_student_warmup_guard_real_acquisition(
    tmp_path, monkeypatch: pytest.MonkeyPatch, control: str, condition: str,
) -> None:
    """Compare extrema from actual CAT acquisitions and retain their committed prefix."""
    from experiments.runner import _ordinary_recorder_factory
    from experiments.training import run_training

    path = (f"configs/paper-suite/student_mnist49/cat_ar0p1_{control}_"
            "random_sparse_architectural_linear_row_gradient_cpp/seed0/experiment.toml")
    config = load_and_validate_config(path)
    generator = torch.Generator().manual_seed(71)
    images = torch.rand((256, 1, 28, 28), generator=generator)
    if condition == "constant":
        images.zero_()
    bad_images = images.clone()
    bad_images[0, 0, 0, 0] = float("nan")
    batches = [(bad_images if condition == "nonfinite" and step == 255 else images,
                (torch.arange(256) + step) % 10) for step in range(257)]
    from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader
    train = VerifiedTestLoader(batches)
    monkeypatch.setattr(mnist, "build_student_mnist49_data", lambda _config: (train, batches[:1]))
    workload = mnist.build_student_mnist49_workload(
        config, recorder_factory=_ordinary_recorder_factory(config, tmp_path)
    )
    assert workload.metadata["vision_raw_data_identity"] is train.vision_raw_data_identity
    cat = workload.cat_step
    recorder = cat._recorder
    guard = workload.metadata["student_warmup_range_guard"]
    state = dict(zip(guard.__code__.co_freevars, (cell.cell_contents for cell in guard.__closure__), strict=True))["state"]
    addresses = (state["warmup_minimum"].data_ptr(), state["warmup_maximum"].data_ptr())
    captured = torch.empty((256, 500), dtype=torch.float32, device="cuda")
    original_exact = cat._exact_values_fn
    original_select = cat._select
    original_update = cat._apply_update
    original_observe = cat._estimator.observe
    selected = []
    updated = []
    observed = []

    def exact(*args, **kwargs):
        original_exact(*args, **kwargs)
        step = kwargs["global_step"]
        if step < 256:
            captured[step].copy_(kwargs["exact_out"])

    def select(step):
        selected.append(step)
        return original_select(step)

    def update(*args, **kwargs):
        updated.append(args[5])
        return original_update(*args, **kwargs)

    def observe(*args, **kwargs):
        observed.append(kwargs["step"])
        return original_observe(*args, **kwargs)

    monkeypatch.setattr(cat, "_exact_values_fn", exact)
    monkeypatch.setattr(cat, "_select", select)
    monkeypatch.setattr(cat, "_apply_update", update)
    monkeypatch.setattr(cat._estimator, "observe", observe)
    import runpy
    terminal_metadata = runpy.run_path(
        "tests/experiments/test_training_sections.py"
    )["_terminal_metadata"]()
    guard_failure = condition != "valid"
    if not guard_failure:
        run_training(workload=workload, batches=batches, recorder=recorder, cat_step=cat,
                     planned_steps=257, terminal_metadata=terminal_metadata)
        assert selected == list(range(257))
    else:
        with pytest.raises(RuntimeError):
            run_training(workload=workload, batches=batches, recorder=recorder, cat_step=cat,
                         planned_steps=257, terminal_metadata=terminal_metadata)
        assert selected[:256] == list(range(256))
        assert not any(step >= 256 for step in updated + observed)
    report = cat.report()
    if condition == "constant":
        assert report["completed_global_step"] == 255 and report["first_failed_step"] == -1
    elif condition == "nonfinite":
        assert report["completed_global_step"] == 254 and report["first_failed_step"] == 255
    else:
        assert report["completed_global_step"] == 256
    assert addresses == (state["warmup_minimum"].data_ptr(), state["warmup_maximum"].data_ptr())
    observed_capture = captured[:255] if condition == "nonfinite" else captured
    expected_minimum = observed_capture.to(torch.float64).amin(dim=0)
    expected_maximum = observed_capture.to(torch.float64).amax(dim=0)
    torch.testing.assert_close(state["warmup_minimum"], expected_minimum, equal_nan=True)
    torch.testing.assert_close(state["warmup_maximum"], expected_maximum, equal_nan=True)
    if condition == "valid":
        assert torch.all(expected_maximum > expected_minimum).item()


@pytest.mark.cuda
@pytest.mark.parametrize("stage", ["exact", "prepare", "query", "optimizer_prepare", "update"])
def test_cuda_student_warmup_guard_host_estimator_after_stage_failure(
    monkeypatch: pytest.MonkeyPatch, stage: str,
) -> None:
    """A native failure after each stage prevents the next Student observation commit."""
    path = ("configs/paper-suite/student_mnist49/"
            "cat_ar0p1_student_t_copula_random_sparse_architectural_linear_row_gradient_cpp/"
            "seed0/experiment.toml")
    config = load_and_validate_config(path)
    generator = torch.Generator().manual_seed(31)
    images = torch.rand((256, 1, 28, 28), generator=generator)
    batches = [(images, (torch.arange(256) + step) % 10) for step in range(17)]
    from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader
    train = VerifiedTestLoader(batches)
    monkeypatch.setattr(mnist, "build_student_mnist49_data", lambda _config: (train, batches[:1]))
    workload = mnist.build_student_mnist49_workload(config)
    assert workload.metadata["vision_raw_data_identity"] is train.vision_raw_data_identity
    cat = workload.cat_step
    for step in range(16):
        cat.step(batches[step], global_step=step)
    estimator = cat._estimator
    observations_before = estimator.observation_count
    ring_before = estimator.X.copy()
    mask_before = estimator.M.copy()
    fit_before = estimator.fit_state
    owner, name = {
        "exact": (cat, "_exact_values_fn"),
        "prepare": (cat, "_prepare_exact_values"),
        "query": (estimator, "estimate"),
        "optimizer_prepare": (cat, "_prepare_update"),
        "update": (cat, "_apply_update"),
    }[stage]
    original = getattr(owner, name)
    injected = []

    def fail_after(*args, **kwargs):
        result = original(*args, **kwargs)
        cat._selector.fatal_selector_status.fill_(9)
        injected.append(stage)
        return result

    monkeypatch.setattr(owner, name, fail_after)
    cat.step(batches[16], global_step=16)
    torch.cuda.synchronize()
    report = cat.report()
    assert injected == [stage]
    assert report["runtime_error"] == 9
    assert report["completed_global_step"] == 15 and report["first_failed_step"] == 16
    assert estimator.observation_count == observations_before
    assert (estimator.X == ring_before).all() and (estimator.M == mask_before).all()
    assert estimator.fit_state is fit_before
    assert cat._geometry.active_count.item() == 500
    assert cat._geometry.dormant_count.item() == 0


def test_mnist49_pool_lift_exactly_matches_hand_calculation() -> None:
    blocks = torch.arange(49, dtype=torch.float32).reshape(1, 1, 7, 7)
    image = blocks.repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)
    actual = StudentMNIST49Linear.pool_and_lift(image)
    pooled = blocks.flatten(1)
    expected = pooled + image.mean().reshape(1, 1) * (2.0**-10)
    assert actual.shape == (1, 49)
    assert torch.equal(actual, expected)


def test_mnist49_parameter_map_has_exact_500_coordinate_row_order(repository_root) -> None:
    model = StudentMNIST49Linear()
    mapping = _build_student_mnist49_geometry(model, _config(repository_root))
    assert mapping.total_coordinates == STUDENT_MNIST49_COORDINATES == 500
    assert len(mapping.units) == 10
    assert all(unit.coordinate_cost == 50 for unit in mapping.units)
    assert tuple(mapping.units[0].flat_indices) == (*range(49), 490)
    assert tuple(mapping.units[9].flat_indices) == (*range(441, 490), 499)
    assert sum(mapping.units[index].coordinate_cost for index in [0]) == 50
    assert sum(mapping.units[index].coordinate_cost for index in range(5)) == 250


def test_student_mnist49_direct_compact_order_parity_zero_count_poison_suffix_and_none(repository_root) -> None:
    torch.manual_seed(123)
    model = StudentMNIST49Linear()
    mapping = _build_student_mnist49_geometry(model, _config(repository_root))
    images = torch.randn(8, 1, 28, 28)
    targets = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int64)
    pooled = model.pool_and_lift(images)
    logits = model.linear(pooled)
    loss = F.cross_entropy(logits, targets, reduction="mean")
    weight_grad, bias_grad = torch.autograd.grad(loss, (model.linear.weight, model.linear.bias))
    dense = torch.cat((weight_grad.reshape(-1), bias_grad.reshape(-1)))

    selected = torch.tensor(
        [*mapping.units[2].flat_indices, *mapping.units[7].flat_indices],
        dtype=torch.int64,
    )
    output = torch.full((selected.numel(),), float("nan"), dtype=torch.float32)
    linear_row_selected_gradient_reference(
        pooled,
        logits.detach(),
        targets,
        selected,
        torch.tensor(selected.numel(), dtype=torch.int64),
        output,
    )
    assert torch.allclose(output, dense.index_select(0, selected), atol=1e-6, rtol=1e-6)


def test_student_mnist49_exact_acquisition_has_no_persistent_staging_buffer() -> None:
    source = inspect.getsource(mnist.build_student_mnist49_workload)
    assert "exact_workspace" not in source
    assert "runtime.geometry" not in source
    assert "optimizer_applier" not in source
    setup = source.split('    if cat_enabled:\n        state["warmup_minimum"]', 1)[1].split('    def data_to_device', 1)[0]
    exact = source.split('    def cat_exact(', 1)[1].split('    cat_step = None', 1)[0]

    def assert_direct_output(setup_body: str, exact_body: str) -> None:
        """Check dense-only setup and direct CAT exact output."""
        assert '    else:\n        state.update(_student_dense_update_state' in setup_body
        assert '_student_dense_update_state' not in setup_body.split('    else:', 1)[0]
        assert 'torch.empty(' not in exact_body and 'exact_workspace' not in exact_body

    assert_direct_output(setup, exact)
    with pytest.raises(AssertionError):
        assert_direct_output(setup, exact + '\ntorch.empty(500)')
    with pytest.raises(AssertionError):
        assert_direct_output(setup.replace('    else:', '    if cat_enabled:'), exact)


def test_student_mnist49_has_no_dormant_gradient_scoring_pass() -> None:
    source = inspect.getsource(mnist.build_student_mnist49_workload)
    assert "conditional_samples" not in source
    assert "conditional_error" not in source
    assert "frozen_error" not in source
    assert "dormant_gradient" not in source
    assert "VineCopulaEstimator" not in source


def test_mnist49_zero_gaussian_student_conditions_share_schedule(repository_root) -> None:
    base = repository_root / "configs/paper-suite/student_mnist49"
    paths = (
        base / "cat_ar0p1_zero_random_sparse_architectural_linear_row_gradient_cpp/seed0/experiment.toml",
        base / "cat_ar0p1_gaussian_lre_random_sparse_architectural_linear_row_gradient_cpp/seed0/experiment.toml",
        base / "cat_ar0p1_student_t_copula_random_sparse_architectural_linear_row_gradient_cpp/seed0/experiment.toml",
    )
    configs = tuple(load_and_validate_config(path) for path in paths)
    schedule = [
        (
            config.experiment.seed,
            config.cat.active_ratio,
            config.cat.warmup_steps,
            config.cat.closure,
            config.cat.compute_level,
            config.cat.selector["name"],
            config.cat.selector["unit"],
            config.training.epochs,
            config.training.learning_rate,
        )
        for config in configs
    ]
    assert schedule[0] == schedule[1] == schedule[2]


def test_mnist49_minimum_matched_conditions_include_full_exact_zero_gaussian_and_student(repository_root) -> None:
    root = repository_root / "configs/paper-suite/student_mnist49"
    paths = {
        "full_exact": root / "baseline_full_exact/seed0/experiment.toml",
        "zero": root / "cat_ar0p1_zero_random_sparse_architectural_linear_row_gradient_cpp/seed0/experiment.toml",
        "gaussian": root / "cat_ar0p1_gaussian_lre_random_sparse_architectural_linear_row_gradient_cpp/seed0/experiment.toml",
        "student": root / "cat_ar0p1_student_t_copula_random_sparse_architectural_linear_row_gradient_cpp/seed0/experiment.toml",
    }
    configs = {name: load_and_validate_config(path) for name, path in paths.items()}

    assert configs["full_exact"].control.kind == "full_exact"
    assert configs["full_exact"].control.compute_level is None
    assert configs["full_exact"].cat is None
    assert configs["zero"].cat.estimator["name"] == "zero"
    assert configs["gaussian"].cat.estimator["name"] == "lowrank_diagonal"
    assert configs["student"].cat.estimator["name"] == "student_t_copula"
    for config in configs.values():
        assert config.experiment.seed == 0
        assert config.use_case.protocol_id == "student_mnist49"
