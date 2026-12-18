"""Full-active selector publication and registration boundaries."""

from types import SimpleNamespace
from pathlib import Path

import pytest
import torch

from cat.common import CATConfigurationError
from cat.options import CATOptions, DistributionOptions, EstimatorOptions, OptimizerOptions, SelectorOptions, ConstantSchedule
from cat.selectors.base import SelectorEngine
import cat.step as step_module


def _optimizer() -> OptimizerOptions:
    return OptimizerOptions(
        rule="sgd", learning_rate=0.01, weight_decay=0.0,
        weight_decay_mode="none", weight_decay_scope="none",
        grad_clip_norm=0.0, grad_clip_scope="none", momentum=None,
        beta1=None, beta2=None, eps=None, lr_schedule=ConstantSchedule(),
    )
from tests.cat.test_selectors import _entry, _geometry


def _flat_geometry():
    return _geometry((_entry("w", 0, 4),), (), 4, range(4), (), range(4))


def test_flat_metadata_has_mask_without_named_units() -> None:
    engine = SelectorEngine.__new__(SelectorEngine)
    engine.geometry = _flat_geometry()
    engine.selector_name = "random"
    engine.schedule = None
    engine.root_seed = 3
    engine._prepare_native_metadata(device=torch.device("cpu"))
    assert engine._native_unit_ids == ()
    assert engine._native_selected_unit_mask.numel() == 4
    assert engine._native_unit_costs.tolist() == [1, 1, 1, 1]


def test_full_active_mask_uses_buffer_length() -> None:
    root = Path(__file__).resolve().parents[2]
    cuda = (root / "src/cat/kernels/cuda/selection.cu").read_text()
    binding = (root / "src/cat/kernels/cpp/selection.cpp").read_text()
    kernel = cuda.split("__global__ void publish_full_active_kernel(", 1)[1].split("}  // namespace", 1)[0]
    launcher = cuda.split("void launch_publish_full_active_out(", 1)[1].split("\n}", 1)[0]
    assert "const int64_t mask_count = mask ? mask->numel() : 0;" in launcher
    assert "full_descriptors.numel(), unit_count, mask_count, int64_t(8)" in launcher
    assert "mask ? mask->data_ptr<float>() : nullptr, mask_count" in launcher
    assert "float* mask, long long mask_count" in kernel
    assert "mask != nullptr && i < mask_count" in kernel
    assert "i == 2 ? unit_count : (i == 3 ? candidate_count : 0)" in kernel
    assert "mask->numel() <= max_work" in binding


@pytest.mark.cuda
@pytest.mark.parametrize("route", ["warmup", "full_budget"])
@pytest.mark.parametrize("latch", ["runtime", "estimator", "clear"])
def test_flat_full_active_real_engine(route: str, latch: str) -> None:
    from cat.kernels import build

    build.ensure_lowrank_extension_loaded()
    device = torch.device("cuda")
    engine = SelectorEngine(
        geometry=_flat_geometry(), root_seed=3, active_ratio=None,
        active_count=2 if route == "warmup" else 4,
        warmup_steps=1 if route == "warmup" else 0,
        fatal_selector_status=torch.zeros((), dtype=torch.int32, device=device),
        fatal_estimator_status=torch.zeros((), dtype=torch.int32, device=device),
        active_indices_buffer=torch.full((4,), -9, dtype=torch.int64, device=device),
        dormant_indices_buffer=torch.full((4,), -9, dtype=torch.int64, device=device),
        active_count_device=torch.full((), 9, dtype=torch.int64, device=device),
        dormant_count_device=torch.full((), 9, dtype=torch.int64, device=device),
        selector_name="random", selector_unit="flat_parameter",
    )
    assert engine._native_unit_ids == ()
    assert engine._native_selected_unit_mask.numel() == 4
    engine._native_selected_unit_mask.fill_(9)
    engine._native_operation_counts.fill_(9)
    if latch == "runtime":
        engine.fatal_selector_status.fill_(17)
    elif latch == "estimator":
        engine.fatal_estimator_status.fill_(19)
    before = {name: value.clone() for name, value in vars(engine).items() if isinstance(value, torch.Tensor)}
    engine.select(estimator=None, step=0)
    torch.cuda.synchronize()
    assert engine._last_diagnostics.selector_bypassed_reason == (
        "cat_warmup" if route == "warmup" else "all_active_budget"
    )
    if latch != "clear":
        for name, value in before.items():
            assert torch.equal(getattr(engine, name), value), name
        return
    assert engine._native_selected_unit_mask.tolist() == [1.0, 1.0, 1.0, 1.0]
    assert engine._native_operation_counts.tolist() == [0, 0, 0, 4, 0, 0, 0, 0]
    assert engine.active_indices_buffer.tolist() == [0, 1, 2, 3]
    assert engine.active_count_device.item() == 4
    assert engine.dormant_count_device.item() == 0


def _engine(*, window: bool) -> SelectorEngine:
    """Construct an isolated CPU selector with distinct persistent outputs."""
    engine = SelectorEngine.__new__(SelectorEngine)
    device = torch.device("cuda")
    engine.trainable_indices_tensor = torch.arange(4, dtype=torch.int64, device=device)
    engine.candidate_indices_tensor = torch.arange(3, dtype=torch.int64, device=device)
    engine._full_active_parameter_descriptors = torch.tensor([[0, 4]], dtype=torch.int64, device=device)
    engine.fatal_selector_status = torch.zeros((), dtype=torch.int32, device=device)
    engine.fatal_estimator_status = torch.zeros((), dtype=torch.int32, device=device)
    engine.active_indices_buffer = torch.full((5,), -9, dtype=torch.int64, device=device)
    engine.dormant_indices_buffer = torch.full((5,), -9, dtype=torch.int64, device=device)
    engine.active_count_device = torch.tensor(0, dtype=torch.int64, device=device)
    engine.dormant_count_device = torch.tensor(0, dtype=torch.int64, device=device)
    for name in ("active_parameter_descriptors", "dormant_parameter_descriptors",
                 "active_owner_descriptors", "dormant_owner_descriptors",
                 "active_forced_gradient_descriptors", "dormant_forced_gradient_descriptors",
                 "active_exact_pack_descriptors", "dormant_exact_pack_descriptors"):
        setattr(engine, name, torch.full((1, 2), 9, dtype=torch.int64, device=device))
    engine._native_unit_ids = () if window else ("a", "b")
    engine._native_selected_unit_mask = None if window else torch.full((2,), 9.0, device=device)
    engine._native_operation_counts = None if window else torch.full((8,), 9, dtype=torch.int64, device=device)
    engine._native_requested_variance_mass = None if window else torch.tensor(9.0, dtype=torch.float64, device=device)
    engine._native_selected_variance_mass = None if window else torch.tensor(9.0, dtype=torch.float64, device=device)
    engine._native_whole_unit_overshoot = None if window else torch.tensor(9, dtype=torch.int64, device=device)
    diagnostics = SimpleNamespace(
        active_count_device=engine.active_count_device,
        dormant_count_device=engine.dormant_count_device,
    )
    engine._warmup_diagnostics = diagnostics
    engine._full_active_diagnostics = diagnostics
    return engine


@pytest.mark.cuda
@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("reason", ["cat_warmup", "all_active_budget"])
def test_full_active_dispatch_preserves_buffers(monkeypatch: pytest.MonkeyPatch, window: bool, reason: str) -> None:
    """Pass persistent operands to one publisher without Python tensor writes."""
    engine = _engine(window=window)
    calls = []
    monkeypatch.setattr(torch.ops.CAT, "publish_full_active_out", lambda *args: calls.append(args), raising=False)
    before = {name: value.clone() for name, value in vars(engine).items() if isinstance(value, torch.Tensor)}
    returned = engine._select_all_active(reason=reason)
    expected = (engine.trainable_indices_tensor, engine._full_active_parameter_descriptors,
                engine.fatal_selector_status, engine.fatal_estimator_status,
                engine.active_indices_buffer, engine.active_count_device, engine.dormant_count_device,
                engine.active_parameter_descriptors, engine.dormant_parameter_descriptors,
                engine.active_owner_descriptors, engine.dormant_owner_descriptors,
                engine.active_forced_gradient_descriptors, engine.dormant_forced_gradient_descriptors,
                engine.active_exact_pack_descriptors, engine.dormant_exact_pack_descriptors,
                engine._native_selected_unit_mask, engine._native_operation_counts,
                engine._native_requested_variance_mass, engine._native_selected_variance_mass,
                engine._native_whole_unit_overshoot, len(engine._native_unit_ids),
                engine.candidate_indices_tensor.numel())
    assert len(calls) == 1
    assert all(actual is wanted if isinstance(wanted, torch.Tensor) or wanted is None else actual == wanted
               for actual, wanted in zip(calls[0], expected, strict=True))
    assert all(torch.equal(getattr(engine, name), value) for name, value in before.items())
    assert all(actual is wanted for actual, wanted in zip(returned, (engine.active_indices_buffer,
        engine.active_count_device, engine.dormant_indices_buffer, engine.dormant_count_device), strict=True))
    assert engine._last_diagnostics is (engine._warmup_diagnostics if reason == "cat_warmup" else engine._full_active_diagnostics)


def test_full_active_missing_operation_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Direct calls fail when the native publisher has not been registered."""
    monkeypatch.setattr(torch.ops.CAT, "publish_full_active_out", None, raising=False)
    with pytest.raises(CATConfigurationError, match="full.active.*not registered"):
        _engine(window=False)._select_all_active(reason="all_active_budget")


def test_zero_setup_loads_before_requiring_publisher(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fresh Zero setup requires the publisher only after native extension loading."""
    events = []
    model = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device=SimpleNamespace(type="cuda"))]))
    geometry = SimpleNamespace(total=4, candidate_indices=range(4), parameter_bindings=(model, ()), active_indices=object(),
                               dormant_indices=object(), active_count=object(), dormant_count=object())
    fitted = SimpleNamespace(runtime=SimpleNamespace(fatal_selector_status=object()), fatal_estimator_status=object())
    monkeypatch.setattr(step_module, "_prepare_geometry", lambda *args, **kwargs: geometry)
    monkeypatch.setattr(step_module, "_build_estimator_for_cat", lambda *args, **kwargs: fitted)
    monkeypatch.setattr(step_module, "SelectorEngine", lambda **kwargs: events.append("selector") or object())
    monkeypatch.setattr(step_module.native_build, "ensure_lowrank_extension_loaded", lambda: events.append("load"))
    def require(ops: tuple[str, ...]) -> None:
        assert events == ["selector", "load"]
        assert ops == ("publish_full_active_out", "prepare_exact_output_out")
        events.append("require")
        raise RuntimeError("publisher missing")
    monkeypatch.setattr(step_module, "require_registered_ops", require)
    with pytest.raises(RuntimeError, match="publisher missing"):
        step_module.build_cat_step(model, options=CATOptions(seed=0, closure="None", compute_level="dense", planned_steps=1, active_count=4, optimizer=_optimizer()),
            selector=SelectorOptions(name="random", unit="flat_parameter"), estimator=EstimatorOptions(name="zero"),
            distribution=DistributionOptions(), loss_fn=lambda *args: None, exact_values_fn=lambda *args: None)
    assert events == ["selector", "load", "require"]


@pytest.mark.cuda
@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("latch", ["runtime", "estimator", "clear"])
@pytest.mark.parametrize("reason", ["cat_warmup", "all_active_budget"])
def test_full_active_native_publication(window: bool, latch: str, reason: str) -> None:
    """Check all publication outputs and preserved suffixes under both latches."""
    from cat.kernels import build

    build.ensure_lowrank_extension_loaded()
    engine = _engine(window=window)
    for name, value in tuple(vars(engine).items()):
        if isinstance(value, torch.Tensor):
            setattr(engine, name, value.cuda())
    if latch == "runtime":
        engine.fatal_selector_status.fill_(17)
    elif latch == "estimator":
        engine.fatal_estimator_status.fill_(19)
    before = {name: value.clone() for name, value in vars(engine).items() if isinstance(value, torch.Tensor)}
    returned = engine._select_all_active(reason=reason)
    torch.cuda.synchronize()
    assert returned[0] is engine.active_indices_buffer
    assert returned[2] is engine.dormant_indices_buffer
    if latch != "clear":
        for name, value in before.items():
            assert torch.equal(getattr(engine, name), value), name
        return
    assert engine.active_indices_buffer.tolist() == [0, 1, 2, 3, -9]
    assert torch.equal(engine.dormant_indices_buffer, before["dormant_indices_buffer"])
    assert engine.active_count_device.item() == 4
    assert engine.dormant_count_device.item() == 0
    for name in ("active_parameter_descriptors", "active_owner_descriptors",
                 "active_forced_gradient_descriptors", "active_exact_pack_descriptors"):
        assert getattr(engine, name).tolist() == [[0, 4]]
    for name in ("dormant_parameter_descriptors", "dormant_owner_descriptors",
                 "dormant_forced_gradient_descriptors", "dormant_exact_pack_descriptors"):
        assert getattr(engine, name).tolist() == [[0, 0]]
    if not window:
        assert engine._native_selected_unit_mask.tolist() == [1.0, 1.0]
        assert engine._native_operation_counts.tolist() == [0, 0, 2, 3, 0, 0, 0, 0]
        assert engine._native_requested_variance_mass.item() == 0
        assert engine._native_selected_variance_mass.item() == 0
        assert engine._native_whole_unit_overshoot.item() == 0


@pytest.mark.cuda
def test_full_active_supported_aliases_and_rejected_overlap() -> None:
    """Exact input and equal-output aliases work while partial overlap is rejected."""
    from cat.kernels import build

    build.ensure_lowrank_extension_loaded()
    engine = _engine(window=False)
    for name, value in tuple(vars(engine).items()):
        if isinstance(value, torch.Tensor):
            setattr(engine, name, value.cuda())
    engine.active_indices_buffer = engine.trainable_indices_tensor
    engine.active_parameter_descriptors = engine._full_active_parameter_descriptors
    engine.active_owner_descriptors = engine.active_parameter_descriptors
    engine.dormant_owner_descriptors = engine.dormant_parameter_descriptors
    engine._native_selected_variance_mass = engine._native_requested_variance_mass
    engine._select_all_active(reason="all_active_budget")
    torch.cuda.synchronize()
    assert engine.active_indices_buffer.tolist() == [0, 1, 2, 3]
    assert engine.active_parameter_descriptors.tolist() == [[0, 4]]
    assert engine.dormant_parameter_descriptors.tolist() == [[0, 0]]
    assert engine._native_requested_variance_mass.item() == 0
    backing = torch.arange(5, dtype=torch.int64, device="cuda")
    engine.trainable_indices_tensor = backing[:4]
    engine.active_indices_buffer = backing[1:]
    with pytest.raises(RuntimeError, match="overlaps"):
        engine._select_all_active(reason="all_active_budget")


@pytest.mark.cuda
def test_full_active_rejects_invalid_operands_before_writes() -> None:
    """Invalid descriptor shapes and output capacities fail before mutation."""
    from cat.kernels import build

    build.ensure_lowrank_extension_loaded()
    engine = _engine(window=False)
    for name, value in tuple(vars(engine).items()):
        if isinstance(value, torch.Tensor):
            setattr(engine, name, value.cuda())
    engine.active_parameter_descriptors = torch.zeros((1, 1), dtype=torch.int64, device="cuda")
    before = engine.active_indices_buffer.clone()
    with pytest.raises(RuntimeError, match="shape"):
        engine._select_all_active(reason="all_active_budget")
    assert torch.equal(engine.active_indices_buffer, before)
    engine.active_parameter_descriptors = torch.zeros((1, 2), dtype=torch.int64, device="cuda")
    engine.active_indices_buffer = torch.empty(3, dtype=torch.int64, device="cuda")
    with pytest.raises(RuntimeError, match="capacity"):
        engine._select_all_active(reason="all_active_budget")


@pytest.mark.cuda
def test_full_active_preserves_rng_and_allocation() -> None:
    """A repeated full-active publication preserves RNG and allocated device storage."""
    from cat.kernels import build

    build.ensure_lowrank_extension_loaded()
    engine = _engine(window=False)
    for name, value in tuple(vars(engine).items()):
        if isinstance(value, torch.Tensor):
            setattr(engine, name, value.cuda())
    engine._select_all_active(reason="cat_warmup")
    torch.cuda.synchronize()
    rng = torch.cuda.get_rng_state()
    allocated = torch.cuda.memory_allocated()
    engine._select_all_active(reason="cat_warmup")
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == allocated
    assert torch.equal(torch.cuda.get_rng_state(), rng)


@pytest.mark.cuda
def test_full_active_accepts_empty_metadata() -> None:
    """Empty indices and descriptors publish zero counts without indexing metadata."""
    from cat.kernels import build

    build.ensure_lowrank_extension_loaded()
    engine = _engine(window=True)
    for name, value in tuple(vars(engine).items()):
        if isinstance(value, torch.Tensor):
            setattr(engine, name, value.cuda())
    engine.trainable_indices_tensor = torch.empty(0, dtype=torch.int64, device="cuda")
    engine.candidate_indices_tensor = torch.empty(0, dtype=torch.int64, device="cuda")
    engine._full_active_parameter_descriptors = torch.empty((0, 2), dtype=torch.int64, device="cuda")
    for name in ("active_parameter_descriptors", "dormant_parameter_descriptors",
                 "active_owner_descriptors", "dormant_owner_descriptors",
                 "active_forced_gradient_descriptors", "dormant_forced_gradient_descriptors",
                 "active_exact_pack_descriptors", "dormant_exact_pack_descriptors"):
        setattr(engine, name, torch.empty((0, 2), dtype=torch.int64, device="cuda"))
    before = engine.active_indices_buffer.clone()
    engine._select_all_active(reason="cat_warmup")
    torch.cuda.synchronize()
    assert engine.active_count_device.item() == 0
    assert engine.dormant_count_device.item() == 0
    assert torch.equal(engine.active_indices_buffer, before)


@pytest.mark.cuda
def test_full_active_publication_keeps_real_native_transaction_path() -> None:
    """Exercise the current real full-active native publication transaction."""

    test_flat_full_active_real_engine("full_budget", "clear")
