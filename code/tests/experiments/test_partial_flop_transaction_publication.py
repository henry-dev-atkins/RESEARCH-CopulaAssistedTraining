"""Exercise partial FLOP evidence around real host optimiser transactions."""

from __future__ import annotations

import copy
import itertools
import json
import socket
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.utils.cpp_extension

from cat.flops import StepFlops, build_partial_step_flops, build_step_flops, checked_int64
from cat.recording import CANONICAL_SECTION_IDS
from experiments import outputs, runner, training
from experiments.config import load_toml, resolve_extends, serialize_resolved_toml_utf8, validate_resolved_config
from experiments.measurements import UnifiedMeasurements
from experiments.workloads import scientific_snapshot_writer, vision_config_steps_per_epoch, vision_planned_steps
from experiments.workloads.mnist import _mnist_checkpoint_schedule_for_steps
from tests.experiments.test_training_sections import _Workload, _step_flops


pytestmark = pytest.mark.cuda


@pytest.fixture(autouse=True)
def _host_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deny device, process, network and native-build entry points in this fixture."""
    def denied(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("unsafe host fixture operation")
    monkeypatch.setattr(torch.cuda, "_lazy_init", denied)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *args, **kwargs: None)
    monkeypatch.setattr(subprocess, "Popen", denied)
    monkeypatch.setattr(subprocess, "run", denied)
    monkeypatch.setattr(socket, "create_connection", denied)
    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(torch.utils.cpp_extension, "load", denied)
    monkeypatch.setattr(torch.utils.cpp_extension, "load_inline", denied)
    monkeypatch.setattr(torch.ops, "load_library", denied)


class _Transaction(_Workload):
    """Execute real CPU loss, backward and AdamW updates in ordinary sections."""

    def __init__(self, kind: str) -> None:
        super().__init__(planned_steps=3)
        self.model = torch.nn.Linear(1, 1)
        with torch.no_grad():
            self.model.weight.fill_(0.5)
            self.model.bias.fill_(0.1)
        self.optimiser = torch.optim.AdamW(self.model.parameters(), lr=0.05)
        self.kind = kind
        self.observations: list[Any] = []
        self.calls: list[tuple[int, Any]] = []
        self.evaluator = lambda: {"validation_accuracy": 0.5, "validation_cross_entropy": 0.25,
                                  "model_state_sha256": outputs._state_digest(self.model.state_dict())}

    def data_to_device(self, batch: Any, *, step: int) -> Any:
        return batch

    def forward(self, selection: Any, batch: Any, *, step: int) -> Any:
        return self.model(batch[0])

    def loss(self, prediction: Any, batch: Any, *, step: int) -> Any:
        return torch.nn.functional.mse_loss(prediction, batch[1])

    def acquire_exact(self, selection: Any, loss: Any, *, step: int) -> Any:
        self.optimiser.zero_grad(set_to_none=True)
        loss.backward()
        gradients = [p.grad.detach().clone() for p in self.model.parameters()]
        self.observations.append({"loss": loss.item(), "gradients": gradients})
        return gradients

    def apply_update(self, selection: Any, exact_active: Any, estimate: Any, *, step: int) -> Any:
        self.optimiser.step()
        self.observations[-1]["model"] = copy.deepcopy(self.model.state_dict())
        self.observations[-1]["optimiser"] = copy.deepcopy(self.optimiser.state_dict())
        return SimpleNamespace(successful_commit=True)

    def step_flops(self, *, step: int, selection: Any, **kwargs: Any) -> Any:
        self.calls.append((step, selection))
        if (self.kind.startswith("invalid_physical_") or self.kind.startswith("invalid_subclass_")) and step == 1:
            return build_step_flops(operation_flops={"forward": 3},
                                    operation_sections={"forward": "forward"},
                                    physical_norm_flops=kwargs["flop_facts"]["physical_norm_flops"])
        if self.kind in {"physical_overflow_missing", "physical_overflow_provider"}:
            if step < 2:
                row = _step_flops(3)
                return StepFlops(row.operation_flops, row.operation_sections, row.section_flops,
                                 row.step_flops, 2**63 - 1 if step == 0 else 1)
            if self.kind == "physical_overflow_provider":
                checked_int64(-1, "physical_norm_flops")
            return build_partial_step_flops(
                operation_flops={"forward": 3}, operation_sections={"forward": "forward"},
                complete_sections=CANONICAL_SECTION_IDS, missing_components=(), physical_norm_flops=None,
            )
        if step == 1 and self.kind == "physical_missing":
            return build_partial_step_flops(
                operation_flops={"forward": 3}, operation_sections={"forward": "forward"},
                complete_sections=CANONICAL_SECTION_IDS, missing_components=(), physical_norm_flops=None,
            )
        if step == 1 and self.kind == "partial":
            return build_partial_step_flops(operation_flops={"update": 7},
                operation_sections={"update": "apply_update"},
                complete_sections=tuple(section for section in CANONICAL_SECTION_IDS if section != "exact_values"),
                missing_components=(("backward", "exact_values", "missing facts"),), physical_norm_flops=0)
        if step == 1 and self.kind in {"negative", "overflow"}:
            checked_int64(-1 if self.kind == "negative" else 2**63, "example_flops")
        if step == 1 and self.kind == "unexpected":
            raise RuntimeError("unexpected provider sentinel")
        return _step_flops(3)


@pytest.mark.parametrize("order,case", [
    (order, case) for order in ("flops_first", "cat_first", "no_cat_capture")
    for case in ("selection", "diagnostics")
] + [(order, case) for order in ("flops_first", "cat_first")
     for case in ("zero", "sparse", "all_active")] + [("flops_first", "dense")])
def test_cat_activity_route_order_and_controls(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, order: str, case: str) -> None:
    """Keep missing and observed activity distinct across real capture orders."""
    from experiments.config import load_and_validate_config
    from tests.experiments.test_outputs import _finalized_recorder, _public_workload

    config_path = ("configs/test-suite/linear_mnist/baseline_torch/experiment.toml" if case == "dense"
                   else "configs/test-suite/linear_mnist/cat_ar0p1_zero_random_gradient_cpp/experiment.toml")
    config = load_and_validate_config(config_path)
    workload = _public_workload(4)
    original_empty = torch.empty

    def host_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Keep recorder snapshot allocation on the host in this host-only fixture."""
        if kwargs.get("device") == "cuda":
            kwargs = {key: value for key, value in kwargs.items() if key != "device"}
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", host_empty)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    def provider(**kwargs: Any) -> StepFlops:
        """Return independent host FLOP evidence for the recorder boundary."""
        return _step_flops(3)

    workload.step_flops = provider
    runtime = None if case == "dense" else SimpleNamespace(
        selector=SimpleNamespace(selection_is_full_active=lambda _step: case == "all_active"))
    count = {"zero": 0, "sparse": 2, "all_active": 4}.get(case)
    if count is not None:
        selection = SimpleNamespace(active_indices=torch.arange(4), diagnostics=SimpleNamespace(
            active_count_device=torch.tensor(count), dormant_count_device=torch.tensor(4 - count)))
    else:
        selection = None if case in {"selection", "dense"} else SimpleNamespace(diagnostics=None)

    def setup(recorder: UnifiedMeasurements) -> None:
        """Represent device-owned count and index snapshots with CPU storage."""
        if count is None:
            return
        recorder._active_count_snapshots = torch.empty(1, dtype=torch.int64)
        recorder._dormant_count_snapshots = torch.empty(1, dtype=torch.int64)
        recorder._selected_index_snapshots = torch.empty((1, 4), dtype=torch.int64)
        recorder._is_cuda_count_tensor = lambda value: isinstance(value, torch.Tensor) and value.numel() == 1

        def snapshot_indices(*, step: int, value: torch.Tensor) -> int:
            slot = recorder._slot_for_step(step)
            recorder._selected_index_snapshots[slot].copy_(value)
            return slot

        recorder._snapshot_selected_indices = snapshot_indices

    def capture(recorder: UnifiedMeasurements, step: int) -> None:
        """Exercise both real recorder capture boundaries before the step closes."""
        def flops() -> None:
            recorder.record_calculated_step_flops(step=step, examples=1, runtime=runtime, selection=selection)

        def cat() -> None:
            recorder.capture_cat_step(step=step, runtime=runtime, selection=selection)

        if order == "no_cat_capture" or case == "dense":
            flops()
        elif order == "flops_first":
            flops()
            cat()
        else:
            cat()
            flops()

    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5}, workload=workload,
                        config=config, protocol_id="mnist_linear", capture_step=capture,
                        recorder_setup=setup)
    rows = [json.loads(line) for line in (tmp_path / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    if case in {"selection", "diagnostics"}:
        assert rows[0]["realised_active_coordinate_count"] is None
        assert rows[0]["realised_dormant_coordinate_count"] is None
        assert rows[0]["functional_active_ratio"] is None
        assert {"code": "missing_cat_selection_activity", "global_step": 0,
            "field": "selection_activity", "expected": "captured CAT selection diagnostics",
            "observed": None, "message": "CAT selection activity was unavailable for the confirmed step"} in summary["checks"]["resources"]["errors"]
    else:
        expected = 4 if case == "dense" else count
        assert rows[0]["realised_active_coordinate_count"] == expected
        assert rows[0]["realised_dormant_coordinate_count"] == 4 - expected
        assert rows[0]["functional_active_ratio"] == expected / 4
        assert not any(error["code"] == "missing_cat_selection_activity"
                       for error in summary["checks"]["resources"]["errors"])


@pytest.mark.parametrize("missing", ("active", "dormant"))
@pytest.mark.parametrize("order", ("flops_first", "cat_first"))
@pytest.mark.parametrize("full", (False, True))
def test_cat_partial_count_capture_and_failed_suffix(
        tmp_path: Path, missing: str, order: str, full: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Capture each available count before the source storage changes."""
    from experiments.config import load_and_validate_config
    from experiments.workloads import mnist
    from cat.index_domain import compact_domain
    from tests.experiments.test_outputs import _finalized_recorder
    from tests.experiments.test_training_sections import _recorder

    config = load_and_validate_config(
        "configs/test-suite/linear_mnist/cat_ar0p1_zero_random_gradient_cpp/experiment.toml"
    )
    model = mnist.MNISTLinear()
    geometry = mnist._build_linear_geometry(model, config)
    pairs = tuple(model.named_parameters())
    offsets = tuple((entry.offset_start, entry.offset_end) for entry in geometry.entries)
    ids = tuple(unit.unit_id for unit in geometry.units)
    families = tuple(unit.family for unit in geometry.units)
    runs = tuple(compact_domain(unit.flat_indices).descriptor() for unit in geometry.units)
    forced = compact_domain(geometry.forced_indices).descriptor()
    runtime = SimpleNamespace(
        geometry=geometry,
        selector=SimpleNamespace(selection_is_full_active=lambda _step: full, fatal_selector_status=None),
        estimator=SimpleNamespace(fatal_estimator_status=None, options=SimpleNamespace(name="zero")),
        optimiser=object(),
    )

    class Loader(list):
        """Supply the builder's loader identity without accessing the dataset."""
        vision_raw_data_identity = {"fixture": "host"}

    loader = Loader([(torch.zeros(1, 1, 28, 28), torch.zeros(1, dtype=torch.long))])
    original_empty, original_zeros = torch.empty, torch.zeros

    def host_allocation(factory: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Keep setup workspace allocations on the host in this fixture."""
        if kwargs.get("device") == "cuda":
            kwargs = {**kwargs, "device": "cpu"}
        return factory(*args, **kwargs)

    def construct_cat(**kwargs: Any) -> Any:
        """Pass actual model geometry to the real builder's binding callback."""
        assert kwargs["model"] is model
        kwargs["bind_coordinate_data"](pairs, offsets, ids, families, runs, forced)
        return runtime

    monkeypatch.setattr(mnist, "_seed_process", lambda _config: None)
    monkeypatch.setattr(mnist, "_build_model_with_initialisation_stream", lambda *args, **kwargs: model)
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: host_allocation(original_empty, *args, **kwargs))
    monkeypatch.setattr(torch, "zeros", lambda *args, **kwargs: host_allocation(original_zeros, *args, **kwargs))
    monkeypatch.setattr(mnist, "ensure_lowrank_extension_loaded", lambda *args, **kwargs: None)
    monkeypatch.setattr(mnist, "build_public_cat_step", construct_cat)
    monkeypatch.setattr(mnist, "_model_applier_provenance", lambda *args: {})
    with monkeypatch.context() as builder_patch:
        builder_patch.setattr(torch.cuda, "is_available", lambda: True)
        workload = mnist.build_linear_image_workload(
            config, dataset_name="MNIST", model_factory=mnist.MNISTLinear,
            data_builder=lambda _config: (loader, loader), allowed_use_cases={"linear_mnist"},
        )
    bound_provider = workload.step_flops
    assert bound_provider.func is mnist._linear_image_flop_provider
    assert bound_provider.keywords["model"] is model
    assert bound_provider.keywords["config"] is config
    total = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    active_value = total if full else 2
    active = torch.tensor(active_value, dtype=torch.int64)
    dormant = torch.tensor(total - active_value, dtype=torch.int64)
    selection = SimpleNamespace(active_indices=torch.arange(total), diagnostics=SimpleNamespace(
        active_count_device=None if missing == "active" else active,
        dormant_count_device=None if missing == "dormant" else dormant,
        forced_active_count=0,
    ))
    seen: list[tuple[Any, Any]] = []

    def provider(*, selection: Any, **kwargs: Any) -> Any:
        """Record materialised counts and forward to the builder-bound provider."""
        diagnostics = selection.diagnostics
        seen.append((diagnostics.active_count_device, diagnostics.dormant_count_device))
        if diagnostics.active_count_device is None or diagnostics.dormant_count_device is None:
            return None
        return bound_provider(selection=selection, **kwargs)

    provider.independent_physical_norm_flops = bound_provider.independent_physical_norm_flops
    workload.step_flops = provider

    def setup(recorder: UnifiedMeasurements) -> None:
        """Represent only device-owned snapshot storage with host tensors."""
        recorder._runtime_selection_report(runtime)
        recorder._active_count_snapshots = torch.empty(2, dtype=torch.int64)
        recorder._dormant_count_snapshots = torch.empty(2, dtype=torch.int64)
        recorder._selected_index_snapshots = torch.empty((2, total), dtype=torch.int64)
        recorder._is_cuda_count_tensor = lambda value: isinstance(value, torch.Tensor) and value.numel() == 1

        def snapshot_indices(*, step: int, value: torch.Tensor) -> int:
            """Stage the test-owned selected indices in the recorder slot."""
            slot = recorder._slot_for_step(step)
            recorder._selected_index_snapshots[slot].copy_(value)
            return slot

        recorder._snapshot_selected_indices = snapshot_indices

    def capture(recorder: UnifiedMeasurements, step: int) -> None:
        """Use both actual recorder entry points before reusing source tensors."""
        def flops() -> None:
            recorder.record_calculated_step_flops(step=step, examples=1, runtime=runtime, selection=selection)

        def cat() -> None:
            recorder.capture_cat_step(step=step, runtime=runtime, selection=selection)

        if order == "flops_first":
            flops()
            cat()
        else:
            cat()
            flops()
        active.fill_(0)
        dormant.fill_(0)

    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5}, workload=workload,
                        config=config, protocol_id="mnist_linear", recorder_setup=setup,
                        capture_step=capture)
    row = json.loads((tmp_path / "steps.jsonl").read_text(encoding="utf-8").splitlines()[0])
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    expected = (None, total - active_value) if missing == "active" else (active_value, None)
    assert (row["realised_active_coordinate_count"], row["realised_dormant_coordinate_count"]) == expected
    assert seen == [expected]
    assert row["step_flops"] is None
    assert [error["code"] for error in summary["checks"]["resources"]["errors"]].count(
        "missing_cat_selection_activity") == 1

    seen.clear()
    active.fill_(active_value)
    dormant.fill_(total - active_value)
    failed_root = tmp_path / "failed_suffix"
    failed_root.mkdir()
    failed = _recorder(failed_root, event_capacity=2, config=config, workload=workload)
    setup(failed)
    failed.begin_trajectory()
    failed.begin_step(0)
    capture(failed, 0)
    for section in CANONICAL_SECTION_IDS:
        failed.begin_section(section, 0)
        failed.end_section(section, 0, outcome="completed")
    failed.end_step(0, outcome="completed")
    failed.record_completed_work(step=0, examples=1)
    active.fill_(active_value)
    dormant.fill_(total - active_value)
    failed.begin_step(1)
    capture(failed, 1)
    failed.end_step(1, outcome="failed")
    failed.end_trajectory(outcome="failed")
    assert seen == [expected]
    assert 1 not in failed._device_step_activity
    assert all(item.step != 1 for item in failed._deferred_calculated_step_flops)


@pytest.mark.parametrize("missing_step", (0, 1))
@pytest.mark.parametrize("missing", ("selection", "diagnostics"))
@pytest.mark.parametrize("damage", ("none", "absent_error", "forged_error"))
def test_missing_cat_activity_connected_publication_and_reuse(
        tmp_path: Path, missing: str, missing_step: int, damage: str,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Publish the missing confirmed activity and reuse its unchanged evidence."""
    from experiments.config import load_and_validate_config
    from experiments.workloads import mnist
    from tests.experiments.test_outputs import _finalized_recorder, _write_ordinary_test_provenance

    config = load_and_validate_config(
        "configs/test-suite/linear_mnist/cat_ar0p1_zero_random_gradient_cpp/experiment.toml"
    )
    model = mnist.MNISTLinear()
    geometry = mnist._build_linear_geometry(model, config)
    runtime = SimpleNamespace(geometry=geometry,
                              selector=SimpleNamespace(selection_is_full_active=lambda _step: False))
    workload = SimpleNamespace(model=model, step_flops=lambda **_: _step_flops(3))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    absent = None if missing == "selection" else SimpleNamespace(diagnostics=None)
    total = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    active = torch.tensor(2, dtype=torch.int64)
    dormant = torch.tensor(total - 2, dtype=torch.int64)
    selection = SimpleNamespace(active_indices=torch.arange(3), diagnostics=SimpleNamespace(
        active_count_device=active, dormant_count_device=dormant, forced_active_count=0,
    ))

    def setup(recorder: UnifiedMeasurements) -> None:
        """Bind the real setup geometry before recording starts."""
        recorder._runtime_selection_report(runtime)
        recorder._active_count_snapshots = torch.empty(3, dtype=torch.int64)
        recorder._dormant_count_snapshots = torch.empty(3, dtype=torch.int64)
        recorder._selected_index_snapshots = torch.empty((3, 3), dtype=torch.int64)
        recorder._is_cuda_count_tensor = lambda value: isinstance(value, torch.Tensor) and value.numel() == 1

        def snapshot_indices(*, step: int, value: torch.Tensor) -> int:
            """Represent only the unavailable device copy using host-owned slots."""
            slot = recorder._slot_for_step(step)
            recorder._selected_index_snapshots[slot].copy_(value)
            return slot

        recorder._snapshot_selected_indices = snapshot_indices

    def capture(recorder: UnifiedMeasurements, step: int) -> None:
        """Record the real CAT capture and independent FLOP observation."""
        active.fill_(step + 1)
        dormant.fill_(total - step - 1)
        current = absent if step == missing_step else selection
        recorder.capture_cat_step(step=step, runtime=runtime, selection=current)
        recorder.record_calculated_step_flops(step=step, examples=1, runtime=runtime, selection=current)

    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5}, workload=workload,
                        config=config, protocol_id="mnist_linear", recorder_setup=setup, capture_step=capture,
                        steps=3)
    rows = [json.loads(line) for line in (tmp_path / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert [row["realised_active_coordinate_count"] for row in rows] == [
        None if step == missing_step else step + 1 for step in range(3)]
    assert rows[missing_step]["realised_dormant_coordinate_count"] is None
    assert all(row["step_flops"] == 3 for row in rows)
    error = {"code": "missing_cat_selection_activity", "global_step": missing_step,
             "field": "selection_activity", "expected": "captured CAT selection diagnostics",
             "observed": None, "message": "CAT selection activity was unavailable for the confirmed step"}
    assert [item for item in summary["checks"]["resources"]["errors"]
            if item["code"] == "missing_cat_selection_activity"] == [error]
    assert summary["completed_training_steps"] == 3
    assert summary["checks"]["quality"]["state"] == "ok"
    assert summary["flops"]["training_flops"] == 9
    assert outputs.load_ordinary_status(tmp_path).state == "completed"
    identity = {"test": "ordinary_outputs"}
    _write_ordinary_test_provenance(tmp_path, identity=identity)
    def verify() -> Path:
        return outputs.verify_ordinary_reusable_or_block(
            tmp_path, expected_digest=outputs.sha256_file(tmp_path / "resolved.toml"),
            expected_execution_identity=identity, required_artifacts=outputs.ordinary_required_artifacts(),
        )

    before = {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert verify() == tmp_path
    assert before == {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    if damage != "none":
        errors = summary["checks"]["resources"]["errors"]
        if damage == "absent_error":
            errors.remove(error)
            if not errors:
                summary["checks"]["resources"]["state"] = "ok"
        else:
            errors[errors.index(error)] = {**error, "global_step": (missing_step + 1) % 3}
        outputs.write_json_atomic(tmp_path / "summary.json", summary)
        before = {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        with pytest.raises(outputs.ExistingResultError):
            verify()
        assert before == {p.relative_to(tmp_path).as_posix(): p.read_bytes()
                          for p in tmp_path.rglob("*") if p.is_file()}


@pytest.mark.parametrize("publication_failure", ["none", "injected", "existing"])
@pytest.mark.parametrize("missing", ["selection", "diagnostics"])
def test_missing_cat_activity_failed_execution_publication(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, publication_failure: str, missing: str) -> None:
    """Keep the confirmed recorder prefix and original error through the real worker."""
    from experiments import measurements
    from experiments.workloads import _reference, synthetic
    from tests.experiments.test_training_sections import _Event

    source = Path("configs/paper-suite/synthetic_gradient_variance/zero/seed0/experiment.toml")
    document = copy.deepcopy(resolve_extends(source, load_toml(source)))
    root = tmp_path / "result"
    root.mkdir()
    outputs.write_atomic(root / "resolved.toml", serialize_resolved_toml_utf8(document))
    outputs.write_ordinary_status(root, outputs.initial_ordinary_status())
    primary = RuntimeError("injected second-step failure")
    if publication_failure == "injected":
        primary.__notes__ = "earlier evidence"
    publication_error = RuntimeError("injected partial publication failure")
    seen: dict[str, Any] = {"events": [], "capture": [], "abort": []}
    selection = None if missing == "selection" else SimpleNamespace(diagnostics=None)

    class HostCAT:
        """Represent the device owner while recording real host transactions."""

        def __init__(self, model: Any) -> None:
            self.model = model
            self.recorder = None
            self.optimiser = object()
            self.selector = SimpleNamespace(selection_is_full_active=lambda _step: False)
            self.estimator = SimpleNamespace(options=SimpleNamespace(name="zero"))
            self.last_selection = selection
            self.last_estimate = None
            self.last_flop_facts = None
            self.completed_global_step = -1
            self.first_failed_step = -1

        def step(self, batch: Any, *, global_step: int) -> SimpleNamespace:
            recorder = self.recorder or seen["recorder"]
            recorder.begin_step(global_step)
            try:
                for section in CANONICAL_SECTION_IDS:
                    recorder.begin_section(section, global_step)
                    if section == "apply_update":
                        with torch.no_grad():
                            self.model.theta.sub_(0.01 * batch.gradient)
                        if global_step == 1:
                            raise primary
                    if section == "observe_active":
                        seen["capture"].append(global_step)
                        recorder.capture_cat_step(step=global_step, runtime=self, selection=selection)
                    recorder.end_section(section, global_step, outcome="completed")
                recorder.end_step(global_step, outcome="completed")
                self.completed_global_step = global_step
            except BaseException:
                recorder.end_step(global_step, outcome="failed")
                self.first_failed_step = global_step
                raise
            return SimpleNamespace(prediction=None, loss=None)

        def report(self) -> dict[str, Any]:
            return {"completed_global_step": self.completed_global_step,
                    "first_failed_step": self.first_failed_step,
                    "runtime_error": None, "estimator_error": None}

    monkeypatch.setattr(synthetic, "_require_cuda_config", lambda _config: None)
    monkeypatch.setattr(synthetic, "_torch_device", lambda _config: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    def build_host_cat(**kwargs: Any) -> HostCAT:
        """Populate the builder-owned CAT setup state used by provenance."""
        cat = HostCAT(kwargs["model"])
        kwargs["setup_bindings"]["cat_optimiser"] = cat.optimiser
        kwargs["setup_bindings"]["cat_fatal_selector_status"] = None
        kwargs["setup_bindings"]["cat_first_failed_step_device"] = None
        return cat

    monkeypatch.setattr(synthetic, "build_public_cat_step", build_host_cat)
    monkeypatch.setattr(synthetic, "_model_applier_provenance",
                        lambda model, _owner: synthetic._sgd_closure_provenance(
                            model, (("theta", model.theta),), 0.01))
    monkeypatch.setattr(_reference, "seed_process", lambda _config: None)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda _config: None)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda _config: None)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_kwargs: {"test": "host"})
    original_build = runner._build_workload

    def build(config: Any, *, recorder_factory: Any = None) -> Any:
        """Build the real generated input and use an independent shared FLOP control."""
        workload = original_build(config, recorder_factory=recorder_factory)
        workload.step_flops = lambda **_kwargs: _step_flops(3)
        seen["workload"] = workload
        seen["initial"] = workload.model.theta.detach().clone()
        return workload

    monkeypatch.setattr(runner, "_build_workload", build)
    original_init = measurements.UnifiedMeasurements.__init__
    original_abort = measurements.UnifiedMeasurements.abort_active_ranges
    original_flush = measurements.UnifiedMeasurements._flush_completed_prefix
    original_clock = measurements.perf_counter_ns

    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        """Install host events and observe the final synchronisation."""
        kwargs.update(event_factory=_Event, synchronizer=lambda: seen["events"].append("sync"),
                      elapsed_ms=lambda _start, _end: 1.0)
        original_init(self, *args, **kwargs)
        seen["recorder"] = self

    def bind(self: Any, capacity: int, *, energy_applicable: bool = False) -> None:
        """Bind setup-owned recorder capacity at the unavailable device boundary."""
        del energy_applicable
        seen["bound"] = capacity

    def abort(self: Any) -> None:
        """Check the failed section before the real abort clears it."""
        assert self._step_outcomes[1] == "failed"
        assert (1, "apply_update") in self._active_sections
        assert (1, "apply_update") not in self._section_outcomes
        original_abort(self)
        assert not self._active_steps and not self._active_sections
        seen["abort"].append(True)

    def flush(self: Any, *args: Any, **kwargs: Any) -> Any:
        """Observe materialisation while retaining the real recorder method."""
        seen["events"].append("materialise")
        return original_flush(self, *args, **kwargs)

    def clock() -> int:
        """Observe the real monotonic clock at recorder boundaries."""
        seen["events"].append("clock")
        return original_clock()

    monkeypatch.setattr(measurements.UnifiedMeasurements, "__init__", init)
    monkeypatch.setattr(measurements.UnifiedMeasurements, "bind_cat_capacity", bind)
    monkeypatch.setattr(measurements.UnifiedMeasurements, "abort_active_ranges", abort)
    monkeypatch.setattr(measurements.UnifiedMeasurements, "_flush_completed_prefix", flush)
    monkeypatch.setattr(measurements, "perf_counter_ns", clock)
    if publication_failure == "existing":
        outputs.write_atomic(root / "steps.jsonl", b'{"conflicting": true}\n')
    if publication_failure != "none":
        original_publication = measurements.UnifiedMeasurements.publish_ordinary_failure_rows
        def fail_publication(self: Any, *args: Any, **kwargs: Any) -> None:
            """Observe the real publication boundary and inject a failure where requested."""
            seen["publication_reached"] = True
            if publication_failure == "injected":
                raise publication_error
            original_publication(self, *args, **kwargs)
        monkeypatch.setattr(measurements.UnifiedMeasurements, "publish_ordinary_failure_rows",
                            fail_publication)

    with pytest.raises(RuntimeError) as caught:
        runner.run_worker(resolved_toml=root / "resolved.toml", result_dir=root,
                          evidence_mode="canonical", source_config=source)
    assert caught.value is primary
    assert seen["recorder"] is not None
    assert seen["capture"] == [0] and seen["abort"] == [True]
    expected = seen["initial"].clone()
    for batch in itertools.islice(seen["workload"].train_loader, 2):
        expected.sub_(0.01 * batch.gradient)
    torch.testing.assert_close(seen["workload"].model.theta, expected)
    materialise = seen["events"].index("materialise")
    assert seen["events"][materialise - 2:materialise] == ["sync", "clock"]
    status = outputs.load_ordinary_status(root)
    assert status.state == "failed" and status.completed_global_step == 0
    if publication_failure != "none":
        if publication_failure == "injected":
            assert seen.get("publication_reached") is True
            assert caught.value.__cause__ is publication_error or any(
                "partial publication" in note for note in getattr(caught.value, "__notes__", ()))
        if publication_failure == "existing":
            assert seen.get("publication_reached") is None
            assert (root / "steps.jsonl").read_bytes() == b'{"conflicting": true}\n'
    else:
        rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
        summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        assert [row["global_step"] for row in rows] == [0]
        assert rows[0]["realised_active_coordinate_count"] is None
        assert rows[0]["cat_warmup_step"] is True
        assert rows[0]["realised_candidate_coordinate_count"] is None
        assert rows[0]["realised_forced_coordinate_count"] is None
        assert summary["format_version"] == "cat_ordinary_summary_v1p8"
        assert summary["execution_checks"]["cat"]["completed_global_step"] == 0
    with pytest.raises(outputs.ExistingResultError):
        outputs.verify_ordinary_reusable_or_block(root, expected_digest=outputs.sha256_file(root / "resolved.toml"),
                                                  expected_execution_identity={"test": "host"},
                                                  required_artifacts=outputs.ordinary_required_artifacts())


def _transaction(root: Path, route: str, kind: str) -> tuple[_Transaction, dict[str, Any]]:
    """Run and publish a three-step host transaction with real snapshots."""
    root.mkdir()
    source = Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml")
    document = copy.deepcopy(resolve_extends(source, load_toml(source)))
    document["data"]["subset"] = {"train_examples": 1, "val_examples": 1,
                                  "selection": "first_after_seeded_shuffle"}
    document["data"]["batch_size"] = 1
    document["training"]["max_steps"] = 3
    config = validate_resolved_config(document, source_config=source)
    epoch_steps = vision_config_steps_per_epoch(config)
    horizon = vision_planned_steps(config, epoch_steps)
    schedule = _mnist_checkpoint_schedule_for_steps(config, epoch_steps)
    assert epoch_steps == 1 and horizon == 3
    assert schedule == {1: "epoch_1", 2: "epoch_2", 3: "epoch_3"}
    outputs.write_atomic(root / "resolved.toml", serialize_resolved_toml_utf8(document))
    digest = outputs.sha256_file(root / "resolved.toml")
    status = outputs.initial_ordinary_status()
    outputs.write_ordinary_status(root, status)
    identity = {"test": "host"}
    metadata = outputs.OrdinaryTerminalMetadata(status=status, seed=0, device="cuda", provenance={
        "format_version": "cat_provenance_v1", "source_config": source.as_posix(),
        "resolved_toml_sha256": digest, "execution_identity": identity})
    torch.random.default_generator.manual_seed(42)
    workload = _Transaction(kind)
    ticks = iter(range(1000))

    class HostEvent:
        """Record an ordered synthetic host tick for recorder intervals."""

        def record(self) -> None:
            """Save the next tick at the actual event boundary."""
            self.tick = next(ticks)

    recorder = UnifiedMeasurements(root, event_capacity=3, workload=workload, config=config,
                                   event_factory=HostEvent, synchronizer=lambda: None,
                                   elapsed_ms=lambda start, end: float(end.tick - start.tick))
    dense_activity = recorder._default_activity_row(None)
    original = recorder.record_calculated_step_flops
    staged: list[int] = []
    def record(**kwargs: Any) -> None:
        """Delegate dense recording with optional synthetic realised selector facts."""
        step = kwargs["step"]
        if kind.startswith("temporal_capture_") and step == 1:
            class DeviceOperand:
                """Represent forbidden temporal device storage without accessing CUDA."""
                is_cuda = True
            physical = kind.removeprefix("temporal_capture_")
            kwargs["flop_facts"] = {"temporal_query_flops": [DeviceOperand()]}
            if physical != "missing":
                kwargs["flop_facts"]["physical_norm_flops"] = int(physical)
        if kind.startswith("invalid_physical_") and step == 1:
            kwargs["flop_facts"] = {"physical_norm_flops": int(kind.removeprefix("invalid_physical_"))}
        if kind.startswith("invalid_subclass_") and step == 1:
            class Count(int):
                """Represent a checked host integer subclass."""
                def __int__(self) -> int:
                    raise AssertionError("integer conversion override")
            kwargs["flop_facts"] = {"physical_norm_flops": Count(int(kind.removeprefix("invalid_subclass_")))}
        if kind == "lowrank_physical" and step == 1:
            recorder._lre_observe_errors_by_step = {1: "observe failure"}
            kwargs["flop_facts"] = {"physical_norm_flops": 7}
        if kind.startswith("lowrank_combined_") and step == 1:
            _, _, error_kind, count_kind, raw = kind.split("_", 4)
            class Count(int):
                """Represent a host count without invoking subclass conversion."""
                def __int__(self) -> int:
                    raise AssertionError("integer conversion override")
            value = int(raw)
            kwargs["flop_facts"] = {"physical_norm_flops": Count(value) if count_kind == "subclass" else value}
            if error_kind == "observe":
                recorder._lre_observe_errors_by_step = {1: "observe failure"}
            else:
                recorder._lre_query_errors_by_step = {1: "query failure"}
        if route == "deferred":
            activity = dict(recorder._default_activity_row(kwargs["runtime"]))
            activity.update(realised_active_coordinate_count=2, realised_dormant_coordinate_count=0,
                            realised_forced_coordinate_count=0)
            if kind.startswith("lowrank_combined_query_") and step == 1:
                activity.update(realised_active_coordinate_count=1, realised_dormant_coordinate_count=1)
            recorder._step_activity[step] = activity
            kwargs["selection"] = SimpleNamespace(diagnostics=SimpleNamespace())
        before = len(workload.calls)
        original(**kwargs)
        if route == "deferred":
            assert len(workload.calls) == before
        staged.append(step)
    recorder.record_calculated_step_flops = record
    writer = scientific_snapshot_writer(config=config, model=workload.model, planned_optimizer_steps=horizon,
                                        name_prefix=config.use_case.protocol_id,
                                        evaluation_role_prefix=f"{config.use_case.protocol_id}_checkpoint")
    def evaluate_after_training_range(*, result_dir: Path, **kwargs: Any) -> dict[str, Any]:
        """Use the real saved snapshot index for checkpoint metric identities."""
        rows = json.loads((result_dir / "snapshots/index.json").read_text(encoding="utf-8"))["snapshots"]
        return {"_checkpoint_metric_rows": [{"completed_global_step": row["completed_global_step"],
            "checkpoint_id": row["checkpoint_id"], "path": row["path"], "sha256": row["sha256"],
            "cumulative_training_wall_time_seconds_at_checkpoint": row["cumulative_training_wall_time_seconds_at_checkpoint"],
            "checkpoint_validation_accuracy": 0.5, "checkpoint_validation_cross_entropy": 0.25} for row in rows]}
    workload.evaluate_after_training_range = evaluate_after_training_range
    batches = [(torch.tensor([[1.0]]), torch.tensor([[0.2]])) for _ in range(3)]
    training.run_training(workload=workload, batches=batches, recorder=recorder, terminal_metadata=metadata,
                          planned_steps=3, snapshot_after_steps=schedule, snapshot_writer=writer)
    expected_calls = [0, 2] if kind.startswith("temporal_capture_") else [0, 1, 2]
    assert staged == [0, 1, 2] and [step for step, _ in workload.calls] == expected_calls
    if route == "deferred":
        assert all(call.diagnostics.active_count_device == (
            1 if kind.startswith("lowrank_combined_query_") and step == 1 else 2)
            for step, call in workload.calls)
    required = runner._ordinary_required_artifacts_for_config(config)
    return workload, {"digest": digest, "identity": identity, "required": required, "dense_activity": dense_activity,
                      "document": document, "config": config, "schedule": schedule,
                      "rng": torch.random.get_rng_state().clone()}


@pytest.mark.parametrize("error_kind", ["observe", "query"])
@pytest.mark.parametrize("count_kind", ["int", "subclass"])
@pytest.mark.parametrize("physical", [-1, 2**63])
def test_lowrank_invalid_physical_publication_and_reuse(
        tmp_path: Path, error_kind: str, count_kind: str, physical: int) -> None:
    """Publish both errors while preserving the successful training prefix."""
    root = tmp_path / "result"
    _, facts = _transaction(root, "deferred", f"lowrank_combined_{error_kind}_{count_kind}_{physical}")
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    errors = summary["checks"]["flops"]["errors"]
    assert {item["code"]: item for item in errors if item["global_step"] == 1} == {
        "invalid_provider_flop_count": {"code": "invalid_provider_flop_count", "global_step": 1,
            "field": "physical_norm_flops", "expected": "nonnegative int64", "observed": physical,
            "message": "physical_norm_flops exceeds checked int64 range"},
        "missing_lowrank_flop_facts": {"code": "missing_lowrank_flop_facts", "global_step": 1,
            "field": "step_flops", "expected": "complete FLOP facts", "observed": None,
            "message": f"{error_kind} failure"},
    }
    assert [row["global_step"] for row in rows] == [0, 1, 2]
    assert rows[1]["physical_norm_flops"] is None and rows[1]["step_flops"] is None
    assert rows[2]["step_flops"] == 3 and summary["flops"]["training_flops"] is None
    assert all(row["cumulative_training_flops_at_checkpoint"] is None for row in metrics
               if row["row_type"] == "checkpoint" and row["completed_global_step"] >= 2)
    assert summary["checks"]["quality"]["state"] == "ok"
    assert outputs.load_ordinary_status(root).state == "completed"
    reuse = {"expected_digest": facts["digest"], "expected_execution_identity": facts["identity"],
             "required_artifacts": facts["required"]}
    assert outputs.verify_ordinary_reusable_or_block(root, **reuse) == root
    _check_reuse_error_tampering(root, reuse, "missing_lowrank_flop_facts", remove_error=False)
    _check_reuse_error_tampering(root, reuse, "invalid_provider_flop_count", remove_error=False)


def _check_reuse_error_tampering(root: Path, reuse: dict[str, Any], code: str, *, remove_error: bool) -> None:
    """Reject independently checkable corruptions of a published error."""
    summary_path = root / "summary.json"
    original = summary_path.read_bytes()
    summary = json.loads(original)
    try:
        damages = ["missing_observed", "missing_message", "code", "step", "field", "expected", "observed", "message"]
        if remove_error:
            damages.append("remove")
        for damage in damages:
            changed = copy.deepcopy(summary)
            errors = changed["checks"]["flops"]["errors"]
            item = next(item for item in errors if item["code"] == code and item["global_step"] == 1)
            if damage == "remove":
                errors.remove(item)
            elif damage == "missing_observed":
                del item["observed"]
            elif damage == "missing_message":
                del item["message"]
            elif damage == "code":
                item["code"] = "invented_error"
            elif damage == "step":
                item["global_step"] = 99
            elif damage == "field":
                item["field"] = "wrong"
            elif damage == "expected":
                item["expected"] = "wrong"
            elif damage == "observed":
                item["observed"] = True
            else:
                item["message"] = ""
            outputs.write_json_atomic(summary_path, changed)
            with pytest.raises(outputs.ExistingResultError, match="FLOP"):
                outputs.verify_ordinary_reusable_or_block(root, **reuse)
            summary_path.write_bytes(original)
            assert outputs.verify_ordinary_reusable_or_block(root, **reuse) == root
    finally:
        summary_path.write_bytes(original)
    steps_path = root / "steps.jsonl"
    original_steps = steps_path.read_bytes()
    try:
        rows = [json.loads(line) for line in original_steps.splitlines()]
        rows[1]["step_flops"] = 1
        outputs.write_atomic(steps_path, ("\n".join(json.dumps(row) for row in rows) + "\n").encode())
        with pytest.raises(outputs.ExistingResultError, match="FLOP"):
            outputs.verify_ordinary_reusable_or_block(root, **reuse)
    finally:
        steps_path.write_bytes(original_steps)
    assert outputs.verify_ordinary_reusable_or_block(root, **reuse) == root


@pytest.mark.parametrize("route", ["immediate", "deferred"])
@pytest.mark.parametrize("physical", [-1, 2**63])
def test_invalid_integer_subclass_publication_and_reuse(tmp_path: Path, route: str, physical: int) -> None:
    """Publish the exact invalid integer and reject forged reuse evidence."""
    root = tmp_path / "result"
    _, facts = _transaction(root, route, f"invalid_subclass_{physical}")
    summary_path = root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    errors = summary["checks"]["flops"]["errors"]
    error = next(item for item in errors if item["code"] == "invalid_provider_flop_count")
    assert type(error["observed"]) is int and error["observed"] == physical
    reuse = {"expected_digest": facts["digest"], "expected_execution_identity": facts["identity"],
             "required_artifacts": facts["required"]}
    assert outputs.verify_ordinary_reusable_or_block(root, **reuse) == root
    original = summary_path.read_bytes()
    try:
        for observed in (0, True, 1.5, "bad", None):
            damaged = copy.deepcopy(summary)
            target = next(item for item in damaged["checks"]["flops"]["errors"]
                          if item["code"] == "invalid_provider_flop_count")
            target["observed"] = observed
            outputs.write_json_atomic(summary_path, damaged)
            with pytest.raises(outputs.ExistingResultError, match="FLOP"):
                outputs.verify_ordinary_reusable_or_block(root, **reuse)
    finally:
        summary_path.write_bytes(original)
    _check_reuse_error_tampering(root, reuse, "invalid_provider_flop_count", remove_error=True)


def test_unresolved_lowrank_physical_publication_and_reuse(tmp_path: Path) -> None:
    """Publish a LowRank error without discarding independent physical work."""
    root = tmp_path / "result"
    _, facts = _transaction(root, "deferred", "lowrank_physical")
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[1]["physical_norm_flops"] == 7
    assert any(error["code"] == "missing_lowrank_flop_facts" and error["global_step"] == 1
               for error in summary["checks"]["flops"]["errors"])
    reuse = {"expected_digest": facts["digest"], "expected_execution_identity": facts["identity"],
             "required_artifacts": facts["required"]}
    assert outputs.verify_ordinary_reusable_or_block(root, **reuse) == root
    summary_path = root / "summary.json"
    original = summary_path.read_bytes()
    try:
        damaged = copy.deepcopy(summary)
        damaged["checks"]["flops"]["errors"] = [item for item in damaged["checks"]["flops"]["errors"]
                                                   if item["code"] != "missing_lowrank_flop_facts"]
        outputs.write_json_atomic(summary_path, damaged)
        with pytest.raises(outputs.ExistingResultError, match="FLOP"):
            outputs.verify_ordinary_reusable_or_block(root, **reuse)
    finally:
        summary_path.write_bytes(original)
    _check_reuse_error_tampering(root, reuse, "missing_lowrank_flop_facts", remove_error=True)


@pytest.mark.parametrize("route", ["immediate", "deferred"])
@pytest.mark.parametrize("physical", [-1, 2**63])
def test_invalid_physical_fact_publication_and_reuse(tmp_path: Path, route: str, physical: int) -> None:
    """Retain a confirmed invalid-provider row through publication and reuse."""
    root = tmp_path / "result"
    workload, facts = _transaction(root, route, f"invalid_physical_{physical}")
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    errors = [e for e in summary["checks"]["flops"]["errors"]
              if e["code"] == "invalid_provider_flop_count" and e["global_step"] == 1]
    assert len(errors) == 1 and errors[0]["field"] == "physical_norm_flops"
    assert errors[0]["observed"] == physical
    assert [step for step, _ in workload.calls] == [0, 1, 2]
    assert rows[1]["step_flops"] is None and rows[1]["physical_norm_flops"] is None
    assert rows[2]["step_flops"] == 3
    assert summary["flops"]["training_flops"] is None
    assert outputs.load_ordinary_status(root).state == "completed"
    assert outputs.verify_ordinary_reusable_or_block(root, expected_digest=facts["digest"],
        expected_execution_identity=facts["identity"], required_artifacts=facts["required"]) == root


@pytest.mark.parametrize("route", ["immediate", "deferred"])
@pytest.mark.parametrize("physical", ["0", "7", "missing"])
def test_temporal_capture_error_physical_publication_and_reuse(tmp_path: Path, route: str, physical: str) -> None:
    """Publish and reuse a completed step with a capture error and physical facts."""
    root = tmp_path / "result"
    _, facts = _transaction(root, route, f"temporal_capture_{physical}")
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    expected = None if physical == "missing" else int(physical)
    assert outputs.load_ordinary_status(root).state == "completed"
    assert rows[1]["step_flops"] is None and rows[1]["physical_norm_flops"] == expected
    assert summary["flops"]["training_flops"] is None
    assert summary["flops"]["physical_norm_flops"] == expected
    assert any(error["code"] == "missing_temporal_flop_facts" and error["global_step"] == 1
               for error in summary["checks"]["flops"]["errors"])
    reuse = {"expected_digest": facts["digest"], "expected_execution_identity": facts["identity"],
             "required_artifacts": facts["required"]}
    assert outputs.verify_ordinary_reusable_or_block(root, **reuse) == root
    summary_path = root / "summary.json"
    original = summary_path.read_bytes()
    try:
        damaged = copy.deepcopy(summary)
        damaged["checks"]["flops"]["errors"] = [error for error in damaged["checks"]["flops"]["errors"]
                                                  if error["code"] != "missing_temporal_flop_facts"]
        outputs.write_json_atomic(summary_path, damaged)
        with pytest.raises(outputs.ExistingResultError, match="FLOP"):
            outputs.verify_ordinary_reusable_or_block(root, **reuse)
        if expected is not None:
            damaged = copy.deepcopy(summary)
            damaged["flops"]["physical_norm_flops"] = expected + 1
            outputs.write_json_atomic(summary_path, damaged)
            with pytest.raises(outputs.ExistingResultError, match="FLOP"):
                outputs.verify_ordinary_reusable_or_block(root, **reuse)
    finally:
        summary_path.write_bytes(original)


def _same(left: Any, right: Any) -> bool:
    """Compare nested CPU optimiser and model states exactly."""
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)):
        return type(left) is type(right) and len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return left == right


@pytest.mark.parametrize("route", ["immediate", "deferred"])
def test_physical_missing_real_transaction_publication(tmp_path: Path, route: str) -> None:
    """Keep logical checkpoint prefixes and validate physical errors on reuse."""
    root = tmp_path / "result"
    _, facts = _transaction(root, route, "physical_missing")
    assert outputs.load_ordinary_status(root).state == "completed"
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    steps = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["step_flops"] for row in steps] == [3, 3, 3]
    assert summary["flops"]["training_flops"] == 9
    assert summary["flops"]["physical_norm_flops"] is None
    assert [row["cumulative_training_flops_at_checkpoint"] for row in metrics
            if row["row_type"] == "checkpoint"] == [3, 6, 9]
    errors = summary["checks"]["flops"]["errors"]
    target = next(item for item in errors if item["code"] == "missing_physical_norm_flops")
    assert target == {"code": "missing_physical_norm_flops", "global_step": 1,
                      "field": "physical_norm_flops", "expected": "complete physical norm FLOPs",
                      "observed": None, "message": "physical norm FLOP facts are unavailable"}
    reuse = {"expected_digest": facts["digest"], "expected_execution_identity": facts["identity"],
             "required_artifacts": facts["required"]}
    assert outputs.verify_ordinary_reusable_or_block(root, **reuse) == root
    summary_path = root / "summary.json"
    original = summary_path.read_bytes()
    try:
        for damage in ("missing", "duplicate", "code", "step", "field", "expected", "observed", "message"):
            damaged = copy.deepcopy(summary)
            saved = damaged["checks"]["flops"]["errors"]
            item = next(error for error in saved if error == target)
            if damage == "missing": saved.remove(item)
            elif damage == "duplicate": saved.append(dict(item))
            elif damage == "code": item["code"] = "invalid_flop_count"
            elif damage == "step": item["global_step"] = 0
            elif damage == "field": item["field"] = "wrong"
            elif damage == "expected": item["expected"] = "wrong"
            elif damage == "observed": item["observed"] = 0
            else: item["message"] = "wrong"
            outputs.write_json_atomic(summary_path, damaged)
            with pytest.raises(outputs.ExistingResultError, match="FLOP"):
                outputs.verify_ordinary_reusable_or_block(root, **reuse)
    finally:
        summary_path.write_bytes(original)
    assert outputs.verify_ordinary_reusable_or_block(root, **reuse) == root
    steps_path = root / "steps.jsonl"
    original_steps = steps_path.read_bytes()
    try:
        contradictory = copy.deepcopy(steps)
        contradictory[1]["physical_norm_flops"] = 0
        outputs.write_atomic(steps_path, ("\n".join(json.dumps(row) for row in contradictory) + "\n").encode())
        with pytest.raises(outputs.ExistingResultError, match="FLOP"):
            outputs.verify_ordinary_reusable_or_block(root, **reuse)
    finally:
        steps_path.write_bytes(original_steps)


@pytest.mark.parametrize("kind", ["physical_overflow_missing", "physical_overflow_provider"])
def test_physical_overflow_and_provider_errors_are_independent(tmp_path: Path, kind: str) -> None:
    """A physical aggregate overflow cannot conceal a later independent error."""
    root = tmp_path / "result"
    _, facts = _transaction(root, "immediate", kind)
    assert outputs.load_ordinary_status(root).state == "completed"
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    steps = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    errors = summary["checks"]["flops"]["errors"]
    assert any(error["code"] == "invalid_flop_count" and error["global_step"] == 1
               and error["field"] == "physical_norm_flops" and error["observed"] == 2**63 for error in errors)
    expected = "missing_physical_norm_flops" if kind == "physical_overflow_missing" else "invalid_provider_flop_count"
    target = next(error for error in errors if error["code"] == expected)
    assert target["global_step"] == 2 and target["field"] == "physical_norm_flops"
    if kind == "physical_overflow_provider": assert target["observed"] == -1
    reuse = {"expected_digest": facts["digest"], "expected_execution_identity": facts["identity"],
             "required_artifacts": facts["required"]}
    assert outputs.verify_ordinary_reusable_or_block(root, **reuse) == root
    damaged = copy.deepcopy(summary)
    damaged["checks"]["flops"]["errors"].remove(target)
    assert outputs._ordinary_flop_evidence_errors(damaged, steps, metrics)


@pytest.mark.parametrize("route", ["immediate", "deferred"])
@pytest.mark.parametrize("kind", ["partial", "negative", "overflow"])
@pytest.mark.parametrize("memory", ["unavailable", "available"])
def test_partial_flops_real_transaction_publication(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, kind: str, memory: str) -> None:
    """Preserve the optimiser transaction and reuse when middle-step accounting fails."""
    memory_calls: list[str] = []
    if memory == "available":
        def allocated() -> int:
            """Return the test-owned allocated peak."""
            memory_calls.append("allocated")
            return 101

        def reserved() -> int:
            """Return the test-owned reserved peak."""
            memory_calls.append("reserved")
            return 202

        monkeypatch.setattr(torch.cuda, "max_memory_allocated", allocated)
        monkeypatch.setattr(torch.cuda, "max_memory_reserved", reserved)
    control, control_facts = _transaction(tmp_path / "control", route, "complete")
    root = tmp_path / "result"
    actual, facts = _transaction(root, route, kind)
    assert _same(control.observations, actual.observations) and torch.equal(control_facts["rng"], facts["rng"])
    assert actual.optimiser.state and actual.model.weight.item() != 0.5
    for step in (1, 2, 3):
        control_index = json.loads((tmp_path / "control/snapshots/index.json").read_text(encoding="utf-8"))
        actual_index = json.loads((root / "snapshots/index.json").read_text(encoding="utf-8"))
        control_row = next(row for row in control_index["snapshots"] if row["step"] == step)
        actual_row = next(row for row in actual_index["snapshots"] if row["step"] == step)
        control_state = torch.load(tmp_path / "control" / control_row["path"], map_location="cpu", weights_only=False)
        actual_state = torch.load(root / actual_row["path"], map_location="cpu", weights_only=False)
        assert _same(control_state["model_state"], actual_state["model_state"])
    assert outputs.load_ordinary_status(root).state == "completed"
    assert outputs.load_ordinary_status(root).completed_global_step == 2
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    steps = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["global_step"] for row in steps] == [0, 1, 2]
    assert steps[1]["step_flops"] is None and summary["flops"]["training_flops"] is None
    assert summary["checks"]["quality"]["state"] == "ok" and summary["checks"]["flops"]["state"] == "error"
    for name in ("wall_time", "gpu_time"):
        assert summary["checks"][name]["state"] == "ok"
    if memory == "available":
        assert memory_calls == ["allocated", "reserved", "allocated", "reserved"]
        assert summary["peak_cuda_allocated_bytes"] == 101
        assert summary["peak_cuda_reserved_bytes"] == 202
        assert summary["checks"]["memory"] == {"state": "ok", "errors": []}
    else:
        assert summary["peak_cuda_allocated_bytes"] in (None, 0)
        assert summary["peak_cuda_reserved_bytes"] in (None, 0)
        if summary["peak_cuda_allocated_bytes"] is None:
            assert summary["checks"]["memory"]["state"] == "error"
        else:
            assert summary["checks"]["memory"] == {"state": "ok", "errors": []}
    assert summary["checks"]["resources"] == {"state": "not_applicable", "errors": []}
    errors = summary["checks"]["flops"]["errors"]
    expected = {"code": "missing_flop_component", "global_step": 1, "field": "backward",
                "expected": "complete FLOP component", "observed": None, "message": "exact_values: missing facts"}
    if kind != "partial":
        expected = {"code": "invalid_provider_flop_count", "global_step": 1, "field": "example_flops",
                    "expected": "nonnegative int64", "observed": -1 if kind == "negative" else 2**63,
                    "message": "example_flops exceeds checked int64 range"}
    assert errors == [expected]
    if kind == "partial":
        assert steps[1]["section_flops"]["apply_update"] == 7 and steps[1]["physical_norm_flops"] == 0
    checkpoint_rows = [row for row in metrics if row["row_type"] == "checkpoint"]
    assert len(checkpoint_rows) == 3
    snapshot_rows = checkpoint_rows
    assert [row["checkpoint_id"] for row in snapshot_rows] == ["epoch_1", "epoch_2", "epoch_3"]
    assert [row["completed_global_step"] for row in snapshot_rows] == [1, 2, 3]
    assert [row["checkpoint_id"] for row in snapshot_rows] == [row["checkpoint_id"] for row in actual_index["snapshots"]]
    checkpoints = {row["checkpoint_id"]: row for row in snapshot_rows}
    assert checkpoints["epoch_1"]["cumulative_training_flops_at_checkpoint"] == 3
    assert checkpoints["epoch_2"]["cumulative_training_flops_at_checkpoint"] is None
    assert checkpoints["epoch_3"]["cumulative_training_flops_at_checkpoint"] is None
    for check_root, check_facts in ((tmp_path / "control", control_facts), (root, facts)):
        runner._validate_vision_snapshot_index(check_root, config=check_facts["config"],
                                               resolved_digest=check_facts["digest"])
        before_check = {name: (check_root / name).read_bytes() for name in outputs._actual_relative_files(check_root)}
        assert outputs.verify_ordinary_reusable_or_block(check_root, expected_digest=check_facts["digest"],
                    expected_execution_identity=check_facts["identity"], required_artifacts=check_facts["required"]) == check_root
        assert before_check == {name: (check_root / name).read_bytes() for name in before_check}
    kwargs = {"expected_digest": facts["digest"], "expected_execution_identity": facts["identity"],
              "required_artifacts": facts["required"]}
    before = {name: (root / name).read_bytes() for name in outputs._actual_relative_files(root)}
    assert outputs.verify_ordinary_reusable_or_block(root, **kwargs) == root
    assert before == {name: (root / name).read_bytes() for name in before}
    for damage in ("code", "observed"):
        clone = tmp_path / ("damaged_" + damage)
        clone.mkdir()
        for name, data in before.items():
            path = clone / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        changed = copy.deepcopy(summary)
        changed["checks"]["flops"]["errors"][0][damage] = "invented" if damage == "code" else {"bad": 1}
        outputs.write_json_atomic(clone / "summary.json", changed)
        with pytest.raises(outputs.ExistingResultError, match="FLOP"):
            outputs.verify_ordinary_reusable_or_block(clone, **kwargs)


def test_partial_fixture_snapshot_schedule_contract(tmp_path: Path) -> None:
    """Require the actual transaction to follow its resolved epoch contract."""
    root = tmp_path / "schedule"
    _, facts = _transaction(root, "immediate", "complete")
    assert facts["document"]["data"].get("subset") == {
        "train_examples": 1, "val_examples": 1, "selection": "first_after_seeded_shuffle"}
    assert facts["document"]["data"]["batch_size"] == 1
    assert vision_config_steps_per_epoch(facts["config"]) == 1
    assert vision_planned_steps(facts["config"], 1) == 3
    assert facts["schedule"] == {1: "epoch_1", 2: "epoch_2", 3: "epoch_3"}
    assert "snapshots/" in facts["required"] and "snapshots/index.json" in facts["required"]
    runner._validate_vision_snapshot_index(root, config=facts["config"], resolved_digest=facts["digest"])
    assert outputs.verify_ordinary_reusable_or_block(root, expected_digest=facts["digest"],
            expected_execution_identity=facts["identity"], required_artifacts=facts["required"]) == root


def test_deferred_activity_preserves_dense_contract(tmp_path: Path) -> None:
    """Keep every dense activity fact through the real deferred recorder route."""
    root = tmp_path / "activity"
    workload, facts = _transaction(root, "deferred", "complete")
    assert outputs.load_ordinary_status(root).state == "completed"
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["global_step"] for row in rows] == [0, 1, 2]
    for row in rows:
        assert {key: row[key] for key in facts["dense_activity"]} == facts["dense_activity"]
    assert all(call.diagnostics.active_count_device == 2 for _, call in workload.calls)


def test_host_event_clock_reconciles_actual_training(tmp_path: Path) -> None:
    """Check adjacent synthetic event intervals against each real training step."""
    root = tmp_path / "clock"
    _transaction(root, "immediate", "complete")
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert [row["global_step"] for row in rows] == [0, 1, 2]
    for row in rows:
        assert row["step_gpu_ms"] > 0
        assert len(row["section_gpu_ms"]) == 10
        assert all(value > 0 for value in row["section_gpu_ms"].values())
        assert sum(row["section_gpu_ms"].values()) == pytest.approx(row["step_gpu_ms"])
        assert row["section_sum_reconciles"] is True
    assert summary["checks"]["gpu_time"]["state"] == "ok"


def test_partial_flops_unexpected_provider_error_is_execution_failure(tmp_path: Path) -> None:
    """An unexpected provider error remains a training failure."""
    with pytest.raises(RuntimeError, match="^unexpected provider sentinel$"):
        _transaction(tmp_path / "failed", "immediate", "unexpected")
    assert outputs.load_ordinary_status(tmp_path / "failed").state != "completed"
