"""Public LRE observations retain scientific facts without recorder-owned resets."""

from __future__ import annotations

import inspect
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cat.estimators.base import _build_estimator_for_cat as build_estimator
from cat.options import (CATOptions, ConstantSchedule, DistributionOptions, EstimatorOptions,
                         LowRankOptions, OptimizerOptions, PSDOptions, SelectorOptions)
from cat.recording import AVAILABLE, PENDING, CANONICAL_SECTION_IDS, StepRecorder
from cat.state import _replay_exact_updates as replay_exact_updates
from cat.step import CATStep, build_cat_step
from experiments.measurements import UnifiedMeasurements
from experiments.workloads.mnist import MNISTLinear
from tests.cat.test_recording import _layout

def _test_attribute_bridge(self: CATStep, name: str) -> object:
    if name == "estimator":
        return self._estimator
    if name == "selector":
        return self._selector
    raise AttributeError(name)


CATStep.__getattr__ = _test_attribute_bridge

pytestmark = pytest.mark.cuda

FIT_FIELDS = ("mu", "D", "U_storage", "factor_width", "observation_count_device")
FACT_FIELDS = ("observe_i64", "observe_f64", "query_i64", "query_f64",
               "observe_operation_facts", "observe_flops", "rank_projection_block_fidelity")
HISTORY_FIELDS = ("history_count", "history_pending_index", "history_epoch",
                  "history_sequence_base", "history_sequence", "history_negative_rows")


def _public_step(*, full: bool = False, mnist: bool = False,
                 recorder: StepRecorder | None = None, steps: int = 32) -> CATStep:
    """Build a real differentiable CUDA owner without a history-capacity override."""
    class Linear(torch.nn.Linear):
        """Accept the public counted metadata on the ordinary dense forward."""
        def forward(self, inputs: torch.Tensor, **kwargs: object) -> torch.Tensor:
            return super().forward(inputs)

    class Images(MNISTLinear):
        """Use the actual MNIST classifier with the public forward signature."""
        def forward(self, inputs: torch.Tensor, **kwargs: object) -> torch.Tensor:
            return super().forward(inputs)

    torch.manual_seed(19)
    model = (Images() if mnist else Linear(8, 1, bias=False)).cuda()
    parameters = tuple(model.parameters())
    dimension = sum(parameter.numel() for parameter in parameters)
    optimizer = OptimizerOptions(rule="sgd", learning_rate=.001, weight_decay=0.,
        weight_decay_mode="none", weight_decay_scope="none", grad_clip_norm=0.,
        grad_clip_scope="none", momentum=None, beta1=None, beta2=None, eps=None,
        lr_schedule=ConstantSchedule())

    def loss(prediction: torch.Tensor, batch: torch.Tensor, **kwargs: object) -> torch.Tensor:
        """Produce a real scalar objective for the supplied minibatch."""
        return prediction.square().mean()

    def exact(batch: torch.Tensor, prediction: torch.Tensor, loss_value: torch.Tensor,
              *, active_indices: torch.Tensor, exact_out: torch.Tensor, **kwargs: object) -> None:
        """Acquire the dense diagnostic gradient without reading a device count."""
        gradients = torch.autograd.grad(loss_value, parameters)
        values = torch.cat(tuple(gradient.reshape(-1) for gradient in gradients))
        exact_out.copy_(values.index_select(0, active_indices.clamp_min(0)))

    return build_cat_step(model,
        options=CATOptions(seed=7, closure="None", compute_level="dense",
            active_count=dimension if full else (785 if mnist else 4),
            warmup_steps=0 if full else 2, planned_steps=steps, optimizer=optimizer),
        selector=SelectorOptions(name="random_sparse_architectural" if mnist else "random",
                                 unit="linear_row" if mnist else "flat_parameter"),
        estimator=EstimatorOptions(name="lowrank_diagonal",
            lowrank=LowRankOptions(r_max=16 if mnist else 1), psd=PSDOptions()),
        distribution=DistributionOptions(), loss_fn=loss, exact_values_fn=exact, recorder=recorder)


def _batch(ordinal: int, *, mnist: bool = False) -> torch.Tensor:
    """Return deterministic real inputs outside the CAT transaction."""
    size = 1568 if mnist else 16
    values = torch.arange(size, device="cuda", dtype=torch.float32)
    return ((values + ordinal).remainder(17) / 17).reshape((2, 1, 28, 28) if mnist else (2, 8))


def _storage(step: CATStep) -> tuple[tuple[int, int], ...]:
    """Read setup-owned history identity and byte size outside execution."""
    return tuple((getattr(step._estimator, name).data_ptr(),
                  getattr(step._estimator, name).numel() * getattr(step._estimator, name).element_size())
                 for name in HISTORY_FIELDS)


def test_server_observer_can_borrow_only_live_observation_workspace() -> None:
    """A barrier-only observer shares scratch while retaining independent fit state."""
    options = EstimatorOptions(
        name="lowrank_diagonal",
        lowrank=LowRankOptions(r_max=1),
        psd=PSDOptions(),
    )
    owner = build_estimator(
        options,
        distribution=DistributionOptions(),
        dimension=8,
        device=torch.device("cuda:0"),
        seed=7,
        expected_warmup_observations=2,
        warmup_steps_configured=2,
    )
    observer = build_estimator(
        options,
        distribution=DistributionOptions(),
        dimension=8,
        device=torch.device("cuda:0"),
        seed=11,
        expected_warmup_observations=2,
        warmup_steps_configured=2,
    )
    observer._borrow_observation_workspace_from(owner)
    assert observer.observation_workspace.data_ptr() == owner.observation_workspace.data_ptr()
    assert observer.signed_core_workspace.data_ptr() == owner.signed_core_workspace.data_ptr()
    assert observer.mu.data_ptr() != owner.mu.data_ptr()
    assert observer.D.data_ptr() != owner.D.data_ptr()
    assert observer.U_storage.data_ptr() != owner.U_storage.data_ptr()
    assert observer.query_workspace.data_ptr() != owner.query_workspace.data_ptr()


@pytest.mark.parametrize("full", (True, False))
def test_default_public_lre_runs_without_recorder(full: bool) -> None:
    """Default one-row history supports 32 public full or warmup/partial observations."""
    step = _public_step(full=full)
    assert step._estimator.observation_history_capacity == 1
    before = _storage(step)
    for ordinal in range(32):
        assert step.step(_batch(ordinal), global_step=ordinal).record_slot == -1
    torch.cuda.synchronize()
    report = step.report()
    assert report["estimator_error"] is None
    assert report["runtime_error"] is None
    assert report["completed_global_step"] == 31
    assert report["first_failed_step"] == -1
    assert report["estimator"]["observation_count"] == 32
    assert step._estimator.history_count.item() == 0
    assert step._estimator.history_pending_index.item() == -1
    assert step._estimator.history_sequence_base.item() == 32
    assert step._estimator.history_epoch.item() == 32
    assert _storage(step) == before


@pytest.mark.parametrize("full", (True, False))
def test_lre_recording_does_not_change_trajectory(full: bool) -> None:
    """Real MNIST gradients and fits agree across absent, disabled and supplied recording."""
    layout = _layout(2)
    owners = tuple(_public_step(full=full, mnist=True, steps=6, recorder=recorder)
                   for recorder in (None, StepRecorder(None), StepRecorder(layout)))
    pointers = tuple(_storage(owner) for owner in owners)
    for ordinal in range(6):
        batch = _batch(ordinal, mnist=True)
        outputs = tuple(owner.step(batch, global_step=ordinal) for owner in owners)
        assert tuple(output.record_slot for output in outputs) == (-1, -1, ordinal % 2)
        if ordinal % 2 == 1:
            torch.cuda.synchronize()
            assert layout.release_state.tolist() == [PENDING, PENDING]
            assert layout.global_step_rows.tolist() == [ordinal - 1, ordinal]
            assert torch.isfinite(layout.scalar_fields[0].values).all()
            for owner in owners[1:]:
                for (_, actual), (_, expected) in zip(owner._geometry.parameters, owners[0]._geometry.parameters):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                for name in (*FIT_FIELDS, *FACT_FIELDS, *HISTORY_FIELDS):
                    torch.testing.assert_close(getattr(owner.estimator, name),
                        getattr(owners[0].estimator, name), rtol=0, atol=0, equal_nan=True)
                assert owner.report()["completed_global_step"] == ordinal
                assert owner.report()["estimator_error"] is None
            layout.release_state.fill_(AVAILABLE)
    assert tuple(_storage(owner) for owner in owners) == pointers
    assert all(owner.estimator.observation_history_capacity == 1 for owner in owners)


@pytest.mark.parametrize("binding", ("absent", "disabled", "ordinary", "exact"))
def test_optional_exact_capture_binding(binding: str) -> None:
    """CAT setup admits capture only for a real supplied exact sink."""
    layout = None
    recorder = None
    if binding == "disabled":
        recorder = StepRecorder(None)
    elif binding in ("ordinary", "exact"):
        layout = _layout(2, federated=binding == "exact")
        if binding == "exact":
            layout = replace(layout,
                ordinal_indices=torch.arange(8, device="cuda", dtype=torch.int64),
                    exact_values=torch.zeros((2, 8), device="cuda"),
                    exact_indices=torch.zeros((2, 8), device="cuda", dtype=torch.uint32),
                    exact_full_indices=torch.arange(8, device="cuda", dtype=torch.int64).to(torch.uint32),
                    exact_full_rows=torch.zeros(2, device="cuda", dtype=torch.uint8),
                    exact_counts=torch.zeros(2, device="cuda", dtype=torch.int64),
                    exact_local_steps=torch.zeros(2, dtype=torch.int64))
        recorder = StepRecorder(layout)
    step = _public_step(full=True, recorder=recorder)
    storage = step._exact_indices_u32
    assert step._exact_indices_u32 is storage
    if binding == "exact":
        assert callable(step._capture_exact)
        assert storage is not None
    else:
        assert step._capture_exact is None
        assert storage is None
    step.step(_batch(0), global_step=0)
    torch.cuda.synchronize()
    assert step.report()["completed_global_step"] == 0
    assert step._exact_indices_u32 is storage
    if binding == "exact":
        assert layout.exact_counts[0].item() == 8
        assert layout.exact_local_steps[0].item() == 0
        torch.testing.assert_close(layout.exact_indices[0].to(torch.int64),
                                   step._geometry.active_indices, rtol=0, atol=0)
        torch.testing.assert_close(layout.exact_values[0], step._geometry.exact_values, rtol=0, atol=0)


@pytest.mark.parametrize("failure", ("runtime", "estimator", "exact", "history_pending"))
def test_lre_history_failure_preserves_committed_state(failure: str) -> None:
    """Fail-fast retirement leaves the failed observation and prior committed fit intact."""
    step = _public_step(full=True)
    step.step(_batch(0), global_step=0)
    torch.cuda.synchronize()
    if failure == "runtime":
        step.selector.fatal_selector_status.fill_(81)
    elif failure == "estimator":
        step.estimator.fatal_estimator_status.fill_(82)
    elif failure == "history_pending":
        step.estimator.history_pending_index.fill_(0)
    else:
        def invalid(*args: object, exact_out: torch.Tensor, **kwargs: object) -> None:
            """Supply a real nonfinite exact prefix to the native validator."""
            exact_out.fill_(float("nan"))
        step._exact_values_fn = invalid
    names = (*FIT_FIELDS, "observe_i64", "observe_f64",
             *(name for name in HISTORY_FIELDS if name != "history_pending_index"))
    before = {name: getattr(step.estimator, name).clone() for name in names}
    step.step(_batch(1), global_step=1)
    torch.cuda.synchronize()
    for name, expected in before.items():
        actual = getattr(step.estimator, name)
        assert torch.equal(actual.reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8)), name
    assert step.estimator.history_pending_index.item() == -1
    report = step.report()
    assert report["completed_global_step"] == 0
    assert report["first_failed_step"] == 1
    expected_error = {"runtime": 81, "estimator": 82, "exact": 8, "history_pending": 12}[failure]
    assert expected_error in (report["runtime_error"], report["estimator_error"])
    with pytest.raises(RuntimeError, match="failed CAT transaction"):
        step.snapshot_state()


def test_lre_history_retirement_preserves_produced_facts() -> None:
    """Retirement preserves each fitted update and its independently produced facts."""
    step = _public_step()
    reference = build_estimator(
        EstimatorOptions(name="lowrank_diagonal",
            lowrank=LowRankOptions(r_max=1, observation_history_capacity=12), psd=PSDOptions()),
        distribution=DistributionOptions(), dimension=8, device=torch.device("cuda:0"), seed=7,
        expected_warmup_observations=2, warmup_steps_configured=2)
    pointers = _storage(step)
    names = (*FIT_FIELDS, "observe_i64", "observe_f64", "observe_operation_facts",
             "observe_flops", "rank_projection_block_fidelity")
    for ordinal in range(12):
        step.step(_batch(ordinal), global_step=ordinal)
        geometry = step._geometry
        reference.observe(geometry.active_indices, geometry.active_count, geometry.exact_values, step=ordinal)
        torch.cuda.synchronize()
        assert step.report()["estimator_error"] is None
        assert reference.fatal_estimator_status.item() == 0
        for name in names:
            torch.testing.assert_close(getattr(step.estimator, name), getattr(reference, name),
                                       rtol=0, atol=0, equal_nan=True)
        assert step.estimator.history_count.item() == 0
        assert reference.history_count.item() == ordinal + 1
        assert step.estimator.history_negative_rows[0].item() == reference.history_negative_rows[ordinal].item()
        assert step.estimator.history_sequence[0].item() == reference.history_sequence[ordinal].item()
    snapshot = step.snapshot_state()
    assert snapshot["estimator"]["observation_count"] == 12
    geometry = step._geometry
    result = step.estimator.estimate(geometry.active_indices, geometry.active_count,
        geometry.dormant_indices, geometry.dormant_count, geometry.exact_values, step=12)
    expected = reference.estimate(geometry.active_indices, geometry.active_count,
        geometry.dormant_indices, geometry.dormant_count, geometry.exact_values, step=12)
    torch.cuda.synchronize()
    count = int(geometry.dormant_count.item())
    assert count == 4
    assert step.estimator.fatal_estimator_status.item() == reference.fatal_estimator_status.item() == 0
    torch.testing.assert_close(result.values[:count], expected.values[:count], rtol=0, atol=0)
    assert _storage(step) == pointers


def test_public_replay_retires_default_lre_history(monkeypatch: pytest.MonkeyPatch) -> None:
    """Thirty-two real exact updates replay through independent default-capacity owners."""
    source, receiver = _public_step(), _public_step()
    pointers = (_storage(source), _storage(receiver))
    messages = []
    for ordinal in range(32):
        source.step(_batch(ordinal), global_step=ordinal)
        torch.cuda.synchronize()
        count = int(source._geometry.active_count.item())
        messages.append(dict(local_step=ordinal,
            active_indices=source._geometry.active_indices[:count].detach().cpu().clone(),
            exact_values=source._geometry.exact_values[:count].detach().cpu().clone()))

    def forbidden(*args: object, **kwargs: object) -> None:
        """Reject acquisition or selection during public exact-message replay."""
        pytest.fail("Replay invoked acquisition or selection")

    for method in ("_select", "_call_model", "_call_loss", "_call_exact"):
        monkeypatch.setattr(receiver, method, forbidden)
    monkeypatch.setattr(receiver, "_prepare_exact_values", forbidden)
    commit_calls = 0
    original_commit = receiver._commit_step

    def count_commit(global_step: int) -> None:
        nonlocal commit_calls
        commit_calls += 1
        original_commit(global_step)

    monkeypatch.setattr(receiver, "_commit_step", count_commit)
    result = replay_exact_updates(receiver, messages)
    assert result["report"]["completed_global_step"] == 31
    assert result["report"]["first_failed_step"] == -1
    assert commit_calls == len(messages)
    for (_, actual), (_, expected) in zip(receiver._geometry.parameters, source._geometry.parameters):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for name in (*FIT_FIELDS, *FACT_FIELDS, *HISTORY_FIELDS):
        torch.testing.assert_close(getattr(receiver.estimator, name), getattr(source.estimator, name),
                                   rtol=0, atol=0, equal_nan=True)
    for owner in (source, receiver):
        assert owner.estimator.observation_history_capacity == 1
        assert owner.estimator.observation_count_device.item() == 32
        assert owner.estimator.history_count.item() == 0
        assert owner.estimator.history_sequence_base.item() == 32
    assert (_storage(source), _storage(receiver)) == pointers


def test_measurement_boundaries_do_not_own_lre_history(tmp_path: Path) -> None:
    """Real measurement copies survive history retirement and later event-row reuse."""
    step = _public_step()
    parameter = torch.nn.Parameter(torch.ones(8, device="cuda"))
    recorder = UnifiedMeasurements(
        tmp_path,
        event_capacity=1,
        workload=SimpleNamespace(
            model=SimpleNamespace(parameters=lambda: iter((parameter,)))
        ),
    )
    recorder.begin_trajectory()
    retained = {}
    previous_projection = 0
    for ordinal in range(6):
        step.step(_batch(ordinal), global_step=ordinal)
        recorder.begin_step(ordinal)
        for section in CANONICAL_SECTION_IDS[:-1]:
            recorder.begin_section(section, ordinal)
            recorder.end_section(section, ordinal, outcome="completed")
        recorder.begin_section("observe_active", ordinal)
        recorder.record_observe_operation_succeeded(ordinal)
        recorder._snapshot_lre_observe_facts(step=ordinal, runtime=step)
        recorder.end_section("observe_active", ordinal, outcome="completed")
        recorder.end_step(ordinal, outcome="completed")
        recorder.record_completed_work(step=ordinal, examples=0)
        torch.cuda.synchronize()
        before = {name: getattr(step.estimator, name).clone() for name in (*FIT_FIELDS, *FACT_FIELDS, *HISTORY_FIELDS)}
        produced = step.estimator.report()
        recorder._flush_completed_prefix(ordinal + 1, synchronize=True)
        facts = recorder._lre_observe_facts_by_step[ordinal]
        assert facts["retained_rank"] == produced["factor_width"]
        assert facts["signed_core_input_width"] == produced["signed_core_input_width_last"]
        assert facts["projection_count"] == produced["projection_count"] - previous_projection
        previous_projection = produced["projection_count"]
        if facts["projection_count"]:
            assert facts["diagonal_projection_counts"] == (produced["diagonal_projection_coordinate_count_last"],)
        retained[ordinal] = (dict(facts), dict(recorder._lre_query_facts_by_step[ordinal]))
        for name, expected in before.items():
            torch.testing.assert_close(getattr(step.estimator, name), expected, rtol=0, atol=0, equal_nan=True)
        for old, (observation, query) in retained.items():
            assert recorder._lre_observe_facts_by_step[old] == observation
            assert recorder._lre_query_facts_by_step[old] == query
    recorder.end_trajectory(outcome="completed")
    for name, expected in before.items():
        torch.testing.assert_close(getattr(step.estimator, name), expected, rtol=0, atol=0, equal_nan=True)
    assert len(recorder._flushed_step_rows) == len(retained) == 6
    for filename in ("src/experiments/training.py", "src/experiments/measurements.py"):
        source = Path(filename).read_text(encoding="utf-8-sig")
        assert "reset_observation_history" not in source
        assert "_reset_lre_history" not in source


def test_history_retirement_order_and_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real guarded retirement stays allocation-free between observation and completion."""
    layout = _layout(2)
    recorder = StepRecorder(layout)
    step = _public_step(recorder=recorder)
    pointers = _storage(step)
    events = []
    observe = step.estimator.observe
    retire = step.estimator._reset_observation_history
    commit = torch.ops.CAT.commit_cat_step_out
    end_section = recorder.end_section

    def forbidden(*args: object, **kwargs: object) -> None:
        """Reject Python allocation and host extraction during retirement."""
        pytest.fail("History retirement allocated storage or read a device value")

    def observed(*args: object, **kwargs: object) -> None:
        events.append("observe")
        observe(*args, **kwargs)

    def retired() -> None:
        events.append("retire")
        with monkeypatch.context() as guard:
            for name in ("empty", "empty_like", "zeros", "zeros_like", "ones", "full", "tensor", "arange"):
                guard.setattr(torch, name, forbidden)
            for name in ("clone", "item", "cpu", "numpy", "tolist"):
                guard.setattr(torch.Tensor, name, forbidden)
            retire()

    def committed(*args: object, **kwargs: object) -> None:
        events.append("commit")
        commit(*args, **kwargs)

    def ended(section: str, **kwargs: object) -> None:
        if section == "observe_active":
            events.append("end")
        end_section(section, **kwargs)

    monkeypatch.setattr(step.estimator, "observe", observed)
    monkeypatch.setattr(step.estimator, "_reset_observation_history", retired)
    monkeypatch.setattr(torch.ops.CAT, "commit_cat_step_out", committed)
    monkeypatch.setattr(recorder, "end_section", ended)
    for ordinal in range(8):
        step.step(_batch(ordinal), global_step=ordinal)
        torch.cuda.synchronize()
        layout.release_state.fill_(AVAILABLE)
    assert events == ["observe", "retire", "commit", "end"] * 8
    assert _storage(step) == pointers
    assert step.estimator.history_count.item() == 0
    assert step.estimator.history_sequence_base.item() == 8
    assert step.report()["completed_global_step"] == 7
    replay_source = inspect.getsource(CATStep._replay_exact_updates)
    assert "exact_values_validated=True" in replay_source
    assert "defer_device_checks=defer_synchronization" in replay_source
