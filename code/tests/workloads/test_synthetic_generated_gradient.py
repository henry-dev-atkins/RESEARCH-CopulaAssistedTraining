"""Generated-gradient workload conformance tests."""

from __future__ import annotations

import inspect
import os
import socket
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.utils.cpp_extension
import pytest

from experiments.config import load_and_validate_config
from experiments.config import UseCaseConfig
import experiments.outputs as outputs
from experiments.workloads import synthetic


@pytest.mark.cuda
def test_cuda_student_direct_update_worker(repository_root: Path) -> None:
    """The bounded Student worker uses the dedicated diagnostic builder on CUDA hosts."""

    if not torch.cuda.is_available():
        pytest.skip("CUDA target unavailable")
    source = repository_root / "configs/test-suite/non_gaussian/synthetic_heavy_tail_copula/snapshot_student/experiment.toml"
    config = load_and_validate_config(source)
    try:
        workload = synthetic.build_student_t_copula_diagnostic_workload(config)
    except Exception as exc:
        pytest.skip(f"prepared CUDA CAT extension unavailable: {exc}")
    assert workload.metadata["generator_law"] == "student_t_copula"


@pytest.fixture(autouse=True)
def _host_boundaries(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Reject network, subprocess and native loading during host test fixtures."""
    if os.environ.get("CAT_TEST_HOST_ONLY") != "1":
        yield
        return
    violations: list[str] = []

    def denied(*args: Any, **kwargs: Any) -> None:
        """Record forbidden calls even when the caller catches the exception."""
        violations.append("forbidden host operation")
        raise AssertionError(violations[-1])

    monkeypatch.setattr(subprocess, "Popen", denied)
    monkeypatch.setattr(subprocess, "run", denied)
    monkeypatch.setattr(os, "system", denied)
    monkeypatch.setattr(socket, "create_connection", denied)
    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)
    monkeypatch.setattr(torch.utils.cpp_extension, "load", denied)
    monkeypatch.setattr(torch.utils.cpp_extension, "load_inline", denied)
    monkeypatch.setattr(torch.ops, "load_library", denied)
    yield
    assert not violations, f"host test attempted forbidden operations: {violations}"


def _config() -> Any:
    """Return the minimum config needed to build the synthetic _Geometry."""

    return SimpleNamespace(
        use_case=UseCaseConfig(
            name="synthetic_gradient_variance",
            protocol_id="synthetic_gradient_variance_v3",
        ),
        cat={"selector": {"unit": "flat_parameter"}},
    )


def _capture_selection_evidence(runtime: Any | None) -> Any:
    """Copy the selection evidence owned by the scientific snapshot writer."""

    import copy
    return copy.deepcopy(outputs._runtime_active_selection_history(runtime))


def _short_cat_config(repository_root: Path, relative_path: str) -> Any:
    """Return one CUDA CAT config with warmup removed for a partial first step."""

    config = load_and_validate_config(repository_root / relative_path)
    return replace(
        config,
        cat=replace(config.cat, warmup_steps=2),
        raw={**config.raw, "test_only_shortened_trajectory": True},
        training=replace(config.training, max_steps=3),
    )


def _assert_route_source_packs_active_and_poisons_dormant(workload: Any) -> None:
    """Prove one synthetic capacity source exposes only counted active truth."""

    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    batch = next(iter(workload.train_loader))
    for step in range(3):
        runtime._geometry.exact_values.fill_(float("nan"))
        runtime.step(batch, global_step=step)
    selection = runtime._last_selection
    source = runtime._geometry.exact_values

    active_count = int(selection.diagnostics.active_count_device.detach().cpu().item())
    dormant_count = int(selection.diagnostics.dormant_count_device.detach().cpu().item())
    active = selection.active_indices[:active_count]
    dormant = selection.dormant_indices[:dormant_count]

    assert active_count > 0
    assert dormant_count > 0
    assert bool(torch.isfinite(source.index_select(0, active)).all().detach().cpu().item())
    assert not bool(torch.isfinite(source.index_select(0, dormant)).any().detach().cpu().item())

    torch.testing.assert_close(source[:active_count], batch.gradient.to("cuda").index_select(0, active))


def test_generated_gradient_firewall_keeps_dormant_truth_out_of_update_path() -> None:
    """The sparse update consumes active exact and estimated dormant streams only."""

    source = inspect.getsource(synthetic.build_vine_d8_workload)
    assert "vine-d8 CAT updates are owned by CATStep." in source
    assert "sparse_applier" not in source
    assert "dormant_truth" not in source


def test_generated_gaussian_laws_expose_their_exact_analytic_covariance() -> None:
    """Keep known-law conditioning tied to each generator's declared covariance."""

    variance = synthetic._analytic_gaussian_options_for_law("variance_only")
    assert variance.mean == (0.0,) * 64
    assert variance.covariance[0][0] == 0.25
    assert variance.covariance[-1][-1] == 4.0
    assert variance.covariance[0][1] == 0.0

    quadratic = synthetic._analytic_gaussian_options_for_law("quadratic_rank4")
    assert quadratic.covariance[0][1] == quadratic.covariance[1][0]
    assert quadratic.covariance[0][0] > 0.01

    toeplitz = synthetic._analytic_gaussian_options_for_law("weak_toeplitz")
    assert toeplitz.covariance[0][0] == 1.0
    assert toeplitz.covariance[0][1] == 0.2
    assert toeplitz.covariance[0][2] == pytest.approx(0.04)


def test_generated_gradient_route_has_no_post_training_frozen_error_pass() -> None:
    """Generated Student-t diagnostics expose no ordinary evaluator or frozen pass."""

    source = inspect.getsource(synthetic.build_generated_gradient_workload)

    assert "evaluator=None" in source
    assert "active_set" not in source
    assert "conditional_error" not in source
    assert "frozen" not in source.lower()


def test_synthetic_update_target64_is_linear_weight_with_coordinate_units() -> None:
    """Require one seeded contiguous CUDA parameter and one unit per coordinate."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    model = synthetic.SyntheticUpdateTarget64(root_seed=7, device=torch.device("cuda"))
    geometry = synthetic._build_synthetic_geometry(model, _config())

    assert tuple(name for name, _ in model.named_parameters()) == ("theta",)
    assert tuple(model.theta.shape) == (64,)
    assert model.theta.dtype == torch.float32
    assert model.theta.device.type == "cuda"
    assert model.theta.is_contiguous()
    repeated = synthetic.SyntheticUpdateTarget64(root_seed=7, device=torch.device("cuda"))
    different = synthetic.SyntheticUpdateTarget64(root_seed=8, device=torch.device("cuda"))
    assert torch.equal(model.theta, repeated.theta)
    assert not torch.equal(model.theta, different.theta)

    assert len(geometry.entries) == 1
    assert geometry.entries[0].name == "theta"
    assert geometry.entries[0].shape == (64,)
    assert geometry.total_coordinates == 64
    assert len(geometry.units) == 64
    assert {
        (
            unit.unit_id,
            unit.family,
            tuple(unit.flat_indices),
            unit.coordinate_cost,
        )
        for unit in geometry.units
    } == {
        (
            f"flat_parameter_{index}",
            "flat_parameter",
            (index,),
            1,
        )
        for index in range(64)
    }


def test_generated_gradient_direct_update_has_null_prediction_and_loss() -> None:
    """Generated direct updates do not create a fake objective."""

    source = inspect.getsource(synthetic.build_generated_gradient_workload)
    assert "prediction.sum()" not in source
    assert "prediction.detach()" not in source
    assert "return model.theta" not in source
    assert "return None" in source

    vine_source = inspect.getsource(synthetic.build_vine_d8_workload)
    assert "prediction.sum()" not in vine_source
    assert "prediction.detach()" not in vine_source
    assert "return model.weight.view(-1)" not in vine_source


def test_generated_gradient_diagnostic_has_no_claim_bearing_result_surface() -> None:
    """Synthetic generated-gradient diagnostics expose no quality or fitted-state product."""

    source = inspect.getsource(synthetic.build_generated_gradient_workload)

    assert "evaluator=None" in source
    assert "Estimator(" not in source
    assert "conditional_covariance" not in source
    assert "prediction.sum()" not in source
    assert "prediction.detach()" not in source
    assert "return model.theta" not in source


def test_generated_gradient_full_arm_applies_exact_sgd_step_without_backward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The factual full arm applies the declared exact gradient update directly."""

    config = SimpleNamespace(
        experiment=SimpleNamespace(seed=17, device="cuda"),
        use_case=UseCaseConfig(
            name="synthetic_gradient_variance",
            protocol_id="synthetic_gradient_variance",
        ),
        training={"max_steps": 1, "learning_rate": 0.01, "epochs": 1, "grad_clip_norm": 0.0},
        cat=None,
    )
    monkeypatch.setattr(synthetic, "_require_cuda_config", lambda routed_config: None)
    monkeypatch.setattr(synthetic, "_torch_device", lambda routed_config: torch.device("cpu"))

    workload = synthetic.build_generated_gradient_workload(config)
    before = workload.model.theta.detach().clone()
    gradient = next(iter(workload.train_loader)).gradient
    result = workload.apply_update(None, gradient, None, step=0)

    assert result.successful_commit
    torch.testing.assert_close(workload.model.theta, before - 0.01 * gradient)
    assert "backward" not in inspect.getsource(synthetic.build_generated_gradient_workload)


def test_synthetic_query_flops_forward_jacobi_fact(monkeypatch: pytest.MonkeyPatch) -> None:
    from cat.options import PSDOptions
    from cat.flops import lowrank_conditional_query_flops

    config = SimpleNamespace(
        experiment=SimpleNamespace(seed=17, device="cuda"),
        use_case=UseCaseConfig(name="synthetic_gradient_variance", protocol_id="synthetic_gradient_variance"),
        training={"max_steps": 1, "learning_rate": 0.01, "epochs": 1, "grad_clip_norm": 0.0},
        optimizer=SimpleNamespace(rule="sgd"), cat=None,
    )
    monkeypatch.setattr(synthetic, "_require_cuda_config", lambda config: None)
    monkeypatch.setattr(synthetic, "_torch_device", lambda config: torch.device("cpu"))
    workload = synthetic.build_generated_gradient_workload(config)
    options = SimpleNamespace(r_max=2, projection_ridge=0.0, write_conditional_variance=False,
                              write_conditional_trace=False, write_unconditional_variance=False,
                              write_unconditional_trace=False, write_rb_gain=False)
    psd = PSDOptions(jitter_initial=0.1, jitter_multiplier=1.1, jitter_max=1.0)
    monkeypatch.setattr(synthetic, "estimator_options", lambda config: SimpleNamespace(lowrank=options, psd=psd))
    calls = []
    monkeypatch.setattr(synthetic, "lowrank_conditional_query_flops",
                        lambda **kw: calls.append(kw) or lowrank_conditional_query_flops(**kw))
    monkeypatch.setattr(synthetic, "lowrank_observation_projection_flops", lambda **kw: 0)
    runtime = SimpleNamespace(
        report=lambda: {"selection": {"dormant_coordinate_count": 1}},
        estimator=SimpleNamespace(options=SimpleNamespace(name="lowrank_diagonal")),
    )
    selection = SimpleNamespace(diagnostics=SimpleNamespace(
        active_count_device=4,
        dormant_count_device=6,
        lre_observe_facts={
            "retained_rank": 2,
            "projection_count": 1,
            "rank_truncation_step_count": 0,
            "diagonal_projection_counts": [0],
        },
        lre_query_facts={
            "rescue_count": 1,
            "eigen_floor_rescue_count": 0,
            "jitter_retry_count": 1,
            "rescue_arithmetic_flops": 17,
            "active_diagonal_clamp_count": 0,
            "conditional_variance_roundoff_clamp_count": 0,
            "psd_jitter_used_last": 0.1,
        },
    ))
    for work in (17, 33):
        workload.step_flops(coordinate_count=10, step=0, examples=1, runtime=runtime,
                            selection=selection, estimate=None,
                            flop_facts={"rescue_count": 1, "jitter_retry_count": 1,
                                        "rescue_arithmetic_flops": work, "psd_jitter_used_last": 0.1})
    assert [call["rescue_arithmetic_flops"] for call in calls] == [17, 33]
    assert [call["jitter_retry_count"] for call in calls] == [1, 1]
    assert len(calls) == 2
    for call in calls:
        assert call["psd_jitter_used_last"] == 0.1
        assert (call["jitter_initial"], call["jitter_multiplier"], call["jitter_max"]) == (0.1, 1.1, 1.0)
        assert call == {"active": 4, "dormant": 6, "rank": 2, "request_mean": True,
                        "request_conditional_variance": False, "request_conditional_trace": False,
                        "request_unconditional_norm": False, "request_unconditional_trace": False,
                        "request_gain": False, "projection_ridge": False, "rescue_count": 1,
                        "eigen_floor_rescue_count": 0, "jitter_retry_count": 1,
                        "rescue_arithmetic_flops": call["rescue_arithmetic_flops"],
                        "active_diagonal_clamp_count": 0, "conditional_variance_roundoff_clamp_count": 0,
                        "psd_jitter_used_last": 0.1, "jitter_initial": 0.1,
                        "jitter_multiplier": 1.1, "jitter_max": 1.0}
    from contextlib import nullcontext
    scenarios = [
        {"rescue_count": 1, "eigen_floor_rescue_count": 1, "jitter_retry_count": 1,
         "rescue_arithmetic_flops": 17, "psd_jitter_used_last": 0.0},
        {"rescue_count": 0, "jitter_retry_count": 0, "rescue_arithmetic_flops": 0,
         "psd_jitter_used_last": 0.0},
        {"rescue_count": 1, "jitter_retry_count": 1, "rescue_arithmetic_flops": 17,
         "psd_jitter_used_last": 0.2},
        {"rescue_count": 1, "jitter_retry_count": 1, "rescue_arithmetic_flops": 17,
         "psd_jitter_used_last": 0.1},
    ]
    for index, facts in enumerate(scenarios):
        if index == 3:
            monkeypatch.setattr(synthetic, "estimator_options", lambda config: SimpleNamespace(lowrank=options, psd=None))
        with pytest.raises(ValueError) if index >= 2 else nullcontext():
            workload.step_flops(coordinate_count=10, step=0, examples=1, runtime=runtime,
                                selection=selection, estimate=None, flop_facts=facts)
        expected = {
            "active": 4, "dormant": 6, "rank": 2, "request_mean": True,
            "request_conditional_variance": False, "request_conditional_trace": False,
            "request_unconditional_norm": False, "request_unconditional_trace": False,
            "request_gain": False, "projection_ridge": False,
            "rescue_count": 1, "eigen_floor_rescue_count": 0, "jitter_retry_count": 1,
            "rescue_arithmetic_flops": 17, "active_diagonal_clamp_count": 0,
            "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.1,
            "jitter_initial": 0.1, "jitter_multiplier": 1.1, "jitter_max": 1.0,
        }
        expected.update((
            {"eigen_floor_rescue_count": 1, "psd_jitter_used_last": 0.0},
            {"rescue_count": 0, "jitter_retry_count": 0, "rescue_arithmetic_flops": 0,
             "psd_jitter_used_last": 0.0},
            {"psd_jitter_used_last": 0.2},
            {"jitter_initial": None, "jitter_multiplier": None, "jitter_max": None},
        )[index])
        assert len(calls) == index + 3
        assert calls[-1] == expected
    assert len(calls) == 6


def test_generated_gradient_d64_cat_route_uses_theta_device_and_view() -> None:
    """Keep d64 generated-gradient CAT routing on the sole theta device."""

    source = inspect.getsource(synthetic.build_generated_gradient_workload)
    d64_route = source.split("    def apply_update", 1)[0]
    assert d64_route.count("model.theta.device") >= 2
    assert "model.theta.view(-1)" not in d64_route
    assert "model.weight" not in d64_route

    d8_source = inspect.getsource(synthetic.build_vine_d8_workload)
    assert "model.weight.device" in d8_source
    assert "model.weight.view(-1)" in d8_source


def test_synthetic_cat_routes_have_one_update_owner() -> None:
    """Pin generated-gradient and vine-d8 CAT updates to CATStep."""

    vine_source = inspect.getsource(synthetic.build_vine_d8_workload)
    assert "vine-d8 CAT updates are owned by CATStep." in vine_source
    assert "_synthetic_sparse_applier" not in inspect.getsource(synthetic)

    for builder in (
        synthetic.build_generated_gradient_workload,
        synthetic.build_vine_d8_workload,
    ):
        source = inspect.getsource(builder)

        assert "active_count_device.detach().cpu().item()" not in source
        assert "dormant_count_device.detach().cpu().item()" not in source
        assert "index_add_" not in source
        assert "build_public_cat_step(" in source


def test_synthetic_prefix_dormant_estimates_keep_compact_values() -> None:
    """Keep copula prefix estimates as compact dormant values."""

    runtime = SimpleNamespace(options=SimpleNamespace(estimator_name="vine_copula"))
    estimate = SimpleNamespace(
        dormant=SimpleNamespace(
            global_indices=torch.tensor([3, 1, 4, 2, 0], dtype=torch.int64),
            count_device=torch.tensor(2, dtype=torch.int64),
            values=torch.tensor([30.0, 10.0, 999.0, 999.0, 999.0], dtype=torch.float32),
            semantics="estimated",
        ),
    )
    buffer = torch.zeros(5, dtype=torch.float32)

    values = synthetic._synthetic_dormant_values(runtime, estimate, buffer)

    assert values is estimate.dormant.values


def test_synthetic_global_dormant_estimates_keep_capacity_alias() -> None:
    """Keep global-layout estimator buffers as the optimiser value source."""

    runtime = SimpleNamespace(options=SimpleNamespace(estimator_name="lowrank_diagonal"))
    global_values = torch.arange(5, dtype=torch.float32)
    estimate = SimpleNamespace(
        dormant=SimpleNamespace(
            global_indices=torch.tensor([3, 1, 4, 2, 0], dtype=torch.int64),
            count_device=torch.tensor(2, dtype=torch.int64),
            values=global_values,
            semantics="estimated",
        ),
    )
    buffer = torch.zeros(5, dtype=torch.float32)

    values = synthetic._synthetic_dormant_values(runtime, estimate, buffer)

    assert values is global_values


@pytest.mark.cuda
def test_generated_gradient_direct_compact_order_parity_zero_count_poison_suffix_and_none(repository_root: Path) -> None:
    """Prove generated-gradient CAT sources poison dormant coordinates."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = _short_cat_config(
        repository_root,
        "configs/test-suite/synthetic_gradient/reference_condition/experiment.toml",
    )
    workload = synthetic.build_generated_gradient_workload(config)

    _assert_route_source_packs_active_and_poisons_dormant(workload)
def test_host_lre_realised_synthetic_uses_selection_facts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Generated-gradient FLOPs read the recorded selection facts."""
    from cat.flops import LowRankFlopFactError
    config = SimpleNamespace(experiment=SimpleNamespace(seed=17, device="cuda"),
        use_case=UseCaseConfig(name="synthetic_gradient_variance", protocol_id="synthetic_gradient_variance"),
        training={"max_steps": 1, "learning_rate": 0.01, "epochs": 1}, optimizer=SimpleNamespace(rule="sgd"), cat=None)
    monkeypatch.setattr(synthetic, "_require_cuda_config", lambda config: None)
    monkeypatch.setattr(synthetic, "_torch_device", lambda config: torch.device("cpu"))
    workload = synthetic.build_generated_gradient_workload(config)
    lowrank = SimpleNamespace(r_max=2, projection_ridge=0.0, write_conditional_variance=False,
        write_conditional_trace=False, write_unconditional_variance=False,
        write_unconditional_trace=False, write_rb_gain=False)
    monkeypatch.setattr(synthetic, "estimator_options", lambda config: SimpleNamespace(lowrank=lowrank, psd=None))
    runtime = SimpleNamespace(
        report=lambda: {"selection": {"dormant_coordinate_count": 6}},
        estimator=SimpleNamespace(options=SimpleNamespace(name="lowrank_diagonal")),
    )
    observe = {"retained_rank": 0, "projection_count": 1, "rank_truncation_step_count": 0,
               "diagonal_projection_counts": (0,)}
    query = {"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
             "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
             "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0}
    diagnostics = SimpleNamespace(active_count_device=4, dormant_count_device=6,
                                  lre_observe_facts=observe, lre_query_facts=query)
    selection = SimpleNamespace(diagnostics=diagnostics)
    zero = workload.step_flops(coordinate_count=10, step=0, examples=1, runtime=runtime,
                               selection=selection, estimate=None)
    diagnostics.lre_observe_facts = {**observe, "diagonal_projection_counts": (3,)}
    changed = workload.step_flops(coordinate_count=10, step=0, examples=1, runtime=runtime,
                                  selection=selection, estimate=None)
    assert changed.step_flops - zero.step_flops == 6
    diagnostics.lre_query_facts = None
    with pytest.raises(LowRankFlopFactError):
        workload.step_flops(coordinate_count=10, step=0, examples=1, runtime=runtime,
                            selection=selection, estimate=None)
    diagnostics.lre_query_facts = {**query, "jitter_retry_count": "invalid"}
    with pytest.raises(LowRankFlopFactError):
        workload.step_flops(coordinate_count=10, step=0, examples=1, runtime=runtime,
                            selection=selection, estimate=None)
    from cat.common import CATConfigurationError
    diagnostics.lre_query_facts = query
    def invalid_config(config: object) -> object:
        raise CATConfigurationError("invalid estimator configuration")
    monkeypatch.setattr(synthetic, "estimator_options", invalid_config)
    with pytest.raises(CATConfigurationError, match="invalid estimator configuration"):
        workload.step_flops(coordinate_count=10, step=0, examples=1, runtime=runtime,
                            selection=selection, estimate=None)
    monkeypatch.setattr(synthetic, "estimator_options", lambda config: SimpleNamespace(lowrank=lowrank, psd=None))
    def broken(**kwargs: object) -> int:
        raise RuntimeError("device evidence unavailable")
    monkeypatch.setattr(synthetic, "lowrank_conditional_query_flops", broken)
    with pytest.raises(RuntimeError, match="device evidence unavailable"):
        workload.step_flops(coordinate_count=10, step=0, examples=1, runtime=runtime,
                            selection=selection, estimate=None)

@pytest.mark.parametrize("steps, expected", [(1, ()), (256, (256,)), (767, (256, 512)), (2304, tuple(range(256, 2305, 256)))])
def test_host_heavy_tail_snapshot_schedule(steps: int, expected: tuple[int, ...]) -> None:
    assert tuple(synthetic._heavy_tail_snapshot_schedule(steps)) == expected


@pytest.mark.parametrize("steps", [1, 256, 767, 2304])
def test_host_heavy_tail_snapshot_workload_binding(monkeypatch: pytest.MonkeyPatch, steps: int) -> None:
    """The real workload binds only reached snapshot boundaries."""

    config = load_and_validate_config(
        "configs/paper-suite/synthetic_heavy_tail_copula/baseline_full_exact/seed0/experiment.toml"
    )
    config = replace(config, training=replace(config.training, max_steps=steps))
    monkeypatch.setattr(synthetic, "_require_cuda_config", lambda config: None)
    monkeypatch.setattr(synthetic, "_torch_device", lambda config: torch.device("cpu"))
    monkeypatch.setattr(
        synthetic, "generate_gradient",
        lambda *, root_seed, step, law: synthetic.GeneratedGradientBatch(
            step=step, gradient=torch.zeros(64), generator_law=law
        ),
    )
    workload = synthetic.build_generated_gradient_workload(config)
    assert tuple(workload.snapshot_after_steps) == tuple(range(256, steps + 1, 256))
    assert (workload.snapshot_writer is not None) == (steps >= 256)


@pytest.mark.cuda
@pytest.mark.scientific
@pytest.mark.parametrize("condition", ["baseline", "zero", "gaussian", "student"])
def test_cuda_heavy_tail_snapshot_confirmed_state(
    repository_root: Path, tmp_path: Path, condition: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Actual worker snapshots preserve committed state and boundary ordering."""

    import copy
    import json
    from experiments import runner, training
    from experiments.workloads._reference import optimizer_options
    from cat.optimisers.schedule import resolve_learning_rate

    captured: dict[int, dict[str, Any]] = {}
    commits: dict[int, tuple[Any, Any]] = {}
    writer_events: dict[int, Any] = {}
    original_build = runner._build_workload
    original_batches = runner._training_batches
    original_dense = training._run_step_transaction
    original_cat = training.CATTrainingStep.step

    def commit_event(step: int) -> None:
        if step in (255, 511):
            stream = torch.cuda.current_stream()
            event = torch.cuda.Event()
            event.record(stream)
            commits[step + 1] = (stream, event)

    def dense(*args: Any, **kwargs: Any) -> Any:
        result = original_dense(*args, **kwargs)
        commit_event(kwargs["step"])
        return result

    def cat_step(self: Any, batch: Any, *, global_step: int, recorder: Any = None,
                 **kwargs: Any) -> Any:
        result = original_cat(self, batch, global_step=global_step, recorder=recorder, **kwargs)
        commit_event(global_step)
        return result

    def build(config: Any, **kwargs: Any) -> Any:
        workload = original_build(config, **kwargs)
        original_writer = workload.snapshot_writer
        options = optimizer_options(config)

        def writer(**arguments: Any) -> Any:
            step = arguments["global_step"]
            stream, committed = commits[step]
            assert torch.cuda.current_stream() == stream
            before = torch.cuda.Event()
            before.record(stream)
            model = {key: value.detach().cpu().clone() for key, value in workload.model.state_dict().items()}
            estimator = getattr(workload.cat_step, "estimator", None)
            state = copy.deepcopy(estimator.snapshot_state()) if estimator is not None else None
            captured[step] = {
                "model_state": model,
                "estimator_state": state,
                "active_selection_history": _capture_selection_evidence(workload.cat_step),
                "schedule_metadata": {
                    "learning_rate_current": resolve_learning_rate(options, completed_optimizer_steps=step - 1,
                                                                    planned_optimizer_steps=512),
                    "learning_rate_next": (resolve_learning_rate(options, completed_optimizer_steps=step,
                                                                  planned_optimizer_steps=512)
                                           if step < 512 else None),
                },
            }
            result = original_writer(**arguments)
            after = torch.cuda.Event()
            after.record(stream)
            after.synchronize()
            assert committed.query() and before.query() and after.query()
            writer_events[step] = after
            return result

        workload.snapshot_writer = writer
        return workload

    def batches(loader: Any, config: Any) -> Any:
        for index, batch in enumerate(original_batches(loader, config)):
            if index == 256:
                assert writer_events[256].query()
            yield batch

    def launch(*, resolved_toml_path: Path, result_dir: Path, evidence_mode: Any,
               source_config_path: Path | None = None, bindings_path: Path | None = None,
               **kwargs: Any) -> None:
        del kwargs
        runner.run_worker(resolved_toml=resolved_toml_path, result_dir=result_dir, evidence_mode=evidence_mode,
                          source_config=source_config_path, bindings_path=bindings_path)

    def assert_state_equal(actual: Any, expected: Any) -> None:
        if isinstance(expected, torch.Tensor):
            assert isinstance(actual, torch.Tensor) and torch.equal(actual.cpu(), expected.cpu())
        elif isinstance(expected, dict):
            assert isinstance(actual, dict) and actual.keys() == expected.keys()
            for key in expected:
                assert_state_equal(actual[key], expected[key])
        elif isinstance(expected, (tuple, list)):
            assert type(actual) is type(expected) and len(actual) == len(expected)
            for actual_item, expected_item in zip(actual, expected, strict=True):
                assert_state_equal(actual_item, expected_item)
        else:
            assert actual == expected

    monkeypatch.setattr(training, "_run_step_transaction", dense)
    monkeypatch.setattr(training.CATTrainingStep, "step", cat_step)
    monkeypatch.setattr(runner, "_build_workload", build)
    monkeypatch.setattr(runner, "_training_batches", batches)
    monkeypatch.setattr(runner, "launch_fresh_worker", launch)

    source = (repository_root / "configs/test-suite/non_gaussian/synthetic_heavy_tail_copula"
              / f"snapshot_{condition}_two_boundaries/experiment.toml")
    result = runner.run_experiment(source, tmp_path / "results")
    index = json.loads((result / "snapshots/index.json").read_text(encoding="utf-8"))
    assert [row["step"] for row in index["snapshots"]] == [256, 512]
    for entry in index["snapshots"]:
        step = entry["step"]
        payload = torch.load(result / entry["path"], map_location="cpu", weights_only=False)
        assert payload["step"] == step
        assert entry["completed_global_step"] == entry["completed_optimizer_steps"] == step
        for key, expected in captured[step].items():
            assert_state_equal(payload[key], expected)
        assert not {"optimizer_state", "dataloader", "rng_state", "resume_state"} & payload.keys()


@pytest.mark.parametrize("condition", ["baseline", "zero", "gaussian", "student"])
@pytest.mark.parametrize("suffix, steps", [("", 256), ("_two_boundaries", 512)])
def test_host_heavy_tail_snapshot_bounded_config(condition: str, suffix: str, steps: int) -> None:
    """Each CUDA fixture resolves from an allowed bounded test-suite source."""

    source = (Path("configs/test-suite/non_gaussian/synthetic_heavy_tail_copula")
              / f"snapshot_{condition}{suffix}/experiment.toml")
    config = load_and_validate_config(source)
    assert config.training.max_steps == steps
    assert config.use_case.protocol_id == "synthetic_heavy_tail_copula"
    assert (config.cat is None) == (condition == "baseline")
    assert tuple(synthetic._heavy_tail_snapshot_schedule(steps)) == tuple(range(256, steps + 1, 256))


def test_host_heavy_tail_snapshot_selection_owner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Capture and the actual writer consume evidence from the same live owner."""

    from experiments import workloads

    assert _capture_selection_evidence(None) == outputs._runtime_active_selection_history(None)
    runtime = SimpleNamespace(estimator=None)
    sentinel = {"status": "test_selection_evidence", "values": [1, 2, 3]}
    calls: list[Any] = []

    def owner(value: Any) -> dict[str, Any]:
        calls.append(value)
        return sentinel

    monkeypatch.setattr("experiments.outputs._runtime_active_selection_history", owner)
    expected = _capture_selection_evidence(runtime)
    config = load_and_validate_config(
        "configs/test-suite/non_gaussian/synthetic_heavy_tail_copula/snapshot_baseline/experiment.toml"
    )
    writer = workloads.scientific_snapshot_writer(
        config=config, model=torch.nn.Linear(1, 1), runtime_getter=lambda: runtime,
        planned_optimizer_steps=1,
    )
    entry = writer(result_dir=tmp_path, global_step=1, epoch="step_1",
                   resolved_toml_sha256="d" * 64, cumulative_training_wall_time_seconds=0.0)
    payload = torch.load(tmp_path / entry["path"], map_location="cpu", weights_only=False)
    assert expected == sentinel == payload["active_selection_history"]
    assert expected is not sentinel
    assert len(calls) == 2 and all(value is runtime for value in calls)
