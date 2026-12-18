"""Linear-MNIST workload route and direct trajectory tests."""

from __future__ import annotations

import itertools
import inspect
import json
import pickle
import sys
import uuid
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import pytest
import torch

from cat.common import CATConfigurationError
from cat.optimisers.sgd import SGDOptimiser
from cat.common import derive_seed
from experiments.measurements import UnifiedMeasurements
from experiments.outputs import (
    OrdinaryTerminalMetadata,
    initial_ordinary_status,
    load_ordinary_status,
    ordinary_required_artifacts,
    sha256_bytes,
)
from experiments.config import DataConfig, ModelConfig, UseCaseConfig
from experiments.config import load_and_validate_config
from experiments.runner import serialize_resolved_toml_utf8
from experiments.training import run_training
from experiments.workloads import fashion_mnist, mnist


CAT_CONFIG = Path(
    "configs/test-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/experiment.toml"
)
BASELINE_CONFIG = Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml")
BASELINE_CPP_CONFIG = Path("configs/test-suite/linear_mnist/baseline_cpp/experiment.toml")
FASHION_CONFIG = Path("configs/test-suite/fashion_linear/reference_condition/experiment.toml")
FASHION_BASELINE_CPP_CONFIG = Path("configs/test-suite/fashion_linear/baseline_cpp/experiment.toml")
TEMPORAL_FILL_CONFIG = Path(
    "configs/diagnostics/temporal_fill/linear_mnist/zero/seed0/experiment.toml"
)


def _single_linear_image_batch(config: Any) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor]]]:
    """Return one deterministic CUDA-compatible image batch for route tests."""

    assert config.data is not None
    batch_size = int(config.data.batch_size)
    inputs = torch.linspace(-1.0, 1.0, steps=batch_size * 28 * 28, dtype=torch.float32)
    inputs = inputs.reshape(batch_size, 1, 28, 28)
    targets = torch.arange(batch_size, dtype=torch.int64) % 10
    batch = (inputs, targets)
    from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader
    return VerifiedTestLoader([batch]), [batch]


def test_heldout_error_summary_reports_conditional_and_fill_metrics() -> None:
    summary = mnist._heldout_error_summary(
        dormant_value_count=2,
        sse_total=8.0,
        abs_total=4.0,
        bias_total=2.0,
        zero_sse_total=18.0,
        zero_abs_total=6.0,
        zero_bias_total=-2.0,
        mean_sse_total=2.0,
        mean_abs_total=2.0,
        mean_bias_total=0.0,
        sst_total=2.0,
        variance_sum=8.0,
        variance_count=2,
    )

    assert summary["conditional_mse"] == 4.0
    assert summary["conditional_rmse"] == pytest.approx(2.0)
    assert summary["conditional_mae"] == 2.0
    assert summary["conditional_bias"] == 1.0
    assert summary["zero_fill_mse"] == 9.0
    assert summary["zero_fill_rmse"] == pytest.approx(3.0)
    assert summary["zero_fill_mae"] == 3.0
    assert summary["zero_fill_bias"] == -1.0
    assert summary["mean_fill_mse"] == 1.0
    assert summary["mean_fill_rmse"] == 1.0
    assert summary["mean_fill_mae"] == 1.0
    assert summary["mean_fill_bias"] == 0.0
    assert summary["conditional_variance_calibration_ratio"] == 1.0
    assert summary["r2_hold"] == pytest.approx(-3.0)
    assert summary["r2_reason"] is None


def test_heldout_error_summary_omits_undefined_variance_calibration() -> None:
    summary = mnist._heldout_error_summary(
        dormant_value_count=0,
        sse_total=0.0,
        abs_total=0.0,
        bias_total=0.0,
        zero_sse_total=0.0,
        zero_abs_total=0.0,
        zero_bias_total=0.0,
        mean_sse_total=0.0,
        mean_abs_total=0.0,
        mean_bias_total=0.0,
        sst_total=0.0,
        variance_sum=0.0,
        variance_count=0,
    )

    assert summary["conditional_mse"] is None
    assert "conditional_variance_calibration_ratio" not in summary
    assert summary["r2_hold"] is None
    assert summary["r2_applicability"] == "not_applicable"
    assert summary["r2_reason"] == "empty_dormant_set"


def test_heldout_variance_calibration_uses_the_same_query_result() -> None:
    source = inspect.getsource(mnist.evaluate_heldout_linear_mnist)

    assert "estimated.conditional_variance_diag" in source
    assert "estimator.variance_at(dormant_prefix)" not in source


def test_heldout_summary_includes_fitted_estimator_telemetry() -> None:
    estimator = SimpleNamespace(
        report=lambda: {
            "rank_projection_block_fidelity": True,
            "solve_clamp_fraction_fidelity": True,
            "warmup_observation_count": 256,
            "sparse_observation_count": 0,
        }
    )

    summary = mnist._heldout_estimator_summary(estimator, fit_observation_count=256)

    assert summary["rank_projection_block_fidelity"] is True
    assert summary["solve_clamp_fraction_fidelity"] is True
    assert summary["diagnostic_fit_observation_count"] == 256
    assert "warmup_observation_count" not in summary
    assert "sparse_observation_count" not in summary


def test_heldout_snapshot_payload_uses_the_current_exact_format() -> None:
    source = inspect.getsource(mnist._heldout_snapshot_writer)

    assert '"format": "cat_heldout_model_snapshot"' in source
    assert '"format": "cat_heldout_model_snapshot_v1"' not in source
    assert '"producer_source_config": config.source_config.as_posix()' not in source
    assert '"cumulative_training_wall_time_seconds": cumulative_training_wall_time_seconds' not in source


@pytest.mark.cuda
def test_heldout_producer_workload_binds_snapshot_schedule_and_writer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The held-out producer workload passes its declared snapshots to training."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")

    config = load_and_validate_config(
        "configs/test-suite/heldout_linear_mnist/producer/experiment.toml"
    )
    batch = (
        torch.randn((int(config.data.batch_size), 1, 28, 28), dtype=torch.float32),
        torch.arange(int(config.data.batch_size), dtype=torch.int64) % 10,
    )
    from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader
    monkeypatch.setattr(mnist, "build_mnist_data", lambda _: (VerifiedTestLoader([batch] * 235), [batch]))

    workload = mnist.build_mnist_workload(config)

    assert workload.snapshot_after_steps == {235: 1, 470: 2, 1175: 5, 2115: 9, 2350: 10}
    assert workload.snapshot_writer is not None


def _cat_config() -> Any:
    return load_and_validate_config(CAT_CONFIG)


def test_linear_mnist_cat_config_matches_the_initial_integration_contract() -> None:
    """Keep the real CAT integration configuration aligned with the declared route."""

    config = _cat_config()
    assert config.experiment.seed == 0
    assert config.use_case.name == "linear_mnist"
    assert config.model == ModelConfig("linear_classifier", "none", True, (), 784, 10)
    assert config.cat.closure == "gradient"
    assert config.cat.compute_level == "cpp_kernel"
    assert config.cat.selector == {
        "name": "random_sparse_architectural",
        "unit": "linear_row",
    }
    assert config.cat.estimator["name"] == "lowrank_diagonal"
    assert config.optimizer.rule == "momentum"


def test_linear_mnist_control_configs_keep_named_baselines_and_cuda_route() -> None:
    """Keep Torch and C++ controls distinguishable while sharing the real CUDA protocol."""

    for path, kind, expected_name, expected_compute_level in (
        (BASELINE_CONFIG, "baseline_torch", "mnist_linear_baseline_torch_seed0", None),
        (BASELINE_CPP_CONFIG, "baseline_cpp", "mnist_linear_baseline_cpp_seed0", "cpp_kernel"),
    ):
        config = load_and_validate_config(path)
        assert config.control.kind == kind
        assert config.experiment.name == expected_name
        assert config.experiment.device == "cuda"
        if expected_compute_level is None:
            assert config.control.compute_level is None
        else:
            assert config.control.compute_level == expected_compute_level


@pytest.mark.cuda
@pytest.mark.parametrize("family", ["mnist", "fashion", "heldout", "baseline"])
@pytest.mark.parametrize("failure", ["none", "selector", "estimator", "both"])
def test_linear_row_latch_connected_device(monkeypatch: pytest.MonkeyPatch, family: str, failure: str) -> None:
    """Check the real linear CAT callback against dense gradients and both latches."""
    path = FASHION_CONFIG if family == "fashion" else BASELINE_CPP_CONFIG if family == "baseline" else CAT_CONFIG
    config = load_and_validate_config(path)
    cat_config = replace(config.cat, compute_level="cpp_kernel") if config.cat is not None else None
    config = replace(config, cat=cat_config,
                     data=replace(config.data, batch_size=4, eval_batch_size=4, num_workers=0, pin_memory=False),
                     training=replace(config.training, max_steps=1))
    if family == "heldout":
        heldout = load_and_validate_config("configs/test-suite/heldout_linear_mnist/producer/experiment.toml")
        config = replace(config, use_case=heldout.use_case)
    factory = fashion_mnist.FashionMNISTLinear if family == "fashion" else mnist.MNISTLinear
    name = "fashion_linear" if family == "fashion" else "heldout_linear_mnist" if family == "heldout" else "linear_mnist"
    workload = mnist.build_linear_image_workload(
        config, dataset_name="FashionMNIST" if family == "fashion" else "MNIST",
        model_factory=factory, data_builder=_single_linear_image_batch, allowed_use_cases={name})
    if family == "baseline":
        control = workload.native_control
        selector, estimator = control.fatal_selector_status, control.fatal_estimator_status
        assert selector is not estimator
        native = torch.ops.CAT.linear_full_row_backward_values
        calls: list[tuple[Any, ...]] = []

        def checked_native(*args: Any) -> Any:
            """Poison the real native destination immediately before its launch."""
            calls.append(args)
            args[-1].fill_(-123.)
            return native(*args)

        monkeypatch.setattr(torch.ops.CAT, "linear_full_row_backward_values", checked_native)
        batch = workload.data_to_device(next(iter(workload.train_loader)), step=0)
        prediction = workload.forward(None, batch, step=0)
        loss = torch.nn.functional.cross_entropy(workload.model(batch[0]), batch[1])
        gradients = torch.autograd.grad(loss, tuple(workload.model.parameters()))
        dense = torch.cat(tuple(gradient.reshape(-1) for gradient in gradients))
        selector.fill_(7 if failure in ("selector", "both") else 0)
        estimator.fill_(11 if failure in ("estimator", "both") else 0)
        output = workload.acquire_exact(None, loss, step=0)
        assert calls[0][-3] is selector and calls[0][-2] is estimator
        if failure == "none":
            torch.testing.assert_close(output, dense, rtol=1e-5, atol=1e-6)
        else:
            assert torch.all(output == -123.)
        assert selector.item() == (7 if failure in ("selector", "both") else 0)
        assert estimator.item() == (11 if failure in ("estimator", "both") else 0)
        return
    cat = workload.cat_step
    selector, estimator = cat._selector.fatal_selector_status, cat._estimator.fatal_estimator_status
    assert selector is not estimator
    batch = workload.data_to_device(next(iter(workload.train_loader)), step=0)
    indices = torch.tensor([0, 7849, -1], dtype=torch.int64, device="cuda")
    count = torch.tensor(2, dtype=torch.int64, device="cuda")
    prediction = cat._call_model(batch, indices, count, 0)
    loss = cat._call_loss(prediction, batch)
    dense_loss = torch.nn.functional.cross_entropy(workload.model(batch[0]), batch[1])
    gradients = torch.autograd.grad(dense_loss, tuple(workload.model.parameters()))
    dense = torch.cat(tuple(gradient.reshape(-1) for gradient in gradients))
    output = cat._geometry.exact_values
    output.fill_(-123.)
    selector.fill_(7 if failure in ("selector", "both") else 0)
    estimator.fill_(11 if failure in ("estimator", "both") else 0)
    cat._call_exact(batch, prediction, loss, indices, count, 0)
    if failure == "none":
        torch.testing.assert_close(output[:2], dense[indices[:2]], rtol=1e-5, atol=1e-6)
    else:
        assert torch.all(output == -123.)
    assert selector.item() == (7 if failure in ("selector", "both") else 0)
    assert estimator.item() == (11 if failure in ("estimator", "both") else 0)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("config_path", "dataset_name", "model_factory", "allowed_use_cases"),
    (
        (CAT_CONFIG, "MNIST", mnist.MNISTLinear, {"linear_mnist"}),
        (FASHION_CONFIG, "FashionMNIST", fashion_mnist.FashionMNISTLinear, {"fashion_linear"}),
    ),
)
def test_dense_linear_cat_public_step_executes_real_cuda_transaction(
    config_path: Path,
    dataset_name: str,
    model_factory: Any,
    allowed_use_cases: set[str],
) -> None:
    """Dense image diagnostics must complete through the public CAT callback contract."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = load_and_validate_config(config_path)
    config = replace(
        config,
        cat=replace(config.cat, compute_level="dense"),
        training=replace(config.training, max_steps=1),
    )
    workload = mnist.build_linear_image_workload(
        config,
        dataset_name=dataset_name,
        model_factory=model_factory,
        data_builder=_single_linear_image_batch,
        allowed_use_cases=allowed_use_cases,
    )
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    runtime.step(next(iter(workload.train_loader)), global_step=0)
    assert workload.evaluator()

    assert all(parameter.grad is None for parameter in workload.model.parameters())
    assert workload.metadata["route_id"].endswith("__cat")
    assert runtime.report()["selection"]["active_coordinate_count"] > 0


@pytest.mark.cuda
def test_temporal_fill_linear_workload_constructs_with_epoch_event_capacity() -> None:
    """Temporal-fill construction passes its real loader length to recorder sizing."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = load_and_validate_config(TEMPORAL_FILL_CONFIG)
    workload = mnist.build_linear_image_workload(
        config,
        dataset_name="MNIST",
        model_factory=mnist.MNISTLinear,
        data_builder=_single_linear_image_batch,
        allowed_use_cases={"linear_mnist"},
    )

    assert workload.metadata["route_id"].endswith("__cat")
    assert workload.cat_step is not None
    report = workload.cat_step.report()
    assert report["temporal_fill_report"]["dense_exact_gradient_materialised_count"] == 0
    assert report["temporal_fill_report"]["temporal_fill_truth_firewall_passed"] is True


def test_heldout_truth_is_scored_after_an_active_only_estimator_query() -> None:
    """Held-out dormant truth remains isolated from selection, fitting, and application."""

    source = inspect.getsource(mnist.evaluate_heldout_linear_mnist)
    holdout = source[source.index("for ordinal, draw_id") :]

    assert "query = truth.index_select(0, active_prefix).contiguous()" in holdout
    assert holdout.index("estimator.estimate(") < holdout.index("truth_s = truth.index_select")
    assert "estimator.observe(" not in holdout
    assert holdout.index("truth_s = truth.index_select") < holdout.index("residual = predicted_s - truth_s")


def test_linear_mnist_parameter_map_geometry() -> None:
    config = _cat_config()
    model = mnist.MNISTLinear()
    geometry = mnist._build_linear_geometry(model, config)

    assert [entry.name for entry in geometry.entries] == [
        "linear.weight",
        "linear.bias",
    ]
    assert geometry.total_coordinates == 7850
    assert geometry.trainable_indices == tuple(range(7850))
    assert geometry.forced_indices == ()
    assert geometry.candidate_indices == tuple(range(7850))
    assert len(geometry.units) == 10
    assert all(unit.family == "linear_row" for unit in geometry.units)
    assert all(unit.coordinate_cost == 785 for unit in geometry.units)
    assert all(
        unit.native_capabilities
        == (
            "linear_full_row_backward_values",
            "linear_selected_row_backward_values",
        )
        for unit in geometry.units
    )
    assert geometry.units[0].flat_indices == tuple((*range(0, 784), 7840))
    assert geometry.units[9].flat_indices == tuple((*range(7056, 7840), 7849))


def test_linear_mnist_selected_gradient_is_classifier_adjoint_only() -> None:
    """The Linear-MNIST exact route uses only the classifier logit derivative."""

    source = inspect.getsource(mnist.linear_row_selected_gradient_reference)
    assert "_linear_input_adjoint" not in source
    assert "hidden" not in source.lower()

    inputs = torch.tensor(
        [[1.0, 2.0, -1.0], [0.5, -2.0, 3.0]], dtype=torch.float32
    )
    logits = torch.tensor(
        [[0.2, -0.4], [1.1, 0.3]], dtype=torch.float32
    )
    target = torch.tensor([0, 1], dtype=torch.int64)
    active = torch.tensor([0, 3, 6, 1], dtype=torch.int64)
    values = torch.full((active.numel(),), -7.0)

    result = mnist.linear_row_selected_gradient_reference(
        inputs,
        logits,
        target,
        active,
        torch.tensor(3, dtype=torch.int64),
        values,
    )

    dy = (logits.softmax(dim=1) - torch.nn.functional.one_hot(target, num_classes=2)) / 2.0
    expected = torch.tensor(
        [
            torch.dot(dy[:, 0], inputs[:, 0]),
            torch.dot(dy[:, 1], inputs[:, 0]),
            dy[:, 0].sum(),
            -7.0,
        ]
    )
    torch.testing.assert_close(result, expected)


def test_linear_mnist_route_ids_resolve_static_support_before_graph_construction() -> None:
    cat = _cat_config()
    baseline = load_and_validate_config(BASELINE_CONFIG)
    baseline_cpp = load_and_validate_config(BASELINE_CPP_CONFIG)
    assert cat.use_case.name == "linear_mnist"
    assert cat.use_case.protocol_id == "mnist_linear"
    assert baseline.control.kind == "baseline_torch"
    assert baseline_cpp.control.kind == "baseline_cpp"


def test_fashion_linear_route_ids_and_sgd_config() -> None:
    config = load_and_validate_config(FASHION_CONFIG)
    baseline_cpp = load_and_validate_config(FASHION_BASELINE_CPP_CONFIG)
    assert config.use_case.name == "fashion_linear"
    assert config.use_case.protocol_id == "fashion_linear"
    assert config.optimizer.rule == "sgd"
    assert config.optimizer.learning_rate == 0.0001
    assert config.training.epochs == 20
    assert config.optimizer.momentum is None
    assert baseline_cpp.control.kind == "baseline_cpp"
def test_fashion_linear_geometry_metadata_is_protocol_specific() -> None:
    fashion_config = load_and_validate_config(FASHION_CONFIG)
    fashion_map = fashion_mnist._build_fashion_geometry(
        fashion_mnist.FashionMNISTLinear(),
        fashion_config,
    )

    assert fashion_map.units[0].native_capabilities == (
        "linear_full_row_backward_values",
        "linear_selected_row_backward_values",
    )


def test_linear_optimiser_allocates_momentum_only_for_momentum() -> None:
    """The pinned linear optimiser owns only the state its configured rule uses."""
    from experiments.workloads import _reference

    for path, expected in ((BASELINE_CONFIG, True),
                           (Path("configs/test-suite/fashion_linear/baseline_torch/experiment.toml"), False)):
        config = load_and_validate_config(path)
        model = mnist.MNISTLinear()
        geometry = mnist._build_linear_geometry(model, config)
        owner, _, _ = _reference.build_dense_optimiser(model, geometry, config, _reference.optimizer_options(config))
        assert all(("momentum_buffer" in owner.state[p]) is expected for p in model.parameters())


def test_mnist_query_flops_forward_jacobi_fact(monkeypatch: pytest.MonkeyPatch) -> None:
    from cat.options import PSDOptions
    from cat.flops import lowrank_conditional_query_flops

    calls = []
    psd = PSDOptions(jitter_initial=0.1, jitter_multiplier=1.1, jitter_max=1.0)
    monkeypatch.setattr(mnist, "lowrank_conditional_query_flops",
                        lambda **kw: calls.append(kw) or lowrank_conditional_query_flops(**kw))
    monkeypatch.setattr(mnist, "lowrank_observation_projection_flops", lambda **kw: 0)
    for work in (17, 33):
        mnist._cat_estimator_sections(
            coordinate_count=10, active_coordinates=4, estimator="lowrank_diagonal", rank=2,
            runtime=SimpleNamespace(estimator=SimpleNamespace(settings={"projection_ridge": 0.0},
                                                              options=SimpleNamespace(psd=psd))),
            observe_facts={"retained_rank": 2, "projection_count": 1, "rank_truncation_step_count": 0,
                          "diagonal_projection_counts": (0,)},
            query_facts={"rescue_count": 1, "eigen_floor_rescue_count": 0, "jitter_retry_count": 1,
                         "rescue_arithmetic_flops": work, "active_diagonal_clamp_count": 0,
                         "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.1},
        )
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
    runtime = SimpleNamespace(estimator=SimpleNamespace(settings={"projection_ridge": 0.0},
                                                        options=SimpleNamespace(psd=psd)))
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
    scenarios = [
        {"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
         "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
         "conditional_variance_roundoff_clamp_count": 0, **facts}
        for facts in scenarios
    ]
    from contextlib import nullcontext
    for index, facts in enumerate(scenarios):
        if index == 3:
            runtime.estimator.options.psd = None
        with pytest.raises(ValueError) if index >= 2 else nullcontext():
            mnist._cat_estimator_sections(
                coordinate_count=10, active_coordinates=4, estimator="lowrank_diagonal", rank=2,
                runtime=runtime,
                observe_facts={"retained_rank": 2, "projection_count": 1, "rank_truncation_step_count": 0,
                               "diagonal_projection_counts": (0,)},
                query_facts=facts,
            )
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


def test_mnist_query_flops_uses_config_when_runtime_is_absent() -> None:
    """The provider can account for CAT sections from validated config alone."""
    config = load_and_validate_config(CAT_CONFIG)
    estimate, observe = mnist._cat_estimator_sections(
        config=config,
        coordinate_count=10,
        active_coordinates=4,
        estimator="lowrank_diagonal",
        rank=2,
        runtime=None,
        observe_facts={"retained_rank": 2, "projection_count": 1,
                       "rank_truncation_step_count": 0, "diagonal_projection_counts": (0,)},
        query_facts={"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
                     "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
                     "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0},
    )
    assert estimate > 0
    assert observe > 0


def test_mnist_linear_provider_forwards_accepted_jitter_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """The linear provider forwards the resolved policy and accepted query fact."""

    config = load_and_validate_config(CAT_CONFIG)
    options = mnist.estimator_options(config)
    calls = []
    monkeypatch.setattr(mnist, "complete_linear_step_flops", lambda **kw: calls.append(kw) or
                        mnist.build_step_flops(operation_flops={}, operation_sections={}, physical_norm_flops=0))
    runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda step: False),
                              estimator=SimpleNamespace(options=options))
    observe = {"retained_rank": 1, "projection_count": 1, "rank_truncation_step_count": 0,
               "diagonal_projection_counts": (0,)}
    query = {"rescue_count": 1, "eigen_floor_rescue_count": 0, "jitter_retry_count": 1,
             "rescue_arithmetic_flops": 17, "active_diagonal_clamp_count": 0,
             "conditional_variance_roundoff_clamp_count": 0,
             "psd_jitter_used_last": options.psd.jitter_initial}
    diagnostics = SimpleNamespace(active_count_device=3, dormant_count_device=3,
                                  selected_unit_ids=("linear:linear_row:0",),
                                  lre_observe_facts=observe)
    selection = SimpleNamespace(diagnostics=diagnostics)
    estimate = SimpleNamespace(lre_query_facts=query)
    model = SimpleNamespace(linear=SimpleNamespace(in_features=3, out_features=2, bias=None))
    ledger = mnist._linear_image_flop_provider(config=config, model=model, coordinate_count=6,
                                      unit_ids=("linear:linear_row:0", "linear:linear_row:1"),
                                      step=0, examples=1, runtime=runtime, selection=selection,
                                      estimate=estimate)
    assert len(calls) == 1
    assert calls[0]["active_rows"] == 1
    assert calls[0]["lowrank_retained_rank"] == observe["retained_rank"]
    assert calls[0]["lowrank_projection_count"] == observe["projection_count"]
    assert calls[0]["lowrank_rank_truncation_step_count"] == observe["rank_truncation_step_count"]
    assert calls[0]["lowrank_diagonal_projection_counts"] == observe["diagonal_projection_counts"]
    assert all(calls[0]["lowrank_query_facts"][key] == value for key, value in query.items())
    assert calls[0]["lowrank_psd_options"] == options.psd
    assert calls[0]["lowrank_query_facts"]["psd_jitter_used_last"] == options.psd.jitter_initial
    assert ledger.operation_flops["linear_softmax_recomputation"] == 7
    assert ledger.operation_sections["linear_softmax_recomputation"] == "exact_values"
    assert ledger.physical_norm_flops == 0


def test_mnist_query_flop_requests_forward_runtime_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """The MNIST provider forwards every estimator query flag from runtime settings."""

    calls: list[dict[str, object]] = []

    def query_spy(**kwargs: object) -> int:
        calls.append(kwargs)
        return 17

    observe_calls: list[dict[str, object]] = []

    def observe_spy(**kwargs: object) -> int:
        observe_calls.append(kwargs)
        return 19

    monkeypatch.setattr(mnist, "lowrank_conditional_query_flops", query_spy)
    monkeypatch.setattr(mnist, "lowrank_observation_projection_flops", observe_spy)
    runtime = SimpleNamespace(estimator=SimpleNamespace(settings={
        "write_conditional_variance": True,
        "write_conditional_trace": True,
        "write_unconditional_variance": True,
        "write_unconditional_trace": True,
        "write_rb_gain": True,
        "projection_ridge": 0.0,
    }))
    mnist._cat_estimator_sections(
        geometry=SimpleNamespace(total_coordinates=10),
        active_coordinates=4,
        estimator="lowrank_diagonal",
        rank=2,
        runtime=runtime,
        observe_facts={"retained_rank": 2, "signed_core_input_width": 5, "projection_count": 1,
                       "rank_truncation_step_count": 0, "rescue_eigendecomposition_count": 0,
                       "rescue_retry_count": 0, "diagonal_projection_counts": (0,)},
        query_facts={"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
                     "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
                     "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0},
        update_rule="conditional_adam",
    )
    assert calls == [{"active": 4, "dormant": 6, "rank": 2, "request_mean": True,
                      "request_conditional_variance": True, "request_conditional_trace": True,
                      "request_unconditional_norm": True, "request_unconditional_trace": True,
                      "request_gain": True, "projection_ridge": False,
                      "rescue_count": 0, "eigen_floor_rescue_count": 0,
                      "jitter_retry_count": 0, "rescue_arithmetic_flops": 0,
                      "psd_jitter_used_last": 0.0, "jitter_initial": None,
                      "jitter_multiplier": None, "jitter_max": None, "active_diagonal_clamp_count": 0,
                      "conditional_variance_roundoff_clamp_count": 0}]
    assert observe_calls[0]["retained_rank"] == 2
    assert "signed_core_input_width" not in observe_calls[0]

    runtime.estimator.settings["write_conditional_variance"] = False
    mnist._cat_estimator_sections(
        geometry=SimpleNamespace(total_coordinates=10),
        active_coordinates=4,
        estimator="lowrank_diagonal",
        rank=2,
        runtime=runtime,
        observe_facts={"retained_rank": 2, "projection_count": 1, "rank_truncation_step_count": 0,
                       "diagonal_projection_counts": (0,)},
        query_facts={"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
                     "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
                     "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0},
        update_rule="conditional_adam",
    )
    assert calls[1]["request_conditional_variance"] is True
    mnist._cat_estimator_sections(
        geometry=SimpleNamespace(total_coordinates=4),
        active_coordinates=4,
        estimator="lowrank_diagonal",
        rank=2,
        runtime=runtime,
        observe_facts={"retained_rank": 2, "projection_count": 1, "rank_truncation_step_count": 0,
                       "diagonal_projection_counts": (0,)},
        query_facts={"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
                     "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
                     "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0},
        update_rule="conditional_adam",
    )
    assert calls[2]["request_conditional_variance"] is False


def _assert_checkpoint_evidence(result_dir: Path, schedule: Mapping[int, str]) -> None:
    """Check that each scheduled step has a snapshot and a metric row."""

    if not schedule:
        assert not (result_dir / "snapshots" / "index.json").exists()
        return
    index = json.loads((result_dir / "snapshots" / "index.json").read_text(encoding="utf-8"))
    snapshots = {(row["completed_optimizer_steps"], row["checkpoint_id"]) for row in index["snapshots"]}
    metrics = [json.loads(line) for line in (result_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    checkpoints = [
        (row["completed_global_step"], row["checkpoint_id"])
        for row in metrics
        if row.get("row_type") == "checkpoint" and row.get("checkpoint_id") is not None
    ]
    assert snapshots == set(schedule.items())
    assert len(checkpoints) == len(schedule)
    assert set(checkpoints) == set(schedule.items())


def test_checkpoint_evidence_selects_scheduled_checkpoint_rows(tmp_path: Path) -> None:
    """Match scheduled rows and reject missing, duplicate or unexpected checkpoints."""

    schedule = {1: "epoch_1", 3: "epoch_2"}
    snapshots = [
        {"completed_optimizer_steps": step, "checkpoint_id": name}
        for step, name in schedule.items()
    ]
    snapshot_dir = tmp_path / "snapshots"
    snapshot_dir.mkdir()
    (snapshot_dir / "index.json").write_text(json.dumps({"snapshots": snapshots}), encoding="utf-8")
    scheduled = [
        {"row_type": "checkpoint", "completed_global_step": step, "checkpoint_id": name}
        for step, name in schedule.items()
    ]
    other = [
        {"row_type": "estimator_health", "completed_global_step": 3, "checkpoint_id": None},
        {"row_type": "checkpoint", "completed_global_step": 3},
        {"row_type": "terminal", "completed_global_step": 3, "checkpoint_id": "ignored"},
    ]
    metrics_path = tmp_path / "metrics.jsonl"
    def write_rows(rows: list[dict[str, Any]]) -> None:
        """Write one metric stream for the current assertion."""
        metrics_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    write_rows(scheduled + other)
    _assert_checkpoint_evidence(tmp_path, schedule)
    for rows in (scheduled[:1], scheduled + [scheduled[0]], scheduled + [
        {"row_type": "checkpoint", "completed_global_step": 4, "checkpoint_id": "epoch_3"}
    ]):
        write_rows(rows + other)
        with pytest.raises(AssertionError):
            _assert_checkpoint_evidence(tmp_path, schedule)


@pytest.mark.cuda
def test_linear_mnist_routes_warmup_through_guarded_sparse_descriptors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")

    config = _shortened_cat_config(max_steps=3, warmup_steps=2)
    assert config.data is not None
    batch_size = int(config.data.batch_size)
    batch = (
        torch.randn((batch_size, 1, 28, 28), dtype=torch.float32),
        torch.arange(batch_size, dtype=torch.int64) % 10,
    )
    from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader
    monkeypatch.setattr(mnist, "build_mnist_data", lambda _: (VerifiedTestLoader([batch, batch, batch]), [batch]))

    calls: list[tuple[str, int]] = []
    original_full_active = SGDOptimiser._apply_full_active_exact
    original_sparse = SGDOptimiser.apply_global_native_indexed

    def spy_full_active(  # noqa: ANN001
        self,
        values,
        *,
        completed_optimizer_steps,
        planned_optimizer_steps,
    ):
        calls.append(("full", int(completed_optimizer_steps)))
        return original_full_active(
            self,
            values,
            completed_optimizer_steps=completed_optimizer_steps,
            planned_optimizer_steps=planned_optimizer_steps,
        )

    def spy_sparse(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        calls.append(("sparse", int(self._require_logical_step().completed_optimizer_steps)))
        return original_sparse(self, *args, **kwargs)

    monkeypatch.setattr(SGDOptimiser, "_apply_full_active_exact", spy_full_active)
    monkeypatch.setattr(SGDOptimiser, "apply_global_native_indexed", spy_sparse)

    result_dir = Path("temp/ws001_p001o_tests/linear_warmup_routing") / uuid.uuid4().hex
    def recorder_factory(workload: Any) -> UnifiedMeasurements:
        return UnifiedMeasurements(
            result_dir,
            event_capacity=int(config.training.max_steps),
            config=config,
            workload=workload,
        )

    workload = mnist.build_mnist_workload(config, recorder_factory=recorder_factory)
    runtime = workload.metadata["cat_runtime"]
    recorder = workload.cat_step._recorder
    assert runtime is not None
    metadata = _terminal_metadata(config, result_dir)

    run_training(
        workload=workload,
        batches=itertools.islice(workload.train_loader, 3),
        recorder=recorder,
        runtime=runtime,
        terminal_metadata=metadata,
        snapshot_after_steps=workload.snapshot_after_steps,
        snapshot_writer=workload.snapshot_writer,
    )

    _assert_checkpoint_evidence(result_dir, workload.snapshot_after_steps)
    assert [step for kind, step in calls if kind == "full"] == []
    assert {step for kind, step in calls if kind == "sparse"} == {0, 1, 2}


def test_linear_mnist_sparse_route_static_guard() -> None:
    acquire_source = inspect.getsource(mnist.build_linear_image_workload)

    assert "linear_selected_row_backward_values" in acquire_source
    assert "loss_value.backward()" in acquire_source
    assert "if not cat_enabled and not baseline_cpp" in acquire_source
    assert "_linear_cat_update_state" not in acquire_source
    native = acquire_source.split('        else:\n            torch.ops.CAT.linear_selected_row_backward_values(', 1)[1].split('    cat_step = None', 1)[0]
    provenance = acquire_source.split('    if cat_step is not None:\n', 1)[1].split('    return Workload(', 1)[0]

    def assert_cat_ownership(native_route: str, provenance_route: str) -> None:
        """Reject dense native acquisition and an independent CAT optimiser owner."""
        assert '.backward(' not in native_route
        assert 'optimizer_applier' not in native_route
        cat_provenance = provenance_route.split('    elif baseline_cpp:', 1)[0]
        assert 'state["cat_optimiser"]' in cat_provenance
        assert 'optimizer_applier' not in cat_provenance
        assert '_model_pinned_provenance' in provenance_route

    assert_cat_ownership(native, provenance)
    with pytest.raises(AssertionError):
        assert_cat_ownership(native + '\nloss_value.backward()', provenance)
    with pytest.raises(AssertionError):
        assert_cat_ownership(native + '\noptimizer_applier()', provenance)


def test_heldout_capacity_index_buffers_preserve_counted_prefixes() -> None:
    active_set = {
        "active_indices": (0, 2),
        "dormant_indices": (1, 3, 4),
    }

    active_indices, active_count, dormant_indices, dormant_count, active_prefix, dormant_prefix = (
        mnist._heldout_capacity_index_buffers(active_set, 5, device="cpu")
    )

    assert active_indices.numel() == 5
    assert dormant_indices.numel() == 5
    assert int(active_count.item()) == 2
    assert int(dormant_count.item()) == 3
    assert active_indices[: int(active_count.item())].tolist() == [0, 2]
    assert dormant_indices[: int(dormant_count.item())].tolist() == [1, 3, 4]
    assert active_prefix.tolist() == [0, 2]
    assert dormant_prefix.tolist() == [1, 3, 4]


def test_real_mnist_data_gate_requires_prepared_manifest() -> None:
    config = _cat_config()
    assert config.data is not None
    manifest = Path(config.data.prepared_manifest)
    if manifest.is_file():
        train_loader, eval_loader = mnist.build_mnist_data(config)
        assert len(train_loader.dataset) == 60_000
        assert len(eval_loader.dataset) == 10_000
        assert train_loader.worker_init_fn is None
    else:
        with pytest.raises(FileNotFoundError, match="Prepared real MNIST manifest"):
            mnist.build_mnist_data(config)


def test_linear_image_seed_derivation_uses_closed_domains() -> None:
    assert mnist._derive_linear_image_seed(0, "dataloader_order", 0) == derive_seed(
        0,
        "dataloader_order",
        0,
    )
    assert mnist._derive_linear_image_seed(123, "dataloader_order", 5) == derive_seed(
        123,
        "dataloader_order",
        5,
    )
    assert mnist._derive_linear_image_seed(123, "dataloader_order", 5) != 123 + 5


@pytest.mark.parametrize(
    ("builder", "dataset_name"),
    [
        (mnist.build_mnist_data, "MNIST"),
        (fashion_mnist.build_fashion_mnist_data, "FashionMNIST"),
    ],
)
def test_linear_image_loaders_use_pre_sr_drop_last_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    builder: Any,
    dataset_name: str,
) -> None:
    from tests.experiments.test_vision_loaded_data_identity import _prepared
    _prepared(tmp_path, dataset_name)

    class FakeDataset:
        classes = [str(index) for index in range(10)]

        def __init__(self, *, root: str, train: bool, transform: Any, download: bool) -> None:
            del root, transform, download
            self.train = bool(train)
            self.data = torch.zeros((len(self), 28, 28), dtype=torch.uint8)
            self.targets = torch.zeros(len(self), dtype=torch.int64)

        def __len__(self) -> int:
            return 60_000 if self.train else 10_000

    class FakeDataLoader:
        def __init__(self, dataset: Any, **kwargs: Any) -> None:
            self.dataset = dataset
            self.drop_last = kwargs["drop_last"]

    fake_torchvision = SimpleNamespace(
        datasets=SimpleNamespace(MNIST=FakeDataset, FashionMNIST=FakeDataset),
        transforms=SimpleNamespace(ToTensor=lambda: object()),
    )
    monkeypatch.setitem(sys.modules, "torchvision", fake_torchvision)
    monkeypatch.setattr(torch.utils.data, "DataLoader", FakeDataLoader)

    config = SimpleNamespace(
        experiment=SimpleNamespace(seed=0),
        use_case=UseCaseConfig(
            name="linear_mnist" if dataset_name == "MNIST" else "fashion_linear",
            protocol_id="mnist_linear" if dataset_name == "MNIST" else "fashion_linear",
        ),
        data=DataConfig(
            dataset=dataset_name,
            root=str(tmp_path),
            prepared_manifest=str(tmp_path / "manifest.json"),
            batch_size=256,
            eval_batch_size=512,
            num_workers=0,
            pin_memory=False,
        ),
        reproducibility=SimpleNamespace(deterministic_dataloader=True),
    )

    train_loader, eval_loader = builder(config)

    assert len(train_loader.dataset) == 60_000
    assert len(eval_loader.dataset) == 10_000
    assert train_loader.drop_last is False
    assert eval_loader.drop_last is False


def test_linear_mnist_evaluate_zero_means_full_validation() -> None:
    model = mnist.MNISTLinear()
    model.train()
    loader = [
        (
            torch.zeros((2, 1, 28, 28), dtype=torch.float32),
            torch.tensor([0, 1], dtype=torch.int64),
        )
    ]

    metrics = mnist._evaluate(model, loader=loader, max_batches=0)

    assert set(metrics) == {"validation_accuracy", "validation_cross_entropy"}
    assert metrics["validation_cross_entropy"] > 0.0
    assert model.training


def test_linear_mnist_evaluate_rejects_empty_loader_when_validation_requested() -> None:
    with pytest.raises(CATConfigurationError, match="Evaluation loader produced no MNIST samples"):
        mnist._evaluate(mnist.MNISTLinear(), loader=[], max_batches=1)


def test_linear_mnist_evaluate_rejects_negative_validation_max_batches() -> None:
    with pytest.raises(CATConfigurationError, match="validation_max_batches must be non-negative"):
        mnist._evaluate(mnist.MNISTLinear(), loader=[], max_batches=-1)


@pytest.mark.cuda
def test_linear_mnist_direct_compact_order_parity_zero_count_poison_suffix_and_none(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")

    config = _shortened_cat_config(max_steps=1, warmup_steps=2)
    batch = (
        torch.randn((4, 1, 28, 28), dtype=torch.float32),
        torch.tensor([0, 1, 2, 3], dtype=torch.int64),
    )
    from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader
    monkeypatch.setattr(mnist, "build_mnist_data", lambda _: (VerifiedTestLoader([batch]), [batch]))

    def _forbidden_backward(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        raise AssertionError("CAT acquisition must not call dense Tensor.backward")

    monkeypatch.setattr(torch.Tensor, "backward", _forbidden_backward, raising=False)
    result_dir = Path("temp/ws005_outputs/p038_protocol_smoke") / uuid.uuid4().hex
    def recorder_factory(workload: Any) -> UnifiedMeasurements:
        return UnifiedMeasurements(
            result_dir,
            event_capacity=int(config.training.max_steps),
            config=config,
            workload=workload,
        )

    workload = mnist.build_mnist_workload(config, recorder_factory=recorder_factory)
    runtime = workload.metadata["cat_runtime"]
    recorder = workload.cat_step._recorder
    metadata = _terminal_metadata(config, recorder.result_dir)
    run_training(
        workload=workload,
        batches=itertools.islice(workload.train_loader, 1),
        recorder=recorder,
        runtime=runtime,
        terminal_metadata=metadata,
        snapshot_after_steps=workload.snapshot_after_steps,
        snapshot_writer=workload.snapshot_writer,
    )

    _assert_checkpoint_evidence(recorder.result_dir, workload.snapshot_after_steps)
    assert runtime is not None
    assert workload.metadata["route_id"].startswith("mnist_linear__")
    selection, _ = runtime._submitted_state()
    assert selection.active_indices.numel() == 7850
    assert int(runtime._selector.active_count_device.detach().cpu()) > 0


def test_linear_exact_callback_has_no_staging_copy() -> None:
    source = inspect.getsource(mnist.build_linear_image_workload)
    assert "exact_workspace" not in source
    assert "exact_out.copy_" not in source


@pytest.mark.cuda
def test_linear_mnist_direct_ordinary_trajectory_marks_unqualified_time_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")

    config = _shortened_baseline_config(max_steps=2)
    assert config.data is not None
    batch_size = int(config.data.batch_size)
    batch = (
        torch.randn((batch_size, 1, 28, 28), dtype=torch.float32),
        torch.arange(batch_size, dtype=torch.int64) % 10,
    )
    from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader
    monkeypatch.setattr(mnist, "build_mnist_data", lambda _: (VerifiedTestLoader([batch, batch]), [batch]))
    workload = mnist.build_mnist_workload(config)
    runtime = workload.metadata["cat_runtime"]
    assert runtime is None

    result_dir = Path("temp/ws005_outputs/p038_linear_mnist_direct") / uuid.uuid4().hex
    recorder = UnifiedMeasurements(
        result_dir,
        event_capacity=int(config.training.max_steps),
        config=config,
        workload=workload,
    )
    metadata = _terminal_metadata(config, result_dir)
    run_training(
        workload=workload,
        batches=itertools.islice(workload.train_loader, int(config.training.max_steps)),
        recorder=recorder,
        runtime=runtime,
        terminal_metadata=metadata,
        snapshot_after_steps=workload.snapshot_after_steps,
        snapshot_writer=workload.snapshot_writer,
    )

    _assert_checkpoint_evidence(result_dir, workload.snapshot_after_steps)
    expected = {*ordinary_required_artifacts(), "provenance.json"}
    assert expected <= {
        path.relative_to(result_dir).as_posix() for path in result_dir.rglob("*") if path.is_file()
    }
    status = load_ordinary_status(result_dir)
    assert status.state == "completed"
    assert status.completed_global_step == int(config.training.max_steps) - 1
    summary = json.loads((result_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["checks"]["wall_time"]["state"] == "ok"
    assert summary["checks"]["gpu_time"]["state"] == "ok"
    assert not (result_dir / "timing").exists()


def _shortened_cat_config(*, max_steps: int, warmup_steps: int) -> Any:
    config = _cat_config()
    training = replace(config.training, max_steps=max_steps)
    cat = replace(config.cat, warmup_steps=warmup_steps)
    raw = dict(config.raw)
    raw_training = dict(raw["training"])
    raw_training["max_steps"] = max_steps
    raw_cat = dict(raw["CAT"])
    raw_cat["warmup_steps"] = warmup_steps
    raw["training"] = raw_training
    raw["CAT"] = raw_cat
    return replace(config, training=training, cat=cat, raw=raw)


def _shortened_baseline_config(*, max_steps: int) -> Any:
    config = load_and_validate_config(BASELINE_CONFIG)
    training = replace(config.training, max_steps=max_steps)
    raw = dict(config.raw)
    raw_training = dict(raw["training"])
    raw_training["max_steps"] = max_steps
    raw["training"] = raw_training
    return replace(config, training=training, raw=raw)


@pytest.mark.cuda
def test_ws007_real_mnist_baseline_measurement_preserves_32_updates(tmp_path: Path) -> None:
    """Real MNIST updates agree with direct execution and measured sections reconcile."""
    assert torch.cuda.is_available()
    config = _shortened_baseline_config(max_steps=32)
    measured = mnist.build_mnist_workload(config)
    direct = mnist.build_mnist_workload(config)
    assert measured.metadata["cat_runtime"] is None
    assert direct.metadata["cat_runtime"] is None
    initial = {name: value.detach().clone() for name, value in measured.model.state_dict().items()}
    direct.model.load_state_dict(initial)
    batches = list(itertools.islice(measured.train_loader, 32))
    assert len(batches) == 32
    recorder = UnifiedMeasurements(tmp_path, event_capacity=32, config=config, workload=measured)
    result = run_training(
                        workload=measured, batches=batches, recorder=recorder,
                        terminal_metadata=_terminal_metadata(config, tmp_path),
                        snapshot_after_steps=measured.snapshot_after_steps,
                        snapshot_writer=measured.snapshot_writer,
                        )

    _assert_checkpoint_evidence(tmp_path, measured.snapshot_after_steps)
    for step, batch in enumerate(batches):
        moved = direct.data_to_device(batch, step=step)
        prediction = direct.forward(None, moved, step=step)
        loss = direct.loss(prediction, moved, step=step)
        exact = direct.acquire_exact(None, loss, step=step)
        direct.prepare_optimizer_state(None, exact, None, step=step)
        direct.apply_update(None, exact, None, step=step)

    torch.cuda.synchronize()
    assert torch.isfinite(result["loss"])
    torch.testing.assert_close(result["loss"], loss, rtol=0.0, atol=0.0)
    assert any(not torch.equal(value, initial[name]) for name, value in measured.model.state_dict().items())
    for name, value in measured.model.state_dict().items():
        torch.testing.assert_close(value, direct.model.state_dict()[name], rtol=0.0, atol=0.0)
    rows = [json.loads(line) for line in (tmp_path / "steps.jsonl").read_text().splitlines()]
    assert len(rows) == 32
    assert all(row["section_sum_reconciles"] for row in rows)
    assert all(row["step_gpu_ms"] > 0.0 for row in rows)
    assert recorder._completed_examples == sum(batch[0].shape[0] for batch in batches)


def _terminal_metadata(config: Any, result_dir: Path) -> OrdinaryTerminalMetadata:
    resolved = serialize_resolved_toml_utf8(config.raw)
    digest = sha256_bytes(resolved)
    status = initial_ordinary_status()
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / "resolved.toml").write_bytes(resolved)
    return OrdinaryTerminalMetadata(
        status=status,
        seed=config.experiment.seed,
        device=config.experiment.device,
        provenance={
            "format_version": "cat_provenance_v1",
            "source_config": config.source_config.as_posix(),
            "resolved_toml_sha256": digest,
            "execution_identity": {"test": "p038_linear_mnist_direct"},
        },
    )
def test_host_lre_realised_mnist_observation_and_missing_query(monkeypatch: pytest.MonkeyPatch) -> None:
    """MNIST uses factual first-observation and query counts."""
    from cat.flops import LowRankFlopFactError
    observe = {"retained_rank": 0, "projection_count": 1, "rank_truncation_step_count": 0,
               "diagonal_projection_counts": (0,)}
    query = {"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
             "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
             "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0}
    runtime = SimpleNamespace(estimator=SimpleNamespace(settings={"projection_ridge": 0.0}))
    args = dict(coordinate_count=10, active_coordinates=4, estimator="lowrank_diagonal",
                rank=2, runtime=runtime, observe_facts=observe, query_facts=query)
    zero = mnist._cat_estimator_sections(**args)
    args["observe_facts"] = {**observe, "diagonal_projection_counts": (3,)}
    assert mnist._cat_estimator_sections(**args)[1] - zero[1] == 6
    args["query_facts"] = {}
    with pytest.raises(LowRankFlopFactError):
        mnist._cat_estimator_sections(**args)
    args["query_facts"] = {**query, "jitter_retry_count": "bad"}
    with pytest.raises(LowRankFlopFactError):
        mnist._cat_estimator_sections(**args)
    from cat.common import CATConfigurationError
    args["query_facts"] = query
    args["runtime"] = SimpleNamespace(estimator=SimpleNamespace(settings={}))
    with pytest.raises(CATConfigurationError):
        mnist._cat_estimator_sections(**args)
    args["runtime"] = runtime
    def broken(**kwargs: object) -> int:
        raise RuntimeError("device evidence unavailable")
    monkeypatch.setattr(mnist, "lowrank_conditional_query_flops", broken)
    with pytest.raises(RuntimeError, match="device evidence unavailable"):
        mnist._cat_estimator_sections(**args)



def test_host_lre_realised_mnist_invalid_observation_is_factual() -> None:
    from cat.flops import LowRankFlopFactError

    payload = SimpleNamespace(lre_observe_facts={"projection_count": "bad"}, projection_count="bad")
    with pytest.raises(LowRankFlopFactError):
        mnist._lre_observe_facts(estimate=payload, selection=None)
