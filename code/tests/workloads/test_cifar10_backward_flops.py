"""CPU checks for mandatory CIFAR backward arithmetic."""

from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace

import pytest
import torch

from cat.flops import PartialStepFlops, StepFlops
from cat.selectors.base import resolve_coordinate_budget
from experiments.config import load_and_validate_config
from experiments.workloads import cifar10


@pytest.fixture
def _missing_activity_host_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject network, subprocess and native loading during the host provider checks."""
    import socket
    import subprocess

    def denied(*args: object, **kwargs: object) -> None:
        """Fail when a host provider check reaches an unsafe operation."""
        raise AssertionError("host provider check forbids network, subprocess and native loading")

    monkeypatch.setattr(subprocess, "Popen", denied)
    monkeypatch.setattr(subprocess, "run", denied)
    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)
    monkeypatch.setattr(socket, "create_connection", denied)
    monkeypatch.setattr(cifar10, "ensure_lowrank_extension_loaded", denied)
    monkeypatch.setattr(cifar10, "require_registered_ops", denied)


@pytest.mark.parametrize(
    ("path", "extension", "blocks"),
    [
        ("configs/test-suite/cifar10_resnet18/baseline_torch/experiment.toml", None, (2, 2, 2, 2)),
        ("configs/test-suite/cifar10_resnet18/baseline_cpp/experiment.toml", None, (2, 2, 2, 2)),
        ("configs/paper-suite/cifar10_kd/teacher_prerequisite/seed0/experiment.toml",
         "teacher_prerequisite", (3, 4, 6, 3)),
    ],
)
@pytest.mark.parametrize("batch", [1, 2])
def test_dense_backward_includes_mandatory_graph_arithmetic(
        path: str, extension: str | None, blocks: tuple[int, ...], batch: int,
        ) -> None:
    """Dense exact values include every convolution gradient and input adjoint."""
    config = load_and_validate_config(Path(path))
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=100, unit_ids=(), extension=extension,
        step=0, examples=batch, runtime=None, selection=None, estimate=None,
        flop_facts={"coupled_active_coordinates": 100, "coupled_dormant_coordinates": 0,
                    "decoupled_coordinates": 0},
    )
    # SPEC 2.24.2 counts each convolution weight gradient and input adjoint
    # as its forward multiply-pair count. The input image needs no adjoint.
    stem_weight = 2 * batch * 64 * 32 * 32 * 3 * 3 * 3
    mandatory = stem_weight + 2 * batch * 512 * 10 * 2 + 10 * max(batch - 1, 0)
    mandatory += 2 * batch * 10
    for stage, (cin, cout, side) in enumerate(((64, 64, 32), (64, 128, 16),
                                               (128, 256, 8), (256, 512, 4))):
        for block in range(blocks[stage]):
            in_channels = cin if block == 0 else cout
            conv1 = 2 * batch * cout * side * side * in_channels * 9
            conv2 = 2 * batch * cout * side * side * cout * 9
            mandatory += 2 * (conv1 + conv2)
            if stage and block == 0:
                mandatory += 2 * (2 * batch * cout * side * side * in_channels)
    assert isinstance(ledger, StepFlops)
    assert ledger.section_flops["exact_values"] is not None
    known = sum(value for name, value in ledger.operation_flops.items()
                if ledger.operation_sections[name] == "exact_values")
    assert known >= mandatory


@pytest.mark.parametrize("batch", [1, 2])
def test_cifar_backward_known_and_unknown_components(batch: int) -> None:
    """Retain fixed stem, classifier and BatchNorm input-adjoint work."""
    config = load_and_validate_config(Path("configs/test-suite/cifar10_resnet18/baseline_torch/experiment.toml"))
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=100, unit_ids=(), extension=None,
        step=0, examples=batch, runtime=None, selection=None, estimate=None,
    )
    assert isinstance(ledger, StepFlops)
    assert ledger.operation_flops["cifar_stem_weight_gradient"] == 2 * batch * 64 * 32 * 32 * 3 * 9
    assert ledger.operation_flops["cifar_classifier_input_adjoint"] == 2 * batch * 512 * 10
    assert ledger.section_flops["exact_values"] is not None
    assert ledger.operation_flops["cifar_batchnorm_input_adjoint"] > 0


def test_cifar_cat_missing_selection_keeps_independent_work(_missing_activity_host_guard: None) -> None:
    """Missing realised activity cannot become a full CAT selection."""
    config = load_and_validate_config(Path(
        "configs/paper-suite/cifar10_resnet18/lr_0p1_cat_ar0p1_lre_random_parameter_cpp/seed0/experiment.toml"
    ))
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=100, unit_ids=("residual_block:stage1:1",),
        extension=None, step=0, examples=1, runtime=SimpleNamespace(), selection=None, estimate=None,
    )
    missing = {name for name, _, _ in ledger.missing_components}
    assert "cifar_selection_membership" in missing
    assert "cifar_active_count" in missing
    assert "cifar_resnet_selected_gradient" not in ledger.operation_flops
    assert "cifar_resnet_estimator_query" not in ledger.operation_flops
    assert "cifar_resnet_exact_unscale_and_packing" not in ledger.operation_flops
    assert ledger.section_flops["prepare_exact_values"] is None
    assert ledger.operation_flops["cifar_stem_weight_gradient"] > 0


@pytest.mark.parametrize("case", ["selection", "diagnostics", "missing_count", "zero"])
@pytest.mark.parametrize("closure", ["gradient", "parameter"])
@pytest.mark.parametrize(("source", "extension"), [
    ("cifar10_resnet18/lr_1_cat_ar0p1_zero_random_gradient_cpp", None),
    ("cifar10_kd/kd_cat_ar0p1_zero_random_gradient_cpp", "knowledge_distillation"),
    ("cifar10_loss_sampling/loss_prioritised_sampler_cat_ar0p1_zero_random_gradient_cpp", "loss_sampling"),
])
def test_cifar_missing_selection_packing_unknown(case: str, closure: str,
                                                  source: str, extension: str | None,
                                                  _missing_activity_host_guard: None) -> None:
    """Distinguish an unavailable active count from an observed zero."""
    config = load_and_validate_config(Path(f"configs/paper-suite/{source}/seed0/experiment.toml"))
    config = replace(config, cat=replace(config.cat, closure=closure))
    selection = (None if case == "selection" else SimpleNamespace(
        diagnostics=None if case == "diagnostics" else SimpleNamespace(
            active_count_device=0 if case == "zero" else None)))
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=100, unit_ids=("basic_block:stage1:1",),
        extension=extension, step=0, examples=1,
        runtime=SimpleNamespace(estimator=SimpleNamespace(options=SimpleNamespace(name="zero"))),
        selection=selection, estimate=None,
    )
    name = "cifar_resnet_exact_unscale_and_packing"
    if case != "zero":
        assert name not in ledger.operation_flops
        assert ledger.section_flops["prepare_exact_values"] is None
        assert any(section == "prepare_exact_values" for _, section, _ in ledger.missing_components)
    else:
        assert ledger.operation_flops[name] == 0
    assert ledger.operation_flops["cifar_stem_weight_gradient"] > 0
    if extension == "knowledge_distillation":
        assert ledger.operation_flops["cifar_resnet34_teacher_forward"] > 0
    elif extension == "loss_sampling":
        assert ledger.operation_flops["cifar_sample_weight_loss"] > 0


@pytest.mark.parametrize("active", [50, 100])
def test_cifar_cat_count_without_membership(active: int, _missing_activity_host_guard: None) -> None:
    """An observed count does not establish selector membership."""
    config = load_and_validate_config(Path(
        "configs/paper-suite/cifar10_resnet18/lr_1_cat_ar0p1_zero_random_gradient_cpp/seed0/experiment.toml"
    ))
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=100, unit_ids=("basic_block:stage1:1",),
        extension=None, step=0, examples=1,
        runtime=SimpleNamespace(estimator=SimpleNamespace(options=SimpleNamespace(name="zero"))),
        selection=SimpleNamespace(diagnostics=SimpleNamespace(active_count_device=active)), estimate=None,
    )
    assert "cifar_resnet_selected_gradient" not in ledger.operation_flops
    assert any(name == "cifar_selection_membership" for name, _, _ in ledger.missing_components)
    assert ledger.operation_flops["cifar_resnet_exact_unscale_and_packing"] == 0


def test_cifar_observed_empty_membership_is_known(_missing_activity_host_guard: None) -> None:
    """An observed empty membership is distinct from unavailable membership."""
    config = load_and_validate_config(Path(
        "configs/paper-suite/cifar10_resnet18/lr_1_cat_ar0p1_zero_random_gradient_cpp/seed0/experiment.toml"
    ))
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=100, unit_ids=("basic_block:stage1:1",),
        extension=None, step=0, examples=1,
        runtime=SimpleNamespace(estimator=SimpleNamespace(options=SimpleNamespace(name="zero"))),
        selection=SimpleNamespace(diagnostics=SimpleNamespace(active_count_device=0,
                                                              dormant_count_device=100,
                                                              selected_unit_ids=())), estimate=None,
    )
    assert not any(name == "cifar_selection_membership" for name, _, _ in ledger.missing_components)
    assert ledger.operation_flops["cifar_resnet_exact_unscale_and_packing"] == 0


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("stage,channels,side", [(1, 64, 32), (2, 128, 16), (3, 256, 8), (4, 512, 4)])
def test_cifar_residual_selected_identity_gradient(batch: int, stage: int, channels: int, side: int) -> None:
    """Selected identity blocks retain their own gradient work for each batch."""
    unit = f"residual_block:stage{stage}:1"
    selection = SimpleNamespace(diagnostics=SimpleNamespace(selected_unit_ids=(unit,)))
    actual = cifar10._cifar_selected_gradient_flops((unit,), selection, None, step=0, batch=batch)
    expected = 2 * batch * channels * side * side * 18 * channels
    expected += 2 * channels * (3 * batch * side * side - 2)
    assert actual == expected


def test_cifar_missing_count_keeps_selected_identity_and_unknown_sections() -> None:
    """Known membership cannot supply an unobserved active coordinate count."""
    config = load_and_validate_config(Path(
        "configs/paper-suite/cifar10_resnet18/lr_1_cat_ar0p1_zero_random_gradient_cpp/seed0/experiment.toml"
    ))
    unit = "basic_block:stage1:1"
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=100, unit_ids=(unit,), extension=None, step=0, examples=1,
        runtime=SimpleNamespace(estimator=SimpleNamespace(options=SimpleNamespace(name="zero"))),
        selection=SimpleNamespace(diagnostics=SimpleNamespace(selected_unit_ids=(unit,))), estimate=None,
    )
    assert ledger.operation_flops["cifar_resnet_selected_gradient"] > 0
    assert "cifar_resnet_exact_unscale_and_packing" not in ledger.operation_flops
    assert ledger.section_flops["prepare_exact_values"] is None
    for section in ("exact_values", "estimate_dormant", "observe_active", "optimizer_state", "apply_update"):
        assert ledger.section_flops[section] is None
        assert any(item[1] == section for item in ledger.missing_components)


@pytest.mark.parametrize("batch", [1, 2])
def test_cifar_dense_fixed_graph_adjoint_components(batch: int) -> None:
    """The known graph adjoints use the realised batch, including short batches."""
    config = load_and_validate_config(Path("configs/test-suite/cifar10_resnet18/baseline_torch/experiment.toml"))
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=100, unit_ids=(), extension=None,
        step=0, examples=batch, runtime=None, selection=None, estimate=None,
    )
    assert isinstance(ledger, StepFlops)
    assert ledger.operation_flops["cifar_classifier_input_adjoint"] == 2 * batch * 512 * 10
    assert ledger.operation_flops["cifar_pool_input_adjoint"] == batch * 512 * 4 * 4
    assert ledger.section_flops["exact_values"] is not None


@pytest.mark.parametrize("batch", [1, 2])
def test_cifar_residual_forced_gradient_components(batch: int) -> None:
    """The residual surface forces all downsampling blocks and classifier rows."""
    config = load_and_validate_config(Path(
        "configs/paper-suite/cifar10_resnet18/lr_0p1_cat_ar0p1_lre_random_parameter_cpp/seed0/experiment.toml"
    ))
    with torch.device("meta"):
        geometry = cifar10._build_cifar_geometry(cifar10.CIFAR10ResNet18(), config)
    budget = resolve_coordinate_budget(geometry, config.cat.active_ratio, config.cat.active_count)
    chosen = []
    selected_cost = 0
    for unit in geometry.units:
        if selected_cost >= budget:
            break
        chosen.append(unit)
        selected_cost += unit.coordinate_cost
    assert selected_cost >= budget
    assert selected_cost - chosen[-1].coordinate_cost < budget
    active = len(geometry.forced_indices) + selected_cost
    diagnostics = SimpleNamespace(
        active_count_device=active,
        selected_unit_ids=tuple(unit.unit_id for unit in chosen),
        lre_observe_facts={"retained_rank": 0, "projection_count": 1,
                           "rank_truncation_step_count": 0, "diagonal_projection_counts": (0,)},
        lre_query_facts={"rescue_count": 0, "eigen_floor_rescue_count": 0,
                         "jitter_retry_count": 0, "rescue_arithmetic_flops": 0,
                         "active_diagonal_clamp_count": 0,
                         "conditional_variance_roundoff_clamp_count": 0,
                         "psd_jitter_used_last": 0.0},
    )
    selection = SimpleNamespace(diagnostics=diagnostics)
    runtime = SimpleNamespace(estimator=SimpleNamespace(options=SimpleNamespace(name="lowrank_diagonal")))
    estimate = SimpleNamespace(dormant=SimpleNamespace(semantics="estimated"))
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=geometry.total_coordinates,
        unit_ids=tuple(unit.unit_id for unit in geometry.units), extension=None,
        step=config.cat.warmup_steps, examples=batch, runtime=runtime, selection=selection, estimate=estimate,
    )
    assert isinstance(ledger, PartialStepFlops)
    for stage, cin, cout, side, expected in (
            (2, 64, 128, 16, (117734656, 235470080)),
            (3, 128, 256, 8, (117586432, 235174400)),
            (4, 256, 512, 4, (117511168, 235025408))):
        formula = 2 * batch * cout * side * side * (10 * cin + 9 * cout)
        formula += 3 * cout * (3 * batch * side * side - 2)
        assert formula == expected[batch - 1]
        normalisation = 2 * batch * cout * side * side * 3
        assert ledger.operation_flops[f"cifar_forced_stage{stage}_downsample_gradient"] == formula + normalisation
    assert ledger.operation_flops["cifar_forced_classifier_gradient"] == (10240, 20490)[batch - 1]


@pytest.mark.parametrize("policy", ["uniform_sampler", "loss_prioritised_sampler"])
def test_cifar_sampling_emitted_arithmetic(policy: str) -> None:
    """Sampling keeps image arithmetic and does not invent an exact backward total."""
    config = load_and_validate_config(Path(
        f"configs/paper-suite/cifar10_loss_sampling/{policy}_baseline_torch/seed0/experiment.toml"
    ))
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=100, unit_ids=(), extension="loss_sampling",
        step=0, examples=2, runtime=None, selection=None, estimate=None,
        flop_facts={"physical_norm_flops": 202, "coupled_active_coordinates": 0,
                    "coupled_dormant_coordinates": 0, "decoupled_coordinates": 100},
    )
    assert isinstance(ledger, PartialStepFlops)
    assert ledger.operation_flops["cifar_sampling_image_arithmetic"] == 3 * 2 * 3 * 32 * 32
    assert ledger.section_flops["exact_values"] > 0


def test_cifar_sampling_descriptor_epoch_boundaries() -> None:
    """Preserve the actual descriptor order and require partial accounting."""
    plan = cifar10._EpochBatchPlan(draws_per_epoch=5, batch_size=3)
    assert list(plan) == [(0, 0, 3), (0, 3, 5)]
    assert list(plan) == [(1, 0, 3), (1, 3, 5)]
    config = load_and_validate_config(Path(
        "configs/paper-suite/cifar10_loss_sampling/loss_prioritised_sampler_baseline_torch/seed0/experiment.toml"
    ))
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=100, unit_ids=(), extension="loss_sampling",
        step=1, examples=2, runtime=None, selection=None, estimate=None,
        flop_facts={"physical_norm_flops": 202, "coupled_active_coordinates": 0,
                    "coupled_dormant_coordinates": 0, "decoupled_coordinates": 100},
    )
    assert isinstance(ledger, PartialStepFlops)


def test_cifar_sampling_descriptor_validation() -> None:
    """Check the real descriptor sequence and reject a reordered or reused plan."""
    validate = getattr(cifar10, "_validate_cifar_sampling_descriptor", None)
    assert callable(validate)
    plan = cifar10._EpochBatchPlan(draws_per_epoch=5, batch_size=3)
    descriptors = [*list(plan), *list(plan)]
    for step, descriptor in enumerate(descriptors):
        validate(descriptor, step=step, draws_per_epoch=5, batch_size=3)
    for step, descriptor in ((0, descriptors[2]), (1, descriptors[0]), (2, descriptors[3])):
        with pytest.raises(cifar10.CATConfigurationError):
            validate(descriptor, step=step, draws_per_epoch=5, batch_size=3)


def test_cifar_prioritised_epoch_schedule_facts() -> None:
    """Charge written draw operations once per epoch, including the next epoch."""
    config = load_and_validate_config(Path(
        "configs/paper-suite/cifar10_loss_sampling/loss_prioritised_sampler_baseline_torch/seed0/experiment.toml"
    ))
    rows = []
    for step, batch in ((0, 128), (390, 80), (391, 128)):
        rows.append(cifar10._cifar_resnet_flop_provider(
            config=config, coordinate_count=100, unit_ids=(), extension="loss_sampling",
            step=step, examples=batch, runtime=None, selection=None, estimate=None,
            sampling_schedule=(50_000, 128, 50_000),
            flop_facts={"physical_norm_flops": 202, "coupled_active_coordinates": 0,
                        "coupled_dormant_coordinates": 0, "decoupled_coordinates": 100},
        ))
    assert all(isinstance(row, PartialStepFlops) for row in rows)
    assert [row.operation_flops["cifar_sampling_epoch_known_arithmetic"] for row in rows] == [200_000, 0, 200_000]
    assert all(any("ema" in item[0] for item in row.missing_components) for row in rows)
    assert all(any("pow" in item[0] for item in row.missing_components) for row in (rows[0], rows[2]))


def test_cifar_native_forward_saved_batchnorm_inputs() -> None:
    """The native route does not charge an unmaterialised normalised source."""
    config = load_and_validate_config(Path("configs/test-suite/cifar10_resnet18/baseline_cpp/experiment.toml"))
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=100, unit_ids=(), extension=None,
        step=0, examples=1, runtime=None, selection=None, estimate=None,
        flop_facts={"coupled_active_coordinates": 100, "coupled_dormant_coordinates": 0,
                    "decoupled_coordinates": 0},
    )
    assert isinstance(ledger, StepFlops)
    assert ledger.operation_flops.get("cifar_saved_batchnorm_input_arithmetic", 0) == 0


@pytest.mark.parametrize("batch", [1, 2])
def test_cifar_native_stem_affine_counts_saved_statistics_arithmetic(batch: int) -> None:
    """Count normalisation and affine reductions for each native stem sample."""
    config = load_and_validate_config(Path("configs/test-suite/cifar10_resnet18/baseline_cpp/experiment.toml"))
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=100, unit_ids=(), extension=None,
        step=0, examples=batch, runtime=None, selection=None, estimate=None,
        flop_facts={"coupled_active_coordinates": 100, "coupled_dormant_coordinates": 0,
                    "decoupled_coordinates": 0},
    )
    base = cifar10.batchnorm2d_affine_gradient_flops(batch=batch, channels=64, height=32, width=32)
    assert ledger.operation_flops["cifar_stem_batchnorm_affine_gradient"] == base + 2 * batch * 64 * 32 * 32


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("stride,channels,side", [(1, 64, 32), (2, 128, 16)])
def test_cifar_block_saved_statistics_affine_count(batch: int, stride: int, channels: int, side: int) -> None:
    """Count two native normalisation operations per selected gamma sample."""
    kwargs = dict(batch=batch, input_channels=64, output_channels=channels, side=side, stride=stride)
    retained = cifar10._cifar_block_gradient_flops(**kwargs)
    saved = cifar10._cifar_block_gradient_flops(**kwargs, saved_statistics=True)
    assert saved - retained == 2 * batch * channels * side * side * (3 if stride == 2 else 2)


@pytest.mark.parametrize("batch", [1, 2])
def test_cifar_parameter_closure_partial_affine_count_is_not_invented(batch: int) -> None:
    """Keep unknown partial gamma and beta membership out of the published total."""
    config = load_and_validate_config(Path(
        "configs/paper-suite/cifar10_resnet18/lr_0p1_cat_ar0p1_lre_random_parameter_cpp/seed0/experiment.toml"
    ))
    unit = "residual_block:stage1:1"
    selection = SimpleNamespace(diagnostics=SimpleNamespace(selected_unit_ids=(unit,), active_count_device=50))
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=100, unit_ids=(unit,), extension=None,
        step=config.cat.warmup_steps, examples=batch,
        runtime=SimpleNamespace(estimator=SimpleNamespace(options=SimpleNamespace(name="zero"))),
        selection=selection, estimate=None,
    )
    assert ledger.section_flops["exact_values"] is None
    assert "cifar_resnet_selected_gradient" not in ledger.operation_flops
    assert any(name == "cifar_parameter_closure_adjoint" for name, _, _ in ledger.missing_components)
    assert ledger.operation_flops["cifar_parameter_closure_forward"] > 0
    assert ledger.section_flops["forward"] > 0
    stem = cifar10.batchnorm2d_affine_gradient_flops(batch=batch, channels=64, height=32, width=32)
    assert ledger.operation_flops["cifar_stem_batchnorm_affine_gradient"] == stem + 2 * batch * 64 * 32 * 32


def test_cifar_parameter_closure_forward_formula_tracks_realised_identity_units() -> None:
    """Parameter closure removes only the dormant identity-block forward work."""

    full = cifar10._cifar_resnet18_forward_flops(2)
    all_units = (
        "residual_block:stage1:0",
        "residual_block:stage1:1",
        "residual_block:stage2:1",
        "residual_block:stage3:1",
        "residual_block:stage4:1",
    )
    assert cifar10._cifar_parameter_closure_forward_flops(2, all_units) == full
    sparse = cifar10._cifar_parameter_closure_forward_flops(2, all_units[:1])
    assert 0 < sparse < full
    with pytest.raises(cifar10.CATConfigurationError, match="unknown residual units"):
        cifar10._cifar_parameter_closure_forward_flops(2, ("residual_block:stage9:0",))


def test_cifar_parameter_closure_real_geometry_publishes_adjoint_flops() -> None:
    """Real residual-unit geometry publishes the complete parameter-closure adjoint."""
    config = load_and_validate_config(Path(
        "configs/paper-suite/cifar10_resnet18/lr_0p001_cat_ar0p1_lre_random_parameter_cpp/seed0/experiment.toml"
    ))
    unit = "residual_block:stage1:1"
    selection = SimpleNamespace(
        diagnostics=SimpleNamespace(active_count_device=1, selected_unit_ids=(unit,))
    )
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config,
        coordinate_count=cifar10.CIFAR10_RESNET18_PARAMETER_COUNT,
        unit_ids=(unit,),
        extension=None,
        step=config.cat.warmup_steps,
        examples=2,
        runtime=SimpleNamespace(estimator=SimpleNamespace(options=SimpleNamespace(name="zero"))),
        selection=selection,
        estimate=None,
    )
    assert ledger.operation_flops["cifar_parameter_closure_adjoint"] > 0
    assert not any(name == "cifar_parameter_closure_adjoint" for name, _, _ in ledger.missing_components)


def test_cifar_parameter_closure_rejects_duplicate_residual_units() -> None:
    """Do not count one selected residual block twice in the forward graph."""

    unit = "residual_block:stage1:1"
    with pytest.raises(cifar10.CATConfigurationError, match="duplicate residual units"):
        cifar10._cifar_parameter_closure_forward_flops(2, (unit, unit))


def test_cifar_selected_gradient_rejects_duplicate_units() -> None:
    """Do not count one selected gradient unit twice."""

    unit = "basic_block:stage1:1"
    with pytest.raises(cifar10.CATConfigurationError, match="duplicate selected units"):
        cifar10._cifar_selected_gradient_flops(
            (unit, unit), None, None, step=0, batch=2
        )


def test_cifar_selected_gradient_rejects_unknown_block_unit() -> None:
    """Report an invalid block unit as a configuration error."""

    with pytest.raises(cifar10.CATConfigurationError, match="unknown CIFAR block unit"):
        cifar10._cifar_selected_gradient_flops(
            ("basic_block:stage9:0",), None, None, step=0, batch=2
        )


def test_cifar_selected_gradient_rejects_malformed_block_unit() -> None:
    """Report a non-numeric block label as a configuration error."""

    with pytest.raises(cifar10.CATConfigurationError, match="malformed CIFAR block unit"):
        cifar10._cifar_selected_gradient_flops(
            ("basic_block:stageX:0",), None, None, step=0, batch=2
        )


def test_cifar_selected_gradient_rejects_unknown_unit_family() -> None:
    """Do not silently drop a unit from the selected gradient total."""

    with pytest.raises(cifar10.CATConfigurationError, match="Unsupported CIFAR selected unit"):
        cifar10._cifar_selected_gradient_flops(
            ("unknown_family:stage1:1",), None, None, step=0, batch=2
        )


def test_cifar_selected_gradient_rejects_malformed_residual_unit() -> None:
    """Report a non-numeric residual label as a configuration error."""

    with pytest.raises(cifar10.CATConfigurationError, match="malformed CIFAR residual unit"):
        cifar10._cifar_selected_gradient_flops(
            ("residual_block:stageX:1",), None, None, step=0, batch=2
        )


def test_cifar_selected_gradient_rejects_unknown_residual_unit() -> None:
    """Report an unsupported residual block as a configuration error."""

    with pytest.raises(cifar10.CATConfigurationError, match="unknown CIFAR residual unit"):
        cifar10._cifar_selected_gradient_flops(
            ("residual_block:stage2:0",), None, None, step=0, batch=2
        )


@pytest.mark.parametrize("unit_id", ["linear_row:X", "linear_row:10"])
def test_cifar_selected_gradient_rejects_invalid_classifier_row(unit_id: str) -> None:
    """Reject classifier units outside the fixed ten-row model."""

    with pytest.raises(cifar10.CATConfigurationError, match="invalid CIFAR classifier row"):
        cifar10._cifar_selected_gradient_flops(
            (unit_id,), None, None, step=0, batch=2
        )


@pytest.mark.parametrize("retain", [False, True])
def test_batchnorm_source_retention_matches_actual_arithmetic(
        monkeypatch: pytest.MonkeyPatch, retain: bool,
        ) -> None:
    """Retained sources contain the normalised values only when requested."""
    inputs = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2)
    mean = torch.tensor([1.0, 2.0])
    invstd = torch.tensor([0.5, 0.25])
    output = torch.zeros_like(inputs)
    layer = torch.nn.BatchNorm2d(2)
    sources: dict = {}
    exact: dict = {}

    def batch_norm(*args: object) -> tuple[torch.Tensor, ...]:
        """Supply fixed saved statistics without invoking a CUDA operator."""
        return output, mean, invstd, torch.empty(0)

    monkeypatch.setattr(torch.ops.aten, "cudnn_batch_norm", batch_norm)
    actual = cifar10._batchnorm2d_forward_with_source(
        "bn", layer, inputs, sources, exact, retain_normalized=retain,
    )
    expected = (inputs - mean.reshape(1, -1, 1, 1)) * invstd.reshape(1, -1, 1, 1)
    assert actual is output
    assert torch.equal(sources["bn"][0], expected if retain else inputs)
    assert torch.equal(exact["bn"]["input"], inputs)
    assert torch.equal(exact["bn"]["mean"], mean.reshape(1, -1, 1, 1))
    assert torch.equal(exact["bn"]["invstd"], invstd.reshape(1, -1, 1, 1))


def test_cifar_native_batchnorm_backward_accounting_is_complete() -> None:
    """Native input-adjoint arithmetic is represented in the exact-value ledger."""
    config = load_and_validate_config(Path("configs/test-suite/cifar10_resnet18/baseline_cpp/experiment.toml"))
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=100, unit_ids=(), extension=None,
        step=0, examples=2, runtime=None, selection=None, estimate=None,
        flop_facts={"coupled_active_coordinates": 100, "coupled_dormant_coordinates": 0,
                    "decoupled_coordinates": 0},
    )
    assert ledger.section_flops["exact_values"] is not None
    assert ledger.operation_flops["cifar_batchnorm_input_adjoint"] > 0
    assert ledger.operation_flops["cifar_stem_batchnorm_affine_gradient"] > 0


@pytest.mark.parametrize("compute_level", ["cpp_kernel", "tensor"])
@pytest.mark.parametrize("batch", [1, 2])
def test_cifar_cat_batchnorm_saved_source_accounting(compute_level: str, batch: int) -> None:
    """Count full normalisation only for the tensor route that retains it."""
    config = load_and_validate_config(Path("configs/test-suite/cifar10_resnet18/reference_condition/experiment.toml"))
    config = replace(config, cat=replace(config.cat, compute_level=compute_level))
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=100, unit_ids=(), extension=None,
        step=0, examples=batch, runtime=SimpleNamespace(), selection=None, estimate=None,
    )
    elements = batch * (5 * 64 * 32 * 32 + 5 * 128 * 16 * 16 +
                        5 * 256 * 8 * 8 + 5 * 512 * 4 * 4)
    actual = ledger.operation_flops.get("cifar_saved_batchnorm_input_arithmetic", 0)
    assert actual == (2 * elements if compute_level == "tensor" else 0)


def test_cifar_uniform_smoothed_loss_is_not_reported_complete() -> None:
    """The per-example smoothed loss is not the ordinary mean-CE formula."""
    config = load_and_validate_config(Path(
        "configs/paper-suite/cifar10_loss_sampling/uniform_sampler_baseline_torch/seed0/experiment.toml"
    ))
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=100, unit_ids=(), extension="loss_sampling",
        step=0, examples=2, runtime=None, selection=None, estimate=None,
        flop_facts={"physical_norm_flops": 202, "coupled_active_coordinates": 0,
                    "coupled_dormant_coordinates": 0, "decoupled_coordinates": 100},
    )
    assert ledger.section_flops["loss"] is None
    assert any("smoothed" in item[0] and item[1] == "loss" for item in ledger.missing_components)


def test_cifar_missing_selection_and_dormant_semantics_are_unknown() -> None:
    """Missing historical facts must not become full selection or logical zero."""
    config = load_and_validate_config(Path(
        "configs/paper-suite/cifar10_resnet18/lr_1_cat_ar0p1_zero_random_gradient_cpp/seed0/experiment.toml"
    ))
    with torch.device("meta"):
        geometry = cifar10._build_cifar_geometry(cifar10.CIFAR10ResNet18(), config)
    budget = resolve_coordinate_budget(geometry, config.cat.active_ratio, config.cat.active_count)
    chosen = []
    count = 0
    for unit in geometry.units:
        if count >= budget:
            break
        chosen.append(unit)
        count += unit.coordinate_cost
    active = len(geometry.forced_indices) + count
    assert active < geometry.total_coordinates
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=geometry.total_coordinates,
        unit_ids=tuple(unit.unit_id for unit in geometry.units), extension=None,
        step=config.cat.warmup_steps, examples=1,
        runtime=SimpleNamespace(estimator=SimpleNamespace(options=SimpleNamespace(name="zero"))),
        selection=SimpleNamespace(diagnostics=SimpleNamespace(active_count_device=active)),
        estimate=None,
    )
    assert any("selection" in item[0] for item in ledger.missing_components)
    assert any("dormant" in item[0] for item in ledger.missing_components)
    assert ledger.section_flops["optimizer_state"] is None
    assert ledger.section_flops["apply_update"] is None


def test_cifar_missing_optimiser_facts_preserves_other_sections() -> None:
    """Unavailable update and physical-norm facts do not discard known model work."""
    config = load_and_validate_config(Path(
        "configs/paper-suite/cifar10_loss_sampling/uniform_sampler_baseline_torch/seed0/experiment.toml"
    ))
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=100, unit_ids=(), extension="loss_sampling",
        step=0, examples=2, runtime=None, selection=None, estimate=None,
    )
    assert ledger.physical_norm_flops is None
    assert ledger.section_flops["optimizer_state"] is None
    assert ledger.section_flops["apply_update"] is None
    assert ledger.operation_flops["cifar_sampling_image_arithmetic"] == 3 * 2 * 3 * 32 * 32
    assert any("optimiser" in item[0] for item in ledger.missing_components)


@pytest.mark.parametrize("physical", [None, 0])
def test_cifar_physical_norm_missing_and_zero_are_distinct(physical: int | None) -> None:
    """A valid zero and a missing physical count remain distinguishable."""
    config = load_and_validate_config(Path(
        "configs/paper-suite/cifar10_loss_sampling/uniform_sampler_baseline_torch/seed0/experiment.toml"))
    facts = {"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
             "decoupled_coordinates": 100}
    if physical is not None:
        facts["physical_norm_flops"] = physical
    row = cifar10._cifar_resnet_flop_provider(config=config, coordinate_count=100, unit_ids=(),
        extension="loss_sampling", step=0, examples=2, runtime=None, selection=None,
        estimate=None, flop_facts=facts)
    assert row.physical_norm_flops == physical
    assert row.operation_flops["cifar_sampling_image_arithmetic"] > 0


@pytest.mark.parametrize("scale", [None, False])
def test_cifar_missing_dormant_scale_keeps_other_facts(scale: bool | None) -> None:
    """Missing realised conditional scale cannot become an optimiser count."""
    config = load_and_validate_config(Path(
        "configs/paper-suite/cifar10_loss_sampling/uniform_sampler_baseline_torch/seed0/experiment.toml"))
    config = replace(config,
        training=replace(config.training, update_rule="conditional_adam", grad_clip_norm=1.0),
        optimizer=replace(config.optimizer, rule="conditional_adam", grad_clip_norm=1.0,
                          grad_clip_scope="exact_plus_estimated_stream"))
    facts = {"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
             "decoupled_coordinates": 0, "physical_norm_flops": 0}
    if scale is not None:
        facts["dormant_clip_scale_non_unit"] = scale
    row = cifar10._cifar_resnet_flop_provider(config=config, coordinate_count=100, unit_ids=(),
        extension="loss_sampling", step=0, examples=2, runtime=None,
        selection=SimpleNamespace(diagnostics=SimpleNamespace(active_count_device=50)),
        estimate=SimpleNamespace(semantics="estimated"), flop_facts=facts)
    assert row.physical_norm_flops == 0
    assert row.operation_flops["cifar_sampling_image_arithmetic"] > 0
    assert (row.section_flops["optimizer_state"] is None) == (scale is None)
    assert (row.section_flops["apply_update"] is None) == (scale is None)
