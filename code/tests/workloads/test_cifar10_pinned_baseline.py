"""CPU checks for CIFAR optimiser ownership and FP32 operation ledgers."""

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experiments.config import load_and_validate_config
from cat.common import CATConfigurationError
from experiments.workloads import cifar10


@pytest.mark.parametrize(
    ("arm", "full"),
    [("baseline_torch", True), ("baseline_cpp", True),
     ("cat_ar0p1_zero_random_gradient_cpp", False),
     ("cat_ar0p1_zero_random_gradient_cpp", True),
     ("cat_ar0p1_lre_random_gradient_cpp", False),
     ("cat_all_active_lre_random_gradient_cpp", True)],
)
def test_kd_and_supervised_ledgers_count_only_executed_objective(arm: str, full: bool) -> None:
    """Paired student ledgers add teacher and KL only for the KD objective."""
    ledgers = []
    for prefix in ("no_kd", "kd"):
        config = load_and_validate_config(Path(
            f"configs/paper-suite/cifar10_kd/{prefix}_{arm}/seed0/experiment.toml"
        ))
        count = cifar10.CIFAR10_RESNET18_PARAMETER_COUNT
        facts = {"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
                 "decoupled_coordinates": count, "physical_norm_flops": 0}
        runtime = None
        selection = None
        unit_ids = ()
        if config.cat is not None:
            geometry = cifar10._build_cifar_geometry(cifar10.CIFAR10ResNet18(), config)
            selected = geometry.units if full else tuple(
                unit for unit in geometry.units if unit.unit_id == "basic_block:stage4:0"
            )
            active = len(geometry.forced_indices) + sum(unit.coordinate_cost for unit in selected)
            diagnostics = SimpleNamespace(
                active_count_device=active,
                selected_unit_ids=tuple(unit.unit_id for unit in selected),
                lre_observe_facts={"retained_rank": 0, "projection_count": 1,
                                   "rank_truncation_step_count": 0,
                                   "diagonal_projection_counts": (0,)},
                lre_query_facts={"rescue_count": 0, "eigen_floor_rescue_count": 0,
                                 "jitter_retry_count": 0, "rescue_arithmetic_flops": 0,
                                 "active_diagonal_clamp_count": 0,
                                 "conditional_variance_roundoff_clamp_count": 0,
                                 "psd_jitter_used_last": 0.0},
            )
            selection = SimpleNamespace(diagnostics=diagnostics)
            runtime = SimpleNamespace(estimator=SimpleNamespace(
                options=SimpleNamespace(name=config.cat.estimator["name"])))
            unit_ids = tuple(unit.unit_id for unit in geometry.units)
        ledgers.append(cifar10._cifar_resnet_flop_provider(
            config=config, coordinate_count=count, unit_ids=unit_ids,
            extension="knowledge_distillation", step=201, examples=2, runtime=runtime,
            selection=selection, estimate=None, flop_facts=facts,
        ))
    supervised, kd = ledgers
    assert supervised.operation_flops["cifar_resnet34_teacher_forward"] == 0
    assert "cifar_kd_kl_loss" not in supervised.operation_flops
    assert kd.operation_flops["cifar_resnet34_teacher_forward"] == 4650815508
    assert kd.operation_flops["cifar_kd_kl_loss"] == 238
    for ledger in ledgers:
        assert ledger.section_flops["loss"] is None
        assert ledger.section_flops["exact_values"] is None


@pytest.mark.parametrize("policy", ["uniform_sampler", "loss_prioritised_sampler"])
@pytest.mark.parametrize("route", ["baseline_torch", "baseline_cpp"])
def test_sampling_ledger_counts_weighted_loss_and_no_fp32_unscale(policy: str, route: str) -> None:
    """Both sampling policies retain weighted loss without an FP32 multiply."""
    config = load_and_validate_config(Path(
        f"configs/paper-suite/cifar10_loss_sampling/{policy}_{route}/seed0/experiment.toml"
    ))
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=100, unit_ids=(), extension="loss_sampling",
        step=0, examples=2, runtime=None, selection=None, estimate=None,
        flop_facts={"physical_norm_flops": 202, "coupled_active_coordinates": 0,
                    "coupled_dormant_coordinates": 0, "decoupled_coordinates": 100},
    )
    assert ledger.operation_flops["cifar_sample_weight_loss"] == 4
    assert ledger.operation_flops["cifar_resnet34_teacher_forward"] == 0
    assert ledger.operation_flops["cifar_resnet_exact_unscale_and_packing"] == 0
    assert ledger.section_flops["loss"] is None
    assert ledger.section_flops["exact_values"] > 0


@pytest.mark.parametrize("objective", [None, "unsupported"])
def test_kd_ledger_rejects_missing_or_unsupported_objective(objective: str | None) -> None:
    """An invalid KD objective cannot silently acquire teacher ledger costs."""
    config = load_and_validate_config(Path(
        "configs/paper-suite/cifar10_kd/no_kd_baseline_torch/seed0/experiment.toml"
    ))
    protocol = None if objective is None else SimpleNamespace(values={"objective": objective})
    config = replace(config, protocol=protocol)
    with pytest.raises(CATConfigurationError, match="objective"):
        cifar10._cifar_resnet_flop_provider(
            config=config, coordinate_count=100, unit_ids=(), extension="knowledge_distillation",
            step=0, examples=2, runtime=None, selection=None, estimate=None,
            flop_facts={"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
                        "decoupled_coordinates": 100},
        )


@pytest.mark.parametrize(
    ("path", "extension"),
    [
        ("cifar10_resnet18/baseline_torch", None),
        ("cifar10_resnet18/baseline_cpp", None),
        ("cifar10_kd/baseline_torch", "knowledge_distillation"),
        ("cifar10_kd/baseline_cpp", "knowledge_distillation"),
        ("cifar10_loss_sampling/baseline_torch", "loss_sampling"),
        ("cifar10_loss_sampling/baseline_cpp", "loss_sampling"),
    ],
)
def test_cifar_fp32_dense_packing_has_zero_flops(path: str, extension: str | None) -> None:
    """Count FP32 packing as zero for actual dense route configurations."""
    config = load_and_validate_config(Path(f"configs/test-suite/{path}/experiment.toml"))
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=100, unit_ids=(), extension=extension,
        step=0, examples=2, runtime=None, selection=None, estimate=None,
        flop_facts={"physical_norm_flops": 202},
    )
    assert ledger.operation_flops["cifar_resnet_exact_unscale_and_packing"] == 0
    assert ledger.section_flops["prepare_exact_values"] == 0
    assert ledger.section_flops["exact_values"] > 0


@pytest.mark.parametrize(
    ("family", "condition", "extension"),
    [("cifar10_resnet18", "cat_ar0p1_zero_random_gradient_cpp", None),
     ("cifar10_resnet18", "cat_ar0p1_lre_random_gradient_cpp", None),
     ("cifar10_resnet18", "cat_ar0p1_lre_random_gradient_tensor", None),
     ("cifar10_loss_sampling", "uniform_sampler_cat_ar0p1_zero_random_gradient_cpp", "loss_sampling"),
     ("cifar10_loss_sampling", "loss_prioritised_sampler_cat_ar0p1_zero_random_gradient_cpp", "loss_sampling"),
     ("cifar10_loss_sampling", "uniform_sampler_cat_ar0p1_lre_random_gradient_cpp", "loss_sampling"),
     ("cifar10_loss_sampling", "loss_prioritised_sampler_cat_ar0p1_lre_random_gradient_cpp", "loss_sampling")],
)
@pytest.mark.parametrize("full", [False, True])
def test_cifar_cat_fp32_packing_has_zero_flops(
        family: str, condition: str, extension: str | None, full: bool,
        ) -> None:
    """Count no FP32 packing work for actual Zero and LowRank CAT cards."""
    path = Path(f"configs/paper-suite/{family}/{condition}/seed0/experiment.toml")
    config = load_and_validate_config(path)
    rank = config.cat.estimator.get("name")
    runtime = SimpleNamespace(estimator=SimpleNamespace(options=SimpleNamespace(name=rank)))
    geometry = cifar10._build_cifar_geometry(cifar10.CIFAR10ResNet18(), config)
    chosen = tuple(unit for unit in geometry.units if unit.unit_id == "basic_block:stage4:0")
    selected = geometry.units if full else chosen
    active = len(geometry.forced_indices) + sum(unit.coordinate_cost for unit in selected)
    diagnostics = SimpleNamespace(
        active_count_device=active,
        selected_unit_ids=tuple(unit.unit_id for unit in selected),
        lre_observe_facts={"retained_rank": 0, "projection_count": 1,
                           "rank_truncation_step_count": 0, "diagonal_projection_counts": (0,)},
        lre_query_facts={"rescue_count": 0, "eigen_floor_rescue_count": 0,
                         "jitter_retry_count": 0, "rescue_arithmetic_flops": 0,
                         "active_diagonal_clamp_count": 0,
                         "conditional_variance_roundoff_clamp_count": 0,
                         "psd_jitter_used_last": 0.0},
    )
    selection = SimpleNamespace(diagnostics=diagnostics)
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=cifar10.CIFAR10_RESNET18_PARAMETER_COUNT,
        unit_ids=tuple(unit.unit_id for unit in geometry.units), extension=extension, step=201, examples=2,
        runtime=runtime, selection=selection, estimate=None,
        flop_facts={"physical_norm_flops": 2 * active + 2,
                    "coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
                    "decoupled_coordinates": 0},
    )
    assert ledger.operation_flops["cifar_resnet_exact_unscale_and_packing"] == 0
    assert ledger.section_flops["prepare_exact_values"] == 0
    assert ledger.section_flops["exact_values"] > 0
    if extension == "loss_sampling":
        assert ledger.operation_flops["cifar_loss_logit_backward"] == 2 * 2 * 10 + 2 * 10
    if extension == "loss_sampling":
        assert ledger.operation_flops["cifar_sample_weight_loss"] == 4
        assert ledger.operation_flops["cifar_resnet34_teacher_forward"] == 0


def test_cifar_teacher_fp32_packing_has_zero_flops() -> None:
    """The teacher's coupled-decay ledger contains no FP32 unscale."""
    config = load_and_validate_config(Path(
        "configs/paper-suite/cifar10_kd/teacher_prerequisite/seed0/experiment.toml"
    ))
    ledger = cifar10._cifar_resnet_flop_provider(
        config=config, coordinate_count=100, unit_ids=(), extension="teacher_prerequisite",
        step=0, examples=2, runtime=None, selection=None, estimate=None,
        flop_facts={"coupled_active_coordinates": 100, "coupled_dormant_coordinates": 0,
                    "decoupled_coordinates": 0},
    )
    assert ledger.operation_flops["cifar_resnet_exact_unscale_and_packing"] == 0
    assert ledger.section_flops["forward"] == cifar10._cifar_resnet34_forward_flops(2)


@pytest.mark.parametrize(
    ("path", "builder", "extension"),
    [
        ("configs/test-suite/cifar10_resnet18/baseline_torch/experiment.toml",
         "build_cifar10_workload", None),
        ("configs/paper-suite/cifar10_kd/teacher_prerequisite/seed0/experiment.toml",
         "build_knowledge_distillation_workload", "teacher_prerequisite"),
        ("configs/paper-suite/cifar10_kd/no_kd_baseline_torch/seed0/experiment.toml",
         "build_knowledge_distillation_workload", "knowledge_distillation"),
        ("configs/paper-suite/cifar10_kd/kd_baseline_torch/seed0/experiment.toml",
         "build_knowledge_distillation_workload", "knowledge_distillation"),
    ],
)
def test_cifar_builder_binds_fp32_ledger(
        monkeypatch: pytest.MonkeyPatch, path: str, builder: str, extension: str | None,
        ) -> None:
    """The actual builder binds the shared ledger with the correct graph role."""
    config = load_and_validate_config(Path(path))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: nullcontext())
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(cifar10, "_seed_process", lambda config: None)
    monkeypatch.setattr(cifar10, "seed_process", lambda config: None)
    class StubLoader(list[object]):
        vision_raw_data_identity = "test-stub-data"

    monkeypatch.setattr(
        cifar10,
        "build_cifar10_data",
        lambda config, **kwargs: (StubLoader([None]), StubLoader([None])),
    )
    teachers: list[torch.nn.Module] = []

    def load_teacher(config: object) -> torch.nn.Module:
        """Supply the actual teacher graph at the snapshot-loading boundary."""
        teacher = cifar10.CIFAR10ResNet34().eval()
        teachers.append(teacher)
        return teacher

    monkeypatch.setattr(cifar10, "_load_verified_teacher", load_teacher)
    if extension == "knowledge_distillation":
        object.__setattr__(config.protocol, "values", dict(config.protocol.values))
        config.protocol.values.setdefault("teacher_path", "test-teacher-path")
        config.protocol.values.setdefault("teacher_sha256", "test-teacher-sha256")
        config.protocol.values.setdefault("teacher_snapshot_path", "test-teacher-snapshot")
        config.protocol.values.setdefault("teacher_snapshot_sha256", "test-teacher-snapshot-sha256")
    original_empty = torch.empty

    def host_empty(*args: object, **kwargs: object) -> torch.Tensor:
        """Allocate the CUDA-bound setup buffer on the host for this test."""
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", host_empty)
    workload = getattr(cifar10, builder)(config)
    assert workload.step_flops.func is cifar10._cifar_resnet_flop_provider
    assert workload.step_flops.keywords["extension"] == extension
    if extension == "knowledge_distillation":
        kd = config.protocol.values["objective"] == "knowledge_distillation"
        assert bool(teachers) == kd
        batch = {"inputs": torch.zeros(2, 3, 32, 32), "labels": torch.tensor([0, 1])}
        prediction = workload.forward(None, batch, step=0)
        loss = workload.loss(prediction, batch, step=0)
        supervised = torch.nn.functional.cross_entropy(prediction, batch["labels"], label_smoothing=0.1)
        if kd:
            with torch.no_grad():
                logits = teachers[0](batch["inputs"])
            expected = cifar10.KnowledgeDistillationObjective(
                teacher=teachers[0], temperature=4.0, weight=0.5, label_smoothing=0.1,
            )(prediction, batch["labels"], teacher_logits=logits)
        else:
            expected = supervised
        torch.testing.assert_close(loss, expected)
    count = workload.step_flops.keywords["coordinate_count"]
    facts = {"coupled_active_coordinates": count, "coupled_dormant_coordinates": 0,
             "decoupled_coordinates": 0, "physical_norm_flops": 0}
    ledger = workload.step_flops(step=0, examples=2, runtime=None, selection=None,
                                 estimate=None, flop_facts=facts)
    assert ledger.section_flops["prepare_exact_values"] == 0
