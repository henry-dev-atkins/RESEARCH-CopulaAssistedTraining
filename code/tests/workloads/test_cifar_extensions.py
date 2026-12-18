"""CIFAR KD teacher, objective, sampler and reference-optimiser tests."""

from __future__ import annotations

import ast
import inspect
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from cat.common import derive_seed
from experiments.config import DataConfig, UseCaseConfig
from experiments.workloads import cifar10
from experiments.workloads._reference import ReferenceOptimiser, _baseline_geometry
from experiments.config import load_and_validate_config, load_toml


@pytest.mark.parametrize("policy", ["uniform", "loss_prioritised"])
@pytest.mark.parametrize("route", ["baseline_torch", "cat_ar0p1_zero_random_gradient_cpp"])
def test_sampling_builder_binds_coordinates_and_immutable_schedule(
        monkeypatch: pytest.MonkeyPatch, policy: str, route: str,
        ) -> None:
    """Exercise the real builder with host boundaries and actual model coordinate geometry."""
    path = Path(f"configs/paper-suite/cifar10_loss_sampling/{policy}_sampler_{route}/seed0/experiment.toml")
    config = load_and_validate_config(path)
    config = replace(config, data=replace(config.data, batch_size=3))
    descriptors: list[tuple[int, int, int]] = []

    class Controller:
        """Record materialisation without allocating sampling data."""
        draws_per_epoch = 5
        example_count = 7
        epoch_count = 2
        setup_record: dict[str, Any] = {}

        def __init__(self) -> None:
            self.policy = policy
            self.root_seed = config.experiment.seed

        def materialise(self, descriptor: tuple[int, int, int]) -> dict[str, Any]:
            descriptors.append(descriptor)
            return {"descriptor": descriptor}

    controller = Controller()
    loader = cifar10._EpochBatchPlan(draws_per_epoch=5, batch_size=3)
    loader.vision_raw_data_identity = {}
    monkeypatch.setattr(cifar10, "require_cuda_config", lambda *args: None)
    monkeypatch.setattr(cifar10, "seed_process", lambda *args: None)
    monkeypatch.setattr(cifar10, "_require_cifar_extension_native_ops", lambda **kwargs: None)
    monkeypatch.setattr(cifar10, "_require_cifar10_cat_route", lambda *args: None)
    monkeypatch.setattr(cifar10, "_build_cuda_sampling_data", lambda config: (loader, [], controller))
    monkeypatch.setattr(cifar10, "_allocate_cifar10_cudnn_workspace", lambda *args: (None, {}))
    monkeypatch.setattr(cifar10, "_model_applier_provenance", lambda *args: {})
    monkeypatch.setattr(cifar10, "_model_reference_provenance", lambda *args: {})
    monkeypatch.setattr(cifar10, "_cifar_resnet18_graph_digest", lambda *args: {})
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda *args: None)
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: nullcontext())
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    original_empty = torch.empty

    def host_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Substitute host allocation at the builder's setup buffer boundary."""
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", host_empty)
    bound: list[tuple[Any, ...]] = []

    def build_cat(**kwargs: Any) -> Any:
        """Bind all real parameters and compact model coordinate domains."""
        geometry = cifar10._build_cifar_geometry(kwargs["model"], config)
        pairs = tuple(kwargs["model"].named_parameters())
        offsets = tuple((entry.offset_start, entry.offset_end) for entry in geometry.entries)
        ids = tuple(unit.unit_id for unit in geometry.units)
        families = tuple(unit.family for unit in geometry.units)
        runs = tuple(tuple((run.start, run.stop, run.step) for run in unit.flat_indices.runs)
                     for unit in geometry.units)
        forced = tuple((run.start, run.stop, run.step) for run in geometry.forced_indices.runs)
        values = (pairs, offsets, ids, families, runs, forced)
        bound.append(values)
        kwargs["bind_coordinate_data"](*values)
        selector = SimpleNamespace(
            fatal_selector_status=torch.zeros((), dtype=torch.int32, device="cpu"), root_seed=config.experiment.seed, geometry=geometry,
            active_ratio=config.cat.active_ratio, active_count=config.cat.active_count,
            warmup_steps=config.cat.warmup_steps, selector_name=config.cat.selector["name"],
            selector_unit=config.cat.selector["unit"],
        )
        return SimpleNamespace(selector=selector, optimiser=object(),
                               estimator=SimpleNamespace(fatal_estimator_status=torch.zeros((), dtype=torch.int32, device="cpu")))

    monkeypatch.setattr(cifar10, "build_public_cat_step", build_cat)
    workload = cifar10.build_loss_prioritised_sampling_workload(config)
    rng = workload.metadata["rng"]
    domain = "dataloader_order" if policy == "uniform" else "loss_sampler"
    assert domain in rng["child_stream_domains"]
    assert rng["child_stream_draw_plans"][domain]["root_seed"] == config.experiment.seed
    assert rng["child_stream_draw_plans"]["cifar_augmentation"]["counter_rule"] == ["epoch", "source_id", "transform_id"]
    if policy == "loss_prioritised":
        assert rng["child_stream_draw_plans"][domain]["counter_rule"] == ["epoch", "draw_ordinal"]
    provider = workload.step_flops
    assert provider.keywords["coordinate_count"] > 0
    if config.cat is not None:
        assert bound and bound[0][1] and bound[0][2] and bound[0][4] and bound[0][5]
        assert provider.keywords["coordinate_count"] == bound[0][1][-1][1]
        assert provider.keywords["unit_ids"] == bound[0][2]
    else:
        assert provider.keywords["coordinate_count"] == sum(p.numel() for p in workload.model.parameters())
        assert provider.keywords["unit_ids"] == ()
    assert provider.keywords["sampling_schedule"] == (5, 3, 7)
    controller.draws_per_epoch = 99
    controller.example_count = 100
    expected = ((0, 0, 3), (0, 3, 5), (1, 0, 3))
    for step, descriptor in enumerate(expected):
        assert workload.data_to_device(descriptor, step=step)["descriptor"] == descriptor
        ledger = provider(step=step, examples=descriptor[2] - descriptor[1], runtime=None,
                          selection=None, estimate=None)
        assert ledger.operation_flops["cifar_sampling_image_arithmetic"] == 3 * (descriptor[2] - descriptor[1]) * 3 * 32 * 32
        if policy == "loss_prioritised":
            assert ledger.operation_flops["cifar_sampling_epoch_known_arithmetic"] == (22, 0, 22)[step]
            assert any(name == "cifar_sampling_ema" for name, _, _ in ledger.missing_components)
            assert any(name == "cifar_sampling_pow" for name, _, _ in ledger.missing_components) == (step != 1)
    for step, descriptor in ((0, expected[1]), (1, expected[0]), (2, expected[1])):
        with pytest.raises(cifar10.CATConfigurationError):
            workload.data_to_device(descriptor, step=step)
    assert descriptors == list(expected)
    if policy == "loss_prioritised":
        ledger = cifar10._cifar_resnet_flop_provider(
            config=config, coordinate_count=provider.keywords["coordinate_count"],
            unit_ids=provider.keywords["unit_ids"], extension="loss_sampling", step=0,
            examples=3, runtime=None, selection=None, estimate=None, sampling_schedule=None)
        assert any(name == "cifar_sampling_epoch_schedule" for name, _, _ in ledger.missing_components)


def test_resnet34_teacher_has_closed_block_counts_and_graph() -> None:
    model = cifar10.CIFAR10ResNet34()
    assert [len(getattr(model, f"stage{index}")) for index in range(1, 5)] == [3, 4, 6, 3]
    assert model.stem_conv.kernel_size == (3, 3)
    assert model.stem_conv.stride == (1, 1)
    assert not any(isinstance(module, nn.MaxPool2d) for module in model.modules())
    assert model.fc.in_features == 512 and model.fc.out_features == 10


def test_resnet18_student_uses_spatial_mean_and_biased_512_to_10_head() -> None:
    """The CIFAR-10 student ends with global spatial averaging and a biased linear head."""

    model = cifar10.CIFAR10ResNet18()
    source = inspect.getsource(cifar10.CIFAR10ResNet18.forward)

    assert "outputs.mean(dim=(2, 3))" in source
    assert model.fc.in_features == 512
    assert model.fc.out_features == 10
    assert model.fc.bias is not None


def test_cifar_teacher_card_enforces_the_fixed_prerequisite_trajectory() -> None:
    """The teacher route accepts only the fixed 200-epoch CIFAR-10 prerequisite card."""

    root = Path(__file__).parents[2]
    config = load_and_validate_config(
        root / "configs/paper-suite/cifar10_kd/teacher_prerequisite/seed0/experiment.toml"
    )
    cifar10._require_cifar_teacher_config(config)
    assert config.model is not None
    assert config.model.name == "cifar_resnet34"
    assert config.data is not None
    assert config.data.batch_size == 512
    assert config.training.epochs == 200
    assert config.optimizer.rule == "momentum"
    assert config.optimizer.learning_rate == pytest.approx(0.1)
    assert config.optimizer.momentum == pytest.approx(0.9)
    assert config.optimizer.weight_decay == pytest.approx(5.0e-4)
    assert config.optimizer.lr_schedule.min_learning_rate == pytest.approx(1.0e-5)


def test_declared_cifar_teacher_cards_use_deterministic_four_worker_training() -> None:
    """All declared teacher seeds use the reproducible, parallel teacher card."""

    root = Path(__file__).parents[2]
    for seed in range(3):
        config = load_and_validate_config(
            root
            / f"configs/paper-suite/cifar10_kd/teacher_prerequisite/seed{seed}/experiment.toml"
        )
        assert config.data is not None
        assert config.data.num_workers == 4
        assert config.training.deterministic_algorithms is True


def test_cifar_teacher_card_rejects_nondeterministic_training() -> None:
    """The teacher prerequisite must fail closed when deterministic execution is disabled."""

    root = Path(__file__).parents[2]
    config = load_and_validate_config(
        root / "configs/paper-suite/cifar10_kd/teacher_prerequisite/seed0/experiment.toml"
    )
    invalid = replace(
        config,
        training=replace(config.training, deterministic_algorithms=False),
    )
    with pytest.raises(cifar10.CATConfigurationError, match="deterministic_algorithms"):
        cifar10._require_cifar_teacher_config(invalid)


def test_cifar_teacher_card_passes_extension_dispatch_guard() -> None:
    """The KD dispatch guard must admit the declared ResNet-34 teacher card."""

    root = Path(__file__).parents[2]
    config = load_and_validate_config(
        root / "configs/paper-suite/cifar10_kd/teacher_prerequisite/seed0/experiment.toml"
    )
    cifar10._require_cifar_extension_config(config, expected_protocol="cifar10_kd")


def test_bounded_cifar_teacher_card_accepts_reduced_training_horizon() -> None:
    """Bounded diagnostics may reduce epochs and stop at an earlier fixed step."""

    root = Path(__file__).parents[2]
    config = load_and_validate_config(
        root / "configs/diagnostics/cifar10_kd_teacher_runtime_2/experiment.toml"
    )
    cifar10._require_cifar_teacher_config(config)


def test_cifar_teacher_snapshot_writer_returns_runner_completion_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.experiments.test_cifar_teacher_epoch_checkpoints import _publish_one_epoch_teacher

    completions: list[Any] = []
    _publish_one_epoch_teacher(monkeypatch, tmp_path, lambda: torch.nn.Linear(1, 1), {}, completions)
    assert len(completions) == 1
    entry = completions[0]

    assert {
        "producer_result",
        "resolved_toml_sha256",
        "epoch",
        "step",
        "path",
        "byte_length",
        "sha256",
        "model_state_sha256",
    } <= set(entry)


def test_kd_teacher_and_student_use_independent_random_stream_domains() -> None:
    teacher_source = inspect.getsource(cifar10._build_cifar_teacher_workload)
    student_source = inspect.getsource(cifar10._build_cifar_extension_workload)

    assert 'order_domain="teacher_dataloader_order"' in teacher_source
    assert 'augmentation_domain="teacher_cifar_augmentation"' in teacher_source
    assert "build_cifar10_data(config)" in student_source
    assert "teacher_dataloader_order" not in student_source
    assert "teacher_cifar_augmentation" not in student_source


def test_kd_student_teacher_loading_requires_bound_snapshot_provenance() -> None:
    source = inspect.getsource(cifar10._load_verified_teacher)
    verifier = inspect.getsource(cifar10._verified_teacher_final_snapshot)

    for field in (
        "teacher_path",
        "teacher_sha256",
    ):
        assert field in source
    for field in ("source_toml_sha256", "model_state_sha256", "snapshot_epoch",
                  "final_successful_step_count"):
        assert field in verifier
    assert "_teacher_horizon_from_resolved_config" in source
    assert "latest" not in source.lower()
    assert "validation_accuracy" in source
    assert "load_state_dict(state, strict=True)" in source


def _teacher_resolved_config(**overrides: Any) -> dict[str, Any]:
    """Return the smallest resolved producer shape used by horizon tests."""

    resolved: dict[str, Any] = {
        "CAT": {"enabled": False},
        "control": {"kind": "teacher_prerequisite"},
        "data": {"batch_size": 512, "dataset": "CIFAR10", "subset": {"train_examples": 10240}},
        "experiment": {"seed": 0},
        "model": {"name": "cifar_resnet34"},
        "protocol": {
            "card_id": "cifar10_kd",
            "objective": "supervised",
            "teacher_model": "cifar_resnet34",
            "teacher_batch_size": 512,
        },
        "training": {"epochs": 10, "loss": "cross_entropy", "max_steps": 200},
    }
    for section, values in overrides.items():
        resolved[section] = values
    return resolved


def test_cifar_teacher_paper_horizon_is_fixed() -> None:
    resolved = _teacher_resolved_config(
        data={"batch_size": 512, "dataset": "CIFAR10"},
        training={"epochs": 200, "loss": "cross_entropy", "max_steps": 0},
    )

    assert cifar10._teacher_horizon_from_resolved_config(resolved, bounded=False) == (19_600, 200)


def test_cifar_teacher_bounded_horizon_prefers_positive_max_steps() -> None:
    resolved = _teacher_resolved_config(
        training={"epochs": 10, "loss": "cross_entropy", "max_steps": 3},
    )

    assert cifar10._teacher_horizon_from_resolved_config(resolved, bounded=True) == (3, 10)


def test_cifar_teacher_bounded_horizon_uses_epoch_ceil_rule() -> None:
    resolved = _teacher_resolved_config(
        data={
            "batch_size": 512,
            "dataset": "CIFAR10",
            "subset": {"train_examples": 1025},
        },
        training={"epochs": 2, "loss": "cross_entropy", "max_steps": 0},
    )

    assert cifar10._teacher_horizon_from_resolved_config(resolved, bounded=True) == (6, 2)


def test_cifar_teacher_horizon_rejects_invalid_producer_shape() -> None:
    resolved = _teacher_resolved_config(model={"name": "cifar_resnet18"})

    with pytest.raises(cifar10.CATConfigurationError, match="producer shape"):
        cifar10._teacher_horizon_from_resolved_config(resolved, bounded=True)


def test_cifar_teacher_paper_horizon_rejects_bounded_producer() -> None:
    with pytest.raises(cifar10.CATConfigurationError, match="bounded"):
        cifar10._teacher_horizon_from_resolved_config(
            _teacher_resolved_config(),
            bounded=False,
        )


def test_cifar_teacher_snapshot_row_requires_matching_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    from types import SimpleNamespace
    from tests.experiments.test_cifar_teacher_epoch_checkpoints import _publish_one_epoch_teacher

    _, _, result = _publish_one_epoch_teacher(monkeypatch, tmp_path, lambda: torch.nn.Linear(1, 1), {})
    final = json.loads((result / "provenance.json").read_text(encoding="utf-8"))["teacher_final_snapshot"]
    consumer = SimpleNamespace(protocol=SimpleNamespace(values={
        "teacher_path": str(result / final["path"]), "teacher_sha256": final["sha256"],
    }), experiment=SimpleNamespace(seed=0), source_config="test-suite/experiment.toml")
    assert not cifar10._load_verified_teacher(consumer).training
    index_path = result / "snapshots/index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["snapshots"][0]["snapshot_epoch"] = 9
    index_path.write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(cifar10.CATConfigurationError, match="snapshot identity"):
        cifar10._load_verified_teacher(consumer)


def test_kd_teacher_final_metric_selects_the_terminal_event_row() -> None:
    summary = {"final_quality": {"completed_global_step": 10, "validation_accuracy": 0.75}}
    assert cifar10._teacher_final_validation_accuracy(summary, expected_steps=10) == pytest.approx(0.75)


@pytest.mark.parametrize("summary", [
    {}, {"final_quality": None}, {"final_quality": {"completed_global_step": 9, "validation_accuracy": 0.5}},
    {"final_quality": {"completed_global_step": 10, "validation_accuracy": None}},
    {"final_quality": {"completed_global_step": 10, "validation_accuracy": "bad"}},
    {"final_quality": {"completed_global_step": 10, "validation_accuracy": "0.5"}},
    {"final_quality": {"completed_global_step": 10, "validation_accuracy": True}},
    {"final_quality": {"completed_global_step": 10, "validation_accuracy": float("nan")}},
    {"final_quality": {"completed_global_step": 10, "validation_accuracy": float("inf")}},
])
def test_kd_teacher_final_quality_rejects_invalid_summary(summary: Any) -> None:
    """Reject absent, wrong-prefix and non-finite terminal teacher quality."""
    with pytest.raises(cifar10.CATConfigurationError):
        cifar10._teacher_final_validation_accuracy(summary, expected_steps=10)


def test_cifar_workloads_publish_runner_rng_child_stream_metadata() -> None:
    teacher_source = inspect.getsource(cifar10._build_cifar_teacher_workload)
    student_source = inspect.getsource(cifar10._build_cifar_extension_workload)

    assert '"rng": {' in teacher_source
    assert '"child_stream_domains": (' in teacher_source
    assert '"teacher_initialisation"' in teacher_source
    assert '"teacher_dataloader_order"' in teacher_source
    assert '"teacher_cifar_augmentation"' in teacher_source
    assert 'metadata["rng"] = {"child_stream_domains": tuple(rng_domains)}' in student_source
    assert '"model_initialisation"' in student_source
    assert '"dataloader_order"' in student_source
    assert '"cifar_augmentation"' in student_source


def test_loss_sampling_setup_requires_native_sampler_for_dense_control(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[tuple[object, ...]] = []
    required: list[tuple[str, ...]] = []

    monkeypatch.setattr(
        cifar10,
        "ensure_lowrank_extension_loaded",
        lambda *args, **kwargs: loaded.append(args),
    )
    monkeypatch.setattr(
        cifar10,
        "require_registered_ops",
        lambda operations: required.append(tuple(operations)),
    )

    cifar10._require_cifar_extension_native_ops(
        extension="loss_sampling",
        cat_enabled=False,
        baseline_cpp=False,
    )

    assert loaded
    assert required == []


def test_loss_sampling_work_counts_accept_materialised_batch() -> None:
    counts = cifar10._cifar_sampling_work_counts(
        {"example_ids": torch.arange(7, dtype=torch.int64)}
    )

    assert counts == (7, 0)


def test_kd_flop_provider_counts_resnet34_teacher_forward_separately() -> None:
    result = cifar10._cifar_resnet_flop_provider(
        config=SimpleNamespace(
            training=SimpleNamespace(
                update_rule="conditional_adam",
                weight_decay=0.0,
                grad_clip_norm=0.0,
            ),
            optimizer=SimpleNamespace(weight_decay_mode="none", weight_decay_scope="none", grad_clip_scope="none"),
            cat=None,
            protocol=SimpleNamespace(values={"objective": "knowledge_distillation"}),
        ),
        coordinate_count=100,
        unit_ids=(),
        extension="knowledge_distillation",
        step=0,
        examples=2,
        runtime=None,
        selection=None,
        estimate=None,
    )

    student = cifar10._cifar_resnet18_forward_flops(2)
    teacher = cifar10._cifar_resnet34_forward_flops(2)
    assert result.operation_flops["cifar_resnet18_student_forward"] == student
    assert result.operation_flops["cifar_resnet34_teacher_forward"] == teacher
    assert "cifar_resnet_forward" not in result.operation_flops
    assert result.section_flops["forward"] == student + teacher
    assert teacher > student


def test_kd_teacher_flop_provider_uses_teacher_graph_only() -> None:
    result = cifar10._cifar_resnet_flop_provider(
        config=SimpleNamespace(
            training=SimpleNamespace(
                update_rule="sgd",
                weight_decay=5.0e-4,
                grad_clip_norm=0.0,
            ),
            optimizer=SimpleNamespace(
                weight_decay_mode="coupled",
                weight_decay_scope="all_trainable",
                grad_clip_scope="none",
            ),
            cat=None,
        ),
        coordinate_count=100,
        unit_ids=(),
        extension="teacher_prerequisite",
        step=0,
        examples=2,
        runtime=None,
        selection=None,
        estimate=None,
        flop_facts={
            "coupled_active_coordinates": 100,
            "coupled_dormant_coordinates": 0,
            "decoupled_coordinates": 0,
        },
    )

    assert result.operation_flops["cifar_resnet18_student_forward"] == 0
    assert result.operation_flops["cifar_resnet34_teacher_forward"] == cifar10._cifar_resnet34_forward_flops(2)


def test_cifar_selected_gradient_uses_selected_block_formula() -> None:
    selection = SimpleNamespace(
        diagnostics=SimpleNamespace(
            selected_unit_ids=("basic_block:stage2:0",),
        ),
    )
    runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda _step: False))
    result = cifar10._cifar_selected_gradient_flops(
        ("basic_block:stage2:0",),
        selection,
        runtime,
        step=2,
        batch=3,
    )
    proxy = 2 * 3 * 1_000_000

    assert result == cifar10._cifar_block_gradient_flops(
        batch=3,
        input_channels=64,
        output_channels=128,
        side=16,
        stride=2,
    )
    assert result != proxy


def test_cifar_loss_sampling_flops_use_sample_weight_ledger() -> None:
    result = cifar10._cifar_resnet_flop_provider(
        config=SimpleNamespace(
            training=SimpleNamespace(
                update_rule="sgd",
                weight_decay=0.0,
                grad_clip_norm=0.0,
            ),
            optimizer=SimpleNamespace(weight_decay_mode="none", weight_decay_scope="none", grad_clip_scope="none"),
            cat=None,
            protocol=SimpleNamespace(values={"sampler": "uniform"}),
        ),
        coordinate_count=100,
        unit_ids=(),
        extension="loss_sampling",
        step=0,
        examples=5,
        runtime=None,
        selection=None,
        estimate=None,
    )

    assert result.operation_flops["cifar_sample_weight_loss"] == cifar10.sample_weight_loss_flops(5)
    assert result.section_flops["loss"] is None


def test_loss_sampling_descriptor_reports_realised_batch_examples() -> None:
    """The GPU slice descriptor reports the examples consumed by one batch."""

    assert cifar10._cifar_sampling_work_counts((3, 128, 256)) == (128, 0)


def test_kd_objective_matches_closed_batchmean_formula() -> None:
    student = torch.tensor([[2.0, -1.0], [0.5, 1.5]], requires_grad=True)
    teacher = torch.tensor([[1.0, 0.0], [-0.5, 2.0]])
    labels = torch.tensor([0, 1])
    objective = cifar10.KnowledgeDistillationObjective(
        teacher=None, temperature=4.0, weight=0.5, label_smoothing=0.1
    )
    actual = objective(student, labels, teacher_logits=teacher)

    supervised = nn.functional.cross_entropy(student, labels, label_smoothing=0.1)
    expected_kl = nn.functional.kl_div(
        nn.functional.log_softmax(student / 4.0, dim=1),
        nn.functional.softmax(teacher / 4.0, dim=1),
        reduction="batchmean",
    )
    expected = 0.5 * supervised + 0.5 * 16.0 * expected_kl
    assert float(actual.detach()) == pytest.approx(float(expected.detach()), rel=1e-6)


@pytest.mark.cuda
def test_kd_objective_cuda_adjoint_matches_autograd() -> None:
    """Compare CUDA objective adjoints against autograd for KD and weighted loss."""
    student = torch.tensor([[2.0, -1.0], [0.5, 1.5]], requires_grad=True)
    teacher = torch.tensor([[1.0, 0.0], [-0.5, 2.0]])
    labels = torch.tensor([0, 1])
    objective = cifar10.KnowledgeDistillationObjective(
        teacher=None, temperature=4.0, weight=0.5, label_smoothing=0.1
    )
    for teacher_values in (None, teacher.cuda()):
        cuda_student = student.detach().cuda().requires_grad_(True)
        cuda_labels = labels.cuda()
        expected_loss = objective(cuda_student, cuda_labels, teacher_logits=teacher_values)
        expected_adjoint, = torch.autograd.grad(expected_loss, cuda_student)
        actual_adjoint = objective.logits_adjoint(cuda_student.detach(), cuda_labels,
                                                   teacher_logits=teacher_values)
        torch.testing.assert_close(actual_adjoint, expected_adjoint, rtol=1e-6, atol=1e-7)
    weights = torch.tensor([0.4, 1.7], device="cuda")
    cuda_student = student.detach().cuda().requires_grad_(True)
    weighted_loss = (weights * nn.functional.cross_entropy(
        cuda_student, labels.cuda(), reduction="none", label_smoothing=0.1)).mean()
    expected_adjoint, = torch.autograd.grad(weighted_loss, cuda_student)
    actual_adjoint = cifar10._cross_entropy_logits_adjoint(
        cuda_student.detach(), labels.cuda(), label_smoothing=0.1, sample_weight=weights)
    torch.testing.assert_close(actual_adjoint, expected_adjoint, rtol=1e-6, atol=1e-7)


def test_no_kd_objective_is_label_smoothed_cross_entropy_alone() -> None:
    """A no-teacher objective retains only the declared label-smoothed CE term."""

    student = torch.tensor([[2.0, -1.0], [0.5, 1.5]])
    labels = torch.tensor([0, 1])
    objective = cifar10.KnowledgeDistillationObjective(
        teacher=None, temperature=4.0, weight=0.5, label_smoothing=0.1
    )

    actual = objective(student, labels, teacher_logits=None)
    expected = nn.functional.cross_entropy(student, labels, label_smoothing=0.1)

    torch.testing.assert_close(actual, expected)


def test_loss_sampler_draws_replay_and_duplicate_ema_updates_are_sequential() -> None:
    first = cifar10.LossPrioritisedSampler(
        example_count=10,
        draws_per_epoch=20,
        epoch_count=2,
        root_seed=17,
        device="cpu",
    )
    second = cifar10.LossPrioritisedSampler(
        example_count=10,
        draws_per_epoch=20,
        epoch_count=2,
        root_seed=17,
        device="cpu",
    )
    first.loss_ema.copy_(torch.arange(10, dtype=torch.float32))
    second.loss_ema.copy_(first.loss_ema)
    draw1 = first.draw_epoch(0)
    draw2 = second.draw_epoch(0)
    assert torch.equal(draw1.example_ids, draw2.example_ids)
    assert torch.equal(draw1.importance_weights, draw2.importance_weights)
    assert draw1.example_ids.shape == (20,)
    assert torch.isfinite(draw1.importance_weights).all()

    first.loss_ema.fill_(1.0)
    first.update(torch.tensor([3, 3, 3]), torch.tensor([2.0, 4.0, 8.0]))
    expected = 0.9 * (0.9 * (0.9 * 1.0 + 0.1 * 2.0) + 0.1 * 4.0) + 0.1 * 8.0
    assert float(first.loss_ema[3]) == pytest.approx(expected)


@pytest.mark.cuda
def test_loss_sampler_native_update_preserves_id_order_on_cuda() -> None:
    """The CUDA producer applies each duplicate EMA in sorted-ID order."""
    from cat.kernels.build import ensure_lowrank_extension_loaded

    ensure_lowrank_extension_loaded()
    ema = torch.full((4,), 1.0, dtype=torch.float32, device="cuda")
    sorted_ids = torch.tensor([1, 1, 3, 3, 3], dtype=torch.int64, device="cuda")
    sorted_values = torch.tensor([2.0, 4.0, 2.0, 4.0, 8.0], dtype=torch.float32, device="cuda")
    update_count = torch.tensor(5, dtype=torch.int64, device="cuda")

    torch.ops.CAT.loss_sampler_sequential_ema_update_out(
        ema, sorted_ids, sorted_values, update_count, 0.9
    )
    torch.cuda.synchronize()

    expected = torch.ones(4, dtype=torch.float32)
    for coordinate, value in ((1, 2.0), (1, 4.0), (3, 2.0), (3, 4.0), (3, 8.0)):
        expected[coordinate] = 0.9 * expected[coordinate] + 0.1 * value
    torch.testing.assert_close(
        ema,
        expected.to(device="cuda"),
        rtol=0.0,
        atol=0.0,
    )


def test_loss_sampler_keeps_draw_and_duplicate_workspaces_setup_owned() -> None:
    """Sampling and duplicate reduction reuse persistent buffers after setup."""
    sampler = cifar10.LossPrioritisedSampler(
        example_count=10,
        draws_per_epoch=20,
        epoch_count=1,
        root_seed=17,
        device="cpu",
    )
    pointers = {
        name: getattr(sampler, name).data_ptr()
        for name in ("last_sorted_ids", "last_cdf", "_draw_ids", "_draw_weights", "_draw_probabilities",
                     "_update_order", "_sorted_ids", "_sorted_values", "_update_count")
    }
    sampler.draw_epoch(0)
    sampler.update(torch.tensor([3, 3, 3]), torch.tensor([2.0, 4.0, 8.0]))
    assert pointers == {
        name: getattr(sampler, name).data_ptr()
        for name in pointers
    }


def test_loss_sampler_seed_table_is_epoch_draw_ordered_and_setup_staged(
    repository_root: Path,
) -> None:
    """Loss sampling stages checked seed rows before the training loop consumes them."""

    sampler = cifar10.LossPrioritisedSampler(
        example_count=10,
        draws_per_epoch=4,
        epoch_count=2,
        root_seed=17,
        device="cpu",
    )
    expected = torch.tensor(
        [
            [derive_seed(17, "loss_sampler", epoch, draw) for draw in range(4)]
            for epoch in range(2)
        ],
        dtype=torch.int64,
    )
    assert sampler.draw_seed_table.shape == (2, 4)
    assert torch.equal(sampler.draw_seed_table.cpu(), expected)
    assert torch.all(sampler.draw_seed_table >= 0)

    for path in sorted(
        (repository_root / "configs/paper-suite/cifar10_loss_sampling").rglob("experiment.toml")
    ):
        document = load_toml(path)
        if document["protocol"]["sampler"] == "loss_prioritised":
            assert document["protocol"]["draws_per_epoch"] == 50_000, path

    build_source = inspect.getsource(cifar10._build_cifar_extension_workload)
    assert "_build_cuda_sampling_data(config)" in build_source
    assert build_source.index("_build_cuda_sampling_data(config)") < build_source.index(
        "total_steps = planned_steps(config, train_loader)"
    )
    runner_source = (
        repository_root / "src" / "experiments" / "runner.py"
    ).read_text(encoding="utf-8")
    assert runner_source.index("recorder_factory = _ordinary_recorder_factory(config, result_dir)") < runner_source.index(
        "workload = _build_workload(config, recorder_factory=recorder_factory)"
    ) < runner_source.index("run_training(")


def test_uniform_sampling_keeps_one_seeded_permutation_and_final_tail() -> None:
    """Uniform CIFAR sampling keeps all IDs and the declared final short batch."""

    plan = cifar10._EpochBatchPlan(draws_per_epoch=50_000, batch_size=128)
    batches = tuple(plan)

    assert len(batches) == 391
    assert batches[0] == (0, 0, 128)
    assert batches[-1] == (0, 49_920, 50_000)

    source = inspect.getsource(cifar10._CUDACIFARSamplingController)
    prepare_source = inspect.getsource(cifar10._CUDACIFARSamplingController._prepare_epoch)
    assert "uniform_epoch_seeds" in source
    assert "torch.randperm(self.example_count" in prepare_source
    assert "self._draw_weights.fill_(1.0)" in prepare_source
    assert "loss_ema" not in source


def test_loss_sampling_uses_declared_importance_weights_and_weighted_mean() -> None:
    """Loss-prioritised draws use p^-1/2 weights and an arithmetic weighted mean."""

    sampler = cifar10.LossPrioritisedSampler(
        example_count=10,
        draws_per_epoch=20,
        epoch_count=1,
        root_seed=17,
        device="cpu",
    )
    draw = sampler.draw_epoch(0)

    expected_weights = ((1.0 / 10.0) / draw.draw_probabilities).pow(0.5).to(torch.float32)
    torch.testing.assert_close(draw.importance_weights, expected_weights)

    source = inspect.getsource(cifar10._build_cifar_extension_workload)
    assert "return (batch[\"sample_weight\"] * per_example).mean()" in source
    assert "batch[\"sample_weight\"].sum()" not in source


def test_loss_sampling_augmentation_plan_has_no_per_example_cpu_draw_loop() -> None:
    source = inspect.getsource(cifar10._build_augmentation_plan)
    tree = ast.parse(source)
    loops = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id in {"example_id", "example_ids"}
    ]

    assert not loops
    assert 'torch.Generator(device="cpu")' not in source
    assert "torch.Generator(device='cpu')" not in source
    assert "manual_seed(\n                derive_seed(root_seed, \"cifar_augmentation\", epoch, example_id" not in source


def test_loss_sampling_claim_path_keeps_state_and_draws_on_cuda_without_host_loops() -> None:
    controller_source = inspect.getsource(cifar10._CUDACIFARSamplingController)
    sampler_source = inspect.getsource(cifar10.LossPrioritisedSampler)

    assert 'device="cuda"' in controller_source
    assert 'images.to(device="cuda"' in controller_source
    for method in ("draw_epoch", "update", "materialise"):
        owner = (
            cifar10.LossPrioritisedSampler
            if method != "materialise"
            else cifar10._CUDACIFARSamplingController
        )
        method_source = inspect.getsource(getattr(owner, method))
        assert ".cpu()" not in method_source
        assert ".numpy()" not in method_source
        assert ".tolist()" not in method_source
        assert "for example_id" not in method_source
    assert 'device="cpu"' not in controller_source
    assert "for example_id" not in sampler_source


def _loss_sampling_config(sampler: str = "loss_prioritised") -> Any:
    return SimpleNamespace(
        experiment=SimpleNamespace(seed=23),
        data=DataConfig(
            dataset="CIFAR10",
            root="data",
            prepared_manifest="data/manifest.json",
            batch_size=4,
            eval_batch_size=4,
            num_workers=0,
            pin_memory=False,
        ),
        training={"max_steps": 0, "epochs": 2},
        protocol={
            "sampler": sampler,
            "draws_per_epoch": 8,
            "ema_beta": 0.9,
            "epsilon": 1.0e-3,
            "importance_gamma": 0.5,
            "alpha": 1.0,
            "bin_probabilities": (0.05, 0.10, 0.20, 0.25, 0.40),
            "initial_loss": 1.0,
        },
    )


@pytest.mark.cuda
def test_cuda_loss_sampling_controller_keeps_claim_state_on_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")

    cifar10._require_cifar_extension_native_ops(extension="loss_sampling", cat_enabled=False, baseline_cpp=False)
    images = torch.arange(8 * 3 * 32 * 32, dtype=torch.uint8).reshape(8, 3, 32, 32)
    labels = torch.arange(8, dtype=torch.int64)
    source_ids = torch.arange(8, dtype=torch.int64)
    controller = cifar10._CUDACIFARSamplingController(_loss_sampling_config(), images, labels, source_ids)
    batch = controller.materialise((0, 0, 4))

    cuda_tensors = (
        controller.images,
        controller.labels,
        controller.source_ids,
        controller._draw_ids,
        controller._draw_weights,
        controller.augmentation_top,
        controller.augmentation_left,
        controller.augmentation_flip,
        controller.sampler.loss_ema,
        controller.sampler.draw_seed_table,
        controller.sampler._probabilities,
        controller.sampler.last_sorted_ids,
        controller.sampler.last_cdf,
        batch["inputs"],
        batch["labels"],
        batch["example_ids"],
        batch["sampling_positions"],
        batch["sample_weight"],
    )
    assert all(tensor.is_cuda for tensor in cuda_tensors)
    assert batch["inputs"].shape == (4, 3, 32, 32)


@pytest.mark.cuda
def test_cuda_sampling_materialise_path_is_shared_by_uniform_and_loss_policies() -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")

    cifar10._require_cifar_extension_native_ops(extension="loss_sampling", cat_enabled=False, baseline_cpp=False)
    images = torch.arange(8 * 3 * 32 * 32, dtype=torch.uint8).reshape(8, 3, 32, 32)
    labels = torch.arange(8, dtype=torch.int64)
    source_ids = torch.arange(8, dtype=torch.int64)
    uniform = cifar10._CUDACIFARSamplingController(_loss_sampling_config("uniform"), images, labels, source_ids)
    prioritised = cifar10._CUDACIFARSamplingController(_loss_sampling_config(), images, labels, source_ids)

    uniform_batch = uniform.materialise((0, 0, 4))
    prioritised_batch = prioritised.materialise((0, 0, 4))

    assert set(uniform_batch) == set(prioritised_batch)
    assert all(value.is_cuda for value in uniform_batch.values())
    assert all(value.is_cuda for value in prioritised_batch.values())
    assert uniform.materialise.__func__ is prioritised.materialise.__func__


@pytest.mark.cuda
def test_cuda_augmentation_plan_is_seeded_bounded_and_index_addressable() -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")

    cifar10._require_cifar_extension_native_ops(extension="loss_sampling", cat_enabled=False, baseline_cpp=False)
    source_ids = torch.arange(8, dtype=torch.int64, device="cuda")
    first = cifar10._build_augmentation_plan(root_seed=31, epoch_count=2, source_ids=source_ids)
    second = cifar10._build_augmentation_plan(root_seed=31, epoch_count=2, source_ids=source_ids)
    ids = torch.tensor([7, 0, 3, 3], dtype=torch.int64, device="cuda")

    for actual, expected in zip(first, second, strict=True):
        assert actual.is_cuda
        assert torch.equal(actual, expected)
    assert int(first[0].min()) >= 0 and int(first[0].max()) <= 8
    assert int(first[1].min()) >= 0 and int(first[1].max()) <= 8
    assert first[2].dtype is torch.bool
    assert first[0][1].index_select(0, ids).is_cuda
    assert first[1][1].index_select(0, ids).is_cuda
    assert first[2][1].index_select(0, ids).is_cuda


def test_loss_sampling_claim_path_fails_loudly_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cifar10.torch.cuda, "is_available", lambda: False)
    images = torch.zeros((8, 3, 32, 32), dtype=torch.uint8)
    labels = torch.arange(8, dtype=torch.int64)

    with pytest.raises(cifar10.CATConfigurationError, match="CUDA is required.*CPU fallback is unsupported"):
        cifar10._CUDACIFARSamplingController(_loss_sampling_config(), images, labels, labels)


def _optimiser_config() -> Any:
    return SimpleNamespace(
        use_case=UseCaseConfig(name="tiny", protocol_id="tiny"),
        training=SimpleNamespace(
            update_rule="momentum",
            learning_rate=0.1,
            weight_decay=0.5,
            grad_clip_norm=0.0,
            lr_schedule=SimpleNamespace(kind="constant"),
        ),
        optimizer=SimpleNamespace(
            rule="momentum",
            learning_rate=0.1,
            weight_decay=0.5,
            grad_clip_norm=0.0,
            momentum=0.0,
            beta1=None,
            beta2=None,
            eps=None,
            adam_bias_correction=None,
            lr_schedule=SimpleNamespace(kind="constant"),
            weight_decay_mode="coupled",
            weight_decay_scope="all_trainable",
            grad_clip_scope="none",
        ),
    )


def test_reference_momentum_applies_coupled_weight_decay_to_the_gradient() -> None:
    model = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[2.0, -2.0]]))
    config = _optimiser_config()
    parameter_map = _baseline_geometry(model, config, model_name="tiny")
    optimiser = ReferenceOptimiser(model, parameter_map, config, steps_per_epoch=1)

    optimiser.apply_full(torch.tensor([1.0, 1.0]), step=0, planned_steps=1)
    assert torch.allclose(model.weight, torch.tensor([[1.8, -2.0]]))


def test_reference_full_update_does_not_use_indexed_parameter_updates() -> None:
    """A full teacher update uses contiguous tensor updates for throughput."""

    model = nn.Linear(8, 4, bias=True)
    config = _optimiser_config()
    parameter_map = _baseline_geometry(model, config, model_name="tiny")
    optimiser = ReferenceOptimiser(model, parameter_map, config, steps_per_epoch=1)

    with torch.profiler.profile() as profile:
        optimiser.apply_full(torch.ones(parameter_map.total_coordinates), step=0, planned_steps=1)

    assert not any(event.key == "aten::index_add_" for event in profile.key_averages())


def test_reference_all_trainable_decay_includes_bias_coordinates() -> None:
    model = nn.Linear(1, 1, bias=True)
    with torch.no_grad():
        model.weight.fill_(2.0)
        model.bias.fill_(3.0)
    config = _optimiser_config()
    parameter_map = _baseline_geometry(model, config, model_name="tiny")
    optimiser = ReferenceOptimiser(model, parameter_map, config, steps_per_epoch=1)

    optimiser.apply_full(torch.zeros(2), step=0, planned_steps=1)
    assert torch.allclose(model.weight, torch.tensor([[1.9]]))
    assert torch.allclose(model.bias, torch.tensor([2.85]))


def test_reference_positive_clipping_keeps_norm_scaling_on_the_tensor_device() -> None:
    """Reference clipping scales the complete stream before the optimiser step."""

    model = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    config = _optimiser_config()
    config.training.grad_clip_norm = 0.5
    config.optimizer.grad_clip_norm = 0.5
    config.optimizer.grad_clip_scope = "exact_only"
    parameter_map = _baseline_geometry(model, config, model_name="tiny")
    optimiser = ReferenceOptimiser(model, parameter_map, config, steps_per_epoch=1)

    facts = optimiser.apply_full(torch.tensor([3.0, 4.0]), step=0, planned_steps=1)

    torch.testing.assert_close(model.weight, torch.tensor([[-0.03, -0.04]]))
    assert facts["physical_norm_flops"] == 6
