"""CPU-safe WikiText-2 preprocessing, graph, routing and map tests."""

from __future__ import annotations

from cat.coordinates import _prepare_geometry

import json
import ast
import inspect
import textwrap
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cat.common import CATConfigurationError, CATSetupError, derive_seed
from cat.flops import ffn_block_flops, moe_expert_flops
from cat.index_domain import _CompactIndexDomain as CompactIndexDomain, domains_partition
from cat.selectors.base import SelectorDiagnostics
from experiments.metrics.evidence import language_activity_row, write_language_activity
from experiments.measurements import UnifiedMeasurements
from experiments.config import UseCaseConfig
from experiments.config import load_and_validate_config
from experiments.workloads import StepSeededDropout, wikitext2
from experiments.workloads._reference import public_cat_options, trainable_spans


@pytest.mark.parametrize("condition", ("sparse_cat", "baseline_cpp", "baseline_torch"))
def test_host_wikitext_activity_worker_config(condition: str, tmp_path: Path) -> None:
    """Worker fixtures resolve the pinned schedule and sparse CAT run."""
    from copy import deepcopy
    from cat.optimisers.schedule import resolve_learning_rate
    from experiments.config import ConfigError, validate_resolved_config
    from experiments.runner import _validate_run_output_root
    from experiments.workloads._reference import optimizer_options

    source = Path(f"configs/test-suite/moe_wikitext2/activity_{condition}/experiment.toml")
    config = load_and_validate_config(source)
    assert config.use_case.protocol_id == "moe_wikitext2"
    assert config.training.max_steps == 201
    assert config.data.subset.train_examples == 256
    assert config.data.num_workers == 0
    assert config.data.batch_size == 32
    checkpoints = wikitext2._wikitext_checkpoint_schedule(config, steps_per_epoch=3, planned_step_count=201)
    assert checkpoints[201] == "epoch_67"
    assert config.optimizer.lr_schedule.warmup_epochs == 5
    resolved = replace(config, training=replace(config.training, steps_per_epoch=3))
    for builder in (optimizer_options, wikitext2._wikitext_optimizer_options):
        options = builder(resolved)
        assert options.lr_schedule.warmup_optimizer_steps == 15
        rates = [resolve_learning_rate(options, completed_optimizer_steps=step, planned_optimizer_steps=201)
                 for step in (0, 14, 15)]
        assert rates == pytest.approx([1e-5, 0.01, 0.01])
        with pytest.raises(CATConfigurationError, match="warmup_optimizer_steps"):
            resolve_learning_rate(options, completed_optimizer_steps=0, planned_optimizer_steps=4)
    _validate_run_output_root(tmp_path / "results")
    if condition == "sparse_cat":
        assert config.cat.warmup_steps == 200
        assert config.cat.active_ratio == 0.5
        assert config.cat.selector["name"] == "max_var"
        raw = deepcopy(config.raw)
        raw["CAT"]["warmup_steps"] = 0
        with pytest.raises(ConfigError, match="warmup"):
            validate_resolved_config(raw, source_config=source)
    else:
        assert config.cat is None
        assert config.control.kind == condition


@pytest.mark.parametrize("protocol_id", ("transformer_wikitext2", "moe_wikitext2"))
def test_wikitext_pinned_optimiser_gate_accepts_only_claimed_baseline_cards(protocol_id: str) -> None:
    config = SimpleNamespace(
        cat=None,
        use_case=UseCaseConfig(name="transformer_wikitext2", protocol_id=protocol_id),
        control=SimpleNamespace(kind="baseline_torch"),
    )
    assert wikitext2._uses_pinned_wikitext_optimiser(config)


@pytest.mark.parametrize(
    "config",
    (
        SimpleNamespace(
            cat=None,
            use_case=UseCaseConfig(name="transformer_wikitext2", protocol_id="transformer_wikitext2"),
            control=SimpleNamespace(kind="baseline_cpp"),
        ),
        SimpleNamespace(
            cat={"compute_level": "tensor"},
            use_case=UseCaseConfig(name="transformer_wikitext2", protocol_id="transformer_wikitext2"),
            control=SimpleNamespace(kind="baseline_torch"),
        ),
        SimpleNamespace(
            cat=None,
            use_case=UseCaseConfig(name="mnist_mlp", protocol_id="mnist_mlp"),
            control=SimpleNamespace(kind="baseline_torch"),
        ),
    ),
)
def test_wikitext_pinned_optimiser_gate_rejects_other_routes(config: Any) -> None:
    assert not wikitext2._uses_pinned_wikitext_optimiser(config)


def test_wikitext_loads_native_dropout_before_every_route_checks_it() -> None:
    """Baseline Torch still uses the CAT-owned seeded-dropout operations."""

    source = inspect.getsource(wikitext2._build_workload)
    assert "ensure_lowrank_extension_loaded()" in source
    assert source.index("ensure_lowrank_extension_loaded()") < source.index(
        'require_registered_ops(("step_seeded_dropout_backward_out", "step_seeded_dropout_out"))'
    )
    native_gate = source.index("if native_execution:")
    dropout_check = source.index(
        'require_registered_ops(("step_seeded_dropout_backward_out", "step_seeded_dropout_out"))'
    )
    assert native_gate > dropout_check


def test_cuda_moe_forward_has_no_dynamic_route_compaction() -> None:
    """CUDA MoE routing must keep route metadata in setup-owned buffers."""

    source = inspect.getsource(wikitext2._Top2MoEFFN.forward)
    forbidden = (
        "masked_select",
        "torch.nonzero",
        "torch.unique",
    )
    assert not [token for token in forbidden if token in source]
    assert "moe_expert_dispatch_out" in source


@pytest.mark.parametrize(
    "relative_path",
    (
        "configs/test-suite/transformer_wikitext2/baseline_torch/experiment.toml",
        "configs/test-suite/transformer_wikitext2/baseline_cpp/experiment.toml",
        "configs/test-suite/transformer_wikitext2/reference_condition/experiment.toml",
        "configs/test-suite/transformer_wikitext2/native_reference_condition/experiment.toml",
        "configs/test-suite/moe_wikitext2/baseline_torch/experiment.toml",
        "configs/test-suite/moe_wikitext2/baseline_cpp/experiment.toml",
        "configs/test-suite/moe_wikitext2/reference_condition/experiment.toml",
        "configs/test-suite/moe_wikitext2/native_reference_condition/experiment.toml",
    ),
)
def test_bounded_wikitext_schedule_has_room_for_declared_warmup(relative_path: str) -> None:
    """The measured three-batch epoch leaves room after five warmup epochs."""

    config = load_and_validate_config(relative_path)
    assert config.data is not None
    assert config.data.subset is not None
    assert config.data.subset.train_examples == 256
    steps_per_epoch = 3
    warmup_steps = config.optimizer.lr_schedule.warmup_epochs * steps_per_epoch
    assert config.training.max_steps > warmup_steps


def _single_wikitext_batch(_config: Any) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor]]]:
    train = [(torch.zeros((32, 128), dtype=torch.int64), torch.zeros((32, 128), dtype=torch.int64))]
    validation = [(torch.zeros((32, 128), dtype=torch.int64), torch.zeros((32, 128), dtype=torch.int64))]
    return train, validation


def _short_wikitext_batch(config: Any) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor]]]:
    assert config.data is not None
    batch_size = min(3, int(config.data.batch_size))
    train = [
        (
            torch.zeros((batch_size, wikitext2._SEQUENCE_LENGTH), dtype=torch.int64),
            torch.zeros((batch_size, wikitext2._SEQUENCE_LENGTH), dtype=torch.int64),
        )
    ]
    validation = [
        (
            torch.zeros((batch_size, wikitext2._SEQUENCE_LENGTH), dtype=torch.int64),
            torch.zeros((batch_size, wikitext2._SEQUENCE_LENGTH), dtype=torch.int64),
        )
    ]
    return train, validation


def _config(protocol_id: str) -> Any:
    name = "moe_wikitext2" if protocol_id.startswith("moe") else "transformer_wikitext2"
    unit = "expert" if protocol_id.startswith("moe") else "transformer_natural_component"
    return SimpleNamespace(
        use_case=UseCaseConfig(name=name, protocol_id=protocol_id),
        cat=SimpleNamespace(selector={"unit": unit}, closure="gradient"),
    )


def test_wikitext_optimizer_options_rejects_missing_control_field() -> None:
    """Require every optimiser control to be present in the resolved input."""

    config = _wikitext_route_config("transformer-baseline-cpp", compute_level="cpp_kernel")
    config = replace(config, training=replace(config.training, steps_per_epoch=1))
    config = replace(
        config,
        optimizer=SimpleNamespace(
            rule="sgd",
            learning_rate=0.01,
            weight_decay=0.0,
            grad_clip_norm=0.0,
            grad_clip_scope="none",
            weight_decay_scope="none",
            lr_schedule=SimpleNamespace(kind="constant"),
        ),
    )

    with pytest.raises(AttributeError, match="weight_decay_mode"):
        wikitext2._wikitext_optimizer_options(config)


class _StepMoEFacts:
    """Small model double that serves MoE route facts by exact step."""

    layers = (object(), object(), object(), object(), object(), object())

    def __init__(self, facts_by_step: Mapping[int, tuple[tuple[int, int, int, int], ...]]) -> None:
        """Store exact-step MoE route facts for FLOP provider tests."""

        self._facts_by_step = dict(facts_by_step)

    def moe_route_count_facts_for_step(self, global_step: int) -> tuple[tuple[int, int, int, int], ...]:
        """Return route facts for one step or fail like the workload model."""

        try:
            return self._facts_by_step[int(global_step)]
        except KeyError as exc:
            raise CATConfigurationError(f"missing MoE route facts for global_step={global_step}") from exc


def _wikitext_route_config(route_id: str, *, compute_level: str) -> Any:
    """Return one configured WikiText native or tensor diagnostic route."""

    route_key_by_id = {
        "transformer-baseline-cpp": ("transformer_wikitext2", "baseline", "None", compute_level),
        "transformer-natural-component-gradient-cpp": (
            "transformer_wikitext2",
            "transformer_natural_component",
            "gradient",
            compute_level,
        ),
        "transformer-attention-head-gradient-cpp": (
            "transformer_wikitext2",
            "attention_head",
            "gradient",
            compute_level,
        ),
        "transformer-ffn-block-parameter-cpp": (
            "transformer_wikitext2",
            "ffn_block",
            "parameter",
            compute_level,
        ),
        "moe-baseline-cpp": ("moe_wikitext2", "baseline", "None", compute_level),
        "moe-expert-gradient-cpp": ("moe_wikitext2", "expert", "gradient", compute_level),
        "moe-expert-parameter-cpp": ("moe_wikitext2", "expert", "parameter", compute_level),
        "moe-attention-head-gradient-cpp": ("moe_wikitext2", "attention_head", "gradient", compute_level),
    }
    protocol_id, unit, closure, level = route_key_by_id[route_id]
    family = "moe_wikitext2" if protocol_id.startswith("moe") else "transformer_wikitext2"
    if unit == "baseline":
        suffix = "baseline_cpp" if compute_level == "cpp_kernel" else "baseline_torch"
        config = load_and_validate_config(f"configs/test-suite/{family}/{suffix}/experiment.toml")
        config = replace(config, training=replace(config.training, max_steps=1))
        return config
    suffix = "native_reference_condition" if compute_level == "cpp_kernel" else "reference_condition"
    config = load_and_validate_config(f"configs/test-suite/{family}/{suffix}/experiment.toml")
    config = replace(config, training=replace(config.training, max_steps=1))
    seed = int(config.experiment.seed) + tuple(route_key_by_id).index(route_id)
    config = replace(config, experiment=replace(config.experiment, seed=seed))
    config = replace(config, cat=replace(config.cat, compute_level=level, closure=closure))
    config.cat.selector["unit"] = unit
    if unit == "expert" and closure == "parameter":
        config.cat.selector["name"] = "random_sparse_architectural"
        config.cat.selector["schedule"] = "global"
    return config

def _run_wikitext_one_batch_exact(workload: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one configured WikiText batch and return exact values and active ids."""

    runtime = workload.metadata["cat_runtime"]
    batch = workload.data_to_device(next(iter(workload.train_loader)), step=0)
    if runtime is not None:
        if hasattr(runtime, "begin_step"):
            runtime.begin_step(0)
            selection = runtime.select(0)
        else:
            runtime._select(0)
            selection = runtime._last_selection
        positions = torch.arange(selection.active_indices.numel(), device="cuda")
        active = selection.active_indices.masked_select(positions < selection.diagnostics.active_count_device)
    else:
        selection = None
        active = torch.arange(workload._geometry.total_coordinates, dtype=torch.int64, device="cuda")
    prediction = workload.forward(selection, batch, step=0)
    loss = workload.loss(prediction, batch, step=0)
    exact = workload.acquire_exact(selection, loss, step=0)
    torch.cuda.synchronize()
    return exact.detach(), active.detach()


def _reject_hidden_gradient_api(*_args: Any, **_kwargs: Any) -> None:
    """Fail when a CAT exact route reaches a hidden dense-gradient API."""

    raise AssertionError("hidden gradient API call")


def _patch_tiny_wikitext_transformer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch WikiText module constants to a tiny valid Transformer shape."""

    monkeypatch.setattr(wikitext2, "_SEQUENCE_LENGTH", 8)
    monkeypatch.setattr(wikitext2, "_D_MODEL", 32)
    monkeypatch.setattr(wikitext2, "_HEAD_COUNT", 4)
    monkeypatch.setattr(wikitext2, "_HEAD_WIDTH", 8)
    monkeypatch.setattr(wikitext2, "_FFN_WIDTH", 64)
    monkeypatch.setattr(wikitext2, "_VOCABULARY_SIZE", 128)


def _patch_route_only_wikitext_transformer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch WikiText module constants to the smallest route-valid shape."""

    monkeypatch.setattr(wikitext2, "_SEQUENCE_LENGTH", 1)
    monkeypatch.setattr(wikitext2, "_D_MODEL", 1)
    monkeypatch.setattr(wikitext2, "_HEAD_COUNT", 1)
    monkeypatch.setattr(wikitext2, "_HEAD_WIDTH", 1)
    monkeypatch.setattr(wikitext2, "_FFN_WIDTH", 64)
    monkeypatch.setattr(wikitext2, "_VOCABULARY_SIZE", 4)
    monkeypatch.setattr(wikitext2, "_TRANSFORMER_LAYER_COUNT", 1)


def _apply_tiny_wikitext_protocol(config: Any) -> None:
    """Align the loaded protocol card with the patched tiny fixture constants."""

    object.__setattr__(config.protocol, "values", dict(config.protocol.values))
    config.protocol.values["vocabulary_size"] = wikitext2._VOCABULARY_SIZE
    config.protocol.values["sequence_length"] = wikitext2._SEQUENCE_LENGTH
    config.protocol.values["d_model"] = wikitext2._D_MODEL
    config.protocol.values["layer_count"] = wikitext2._TRANSFORMER_LAYER_COUNT
    config.protocol.values["head_count"] = wikitext2._HEAD_COUNT
    config.protocol.values["ffn_width"] = wikitext2._FFN_WIDTH


def _tiny_selected_route_config() -> Any:
    """Return a one-step tensor CAT config for the tiny WikiText fixture."""

    config = _wikitext_route_config("transformer-natural-component-gradient-cpp", compute_level="tensor")
    _apply_tiny_wikitext_protocol(config)
    config = replace(
        config,
        training=replace(config.training, max_steps=1, update_rule="adamw"),
    )
    config = replace(config, optimizer=replace(config.optimizer, rule="adamw"))
    assert config.data is not None
    config = replace(config, data=replace(config.data, batch_size=1, eval_batch_size=1))
    config = replace(config, cat=replace(config.cat, active_count=32, active_ratio=None))
    config.cat.estimator["name"] = "zero"
    assert config.cat.selector["unit"] == "transformer_natural_component"
    return config


def _prepare_wikitext_step(workload: Any) -> tuple[Any, Mapping[str, torch.Tensor], torch.Tensor]:
    """Run data staging, selection, dropout setup and forward loss for one batch."""

    runtime = workload.metadata["cat_runtime"]
    if runtime is None:
        raise AssertionError("test requires a CAT runtime")
    batch = workload.data_to_device(next(iter(workload.train_loader)), step=0)
    runtime.begin_step(0)
    selection = runtime.select(0)
    prediction = workload.forward(selection, batch, step=0)
    loss = workload.loss(prediction, batch, step=0)
    return selection, batch, loss


def _patch_test_tensor_runtime_setup(
        monkeypatch: pytest.MonkeyPatch,
        lowrank_setup_calls: list[str],
        ) -> None:
    """Patch runtime construction while preserving constructed route metadata."""

    def reject_lowrank_setup(*_args: Any, **_kwargs: Any) -> None:
        """Fail if the route proof reaches native setup."""

        lowrank_setup_calls.append("called")
        raise AssertionError("native setup call")

    def allow_dropout_preflight(required_ops: tuple[str, ...]) -> None:
        """Allow dropout-only preflight while rejecting native exact setup."""

        if frozenset(required_ops) in {
            frozenset({"step_seeded_dropout_backward_out", "step_seeded_dropout_out"}),
            frozenset({"compact_indexed_values_copy_out"}),
        }:
            return
        reject_lowrank_setup(required_ops)

    def build_test_tensor_runtime(**kwargs: Any) -> _TestWikiTextTensorRuntime:
        """Build the route-only runtime through the workload public-CAT hook."""

        config = kwargs["config"]
        model = kwargs["model"]
        options, _selector, _estimator, _distribution = public_cat_options(config)
        options = replace(options, planned_steps=int(kwargs["planned_steps"]))
        geometry = wikitext2._build_wikitext_geometry(model, config)
        return _TestWikiTextTensorRuntime(model, options, geometry)

    monkeypatch.setattr(wikitext2, "build_public_cat_step", build_test_tensor_runtime)
    monkeypatch.setattr(
        wikitext2,
        "_model_applier_provenance",
        lambda model, owner: {"class": type(model).__qualname__, "owner": type(owner).__qualname__},
    )
    monkeypatch.setattr(wikitext2, "ensure_lowrank_extension_loaded", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(wikitext2, "require_registered_ops", allow_dropout_preflight)


def _patch_test_dropout_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide CUDA dropout operators for the route proof without loading extensions."""

    def step_seeded_dropout_out(
            input_value: torch.Tensor,
            probability: float,
            seed: int,
            element_count: torch.Tensor,
            fatal_status: torch.Tensor,
            mask_buffer: torch.Tensor,
            output_out: torch.Tensor,
            ) -> None:
        """Write a deterministic keep mask and scaled output."""

        del seed
        if int(fatal_status.detach().cpu()) != 0:
            return
        count = int(element_count.detach().cpu())
        mask_buffer.reshape(-1)[:count].fill_(1)
        output_out.reshape(-1)[:count].copy_(input_value.reshape(-1)[:count] / (1.0 - float(probability)))

    def step_seeded_dropout_backward_out(
            gradient: torch.Tensor,
            saved_mask: torch.Tensor,
            probability: float,
            element_count: torch.Tensor,
            fatal_status: torch.Tensor,
            backward_out: torch.Tensor,
            ) -> None:
        """Apply the deterministic keep mask used by the test forward."""

        if int(fatal_status.detach().cpu()) != 0:
            return
        count = int(element_count.detach().cpu())
        backward_out.reshape(-1)[:count].copy_(
            gradient.reshape(-1)[:count]
            * saved_mask.reshape(-1)[:count].to(dtype=gradient.dtype)
            / (1.0 - float(probability))
        )

    monkeypatch.setattr(torch.ops.CAT, "step_seeded_dropout_out", step_seeded_dropout_out, raising=False)
    monkeypatch.setattr(torch.ops.CAT, "step_seeded_dropout_backward_out", step_seeded_dropout_backward_out, raising=False)
    monkeypatch.setattr(torch.ops.CAT, "seeded_dropout_out", step_seeded_dropout_out, raising=False)
    monkeypatch.setattr(torch.ops.CAT, "seeded_dropout_backward_out", step_seeded_dropout_backward_out, raising=False)


class _TestWikiTextTensorSelector:
    """Minimal selector state for the WikiText tensor route proof."""

    def __init__(
            self,
            *,
            _geometry: Any,
            active_indices: torch.Tensor,
            dormant_indices: torch.Tensor,
            active_count: torch.Tensor,
            dormant_count: torch.Tensor,
            selected_unit_id: str,
            selected_unit_mask: torch.Tensor,
            ) -> None:
        """Store CUDA aliases needed by the workload and compact selection."""

        self._geometry = _geometry
        self.fatal_selector_status = torch.zeros((), dtype=torch.int32, device="cuda")
        self.active_indices = active_indices
        self.dormant_indices = dormant_indices
        self.active_count_device = active_count
        self.dormant_count_device = dormant_count
        self.selected_unit_id = selected_unit_id
        self.selected_unit_mask_device = selected_unit_mask

    def selection_is_full_active(self, step: int) -> bool:
        """Return false for the route-only partial active proof."""

        del step
        return False


class _TestWikiTextTensorRuntime:
    """Test-only runtime that avoids LowRank setup before route acquisition."""

    def __init__(self, model: Any, options: Any, geometry: Any) -> None:
        """Build real CUDA selection aliases from the passed WikiText map."""

        self.model = model
        self.options = options
        self._geometry = geometry
        active, dormant, selected_unit_id = self._selection_domains(model, geometry)
        largest_unit = max(
            int(unit.coordinate_cost)
            for unit in geometry.units
            if not unit.forced_active and unit.sparsify_enabled
        )
        capacity = len(geometry.forced_indices) + largest_unit + int(getattr(options, "active_count", 0))
        self._active_prefix = torch.as_tensor(active, dtype=torch.int64, device="cuda")
        self._dormant_prefix = torch.as_tensor(dormant, dtype=torch.int64, device="cuda")
        self._active_count = torch.tensor(len(active), dtype=torch.int64, device="cuda")
        self._dormant_count = torch.tensor(len(dormant), dtype=torch.int64, device="cuda")
        self._active_indices = torch.empty(capacity, dtype=torch.int64, device="cuda")
        self._dormant_indices = torch.empty(len(dormant), dtype=torch.int64, device="cuda")
        self._active_indices.fill_(0)
        self._dormant_indices.fill_(0)
        self._active_indices[:len(active)].copy_(self._active_prefix)
        self._dormant_indices[:len(dormant)].copy_(self._dormant_prefix)
        active_descriptors, dormant_descriptors = self._build_segment_descriptors(
            geometry,
            active,
            dormant,
        )
        selected_unit_mask = torch.zeros(len(geometry.units), dtype=torch.float32, device="cuda")
        selected_unit_index = next(
            index
            for index, unit in enumerate(geometry.units)
            if unit.unit_id == selected_unit_id
        )
        selected_unit_mask[selected_unit_index] = 1.0
        self.selector = _TestWikiTextTensorSelector(
            _geometry=geometry,
            active_indices=self._active_indices,
            dormant_indices=self._dormant_indices,
            active_count=self._active_count,
            dormant_count=self._dormant_count,
            selected_unit_id=selected_unit_id,
            selected_unit_mask=selected_unit_mask,
        )
        self.selector.active_parameter_descriptors = active_descriptors
        self.selector.dormant_parameter_descriptors = dormant_descriptors
        self.estimator = SimpleNamespace(fatal_estimator_status=torch.zeros((), dtype=torch.int32, device="cuda"))
        self.optimiser = SimpleNamespace()
        self._selector = self.selector
        self._estimator = self.estimator
        self.active_segment_descriptors = active_descriptors
        self.dormant_segment_descriptors = dormant_descriptors
        self.compact_exact_values = torch.empty(capacity, dtype=torch.float32, device="cuda")
        self.begin_steps: list[int] = []
        self.selections: list[SimpleNamespace] = []

    @staticmethod
    def _selection_domains(model: Any, geometry: Any) -> tuple[tuple[int, ...], tuple[int, ...], str]:
        """Return forced coordinates plus one sparse Linear-bearing natural unit."""

        linear_names = {
            name
            for name, module in model.named_modules()
            if isinstance(module, torch.nn.Linear)
        }
        linear_coordinates: set[int] = set()
        for entry in geometry.entries:
            if entry.name.rsplit(".", 1)[0] in linear_names and not entry.forced_active:
                linear_coordinates.update(range(int(entry.offset_start), int(entry.offset_end)))
        selected_unit = next(
            unit
            for unit in geometry.units
            if (
                not unit.forced_active
                and unit.sparsify_enabled
                and any(int(index) in linear_coordinates for index in unit.flat_indices)
            )
        )
        active = tuple(sorted({*geometry.forced_indices, *selected_unit.flat_indices}))
        trainable = set(int(index) for index in geometry.trainable_indices)
        dormant = tuple(sorted(trainable.difference(active)))
        assert set(active).isdisjoint(dormant)
        return active, dormant, str(selected_unit.unit_id)

    @staticmethod
    def _build_segment_descriptors(
        geometry: Any,
        active: tuple[int, ...],
        dormant: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return compact per-parameter segment descriptors for active and dormant streams."""

        def build(indices: tuple[int, ...]) -> torch.Tensor:
            rows: list[tuple[int, int]] = []
            stream_start = 0
            cursor = 0
            for entry in geometry.entries:
                count = 0
                while cursor + count < len(indices) and int(indices[cursor + count]) < int(entry.offset_end):
                    if int(indices[cursor + count]) >= int(entry.offset_start):
                        count += 1
                    else:
                        cursor += 1
                rows.append((stream_start, count))
                stream_start += count
                cursor += count
            return torch.tensor(rows, dtype=torch.int64, device="cuda")

        return build(active), build(dormant)

    def _segment_descriptors(self, source: str) -> torch.Tensor:
        """Return the setup-owned descriptor for one counted stream."""

        if source == "active":
            return self.active_segment_descriptors
        if source == "dormant":
            return self.dormant_segment_descriptors
        raise CATConfigurationError(f"Unsupported segment descriptor source: {source!r}")

    def begin_step(self, step: int) -> None:
        """Record the current step for lifecycle-shaped test assertions."""

        self.begin_steps.append(int(step))

    def select(self, step: int) -> SimpleNamespace:
        """Publish one real compact selection for the route proof."""

        diagnostics = SelectorDiagnostics(
            active_count_device=self._active_count,
            dormant_count_device=self._dormant_count,
            requested_candidate_count=max(1, len(self._geometry.forced_indices)),
            forced_active_count=len(self._geometry.forced_indices),
            aggregate_ids_selected=(self.selector.selected_unit_id,),
            selected_unit_mask=(1.0,),
            selected_unit_ids=(self.selector.selected_unit_id,),
            selected_unit_mask_device=self.selector.selected_unit_mask_device,
            unit_ids=tuple(str(unit.unit_id) for unit in self._geometry.units),
        )
        selection = SimpleNamespace(
            active_indices=self._active_indices,
            dormant_indices=self._dormant_indices,
            diagnostics=diagnostics,
        )
        self.selections.append(selection)
        del step
        return selection

    def write_exact_values(self, selection: SimpleNamespace, exact_sources: torch.Tensor) -> Any:
        """Pack exact active values through the runtime-facing compact contract."""

        if not isinstance(exact_sources, torch.Tensor) or not exact_sources.is_cuda:
            raise AssertionError("exact sources must be CUDA tensors")
        if exact_sources.dtype != torch.float32:
            raise AssertionError("exact sources must be FP32 tensors")
        active_count = int(selection.diagnostics.active_count_device.detach().cpu())
        dormant_count = int(selection.diagnostics.dormant_count_device.detach().cpu())
        active_values = exact_sources[:active_count]
        dormant_values = exact_sources[active_count:active_count + dormant_count]
        assert torch.isfinite(active_values).all().item()
        assert torch.isnan(dormant_values).all().item()
        self.compact_exact_values.zero_()
        self.compact_exact_values[:active_count].copy_(active_values)
        return SimpleNamespace(
            global_indices=selection.active_indices,
            count_device=selection.diagnostics.active_count_device,
            values=self.compact_exact_values,
        )


def _production_tensor_route_sources() -> tuple[str, ...]:
    """Return source text for the Transformer tensor selected route helpers."""

    functions: tuple[Callable[..., Any], ...] = (
        wikitext2.transformer_selected_backward_values,
        wikitext2._wikitext_explicit_adjoint,
        wikitext2._attention_adjoint,
        wikitext2._dense_ffn_adjoint,
        wikitext2._emit_linear_parameter_values,
        wikitext2._emit_selected_linear_parameter_values,
    )
    return tuple(inspect.getsource(function) for function in functions)


def _assert_selected_linear_coordinate(workload: Any, config: Any, active: torch.Tensor) -> None:
    """Assert that the counted active set contains a candidate Linear coordinate."""

    candidate_names = set(wikitext2._candidate_linear_names(workload.model, config, full_native_baseline=False))
    linear_entries = tuple(
        entry
        for entry in workload._geometry.entries
        if entry.name.rsplit(".", 1)[0] in candidate_names
    )
    active_values = set(int(value) for value in active.detach().cpu().tolist())
    assert any(
        any(index in active_values for index in range(int(entry.offset_start), int(entry.offset_end)))
        for entry in linear_entries
    )


def test_transformer_selected_backward_values_source_avoids_hidden_gradient_routes() -> None:
    """The Transformer tensor helper must not name hidden gradient routes."""

    sources = _production_tensor_route_sources()
    source = "\n".join(sources)
    rejected = (
        "dense_exact_gradients",
        "_wikitext_native_exact",
        "torch.autograd.grad",
        "torch.autograd.backward",
        ".backward(",
        "torch.func.grad",
        "torch.func.vjp",
        "torch.func.jacrev",
        "param.grad",
        "DenseGlobalValues",
        "int(active_count)",
        ".detach().cpu()",
        ".cpu()",
        ".item()",
        ".tolist()",
        ".numpy()",
        "torch.arange(active_indices.numel())",
    )
    assert not any(term in source for term in rejected)
    for function_source in sources:
        if "getattr(torch.ops.CAT, op_name)" in function_source:
            assert function_source.index("return input_adjoint") < function_source.index("getattr(torch.ops.CAT, op_name)")


@pytest.mark.cuda
def test_emit_selected_linear_parameter_values_selected_cuda() -> None:
    """Selected Linear emission writes every requested coordinate on CUDA."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    module = torch.nn.Linear(3, 2, bias=True).cuda().float()
    with torch.no_grad():
        module.weight.copy_(torch.tensor([[0.5, -0.25, 1.5], [2.0, -1.0, 0.75]], device="cuda"))
        module.bias.copy_(torch.tensor([0.1, -0.2], device="cuda"))
    source = torch.tensor(
        [[1.0, 2.0, -1.0], [0.5, -0.5, 3.0]],
        dtype=torch.float32,
        device="cuda",
    )
    output_adjoint = torch.tensor(
        [[0.25, -0.75], [1.5, 0.5]],
        dtype=torch.float32,
        device="cuda",
    )
    values = torch.full((8,), float("nan"), dtype=torch.float32, device="cuda")
    spans = {
        "linear.weight": (0, 6),
        "linear.bias": (6, 8),
    }
    selected = torch.tensor([0, 2, 3, 5, 6], dtype=torch.int64, device="cuda")
    active_prefix = torch.tensor([0, 2, 3, 5, 6, 1, 7], dtype=torch.int64, device="cuda")
    active_prefix_mask = torch.tensor([True, True, True, True, True, False, False], device="cuda")

    input_adjoint = wikitext2._emit_linear_parameter_values(
        module=module,
        source=source,
        output_adjoint=output_adjoint,
        name="linear",
        native_names={"linear"},
        active_indices=selected,
        active_count=torch.tensor(selected.numel(), dtype=torch.int64, device="cuda"),
        fatal_selector_status=torch.tensor(0, dtype=torch.int32, device="cuda"),
        fatal_estimator_status=torch.tensor(0, dtype=torch.int32, device="cuda"),
        values=values,
        spans=spans,
        copy_native_full_parameters=False,
        use_native_selected_ops=False,
        active_prefix=active_prefix,
        active_prefix_mask=active_prefix_mask,
    )

    dense_weight = output_adjoint.transpose(0, 1).matmul(source)
    dense_bias = output_adjoint.sum(dim=0)
    dense_values = torch.cat((dense_weight.reshape(-1), dense_bias))
    torch.testing.assert_close(values.index_select(0, selected), dense_values.index_select(0, selected))
    unselected = torch.tensor([1, 4, 7], dtype=torch.int64, device="cuda")
    assert torch.isnan(values.index_select(0, unselected)).all().item()
    torch.testing.assert_close(input_adjoint, output_adjoint.matmul(module.weight.detach()))


@pytest.mark.cuda
def test_transformer_tensor_selected_route_integration_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tiny real CUDA Transformer tensor CAT proves route wiring and packing."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    _patch_route_only_wikitext_transformer(monkeypatch)
    config = _tiny_selected_route_config()
    monkeypatch.setattr(wikitext2, "build_wikitext2_data", _short_wikitext_batch)
    lowrank_setup_calls: list[str] = []
    _patch_test_tensor_runtime_setup(monkeypatch, lowrank_setup_calls)
    workload = wikitext2.build_transformer_workload(config)
    runtime = workload.metadata["cat_runtime"]
    assert isinstance(runtime, _TestWikiTextTensorRuntime)
    _patch_test_dropout_ops(monkeypatch)
    batch = workload.data_to_device(next(iter(workload.train_loader)), step=0)
    runtime.begin_step(0)
    selection = runtime.select(0)
    prediction = workload.forward(selection, batch, step=0)
    assert prediction.is_cuda
    assert not prediction.requires_grad
    assert prediction.shape == (1, wikitext2._SEQUENCE_LENGTH, wikitext2._VOCABULARY_SIZE)
    assert "logits" in workload.model.native_state
    assert all(layer.native_state for layer in workload.model.layers)
    forced_count = len(workload._geometry.forced_indices)
    largest_unit = max(int(unit.coordinate_cost) for unit in workload._geometry.units)
    active_prefix_capacity = int(selection.active_indices.numel())
    active_count = int(selection.diagnostics.active_count_device.detach().cpu())
    assert forced_count <= 17
    assert active_count <= forced_count + largest_unit
    assert active_prefix_capacity <= forced_count + largest_unit + int(config.cat.active_count)
    assert active_prefix_capacity <= 256
    loss = workload.loss(prediction, batch, step=0)
    selected_helper_seen = False
    original_selected_helper = wikitext2.transformer_selected_backward_values

    def _spy_selected_helper(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Record that exact acquisition used the Transformer selected helper."""

        nonlocal selected_helper_seen
        selected_helper_seen = True
        return original_selected_helper(*args, **kwargs)

    with monkeypatch.context() as route_guard:
        route_guard.setattr(wikitext2, "transformer_selected_backward_values", _spy_selected_helper)
        route_guard.setattr(wikitext2, "dense_exact_gradients", _reject_hidden_gradient_api)
        route_guard.setattr(wikitext2, "_wikitext_native_exact", _reject_hidden_gradient_api)
        route_guard.setattr(torch.autograd, "grad", _reject_hidden_gradient_api)
        route_guard.setattr(torch.autograd, "backward", _reject_hidden_gradient_api)
        route_guard.setattr(torch.Tensor, "backward", _reject_hidden_gradient_api)
        if hasattr(torch, "func"):
            route_guard.setattr(torch.func, "grad", _reject_hidden_gradient_api)
            route_guard.setattr(torch.func, "vjp", _reject_hidden_gradient_api)
            route_guard.setattr(torch.func, "jacrev", _reject_hidden_gradient_api)
        for name in ("attention_head_backward_values_out", "ffn_block_backward_values_out", "linear_selected_backward_values"):
            route_guard.setattr(torch.ops.CAT, name, _reject_hidden_gradient_api, raising=False)
        exact = workload.acquire_exact(selection, loss, step=0)

    assert selected_helper_seen
    assert lowrank_setup_calls == []
    dormant_count = int(selection.diagnostics.dormant_count_device.detach().cpu())
    active = selection.active_indices[:active_count]
    dormant = selection.dormant_indices[:dormant_count]
    packed = runtime.write_exact_values(selection, exact)
    _assert_selected_linear_coordinate(workload, config, active)

    assert exact.is_cuda
    assert exact.dtype == torch.float32
    assert int(exact.numel()) == int(workload._geometry.total_coordinates)
    assert torch.isfinite(exact[:active_count]).all().item()
    assert torch.isnan(exact[active_count:active_count + dormant_count]).all().item()
    torch.testing.assert_close(
        packed.values[:active_count],
        exact[:active_count],
    )
    assert isinstance(packed, SimpleNamespace)
    assert packed.values is runtime.compact_exact_values
    assert workload.metadata["route_id"].startswith("transformer_wikitext2__")
    assert workload.metadata["reference_compute"] == "torch_tensor_selected_adjoint"
    assert "dense_autograd" not in workload.metadata["reference_compute"]


def test_wikitext_cat_update_has_one_owner() -> None:
    source = inspect.getsource(wikitext2._build_workload)
    assert "WikiText-2 CAT updates are owned by CATStep." in source
    assert "_wikitext_cat_update_state" not in inspect.getsource(wikitext2)
    assert "_apply_wikitext_cat_update" not in inspect.getsource(wikitext2)


def test_wikitext_cat_step_uses_checkpoint_bounded_event_capacity() -> None:
    """The long WikiText route must use the existing bounded event-ring policy."""

    source = inspect.getsource(wikitext2._build_workload)
    call = source.split("cat_step = build_public_cat_step(", 1)[1].split("        )", 1)[0]
    assert "resolve_ordinary_event_capacity(" in source
    assert "event_capacity=event_capacity" in call
    assert "workload._cat_event_capacity_hint = event_capacity if cat_step is not None else total_steps" in source


def test_wikitext_cat_callbacks_use_status_tensors_owned_by_cat_step() -> None:
    """Native language callbacks receive the CUDA status tensors from CAT."""

    source = inspect.getsource(wikitext2._build_workload)

    assert 'state["cat_fatal_selector_status"] = bound_selector_status' in source
    assert 'state["cat_fatal_estimator_status"] = bound_estimator_status' in source


def test_wikitext_dense_moe_baseline_supplies_cuda_estimator_status() -> None:
    """The dense MoE baseline native callback receives a CUDA status scalar."""

    source = inspect.getsource(wikitext2._build_workload)

    assert 'fatal_estimator_status=torch.zeros((), dtype=torch.int32, device="cuda")' in source


def test_transformer_dense_cat_uses_dense_backward_and_selected_extraction() -> None:
    source = inspect.getsource(wikitext2._build_workload)

    assert 'dense_cat = config.cat is not None and config.cat.compute_level == "dense"' in source
    assert "if dense_cat:" in source
    acquire_source = source.split("def acquire_exact", 1)[1]
    dense_branch = acquire_source.split("if dense_cat:", 1)[1].split("if runtime is not None", 1)[0]
    assert "configured_loss_scale = float(loss_scale(config))" in dense_branch
    assert "scaled_loss = loss_value * configured_loss_scale" in dense_branch
    assert "scaled_loss.backward()" in dense_branch
    assert "dense_values.mul_(1.0 / configured_loss_scale)" in dense_branch
    assert "compact_indexed_values_copy_out" in dense_branch
    assert "model.zero_grad(set_to_none=True)" in dense_branch
    assert "transformer_selected_backward_values(" not in dense_branch


@pytest.mark.cuda
def test_transformer_dense_cat_public_step_executes_real_cuda_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The dense diagnostic must pass through the public CAT callback contract."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    _patch_route_only_wikitext_transformer(monkeypatch)
    config = _tiny_selected_route_config()
    config = replace(config, cat=replace(config.cat, compute_level="dense"))
    config = replace(
        config,
        optimizer=replace(config.optimizer, lr_schedule=replace(config.optimizer.lr_schedule, kind="constant")),
    )
    monkeypatch.setattr(wikitext2, "build_wikitext2_data", _short_wikitext_batch)

    workload = wikitext2.build_transformer_workload(config)
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    batch = workload.data_to_device(next(iter(workload.train_loader)), step=0)
    outputs = runtime.step(batch, global_step=0)

    assert outputs.loss.isfinite().item()
    assert all(parameter.grad is None for parameter in workload.model.parameters())
    report = runtime.report()
    assert workload.metadata["route_id"].endswith("__cat")
    assert report["selection"]["active_coordinate_count"] > 0


@pytest.mark.cuda
def test_transformer_tensor_sparse_public_step_compacts_exact_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sparse tensor CAT must supply a finite compact exact prefix to CATStep."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    _patch_route_only_wikitext_transformer(monkeypatch)
    config = _tiny_selected_route_config()
    config = replace(
        config,
        optimizer=replace(
            config.optimizer,
            lr_schedule=replace(config.optimizer.lr_schedule, kind="constant"),
        ),
        cat=replace(config.cat, warmup_steps=0),
    )
    monkeypatch.setattr(wikitext2, "build_wikitext2_data", _short_wikitext_batch)

    workload = wikitext2.build_transformer_workload(config)
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    outputs = runtime.step(workload.data_to_device(next(iter(workload.train_loader)), step=0), global_step=0)

    assert outputs.loss.isfinite().item()
    assert runtime.report()["runtime_error"] is None, runtime.report()


@pytest.mark.cuda
def test_moe_tensor_sparse_public_step_compacts_exact_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sparse MoE tensor CAT must supply a finite compact exact prefix to CATStep."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = _wikitext_route_config("moe-expert-gradient-cpp", compute_level="tensor")
    config = replace(
        config,
        optimizer=replace(
            config.optimizer,
            lr_schedule=replace(config.optimizer.lr_schedule, kind="constant"),
        ),
        cat=replace(config.cat, warmup_steps=0),
    )
    config.cat.estimator["name"] = "zero"
    config.cat.selector["name"] = "random_sparse_architectural"
    config.cat.selector["schedule"] = "global"
    config = replace(config, cat=replace(config.cat, active_count=None, active_ratio=1.0))
    monkeypatch.setattr(wikitext2, "build_wikitext2_data", _single_wikitext_batch)

    workload = wikitext2.build_moe_workload(config)
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    outputs = runtime.step(workload.data_to_device(next(iter(workload.train_loader)), step=0), global_step=0)

    assert outputs.loss.isfinite().item()
    assert runtime.report()["runtime_error"] is None, runtime.report()


@pytest.mark.cuda
def test_moe_tensor_parameter_closure_uses_selected_gpu_expert_masks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sparse MoE tensor CAT must bind the selected experts without host IDs."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = _wikitext_route_config("moe-expert-parameter-cpp", compute_level="tensor")
    config = replace(
        config,
        optimizer=replace(
            config.optimizer,
            lr_schedule=replace(config.optimizer.lr_schedule, kind="constant"),
        ),
        cat=replace(config.cat, warmup_steps=0),
    )
    config.cat.estimator["name"] = "zero"
    config.cat.selector["name"] = "random_sparse_architectural"
    config.cat.selector["schedule"] = "stratified"
    config = replace(config, cat=replace(config.cat, active_count=None, active_ratio=1.0))
    monkeypatch.setattr(wikitext2, "build_wikitext2_data", _single_wikitext_batch)

    workload = wikitext2.build_moe_workload(config)
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    outputs = runtime.step(workload.data_to_device(next(iter(workload.train_loader)), step=0), global_step=0)

    assert outputs.loss.isfinite().item()
    assert runtime.report()["runtime_error"] is None


@pytest.mark.cuda
def test_wikitext_all_active_cat_matches_native_dense_control_one_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All-active CAT keeps CAT ownership and matches the independent native control."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    monkeypatch.setattr(wikitext2, "build_wikitext2_data", _single_wikitext_batch)
    cat_config = load_and_validate_config(
        "configs/test-suite/transformer_wikitext2/native_reference_condition/experiment.toml"
    )
    control_config = load_and_validate_config(
        "configs/test-suite/transformer_wikitext2/baseline_cpp/experiment.toml"
    )
    constant_schedule = replace(cat_config.optimizer.lr_schedule, kind="constant")
    cat_config = replace(
        cat_config,
        experiment=replace(cat_config.experiment, seed=29),
        training=replace(cat_config.training, max_steps=1, lr_schedule=constant_schedule),
        optimizer=replace(cat_config.optimizer, lr_schedule=constant_schedule),
        cat=replace(cat_config.cat, active_ratio=1.0, active_count=None, warmup_steps=0),
    )
    control_schedule = replace(control_config.optimizer.lr_schedule, kind="constant")
    control_config = replace(
        control_config,
        experiment=replace(control_config.experiment, seed=29),
        training=replace(control_config.training, max_steps=1, lr_schedule=control_schedule),
        optimizer=replace(control_config.optimizer, lr_schedule=control_schedule),
    )
    cat_workload = wikitext2.build_transformer_workload(cat_config)
    control_workload = wikitext2.build_transformer_workload(control_config)
    raw_batch = next(iter(cat_workload.train_loader))
    cat_batch = cat_workload.data_to_device(raw_batch, step=0)
    cat_batch = cat_workload.data_to_device(raw_batch, step=0)
    cat_runtime = cat_workload.metadata["cat_runtime"]
    cat_outputs = cat_runtime.step(cat_batch, global_step=0)
    cat_exact = cat_runtime._geometry.exact_values.detach().clone()

    control_batch = control_workload.data_to_device(raw_batch, step=0)
    control_prediction = control_workload.forward(None, control_batch, step=0)
    control_loss = control_workload.loss(control_prediction, control_batch, step=0)
    control_exact = control_workload.acquire_exact(None, control_loss, step=0)
    exact_delta = (cat_exact - control_exact).abs()
    assert float(exact_delta.max().detach().cpu()) <= 1e-6, (
        "all-active MoE exact-source parity failed: "
        f"max_abs={float(exact_delta.max().detach().cpu())}"
    )
    control_workload.apply_update(None, control_exact, None, step=0)

    assert cat_outputs.loss.item() == control_loss.item()
    runtime = cat_runtime
    assert runtime.report()["selection"]["active_coordinate_count"] == (
        cat_workload._geometry.total_coordinates
    )
    assert int(runtime._geometry.dormant_count.detach().cpu().item()) == 0
    assert runtime._last_estimate.semantics == "estimated"
    assert runtime._last_estimate.values is runtime._estimator.mean_out
    for cat_parameter, control_parameter in zip(
        cat_workload.model.parameters(), control_workload.model.parameters(), strict=True
    ):
        torch.testing.assert_close(cat_parameter, control_parameter, rtol=1e-5, atol=1e-7)


@pytest.mark.cuda
def test_moe_all_active_cat_matches_native_dense_control_one_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All-active CAT MoE keeps CAT ownership and matches its dense control."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    monkeypatch.setattr(wikitext2, "build_wikitext2_data", _single_wikitext_batch)
    cat_config = load_and_validate_config(
        "configs/test-suite/moe_wikitext2/native_reference_condition/experiment.toml"
    )
    control_config = load_and_validate_config(
        "configs/test-suite/moe_wikitext2/baseline_cpp/experiment.toml"
    )
    constant_schedule = replace(cat_config.optimizer.lr_schedule, kind="constant")
    cat_config = replace(
        cat_config,
        experiment=replace(cat_config.experiment, seed=29),
        training=replace(
            cat_config.training,
            max_steps=1,
            lr_schedule=constant_schedule,
            deterministic_algorithms=True,
        ),
        optimizer=replace(cat_config.optimizer, lr_schedule=constant_schedule),
        cat=replace(cat_config.cat, active_ratio=1.0, active_count=None, warmup_steps=0),
    )
    control_schedule = replace(control_config.optimizer.lr_schedule, kind="constant")
    control_config = replace(
        control_config,
        experiment=replace(control_config.experiment, seed=29),
        training=replace(
            control_config.training,
            max_steps=1,
            lr_schedule=control_schedule,
            deterministic_algorithms=True,
        ),
        optimizer=replace(control_config.optimizer, lr_schedule=control_schedule),
    )
    cat_workload = wikitext2.build_moe_workload(cat_config)
    control_workload = wikitext2.build_moe_workload(control_config)
    raw_batch = next(iter(cat_workload.train_loader))
    cat_batch = cat_workload.data_to_device(raw_batch, step=0)
    cat_runtime = cat_workload.metadata["cat_runtime"]
    cat_outputs = cat_runtime.step(cat_batch, global_step=0)
    cat_exact = cat_runtime._geometry.exact_values.detach().clone()

    control_batch = control_workload.data_to_device(raw_batch, step=0)
    control_prediction = control_workload.forward(None, control_batch, step=0)
    control_loss = control_workload.loss(control_prediction, control_batch, step=0)
    control_exact = control_workload.acquire_exact(None, control_loss, step=0)
    torch.testing.assert_close(cat_exact, control_exact, rtol=1e-5, atol=1e-6)
    control_workload.apply_update(None, control_exact, None, step=0)

    assert cat_outputs.loss.item() == control_loss.item()
    runtime = cat_runtime
    assert runtime.report()["selection"]["active_coordinate_count"] == (
        cat_workload._geometry.total_coordinates
    )
    assert int(runtime._geometry.dormant_count.detach().cpu().item()) == 0
    for (cat_name, cat_parameter), (control_name, control_parameter) in zip(
        cat_workload.model.named_parameters(),
        control_workload.model.named_parameters(),
        strict=True,
    ):
        assert cat_name == control_name
        delta = (cat_parameter - control_parameter).abs()
        if float(delta.max().detach().cpu()) > 1e-3:
            index = tuple(int(value) for value in torch.unravel_index(delta.argmax(), delta.shape))
            raise AssertionError(
                f"all-active MoE parameter parity failed for {cat_name}: "
                f"max_abs={float(delta.max().detach().cpu())}, "
                f"max_rel={float((delta / control_parameter.abs().clamp_min(1e-12)).max().detach().cpu())}, "
                f"index={index}, cat={float(cat_parameter[index].detach().cpu())}, "
                f"control={float(control_parameter[index].detach().cpu())}"
            )


@pytest.mark.cuda
def test_wikitext_all_active_cat_uses_native_cat_acquisition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All-active CAT uses native CAT acquisition, even when its values are dense in size."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    monkeypatch.setattr(wikitext2, "build_wikitext2_data", _single_wikitext_batch)
    config = load_and_validate_config(
        "configs/test-suite/transformer_wikitext2/native_reference_condition/experiment.toml"
    )
    constant_schedule = replace(config.optimizer.lr_schedule, kind="constant")
    config = replace(
        config,
        experiment=replace(config.experiment, seed=31),
        training=replace(config.training, max_steps=1, lr_schedule=constant_schedule),
        optimizer=replace(config.optimizer, lr_schedule=constant_schedule),
        cat=replace(config.cat, active_ratio=1.0, active_count=None, warmup_steps=0),
    )
    native_calls: list[bool] = []
    original_native_exact = wikitext2._wikitext_native_exact

    def _spy_native_exact(*args: Any, **kwargs: Any) -> Any:
        native_calls.append(bool(kwargs.get("copy_native_full_parameters")))
        return original_native_exact(*args, **kwargs)

    def _reject_dense_gradient(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("all-active CAT must not use the dense gradient helper")

    monkeypatch.setattr(wikitext2, "_wikitext_native_exact", _spy_native_exact)
    monkeypatch.setattr(wikitext2, "dense_exact_gradients", _reject_dense_gradient)
    workload = wikitext2.build_transformer_workload(config)
    forward_grad_flags: list[bool] = []
    original_forward = workload.model.forward

    def _spy_forward(*args: Any, **kwargs: Any) -> torch.Tensor:
        prediction = original_forward(*args, **kwargs)
        forward_grad_flags.append(bool(prediction.requires_grad))
        return prediction

    workload.model.forward = _spy_forward  # type: ignore[method-assign]
    outputs = workload.metadata["cat_runtime"].step(
            workload.data_to_device(next(iter(workload.train_loader)), step=0),
            global_step=0,
        )

    assert outputs.loss.isfinite().item()
    assert native_calls == [True]
    assert forward_grad_flags == [False]
    assert workload.metadata["cat_runtime"].report()["selection"]["active_coordinate_count"] == (
        workload._geometry.total_coordinates
    )


@pytest.mark.cuda
def test_moe_all_active_cat_uses_native_cat_acquisition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All-active CAT MoE acquisition remains native when every coordinate is selected."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    monkeypatch.setattr(wikitext2, "build_wikitext2_data", _single_wikitext_batch)
    config = load_and_validate_config(
        "configs/test-suite/moe_wikitext2/native_reference_condition/experiment.toml"
    )
    constant_schedule = replace(config.optimizer.lr_schedule, kind="constant")
    config = replace(
        config,
        experiment=replace(config.experiment, seed=31),
        training=replace(config.training, max_steps=1, lr_schedule=constant_schedule),
        optimizer=replace(config.optimizer, lr_schedule=constant_schedule),
        cat=replace(config.cat, active_ratio=1.0, active_count=None, warmup_steps=0),
    )
    native_calls: list[int] = []
    original_native_exact = wikitext2._wikitext_native_exact

    def _spy_native_exact(*args: Any, **kwargs: Any) -> Any:
        native_calls.append(int(bool(kwargs.get("copy_native_full_parameters"))))
        return original_native_exact(*args, **kwargs)

    def _reject_dense_gradient(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("all-active MoE CAT must not use the dense gradient helper")

    monkeypatch.setattr(wikitext2, "_wikitext_native_exact", _spy_native_exact)
    monkeypatch.setattr(wikitext2, "dense_exact_gradients", _reject_dense_gradient)
    workload = wikitext2.build_moe_workload(config)
    before = {
        name: parameter.detach().clone()
        for name, parameter in workload.model.named_parameters()
    }
    batch = workload.data_to_device(next(iter(workload.train_loader)), step=0)
    outputs = workload.metadata["cat_runtime"].step(batch, global_step=0)

    assert outputs.loss.isfinite().item()
    assert native_calls == [1]
    assert any(
        not torch.equal(before[name], parameter.detach())
        for name, parameter in workload.model.named_parameters()
    )
    report = workload.metadata["cat_runtime"].report()
    assert report["completed_global_step"] == 0
    assert report["first_failed_step"] == -1
    assert report["estimator_error"] is None
    assert report["estimator"]["observation_count"] == 1
    assert report["selection"]["active_coordinate_count"] == workload._geometry.total_coordinates


def test_wikitext_cat_setup_does_not_construct_an_ordinary_optimiser() -> None:
    """CATStep remains the sole optimiser owner for every CAT compute level."""

    tree = ast.parse(textwrap.dedent(inspect.getsource(wikitext2._build_workload)))
    optimiser_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"build_dense_optimiser", "ReferenceOptimiser"}
    ]
    assert optimiser_calls
    for call in optimiser_calls:
        owners = [
            parent
            for parent in ast.walk(tree)
            if isinstance(parent, ast.If) and any(
                descendant is call for descendant in ast.walk(parent.body[0])
            )
        ]
        assert any(ast.unparse(owner.test) == "config.cat is None" for owner in owners)


def test_wikitext_normalisation_vocabulary_and_windows_are_closed() -> None:
    assert wikitext2.normalize_wikitext_row("  Café—TEST_42!  ") == ("caf", "test", "42")
    unique = [f"token{index}" for index in range(14_996)]
    vocabulary = wikitext2.build_wikitext_vocabulary((" ".join(unique),))
    assert len(vocabulary) == 15_000
    assert vocabulary[:4] == ("<pad>", "<unk>", "<bos>", "<eos>")

    token_to_id = {token: index for index, token in enumerate(vocabulary)}
    row = " ".join(unique[:127])
    windows = wikitext2.build_nonoverlapping_windows((row,), token_to_id)
    assert len(windows) == 1
    inputs, targets = windows[0]
    assert len(inputs) == len(targets) == 128
    assert inputs[1:] == targets[:-1]


def test_wikitext_training_data_uses_train_and_validation_windows_only() -> None:
    source = inspect.getsource(wikitext2.build_wikitext2_data)
    assert 'train_windows = build_nonoverlapping_windows(train_rows, token_to_id)' in source
    assert 'validation_windows = build_nonoverlapping_windows(validation_rows, token_to_id)' in source
    assert '_TokenWindowDataset(train_windows)' in source
    assert '_TokenWindowDataset(validation_windows)' in source
    assert '_TokenWindowDataset(rows["test"]' not in source


def test_wikitext_loss_is_mean_cross_entropy_without_label_smoothing() -> None:
    source = inspect.getsource(wikitext2._build_workload)
    loss_start = source.index("def loss(")
    loss_end = source.index("    def acquire_exact(", loss_start)
    loss_source = source[loss_start:loss_end]
    assert "nn.functional.cross_entropy" in loss_source
    assert 'reduction="mean"' in loss_source
    assert "label_smoothing" not in loss_source


def test_step_seeded_dropout_uses_declared_counter_seed() -> None:
    module = StepSeededDropout(
        probability=0.1,
        root_seed=17,
        stable_module_id=4,
        maximum_shape=(2, 3),
    )
    assert module._step_seed(9) == derive_seed(17, "dropout", 9, 4, 0)
    assert module._step_seed(10) != module._step_seed(9)


def test_step_seeded_dropout_backward_reuses_saved_mask() -> None:
    forward_source = inspect.getsource(StepSeededDropout.forward)
    backward_source = inspect.getsource(StepSeededDropout.backward_out)
    assert "self._saved_mask = mask" in forward_source
    assert "self._step_seed" in forward_source
    assert "self._saved_mask" in backward_source
    assert "self._step_seed" not in backward_source


def test_step_seeded_dropout_reuses_setup_buffers_without_step_allocations() -> None:
    source = inspect.getsource(StepSeededDropout.forward)

    assert "self.mask_buffer.narrow" in source
    assert "self.output_buffer" in source
    assert "self.backward_buffer" in source
    for forbidden in ("torch.Generator", "torch.empty", "torch.zeros", "torch.ones", "torch.full"):
        assert forbidden not in source
    assert ".to(" not in source


def test_step_seeded_dropout_does_not_reset_shared_fatal_latches() -> None:
    class_source = inspect.getsource(StepSeededDropout)
    forward_source = inspect.getsource(StepSeededDropout.forward)

    assert "fatal_status_device.zero_" not in class_source
    assert "self._mark_fatal()" in forward_source


def test_transformer_graph_is_six_layer_preln_and_ties_lm_head() -> None:
    model = wikitext2.WikiText2Transformer(root_seed=3, batch_size=2)
    assert len(model.layers) == 6
    assert all(layer.norm1.normalized_shape == (256,) for layer in model.layers)
    assert all(layer.norm2.normalized_shape == (256,) for layer in model.layers)
    assert model.final_norm.eps == 1e-5
    dropout_modules = tuple(module for module in model.modules() if isinstance(module, StepSeededDropout))
    assert len(dropout_modules) == 24

    model.eval()
    tokens = torch.zeros((1, 4), dtype=torch.int64)
    logits = model(tokens, global_step=0)
    assert logits.shape == (1, 4, 15_000)
    logits.sum().backward()
    assert model.token_embedding.weight.grad is not None


def test_transformer_evaluation_is_identity_for_training_rng_and_dropout_state() -> None:
    model = wikitext2.WikiText2Transformer(root_seed=3, batch_size=1)
    model.eval()
    tokens = torch.zeros((1, 4), dtype=torch.int64)
    rng_before = torch.random.get_rng_state()

    first = model(tokens, global_step=0)
    rng_after_first = torch.random.get_rng_state()
    second = model(tokens, global_step=0)
    rng_after_second = torch.random.get_rng_state()

    torch.testing.assert_close(first, second, rtol=0.0, atol=0.0)
    assert torch.equal(rng_before, rng_after_first)
    assert torch.equal(rng_after_first, rng_after_second)
    dropout_modules = tuple(module for module in model.modules() if isinstance(module, StepSeededDropout))
    assert all(not module.training for module in dropout_modules)


def test_moe_routes_every_token_to_exactly_two_of_four_experts() -> None:
    model = wikitext2.WikiText2MoE(root_seed=5, batch_size=2)
    model.eval()
    logits = model(torch.arange(8, dtype=torch.int64).reshape(2, 4), global_step=0)

    assert logits.shape == (2, 4, 15_000)
    assert len(model.routing_counts) == 2
    assert all(int(counts.sum()) == 16 for counts in model.routing_counts)
    assert all(counts.shape == (4,) for counts in model.routing_counts)


def test_moe_top2_uses_stable_id_ties_and_selected_logit_softmax() -> None:
    ffn = wikitext2._Top2MoEFFN(root_seed=5, stable_id=0, batch_size=1)
    ffn.eval()
    with torch.no_grad():
        ffn.router.weight.zero_()
        ffn.router.bias.copy_(torch.tensor([4.0, 4.0, 3.0, 2.0]))
    hidden = torch.zeros((1, wikitext2._SEQUENCE_LENGTH, wikitext2._D_MODEL))
    ffn(hidden, global_step=0)

    top_indices = ffn.native_state["top_indices"]
    weights = ffn.native_state["weights"]
    assert torch.equal(top_indices, torch.tensor([[0, 1]], dtype=torch.int64).expand_as(top_indices))
    expected = torch.softmax(torch.tensor([4.0, 4.0]), dim=0)
    torch.testing.assert_close(weights[0], expected.expand_as(weights[0]))


def test_moe_all_four_control_softmaxes_over_all_experts() -> None:
    """The dense conditional-Adam control dispatches every token to all four experts."""

    model = wikitext2.WikiText2MoE(root_seed=5, batch_size=2, all_experts=True)
    model.eval()
    model(torch.arange(8, dtype=torch.int64).reshape(2, 4), global_step=0)

    assert all(int(counts.sum()) == 32 for counts in model.routing_counts)
    assert all(torch.equal(counts, torch.tensor([8, 8, 8, 8], dtype=torch.int64)) for counts in model.routing_counts)
    for layer in model.layers:
        if isinstance(layer.ffn, wikitext2._Top2MoEFFN):
            assert layer.ffn.native_state["top_indices"].shape == (8, 4)
            torch.testing.assert_close(
                layer.ffn.native_state["weights"].sum(dim=1),
                torch.ones(8),
                rtol=0.0,
                atol=1e-6,
            )


def test_moe_parameter_closure_replaces_dormant_experts_with_two_active_choices() -> None:
    logits = torch.tensor([[4.0, 4.0, 3.0, 2.0], [1.0, 3.0, 3.0, 2.0]])
    active = torch.tensor([1.0, 0.0, 1.0, 1.0])
    selected = wikitext2._Top2MoEFFN._stable_top2(logits, active)
    assert torch.equal(selected, torch.tensor([[0, 2], [2, 3]]))
    assert selected.shape == (2, 2)
    assert not torch.any(selected == 1)


def test_moe_reroute_keeps_packed_logits_distinct_from_dense_route() -> None:
    """Parameter closure reroutes expert ids and computes weights from packed logits."""

    ffn = wikitext2._Top2MoEFFN(root_seed=5, stable_id=0, batch_size=1)
    ffn.eval()
    with torch.no_grad():
        ffn.router.weight.zero_()
        ffn.router.bias.copy_(torch.tensor([4.0, 3.0, 2.0, 1.0]))
    ffn.bind_parameter_closure([0, 2, 3])
    hidden = torch.zeros((1, wikitext2._SEQUENCE_LENGTH, wikitext2._D_MODEL))

    ffn(hidden, global_step=0)

    state = ffn.native_state
    assert torch.equal(ffn.last_pre_reroute_indices, torch.tensor([[0, 1]], dtype=torch.int64).expand_as(ffn.last_pre_reroute_indices))
    assert torch.equal(state["top_indices"], torch.tensor([[0, 2]], dtype=torch.int64).expand_as(state["top_indices"]))
    expected_values = torch.tensor([4.0, 2.0]).expand_as(state["top_values"])
    torch.testing.assert_close(state["top_values"], expected_values, rtol=0.0, atol=0.0)
    torch.testing.assert_close(state["weights"], torch.softmax(expected_values, dim=-1), rtol=0.0, atol=1e-6)


def test_moe_forward_empty_expert_does_not_use_host_routing_control() -> None:
    """An empty expert remains device-safe without a host routing branch."""

    source = inspect.getsource(wikitext2._Top2MoEFFN.forward)
    tree = ast.parse(textwrap.dedent(source))
    function = tree.body[0]
    assert isinstance(function, ast.FunctionDef)
    assert "torch.bincount" in source
    assert "minlength=4" in source
    assert "positions.numel" not in source
    assert "selected_count" not in source
    assert ".cpu()" not in source
    assert ".item()" not in source
    assert ".tolist()" not in source
    assert ".numpy()" not in source
    assert sum(isinstance(node, ast.Return) for node in ast.walk(function)) == 1
    for node in ast.walk(function):
        if isinstance(node, (ast.While, ast.AsyncFor, ast.AsyncWith)):
            raise AssertionError("MoE forward contains dynamic control")
        if isinstance(node, ast.For):
            assert ast.unparse(node.iter) == "enumerate(self.experts)"
        if isinstance(node, ast.If):
            predicate = ast.unparse(node.test)
            if predicate != "top_indices.shape[1] == 2":
                assert not any(name in predicate for name in ("positions", "ranks", "top_indices", "counts"))
    assert ".detach().contiguous()" in source


def test_moe_route_state_uses_setup_owned_buffers() -> None:
    """Route state is retained in fixed setup storage rather than per-step dictionaries."""

    source = inspect.getsource(wikitext2._Top2MoEFFN.forward)
    assert "moe_route_pack_out" in source
    assert "expert_rows" not in source
    ffn = wikitext2._Top2MoEFFN(root_seed=5, stable_id=0, batch_size=1)
    ffn.eval()
    positions_pointer = int(ffn.route_positions_workspace.data_ptr())
    values_pointer = int(ffn.expert_values_workspace.data_ptr())
    hidden = torch.zeros((1, wikitext2._SEQUENCE_LENGTH, wikitext2._D_MODEL))
    ffn(hidden, global_step=0)
    assert int(ffn.route_positions_workspace.data_ptr()) == positions_pointer
    assert int(ffn.expert_values_workspace.data_ptr()) == values_pointer
    assert "expert_rows" not in ffn.native_state
    assert ffn.native_state["expert_values"] is ffn.expert_values_workspace


def test_moe_native_backward_passes_token_sized_route_weight_output() -> None:
    """The native backward operation receives the active token slice, not full workspace capacity."""

    source = inspect.getsource(wikitext2._moe_ffn_adjoint)
    tree = ast.parse(textwrap.dedent(source))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "moe_expert_backward_out"
    ]
    assert len(calls) == 1
    assert isinstance(calls[0].args[16], ast.Name)
    assert calls[0].args[16].id == "weight_adjoint_output"


def test_moe_model_exposes_host_route_facts_by_exact_step() -> None:
    """MoE route facts are keyed by the successful global step."""

    source = inspect.getsource(wikitext2.WikiText2MoE.moe_route_count_facts_for_step)
    assert "global_step" in source
    assert "route_count_device_facts_for_step" in source


def test_moe_model_exposes_device_route_facts_by_exact_step() -> None:
    """MoE route facts remain detached device tensors until materialisation."""

    model = wikitext2.WikiText2MoE(root_seed=5, batch_size=1)
    model.eval()
    tokens = torch.arange(128, dtype=torch.int64).reshape(1, 128)
    model(tokens, global_step=0)
    facts = model.moe_route_count_device_facts_for_step(0)
    assert len(facts) == 2
    assert all(isinstance(row, torch.Tensor) for row in facts)
    assert all(row.shape == (4,) for row in facts)
    assert all(row.dtype == torch.int64 for row in facts)
    assert all(row.grad_fn is None for row in facts)


def test_host_wikitext_activity_baseline_counts_executed_experts(tmp_path: Path) -> None:
    """Sparse baseline activity reflects the experts that received assignments."""

    model = SimpleNamespace(
        routing_counts=(torch.tensor([4, 4, 0, 0]), torch.tensor([3, 2, 3, 0])),
        routing_diagnostics=None,
    )
    workload = SimpleNamespace(
        model=model,
        metadata={"protocol_id": "moe_wikitext2", "route_id": "moe_wikitext2__baseline_torch",
                  "eligible_expert_count": 8},
    )
    row = language_activity_row(
        workload, (torch.zeros((2, 2)),), selection=None, global_step=0
    )
    artifacts: list[str] = []
    write_language_activity(tmp_path, [row], artifacts)
    activity = json.loads((tmp_path / "language_activity/step_activity.jsonl").read_text())
    assert activity["active_expert_block_fraction"] == 5 / 8


def test_host_wikitext_activity_cat_without_selection_mask_is_unavailable(tmp_path: Path) -> None:
    """CAT activity does not substitute routed experts for missing selection evidence."""

    model = SimpleNamespace(
        routing_counts=(torch.tensor([4, 4, 0, 0]), torch.tensor([3, 2, 3, 0])),
        routing_diagnostics=None,
    )
    workload = SimpleNamespace(
        model=model,
        metadata={"protocol_id": "moe_wikitext2", "route_id": "moe_wikitext2__cat",
                  "eligible_expert_count": 8},
    )
    row = language_activity_row(workload, (torch.zeros((2, 2)),), selection=None, global_step=0)
    write_language_activity(tmp_path, [row], [])
    activity = json.loads((tmp_path / "language_activity/step_activity.jsonl").read_text())

    assert activity["active_expert_block_fraction"] == 0.625


def test_host_wikitext_activity_uses_bounded_route_aggregates(tmp_path: Path) -> None:
    """Compact pre-route, post-route and pair counts produce the factual metrics."""

    model = SimpleNamespace(
        routing_counts=(torch.tensor([2, 2, 0, 0]), torch.tensor([1, 1, 1, 1])),
        routing_activity=(torch.tensor([2, 2, 0, 0, 1, 2]), torch.tensor([1, 1, 1, 1, 0, 2])),
        routing_diagnostics=None,
    )
    workload = SimpleNamespace(model=model, metadata={"protocol_id": "moe_wikitext2",
                               "route_id": "moe_wikitext2__baseline_torch", "eligible_expert_count": 8})
    row = language_activity_row(workload, (torch.zeros((1, 2)),), selection=None, global_step=0)
    write_language_activity(tmp_path, [row], [])
    activity = json.loads((tmp_path / "language_activity/step_activity.jsonl").read_text())
    assert activity["active_expert_block_fraction"] == 6 / 8
    assert activity["active_expert_route_fraction"] == 8 / 16
    assert activity["moe_reroute_fraction"] == 1 / 4
    assert activity["moe_load_cv_pre_reroute"] == pytest.approx(0.5)
    assert activity["moe_load_cv_post_reroute"] == pytest.approx(0.5)


def test_host_wikitext_activity_all_experts_reports_full_execution(tmp_path: Path) -> None:
    """All-expert dispatch reports full block and route fractions."""

    model = SimpleNamespace(routing_counts=(torch.tensor([2, 2, 2, 2]), torch.tensor([2, 2, 2, 2])),
                            routing_activity=(torch.tensor([2, 2, 0, 0, 2, 2]),
                                              torch.tensor([2, 2, 0, 0, 2, 2])),
                            routing_diagnostics=None)
    workload = SimpleNamespace(model=model, metadata={"protocol_id": "moe_wikitext2",
                               "route_id": "moe_wikitext2__baseline_torch", "eligible_expert_count": 8})
    row = language_activity_row(workload, (torch.zeros((1, 2)),), selection=None, global_step=0)
    write_language_activity(tmp_path, [row], [])
    activity = json.loads((tmp_path / "language_activity/step_activity.jsonl").read_text())
    assert activity["active_expert_block_fraction"] == 1.0
    assert activity["active_expert_route_fraction"] == 1.0


@pytest.mark.cuda
@pytest.mark.parametrize("post_width", [2, 4])
def test_cuda_wikitext_activity_native_aggregates(post_width: int) -> None:
    """The native compact counts match independent CPU pair and histogram calculations."""

    from tests.cat.test_native_operand_contracts import _load_native

    _load_native()
    pre_values = [[0, 1], [2, 3], [1, 2]]
    post_values = [[0, 1], [3, 2], [1, 3]] if post_width == 2 else [[0, 1, 2, 3]] * 3
    pre = torch.tensor(pre_values, dtype=torch.int64, device="cuda").contiguous()
    post = torch.tensor(post_values, dtype=torch.int64, device="cuda").contiguous()
    output = torch.empty(6, dtype=torch.int64, device="cuda")
    status = torch.zeros((), dtype=torch.int32, device="cuda")
    torch.ops.CAT.moe_route_activity_out(pre, post, output, status)
    expected = _host_wikitext_activity_reference(pre_values, post_values)
    assert output.cpu().tolist() == expected
    assert status.item() == 0
    with pytest.raises(RuntimeError, match="shape"):
        torch.ops.CAT.moe_route_activity_out(pre[:, :1], post, output, status)
    invalid = pre.clone()
    invalid[0, 0] = 4
    output.fill_(-1)
    torch.ops.CAT.moe_route_activity_out(invalid, post, output, status)
    assert status.item() == 105
    assert output.tolist() == [-1] * 6


def _host_wikitext_activity_reference(
    pre: list[list[int]], post: list[list[int]]
) -> list[int]:
    if len(pre) != len(post):
        raise ValueError("route token counts differ")
    counts = [0, 0, 0, 0]
    changed = 0
    for before, after in zip(pre, post, strict=True):
        if len(before) != 2 or len(after) not in (2, 4):
            raise ValueError("route width is invalid")
        if any(expert < 0 or expert >= 4 for expert in before + after):
            raise ValueError("expert index is invalid")
        for expert in before:
            counts[expert] += 1
        changed += before != after
    return counts + [changed, len(pre)]


@pytest.mark.parametrize(
    ("pre", "post", "expected"),
    [([[0, 1]], [[1, 0]], [1, 1, 0, 0, 1, 1]),
     ([[0, 1]], [[0, 1, 2, 3]], [1, 1, 0, 0, 1, 1]),
     ([[2, 3], [2, 3]], [[2, 3], [2, 3]], [0, 0, 2, 2, 0, 2])],
)
def test_host_wikitext_activity_native_reference(pre: list[list[int]], post: list[list[int]],
                                                  expected: list[int]) -> None:
    assert _host_wikitext_activity_reference(pre, post) == expected
    with pytest.raises(ValueError, match="expert index"):
        _host_wikitext_activity_reference([[0, 4]], [[0, 1]])


def test_moe_language_activity_writes_reroute_and_load_cv(tmp_path: Path) -> None:
    diagnostics = SimpleNamespace(
        unit_ids=tuple(f"layer:{layer}:expert:{expert}" for layer in (2, 5) for expert in range(4)),
        selected_unit_ids=("layer:2:expert:0", "layer:2:expert:1", "layer:5:expert:0", "layer:5:expert:1"),
        selected_unit_mask_device=None,
    )
    selection = SimpleNamespace(diagnostics=diagnostics)
    model = SimpleNamespace(
        routing_counts=(
            torch.tensor([6, 6, 0, 0]),
            torch.tensor([3, 3, 3, 3]),
        ),
        routing_diagnostics=(
            {
                "pre_indices": torch.tensor([[0, 1], [2, 3], [0, 1], [2, 3], [0, 1], [2, 3]]),
                "post_indices": torch.tensor([[0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1]]),
                "post_counts": torch.tensor([6, 6, 0, 0]),
            },
            {
                "pre_indices": torch.tensor([[0, 1], [2, 3], [0, 1], [2, 3], [0, 1], [2, 3]]),
                "post_indices": torch.tensor([[0, 1], [2, 3], [0, 1], [2, 3], [0, 1], [2, 3]]),
                "post_counts": torch.tensor([3, 3, 3, 3]),
            },
        ),
    )
    workload = SimpleNamespace(
        model=model,
        metadata={
            "protocol_id": "moe_wikitext2",
            "route_id": "moe_wikitext2__cat",
            "selector_unit": "expert",
            "eligible_attention_head_count": 48,
            "eligible_ffn_block_count": 0,
            "eligible_expert_count": 8,
        },
    )

    row = language_activity_row(
        workload,
        (torch.zeros((2, 3), dtype=torch.int64), torch.zeros((2, 3), dtype=torch.int64)),
        selection=selection,
        global_step=7,
    )
    assert row is not None
    artifacts: list[str] = []
    write_language_activity(tmp_path, [row], artifacts)

    step = json.loads((tmp_path / "language_activity/step_activity.jsonl").read_text(encoding="utf-8"))
    summary = json.loads((tmp_path / "language_activity/summary.json").read_text(encoding="utf-8"))
    assert step["active_expert_block_fraction"] == 0.5
    assert step["active_expert_route_fraction"] == 0.5
    assert step["moe_reroute_fraction"] == pytest.approx(0.25)
    assert step["moe_load_cv_pre_reroute"] == 0.0
    assert step["moe_load_cv_post_reroute"] == pytest.approx(0.5)
    assert summary["moe_reroute_fraction"] == step["moe_reroute_fraction"]

    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    recorder._step_activity = {
        7: {
            "realised_active_coordinate_count": 7,
            "realised_dormant_coordinate_count": 3,
            "realised_selected_candidate_coordinate_count": 5,
            "realised_candidate_coordinate_count": 8,
            "realised_forced_coordinate_count": 2,
        }
    }
    trajectory = recorder._trajectory_activity_summary((7,))
    assert trajectory["trajectory_functional_a_t"] == pytest.approx(0.7)
    assert trajectory["trajectory_actual_candidate_a_t"] == pytest.approx(0.625)
    assert summary["active_expert_block_fraction"] == pytest.approx(0.5)


def _canonical_wikitext_geometry(model: torch.nn.Module, config: Any) -> Any:
    """Use the canonical CUDA owner for workload geometry assertions."""
    return _prepare_geometry(model.cuda(), torch.device("cuda:0"), selector_unit=config.cat.selector["unit"])


def test_measurement_does_not_stage_selected_indices_without_cat_runtime() -> None:
    """A disabled CAT baseline must not allocate CAT selected-index snapshots."""

    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    recorder._workload_total_coordinates = 8_626_840
    recorder._cat_setup_report = {}

    assert recorder._selected_index_capacity(None) == 0


def test_transformer_and_moe_maps_partition_without_coordinate_lists() -> None:
    transformer = wikitext2.WikiText2Transformer(root_seed=0, batch_size=1)
    transformer_map = _canonical_wikitext_geometry(
        transformer, _config("transformer_wikitext2")
    )
    assert len(transformer_map.units) == 144
    assert sum(unit.family == "attention_head" for unit in transformer_map.units) == 48
    assert sum(unit.family == "ffn_block" for unit in transformer_map.units) == 96
    assert all(isinstance(unit.flat_indices, CompactIndexDomain) for unit in transformer_map.units)
    assert domains_partition(
        transformer_map.trainable_indices,
        transformer_map.forced_indices,
        transformer_map.candidate_indices,
    )
    forced_names = {
        entry.name
        for entry in transformer_map.entries
        if all(
            coordinate in transformer_map.forced_indices
            for coordinate in range(entry.offset_start, entry.offset_end)
        )
    }
    expected_forced = {
        "token_embedding.weight",
        "position_embedding.weight",
        "final_norm.weight",
        "final_norm.bias",
    }
    for layer_index in range(6):
        expected_forced.update(
            {
                f"layers.{layer_index}.norm1.weight",
                f"layers.{layer_index}.norm1.bias",
                f"layers.{layer_index}.norm2.weight",
                f"layers.{layer_index}.norm2.bias",
                f"layers.{layer_index}.attention.output.bias",
            }
        )
    assert expected_forced <= forced_names

    moe = wikitext2.WikiText2MoE(root_seed=0, batch_size=1)
    moe_map = _canonical_wikitext_geometry(moe, _config("moe_wikitext2"))
    assert len(moe_map.units) == 8
    assert all(unit.family == "expert" for unit in moe_map.units)
    assert domains_partition(moe_map.trainable_indices, moe_map.forced_indices, moe_map.candidate_indices)


def test_moe_stratified_geometry_uses_decoder_positions_three_and_six() -> None:
    config = load_and_validate_config(
        "configs/paper-suite/moe_wikitext2/cat_ar0p5_lre_random_parameter_cpp_kernel/seed0/experiment.toml"
    )
    model = wikitext2.WikiText2MoE(root_seed=0, batch_size=1)
    geometry = wikitext2._build_expert_map(model, config)

    assert geometry.metadata["selector_quota"] == {
        "unit_strata": ("layer:2",) * 4 + ("layer:5",) * 4,
        "minimum_per_stratum": 2,
    }


def test_moe_attention_head_surface_forces_experts_and_router() -> None:
    """The attention-head surface leaves MoE experts and router parameters forced active."""

    config = load_and_validate_config(
        "configs/paper-suite/moe_wikitext2/cat_ar0p5_lre_random_attention_head_gradient_cpp_kernel/seed0/experiment.toml"
    )
    model = wikitext2.WikiText2MoE(root_seed=0, batch_size=1)
    geometry = wikitext2._build_expert_map(model, config)

    assert len(geometry.units) == 48
    assert all(unit.family == "attention_head" for unit in geometry.units)
    assert not any(unit.family == "expert" for unit in geometry.units)
    forced_names = {
        entry.name
        for entry in geometry.entries
        if all(coordinate in geometry.forced_indices for coordinate in range(entry.offset_start, entry.offset_end))
    }
    assert any(name.startswith("layers.2.ffn.experts.") for name in forced_names)
    assert any(name.startswith("layers.5.ffn.experts.") for name in forced_names)
    assert "layers.2.ffn.router.weight" in forced_names
    assert "layers.2.ffn.router.bias" in forced_names
    assert "layers.5.ffn.router.weight" in forced_names
    assert "layers.5.ffn.router.bias" in forced_names


def test_wikitext_maps_record_explicit_positional_decay_roles() -> None:
    transformer = wikitext2.WikiText2Transformer(root_seed=0, batch_size=1)
    transformer_map = _canonical_wikitext_geometry(
        transformer, _config("transformer_wikitext2")
    )
    moe = wikitext2.WikiText2MoE(root_seed=0, batch_size=1)
    moe_map = _canonical_wikitext_geometry(moe, _config("moe_wikitext2"))

    for geometry in (transformer_map, moe_map):
        managed = tuple(
            entry for entry in geometry.entries if entry.requires_grad
        )
        assert any(entry.parameter_group == "decay" for entry in managed)
        assert any(entry.parameter_group == "no_decay" for entry in managed)
        assert geometry.entries[0].parameter_group == "decay"
        assert any(entry.name.endswith(".bias") and entry.parameter_group == "no_decay" for entry in managed)
        assert any("final_norm" in entry.name and entry.parameter_group == "no_decay" for entry in managed)
        owner = transformer if geometry is transformer_map else moe
        membership = wikitext2.explicit_parameter_group_membership(owner, geometry.parameters)
        groups = {entry.name: entry.parameter_group == "decay" for entry in geometry.entries}
        assert membership == tuple(groups[name] for name, _ in geometry.parameters)
        assert len(membership) == len(geometry.parameters)


@pytest.mark.parametrize("kind", ("transformer", "moe"), ids=("transformer", "moe"))
def test_wikitext_reference_map_uses_one_registration_snapshot(
    monkeypatch: pytest.MonkeyPatch, kind: str,
) -> None:
    """Reference map setup retains one registration snapshot for either architecture."""

    _patch_tiny_wikitext_transformer(monkeypatch)
    if kind == "transformer":
        model = wikitext2.WikiText2Transformer(root_seed=0, batch_size=1)
        config = _config("transformer_wikitext2")
        build = wikitext2._build_transformer_map
        expected_families = {"attention_head", "ffn_block"}
        expected_units = 30
    else:
        model = wikitext2.WikiText2MoE(root_seed=0, batch_size=1)
        config = _config("moe_wikitext2")
        build = wikitext2._build_expert_map
        expected_families = {"expert"}
        expected_units = 8
    names = tuple(name for name, parameter in model.named_parameters() if parameter.requires_grad)
    original = model.named_parameters
    calls = 0

    def counted(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        if kwargs.get("remove_duplicate", True) is False:
            calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "named_parameters", counted)
    geometry = build(model, config)
    assert calls == 1
    assert len(geometry.units) == expected_units
    assert {unit.family for unit in geometry.units} == expected_families
    assert domains_partition(geometry.trainable_indices, geometry.forced_indices, geometry.candidate_indices)
    assert geometry.entries[0].name == "token_embedding.weight"
    assert tuple(entry.name for entry in geometry.entries) == names
    assert tuple(name for name, _ in geometry.parameters) == names


def test_parameter_closed_spans_follow_registration_order_without_full_graph_reordering() -> None:
    """Parameter-closed spans retain the model registration order used by compact coordinates."""

    model = torch.nn.Sequential(
        torch.nn.Linear(3, 2, bias=False),
        torch.nn.Linear(2, 1, bias=False),
    )
    entries, spans, by_name, total = trainable_spans(model, "parameter_closed")

    assert tuple(entry.name for entry in entries) == ("0.weight", "1.weight")
    assert tuple(span.name for span in spans) == ("0.weight", "1.weight")
    assert tuple(by_name) == ("0.weight", "1.weight")
    assert total == sum(parameter.numel() for parameter in model.parameters())
    assert tuple((span.start, span.stop) for span in spans) == ((0, 6), (6, 8))


def test_wikitext_parameter_closure_dropout_rows_are_component_owned() -> None:
    config = load_and_validate_config(
        "configs/test-suite/transformer_wikitext2/reference_condition/experiment.toml"
    )
    config = replace(config, cat=replace(config.cat, closure="parameter"))
    config.cat.selector["unit"] = "ffn_block"
    model = wikitext2.WikiText2Transformer(root_seed=0, batch_size=32)
    geometry = _canonical_wikitext_geometry(model, config)

    unit_ids = tuple(unit.unit_id for unit in geometry.units)
    assert tuple(unit_id for unit_id in unit_ids if unit_id.startswith("layer:0:ffn_block:")) == tuple(
        f"layer:0:ffn_block:{block}" for block in range(16)
    )


def test_wikitext_ffn_parameter_closure_executes_selected_rows_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A parameter closure ignores dormant FFN rows and matches its isolated reference."""

    monkeypatch.setattr(wikitext2, "_SEQUENCE_LENGTH", 2)
    monkeypatch.setattr(wikitext2, "_D_MODEL", 4)
    monkeypatch.setattr(wikitext2, "_FFN_WIDTH", 128)
    torch.manual_seed(7)
    ffn = wikitext2._DenseFFN(root_seed=0, stable_id=1, batch_size=1).eval()
    source = torch.randn(1, 2, 4)
    ffn.bind_parameter_closure([0])
    rows = torch.arange(64, dtype=torch.int64)
    with torch.no_grad():
        output = ffn(source, global_step=0)
        reference_hidden = torch.nn.functional.gelu(
            torch.nn.functional.linear(
                source,
                ffn.linear1.weight.index_select(0, rows),
                ffn.linear1.bias.index_select(0, rows),
            ),
            approximate="none",
        )
        reference = torch.nn.functional.linear(
            reference_hidden,
            ffn.linear2.weight.index_select(1, rows),
            ffn.linear2.bias,
        )
    torch.testing.assert_close(output, reference)
    before = output.clone()
    with torch.no_grad():
        ffn.linear1.weight[64:].fill_(1000.0)
        ffn.linear1.bias[64:].fill_(1000.0)
        ffn.linear2.weight[:, 64:].fill_(1000.0)
    torch.testing.assert_close(ffn(source, global_step=0), before)

    assert ffn.native_state["pre_gelu"].shape[-1] == 64
    assert ffn.native_state["dropped"].shape[-1] == 64
    assert ffn.native_state["linear2_input"].shape[-1] == 64
    row_pointer = ffn.active_row_indices.data_ptr()
    ffn.bind_parameter_closure([1])
    assert ffn.active_row_indices is not None
    assert ffn.active_row_indices.data_ptr() == row_pointer
    assert ffn.active_row_count == 64


def test_wikitext_ffn_parameter_closure_has_no_dense_mask_after_path() -> None:
    """The closure branch selects rows before activation and projection."""

    source = inspect.getsource(wikitext2._DenseFFN.forward)
    assert "active_block_mask.view" not in source
    assert "reshape(block_shape)" not in source
    assert "index_select(0, rows)" in source
    assert "index_select(1, rows)" in source


def test_wikitext_parameter_closure_has_no_dormant_execution_path() -> None:
    """The parameter-closure branch executes selected rows and carries no dormant route."""

    source = inspect.getsource(wikitext2._DenseFFN.forward)
    closure_source = source[source.index("if self.parameter_closure_enabled:"):source.index("else:", source.index("if self.parameter_closure_enabled:"))]
    assert "index_select(0, rows)" in closure_source
    assert "index_select(1, rows)" in closure_source
    assert "dormant" not in closure_source.lower()
    assert "linear1(hidden)" not in closure_source
    assert "linear2(hidden)" not in closure_source


def test_wikitext_moe_omitted_experts_have_no_fake_autograd_edge() -> None:
    """Omitted MoE components are absent from the output graph."""
    source = inspect.getsource(wikitext2._Top2MoEFFN.forward)
    assert "zero_anchor" not in source
    assert "sum() * 0.0" not in source
    assert "mixed.reshape(shape)" in source


def test_wikitext_parameter_closure_binds_selected_rows_for_runtime_step() -> None:
    ffns = [wikitext2._DenseFFN(root_seed=0, stable_id=layer, batch_size=1) for layer in range(1)]
    model = SimpleNamespace(layers=[SimpleNamespace(ffn=ffns[0])])
    config = SimpleNamespace(cat=SimpleNamespace(closure="parameter", selector={"unit": "ffn_block"}))
    selection = SimpleNamespace(diagnostics=SimpleNamespace(selected_unit_ids=("layer:0:ffn_block:0",)))
    selector = SimpleNamespace(
        selection_is_full_active=lambda step: False,
        _selection_is_full_active=lambda step: False,
    )
    runtime = SimpleNamespace(selector=selector, _selector=selector,
                              _selection_is_full_active=selector._selection_is_full_active)

    wikitext2._bind_wikitext_parameter_closure(model, config, selection, runtime, 0)

    assert ffns[0].active_row_indices is not None
    assert ffns[0].active_row_indices.numel() == 64
    assert not bool(ffns[0].active_block_mask[1].item())


def test_wikitext_native_parameter_closure_binds_persistent_selector_views() -> None:
    ffns = [wikitext2._DenseFFN(root_seed=0, stable_id=layer, batch_size=1) for layer in range(6)]
    model = SimpleNamespace(layers=[SimpleNamespace(ffn=ffn) for ffn in ffns])
    unit_ids = tuple(
        f"layer:{layer}:ffn_block:{block}"
        for layer in range(6)
        for block in range(16)
    )
    selector = SimpleNamespace(native_unit_ids=unit_ids, native_selected_unit_mask=torch.ones(96))
    config = SimpleNamespace(cat=SimpleNamespace(closure="parameter", selector={"unit": "ffn_block"}))

    wikitext2._bind_wikitext_native_parameter_closure_views(model, config, selector)

    assert all(ffn.parameter_closure_enabled for ffn in ffns)
    stride = 16 * selector.native_selected_unit_mask.element_size()
    assert all(
        ffn.active_block_mask.data_ptr()
        == selector.native_selected_unit_mask.data_ptr() + layer * stride
        for layer, ffn in enumerate(ffns)
    )


def test_compact_linear_parameter_values_match_selected_dense_gradients() -> None:
    module = torch.nn.Linear(3, 4, bias=True)
    source = torch.randn(2, 2)
    output_adjoint = torch.randn(2, 2)
    input_indices = torch.tensor([0, 2], dtype=torch.int64)
    output_indices = torch.tensor([1, 3], dtype=torch.int64)
    active = torch.tensor([3, 5, 9, 11, 13, 15], dtype=torch.int64)
    values = torch.full((16,), float("nan"))

    input_adjoint = wikitext2._emit_compact_linear_parameter_values(
        module=module,
        source=source,
        output_adjoint=output_adjoint,
        input_indices=input_indices,
        output_indices=output_indices,
        name="linear",
        active_indices=active,
        active_count=torch.tensor(6, dtype=torch.int64),
        values=values,
        spans={"linear.weight": (0, 12), "linear.bias": (12, 16)},
    )

    expected_weight = module.weight.index_select(0, output_indices).index_select(1, input_indices)
    torch.testing.assert_close(input_adjoint, output_adjoint @ expected_weight)
    expected_values = torch.full((16,), float("nan"))
    expected_values[3] = (output_adjoint[:, 0] * source[:, 0]).sum()
    expected_values[5] = (output_adjoint[:, 0] * source[:, 1]).sum()
    expected_values[9] = (output_adjoint[:, 1] * source[:, 0]).sum()
    expected_values[11] = (output_adjoint[:, 1] * source[:, 1]).sum()
    expected_values[13] = output_adjoint[:, 0].sum()
    expected_values[15] = output_adjoint[:, 1].sum()
    torch.testing.assert_close(values, expected_values, equal_nan=True)


def test_compact_linear_parameter_values_support_empty_selected_input() -> None:
    """An unselected compact FFN block has an empty valid input dimension."""

    module = torch.nn.Linear(3, 4, bias=True)
    source = torch.empty(2, 0)
    output_adjoint = torch.randn(2, 4)
    values = torch.full((16,), float("nan"))

    input_adjoint = wikitext2._emit_compact_linear_parameter_values(
        module=module,
        source=source,
        output_adjoint=output_adjoint,
        input_indices=torch.empty(0, dtype=torch.int64),
        output_indices=None,
        name="linear",
        active_indices=torch.tensor([1], dtype=torch.int64),
        active_count=torch.tensor(1, dtype=torch.int64),
        values=values,
        spans={"linear.weight": (1, 13), "linear.bias": (13, 16)},
    )

    assert input_adjoint.shape == source.shape
    assert values[1].item() == 0.0
    assert torch.isnan(values[2:]).all()


def test_compact_linear_parameter_values_support_empty_selected_output() -> None:
    """An unselected compact FFN block has an empty valid output dimension."""

    module = torch.nn.Linear(3, 4, bias=True)
    source = torch.randn(2, 3)
    output_adjoint = torch.empty(2, 0)
    values = torch.full((16,), float("nan"))

    input_adjoint = wikitext2._emit_compact_linear_parameter_values(
        module=module,
        source=source,
        output_adjoint=output_adjoint,
        input_indices=None,
        output_indices=torch.empty(0, dtype=torch.int64),
        name="linear",
        active_indices=torch.tensor([1, 13], dtype=torch.int64),
        active_count=torch.tensor(2, dtype=torch.int64),
        values=values,
        spans={"linear.weight": (1, 13), "linear.bias": (13, 16)},
    )

    assert input_adjoint.shape == source.shape
    assert values[1].item() == 0.0
    assert values[13].item() == 0.0
    assert torch.isnan(values[2:13]).all()
    assert torch.isnan(values[14:]).all()


@pytest.mark.cuda
def test_wikitext_baseline_torch_requires_native_dropout_ops_at_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = load_and_validate_config(
        "configs/test-suite/transformer_wikitext2/baseline_torch/experiment.toml"
    )
    monkeypatch.setattr(wikitext2, "build_wikitext2_data", _single_wikitext_batch)

    def reject_dropout(required_ops: tuple[str, ...]) -> None:
        if "step_seeded_dropout_out" in required_ops:
            raise CATSetupError("missing dropout native op")

    monkeypatch.setattr(wikitext2, "require_registered_ops", reject_dropout)

    with pytest.raises(CATSetupError, match="missing dropout native op"):
        wikitext2.build_transformer_workload(config)


@pytest.mark.cuda
def test_wikitext_cat_requires_native_dropout_ops_at_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = load_and_validate_config(
        "configs/test-suite/transformer_wikitext2/reference_condition/experiment.toml"
    )
    monkeypatch.setattr(wikitext2, "build_wikitext2_data", _single_wikitext_batch)

    def reject_dropout(required_ops: tuple[str, ...]) -> None:
        if "step_seeded_dropout_out" in required_ops:
            raise CATSetupError("missing dropout native op")

    monkeypatch.setattr(wikitext2, "require_registered_ops", reject_dropout)

    with pytest.raises(CATSetupError, match="missing dropout native op"):
        wikitext2.build_transformer_workload(config)


@pytest.mark.parametrize(
    ("path", "moe"),
    (
        ("configs/test-suite/transformer_wikitext2/reference_condition/experiment.toml", False),
        ("configs/test-suite/moe_wikitext2/reference_condition/experiment.toml", True),
    ),
)
def test_wikitext_provider_adds_schedule_flops_only_to_optimizer_state(
    path: str,
    moe: bool,
) -> None:
    """WikiText provider rows count schedule arithmetic in optimizer_state only."""

    config = load_and_validate_config(path)
    config = replace(
        config,
        training=replace(config.training, steps_per_epoch=1, max_steps=10),
    )
    geometry = SimpleNamespace(total_coordinates=100)
    model = (
        _StepMoEFacts({0: ((64, 64, 64, 64), (64, 64, 64, 64))})
        if moe
        else None
    )
    flop_facts = {
        "coupled_active_coordinates": 0,
        "coupled_dormant_coordinates": 0,
            "decoupled_coordinates": 100,
            "physical_norm_flops": 0,
        "moe_route_facts": ((64, 64, 64, 64), (64, 64, 64, 64)),
    }
    if not moe:
        flop_facts.pop("moe_route_facts")

    result = wikitext2._wikitext_flop_provider(
        config=config,
        geometry=geometry,
        component_ids=(),
        moe=moe,
        model=model,
        step=0,
        examples=1,
        runtime=None,
        selection=None,
        estimate=None,
        flop_facts=flop_facts,
    )

    per_coordinate_state = {"adamw": 7, "conditional_adam": 7}[str(config.training.update_rule)]
    schedule_flops = wikitext2.learning_rate_schedule_flops(
        wikitext2._wikitext_optimizer_options(config),
        completed_optimizer_steps=0,
        planned_optimizer_steps=wikitext2._wikitext_planned_optimizer_steps(config),
    )
    expected_optimizer_state = 100 * per_coordinate_state + 8 + schedule_flops + 100 + 99 + 1 + 3
    assert result.section_flops["optimizer_state"] == expected_optimizer_state
    assert result.operation_flops["wikitext_optimiser_prepare"] == expected_optimizer_state
    expected_apply_update = 7 * 100 + 100 + 2 + 100
    assert result.section_flops["apply_update"] == expected_apply_update
    assert result.operation_flops["wikitext_apply_update"] == expected_apply_update
    assert result.section_flops["exact_values"] >= 0
    assert sum(result.section_flops.values()) == result.step_flops
    assert result.operation_flops["wikitext_loss_logit_backward"] == wikitext2.cross_entropy_logit_backward_flops(
        wikitext2._SEQUENCE_LENGTH, wikitext2._VOCABULARY_SIZE
    )


def test_wikitext_query_flops_forward_jacobi_fact(monkeypatch: pytest.MonkeyPatch) -> None:
    from cat.options import PSDOptions
    from cat.flops import lowrank_conditional_query_flops

    calls = []
    psd = PSDOptions(jitter_initial=0.1, jitter_multiplier=1.1, jitter_max=1.0)
    monkeypatch.setattr(wikitext2, "lowrank_conditional_query_flops",
                        lambda **kw: calls.append(kw) or lowrank_conditional_query_flops(**kw))
    monkeypatch.setattr(wikitext2, "lowrank_observation_projection_flops", lambda **kw: 0)
    monkeypatch.setattr(wikitext2, "_wikitext_rank", lambda config: 2)
    monkeypatch.setattr(wikitext2, "_wikitext_lre_observe_facts", lambda *args: {
        "retained_rank": 2, "projection_count": 1, "rank_truncation_step_count": 0,
        "diagonal_projection_counts": (),
    })
    query_facts = {"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
                   "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
                   "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0}
    config = SimpleNamespace(training=SimpleNamespace(update_rule="sgd"))
    runtime = SimpleNamespace(estimator=SimpleNamespace(options=SimpleNamespace(
        name="lowrank_diagonal", lowrank=SimpleNamespace(projection_ridge=0.0), psd=psd)))
    for work in (17, 33):
        wikitext2._wikitext_estimator_sections(config, 10, 4, runtime, None, None,
            {**query_facts, "rescue_count": 1, "jitter_retry_count": 1, "rescue_arithmetic_flops": work,
             "psd_jitter_used_last": 0.1})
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
        facts = {**query_facts, **facts}
        if index == 3:
            runtime.estimator.options.psd = None
        with pytest.raises(ValueError) if index >= 2 else nullcontext():
            wikitext2._wikitext_estimator_sections(config, 10, 4, runtime, None, None, facts)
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


def test_wikitext_query_flop_requests_forward_runtime_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """The WikiText provider forwards runtime estimator settings to query accounting."""

    calls: list[dict[str, object]] = []

    def query_spy(**kwargs: object) -> int:
        calls.append(kwargs)
        return 17

    observe_calls: list[dict[str, object]] = []

    def observe_spy(**kwargs: object) -> int:
        observe_calls.append(kwargs)
        return 19

    monkeypatch.setattr(wikitext2, "lowrank_conditional_query_flops", query_spy)
    monkeypatch.setattr(wikitext2, "lowrank_observation_projection_flops", observe_spy)
    monkeypatch.setattr(wikitext2, "_wikitext_rank", lambda _config: 2)
    config = SimpleNamespace(training=SimpleNamespace(update_rule="conditional_adam"))
    runtime = SimpleNamespace(options=SimpleNamespace(), estimator=SimpleNamespace(
        options=SimpleNamespace(
            name="lowrank_diagonal",
            lowrank=SimpleNamespace(projection_ridge=0.0),
        ), runtime=SimpleNamespace(
            write_conditional_variance=True, write_conditional_trace=True,
            write_unconditional_variance=True, write_unconditional_trace=True,
            write_rb_gain=True),
    ))
    monkeypatch.setattr(wikitext2, "_wikitext_lre_observe_facts", lambda *_args: {
        "retained_rank": 2, "signed_core_input_width": 5, "projection_count": 1,
        "rank_truncation_step_count": 0, "rescue_eigendecomposition_count": 0,
        "rescue_retry_count": 0, "diagonal_projection_counts": (),
    })
    query_facts = {"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
                   "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
                   "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0}
    wikitext2._wikitext_estimator_sections(config, 10, 4, runtime, None, None, query_facts)
    assert calls[0]["request_mean"] is True
    assert calls[0]["request_conditional_variance"] is True
    assert calls[0]["request_conditional_trace"] is True
    assert calls[0]["request_unconditional_norm"] is True
    assert calls[0]["request_unconditional_trace"] is True
    assert calls[0]["request_gain"] is True
    assert calls[0]["projection_ridge"] is False
    assert observe_calls[0]["retained_rank"] == 2
    assert "signed_core_input_width" not in observe_calls[0]

    runtime.estimator.runtime.write_conditional_variance = False
    wikitext2._wikitext_estimator_sections(
        config, 10, 4, runtime, None, None, query_facts,
    )
    assert calls[1]["request_conditional_variance"] is True
    wikitext2._wikitext_estimator_sections(
        config, 4, 4, runtime, None, None, query_facts,
    )
    assert calls[2]["request_conditional_variance"] is False


def test_wikitext_estimator_sections_use_public_runtime_estimator_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WikiText accounting uses the current CAT runtime estimator options."""

    calls: list[dict[str, object]] = []
    observe_calls: list[dict[str, object]] = []

    monkeypatch.setattr(wikitext2, "lowrank_conditional_query_flops", lambda **kwargs: calls.append(kwargs) or 17)
    monkeypatch.setattr(wikitext2, "lowrank_observation_projection_flops", lambda **kwargs: observe_calls.append(kwargs) or 19)
    monkeypatch.setattr(wikitext2, "_wikitext_rank", lambda _config: 2)
    monkeypatch.setattr(wikitext2, "_wikitext_lre_observe_facts", lambda *_args: {
        "retained_rank": 2,
        "projection_count": 1,
        "rank_truncation_step_count": 0,
        "diagonal_projection_counts": (),
    })
    config = SimpleNamespace(training=SimpleNamespace(update_rule="conditional_adam"))
    runtime = SimpleNamespace(
        options=SimpleNamespace(),
        estimator=SimpleNamespace(
            options=SimpleNamespace(
                name="lowrank_diagonal",
                lowrank=SimpleNamespace(projection_ridge=0.0),
            ),
            runtime=SimpleNamespace(
                write_conditional_variance=True,
                write_conditional_trace=False,
                write_unconditional_variance=False,
                write_unconditional_trace=False,
                write_rb_gain=False,
            ),
        ),
    )

    estimate, observe = wikitext2._wikitext_estimator_sections(
        config, 10, 4, runtime, None, None, {
            "rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
            "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
            "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0,
        },
    )

    assert (estimate, observe) == (17, 19)
    assert len(calls) == 1
    assert len(observe_calls) == 1


def test_wikitext_dormant_semantics_use_public_runtime_estimator_name() -> None:
    """WikiText learned routes do not report logical zero from a current runtime."""

    runtime = SimpleNamespace(
        options=SimpleNamespace(),
        estimator=SimpleNamespace(options=SimpleNamespace(name="lowrank_diagonal")),
    )

    assert wikitext2._wikitext_dormant_semantics(6, runtime, None) == "estimated"


def test_wikitext_estimator_accounting_accepts_cat_step_private_estimator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WikiText accounting accepts the estimator owner on the real CAT step."""

    monkeypatch.setattr(wikitext2, "lowrank_conditional_query_flops", lambda **_kwargs: 17)
    monkeypatch.setattr(wikitext2, "lowrank_observation_projection_flops", lambda **_kwargs: 19)
    monkeypatch.setattr(wikitext2, "_wikitext_rank", lambda _config: 2)
    monkeypatch.setattr(wikitext2, "_wikitext_lre_observe_facts", lambda *_args: {
        "retained_rank": 2,
        "projection_count": 1,
        "rank_truncation_step_count": 0,
        "diagonal_projection_counts": (),
    })
    config = SimpleNamespace(training=SimpleNamespace(update_rule="conditional_adam"))
    runtime = SimpleNamespace(
        _estimator=SimpleNamespace(
            options=SimpleNamespace(
                name="lowrank_diagonal",
                lowrank=SimpleNamespace(projection_ridge=0.0),
            ),
            runtime=SimpleNamespace(
                write_conditional_variance=True,
                write_conditional_trace=False,
                write_unconditional_variance=False,
                write_unconditional_trace=False,
                write_rb_gain=False,
            ),
        ),
    )

    assert wikitext2._wikitext_dormant_semantics(6, runtime, None) == "estimated"
    assert wikitext2._wikitext_estimator_sections(
        config,
        10,
        4,
        runtime,
        None,
        None,
        {
            "rescue_count": 0,
            "eigen_floor_rescue_count": 0,
            "jitter_retry_count": 0,
            "rescue_arithmetic_flops": 0,
            "active_diagonal_clamp_count": 0,
            "conditional_variance_roundoff_clamp_count": 0,
            "psd_jitter_used_last": 0.0,
        },
    ) == (17, 19)


def test_wikitext_selected_gradient_uses_selected_unit_formula() -> None:
    """Selected attention work uses the established exact backward formula."""

    from tests.workloads.test_wikitext_partial_flops import wiki_config, wiki_provider

    result = wiki_provider(None, "transformer", wiki_config("transformer"),
                           component_ids=("layer:0:attention_head:0",))
    assert result.section_flops["exact_values"] > 0
    assert result.operation_flops["wikitext_attention_backward"] > 0


def test_wikitext_ffn_gradient_counts_dense_activation_adjoint_path() -> None:
    """Selected FFN work uses the established dense activation-adjoint count."""

    from tests.workloads.test_wikitext_partial_flops import wiki_config, wiki_provider

    result = wiki_provider(None, "transformer", wiki_config("transformer"),
                           component_ids=("layer:0:ffn_block:0",))
    assert result.section_flops["exact_values"] > 0
    assert result.operation_flops["wikitext_selected_ffn_backward"] > 0


@pytest.mark.parametrize("moe", (False, True))
def test_wikitext_forward_flops_count_all_six_decoder_layers(moe: bool) -> None:
    attention_part = (
        2 * wikitext2.layer_norm_forward_flops(128, wikitext2._D_MODEL, affine=True)
        + 2 * wikitext2.residual_add_flops(128 * wikitext2._D_MODEL)
        + 4
        * wikitext2.linear_forward_flops(
            128,
            wikitext2._D_MODEL,
            wikitext2._D_MODEL,
            bias=True,
        )
        + wikitext2.attention_flops(
            batch=1,
            query_length=128,
            key_length=128,
            heads=wikitext2._HEAD_COUNT,
            head_width=wikitext2._HEAD_WIDTH,
        )
        + wikitext2.elementwise_scale_flops(wikitext2._HEAD_COUNT * 128 * 128)
        + wikitext2.elementwise_scale_flops(128 * wikitext2._D_MODEL)
    )
    dense_layer = attention_part + ffn_block_flops(
        batch=1,
        sequence_length=128,
        hidden=wikitext2._D_MODEL,
        active_width=wikitext2._FFN_WIDTH,
    )
    dense_layer -= 9 * 128 * wikitext2._FFN_WIDTH
    dense_layer += wikitext2.elementwise_scale_flops(128 * wikitext2._FFN_WIDTH)
    dense_layer += wikitext2.elementwise_scale_flops(128 * wikitext2._D_MODEL)
    if moe:
        moe_layer = attention_part + moe_expert_flops(
            expert_token_counts=(64, 64, 64, 64),
            combine_contribution_counts=tuple(2 for _ in range(128)),
            hidden=wikitext2._D_MODEL,
            expert_hidden=wikitext2._FFN_WIDTH,
        )
        moe_layer -= 9 * 256 * wikitext2._FFN_WIDTH
        moe_layer += wikitext2.linear_forward_flops(128, wikitext2._D_MODEL, 4, bias=True)
        moe_layer += wikitext2.softmax_forward_flops(128, 2)
        moe_layer += wikitext2.elementwise_scale_flops(128 * wikitext2._D_MODEL)
        body = 4 * dense_layer + 2 * moe_layer
    else:
        body = 6 * dense_layer
    embedding = wikitext2.embedding_lookup_flops(128, wikitext2._D_MODEL)
    head = wikitext2.linear_forward_flops(
        128,
        wikitext2._D_MODEL,
        wikitext2._VOCABULARY_SIZE,
        bias=True,
    )

    model = _StepMoEFacts({0: ((64, 64, 64, 64), (64, 64, 64, 64))}) if moe else None
    assert wikitext2._wikitext_transformer_forward_flops(
        batch=1,
        sequence_length=128,
        moe=moe,
        model=model,
        step=0,
        route_facts=None if not moe else ((64, 64, 64, 64), (64, 64, 64, 64)),
    ) == (
        2 * embedding
        + wikitext2.residual_add_flops(128 * wikitext2._D_MODEL)
        + body
        + wikitext2.layer_norm_forward_flops(128, wikitext2._D_MODEL, affine=True)
        + head
    )


def test_wikitext_moe_forward_flops_use_keyed_exact_step_route_facts() -> None:
    """MoE forward FLOPs change with keyed host route facts for the accounted step."""

    value_a = wikitext2._wikitext_transformer_forward_flops(
        batch=1,
        sequence_length=10,
        moe=True,
        model=_StepMoEFacts({0: ((10, 10, 0, 0), (8, 4, 4, 4))}),
        step=0,
        route_facts=((10, 10, 0, 0), (8, 4, 4, 4)),
    )
    value_b = wikitext2._wikitext_transformer_forward_flops(
        batch=1,
        sequence_length=10,
        moe=True,
        model=_StepMoEFacts({0: ((5, 5, 5, 5), (20, 0, 0, 0))}),
        step=0,
        route_facts=((5, 5, 5, 5), (20, 0, 0, 0)),
    )

    assert value_a == value_b


def test_wikitext_moe_all_expert_forward_flops_count_four_routes_per_token() -> None:
    """All-expert control accounting accepts and combines four routes per token."""

    route_facts = ((10, 10, 10, 10), (10, 10, 10, 10))
    model = SimpleNamespace(
        layers=(object(), object(), object(), object(), object(), object()),
        all_experts=True,
    )

    actual = wikitext2._wikitext_transformer_forward_flops(
        batch=1,
        sequence_length=10,
        moe=True,
        model=model,
        step=0,
        route_facts=route_facts,
    )
    top_two = wikitext2._wikitext_transformer_forward_flops(
        batch=1,
        sequence_length=10,
        moe=True,
        model=_StepMoEFacts({0: ((5, 5, 5, 5), (5, 5, 5, 5))}),
        step=0,
        route_facts=((5, 5, 5, 5), (5, 5, 5, 5)),
    )

    expected_difference = 2 * (
            moe_expert_flops(
            expert_token_counts=(10, 10, 10, 10),
            combine_contribution_counts=tuple(4 for _ in range(10)),
            hidden=wikitext2._D_MODEL,
            expert_hidden=wikitext2._FFN_WIDTH,
        )
            - moe_expert_flops(
            expert_token_counts=(5, 5, 5, 5),
            combine_contribution_counts=tuple(2 for _ in range(10)),
            hidden=wikitext2._D_MODEL,
            expert_hidden=wikitext2._FFN_WIDTH,
        )
        + wikitext2.softmax_forward_flops(10, 4)
        - wikitext2.softmax_forward_flops(10, 2)
        - 9 * 20 * wikitext2._FFN_WIDTH
    )
    assert actual - top_two == expected_difference


def test_wikitext_moe_forward_flops_reject_raw_wrong_step_route_facts() -> None:
    """Raw MoE route facts from another step cannot satisfy step-zero accounting."""

    facts0 = ((10, 10, 0, 0), (8, 4, 4, 4))
    facts1 = ((5, 5, 5, 5), (20, 0, 0, 0))
    model = _StepMoEFacts({0: facts0, 1: facts1})

    value0 = wikitext2._wikitext_transformer_forward_flops(
        batch=1,
        sequence_length=10,
        moe=True,
        model=model,
        step=0,
        route_facts=facts0,
    )
    value1 = wikitext2._wikitext_transformer_forward_flops(
        batch=1,
        sequence_length=10,
        moe=True,
        model=model,
        step=1,
        route_facts=facts1,
    )
    explicit_value = wikitext2._wikitext_transformer_forward_flops(
        batch=1,
        sequence_length=10,
        moe=True,
        route_facts=facts1,
        step=0,
    )

    assert value0 == value1
    assert explicit_value == value1


def test_wikitext_moe_forward_flops_reject_missing_wrong_step_and_latest_facts() -> None:
    """MoE forward FLOPs require route facts owned by the requested step."""

    with pytest.raises(CATConfigurationError):
        wikitext2._wikitext_transformer_forward_flops(
            batch=1,
            sequence_length=10,
            moe=True,
            route_facts=None,
            step=0,
        )
    with pytest.raises(CATConfigurationError):
        wikitext2._wikitext_transformer_forward_flops(
            batch=1,
            sequence_length=10,
            moe=True,
            model=_StepMoEFacts({1: ((10, 10, 0, 0), (8, 4, 4, 4))}),
            route_facts=None,
            step=0,
        )
    assert isinstance(
        wikitext2._wikitext_transformer_forward_flops(
            batch=1,
            sequence_length=10,
            moe=True,
            model=SimpleNamespace(
                layers=(object(), object(), object(), object(), object(), object()),
                moe_route_count_facts=((10, 10, 0, 0), (8, 4, 4, 4)),
            ),
            route_facts=((10, 10, 0, 0), (8, 4, 4, 4)),
            step=0,
        ),
        int,
    )


@pytest.mark.parametrize(
    "route_facts",
    (
        ((10, 10, 0, 0),),
        ((10, 10, 0), (8, 4, 4, 4)),
        ((10, 10, 0, -1), (8, 4, 4, 4)),
        ((9, 10, 0, 0), (8, 4, 4, 4)),
        ((10, True, 0, 0), (8, 4, 4, 4)),
    ),
)
def test_wikitext_moe_forward_flops_reject_invalid_route_facts(route_facts: Any) -> None:
    """MoE forward FLOPs reject incomplete or invalid host route facts."""

    with pytest.raises(CATConfigurationError):
        wikitext2._wikitext_transformer_forward_flops(
            batch=1,
            sequence_length=10,
            moe=True,
            model=_StepMoEFacts({0: route_facts}),
            route_facts=route_facts,
            step=0,
        )


def test_wikitext_moe_forward_flops_reject_tensor_only_route_counts() -> None:
    """MoE forward FLOPs do not read tensor routing-count diagnostics."""

    class TensorCountsOnly:
        """Model double that fails if tensor diagnostics are read."""

        layers = (object(), object(), object(), object(), object(), object())

        @property
        def routing_counts(self) -> Any:
            """Reject tensor diagnostic access from FLOP accounting."""

            raise AssertionError("tensor routing_counts must not be read")

    with pytest.raises(CATConfigurationError):
        wikitext2._wikitext_transformer_forward_flops(
            batch=1,
            sequence_length=10,
            moe=True,
            model=TensorCountsOnly(),
            route_facts=None,
            step=0,
        )


def test_wikitext_moe_route_count_source_has_no_tensor_copy_or_fallback() -> None:
    """MoE route-count FLOP source has no tensor copy path or fallback split."""

    forward_source = inspect.getsource(wikitext2._wikitext_transformer_forward_flops)
    source = inspect.getsource(wikitext2._wikitext_moe_counts)
    lookup_source = inspect.getsource(wikitext2.WikiText2MoE.moe_route_count_device_facts_for_step)
    params = inspect.signature(wikitext2._wikitext_transformer_forward_flops).parameters

    assert "route_facts" in params
    assert "moe_route_count_facts_for_step" not in forward_source
    assert ".detach().cpu().tolist()" not in source
    assert ".cpu()" not in source
    assert ".tolist()" not in source
    assert "moe_route_count_device_facts_for_step" in lookup_source
    assert ".detach().cpu().tolist()" not in lookup_source
    assert ".cpu()" not in lookup_source
    assert ".tolist()" not in lookup_source
    assert "routed = int(tokens) * 2" not in source
    assert "base = routed // 4" not in source
    assert "extra = routed % 4" not in source
    assert "CATConfigurationError" in source
    assert "global_step" in source


def test_wikitext_parameter_selection_has_no_resampling_or_router_logit_control() -> None:
    selection_source = "\n".join(
        (
            inspect.getsource(wikitext2._build_wikitext_geometry),
            inspect.getsource(wikitext2._bind_wikitext_parameter_closure),
            inspect.getsource(wikitext2._bind_wikitext_native_parameter_closure_views),
        )
    ).lower()
    for forbidden in ("resampl", "post_selection_repair", "router_logits", "top_indices"):
        assert forbidden not in selection_source


def test_wikitext_moe_model_exposes_host_route_facts_by_exact_step() -> None:
    """WikiText MoE stores host integer route facts keyed by global step."""

    model = wikitext2.WikiText2MoE(root_seed=5, batch_size=1)
    model.eval()
    tokens = torch.arange(128, dtype=torch.int64).reshape(1, 128)
    model(tokens, global_step=0)
    facts = model.moe_route_count_facts_for_step(0)

    assert len(facts) == 2
    assert all(isinstance(row, tuple) for row in facts)
    assert all(len(row) == 4 for row in facts)
    assert all(type(value) is int for row in facts for value in row)
    assert all(sum(row) == 256 for row in facts)


def test_wikitext_moe_deferred_flops_use_requested_step_after_later_forward() -> None:
    """Deferred MoE FLOP accounting uses step-zero facts after a step-one forward."""

    model = wikitext2.WikiText2MoE(root_seed=5, batch_size=1)
    model.eval()
    tokens0 = torch.zeros((1, 128), dtype=torch.int64)
    tokens1 = torch.ones((1, 128), dtype=torch.int64)
    model(tokens0, global_step=0)
    facts0 = model.moe_route_count_facts_for_step(0)
    model(tokens1, global_step=1)
    with pytest.raises(CATConfigurationError, match="missing"):
        model.moe_route_count_facts_for_step(0)
    facts1 = model.moe_route_count_facts_for_step(1)

    value0_after_step1 = wikitext2._wikitext_transformer_forward_flops(
        batch=1,
        sequence_length=128,
        moe=True,
        model=model,
        step=0,
        route_facts=facts0,
    )
    value0_expected = wikitext2._wikitext_transformer_forward_flops(
        batch=1,
        sequence_length=128,
        moe=True,
        model=_StepMoEFacts({0: facts0}),
        step=0,
        route_facts=facts0,
    )
    value1_wrong = wikitext2._wikitext_transformer_forward_flops(
        batch=1,
        sequence_length=128,
        moe=True,
        model=_StepMoEFacts({0: facts1}),
        step=0,
        route_facts=facts1,
    )

    assert value0_after_step1 == value0_expected
    assert value0_after_step1 == value1_wrong


def test_native_selected_linear_branch_does_not_materialise_dense_parameter_adjoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native selected Linear emission computes only the activation adjoint."""

    module = torch.nn.Linear(3, 2, bias=True)
    source = torch.randn(4, 3)
    output_adjoint = torch.randn(4, 2)
    values = torch.full((8,), float("nan"))
    spans = {
        "linear.weight": (0, 6),
        "linear.bias": (6, 8),
    }
    calls: list[tuple[int, int, bool, torch.dtype, torch.dtype]] = []

    def reject_dense_parameter_adjoint(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("dense parameter adjoint")

    def selected_op(
        graph_source: torch.Tensor,
        graph_adjoint: torch.Tensor,
            active_indices: torch.Tensor,
            active_count: torch.Tensor,
            coordinate_count: int,
            weight_start: int,
            bias_start: int,
            output_width: int,
        input_width: int,
        has_bias: bool,
        fatal_selector_status: torch.Tensor,
        fatal_estimator_status: torch.Tensor,
        destination: torch.Tensor,
    ) -> None:
        del active_indices, active_count, coordinate_count
        del output_width, input_width, fatal_selector_status, fatal_estimator_status, destination
        calls.append((weight_start, bias_start, has_bias, graph_source.dtype, graph_adjoint.dtype))

    monkeypatch.setattr(wikitext2, "_linear_parameter_adjoint", reject_dense_parameter_adjoint)
    monkeypatch.setattr(torch.ops.CAT, "linear_selected_backward_values", selected_op, raising=False)

    input_adjoint = wikitext2._emit_linear_parameter_values(
        module=module,
        source=source,
        output_adjoint=output_adjoint,
        name="linear",
        native_names={"linear"},
        active_indices=torch.tensor([0, 6], dtype=torch.int64),
        active_count=torch.tensor(2, dtype=torch.int64),
        fatal_selector_status=torch.tensor(0, dtype=torch.int32),
        fatal_estimator_status=torch.tensor(0, dtype=torch.int32),
        values=values,
        spans=spans,
        copy_native_full_parameters=False,
        use_native_selected_ops=True,
        active_prefix=None,
        active_prefix_mask=None,
        native_mixed=True,
    )

    assert input_adjoint.shape == source.shape
    assert calls == [(0, 6, True, torch.float16, torch.float16)]
    assert torch.isnan(values).all().item()


def test_empty_moe_expert_emits_selected_parameter_coordinates_without_prefix_scratch() -> None:
    """An empty native expert still records its selected coordinates."""

    module = torch.nn.Linear(3, 2, bias=True)
    values = torch.full((8,), float("nan"))
    spans = {
        "linear.weight": (0, 6),
        "linear.bias": (6, 8),
    }

    input_adjoint = wikitext2._emit_linear_parameter_values(
        module=module,
        source=torch.empty((0, 3)),
        output_adjoint=torch.empty((0, 2)),
        name="linear",
        native_names=set(),
        active_indices=torch.tensor([1, 7], dtype=torch.int64),
        active_count=torch.tensor(2, dtype=torch.int64),
        fatal_selector_status=torch.tensor(0, dtype=torch.int32),
        fatal_estimator_status=torch.tensor(0, dtype=torch.int32),
        values=values,
        spans=spans,
        copy_native_full_parameters=False,
        use_native_selected_ops=False,
        active_prefix=None,
        active_prefix_mask=None,
        native_mixed=False,
    )

    assert input_adjoint.shape == (0, 3)
    assert values[1].item() == 0.0
    assert values[7].item() == 0.0
    assert torch.isnan(values[[0, 2, 3, 4, 5, 6]]).all().item()


@pytest.mark.cuda
def test_wikitext_native_adam_owns_scalar_time_and_shared_latches() -> None:
    """The production helper uses real Transformer parameters and CAT guards."""
    from cat.options import CATOptions, ConstantSchedule, DistributionOptions, EstimatorOptions, OptimizerOptions, SelectorOptions
    from cat.step import build_cat_step

    model = wikitext2.WikiText2Transformer(root_seed=17, batch_size=1).cuda()
    optimizer = OptimizerOptions(rule="adamw", learning_rate=0.001, momentum=None,
                                beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0,
                                weight_decay_mode="none", weight_decay_scope="none",
                                grad_clip_norm=0.0, grad_clip_scope="none", lr_schedule=ConstantSchedule())
    options = CATOptions(seed=17, active_ratio=1.0, warmup_steps=0, planned_steps=2,
                         closure="None", compute_level="cpp_kernel", optimizer=optimizer)
    runtime = build_cat_step(model, options=options,
                            selector=SelectorOptions(name="random_sparse_architectural", unit="ffn_block"),
                            estimator=EstimatorOptions(name="zero"), distribution=DistributionOptions(),
                            loss_fn=lambda *_args, **_kwargs: None,
                            exact_values_fn=lambda *_args, **_kwargs: None)
    applier = runtime._optimiser
    assert applier is not None
    assert applier.fatal_selector_status is runtime._selector.fatal_selector_status
    assert applier.fatal_estimator_status is runtime._estimator.fatal_estimator_status
    assert not hasattr(applier, "_adam_step_descriptors")
    assert all(record.parameter is parameter for record, (_, parameter) in
               zip(applier.parameter_records, model.named_parameters(), strict=True))
    runtime._select(0)
    steps, denominators = applier._adam_step_vector, applier._adam_denominators
    applier._prepare_logical_step(0, 2, None,
               active_segment_descriptor=runtime._selector.active_parameter_descriptors)
    torch.cuda.synchronize()
    assert applier._adam_step_vector is steps
    assert applier._adam_denominators is denominators
    torch.testing.assert_close(steps, torch.ones_like(steps))
    expected = torch.tensor([0.1, 0.001], dtype=torch.float64, device="cuda").expand_as(denominators)
    torch.testing.assert_close(denominators, expected)

@pytest.mark.cuda
def test_attention_score_product_keeps_fp16_operands_and_fp32_output() -> None:
    """Attention scores must not overflow in a half-output product before softmax."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    query = torch.full((1, 1, 2, 32), 1000.0, dtype=torch.float16, device="cuda")
    key = torch.full((1, 1, 2, 32), 1000.0, dtype=torch.float16, device="cuda")

    with torch.autocast(device_type="cuda", dtype=torch.float16):
        scores = wikitext2._attention_score_matmul(query, key)

    assert scores.dtype == torch.float32
    assert bool(torch.isfinite(scores).all())
    torch.testing.assert_close(scores, torch.full_like(scores, 32_000_000.0 / 32.0**0.5))


@pytest.mark.cuda
def test_transformer_native_route_feeds_saved_activation_adjoint_graph_ops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = load_and_validate_config(
        "configs/test-suite/transformer_wikitext2/native_reference_condition/experiment.toml"
    )
    config = replace(config, training=replace(config.training, max_steps=1))
    assert config.data is not None
    config = replace(
        config,
        data=replace(
            config.data,
            subset=replace(
                config.data.subset,
                train_examples=1,
                val_examples=1,
                selection="first_after_seeded_shuffle",
            ) if config.data.subset is not None else None,
        ),
    )
    monkeypatch.setattr(wikitext2, "build_wikitext2_data", _single_wikitext_batch)
    workload = wikitext2.build_transformer_workload(config)
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    calls: dict[str, list[tuple[torch.dtype, torch.dtype]]] = {"attention": [], "ffn": [], "linear": []}
    original_attention = torch.ops.CAT.attention_head_backward_values_out
    original_ffn = torch.ops.CAT.ffn_block_backward_values_out
    original_linear = torch.ops.CAT.linear_all_active_backward_values

    def spy_attention(*args: Any, **kwargs: Any) -> Any:
        calls["attention"].append((args[0].dtype, args[1].dtype))
        return original_attention(*args, **kwargs)

    def spy_ffn(*args: Any, **kwargs: Any) -> Any:
        calls["ffn"].append((args[0].dtype, args[1].dtype))
        return original_ffn(*args, **kwargs)

    def spy_linear(*args: Any, **kwargs: Any) -> Any:
        calls["linear"].append((args[0].dtype, args[1].dtype))
        return original_linear(*args, **kwargs)

    monkeypatch.setattr(torch.ops.CAT, "attention_head_backward_values_out", spy_attention)
    monkeypatch.setattr(torch.ops.CAT, "ffn_block_backward_values_out", spy_ffn)
    monkeypatch.setattr(torch.ops.CAT, "linear_all_active_backward_values", spy_linear)
    batch = workload.data_to_device(next(iter(workload.train_loader)), step=0)
    runtime._select(0)
    selection = runtime._submitted_state()[0]
    prediction = workload.forward(selection, batch, step=0)
    loss = workload.loss(prediction, batch, step=0)
    exact = workload.acquire_exact(selection, loss, step=0)

    assert exact.dtype == torch.float32
    assert not calls["attention"]
    assert not calls["ffn"]
    assert calls["linear"]
    assert all(pair == (torch.float32, torch.float32) for pair in calls["linear"])


@pytest.mark.cuda
def test_wikitext_native_data_to_device_stages_short_batch_full_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = load_and_validate_config(
        "configs/test-suite/transformer_wikitext2/native_reference_condition/experiment.toml"
    )
    monkeypatch.setattr(wikitext2, "build_wikitext2_data", _short_wikitext_batch)
    workload = wikitext2.build_transformer_workload(config)
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None

    batch = workload.data_to_device(next(iter(workload.train_loader)), step=0)
    workload.forward(None, batch, step=0)
    torch.cuda.synchronize()

    dropout_modules = tuple(module for module in workload.model.modules() if isinstance(module, StepSeededDropout))
    counts = [int(module.element_count_device.item()) for module in dropout_modules]
    assert counts[:4] == [
        3 * wikitext2._HEAD_COUNT * 128 * 128,
        3 * 128 * wikitext2._D_MODEL,
        3 * 128 * wikitext2._FFN_WIDTH,
        3 * 128 * wikitext2._D_MODEL,
    ]


@pytest.mark.cuda
def test_wikitext_attention_dropout_counts_are_activation_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = load_and_validate_config(
        "configs/test-suite/transformer_wikitext2/native_reference_condition/experiment.toml"
    )
    config.cat.selector["unit"] = "attention_head"
    key = ("transformer_wikitext2", "attention_head", "gradient", "cpp_kernel")
    config = replace(
        config,
        support_key=key,
    )
    monkeypatch.setattr(wikitext2, "build_wikitext2_data", _short_wikitext_batch)
    workload = wikitext2.build_transformer_workload(config)
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None

    batch = workload.data_to_device(next(iter(workload.train_loader)), step=0)
    runtime._select(0)
    selection = runtime._submitted_state()[0]
    workload.forward(selection, batch, step=0)
    torch.cuda.synchronize()

    attention_dropout = next(
        module
        for name, module in workload.model.named_modules()
        if name.endswith("attention.attention_dropout")
    )
    count = int(attention_dropout.element_count_device.item())
    assert count == 3 * wikitext2._HEAD_COUNT * 128 * 128
    assert count != workload._geometry.units[0].coordinate_cost

@pytest.mark.cuda
def test_wikitext_ffn_dropout_counts_are_activation_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = load_and_validate_config(
        "configs/test-suite/transformer_wikitext2/native_reference_condition/experiment.toml"
    )
    config = replace(config, cat=replace(config.cat, closure="parameter"))
    config.cat.selector["unit"] = "ffn_block"
    key = ("transformer_wikitext2", "ffn_block", "parameter", "cpp_kernel")
    config = replace(
        config,
        support_key=key,
    )
    monkeypatch.setattr(wikitext2, "build_wikitext2_data", _short_wikitext_batch)
    workload = wikitext2.build_transformer_workload(config)
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None

    batch = workload.data_to_device(next(iter(workload.train_loader)), step=0)
    runtime._select(0)
    selection = runtime._submitted_state()[0]
    workload.forward(selection, batch, step=0)
    torch.cuda.synchronize()

    activation_dropouts = tuple(
        module
        for name, module in workload.model.named_modules()
        if name.endswith("ffn.activation_dropout")
    )
    unit_counts = [int(module.element_count_device.item()) for module in activation_dropouts]
    assert unit_counts[:6] == [3 * 128 * wikitext2._FFN_WIDTH] * 6
    assert unit_counts[0] != workload._geometry.units[0].coordinate_cost


@pytest.mark.cuda
@pytest.mark.parametrize("active_ratio", (0.01, 1.0))
def test_moe_native_route_feeds_saved_routed_expert_state(
    monkeypatch: pytest.MonkeyPatch,
    active_ratio: float,
) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = load_and_validate_config(
        "configs/test-suite/moe_wikitext2/native_reference_condition/experiment.toml"
    )
    config = replace(config, training=replace(config.training, max_steps=1))
    assert config.data is not None
    config = replace(
        config,
        data=replace(
            config.data,
            subset=replace(
                config.data.subset,
                train_examples=1,
                val_examples=1,
                selection="first_after_seeded_shuffle",
            ) if config.data.subset is not None else None,
        ),
    )
    config = replace(config, cat=replace(config.cat, active_ratio=active_ratio, active_count=None))
    monkeypatch.setattr(wikitext2, "build_wikitext2_data", _single_wikitext_batch)
    workload = wikitext2.build_moe_workload(config)
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    batch = workload.data_to_device(next(iter(workload.train_loader)), step=0)
    runtime._select(0)
    selection = runtime._submitted_state()[0]
    if active_ratio != 1.0:
        mixed_indices = sorted(
            set(workload._geometry.forced_indices) | set(workload._geometry.units[0].flat_indices)
        )
        mixed_active = torch.tensor(mixed_indices, dtype=torch.int64, device="cuda")
        selection = SimpleNamespace(
            active_indices=mixed_active,
            dormant_indices=selection.dormant_indices,
            diagnostics=SimpleNamespace(
                active_count_device=torch.tensor(len(mixed_indices), dtype=torch.int64, device="cuda")
            ),
        )
    prediction = workload.forward(selection, batch, step=0)
    loss = workload.loss(prediction, batch, step=0)
    workspace_records: list[tuple[torch.Tensor, int, int]] = []
    for layer in workload.model.layers:
        if not isinstance(layer.ffn, wikitext2._Top2MoEFFN):
            continue
        token_count = int(layer.ffn.native_state["input"].shape[0])
        for workspace in (
            layer.ffn.native_source_adjoint_workspace,
            layer.ffn.native_routed_weight_adjoint_workspace,
            layer.ffn.native_router_adjoint_workspace,
        ):
            workspace.fill_(17.0)
            workspace_records.append((workspace, token_count, int(workspace.data_ptr())))
    exact = workload.acquire_exact(selection, loss, step=0)
    torch.cuda.synchronize()

    active = int(selection.diagnostics.active_count_device.detach().cpu())
    total = workload._geometry.total_coordinates
    assert exact.dtype == torch.float32
    active_values = exact.narrow(0, 0, active)
    assert torch.isfinite(active_values).all().item()
    assert workspace_records
    for workspace, token_count, pointer in workspace_records:
        assert int(workspace.data_ptr()) == pointer
        assert torch.all(workspace[token_count:].reshape(-1) == 17.0).item()
    if active_ratio == 1.0:
        assert active == total
    else:
        assert 0 < active < total


@pytest.mark.cuda
def test_selected_parameter_writer_targets_global_coordinates() -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    values = torch.full((8,), float("nan"), dtype=torch.float32, device="cuda")
    spans = {"parameter": (2, 6)}
    active_indices = torch.tensor([0, 2, 4, 6], dtype=torch.int64, device="cuda")
    active_count = torch.tensor(3, dtype=torch.int64, device="cuda")
    wikitext2._copy_parameter_value(
        values,
        spans,
        "parameter",
        torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch.float32, device="cuda"),
        active_indices,
        active_count,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(
        values.index_select(0, torch.tensor([2, 4], dtype=torch.int64, device="cuda")),
        torch.tensor([10.0, 30.0], dtype=torch.float32, device="cuda"),
    )
    assert torch.isnan(values.index_select(0, torch.tensor([0, 6, 7], dtype=torch.int64, device="cuda"))).all().item()


@pytest.mark.cuda
@pytest.mark.parametrize(
    "route_id",
    (
        "transformer-natural-component-gradient-cpp",
        "transformer-attention-head-gradient-cpp",
        "transformer-ffn-block-parameter-cpp",
        "moe-expert-gradient-cpp",
        "moe-expert-parameter-cpp",
        "moe-attention-head-gradient-cpp",
    ),
)
def test_wikitext_native_exact_rejects_hidden_gradient_api_use(
    monkeypatch: pytest.MonkeyPatch,
    route_id: str,
) -> None:
    """Claim-bearing WikiText native routes run when gradient APIs raise."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")

    def reject_hidden_call(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("hidden gradient API call")

    monkeypatch.setattr(wikitext2, "build_wikitext2_data", _single_wikitext_batch)
    monkeypatch.setattr(torch.autograd, "grad", reject_hidden_call)
    monkeypatch.setattr(torch.autograd, "backward", reject_hidden_call)
    monkeypatch.setattr(torch.Tensor, "backward", reject_hidden_call)
    if hasattr(torch, "func"):
        monkeypatch.setattr(torch.func, "grad", reject_hidden_call)
        monkeypatch.setattr(torch.func, "vjp", reject_hidden_call)
        monkeypatch.setattr(torch.func, "jacrev", reject_hidden_call)
    config = _wikitext_route_config(route_id, compute_level="cpp_kernel")
    workload = (
        wikitext2.build_moe_workload(config)
        if config.use_case.protocol_id.startswith("moe")
        else wikitext2.build_transformer_workload(config)
    )
    exact, active = _run_wikitext_one_batch_exact(workload)

    assert exact.dtype == torch.float32
    assert torch.isfinite(exact.index_select(0, active)).all().item()


@pytest.mark.cuda
@pytest.mark.parametrize(
    "route_id",
    (
        "transformer-baseline-cpp",
        "transformer-natural-component-gradient-cpp",
        "transformer-attention-head-gradient-cpp",
        "transformer-ffn-block-parameter-cpp",
    ),
)
def test_wikitext_native_exact_matches_dense_reference_one_batch_per_route(
    monkeypatch: pytest.MonkeyPatch,
    route_id: str,
) -> None:
    """Native exact values match the one-batch dense route on active ids."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    monkeypatch.setattr(wikitext2, "build_wikitext2_data", _single_wikitext_batch)
    native_config = _wikitext_route_config(route_id, compute_level="cpp_kernel")
    dense_config = _wikitext_route_config(route_id, compute_level="tensor")
    build_native = (
        wikitext2.build_moe_workload
        if native_config.use_case.protocol_id.startswith("moe")
        else wikitext2.build_transformer_workload
    )
    build_dense = (
        wikitext2.build_moe_workload
        if dense_config.use_case.protocol_id.startswith("moe")
        else wikitext2.build_transformer_workload
    )
    native_workload = build_native(native_config)
    dense_workload = build_dense(dense_config)

    native_exact, active = _run_wikitext_one_batch_exact(native_workload)
    dense_exact, dense_active = _run_wikitext_one_batch_exact(dense_workload)

    assert torch.equal(active, dense_active), route_id

    native_active = native_exact.index_select(0, active)
    dense_active = dense_exact.index_select(0, active)
    delta = (native_active - dense_active).abs()
    worst_active_offset = int(torch.argmax(delta).detach().cpu())
    worst_coordinate = int(active[worst_active_offset].detach().cpu())
    worst_name = next(
        entry.name
        for entry in native_workload._geometry.entries
        if int(entry.offset_start) <= worst_coordinate < int(entry.offset_end)
    )

    assert torch.allclose(
        native_active,
        dense_active,
        rtol=2e-2,
        atol=5e-2,
    ), (
        route_id,
        float(delta.max().detach().cpu()),
        float(torch.quantile(delta, 0.999).detach().cpu()),
        int((delta > 1e-3).sum().detach().cpu()),
        int(delta.numel()),
        worst_name,
        worst_coordinate,
    )
def test_host_lre_realised_wikitext_observation_and_missing_query(monkeypatch: pytest.MonkeyPatch) -> None:
    """WikiText retains factual observation projections and rejects missing query facts."""
    from cat.flops import LowRankFlopFactError
    monkeypatch.setattr(wikitext2, "_wikitext_rank", lambda config: 2)
    config = SimpleNamespace(training=SimpleNamespace(update_rule="sgd"))
    runtime = SimpleNamespace(estimator=SimpleNamespace(options=SimpleNamespace(name="lowrank_diagonal")))
    observe = {"retained_rank": 0, "projection_count": 1, "rank_truncation_step_count": 0,
               "diagonal_projection_counts": (0,)}
    query = {"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
             "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
             "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0}
    zero = wikitext2._wikitext_estimator_sections(config, 10, 4, runtime, observe, None, query)
    changed = {**observe, "diagonal_projection_counts": (3,)}
    assert wikitext2._wikitext_estimator_sections(config, 10, 4, runtime, changed, None, query)[1] - zero[1] == 6
    with pytest.raises(LowRankFlopFactError):
        wikitext2._wikitext_estimator_sections(config, 10, 4, runtime, observe, None, {})
    with pytest.raises(LowRankFlopFactError):
        wikitext2._wikitext_estimator_sections(config, 10, 4, runtime, observe, None, {**query, "jitter_retry_count": "bad"})
    from cat.common import CATConfigurationError
    original_runtime = runtime
    runtime = SimpleNamespace(estimator=SimpleNamespace(options=SimpleNamespace()))
    with pytest.raises(CATConfigurationError):
        wikitext2._wikitext_estimator_sections(config, 10, 4, runtime, observe, None, query)
    runtime = original_runtime
    def broken(**kwargs: object) -> int:
        raise RuntimeError("device evidence unavailable")
    monkeypatch.setattr(wikitext2, "lowrank_conditional_query_flops", broken)
    with pytest.raises(RuntimeError, match="device evidence unavailable"):
        wikitext2._wikitext_estimator_sections(config, 10, 4, runtime, observe, None, query)



def test_host_lre_realised_wikitext2_invalid_observation_is_factual() -> None:
    from cat.flops import LowRankFlopFactError

    payload = SimpleNamespace(lre_observe_facts={"projection_count": "bad"}, projection_count="bad")
    with pytest.raises(LowRankFlopFactError):
        wikitext2._wikitext_lre_observe_facts(payload, None)
