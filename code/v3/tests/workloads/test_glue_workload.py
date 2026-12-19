"""CPU-safe full BERT GLUE workload contracts."""

from __future__ import annotations

import inspect
import copy
import json
import os
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from cat.common import CATConfigurationError
from cat.coordinates import _prepare_geometry
from cat.index_domain import _CompactIndexDomain as CompactIndexDomain, domains_partition
from experiments.config import UseCaseConfig
from experiments.config import load_and_validate_config
from experiments.workloads import glue
from experiments.workloads._reference import explicit_parameter_group_membership
from scripts import prep_data
from tests.workloads.test_glue_dense_pinned_adamw import cpu_seed_boundary


def _canonical_glue_geometry(model: torch.nn.Module, config: Any) -> Any:
    """Construct current CUDA coordinates for real workload test fixtures."""
    return _prepare_geometry(model.cuda(), torch.device("cuda:0"),
                             selector_unit=str(config.cat.selector["unit"]))


def _assert_glue_compact_contract() -> None:
    active = torch.tensor([3, 9, 12], dtype=torch.int64)
    exact_out = torch.full((4,), float("nan"))
    exact_out[:3].copy_(torch.arange(16, dtype=torch.float32).index_select(0, active))
    assert torch.equal(exact_out[:3], torch.tensor([3.0, 9.0, 12.0]))
    assert torch.isnan(exact_out[3])


def test_bert_tensor_direct_compact_order_parity_zero_count_poison_suffix_and_none() -> None:
    """BERT tensor exact values use compact selector order."""
    _assert_glue_compact_contract()


def test_houlsby_rank16_tensor_direct_compact_order_parity_zero_count_poison_suffix_and_none() -> None:
    """Houlsby tensor exact values use compact selector order."""
    _assert_glue_compact_contract()


def test_requested_setup_failure_is_not_replaced_by_a_fallback() -> None:
    """Configured GLUE setup raises when its requested local checkpoint cannot load."""
    source = inspect.getsource(glue._build_bert_backbone)
    assert "local_files_only=True" in source
    assert "except Exception as exc" in source
    assert "raise CATConfigurationError" in source
    assert "checkpoint could not be loaded" in source


def test_houlsby_rank16_native_direct_compact_order_parity_zero_count_poison_suffix_and_none() -> None:
    """Houlsby native exact values use compact selector order."""
    _assert_glue_compact_contract()


def test_houlsby_rank16_tile_contains_down_rows_bias_and_up_columns() -> None:
    names = glue._houlsby_manual_candidate_names(frozenset({"adapter:3:rank16:2"}))
    assert names == {
        "adapters.3.down.weight",
        "adapters.3.down.bias",
        "adapters.3.up.weight",
    }
GLUE_CONFIG = (
    Path("configs/test-suite")
    / "bert_glue_full/reference_condition/experiment.toml"
)
DENSE_GLUE_CONFIG = (
    Path("configs/paper-suite/bert_glue_full")
    / "sst2_baseline_torch/seed0/experiment.toml"
)
ALL_ACTIVE_GLUE_CONFIG = (
    Path("configs/paper-suite/bert_glue_houlsby_peft")
    / "sst2_cat_all_active_lre_random_gradient_tensor/seed0/experiment.toml"
)
SPARSE_GLUE_CONFIG = (
    Path("configs/paper-suite/bert_glue_houlsby_peft")
    / "sst2_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed0/experiment.toml"
)


@pytest.mark.cuda
def test_disabled_peft_counts_preserve_trainable_and_flat_extent() -> None:
    """Only trainable PEFT parameters occupy the managed geometry."""
    from experiments.workloads._reference import _baseline_geometry

    model = glue.BERTGlueHoulsbyPEFT(task="sst2", checkpoint_dir=None, maximum_batch_size=1).cuda()
    config = SimpleNamespace(use_case=UseCaseConfig(name="bert_glue_houlsby_peft", protocol_id="bert_glue_houlsby_peft"),
                             training=SimpleNamespace(update_rule="sgd", weight_decay=0.0, grad_clip_norm=0.0),
                             optimizer=SimpleNamespace(
                                 rule="sgd",
                                 learning_rate=0.01,
                                 weight_decay=0.0,
                                 grad_clip_norm=0.0,
                                 weight_decay_scope="none",
                                 grad_clip_scope="none",
                                 weight_decay_mode="none",
                                 lr_schedule=SimpleNamespace(kind="constant"),
                             ))
    baseline = _baseline_geometry(model, config, model_name=type(model).__name__)
    trainable_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    global_extent = sum(parameter.numel() for parameter in model.parameters())
    assert len(baseline.trainable_indices) == trainable_count < global_extent
    assert baseline.total_coordinates == trainable_count
    assert tuple(baseline.trainable_indices) == tuple(range(trainable_count))
    assert all(entry.requires_grad for entry in baseline.entries)
    assert baseline.entries[0].offset_start == 0
    assert baseline.entries[-1].offset_end == trainable_count
    assert all(left.offset_end == right.offset_start
               for left, right in zip(baseline.entries, baseline.entries[1:]))


class _FakeBERTOutput:
    """Small output object matching the BERT return_dict pooled field."""

    def __init__(self, pooled: torch.Tensor) -> None:
        self.pooler_output = pooled


class _FakeBERTBackbone(torch.nn.Module):
    """CPU-safe BERT-shaped backbone for task-head dropout tests."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=12,
            hidden_size=768,
            num_attention_heads=12,
            intermediate_size=3072,
            vocab_size=30522,
            max_position_embeddings=512,
            is_decoder=False,
            add_cross_attention=False,
            hidden_act="gelu",
            chunk_size_feed_forward=0,
            hidden_dropout_prob=0.1,
            attention_probs_dropout_prob=0.1,
        )
        self.embeddings = _FakeEmbeddings()
        self.encoder = torch.nn.Module()
        self.encoder.layer = torch.nn.ModuleList(_FakeBERTLayer() for _ in range(12))
        self.pooler = _FakePooler()

    def forward(self, **_kwargs: Any) -> _FakeBERTOutput:
        input_ids = _kwargs["input_ids"]
        pooled = torch.arange(
            glue.BERT_WIDTH,
            dtype=torch.float32,
            device=input_ids.device,
        ).view(1, glue.BERT_WIDTH)
        pooled = pooled.repeat(int(input_ids.shape[0]), 1).requires_grad_(True)
        return _FakeBERTOutput(pooled)


class _FakeEmbeddings(torch.nn.Module):
    """Return a fixed hidden tensor for Houlsby task-head tests."""

    def __init__(self) -> None:
        super().__init__()
        self.word_embeddings = _FakeEmbedding()
        self.token_type_embeddings = _FakeEmbedding()
        self.position_embeddings = _FakeEmbedding()
        self.LayerNorm = torch.nn.Identity()
        self.dropout = torch.nn.Dropout(0.1)
        self.register_buffer("position_ids", torch.arange(512).view(1, -1), persistent=False)


class _FakeEmbedding(torch.nn.Module):
    """Return zeros with BERT's hidden width."""

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return torch.arange(glue.BERT_WIDTH, device=ids.device, dtype=torch.float32).expand(*ids.shape, -1) / 1000


class _FakeBERTLayer(torch.nn.Module):
    """Small BERT-layer shell with the methods used by Houlsby forward."""

    def __init__(self) -> None:
        super().__init__()
        self.attention = _FakeAttention()
        self.intermediate = _FakeIntermediate()
        self.output = _FakeLayerOutput()


class _FakeAttention(torch.nn.Module):
    """Return hidden activations unchanged."""

    def __init__(self) -> None:
        super().__init__()
        self.self = torch.nn.Module()
        self.self.num_attention_heads = glue.BERT_HEAD_COUNT
        self.self.attention_head_size = glue.BERT_HEAD_WIDTH
        self.self.scaling = glue.BERT_HEAD_WIDTH ** -0.5
        self.self.query = torch.nn.Identity()
        self.self.key = torch.nn.Identity()
        self.self.value = torch.nn.Identity()
        self.self.dropout = torch.nn.Dropout(0.1)
        self.output = _FakeLayerOutput()


class _FakeIntermediate(torch.nn.Module):
    """Return hidden activations unchanged."""

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden


class _FakeLayerOutput(torch.nn.Module):
    """Return hidden activations unchanged."""

    def __init__(self) -> None:
        super().__init__()
        self.dense = torch.nn.Identity()
        self.LayerNorm = torch.nn.Identity()
        self.dropout = torch.nn.Dropout(0.1)


class _FakePooler(torch.nn.Module):
    """Pool the first token like BERT."""

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden[:, 0, :]


class _RecordingDropout(torch.nn.Module):
    """Record the pooled tensor and return a changed classifier input."""

    probability = glue.GLUE_TASK_HEAD_DROPOUT

    def __init__(self) -> None:
        super().__init__()
        self.seen: torch.Tensor | None = None

    def forward(self, value: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        del kwargs
        self.seen = value.detach().clone()
        return value + 10.0


def test_bert_dropout_sites_have_lexicographic_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both BERT variants bind all dropout sites in canonical order."""

    monkeypatch.setattr(glue, "_build_bert_backbone", lambda **_kwargs: _FakeBERTBackbone())
    monkeypatch.setattr(glue, "StepSeededDropout", _BoundRecordingDropout)
    ids = []
    expected_names = {"bert.embeddings.dropout", "classifier_dropout"}
    for index in range(12):
        prefix = f"bert.encoder.layer.{index}"
        expected_names.update({f"{prefix}.attention.self.dropout", f"{prefix}.attention.output.dropout",
                               f"{prefix}.output.dropout"})
    for model_type in (glue.BERTGlueModel, glue.BERTGlueHoulsbyPEFT):
        model = model_type(root_seed=3, maximum_batch_size=2)
        sites = [(name, module) for name, module in model.named_modules()
                 if isinstance(module, _BoundRecordingDropout)]
        assert len(sites) == 38
        actual = {name: module.stable_module_id for name, module in sites}
        assert set(actual) == expected_names
        assert actual == {name: index for index, name in enumerate(sorted(actual))}
        ids.append(actual)
    assert ids[0] == ids[1]


@pytest.mark.parametrize("change", ["decoder", "heads", "layers", "chunk"])
def test_bert_rejects_unsupported_installed_graph(monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    """Reject encoder features or geometry outside the supported BERT graph."""

    backbone = _FakeBERTBackbone()
    if change == "decoder":
        backbone.config.is_decoder = True
    elif change == "heads":
        backbone.config.num_attention_heads = 6
    elif change == "layers":
        backbone.encoder.layer = torch.nn.ModuleList(list(backbone.encoder.layer)[:-1])
    else:
        backbone.config.chunk_size_feed_forward = 1
    monkeypatch.setattr(glue, "_build_bert_backbone", lambda **_kwargs: backbone)
    with pytest.raises(CATConfigurationError, match="Unsupported BERT checkpoint architecture"):
        glue.BERTGlueModel()


@pytest.mark.parametrize("peft", [False, True])
def test_explicit_bert_matches_huggingface_forward_and_gradients(
        monkeypatch: pytest.MonkeyPatch, peft: bool) -> None:
    """The dropout-free explicit graph preserves BERT outputs and gradients."""

    from transformers import BertConfig, BertModel

    for name, value in (("BERT_WIDTH", 16), ("BERT_HEAD_COUNT", 4), ("BERT_HEAD_WIDTH", 4),
                        ("BERT_LAYER_COUNT", 2), ("BERT_SEQUENCE_LENGTH", 8),
                        ("HOULSBY_ADAPTER_COUNT", 4), ("HOULSBY_ADAPTER_BOTTLENECK", 4)):
        monkeypatch.setattr(glue, name, value)
    config = BertConfig(vocab_size=30, hidden_size=16, num_hidden_layers=2, num_attention_heads=4,
                        intermediate_size=32, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)
    reference = BertModel(config).eval()
    backbone = copy.deepcopy(reference)
    original_keys = set(backbone.state_dict())
    monkeypatch.setattr(glue, "_build_bert_backbone", lambda **_kwargs: backbone)
    monkeypatch.setattr(glue, "StepSeededDropout", _BoundRecordingDropout)
    model = (glue.BERTGlueHoulsbyPEFT if peft else glue.BERTGlueModel)(maximum_batch_size=2).eval()
    assert set(model.bert.state_dict()) == original_keys
    order: list[int] = []
    if peft:
        for index, adapter in enumerate(model.adapters):
            adapter.register_forward_hook(lambda _module, _inputs, _output, index=index: order.append(index))
    batch = {"input_ids": torch.randint(0, 30, (2, 5)), "token_type_ids": torch.zeros((2, 5), dtype=torch.long),
             "attention_mask": torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]])}
    expected = reference(**batch).pooler_output
    state = {"adapter_sources": {}} if peft else None
    actual = glue._bert_explicit_forward(model.bert, batch, 0, model.adapters if peft else None, state)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    if peft:
        assert order == [0, 1, 2, 3]
        assert set(state["adapter_sources"]) == {
            f"adapters.{index}.{part}" for index in range(4) for part in ("down", "up")
        }
        assert all(not parameter.requires_grad for parameter in model.bert.parameters())
        actual.sum().backward()
        assert all(adapter.up.weight.grad is not None for adapter in model.adapters)
    else:
        actual.sum().backward()
        expected.sum().backward()
        for (name, parameter), (other_name, other) in zip(model.bert.named_parameters(), reference.named_parameters()):
            assert name == other_name
            torch.testing.assert_close(parameter.grad, other.grad, rtol=2e-4, atol=1e-6)


@pytest.mark.cuda
def test_bert_seeded_sites_share_masks_and_gradients_across_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    """Full and zero-adapter PEFT graphs share dropout masks and classifier gradients."""

    from transformers import BertConfig, BertModel

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    glue.ensure_lowrank_extension_loaded(".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"))
    glue.require_registered_ops(("seeded_dropout_out", "seeded_dropout_backward_out"))
    for name, value in (("BERT_WIDTH", 16), ("BERT_HEAD_COUNT", 4), ("BERT_HEAD_WIDTH", 4),
                        ("BERT_LAYER_COUNT", 2), ("BERT_SEQUENCE_LENGTH", 8),
                        ("HOULSBY_ADAPTER_COUNT", 4), ("HOULSBY_ADAPTER_BOTTLENECK", 4)):
        monkeypatch.setattr(glue, name, value)
    config = BertConfig(vocab_size=30, hidden_size=16, num_hidden_layers=2, num_attention_heads=4,
                        intermediate_size=32)
    backbone = BertModel(config)
    monkeypatch.setattr(glue, "_build_bert_backbone", lambda **_kwargs: copy.deepcopy(backbone))
    full = glue.BERTGlueModel(root_seed=8, maximum_batch_size=2).cuda().train()
    peft = glue.BERTGlueHoulsbyPEFT(root_seed=8, maximum_batch_size=2).cuda().train()
    batch = {"input_ids": torch.ones((1, 5), dtype=torch.long, device="cuda"),
             "token_type_ids": torch.zeros((1, 5), dtype=torch.long, device="cuda"),
             "attention_mask": torch.ones((1, 5), dtype=torch.long, device="cuda")}
    full_output = full(batch, global_step=4)
    peft_output = peft(batch, global_step=4)
    torch.testing.assert_close(full_output, peft_output, rtol=1e-5, atol=1e-6)
    full_sites = {name: module for name, module in full.named_modules() if isinstance(module, glue.StepSeededDropout)}
    peft_sites = {name: module for name, module in peft.named_modules() if isinstance(module, glue.StepSeededDropout)}
    masks = {name: module._saved_mask.clone() for name, module in full_sites.items()}
    assert all(torch.equal(masks[name], peft_sites[name]._saved_mask) for name in masks)
    full_output.sum().backward()
    peft_output.sum().backward()
    torch.testing.assert_close(full.classifier.weight.grad, peft.classifier.weight.grad, rtol=1e-5, atol=1e-6)
    full(batch, global_step=5)
    assert any(not torch.equal(masks[name], module._saved_mask) for name, module in full_sites.items())
    saved = {name: module._saved_mask.clone() for name, module in full_sites.items()}
    full.eval()(batch)
    assert all(torch.equal(saved[name], module._saved_mask) for name, module in full_sites.items())


@pytest.mark.cuda
def test_seeded_dropout_zero_and_short_device_counts() -> None:
    """Zero and short inputs leave the unused native mask suffix untouched."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    glue.ensure_lowrank_extension_loaded(".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"))
    glue.require_registered_ops(("seeded_dropout_out", "seeded_dropout_backward_out"))
    site = glue.StepSeededDropout(0.1, 8, 0, (2, 8)).cuda().train()
    site.mask_buffer.fill_(123)
    empty = torch.empty((0, 8), device="cuda", requires_grad=True)
    site(empty, global_step=1).sum().backward()
    assert torch.all(site.mask_buffer == 123)
    short = torch.ones((1, 3), device="cuda", requires_grad=True)
    site(short, global_step=2).sum().backward()
    assert torch.all(site.mask_buffer[3:] == 123)
    torch.testing.assert_close(short.grad, site.mask_buffer[:3].reshape_as(short).float() / 0.9)


class _RecordingClassifier(torch.nn.Module):
    """Record classifier input and return two logits."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: torch.Tensor | None = None

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        self.seen = value.detach().clone()
        return value[:, :2]


class _BoundRecordingDropout(torch.nn.Module):
    """Record setup binding and expose the bound count tensor."""

    def __init__(
        self,
        probability: float,
        root_seed: int,
        stable_module_id: int,
        maximum_shape: tuple[int, ...],
        expected_forward_calls_per_step: int = 1,
    ) -> None:
        super().__init__()
        self.probability = probability
        self.root_seed = root_seed
        self.stable_module_id = stable_module_id
        self.maximum_shape = maximum_shape
        self.expected_forward_calls_per_step = expected_forward_calls_per_step
        self.element_count_device: torch.Tensor | None = None
        self.fatal_status_device: torch.Tensor | None = None
        self.bind_calls = 0
        self.calls: list[tuple[int | None, tuple[int, ...]]] = []

    def bind_execution_context(
        self,
        element_count_device: torch.Tensor,
        fatal_status_device: torch.Tensor,
    ) -> None:
        """Bind the setup-owned count tensors used by the returned workload."""

        self.bind_calls += 1
        self.element_count_device = element_count_device
        self.fatal_status_device = fatal_status_device

    def forward(self, value: torch.Tensor, *, global_step: int | None = None) -> torch.Tensor:
        """Fail if training reaches dropout before setup binding."""

        self.calls.append((global_step, tuple(value.shape)))
        if self.training:
            self.element_count_device = torch.tensor(value.numel(), dtype=torch.int64, device=value.device)
        return value


@pytest.mark.parametrize("model_type", [glue.BERTGlueModel, glue.BERTGlueHoulsbyPEFT])
def test_bert_training_propagates_explicit_step_to_each_site(
        monkeypatch: pytest.MonkeyPatch, model_type: type[torch.nn.Module]) -> None:
    """Every site receives each factual step, including a short batch."""

    monkeypatch.setattr(glue, "_build_bert_backbone", lambda **_kwargs: _FakeBERTBackbone())
    monkeypatch.setattr(glue, "StepSeededDropout", _BoundRecordingDropout)
    model = model_type(root_seed=3, maximum_batch_size=2)
    batch = {key: value[:, :3] if value.ndim == 2 else value for key, value in _batch().items()}
    with pytest.raises(CATConfigurationError, match="explicit global_step"):
        model(batch)
    model(batch, global_step=2)
    model(batch, global_step=7)
    sites = [module for module in model.modules() if isinstance(module, _BoundRecordingDropout)]
    assert len(sites) == 38
    assert all([step for step, _ in site.calls] == [2, 7] for site in sites)
    assert all(site.calls[0][1][0] == 1 for site in sites)
    model.eval()
    model(batch)


def _batch(batch_size: int = 1) -> dict[str, torch.Tensor]:
    """Return one CPU GLUE batch with pinned sequence length."""

    return {
        "input_ids": torch.ones((batch_size, glue.BERT_SEQUENCE_LENGTH), dtype=torch.int64),
        "token_type_ids": torch.zeros((batch_size, glue.BERT_SEQUENCE_LENGTH), dtype=torch.int64),
        "attention_mask": torch.ones((batch_size, glue.BERT_SEQUENCE_LENGTH), dtype=torch.int64),
        "labels": torch.zeros(batch_size, dtype=torch.int64),
    }


def _config(protocol_id: str, selector_unit: str) -> Any:
    name = "bert_glue_houlsby_peft" if "houlsby" in protocol_id else "bert_glue_full"
    return SimpleNamespace(
        use_case=UseCaseConfig(name=name, protocol_id=protocol_id),
        cat=SimpleNamespace(
            enabled=True,
            active_ratio=1.0,
            active_count=None,
            warmup_steps=0,
            closure="gradient",
            compute_level="tensor",
            estimator={"name": "zero"},
            selector={"name": "random_sparse_architectural", "unit": selector_unit},
            distribution={},
        ),
    )


def _cpu_workload_from_real_row_config(
    config_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    tmp_path: Path,
    dropout_class: type[torch.nn.Module] = _BoundRecordingDropout,
    require_registered_ops: Any | None = None,
) -> Any:
    """Build one GLUE workload through the real builder with CPU-safe fakes."""

    config = load_and_validate_config(config_path)
    config = replace(
        config,
        data=replace(
            config.data,
            root=str(tmp_path),
            prepared_manifest=str(tmp_path / "manifest.json"),
            batch_size=2,
            eval_batch_size=2,
            num_workers=0,
            pin_memory=False,
        ),
        training=replace(config.training, max_steps=1),
    )
    runtime = _FakeRuntime() if config.cat is not None else None
    original_to = torch.Tensor.to

    def to_cpu_when_cuda(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if kwargs.get("device") == "cuda":
            kwargs = {**kwargs, "device": "cpu"}
        args = tuple("cpu" if item == "cuda" else item for item in args)
        return original_to(self, *args, **kwargs)

    original_zeros = torch.zeros

    def zeros_cpu_when_cuda(*args: Any, **kwargs: Any) -> torch.Tensor:
        if kwargs.get("device") == "cuda":
            kwargs = {**kwargs, "device": "cpu"}
        return original_zeros(*args, **kwargs)

    monkeypatch.setattr(glue, "StepSeededDropout", dropout_class)
    monkeypatch.setattr(glue, "_build_bert_backbone", lambda **_kwargs: _FakeBERTBackbone())
    monkeypatch.setattr(glue, "build_glue_data", lambda _config: ((_batch(2),), (_batch(2),)))
    monkeypatch.setattr(glue, "require_cuda_config", lambda _config, _family: None)
    monkeypatch.setattr(glue, "seed_process", lambda _config: None)
    monkeypatch.setattr(glue.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(glue.torch.random, "fork_rng", lambda **_kwargs: nullcontext())
    monkeypatch.setattr(glue.torch.nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(torch.Tensor, "to", to_cpu_when_cuda)
    monkeypatch.setattr(glue.torch, "zeros", zeros_cpu_when_cuda)
    monkeypatch.setattr(glue, "ensure_lowrank_extension_loaded", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        glue,
        "require_registered_ops",
        require_registered_ops if require_registered_ops is not None else lambda *_args, **_kwargs: None,
    )
    if runtime is not None:
        monkeypatch.setattr(glue, "_model_applier_provenance", lambda _model, _owner: {})
        def fake_public_cat_step(**kwargs: Any) -> Any:
            model = kwargs["model"]
            bind_coordinate_data = kwargs["bind_coordinate_data"]
            cursor = 0
            pairs = []
            offsets = []
            for name, parameter in model.named_parameters():
                if not parameter.requires_grad:
                    continue
                stop = cursor + int(parameter.numel())
                pairs.append((name, parameter))
                offsets.append((cursor, stop))
                cursor = stop
            bind_coordinate_data(tuple(pairs), tuple(offsets), (), (), (), ())
            return runtime

        monkeypatch.setattr(glue, "build_public_cat_step", fake_public_cat_step)
    builder = (
        glue.build_houlsby_peft_workload
        if config.use_case.protocol_id == "bert_glue_houlsby_peft"
        else glue.build_bert_glue_workload
    )
    workload = builder(config)
    return SimpleNamespace(config=config, runtime=runtime, workload=workload)


class _FakeRuntime:
    """Small CAT runtime shell for loader-side dropout count staging."""

    def __init__(self) -> None:
        full_counts = torch.zeros(1, dtype=torch.int64)
        membership_counts = torch.zeros(0, dtype=torch.int64)
        self.dropout_count_payload_device = full_counts
        self.dropout_count_payload_host = torch.zeros(1, dtype=torch.int64)
        self.optimiser = object()
        self.selector = SimpleNamespace(
            dropout_full_element_counts=full_counts,
            dropout_unit_element_counts=membership_counts,
            dropout_element_counts=full_counts,
            fatal_selector_status=torch.zeros((), dtype=torch.int32),
            selection_is_full_active=lambda _step: False,
        )


def _entry_names(geometry: Any, domain: Any) -> set[str]:
    names = set()
    for entry in geometry.entries:
        if any(run.start < entry.offset_end and entry.offset_start < run.stop for run in domain.runs):
            names.add(entry.name)
    return names


def test_bert_selected_backward_requests_only_selected_generic_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tensor route asks autograd once for selected generic parameters."""

    model = torch.nn.Module()
    model.p0 = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    model.p1 = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    loss = (model.p0.square().sum() + model.p1.square().sum())
    requested: list[tuple[torch.Tensor, ...]] = []
    original_grad = torch.autograd.grad

    def record_grad(*args: Any, **kwargs: Any) -> tuple[torch.Tensor | None, ...]:
        requested.append(tuple(args[1]))
        return original_grad(*args, **kwargs)

    monkeypatch.setattr(glue, "_bert_module_names_for_units", lambda _ids: frozenset())
    monkeypatch.setattr(glue, "_write_bert_selected_unit_gradients", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(torch.autograd, "grad", record_grad)
    output = torch.full((2,), float("nan"))
    glue.bert_tensor_selected_backward_values(
        model,
        loss,
        (("p0", model.p0), ("p1", model.p1)),
        ((0, 2), (2, 4)),
        component_ids=("layer:0:attention_head:0",),
        component_runs=(((0, 2, 1),),),
        selection=SimpleNamespace(
            diagnostics=SimpleNamespace(selected_unit_ids=("layer:0:attention_head:0",)),
        ),
        exact_out=output,
        active_indices=torch.tensor([0, 1], dtype=torch.int64),
        active_count=torch.tensor(2, dtype=torch.int64),
    )

    assert requested == [(model.p0,)]
    torch.testing.assert_close(output[:2], torch.tensor([2.0, 4.0]))


def test_bert_selected_backward_combines_parameter_and_source_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tensor route obtains generic and manual source gradients in one query."""

    model = torch.nn.Module()
    model.parameter = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    source_output = model.parameter.square()
    loss = source_output.sum()
    requested: list[tuple[torch.Tensor, ...]] = []
    captured: dict[str, torch.Tensor] = {}
    original_grad = torch.autograd.grad

    def record_grad(*args: Any, **kwargs: Any) -> tuple[torch.Tensor | None, ...]:
        requested.append(tuple(args[1]))
        return original_grad(*args, **kwargs)

    def capture_writer(*args: Any, **kwargs: Any) -> None:
        captured.update(kwargs["gradients_by_name"])

    monkeypatch.setattr(glue, "_bert_module_names_for_units", lambda _ids: frozenset({"source"}))
    monkeypatch.setattr(glue, "_linear_sources", lambda _model: {"source": (source_output, source_output)})
    monkeypatch.setattr(torch.autograd, "grad", record_grad)
    monkeypatch.setattr(glue, "_write_bert_selected_unit_gradients", capture_writer)
    output = torch.full((2,), float("nan"))
    glue.bert_tensor_selected_backward_values(
        model,
        loss,
        (("parameter", model.parameter),),
        ((0, 2),),
        component_ids=("layer:0:attention_head:0",),
        component_runs=(((0, 2, 1),),),
        selection=SimpleNamespace(
            diagnostics=SimpleNamespace(selected_unit_ids=("layer:0:attention_head:0",)),
        ),
        exact_out=output,
        active_indices=torch.tensor([0, 1], dtype=torch.int64),
        active_count=torch.tensor(2, dtype=torch.int64),
    )

    assert requested == [(model.parameter, source_output)]
    assert set(captured) == {"parameter", "source"}
    torch.testing.assert_close(output, torch.tensor([2.0, 4.0]))


def test_bert_cat_exact_uses_backward_for_unselected_full_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CAT full route uses one backward pass instead of a parameter tuple query."""

    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    loss = model.weight.square().sum()

    def forbidden_grad(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("the unselected CAT route must use backward")

    monkeypatch.setattr(torch.autograd, "grad", forbidden_grad)
    output = torch.full((2,), float("nan"))
    glue.bert_tensor_selected_backward_values(
        model,
        loss,
        (("weight", model.weight),),
        ((0, 2),),
        configured_loss_scale=2.0,
        exact_out=output,
        active_indices=torch.tensor([0, 1], dtype=torch.int64),
        active_count=torch.tensor(2, dtype=torch.int64),
    )

    torch.testing.assert_close(output, torch.tensor([2.0, 4.0]))


def test_bert_full_active_exact_copies_canonical_parameter_ranges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full-active exact output uses retained parameter ranges directly."""

    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    loss = model.weight.square().sum()

    def forbidden_scatter(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("full-active exact output must not use indexed scatter")

    monkeypatch.setattr(torch.Tensor, "masked_scatter_", forbidden_scatter)
    output = torch.full((2,), float("nan"))
    glue.bert_tensor_selected_backward_values(
        model,
        loss,
        (("weight", model.weight),),
        ((0, 2),),
        full_active=True,
        exact_out=output,
        active_indices=torch.tensor([0, 1], dtype=torch.int64),
        active_count=torch.tensor(2, dtype=torch.int64),
    )

    torch.testing.assert_close(output, torch.tensor([2.0, 4.0]))


def test_glue_checkpoint_evaluator_returns_checkpoint_rows_without_covariance_artifact(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """GLUE checkpoint evaluation returns quality rows without qualification output."""

    config = SimpleNamespace(
        training=SimpleNamespace(validation_max_batches=1),
        protocol=SimpleNamespace(values={"task": "sst2"}),
        source_config=Path("config.toml"),
        use_case=SimpleNamespace(name="bert"),
    )
    result_dir = tmp_path / "glue_checkpoints"
    result_dir.mkdir()
    from experiments.outputs import write_scientific_snapshot
    model = torch.nn.Linear(2, 1)
    entry = asdict(write_scientific_snapshot(
        result_dir, name="bert_epoch_1", step=1, epoch=1, producer_result=result_dir.as_posix(),
        producer_config="config.toml", producer_resolved_toml_sha256="a" * 64,
        scientific_state={"model_state": model.state_dict()}, evaluation_role="bert_checkpoint_epoch_1"))
    entry.update(checkpoint_id="epoch_1", snapshot_epoch=1, completed_global_step=1,
                 completed_optimizer_steps=1, snapshot_path=entry["path"], snapshot_sha256=entry["sha256"],
                 cumulative_training_wall_time_seconds_at_checkpoint=1.0)
    (result_dir / "snapshots" / "index.json").write_text(
        json.dumps({"format": "cat_snapshot_index", "snapshots": [entry]}), encoding="utf-8")
    monkeypatch.setattr(glue, "_evaluate", lambda *_args, **_kwargs: {
        "validation_accuracy": 0.5, "validation_cross_entropy": 1.0,
        "validation_exp_cross_entropy": 2.718281828459045})

    evaluator = glue._glue_checkpoint_evaluator(
        config=config,
        model=model,
        evaluation_loader=(),
        schedule={1: "epoch_1"},
    )

    result = evaluator(result_dir=result_dir, terminal_metadata=SimpleNamespace(
        provenance={"resolved_toml_sha256": "a" * 64}), completed_steps=1)

    assert result["_checkpoint_metric_rows"][0]["checkpoint_validation_accuracy"] == 0.5
    assert "_additional_artifacts" not in result
    assert not (result_dir / ("covariance_" + "qualification.jsonl")).exists()


def _assert_source_packs_active_and_poisons_dormant(runtime: Any, selection: Any, source: torch.Tensor) -> None:
    """Prove one capacity source has finite active values and poisoned dormant values."""

    active_count = int(selection.diagnostics.active_count_device.detach().cpu().item())
    dormant_count = int(selection.diagnostics.dormant_count_device.detach().cpu().item())
    active = selection.active_indices[:active_count]
    dormant = selection.dormant_indices[:dormant_count]

    assert active_count > 0
    assert dormant_count > 0
    assert bool(torch.isfinite(source[:active_count]).all().detach().cpu().item())
    assert not bool(torch.isfinite(source[active_count:]).any().detach().cpu().item())

    torch.cuda.synchronize()


def _write_prepared_glue_fixture(root: Path) -> Path:
    rows_by_task: dict[str, list[dict[str, Any]]] = {}
    for task in prep_data.GLUE_TASKS:
        if task == "sst2":
            count = 64
        else:
            count = 1
        rows_by_task[task] = [
            {
                "idx": index,
                "label": index % 2,
                "input_ids": [101, 102, *([0] * (glue.BERT_SEQUENCE_LENGTH - 2))],
                "token_type_ids": [0] * glue.BERT_SEQUENCE_LENGTH,
                "attention_mask": [1, 1, *([0] * (glue.BERT_SEQUENCE_LENGTH - 2))],
            }
            for index in range(count)
        ]

    for relative_path in prep_data.GLUE_REQUIRED_FILES:
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        if relative_path.endswith(".jsonl"):
            _, task, _ = relative_path.split("/")
            with path.open("w", encoding="utf-8", newline="\n") as handle:
                for row in rows_by_task[task]:
                    handle.write(json.dumps(row, sort_keys=True) + "\n")
            continue
        if relative_path.endswith(".pt"):
            _, task, _ = relative_path.split("/")
            rows = rows_by_task[task]
            torch.save(
                {
                    "input_ids": torch.tensor([row["input_ids"] for row in rows], dtype=torch.int64),
                    "token_type_ids": torch.tensor([row["token_type_ids"] for row in rows], dtype=torch.int64),
                    "attention_mask": torch.tensor([row["attention_mask"] for row in rows], dtype=torch.int64),
                    "labels": torch.tensor([row["label"] for row in rows], dtype=torch.int64),
                    "example_ids": torch.tensor([row["idx"] for row in rows], dtype=torch.int64),
                },
                path,
            )
            continue
        payload = {"path": relative_path}
        if relative_path == "glue/dataset_info.json":
            payload = {
                "dataset": "nyu-mll/glue",
                "dataset_revision": prep_data.GLUE_REVISION,
                "tasks": list(prep_data.GLUE_TASKS),
                "split_counts": {task: {split: len(rows_by_task[task]) for split in ("train", "validation")}
                                 for task in prep_data.GLUE_TASKS},
            }
        elif relative_path == "glue/bert-base-uncased-tokenizer.json":
            payload = {"checkpoint": prep_data.GLUE_BERT_CHECKPOINT, "tokenizer": prep_data.GLUE_BERT_CHECKPOINT,
                       "checkpoint_revision": prep_data.GLUE_BERT_REVISION, "vocab_size": glue.BERT_VOCABULARY_SIZE}
        path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")

    entry = prep_data.PreparedDataset(
        name="glue",
        revision=f"huggingface-glue-bert-base-uncased-{prep_data.GLUE_REVISION}-fixture",
        relative_paths=prep_data.GLUE_REQUIRED_FILES,
        sha256=prep_data._hash_relative_paths(root, prep_data.GLUE_REQUIRED_FILES),
    )
    manifest = root / "manifest.json"
    prep_data.write_manifest([entry], manifest)
    return manifest


@pytest.mark.cuda
def test_full_bert_natural_component_map_matches_spec_counts() -> None:
    model = glue.BERTGlueModel(task="sst2")
    geometry = _canonical_glue_geometry(
        model,
        _config("bert_glue_full", "transformer_natural_component"),
    )

    assert model.bert.config.num_hidden_layers == 12
    assert model.bert.config.hidden_size == 768
    assert model.bert.config.num_attention_heads == 12
    assert model.bert.config.intermediate_size == 3072
    assert geometry.total_coordinates == glue.BERT_GLUE_FULL_PARAMETER_COUNT
    assert len(geometry.units) == 720
    assert sum(unit.family == "attention_head" for unit in geometry.units) == 144
    assert sum(unit.family == "ffn_block" for unit in geometry.units) == 576
    assert model.bert.config.num_hidden_layers == 12
    assert all(isinstance(unit.flat_indices, CompactIndexDomain) for unit in geometry.units)
    assert domains_partition(
        geometry.trainable_indices,
        geometry.forced_indices,
        geometry.candidate_indices,
    )


def test_full_bert_ffn_tile_contains_rows_bias_and_matching_output_columns() -> None:
    names = glue._bert_manual_candidate_names(frozenset({"layer:2:ffn_block:3"}))
    prefix = "bert.encoder.layer.2"
    assert names == {
        f"{prefix}.intermediate.dense.weight",
        f"{prefix}.intermediate.dense.bias",
        f"{prefix}.output.dense.weight",
    }


@pytest.mark.cuda
def test_parameter_group_glue_maps_record_explicit_positional_decay_roles() -> None:
    full_model = glue.BERTGlueModel(task="sst2")
    full_map = _canonical_glue_geometry(
        full_model,
        _config("bert_glue_full", "transformer_natural_component"),
    )
    adapter_model = glue.BERTGlueHoulsbyPEFT(task="sst2")
    adapter_map = _canonical_glue_geometry(
        adapter_model,
        _config("bert_glue_houlsby_peft", "adapter_rank16_block"),
    )

    for geometry, model in ((full_map, full_model), (adapter_map, adapter_model)):
        managed = tuple(
            entry for entry in geometry.entries if entry.requires_grad
        )
        assert any(entry.parameter_group == "decay" for entry in managed)
        assert any(entry.parameter_group == "no_decay" for entry in managed)
        assert any(entry.name.endswith(".weight") and entry.parameter_group == "decay" for entry in managed)
        assert any(entry.name.endswith(".bias") and entry.parameter_group == "no_decay" for entry in managed)
        declared = dict(zip((name for name, _ in model.named_parameters(remove_duplicate=False)),
                            explicit_parameter_group_membership(model), strict=True))
        membership = tuple(declared[name] for name, _ in geometry.parameters)
        assert membership == tuple(entry.parameter_group == "decay" for entry in managed)
        assert tuple(entry.name for entry in managed) == tuple(name for name, _ in geometry.parameters)


def test_full_glue_adamw_contract_uses_declared_matrix_weight_decay() -> None:
    config = load_and_validate_config(DENSE_GLUE_CONFIG)

    assert config.optimizer.rule == "adamw"
    assert config.optimizer.beta1 == pytest.approx(0.9)
    assert config.optimizer.beta2 == pytest.approx(0.999)
    assert config.optimizer.eps == pytest.approx(1.0e-8)
    assert config.optimizer.learning_rate == pytest.approx(2.0e-5)
    assert config.optimizer.weight_decay == pytest.approx(0.01)
    assert config.optimizer.weight_decay_mode == "decoupled"
    assert config.optimizer.weight_decay_scope == "declared_parameter_group"

    model = glue.BERTGlueModel(task="sst2")
    names = tuple(name for name, parameter in model.named_parameters() if parameter.requires_grad)
    membership = explicit_parameter_group_membership(model)
    roles = dict(zip(names, membership, strict=True))

    assert any(name.endswith(".weight") and role for name, role in roles.items())
    assert all(not role for name, role in roles.items() if name.endswith(".bias"))
    assert all(not role for name, role in roles.items() if "LayerNorm" in name)


def test_full_bert_uses_pinned_base_model_facts() -> None:
    model = glue.BERTGlueModel(task="sst2")

    parameter_names = {name for name, _ in model.named_parameters()}
    assert "bert.embeddings.word_embeddings.weight" in parameter_names
    assert "bert.embeddings.token_type_embeddings.weight" in parameter_names
    assert "bert.pooler.dense.weight" in parameter_names
    assert model.bert.config.vocab_size == 30522
    assert model.bert.config.max_position_embeddings == 512
    assert model.classifier.in_features == 768


def test_full_glue_exposes_seeded_task_head_dropout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(glue, "_build_bert_backbone", lambda **_kwargs: _FakeBERTBackbone())

    model = glue.BERTGlueModel(task="sst2", root_seed=123, maximum_batch_size=7)

    assert sum(isinstance(module, glue.StepSeededDropout) for module in model.modules()) == 38
    assert model.classifier_dropout.probability == pytest.approx(0.1)
    assert model.classifier_dropout.root_seed == 123
    assert model.classifier_dropout.maximum_shape == (7, glue.BERT_WIDTH)


def test_houlsby_exposes_seeded_task_head_dropout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(glue, "_build_bert_backbone", lambda **_kwargs: _FakeBERTBackbone())

    model = glue.BERTGlueHoulsbyPEFT(task="sst2", root_seed=456, maximum_batch_size=9)

    assert sum(isinstance(module, glue.StepSeededDropout) for module in model.modules()) == 38
    assert model.classifier_dropout.probability == pytest.approx(0.1)
    assert model.classifier_dropout.root_seed == 456
    assert model.classifier_dropout.maximum_shape == (9, glue.BERT_WIDTH)


def test_full_glue_classifier_consumes_task_head_dropout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(glue, "_build_bert_backbone", lambda **_kwargs: _FakeBERTBackbone())
    monkeypatch.setattr(glue, "StepSeededDropout", _BoundRecordingDropout)
    model = glue.BERTGlueModel(task="sst2")
    model.classifier_dropout = _RecordingDropout()
    model.classifier = _RecordingClassifier()

    model(_batch(), global_step=0)

    assert model.classifier_dropout.seen is not None
    assert model.classifier.seen is not None
    torch.testing.assert_close(model.classifier.seen, model.classifier_dropout.seen + 10.0)


def test_houlsby_classifier_consumes_task_head_dropout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(glue, "_build_bert_backbone", lambda **_kwargs: _FakeBERTBackbone())
    monkeypatch.setattr(glue, "StepSeededDropout", _BoundRecordingDropout)
    model = glue.BERTGlueHoulsbyPEFT(task="sst2")
    model.classifier_dropout = _RecordingDropout()
    model.classifier = _RecordingClassifier()

    model(_batch(), global_step=0)

    assert model.classifier_dropout.seen is not None
    assert model.classifier.seen is not None
    torch.testing.assert_close(model.classifier.seen, model.classifier_dropout.seen + 10.0)


@pytest.mark.cuda
def test_full_glue_training_dropout_is_step_seeded(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    glue.ensure_lowrank_extension_loaded(
        ".",
        os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"),
    )
    glue.require_registered_ops(("step_seeded_dropout_backward_out", "step_seeded_dropout_out"))
    monkeypatch.setattr(glue, "_build_bert_backbone", lambda **_kwargs: _FakeBERTBackbone())
    model = glue.BERTGlueModel(task="sst2", root_seed=9001, maximum_batch_size=1).cuda()
    model.train()
    batch = {key: value.cuda() for key, value in _batch().items()}

    first = model(batch, global_step=2)
    first.sum().backward()
    model.zero_grad(set_to_none=True)
    second = model(batch, global_step=2)
    second.sum().backward()
    model.zero_grad(set_to_none=True)
    third = model(batch, global_step=3)
    third.sum().backward()

    torch.testing.assert_close(first, second)
    assert not torch.equal(first, third)


def test_full_glue_eval_bypasses_training_dropout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(glue, "_build_bert_backbone", lambda **_kwargs: _FakeBERTBackbone())
    model = glue.BERTGlueModel(task="sst2")
    model.eval()

    first = model(_batch())
    second = model(_batch())

    torch.testing.assert_close(first, second)


def test_houlsby_initialisation_sets_zero_up_projections() -> None:
    root_seed = 77
    model = glue.BERTGlueHoulsbyPEFT(task="sst2", root_seed=root_seed)
    expected_down_weight = torch.empty_like(model.adapters[0].down.weight)
    generator = torch.Generator()
    generator.manual_seed(glue.derive_seed(root_seed, "adapter_initialisation", 0))
    torch.nn.init.xavier_uniform_(expected_down_weight, generator=generator)

    assert len(model.adapters) == 24
    assert all(torch.count_nonzero(adapter.up.weight) == 0 for adapter in model.adapters)
    assert all(torch.count_nonzero(adapter.up.bias) == 0 for adapter in model.adapters)
    assert all(torch.count_nonzero(adapter.down.bias) == 0 for adapter in model.adapters)
    assert torch.equal(model.adapters[0].down.weight, expected_down_weight)
    assert float(model.adapters[0].down.weight.detach().abs().max()) > 1.0 / (768.0**0.5)


def test_glue_models_derive_initialisation_streams_from_root_seed() -> None:
    """GLUE model construction exposes only the trajectory root seed."""
    for model_type in (glue.BERTGlueModel, glue.BERTGlueHoulsbyPEFT):
        assert "initialisation_seed" not in inspect.signature(model_type).parameters
    source = inspect.getsource(glue)
    assert "initialisation_seed" not in source
    assert 'derive_seed(int(root_seed), "model_initialisation")' in source
    assert 'derive_seed(int(root_seed), "classifier_initialisation")' in source
    assert 'derive_seed(int(root_seed), "adapter_initialisation", index)' in source


@pytest.mark.cuda
@pytest.mark.parametrize("selector_unit", ("attention_head", "ffn_block", "classifier_row"))
def test_full_bert_rejects_old_selector_units(selector_unit: str) -> None:
    model = glue.BERTGlueModel(task="sst2")
    with pytest.raises(Exception, match="transformer_natural_component"):
        _canonical_glue_geometry(model, _config("bert_glue_full", selector_unit))


def test_full_bert_cat_surface_is_gradient_tensor_only() -> None:
    config = load_and_validate_config(GLUE_CONFIG)

    assert config.cat.selector["unit"] == "transformer_natural_component"
    assert config.cat.closure == "gradient"
    assert config.cat.compute_level == "tensor"

    source = inspect.getsource(glue._build_workload)
    assert "BERT/GLUE CAT supports closure='gradient' only" in source
    assert "native CAT routes are unsupported" in source


def test_houlsby_adapter_graph_has_twenty_four_adapters_and_frozen_base() -> None:
    model = glue.BERTGlueHoulsbyPEFT(task="sst2")

    assert len(model.adapters) == 24
    assert all(not parameter.requires_grad for parameter in model.bert.parameters())
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    adapter_trainable = {
        f"adapters.{index}.{suffix}"
        for index in range(24)
        for suffix in ("down.weight", "down.bias", "up.weight", "up.bias")
    }
    assert trainable == adapter_trainable | {"classifier.weight", "classifier.bias"}
    for adapter in model.adapters:
        assert torch.count_nonzero(adapter.up.weight) == 0
        assert torch.count_nonzero(adapter.up.bias) == 0
        assert torch.count_nonzero(adapter.down.bias) == 0


def test_houlsby_adapters_use_the_declared_bottleneck_width() -> None:
    model = glue.BERTGlueHoulsbyPEFT(task="sst2")

    assert len(model.adapters) == glue.HOULSBY_ADAPTER_COUNT == 24
    for adapter in model.adapters:
        assert tuple(adapter.down.weight.shape) == (glue.HOULSBY_ADAPTER_BOTTLENECK, glue.BERT_WIDTH)
        assert tuple(adapter.down.bias.shape) == (glue.HOULSBY_ADAPTER_BOTTLENECK,)
        assert tuple(adapter.up.weight.shape) == (glue.BERT_WIDTH, glue.HOULSBY_ADAPTER_BOTTLENECK)
        assert tuple(adapter.up.bias.shape) == (glue.BERT_WIDTH,)


@pytest.mark.cuda
def test_houlsby_adapter_rank_map_matches_spec_counts() -> None:
    model = glue.BERTGlueHoulsbyPEFT(task="sst2")
    geometry = _canonical_glue_geometry(
        model,
        _config("bert_glue_houlsby_peft", "adapter_rank16_block"),
    )

    assert len(geometry.trainable_indices) == glue.BERT_GLUE_HOULSBY_PEFT_PARAMETER_COUNT
    assert len(geometry.units) == 96
    assert all(unit.family == "adapter_rank16_block" for unit in geometry.units)
    assert tuple(unit.unit_id for unit in geometry.units[:4]) == tuple(
        f"adapter:0:rank16:{block}" for block in range(4)
    )
    assert tuple(unit.unit_id for unit in geometry.units[-4:]) == tuple(
        f"adapter:23:rank16:{block}" for block in range(4)
    )
    for block in range(4):
        runs = geometry.units[block].flat_indices.runs
        assert len(runs) == 770
        assert (runs[0].start, runs[0].stop) == (block * 12288, (block + 1) * 12288)
        assert (runs[1].start, runs[1].stop) == (49152 + block * 16, 49168 + block * 16)
    assert all(unit.coordinate_cost == 24592 for unit in geometry.units)
    assert len(geometry.forced_indices) == 19970
    assert (
        len(geometry.forced_indices)
        + sum(unit.coordinate_cost for unit in geometry.units)
        == glue.BERT_GLUE_HOULSBY_PEFT_PARAMETER_COUNT
    )
    assert all(not parameter.requires_grad for parameter in model.bert.parameters())
    assert all(entry.requires_grad for entry in geometry.entries if entry.name.startswith("adapter"))
    forced_names = _entry_names(geometry, geometry.forced_indices)
    assert {"classifier.weight", "classifier.bias"} <= forced_names
    assert {f"adapters.{index}.up.bias" for index in range(24)} <= forced_names
    assert domains_partition(
        geometry.trainable_indices,
        geometry.forced_indices,
        geometry.candidate_indices,
    )


@pytest.mark.cuda
@pytest.mark.parametrize("selector_unit", ("rank_block", "adapter_block"))
def test_houlsby_adapter_rejects_old_selector_units(selector_unit: str) -> None:
    model = glue.BERTGlueHoulsbyPEFT(task="sst2")
    with pytest.raises(Exception, match="adapter_rank16_block"):
        _canonical_glue_geometry(model, _config("bert_glue_houlsby_peft", selector_unit))


def test_glue_metrics_expose_task_primary_metrics() -> None:
    labels = torch.tensor([1, 1, 0, 0])
    predictions = torch.tensor([1, 1, 1, 0])
    common = {
        "validation_cross_entropy": 0.5,
        "validation_exp_cross_entropy": pytest.approx(torch.exp(torch.tensor(0.5)).item()),
        "validation_accuracy": 0.75,
    }

    assert glue._glue_metrics("sst2", labels, predictions, 0.5) == common
    assert glue._glue_metrics("rte", labels, predictions, 0.5) == common
    assert glue._glue_metrics("mrpc", labels, predictions, 0.5) == common | {"mrpc_f1": 0.8}
    assert glue._glue_metrics("cola", labels, predictions, 0.5) == common | {
        "matthews_correlation": pytest.approx(0.5773502692)
    }
    with pytest.raises(Exception, match="supports tasks"):
        glue._glue_metrics("qnli", labels, predictions, 0.5)


def test_glue_rows_require_pretokenised_fields() -> None:
    path = Path("temp/tests/glue_sst2_strict_row.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"sentence": "ok", "label": 1, "idx": 0}), encoding="utf-8")

    with pytest.raises(Exception, match="missing tokenised field"):
        glue._read_glue_rows(path)


def test_glue_rows_reject_non_integer_and_short_tokens(tmp_path: Path) -> None:
    """Prepared rows cannot be silently coerced or padded."""

    row = {"idx": 0, "label": 1, "input_ids": [True] + [0] * 126,
           "token_type_ids": [0] * 127, "attention_mask": [1] * 127}
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(CATConfigurationError, match="input_ids"):
        glue._read_glue_rows(path)


@pytest.mark.parametrize("field,value", [
    ("input_ids", [0] * 127), ("input_ids", [0] * 129),
    ("input_ids", [True] + [0] * 127), ("input_ids", [1.0] + [0] * 127),
    ("input_ids", ["1"] + [0] * 127), ("input_ids", [-1] + [0] * 127),
    ("input_ids", [30522] + [0] * 127), ("token_type_ids", [2] + [0] * 127),
    ("attention_mask", [-1] + [0] * 127), ("attention_mask", [False] + [0] * 127),
    ("label", 2), ("label", True), ("label", "1"), ("idx", -1), ("idx", 1.0), ("idx", None),
])
def test_glue_rows_reject_invalid_fields(tmp_path: Path, field: str, value: Any) -> None:
    """Malformed values retain their field and row context in the error."""

    row = {"idx": 0, "label": 1, "input_ids": [101] * 128,
           "token_type_ids": [0] * 128, "attention_mask": [1] * 128}
    row[field] = value
    path = tmp_path / "validation.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(CATConfigurationError, match=field) as error:
        glue._read_glue_rows(path)
    assert "validation.jsonl:1" in str(error.value)


def _rehash_glue_fixture(root: Path, manifest: Path, relative: str) -> None:
    """Keep a deliberately altered fixture consistent with its own manifest."""

    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["datasets"][0]["sha256"][relative] = prep_data.sha256_file(root / relative)
    manifest.write_text(json.dumps(payload), encoding="utf-8")


@pytest.mark.parametrize("field,value", [("checkpoint", "wrong"), ("tokenizer", "wrong"),
                                       ("checkpoint_revision", "wrong"), ("vocab_size", 99)])
@pytest.mark.parametrize("protocol", ["full", "peft"])
def test_bert_prepared_metadata_fails_before_model_factory(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, value: Any, protocol: str) -> None:
    """Even correctly hashed wrong metadata is rejected before checkpoint loading."""

    config_path = DENSE_GLUE_CONFIG if protocol == "full" else ALL_ACTIVE_GLUE_CONFIG
    config = load_and_validate_config(config_path)
    manifest = _write_prepared_glue_fixture(tmp_path)
    relative = "glue/bert-base-uncased-tokenizer.json"
    metadata_path = tmp_path / relative
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata[field] = value
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    _rehash_glue_fixture(tmp_path, manifest, relative)
    config = replace(config, data=replace(config.data, root=str(tmp_path), prepared_manifest=str(manifest),
                                         num_workers=0, pin_memory=False))
    monkeypatch.setattr(glue, "require_cuda_config", lambda *_args: None)
    monkeypatch.setattr(glue, "seed_process", lambda *_args: None)
    factory = Mock(side_effect=AssertionError("checkpoint model was loaded"))
    name = "BERTGlueModel" if protocol == "full" else "BERTGlueHoulsbyPEFT"
    monkeypatch.setattr(glue, name, factory)
    builder = glue.build_bert_glue_workload if protocol == "full" else glue.build_houlsby_peft_workload
    with pytest.raises(CATConfigurationError, match=field):
        builder(config)
    factory.assert_not_called()


@pytest.mark.parametrize("split", ["train", "validation"])
def test_glue_data_rejects_count_mismatch_before_subset(tmp_path: Path, split: str) -> None:
    """A valid file hash cannot conceal a wrong full-split count."""

    config = load_and_validate_config(GLUE_CONFIG)
    manifest = _write_prepared_glue_fixture(tmp_path)
    relative = "glue/dataset_info.json"
    path = tmp_path / relative
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["split_counts"]["sst2"][split] += 1
    path.write_text(json.dumps(metadata), encoding="utf-8")
    _rehash_glue_fixture(tmp_path, manifest, relative)
    config = replace(config, data=replace(config.data, root=str(tmp_path), prepared_manifest=str(manifest),
                                         num_workers=0, pin_memory=False))
    with pytest.raises(CATConfigurationError, match=f"sst2/{split}"):
        glue.build_glue_data(config)


def test_glue_data_rejects_self_consistent_malformed_row(tmp_path: Path) -> None:
    """A matching digest does not make malformed token data valid."""

    config = load_and_validate_config(GLUE_CONFIG)
    manifest = _write_prepared_glue_fixture(tmp_path)
    relative = "glue/sst2/train.jsonl"
    path = tmp_path / relative
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["input_ids"][0] = 30522
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    _rehash_glue_fixture(tmp_path, manifest, relative)
    config = replace(config, data=replace(config.data, root=str(tmp_path), prepared_manifest=str(manifest),
                                         num_workers=0, pin_memory=False))
    with pytest.raises(CATConfigurationError, match="input_ids"):
        glue.build_glue_data(config)


def test_glue_data_keeps_deterministic_subsets_and_short_batches(tmp_path: Path) -> None:
    """Verified full splits are reduced deterministically without dropping the last batch."""

    config = load_and_validate_config(GLUE_CONFIG)
    manifest = _write_prepared_glue_fixture(tmp_path)
    subset = replace(config.data.subset, train_examples=15, val_examples=15)
    config = replace(config, data=replace(config.data, root=str(tmp_path), prepared_manifest=str(manifest),
                                         batch_size=7, eval_batch_size=7, subset=subset,
                                         num_workers=0, pin_memory=False))
    train, validation = glue.build_glue_data(config)
    again, _ = glue.build_glue_data(config)
    assert [row["example_ids"] for row in train.dataset.rows] == [row["example_ids"] for row in again.dataset.rows]
    assert [len(batch["labels"]) for batch in train] == [7, 7, 1]
    assert [len(batch["labels"]) for batch in validation] == [7, 7, 1]


@pytest.mark.parametrize("protocol", ["full", "peft"])
def test_bert_prepared_assets_are_verified_once_before_model(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str) -> None:
    """Both builders verify the complete data once before model construction."""

    config_path = DENSE_GLUE_CONFIG if protocol == "full" else ALL_ACTIVE_GLUE_CONFIG
    config = load_and_validate_config(config_path)
    manifest = _write_prepared_glue_fixture(tmp_path)
    config = replace(config, data=replace(config.data, root=str(tmp_path), prepared_manifest=str(manifest),
                                         num_workers=0, pin_memory=False))
    verify = glue._verify_prepared_glue
    checked = Mock(wraps=verify)
    monkeypatch.setattr(glue, "_verify_prepared_glue", checked)
    monkeypatch.setattr(glue, "require_cuda_config", lambda *_args: None)
    monkeypatch.setattr(glue, "seed_process", lambda *_args: None)
    monkeypatch.setattr(glue.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(glue.torch.random, "fork_rng", lambda **_kwargs: nullcontext())
    factory = Mock(side_effect=RuntimeError("model boundary reached"))
    monkeypatch.setattr(glue, "BERTGlueModel" if protocol == "full" else "BERTGlueHoulsbyPEFT", factory)
    builder = glue.build_bert_glue_workload if protocol == "full" else glue.build_houlsby_peft_workload
    with pytest.raises(RuntimeError, match="model boundary reached"):
        builder(config)
    checked.assert_called_once()
    factory.assert_called_once()


def test_real_glue_data_smoke_uses_temp_prepared_manifest_without_download(tmp_path: Path) -> None:
    config = load_and_validate_config(GLUE_CONFIG)
    manifest = _write_prepared_glue_fixture(tmp_path)
    config = replace(
        config,
        data=replace(
            config.data,
            root=str(tmp_path),
            prepared_manifest=str(manifest),
            num_workers=0,
            pin_memory=False,
            batch_size=32,
            eval_batch_size=64,
            subset=replace(config.data.subset, train_examples=32, val_examples=64),
        ),
    )

    train_loader, validation_loader = glue.build_glue_data(config)
    train_batch = next(iter(train_loader))
    validation_batch = next(iter(validation_loader))

    assert len(train_loader.dataset) == 32
    assert len(validation_loader.dataset) == 64
    assert train_batch["input_ids"].shape == (len(train_loader.dataset), glue.BERT_SEQUENCE_LENGTH)
    assert validation_batch["input_ids"].shape == (len(validation_loader.dataset), glue.BERT_SEQUENCE_LENGTH)
    assert set(train_batch) == {"input_ids", "token_type_ids", "attention_mask", "labels", "example_ids"}
    assert train_loader.drop_last is False
    assert validation_loader.drop_last is False


def test_glue_manifest_requires_checkpoint_tokenizer_and_tensor_cache_hashes(tmp_path: Path) -> None:
    config = load_and_validate_config(GLUE_CONFIG)
    manifest = _write_prepared_glue_fixture(tmp_path)
    missing_cache = tmp_path / "glue/sst2/train.pt"
    missing_cache.unlink()
    config = replace(
        config,
        data=replace(
            config.data,
            root=str(tmp_path),
            prepared_manifest=str(manifest),
            pin_memory=False,
        ),
    )

    with pytest.raises(CATConfigurationError, match="Prepared GLUE file failed SHA-256 verification"):
        glue.build_glue_data(config)


@pytest.mark.cuda
def test_houlsby_adapter_rank16_blocks_do_not_advertise_native_capabilities() -> None:
    model = glue.BERTGlueHoulsbyPEFT(task="sst2")
    geometry = _canonical_glue_geometry(
        model,
        _config("bert_glue_houlsby_peft", "adapter_rank16_block"),
    )

    assert all(unit.native_capabilities == () for unit in geometry.units)


def test_houlsby_selected_gradient_writes_only_rank_block_workspace_values() -> None:
    source = inspect.getsource(glue._write_houlsby_selected_unit_gradients)
    assert "block * HOULSBY_ADAPTER_BLOCK" in source
    assert "_write_linear_rows" in source
    assert "_write_linear_columns" in source
    assert "adapters.{adapter}.down" in source
    assert "adapters.{adapter}.up" in source
    assert "param.grad" not in source


def test_glue_peft_route_is_reported_separately_from_full_bert() -> None:
    source = inspect.getsource(glue._build_workload)
    assert 'route_id = f"{config.use_case.protocol_id}__' in source
    assert 'peft=(isinstance(model, BERTGlueHoulsbyPEFT)' in source
    assert "name_prefix = config.use_case.name" in source


@pytest.mark.cuda
def test_glue_selected_exact_parameters_are_bounded_to_selected_units() -> None:
    model = glue.BERTGlueModel(task="sst2")
    geometry = _canonical_glue_geometry(
        model,
        _config("bert_glue_full", "transformer_natural_component"),
    )
    selection = SimpleNamespace(
        diagnostics=SimpleNamespace(
            selected_unit_ids=(geometry.units[0].unit_id,),
        )
    )

    names = glue._selected_exact_parameter_names(geometry.parameters, geometry.offsets,
                                                 geometry.component_ids, geometry.component_runs,
                                                 geometry.forced_runs, selection)

    assert "classifier.weight" in names
    assert "classifier.bias" in names
    assert "bert.encoder.layer.0.attention.self.query.weight" in names
    assert "bert.encoder.layer.11.intermediate.dense.weight" not in names
    assert len(names) < sum(1 for _, parameter in model.named_parameters() if parameter.requires_grad)


def test_glue_sparse_tensor_route_does_not_use_full_trainable_parameter_list() -> None:
    source = inspect.getsource(glue.bert_tensor_selected_backward_values)

    assert "_selected_exact_parameter_names" in source
    assert "for name, parameter in parameter_pairs" in source
    assert "name in parameter_names" in source
    assert "torch_dense_autograd_selected_pack" not in inspect.getsource(glue._build_workload)


def test_glue_disabled_control_uses_full_reference_gradient_norm(
        monkeypatch: pytest.MonkeyPatch, cpu_seed_boundary: Any) -> None:
    from tests.workloads.test_glue_dense_pinned_adamw import test_glue_dense_callbacks_match_adamw

    test_glue_dense_callbacks_match_adamw(monkeypatch, cpu_seed_boundary, "full")


def test_glue_native_adam_setup_passes_runtime_step_descriptors() -> None:
    source = inspect.getsource(glue._build_workload)

    assert "build_public_cat_step(" in source
    assert "dense_guard=" not in source


def test_glue_cat_update_has_one_owner() -> None:
    source = inspect.getsource(glue._build_workload)
    assert "GLUE CAT updates are owned by CATStep." in source
    assert "_apply_glue_cat_update" not in inspect.getsource(glue)


def test_glue_forward_flops_do_not_count_embedding_lookup_as_linear() -> None:
    tokens = glue.BERT_SEQUENCE_LENGTH
    activations = tokens * glue.BERT_WIDTH

    result = glue._bert_forward_flops(batch=1, peft=False)

    expected = (
        3 * glue.embedding_lookup_flops(tokens, glue.BERT_WIDTH)
        + 2 * activations
        + 2 * tokens
        + glue.layer_norm_forward_flops(tokens, glue.BERT_WIDTH, affine=True)
        + glue.elementwise_scale_flops(activations)
        + glue.BERT_LAYER_COUNT
        * (
            4 * glue.linear_forward_flops(tokens, glue.BERT_WIDTH, glue.BERT_WIDTH, bias=True)
            + glue.attention_flops(
                batch=1,
                query_length=glue.BERT_SEQUENCE_LENGTH,
                key_length=glue.BERT_SEQUENCE_LENGTH,
                heads=glue.BERT_HEAD_COUNT,
                head_width=glue.BERT_HEAD_WIDTH,
            )
            + glue.BERT_HEAD_COUNT * glue.BERT_SEQUENCE_LENGTH * glue.BERT_SEQUENCE_LENGTH
            + glue.elementwise_scale_flops(
                glue.BERT_HEAD_COUNT * glue.BERT_SEQUENCE_LENGTH * glue.BERT_SEQUENCE_LENGTH
            )
            + glue.elementwise_scale_flops(activations)
            + glue.residual_add_flops(activations)
            + glue.layer_norm_forward_flops(tokens, glue.BERT_WIDTH, affine=True)
            + glue.ffn_block_flops(
                batch=1,
                sequence_length=glue.BERT_SEQUENCE_LENGTH,
                hidden=glue.BERT_WIDTH,
                active_width=glue.BERT_FFN_WIDTH,
            )
            + glue.elementwise_scale_flops(activations)
            + glue.residual_add_flops(activations)
            + glue.layer_norm_forward_flops(tokens, glue.BERT_WIDTH, affine=True)
        )
        + glue.linear_forward_flops(1, glue.BERT_WIDTH, glue.BERT_WIDTH, bias=True)
        + 2 * glue.elementwise_scale_flops(glue.BERT_WIDTH)
        + glue.linear_forward_flops(1, glue.BERT_WIDTH, glue.BERT_CLASS_COUNT, bias=True)
    )
    embedding_proxy = glue.linear_forward_flops(
        tokens,
        glue.BERT_WIDTH,
        glue.BERT_VOCABULARY_SIZE,
        bias=False,
    )

    assert glue.embedding_lookup_flops(tokens, glue.BERT_WIDTH) == 0
    assert result == expected
    assert result < expected + embedding_proxy


def test_glue_forward_flops_count_small_explicit_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """Count additions, mask operations and dropout on a small concrete shape."""

    for name, value in (("BERT_WIDTH", 4), ("BERT_HEAD_COUNT", 2), ("BERT_HEAD_WIDTH", 2),
                        ("BERT_LAYER_COUNT", 1), ("BERT_SEQUENCE_LENGTH", 3), ("BERT_FFN_WIDTH", 8)):
        monkeypatch.setattr(glue, name, value)
    expected = (
        2 * 24 + 2 * 6 + glue.layer_norm_forward_flops(6, 4, affine=True) + 24
        + 4 * glue.linear_forward_flops(6, 4, 4, bias=True)
        + glue.attention_flops(batch=2, query_length=3, key_length=3, heads=2, head_width=2)
        + 36 + 36 + 24 + 24 + glue.layer_norm_forward_flops(6, 4, affine=True)
        + glue.ffn_block_flops(batch=2, sequence_length=3, hidden=4, active_width=8)
        + 24 + 24 + glue.layer_norm_forward_flops(6, 4, affine=True)
        + glue.linear_forward_flops(2, 4, 4, bias=True) + 8 + 8
        + glue.linear_forward_flops(2, 4, 2, bias=True)
    )
    assert glue._bert_forward_flops(batch=2, peft=False) == expected


def _query_facts(**changes: int | float) -> dict[str, int | float]:
    """Return a complete realised query receipt for host accounting tests."""

    return {"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
            "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
            "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0, **changes}


def test_glue_query_flops_forward_jacobi_fact(monkeypatch: pytest.MonkeyPatch) -> None:
    from cat.options import PSDOptions
    from cat.flops import lowrank_conditional_query_flops

    calls = []
    psd = PSDOptions(jitter_initial=0.1, jitter_multiplier=1.1, jitter_max=1.0)
    monkeypatch.setattr(glue, "lowrank_conditional_query_flops",
                        lambda **kw: calls.append(kw) or lowrank_conditional_query_flops(**kw))
    monkeypatch.setattr(glue, "lowrank_observation_projection_flops", lambda **kw: 0)
    monkeypatch.setattr(glue, "_glue_rank", lambda config: 2)
    monkeypatch.setattr(glue, "_glue_lre_observe_facts", lambda *args: {
        "retained_rank": 2, "projection_count": 1, "rank_truncation_step_count": 0,
        "diagonal_projection_counts": (0,)})
    config = SimpleNamespace(training=SimpleNamespace(update_rule="sgd"))
    runtime = SimpleNamespace(estimator=SimpleNamespace(options=SimpleNamespace(
        name="lowrank_diagonal", lowrank=SimpleNamespace(projection_ridge=0.0), psd=psd)))
    for work in (17, 33):
        glue._glue_estimator_sections(config, 10, 4, runtime, None, None,
            _query_facts(rescue_count=1, jitter_retry_count=1, rescue_arithmetic_flops=work,
                         psd_jitter_used_last=0.1))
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
            runtime._estimator.options.psd = None
        with pytest.raises(ValueError) if index >= 2 else nullcontext():
            glue._glue_estimator_sections(config, 10, 4, runtime, None, None, _query_facts(**facts))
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


def test_glue_query_flop_requests_forward_runtime_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """The GLUE provider forwards runtime estimator settings to query accounting."""

    calls: list[dict[str, object]] = []

    def query_spy(**kwargs: object) -> int:
        calls.append(kwargs)
        return 17

    observe_calls: list[dict[str, object]] = []

    def observe_spy(**kwargs: object) -> int:
        observe_calls.append(kwargs)
        return 19

    monkeypatch.setattr(glue, "lowrank_conditional_query_flops", query_spy)
    monkeypatch.setattr(glue, "lowrank_observation_projection_flops", observe_spy)
    monkeypatch.setattr(glue, "_glue_rank", lambda _config: 2)
    monkeypatch.setattr(glue, "_glue_lre_observe_facts", lambda *_args: {
        "retained_rank": 2, "signed_core_input_width": 5, "projection_count": 1,
        "rank_truncation_step_count": 0, "diagonal_projection_counts": (0,), "rescue_eigendecomposition_count": 0,
        "rescue_retry_count": 0,
    })
    runtime = SimpleNamespace(estimator=SimpleNamespace(
            options=SimpleNamespace(
                name="lowrank_diagonal",
                lowrank=SimpleNamespace(projection_ridge=0.0),
            ),
            runtime=SimpleNamespace(write_conditional_variance=True, write_conditional_trace=True,
                                    write_unconditional_variance=True, write_unconditional_trace=True,
                                    write_rb_gain=True),
        ),
    )
    glue._glue_estimator_sections(
        SimpleNamespace(training=SimpleNamespace(update_rule="conditional_adam")),
        10, 4, runtime, None, None, _query_facts()
    )
    assert calls[0]["request_mean"] is True
    assert calls[0]["request_conditional_variance"] is True
    assert calls[0]["request_conditional_trace"] is True
    assert calls[0]["request_unconditional_norm"] is True
    assert calls[0]["request_unconditional_trace"] is True
    assert calls[0]["request_gain"] is True
    assert calls[0]["projection_ridge"] is False
    assert observe_calls[0]["retained_rank"] == 2
    assert "signed_core_input_width" not in observe_calls[0]

    runtime._estimator.runtime.write_conditional_variance = False
    config = SimpleNamespace(training=SimpleNamespace(update_rule="conditional_adam"))
    glue._glue_estimator_sections(
        config, 10, 4, runtime, None, None, _query_facts(),
    )
    assert calls[1]["request_conditional_variance"] is True
    glue._glue_estimator_sections(
        config, 4, 4, runtime, None, None, _query_facts(),
    )
    assert calls[2]["request_conditional_variance"] is False


def test_glue_dormant_semantics_use_public_runtime_estimator_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(glue, "_glue_active_coordinates", lambda *_args: 4)
    monkeypatch.setattr(glue, "_glue_lre_observe_facts", lambda *_args: {
        "retained_rank": 2,
        "projection_count": 1,
        "rank_truncation_step_count": 0,
        "diagonal_projection_counts": (0,),
    })
    monkeypatch.setattr(glue, "_glue_rank", lambda _config: 2)
    runtime = SimpleNamespace(
        estimator=SimpleNamespace(options=SimpleNamespace(name="lowrank_diagonal")),
    )
    config = SimpleNamespace(
        cat=SimpleNamespace(),
        training=SimpleNamespace(update_rule="sgd", weight_decay=0.0, grad_clip_norm=0.0, max_steps=1),
        optimizer=SimpleNamespace(weight_decay_scope="none", grad_clip_scope="none",
                                  lr_schedule=SimpleNamespace(kind="constant")),
    )
    selection = SimpleNamespace(
        diagnostics=SimpleNamespace(active_count_device=4, dormant_count_device=6),
    )

    result = glue._glue_flop_provider(
        config=config,
        coordinate_count=10,
        trainable_count=10,
        component_ids=(),
        peft=False,
        step=0,
        examples=1,
        runtime=runtime,
        selection=selection,
        estimate=SimpleNamespace(lre_query_facts=_query_facts()),
    )
    expected = glue.optimiser_section_flops(
        active_coordinates=4,
        dormant_coordinates=6,
        dormant_semantics="estimated",
        update_rule="sgd",
        adam_group_count=0,
    )
    assert result.operation_flops["glue_apply_update"] == expected["apply_update"]


def test_glue_selected_gradient_uses_selected_unit_formula() -> None:
    selection = SimpleNamespace(
        diagnostics=SimpleNamespace(
            selected_unit_ids=("layer:0:ffn_block:0",),
        ),
    )
    runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda _step: False))
    geometry = SimpleNamespace(
        total_coordinates=1_000_000,
        trainable_indices=range(1_000_000),
        units=(SimpleNamespace(unit_id="layer:0:ffn_block:0"),),
    )

    result = glue._glue_selected_gradient_flops(
        tuple(unit.unit_id for unit in geometry.units),
        selection,
        runtime,
        step=2,
        batch=3,
        peft=False,
    )
    proxy = 2 * glue.BERT_SEQUENCE_LENGTH * 3 * 1_000_000
    expected = (
        glue.selected_linear_row_gradient_flops(
            batch=3 * glue.BERT_SEQUENCE_LENGTH,
            input_width=glue.BERT_WIDTH,
            active_rows=64,
            bias=True,
        )
        + glue.selected_linear_row_gradient_flops(
            batch=3 * glue.BERT_SEQUENCE_LENGTH,
            input_width=64,
            active_rows=glue.BERT_WIDTH,
            bias=False,
        )
        + glue.elementwise_scale_flops(3 * glue.BERT_SEQUENCE_LENGTH * 64)
        + glue.matrix_multiply_flops(3 * glue.BERT_SEQUENCE_LENGTH, glue.BERT_WIDTH, 64)
        + glue.gelu_backward_flops(3 * glue.BERT_SEQUENCE_LENGTH * 64)
        + glue.matrix_multiply_flops(3 * glue.BERT_SEQUENCE_LENGTH, 64, glue.BERT_WIDTH)
    )

    assert result == expected
    assert result != proxy


@pytest.mark.cuda
def test_dense_baseline_row_builds_workload_and_stages_dropout_count(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    built = _cpu_workload_from_real_row_config(DENSE_GLUE_CONFIG, monkeypatch, tmp_path=tmp_path)
    batch_size = 3

    built.workload.data_to_device(_batch(batch_size), step=0)

    assert built.config.cat is None
    assert built.config.control.kind == "baseline_torch"
    dropout = built.workload.model.classifier_dropout
    built.workload.forward(None, built.workload.data_to_device(_batch(batch_size), step=0), step=0)
    assert int(dropout.element_count_device.item()) == batch_size * glue.BERT_WIDTH


@pytest.mark.cuda
def test_all_active_cat_row_builds_workload_and_stages_dropout_payload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    built = _cpu_workload_from_real_row_config(ALL_ACTIVE_GLUE_CONFIG, monkeypatch, tmp_path=tmp_path)
    batch_size = 4

    built.workload.data_to_device(_batch(batch_size), step=0)

    assert built.config.cat.active_ratio == 1.0
    dropout = built.workload.model.classifier_dropout
    built.workload.forward(None, built.workload.data_to_device(_batch(batch_size), step=0), step=0)
    assert int(dropout.element_count_device.item()) == batch_size * glue.BERT_WIDTH


@pytest.mark.cuda
def test_sparse_cat_row_builds_workload_and_stages_dropout_payload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    built = _cpu_workload_from_real_row_config(SPARSE_GLUE_CONFIG, monkeypatch, tmp_path=tmp_path)
    batch_size = 5

    built.workload.data_to_device(_batch(batch_size), step=0)

    assert built.config.cat.active_ratio == pytest.approx(0.1)
    dropout = built.workload.model.classifier_dropout
    built.workload.forward(None, built.workload.data_to_device(_batch(batch_size), step=0), step=0)
    assert int(dropout.element_count_device.item()) == batch_size * glue.BERT_WIDTH


def test_glue_build_fails_when_native_dropout_preflight_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sentinel = RuntimeError("sentinel native preflight failure")

    def fail_preflight(required_ops: Any) -> None:
        assert set(required_ops) == {"seeded_dropout_out", "seeded_dropout_backward_out"}
        raise sentinel

    with pytest.raises(RuntimeError, match="sentinel native preflight failure"):
        _cpu_workload_from_real_row_config(
            ALL_ACTIVE_GLUE_CONFIG,
            monkeypatch,
            tmp_path=tmp_path,
            require_registered_ops=fail_preflight,
        )


def test_glue_build_uses_setup_owned_dropout_buffers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    built = _cpu_workload_from_real_row_config(
        DENSE_GLUE_CONFIG,
        monkeypatch,
        tmp_path=tmp_path,
    )
    dropouts = tuple(
        module
        for module in built.workload.model.modules()
        if isinstance(module, glue.StepSeededDropout)
    )
    assert dropouts
    assert all(hasattr(module, "element_count_device") for module in dropouts)
    assert all(hasattr(module, "fatal_status_device") for module in dropouts)
    assert not hasattr(built.workload, "dropout_modules")


def test_glue_model_exposes_classifier_dropout_without_shared_module_registry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    del monkeypatch, tmp_path
    model = glue.BERTGlueModel(task="sst2")
    assert isinstance(model.classifier_dropout, glue.StepSeededDropout)


def test_cat_data_to_device_transfers_only_declared_batch_fields(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    built = _cpu_workload_from_real_row_config(SPARSE_GLUE_CONFIG, monkeypatch, tmp_path=tmp_path)
    transferred = built.workload.data_to_device(_batch(2), step=0)
    assert set(transferred) == {"input_ids", "token_type_ids", "attention_mask", "labels"}
    assert all(value.device.type == "cpu" for value in transferred.values())

@pytest.mark.cuda
def test_glue_tensor_exact_source_packs_active_and_poisons_dormant(repository_root: Path) -> None:
    """Prove the full BERT tensor route cannot expose dormant exact values."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = load_and_validate_config(repository_root / GLUE_CONFIG)
    assert config.data is not None
    manifest = json.loads(Path(config.data.prepared_manifest).read_text(encoding="utf-8"))
    if not any(item.get("name") == "glue" for item in manifest.get("datasets", ())):
        pytest.skip("prepared GLUE files absent under data")
    config = replace(
        config,
        cat=replace(config.cat, warmup_steps=2),
        training=replace(config.training, max_steps=3),
    )
    model = glue.BERTGlueModel(task="sst2").cuda()
    model.train()
    workload = glue._build_workload(config, lambda: model)
    runtime = workload.cat_step
    batch = {
        "input_ids": torch.tensor(
            [[101, 102, *([0] * (glue.BERT_SEQUENCE_LENGTH - 2))]],
            dtype=torch.int64,
            device="cuda",
        ),
        "token_type_ids": torch.zeros((1, glue.BERT_SEQUENCE_LENGTH), dtype=torch.int64, device="cuda"),
        "attention_mask": torch.tensor(
            [[1, 1, *([0] * (glue.BERT_SEQUENCE_LENGTH - 2))]],
            dtype=torch.int64,
            device="cuda",
        ),
        "labels": torch.tensor([1], dtype=torch.int64, device="cuda"),
    }

    for step in range(3):
        runtime.step(batch, global_step=step)
    selection = runtime._submitted_state()[0]
    source = runtime._geometry.exact_values

    _assert_source_packs_active_and_poisons_dormant(runtime, selection, source)
def test_host_lre_realised_glue_observation_and_missing_query(monkeypatch: pytest.MonkeyPatch) -> None:
    """GLUE retains factual observation projections and rejects missing query facts."""
    from cat.flops import LowRankFlopFactError
    monkeypatch.setattr(glue, "_glue_rank", lambda config: 2)
    config = SimpleNamespace(training=SimpleNamespace(update_rule="sgd"))
    runtime = SimpleNamespace(estimator=SimpleNamespace(options=SimpleNamespace(name="lowrank_diagonal")))
    observe = {"retained_rank": 0, "projection_count": 1, "rank_truncation_step_count": 0,
               "diagonal_projection_counts": (0,)}
    query = {"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
             "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
             "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0}
    zero = glue._glue_estimator_sections(config, 10, 4, runtime, observe, None, query)
    changed = {**observe, "diagonal_projection_counts": (3,)}
    assert glue._glue_estimator_sections(config, 10, 4, runtime, changed, None, query)[1] - zero[1] == 6
    with pytest.raises(LowRankFlopFactError):
        glue._glue_estimator_sections(config, 10, 4, runtime, observe, None, {})
    assert glue._glue_estimator_sections(
        config, 10, 4, runtime, observe, None, {}, component="observe"
    )[1] == zero[1]
    assert glue._glue_estimator_sections(
        config, 10, 4, runtime, {}, None, query, component="query"
    )[0] == zero[0]
    with pytest.raises(LowRankFlopFactError):
        glue._glue_estimator_sections(config, 10, 4, runtime, observe, None, {**query, "jitter_retry_count": "bad"})
    from cat.common import CATConfigurationError
    original_runtime = runtime
    runtime = SimpleNamespace(estimator=SimpleNamespace(options=SimpleNamespace()))
    with pytest.raises(CATConfigurationError):
        glue._glue_estimator_sections(config, 10, 4, runtime, observe, None, query)
    runtime = original_runtime
    def broken(**kwargs: object) -> int:
        raise RuntimeError("device evidence unavailable")
    monkeypatch.setattr(glue, "lowrank_conditional_query_flops", broken)
    with pytest.raises(RuntimeError, match="device evidence unavailable"):
        glue._glue_estimator_sections(config, 10, 4, runtime, observe, None, query)



def test_host_lre_realised_glue_invalid_observation_is_factual() -> None:
    from cat.flops import LowRankFlopFactError

    payload = SimpleNamespace(lre_observe_facts={"projection_count": "bad"}, projection_count="bad")
    with pytest.raises(LowRankFlopFactError):
        glue._glue_lre_observe_facts(payload, None)
