"""MovieLens-100K DLRM-Lite and embedding-byte workload bodies."""

from __future__ import annotations

import heapq
import hashlib
import json
import math
import random
import struct
from itertools import islice
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from pathlib import Path
from typing import Any

from cat.common import CATConfigurationError, derive_seed
from cat.kernels.build import ensure_lowrank_extension_loaded
from cat.kernels import require_registered_ops
from cat.selectors.base import resolve_coordinate_budget
from experiments.metrics.embedding_bytes import EmbeddingByteCounter, duration_raw_classification
from experiments.outputs import read_snapshot_index

from . import (
    _empty_update_result,
    _StepResult,
    StepSeededDropout,
    Workload,
    checkpoint_metric_rows_from_snapshot_evidence,
    lowrank_memory_metadata_record,
    nn,
    scientific_snapshot_writer,
    torch,
)
from ._reference import (
    build_public_cat_step,
    build_dense_optimiser,
    _model_pinned_provenance,
    _CATUnit,
    _ParameterEntry,
    _Geometry,
    _model_applier_provenance,
    explicit_parameter_group_membership,
    resolve_ordinary_event_capacity,
)


MOVIELENS_DATASET_NAME = "MovieLens100K"
MOVIELENS_USE_CASE_NAME = "movielens_dlrm"
MOVIELENS_DATASET_REPOSITORY = "includeno/movielens-100k"
MOVIELENS_DATASET_REVISION = "4f9df57"
MOVIELENS_PROTOCOL_ID = "movielens_dlrm"
MOVIELENS_USER_COUNT = 943
MOVIELENS_ITEM_COUNT = 1682
MOVIELENS_EMBEDDING_DIM = 64
MOVIELENS_EMBEDDING_COORDINATES = (MOVIELENS_USER_COUNT + MOVIELENS_ITEM_COUNT) * MOVIELENS_EMBEDDING_DIM
MOVIELENS_MLP_COORDINATES = 24_833
MOVIELENS_TOTAL_COORDINATES = MOVIELENS_EMBEDDING_COORDINATES + MOVIELENS_MLP_COORDINATES


def logical_embedding_byte_formulas(
    *,
    batch_size: int,
    selected_tile_count: int,
    unique_user_count: int,
    unique_item_count: int,
) -> dict[str, int]:
    """Return the MovieLens paper's logical byte formulas for one step."""

    values = {
        "batch_size": batch_size,
        "selected_tile_count": selected_tile_count,
        "unique_user_count": unique_user_count,
        "unique_item_count": unique_item_count,
    }
    if any(type(value) is not int or value < 0 for value in values.values()):
        raise CATConfigurationError("MovieLens logical byte inputs must be non-negative integers.")
    if selected_tile_count > MOVIELENS_EMBEDDING_DIM:
        raise CATConfigurationError("MovieLens selected tile count exceeds the embedding dimension.")
    k = selected_tile_count
    u = unique_user_count
    i = unique_item_count
    return {
        "logical_embedding_forward_read_bytes": 4 * 2 * batch_size * MOVIELENS_EMBEDDING_DIM,
        "logical_selected_embedding_gradient_materialisation_bytes": 4 * 2625 * k,
        "logical_selected_embedding_touched_contribution_bytes": 4 * k * (u + i),
        "workbook_selected_embedding_read_write_bytes": 2 * 4 * k * (u + i),
        "logical_forced_mlp_gradient_bytes": 4 * MOVIELENS_MLP_COORDINATES,
        "logical_dormant_estimate_value_bytes": 4 * (MOVIELENS_EMBEDDING_COORDINATES - 2625 * k),
        "logical_embedding_update_value_bytes": 4 * MOVIELENS_EMBEDDING_COORDINATES,
    }
MOVIELENS_TRAIN_SOURCE_ROWS = 80_000
MOVIELENS_VALIDATION_SOURCE_ROWS = 20_000
MOVIELENS_TRAIN_POSITIVES = 44_140
MOVIELENS_VALIDATION_POSITIVES = 11_235
MOVIELENS_REQUIRED_FILES = (
    "ml-100k/u1.base",
    "ml-100k/u1.test",
    "ml-100k/u.user",
    "ml-100k/u.item",
    "ml-100k/u.genre",
    "ml-100k/u.occupation",
    "movielens100k/provenance.json",
)


def lowrank_memory_metadata(config: Any) -> Any:
    """Return the lowrank memory metadata result for the supplied inputs."""
    if config.use_case.protocol_id != MOVIELENS_PROTOCOL_ID:
        raise CATConfigurationError("LowRank memory preflight requires workload memory metadata")
    return lowrank_memory_metadata_record(
        config,
        parameter_count=MOVIELENS_TOTAL_COORDINATES,
        metadata_source="experiments.workloads.movielens.lowrank_memory_metadata",
    )


@dataclass(frozen=True)
class MovieLensExample:
    """Represent MovieLensExample state and behaviour."""
    user_id: int
    item_id: int
    target: float


@dataclass(frozen=True)
class MovieLensDataProvenance:
    """Represent MovieLensDataProvenance state and behaviour."""
    dataset_repository: str
    dataset_revision: str
    prepared_manifest_sha256: str
    u1_base_sha256: str
    u1_test_sha256: str
    train_source_sha256: str
    validation_source_sha256: str
    train_positive_pair_sha256: str
    validation_positive_pair_sha256: str
    train_negative_pair_sha256: str
    validation_negative_pair_sha256: str
    train_source_rows: int
    validation_source_rows: int
    train_positive_count: int
    validation_positive_count: int
    data_protocol_id: str = "movielens100k_u1_implicit"


class DLRMLiteRecommenderModel(nn.Module):
    """Fixed MovieLens DLRM-Lite graph with two 64-wide embeddings."""

    embedding_tile_owner_paths = ("user_embedding", "item_embedding")

    def __init__(self, *, root_seed: int) -> None:
        """Initialise the DLRMLiteRecommenderModel from the supplied arguments."""
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(_derive_seed(root_seed, "model_initialisation"))
            self.user_embedding = nn.Embedding(MOVIELENS_USER_COUNT, MOVIELENS_EMBEDDING_DIM)
            self.item_embedding = nn.Embedding(MOVIELENS_ITEM_COUNT, MOVIELENS_EMBEDDING_DIM)
            self.fc1 = nn.Linear(128, 128, bias=True)
            self.fc2 = nn.Linear(128, 64, bias=True)
            self.fc3 = nn.Linear(64, 1, bias=True)
        self.relu = nn.ReLU()
        self.dropout1 = StepSeededDropout(0.1, root_seed, 0, (256, 128))
        self.dropout2 = StepSeededDropout(0.1, root_seed, 1, (256, 64))

    def forward(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
        *,
        global_step: int | None = None,
    ) -> torch.Tensor:
        """Return one binary logit per user/item row."""

        if user_ids.device.type != "cuda" or item_ids.device.type != "cuda":
            raise CATConfigurationError("MovieLens DLRM-Lite forward requires CUDA tensors.")
        if self.training and global_step is None:
            raise CATConfigurationError("MovieLens DLRM-Lite training forward requires global_step.")
        if user_ids.dtype != torch.int64 or item_ids.dtype != torch.int64:
            raise CATConfigurationError("MovieLens DLRM-Lite ids must be int64 tensors.")
        if user_ids.ndim != 1 or item_ids.ndim != 1 or user_ids.shape != item_ids.shape:
            raise CATConfigurationError("MovieLens IDs must be equal-length vectors.")

        user = self.user_embedding(user_ids)
        item = self.item_embedding(item_ids)
        hidden = torch.cat((user, item), dim=1)
        hidden = self.relu(self.fc1(hidden))
        hidden = self.dropout1(hidden, global_step=global_step)
        hidden = self.relu(self.fc2(hidden))
        hidden = self.dropout2(hidden, global_step=global_step)
        return self.fc3(hidden).squeeze(1).contiguous()


class _MovieLensPairDataset:
    """Represent MovieLensPairDataset state and behaviour."""
    def __init__(self, examples: Sequence[MovieLensExample], provenance: MovieLensDataProvenance) -> None:
        """Initialise the _MovieLensPairDataset from the supplied arguments."""
        self.examples = tuple(examples)
        self.provenance = provenance

    def __len__(self) -> int:
        """Implement the len   operation for the supplied inputs."""
        return len(self.examples)

    def __getitem__(self, index: int) -> MovieLensExample:
        """Implement the getitem   operation for the supplied inputs."""
        return self.examples[index]


class _MovieLensEpochLoader:
    """Yield one per-epoch permutation seeded from the declared dataloader domain."""

    def __init__(
        self,
        dataset: _MovieLensPairDataset,
        *,
        batch_size: int,
        shuffle_by_epoch: bool,
        root_seed: int,
        pin_memory: bool,
    ) -> None:
        """Initialise the _MovieLensEpochLoader from the supplied arguments."""
        if batch_size <= 0:
            raise CATConfigurationError("MovieLens batch size must be positive.")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle_by_epoch = bool(shuffle_by_epoch)
        self.root_seed = int(root_seed)
        self.pin_memory = pin_memory
        self._epoch = 0

    def __len__(self) -> int:
        """Implement the len   operation for the supplied inputs."""
        return math.ceil(len(self.dataset) / self.batch_size)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Implement the iter   operation for the supplied inputs."""
        indices = list(range(len(self.dataset)))
        if self.shuffle_by_epoch:
            random.Random(_derive_seed(self.root_seed, "dataloader_order", self._epoch)).shuffle(indices)
            self._epoch += 1
        for offset in range(0, len(indices), self.batch_size):
            rows = [self.dataset[index] for index in indices[offset : offset + self.batch_size]]
            yield (
                torch.tensor([row.user_id for row in rows], dtype=torch.int64, pin_memory=self.pin_memory),
                torch.tensor([row.item_id for row in rows], dtype=torch.int64, pin_memory=self.pin_memory),
                torch.tensor([row.target for row in rows], dtype=torch.float32, pin_memory=self.pin_memory),
            )


def _host_batch_counts(batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> tuple[int, int, int]:
    """Count distinct IDs before the batch is transferred to the device."""

    users, items, targets = batch
    if any(tensor.device.type != "cpu" for tensor in batch):
        raise CATConfigurationError("MovieLens batch metadata requires host tensors.")
    if users.dtype != torch.int64 or items.dtype != torch.int64:
        raise CATConfigurationError("MovieLens IDs must have int64 dtype.")
    if any(tensor.ndim != 1 for tensor in batch):
        raise CATConfigurationError("MovieLens batch tensors must be vectors.")
    if users.numel() != items.numel() or users.numel() != targets.numel():
        raise CATConfigurationError("MovieLens batch tensors must have equal lengths.")
    user_values = users.tolist()
    item_values = items.tolist()
    if any(value < 0 or value >= MOVIELENS_USER_COUNT for value in user_values):
        raise CATConfigurationError("MovieLens user id is outside zero-based [0, 943).")
    if any(value < 0 or value >= MOVIELENS_ITEM_COUNT for value in item_values):
        raise CATConfigurationError("MovieLens item id is outside zero-based [0, 1682).")
    return int(users.numel()), len(set(user_values)), len(set(item_values))


def build_movielens_data(config: Any, *, root_seed: int) -> tuple[Any, Any]:
    """Build the fixed u1 implicit-feedback split and deterministic loaders."""

    _require_movielens_config(config)
    manifest = Path(config.data.prepared_manifest)
    root = Path(config.data.root)
    _verify_manifest(root, manifest)
    manifest_bytes = manifest.read_bytes()
    train_records, train_bytes = _read_source_rows(root / "ml-100k/u1.base", expected_rows=80_000)
    validation_records, validation_bytes = _read_source_rows(
        root / "ml-100k/u1.test",
        expected_rows=20_000,
    )
    _validate_source_partitions(train_records, validation_records)

    train_positive_pairs = _positive_pairs(train_records)
    validation_positive_pairs = _positive_pairs(validation_records)
    if len(train_positive_pairs) != MOVIELENS_TRAIN_POSITIVES:
        raise CATConfigurationError(
            f"MovieLens train retained positive count must be {MOVIELENS_TRAIN_POSITIVES}, "
            f"got {len(train_positive_pairs)}."
        )
    if len(validation_positive_pairs) != MOVIELENS_VALIDATION_POSITIVES:
        raise CATConfigurationError(
            "MovieLens validation retained positive count must be "
            f"{MOVIELENS_VALIDATION_POSITIVES}, got {len(validation_positive_pairs)}."
        )

    observed_pairs = {(record[0], record[1]) for record in (*train_records, *validation_records)}
    negative_pairs = _negative_pairs(
        observed_pairs,
        root_seed=root_seed,
        count=MOVIELENS_TRAIN_POSITIVES + MOVIELENS_VALIDATION_POSITIVES,
    )
    train_negative_pairs = negative_pairs[:MOVIELENS_TRAIN_POSITIVES]
    validation_negative_pairs = negative_pairs[MOVIELENS_TRAIN_POSITIVES:]
    _validate_negative_pairs(
        observed_pairs,
        train_negative_pairs,
        validation_negative_pairs,
    )

    provenance = MovieLensDataProvenance(
        data_protocol_id="movielens100k_u1_implicit",
        dataset_repository=MOVIELENS_DATASET_REPOSITORY,
        dataset_revision=MOVIELENS_DATASET_REVISION,
        prepared_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        u1_base_sha256=hashlib.sha256(train_bytes).hexdigest(),
        u1_test_sha256=hashlib.sha256(validation_bytes).hexdigest(),
        train_source_sha256=hashlib.sha256(train_bytes).hexdigest(),
        validation_source_sha256=hashlib.sha256(validation_bytes).hexdigest(),
        train_positive_pair_sha256=_pair_list_sha256(train_positive_pairs),
        validation_positive_pair_sha256=_pair_list_sha256(validation_positive_pairs),
        train_negative_pair_sha256=_pair_list_sha256(train_negative_pairs),
        validation_negative_pair_sha256=_pair_list_sha256(validation_negative_pairs),
        train_source_rows=len(train_records),
        validation_source_rows=len(validation_records),
        train_positive_count=len(train_positive_pairs),
        validation_positive_count=len(validation_positive_pairs),
    )
    train_examples = (
        *(MovieLensExample(user, item, 1.0) for user, item in train_positive_pairs),
        *(MovieLensExample(user, item, 0.0) for user, item in train_negative_pairs),
    )
    validation_examples = (
        *(MovieLensExample(user, item, 1.0) for user, item in validation_positive_pairs),
        *(MovieLensExample(user, item, 0.0) for user, item in validation_negative_pairs),
    )
    train = _MovieLensPairDataset(train_examples, provenance)
    validation = _MovieLensPairDataset(validation_examples, provenance)
    return (
        _MovieLensEpochLoader(
            train,
            batch_size=config.data.batch_size,
            shuffle_by_epoch=True,
            root_seed=root_seed,
            pin_memory=config.data.pin_memory,
        ),
        _MovieLensEpochLoader(
            validation,
        batch_size=config.data.eval_batch_size,
            shuffle_by_epoch=False,
            root_seed=root_seed,
            pin_memory=config.data.pin_memory,
        ),
    )


def _build_movielens_geometry(model: DLRMLiteRecommenderModel, config: Any) -> Any:
    """Emit exactly 64 paired user/item embedding-dimension tiles."""

    _require_movielens_config(config)
    if not isinstance(model, DLRMLiteRecommenderModel):
        raise CATConfigurationError("MovieLens parameter map requires DLRMLiteRecommenderModel.")
    entries = _parameter_entries(model)
    forced_indices = tuple(range(MOVIELENS_EMBEDDING_COORDINATES, MOVIELENS_TOTAL_COORDINATES))
    candidate_indices = tuple(range(MOVIELENS_EMBEDDING_COORDINATES))
    units = tuple(_embedding_dimension_tile(tile) for tile in range(MOVIELENS_EMBEDDING_DIM))
    _validate_tile_partition(units)
    _digest_payload = {
        "protocol_id": config.use_case.protocol_id,
        "model": "DLRMLiteRecommenderModel",
        "units": [
            {
                "unit_id": unit.unit_id,
                "family": unit.family,
                "flat_indices": unit.flat_indices,
                "coordinate_cost": unit.coordinate_cost,
            }
            for unit in units
        ],
        "forced_indices": forced_indices,
    }
    return _Geometry(
        entries=entries,
        units=units,
        total_coordinates=MOVIELENS_TOTAL_COORDINATES,
        trainable_indices=tuple(range(MOVIELENS_TOTAL_COORDINATES)),
        forced_indices=forced_indices,
        candidate_indices=candidate_indices,
        metadata={
        "protocol_id": config.use_case.protocol_id,
        "use_case": config.use_case.name,
            "model": "DLRMLiteRecommenderModel",
            "surface": "embedding_dimension_tile",
            "unit_count": len(units),
            "embedding_coordinate_count": MOVIELENS_EMBEDDING_COORDINATES,
            "forced_coordinate_count": len(forced_indices),
            "coordinate_order": "named_parameters row-major",
        },
    )


def dlrm_lite_selected_backward_values(*args: Any, **kwargs: Any) -> None:
    """Write selected MovieLens exact values into the caller-owned output."""

    if len(args) != 5 or set(kwargs) != {"exact_out", "active_indices", "active_count", "fatal_status"}:
        raise TypeError(
            "dlrm_lite_selected_backward_values expects "
            "(model, user_ids, item_ids, targets, selected_tiles, "
            "exact_out=, active_indices=, active_count=, fatal_status=)"
        )
    model, user_ids, item_ids, targets, selected_tiles = args
    if not isinstance(model, DLRMLiteRecommenderModel):
        raise CATConfigurationError("Selected MovieLens acquisition requires DLRMLiteRecommenderModel.")
    selected_tile_tuple = tuple(int(tile) for tile in selected_tiles)
    if any(tile < 0 or tile >= MOVIELENS_EMBEDDING_DIM for tile in selected_tile_tuple):
        raise CATConfigurationError("Selected MovieLens embedding tile is outside [0, 64).")
    if any(
        left == right
        for offset, left in enumerate(selected_tile_tuple)
        for right in selected_tile_tuple[offset + 1 :]
    ):
        raise CATConfigurationError("Selected MovieLens embedding tiles must be unique.")

    model.zero_grad(set_to_none=True)
    state: dict[str, Any] = {}
    logits = _dlrm_lite_forward_with_sources(
        model,
        user_ids,
        item_ids,
        global_step=None,
        state=state,
    )
    loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    state["targets"] = targets.detach()
    geometry = _build_movielens_geometry(model, _minimal_config())
    return _dlrm_lite_selected_exact_from_loss(
        model,
        geometry,
        loss,
        selected_tile_tuple,
        state=state,
        exact_out=kwargs["exact_out"],
        active_indices=kwargs["active_indices"],
        active_count=kwargs["active_count"],
        fatal_status=kwargs["fatal_status"],
    )


def _dlrm_lite_forward_with_sources(
    model: DLRMLiteRecommenderModel,
    user_ids: torch.Tensor,
    item_ids: torch.Tensor,
    *,
    global_step: int | None,
    state: dict[str, Any],
) -> torch.Tensor:
    """Run DLRM-Lite and retain only tensors needed for selected exact values.

    Inputs:
        model: DLRMLiteRecommenderModel on CUDA.
        user_ids: int64 CUDA tensor of zero-based user IDs.
        item_ids: int64 CUDA tensor of zero-based item IDs.
        global_step: dropout seed step during training, otherwise None.
        state: mutable dict populated with embedding outputs and IDs.
    Outputs:
        One CUDA FP32 logit per example.
    Assumptions:
        This mirrors DLRMLiteRecommenderModel.forward without writing dense
        parameter gradients.
    """

    if not isinstance(model, DLRMLiteRecommenderModel):
        raise CATConfigurationError("MovieLens selected forward requires DLRMLiteRecommenderModel.")
    user = model.user_embedding(user_ids)
    item = model.item_embedding(item_ids)
    embedding_input = torch.cat((user, item), dim=1)
    fc1_pre = model.fc1(embedding_input)
    fc1_relu = model.relu(fc1_pre)
    fc1_out = model.dropout1(fc1_relu, global_step=global_step)
    fc2_pre = model.fc2(fc1_out)
    fc2_relu = model.relu(fc2_pre)
    fc2_out = model.dropout2(fc2_relu, global_step=global_step)
    logits = model.fc3(fc2_out).squeeze(1).contiguous()
    state.clear()
    state.update(
        {
            "user_ids": user_ids.detach(),
            "item_ids": item_ids.detach(),
            "user_embedding": user,
            "item_embedding": item,
            "embedding_input": embedding_input.detach(),
            "fc1_pre": fc1_pre.detach(),
            "fc1_out": fc1_out.detach(),
            "fc2_pre": fc2_pre.detach(),
            "fc2_out": fc2_out.detach(),
            "logits": logits,
            "global_step": global_step,
        }
    )
    return logits


def _dlrm_lite_selected_exact_from_loss(
    model: DLRMLiteRecommenderModel,
    geometry: _Geometry,
    loss_value: torch.Tensor,
    selected_tiles: Sequence[int] | torch.Tensor,
    *,
    state: Mapping[str, Any],
    exact_out: torch.Tensor,
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
    fatal_status: torch.Tensor,
) -> None:
    """Return one capacity-d source with selected tiles and forced MLP values.

    Inputs:
        model: DLRMLiteRecommenderModel that produced loss_value.
        geometry: MovieLens parameter map.
        loss_value: scalar loss from the stored forward graph.
        selected_tiles: unique embedding dimension tiles in [0, 64).
        state: source tensors from _dlrm_lite_forward_with_sources.
    Outputs:
        None. The caller-owned exact_out receives values at active selector positions.
    Assumptions:
        Dormant embedding coordinates are poisoned with non-finite values.
    """

    if loss_value.device.type != "cuda":
        raise CATConfigurationError("MovieLens selected acquisition requires a CUDA loss.")
    if isinstance(selected_tiles, torch.Tensor):
        if selected_tiles.device.type != "cuda" or selected_tiles.dtype != torch.int64:
            raise CATConfigurationError("MovieLens selected tile tensor must be CUDA int64.")
        tiles = selected_tiles.reshape(-1).contiguous()
    else:
        selected_tile_tuple = tuple(int(tile) for tile in selected_tiles)
        if any(tile < 0 or tile >= MOVIELENS_EMBEDDING_DIM for tile in selected_tile_tuple):
            raise CATConfigurationError("Selected MovieLens embedding tile is outside [0, 64).")
        if any(
            left == right
            for offset, left in enumerate(selected_tile_tuple)
            for right in selected_tile_tuple[offset + 1 :]
        ):
            raise CATConfigurationError("Selected MovieLens embedding tiles must be unique.")
        tiles = torch.tensor(selected_tile_tuple, dtype=torch.int64, device=loss_value.device)

    embedding_input = state.get("embedding_input")
    fc1_pre = state.get("fc1_pre")
    fc1_out = state.get("fc1_out")
    fc2_pre = state.get("fc2_pre")
    fc2_out = state.get("fc2_out")
    logits = state.get("logits")
    targets = state.get("targets")
    user_ids = state.get("user_ids")
    item_ids = state.get("item_ids")
    required_tensors = {
        "embedding_input": embedding_input,
        "fc1_pre": fc1_pre,
        "fc1_out": fc1_out,
        "fc2_pre": fc2_pre,
        "fc2_out": fc2_out,
        "logits": logits,
        "targets": targets,
    }
    missing = tuple(name for name, value in required_tensors.items() if not isinstance(value, torch.Tensor))
    if missing:
        raise CATConfigurationError(f"MovieLens selected acquisition requires stored tensors: {missing!r}.")
    if not isinstance(user_ids, torch.Tensor) or not isinstance(item_ids, torch.Tensor):
        raise CATConfigurationError("MovieLens selected acquisition requires stored embedding IDs.")

    del loss_value
    if exact_out.ndim != 1 or exact_out.dtype != torch.float32 or not exact_out.is_contiguous():
        raise CATConfigurationError("MovieLens exact_out must be contiguous one-dimensional FP32.")
    if exact_out.device.type != "cuda":
        raise CATConfigurationError("MovieLens exact_out must be CUDA.")
    if active_indices.device != exact_out.device or active_indices.dtype != torch.int64:
        raise CATConfigurationError("MovieLens active indices must be CUDA int64.")
    if active_count.device != exact_out.device or active_count.dtype != torch.int64:
        raise CATConfigurationError("MovieLens active count must be CUDA int64.")
    values = exact_out
    entries = {entry.name: entry for entry in geometry.entries}
    mlp_start = 2625 * tiles.numel()

    def output(name: str) -> torch.Tensor:
        """Return the output result for the supplied inputs."""
        entry = entries[name]
        start = mlp_start + entry.offset_start - MOVIELENS_EMBEDDING_COORDINATES
        return values.narrow(0, start, entry.offset_end - entry.offset_start).view(entry.shape)

    logits_adjoint = (torch.sigmoid(logits.detach()) - targets.detach()).mul(
        1.0 / float(targets.numel())
    ).reshape(-1, 1).contiguous()
    torch.matmul(logits_adjoint.transpose(0, 1), fc2_out, out=output("fc3.weight"))
    torch.sum(logits_adjoint, dim=0, out=output("fc3.bias"))
    fc2_out_adjoint = logits_adjoint.matmul(model.fc3.weight.detach())
    fc2_relu_adjoint = _movielens_dropout_input_adjoint(model.dropout2, fc2_out_adjoint)
    fc2_pre_adjoint = fc2_relu_adjoint.mul(fc2_pre > 0)
    torch.matmul(fc2_pre_adjoint.transpose(0, 1), fc1_out, out=output("fc2.weight"))
    torch.sum(fc2_pre_adjoint, dim=0, out=output("fc2.bias"))
    fc1_out_adjoint = fc2_pre_adjoint.matmul(model.fc2.weight.detach())
    fc1_relu_adjoint = _movielens_dropout_input_adjoint(model.dropout1, fc1_out_adjoint)
    fc1_pre_adjoint = fc1_relu_adjoint.mul(fc1_pre > 0)
    torch.matmul(fc1_pre_adjoint.transpose(0, 1), embedding_input, out=output("fc1.weight"))
    torch.sum(fc1_pre_adjoint, dim=0, out=output("fc1.bias"))

    if tiles.numel():
        _write_selected_embedding_values(
            row_ids=user_ids,
            selected_tiles=tiles,
            selected_tile_adjoint=fc1_pre_adjoint.matmul(
                model.fc1.weight.detach().index_select(1, tiles)
            ),
            weight_start=0,
            row_count=MOVIELENS_USER_COUNT,
            active_indices=active_indices,
            active_count=active_count,
            fatal_status=fatal_status,
            exact_out=values,
        )
        item_tile_columns = tiles + MOVIELENS_EMBEDDING_DIM
        _write_selected_embedding_values(
            row_ids=item_ids,
            selected_tiles=tiles,
            selected_tile_adjoint=fc1_pre_adjoint.matmul(
                model.fc1.weight.detach().index_select(1, item_tile_columns)
            ),
            weight_start=MOVIELENS_USER_COUNT * MOVIELENS_EMBEDDING_DIM,
            row_count=MOVIELENS_ITEM_COUNT,
            active_indices=active_indices,
            active_count=active_count,
            fatal_status=fatal_status,
            exact_out=values,
        )



def _movielens_dropout_input_adjoint(module: StepSeededDropout, gradient: torch.Tensor) -> torch.Tensor:
    """Apply the saved MovieLens dropout mask to one explicit backward adjoint.

    Inputs:
        module: StepSeededDropout used in the matching forward pass.
        gradient: FP32 CUDA adjoint for the dropout output.
    Outputs:
        FP32 CUDA adjoint for the dropout input.
    Assumptions:
        Evaluation mode and zero-probability dropout are identity maps.
    """

    if not isinstance(module, StepSeededDropout):
        raise CATConfigurationError("MovieLens selected acquisition requires StepSeededDropout.")
    if not module.training or float(module.probability) == 0.0:
        return gradient
    return module.backward_out(gradient.contiguous())


def _write_selected_embedding_values(
    *,
    row_ids: torch.Tensor,
    selected_tiles: torch.Tensor,
    selected_tile_adjoint: torch.Tensor,
    weight_start: int,
    row_count: int,
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
    fatal_status: torch.Tensor,
    exact_out: torch.Tensor,
) -> None:
    """Write exact selected embedding-coordinate deltas into CAT compact positions.

    Inputs:
        row_ids: int64 CUDA lookup rows for one embedding table.
        selected_tiles: int64 CUDA embedding-dimension tile ids.
        selected_tile_adjoint: FP32 CUDA adjoints for only selected tiles.
        weight_start: flat offset of this embedding table.
        row_count: number of rows in this embedding table.
        fatal_status: INT32 CUDA status latch owned by the CAT runtime or test fixture.
        exact_out: caller-owned FP32 CUDA compact exact-value buffer.
    Outputs:
        None. The selected prefix positions of exact_out are updated in place.
    Assumptions:
        The native op owns duplicate-row accumulation for selected coordinates.
    """

    if selected_tile_adjoint.shape != (row_ids.numel(), selected_tiles.numel()):
        raise CATConfigurationError("MovieLens selected embedding adjoint shape mismatch.")
    op = getattr(torch.ops.CAT, "embedding_selected_backward_values_out", None)
    if op is None:
        raise CATConfigurationError("MovieLens selected embedding acquisition requires native CAT embedding op.")
    op(
        row_ids.reshape(-1).contiguous(),
        selected_tile_adjoint.contiguous(),
        selected_tiles.reshape(-1).contiguous(),
        active_indices,
        active_count,
        int(weight_start),
        int(row_count),
        MOVIELENS_EMBEDDING_DIM,
        fatal_status.reshape(()),
        exact_out,
    )


def _run_movielens_dlrm(config: Any, *, recorder_factory: Any | None = None) -> Workload:
    """Build the CAT-enabled DLRM-Lite route once static support is active."""

    if config.cat is None:
        return _run_movielens_dlrm_baseline(config, recorder_factory=recorder_factory)
    return _run_movielens_dlrm_cat(config, recorder_factory=recorder_factory)


def _run_movielens_dlrm_baseline(config: Any, *, recorder_factory: Any | None = None) -> Workload:
    """Build the complete dense DLRM-Lite reference route."""

    return build_movielens_workload(config, recorder_factory=recorder_factory)


def _run_embedding_cat(config: Any, *, recorder_factory: Any | None = None) -> Workload:
    """Dispatch the fixed MovieLens branch before old diagnostics."""

    if config.model.name == "dlrm_lite":
        return _run_movielens_dlrm(config, recorder_factory=recorder_factory)
    raise CATConfigurationError(
        "MovieLens diagnostic embedding_recommender dispatch is outside the DLRM-Lite workload."
    )


def _movielens_snapshot_schedule(config: Any, train_loader: Any) -> dict[int, str]:
    """Return the MovieLens checkpoint identity used by embedding-byte rows."""

    planned_steps = _planned_movielens_steps(config, train_loader)
    return {planned_steps: f"step_{planned_steps:012d}"}


def _snapshot_completion_rows(result_dir: Path) -> tuple[dict[str, Any], ...]:
    """Read saved snapshot facts from the current result index."""

    payload = _snapshot_index(result_dir)
    rows = payload.get("snapshots")
    if not isinstance(rows, list):
        raise CATConfigurationError("MovieLens snapshot index lacks snapshot rows.")
    return tuple(row for row in rows if isinstance(row, dict) and "checkpoint_id" in row)


def _snapshot_index(result_dir: Path) -> Mapping[str, Any]:
    """Read the explicit snapshot index for the current result."""

    return read_snapshot_index(result_dir)


def _movielens_checkpoint_quality_rows(
    *,
    model: "DLRMLiteRecommenderModel",
    evaluation_loader: Any,
    result_dir: Path,
    completion_rows: tuple[Mapping[str, Any], ...],
    byte_rows: Iterable[Mapping[str, Any]],
    validation_max_batches: int,
) -> dict[str, Mapping[str, Any]]:
    """Evaluate each immutable MovieLens snapshot and join embedding bytes."""

    byte_by_checkpoint = {
        str(row["checkpoint_id"]): row
        for row in byte_rows
    }
    original_training = model.training
    original_state = {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
    }
    try:
        rows: dict[str, Mapping[str, Any]] = {}
        for completion in completion_rows:
            checkpoint_id = str(completion["checkpoint_id"])
            byte_row = byte_by_checkpoint.get(checkpoint_id)
            if byte_row is None:
                raise CATConfigurationError(f"MovieLens checkpoint bytes missing for {checkpoint_id}.")
            snapshot_path = Path(result_dir) / str(completion["path"])
            snapshot = torch.load(snapshot_path, map_location="cpu", weights_only=True)
            if not isinstance(snapshot, Mapping):
                raise CATConfigurationError("MovieLens snapshot payload must be a mapping.")
            if snapshot.get("format_version") != "cat_scientific_snapshot_v1":
                raise CATConfigurationError("MovieLens snapshot format is unsupported.")
            model_state = snapshot.get("model_state")
            if not isinstance(model_state, Mapping):
                raise CATConfigurationError("MovieLens snapshot lacks model_state.")
            model.load_state_dict(model_state, strict=True)
            metrics = _evaluate_movielens(
                model,
                evaluation_loader,
                max_batches=validation_max_batches,
            )
            rows[checkpoint_id] = {
                **dict(byte_row),
                "validation_bce": metrics["validation_bce"],
                "auc": metrics["auc"],
                "ndcg_at_10": metrics["ndcg_at_10"],
                "ndcg_at_10_excluded_user_count": metrics["ndcg_at_10_excluded_user_count"],
                "_quality_errors": metrics["_quality_errors"],
            }
        return rows
    finally:
        model.load_state_dict(original_state, strict=True)
        model.train(original_training)


def _movielens_quality_payload(
    quality_rows: Mapping[str, Mapping[str, Any]], completion_rows: Iterable[Mapping[str, Any]],
    terminal_errors: Sequence[Mapping[str, Any]], completed_steps: int,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Join terminal and snapshot quality errors to their completed-step identities."""
    errors = [{**dict(error), "global_step": completed_steps - 1 if completed_steps > 0 else None,
               "observed": {**error["observed"], "checkpoint_id": "terminal"}}
              for error in terminal_errors]
    steps = {str(row["checkpoint_id"]): int(row["completed_global_step"]) for row in completion_rows}
    rows: dict[str, dict[str, Any]] = {}
    for checkpoint_id, quality in quality_rows.items():
        row = dict(quality)
        for error in row.pop("_quality_errors", ()):
            count = steps[checkpoint_id]
            errors.append({**dict(error), "global_step": count - 1 if count > 0 else None,
                           "observed": {**error["observed"], "checkpoint_id": checkpoint_id}})
        rows[checkpoint_id] = row
    return rows, errors


def _movielens_rng_metadata(config: Any, train_loader: Any, planned_steps: int, selector: Any | None) -> dict[str, Any]:
    """Describe the planned MovieLens child draws using resolved setup facts."""
    seed = int(config.experiment.seed)
    steps_per_epoch = len(train_loader)
    if planned_steps <= 0 or steps_per_epoch <= 0:
        raise CATConfigurationError("MovieLens RNG plan requires positive steps and a nonempty loader.")
    provenance = train_loader.dataset.provenance
    common = {"status": "planned", "derivation_id": "CAT_SEED", "root_seed": seed}
    plans = {
        "model_initialisation": {**common, "domain": "model_initialisation", "algorithm": "torch_cpu_default_generator_manual_seed",
                                 "counter_rule": [], "derived_seed": _derive_seed(seed, "model_initialisation")},
        "dataloader_order": {**common, "domain": "dataloader_order", "algorithm": "python_random_shuffle",
                             "counter_rule": ["epoch"], "steps_per_epoch": steps_per_epoch,
                             "epoch_count": math.ceil(planned_steps / steps_per_epoch),
                             "planned_steps": planned_steps},
        "movielens_negative_pair": {**common, "domain": "movielens_negative_pair",
            "algorithm": "cat_seed_score_sorted_by_score_user_item", "counter_rule": ["user", "item"],
            "user_count": MOVIELENS_USER_COUNT, "item_count": MOVIELENS_ITEM_COUNT,
            "exclusion": "pairs_observed_in_either_source", "u1_base_sha256": provenance.u1_base_sha256,
            "u1_test_sha256": provenance.u1_test_sha256, "train_source_rows": provenance.train_source_rows,
            "validation_source_rows": provenance.validation_source_rows,
            "train_negative_count": provenance.train_positive_count,
            "validation_negative_count": provenance.validation_positive_count},
        "dropout": {**common, "domain": "dropout", "algorithm": "seeded_dropout_counter_operator",
                    "counter_rule": ["step", "layer", 0], "layers": [0, 1],
                    "step_start": 0, "step_stop": planned_steps},
    }
    if selector is not None:
        if selector.root_seed != seed or selector.selector_name != "random_sparse_architectural":
            raise CATConfigurationError("MovieLens selector RNG plan disagrees with bound selector.")
        budget = resolve_coordinate_budget(selector.geometry, selector.active_ratio, selector.active_count)
        candidate_count = len(selector.geometry.candidate_indices)
        sparse_start = selector.warmup_steps if budget < candidate_count and selector.warmup_steps < planned_steps else None
        plans["selector"] = {**common, "domain": "selector", "algorithm": "native_splitmix64_unit_keys",
                             "counter_rule": ["step"], "selector_name": selector.selector_name,
                             "selector_unit": selector.selector_unit, "candidate_units": len(selector.geometry.units),
                             "coordinate_budget": budget, "candidate_coordinates": candidate_count,
                             "warmup_steps": selector.warmup_steps, "planned_steps": planned_steps,
                             "sparse_step_start": sparse_start,
                             "sparse_step_stop": planned_steps if sparse_start is not None else None}
    return {"child_stream_domains": tuple(plans), "child_stream_draw_plans": plans}


def build_movielens_workload(config: Any, *, recorder_factory: Any | None = None) -> Workload:
    """Build one validated MovieLens trajectory."""

    _require_movielens_config(config)
    if not torch.cuda.is_available():
        raise CATConfigurationError("MovieLens DLRM-Lite requires CUDA; CPU fallback is unsupported.")
    if torch.device(config.experiment.device).type != "cuda":
        raise CATConfigurationError("MovieLens DLRM-Lite requires experiment.device='cuda'.")
    ensure_lowrank_extension_loaded()
    require_registered_ops(("seeded_dropout_out", "seeded_dropout_backward_out"))
    if config.cat is not None:
        return _run_movielens_dlrm(config, recorder_factory=recorder_factory)

    train_loader, evaluation_loader = build_movielens_data(
        config,
        root_seed=int(config.experiment.seed),
    )
    model = DLRMLiteRecommenderModel(root_seed=int(config.experiment.seed)).cuda()
    model.train()
    geometry = _build_movielens_geometry(model, config)
    optimiser, _, spans = build_dense_optimiser(model, geometry, config, config.optimizer)
    route_id = f"{config.use_case.protocol_id}__{config.control.kind}"
    byte_tracker = _EmbeddingByteTracker(
        entry_count=len(geometry.entries),
        config=config,
        event_capacity=_planned_movielens_steps(config, train_loader),
    )
    snapshot_after_steps = _movielens_snapshot_schedule(config, train_loader)
    planned_step_count = _planned_movielens_steps(config, train_loader)
    _event_capacity = resolve_ordinary_event_capacity(config, planned_step_count, snapshot_after_steps)
    final_metric_cache: dict[str, Any] = {}
    terminal_quality_errors: list[Mapping[str, Any]] = []
    forward_state: dict[str, Any] = {}

    def final_metrics() -> dict[str, Any]:
        """Return cached MovieLens final metrics and embedding byte joins."""

        if not final_metric_cache:
            final_metric_cache.update(
                byte_tracker.final_metrics(
                    source_config=config.source_config.as_posix(),
                    provenance=train_loader.dataset.provenance,
                )
            )
        return dict(final_metric_cache)

    def data_to_device(batch: Any, *, step: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the data to device result for the supplied inputs."""
        users, items, targets = batch
        batch_size, unique_users, unique_items = _host_batch_counts(batch)
        byte_tracker.begin_step(step)
        byte_tracker.record_index_transfer(example_count=batch_size)
        byte_tracker.record_forward_lookup(
            example_count=batch_size, unique_user_count=unique_users, unique_item_count=unique_items
        )
        return (
            users.to(device="cuda", dtype=torch.int64, non_blocking=True),
            items.to(device="cuda", dtype=torch.int64, non_blocking=True),
            targets.to(device="cuda", dtype=torch.float32, non_blocking=True),
        )

    def forward(selection: Any, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor], *, step: int) -> torch.Tensor:
        """Run the module forward operation for the supplied inputs."""
        del selection
        optimiser.zero_grad(set_to_none=False)
        return model(batch[0], batch[1], global_step=step)

    def loss(
        prediction: torch.Tensor,
        batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        step: int,
    ) -> torch.Tensor:
        """Return the loss result for the supplied inputs."""
        del step
        forward_state["targets"] = batch[2].detach()
        return nn.functional.binary_cross_entropy_with_logits(prediction, batch[2])

    def acquire_exact(selection: Any, loss_value: torch.Tensor, *, step: int) -> tuple[torch.Tensor, ...]:
        """Return the acquire exact result for the supplied inputs."""
        del selection, step
        loss_value.backward()
        byte_tracker.record_dense_acquisition()
        return optimiser.cat_parameter_gradients

    def prepare_optimizer_state(selection: Any, exact_active: torch.Tensor, estimate: Any, *, step: int) -> None:
        """Return the prepare optimizer state result for the supplied inputs."""
        del exact_active, estimate, step

    def apply_update(selection: Any, exact_active: torch.Tensor, estimate: Any, *, step: int) -> _StepResult:
        """Apply update to the supplied state."""
        del selection, exact_active, estimate
        optimiser.step()
        byte_tracker.record_dense_update()
        byte_tracker.end_step(
            global_step=step,
            completed_steps=step + 1,
            active_coordinate_count=MOVIELENS_TOTAL_COORDINATES,
        )
        return _empty_update_result()

    def evaluator() -> Mapping[str, Any]:
        """Return the evaluator result for the supplied inputs."""
        metrics: dict[str, Any] = dict(_evaluate_movielens(
            model,
            evaluation_loader,
            max_batches=int(config.training.validation_max_batches),
        ))
        terminal_quality_errors[:] = metrics.pop("_quality_errors")
        metrics.update(final_metrics())
        return metrics

    def evaluate_after_training_range(
        *,
        result_dir: Path,
        terminal_metadata: Any,
        completed_steps: int,
    ) -> Mapping[str, Any]:
        """Return same-prefix checkpoint metric rows for saved MovieLens snapshots."""

        del terminal_metadata
        completion_rows = _snapshot_completion_rows(result_dir)
        quality_rows = _movielens_checkpoint_quality_rows(
            model=model,
            evaluation_loader=evaluation_loader,
            result_dir=Path(result_dir),
            completion_rows=completion_rows,
            byte_rows=final_metrics().get("_embedding_step_byte_rows", ()),
            validation_max_batches=int(config.training.validation_max_batches),
        )
        quality_rows, quality_errors = _movielens_quality_payload(
            quality_rows, completion_rows, terminal_quality_errors, completed_steps,
        )
        return {
            "_quality_errors": quality_errors,
            "_checkpoint_metric_rows": checkpoint_metric_rows_from_snapshot_evidence(
                completion_rows=completion_rows,
                snapshot_index=_snapshot_index(result_dir),
                quality_rows=quality_rows,
            )
        }

    provenance = train_loader.dataset.provenance
    return Workload(
        model=model,
        train_loader=train_loader,
        evaluation_loader=evaluation_loader,
        data_to_device=data_to_device,
        forward=forward,
        loss=loss,
        acquire_exact=acquire_exact,
        prepare_optimizer_state=prepare_optimizer_state,
        apply_update=apply_update,
        evaluator=evaluator,
        _geometry=geometry,
        _model_provenance=_model_pinned_provenance(model, optimiser, spans, config.optimizer,
                                                   (False,) * len(spans)),
        evaluate_after_training_range=evaluate_after_training_range,
        snapshot_after_steps=snapshot_after_steps,
        snapshot_writer=scientific_snapshot_writer(
            config=config,
            model=model,
            planned_optimizer_steps=planned_step_count,
            name_prefix="movielens",
            evaluation_role_prefix="movielens_embedding",
        ),
        metadata={
            "route_id": route_id,
            "flops_applicable": False,
            "cat_runtime": None,
            "rng": _movielens_rng_metadata(config, train_loader, planned_step_count, None),
            "config_path": config.source_config.as_posix(),
            "dataset_root": str(config.data.root),
            "prepared_manifest": str(config.data.prepared_manifest),
            "loss": config.training.loss,
            "update_rule": config.training.update_rule,
            "model": geometry.metadata["model"],
            "unit_surface": geometry.metadata["surface"],
            "natural_unit_count": len(geometry.units),
            "data_provenance": provenance.__dict__,
        },
    )


def _run_movielens_dlrm_cat(config: Any, *, recorder_factory: Any | None = None) -> Workload:
    """Build the supported closure=None dense MovieLens CAT byte-quality path."""

    train_loader, evaluation_loader = build_movielens_data(
        config,
        root_seed=int(config.experiment.seed),
    )
    model = DLRMLiteRecommenderModel(root_seed=int(config.experiment.seed)).cuda()
    model.train()
    geometry = _build_movielens_geometry(model, config)
    if config.cat is None:
        raise CATConfigurationError("MovieLens CAT route resolved as a baseline.")
    tile_count = int(float(config.cat.active_ratio) * MOVIELENS_EMBEDDING_DIM)
    budget = resolve_coordinate_budget(geometry, config.cat.active_ratio, None)
    if (
        len(geometry.units) != MOVIELENS_EMBEDDING_DIM
        or any(unit.coordinate_cost != 2625 for unit in geometry.units)
        or budget != 2625 * tile_count
        or tuple(geometry.forced_indices) != tuple(range(MOVIELENS_EMBEDDING_COORDINATES, MOVIELENS_TOTAL_COORDINATES))
    ):
        raise CATConfigurationError("MovieLens selector geometry cannot establish compact slices.")
    route_id = f"{config.use_case.protocol_id}__cat"
    snapshot_after_steps = _movielens_snapshot_schedule(config, train_loader)
    planned_step_count = _planned_movielens_steps(config, train_loader)
    _event_capacity = resolve_ordinary_event_capacity(config, planned_step_count, snapshot_after_steps)
    runtime: Any = None
    byte_tracker = _EmbeddingByteTracker(
        entry_count=len(geometry.entries),
        config=config,
        event_capacity=_planned_movielens_steps(config, train_loader),
    )
    final_metric_cache: dict[str, Any] = {}
    terminal_quality_errors: list[Mapping[str, Any]] = []

    def final_metrics() -> dict[str, Any]:
        """Return cached MovieLens final metrics and embedding byte joins."""

        if not final_metric_cache:
            final_metric_cache.update(
                byte_tracker.final_metrics(
                    source_config=config.source_config.as_posix(),
                    provenance=train_loader.dataset.provenance,
                )
            )
        return dict(final_metric_cache)

    forward_state: dict[str, Any] = {}

    def data_to_device(batch: Any, *, step: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the data to device result for the supplied inputs."""
        users, items, targets = batch
        batch_size, unique_users, unique_items = _host_batch_counts(batch)
        byte_tracker.begin_step(step)
        byte_tracker.record_index_transfer(example_count=batch_size)
        byte_tracker.record_forward_lookup(
            example_count=batch_size, unique_user_count=unique_users, unique_item_count=unique_items
        )
        users = users if users.is_pinned() else users.pin_memory()
        items = items if items.is_pinned() else items.pin_memory()
        targets = targets if targets.is_pinned() else targets.pin_memory()
        return (
            users.to(device="cuda", dtype=torch.int64, non_blocking=True),
            items.to(device="cuda", dtype=torch.int64, non_blocking=True),
            targets.to(device="cuda", dtype=torch.float32, non_blocking=True),
        )

    def forward(selection: Any, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor], *, step: int) -> torch.Tensor:
        """Run the module forward operation for the supplied inputs."""
        del selection
        model.zero_grad(set_to_none=True)
        return _dlrm_lite_forward_with_sources(
            model,
            batch[0],
            batch[1],
            global_step=step,
            state=forward_state,
        )

    def loss(
        prediction: torch.Tensor,
        batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        step: int,
    ) -> torch.Tensor:
        """Return the loss result for the supplied inputs."""
        del step
        forward_state["targets"] = batch[2].detach()
        return nn.functional.binary_cross_entropy_with_logits(prediction, batch[2])

    def acquire_exact(loss_value: torch.Tensor, **kwargs: Any) -> None:
        """Return the acquire exact result for the supplied inputs."""
        from cat.step import CATStep
        if not isinstance(runtime, CATStep):
            raise CATConfigurationError("MovieLens CAT exact acquisition requires a CATStep runtime.")
        selection, _ = runtime._submitted_state()
        if selection is None:
            raise CATConfigurationError("MovieLens CAT exact acquisition requires an active selection.")
        step = int(kwargs["step"])
        selected_tiles = _selected_embedding_tile_tensor(selection, runtime=runtime, step=step)
        byte_tracker.record_cat_acquisition(
            selection, runtime=runtime, step=step, selected_tile_count=selected_tiles.numel()
        )
        _dlrm_lite_selected_exact_from_loss(
            model, geometry, loss_value, selected_tiles, state=forward_state,
            exact_out=kwargs["exact_out"], active_indices=kwargs["active_indices"],
            active_count=kwargs["active_count"],
            fatal_status=cat_setup["cat_fatal_selector_status"],
        )

    def _workload_acquire_exact(
        selection: Any,
        loss_value: torch.Tensor,
        *,
        step: int,
        exact_out: torch.Tensor | None = None,
    ) -> None:
        """Implement the workload acquire exact operation for the supplied inputs."""
        if selection is None:
            raise CATConfigurationError("MovieLens CAT exact acquisition requires an active selection.")
        if exact_out is None:
            raise CATConfigurationError("MovieLens CAT exact acquisition requires exact_out.")
        selected_tiles = _selected_embedding_tile_tensor(selection, runtime=runtime, step=step)
        byte_tracker.record_cat_acquisition(
            selection,
            runtime=runtime,
            step=step,
            selected_tile_count=int(selected_tiles.numel()),
        )
        _dlrm_lite_selected_exact_from_loss(
            model,
            geometry,
            loss_value,
            selected_tiles,
            state=forward_state,
            exact_out=exact_out,
            active_indices=selection.active_indices,
            active_count=selection.diagnostics.active_count_device,
                fatal_status=cat_setup["cat_fatal_selector_status"],
        )

    def prepare_optimizer_state(selection: Any, exact_active: torch.Tensor, estimate: Any, *, step: int) -> None:
        """Return the prepare optimizer state result for the supplied inputs."""
        del selection, exact_active, estimate, step
        raise CATConfigurationError("MovieLens CAT optimiser state is owned by CATStep.")

    def apply_update(selection: Any, exact_active: torch.Tensor, estimate: Any, *, step: int) -> _StepResult:
        """Apply update to the supplied state."""
        del selection, exact_active, estimate, step
        raise CATConfigurationError("MovieLens CAT optimiser and update are owned by CATStep.")
        return _empty_update_result()

    def evaluator() -> Mapping[str, Any]:
        """Return the evaluator result for the supplied inputs."""
        metrics: dict[str, Any] = dict(
            _evaluate_movielens(
                model,
                evaluation_loader,
                max_batches=int(config.training.validation_max_batches),
            )
        )
        terminal_quality_errors[:] = metrics.pop("_quality_errors")
        metrics.update(final_metrics())
        metrics.update(runtime._estimator_report())
        return metrics

    def evaluate_after_training_range(
        *,
        result_dir: Path,
        terminal_metadata: Any,
        completed_steps: int,
    ) -> Mapping[str, Any]:
        """Return same-prefix checkpoint metric rows for saved MovieLens snapshots."""

        del terminal_metadata
        completion_rows = _snapshot_completion_rows(result_dir)
        quality_rows = _movielens_checkpoint_quality_rows(
            model=model,
            evaluation_loader=evaluation_loader,
            result_dir=Path(result_dir),
            completion_rows=completion_rows,
            byte_rows=final_metrics().get("_embedding_step_byte_rows", ()),
            validation_max_batches=int(config.training.validation_max_batches),
        )
        quality_rows, quality_errors = _movielens_quality_payload(
            quality_rows, completion_rows, terminal_quality_errors, completed_steps,
        )
        return {
            "_quality_errors": quality_errors,
            "_checkpoint_metric_rows": checkpoint_metric_rows_from_snapshot_evidence(
                completion_rows=completion_rows,
                snapshot_index=_snapshot_index(result_dir),
                quality_rows=quality_rows,
            )
        }

    cat_setup: dict[str, Any] = {}
    cat_step = build_public_cat_step(
        config=config,
        model=model,
        forward_fn=lambda batch, **kwargs: forward(None, batch, step=int(kwargs["step"])),
        loss_fn=lambda prediction, batch, **kwargs: loss(prediction, batch, step=int(kwargs["step"])),
        exact_fn=acquire_exact,
        planned_steps=planned_step_count,
        recorder_factory=recorder_factory,
        setup_bindings=cat_setup,
    )
    runtime = cat_step
    runtime._movielens_selected_tile_count = tile_count
    runtime._movielens_tile_workspace = (
        torch.empty(tile_count, dtype=torch.float32, device="cuda"),
        torch.empty(tile_count, dtype=torch.int64, device="cuda"),
        torch.empty(tile_count, dtype=torch.int64, device="cuda"),
        torch.empty(tile_count, dtype=torch.int64, device="cuda"),
    )
    runtime._movielens_all_tiles = torch.arange(MOVIELENS_EMBEDDING_DIM, dtype=torch.int64, device="cuda")

    def record_completed_cat_step(*, step: int, recorder: Any) -> None:
        """Close byte accounting after the public CAT transaction commits."""

        del recorder
        selection, estimate = runtime._submitted_state()
        if selection is None:
            raise CATConfigurationError("MovieLens CAT completion has no selection.")
        byte_tracker.record_cat_update(
            runtime,
            estimate,
            selection=selection,
            step=step,
        )
        byte_tracker.end_step(
            global_step=step,
            completed_steps=step + 1,
            active_coordinate_count=byte_tracker._active_coordinate_count(
                selection, runtime=runtime, step=step,
            ),
        )

    provenance = train_loader.dataset.provenance
    return Workload(
        model=model,
        train_loader=train_loader,
        evaluation_loader=evaluation_loader,
        data_to_device=data_to_device,
        forward=forward,
        loss=loss,
        acquire_exact=_workload_acquire_exact,
        prepare_optimizer_state=prepare_optimizer_state,
        apply_update=apply_update,
        evaluator=evaluator,
        record_completed_cat_step=record_completed_cat_step,
        _geometry=geometry,
        _model_provenance=_model_applier_provenance(
            model,
            cat_setup["cat_optimiser"]),
        evaluate_after_training_range=evaluate_after_training_range,
        snapshot_after_steps=snapshot_after_steps,
        snapshot_writer=scientific_snapshot_writer(
            config=config,
            model=model,
            runtime_getter=lambda: runtime,
            planned_optimizer_steps=planned_step_count,
            name_prefix="movielens",
            evaluation_role_prefix="movielens_embedding",
        ),
        metadata={
            "route_id": route_id,
            "flops_applicable": False,
            "cat_runtime": runtime,
            "rng": _movielens_rng_metadata(
                config, train_loader, planned_step_count,
                runtime._selector_for_callbacks()),
            "config_path": config.source_config.as_posix(),
            "dataset_root": str(config.data.root),
            "prepared_manifest": str(config.data.prepared_manifest),
            "loss": config.training.loss,
            "update_rule": config.training.update_rule,
            "model": geometry.metadata["model"],
            "unit_surface": geometry.metadata["surface"],
            "natural_unit_count": len(geometry.units),
            "data_provenance": provenance.__dict__,
        },
        cat_step=cat_step,
        cat_recorder=cat_setup.get("cat_recorder"),
    )


class _EmbeddingByteTracker:
    """Represent EmbeddingByteTracker state and behaviour."""
    def __init__(
        self,
        *,
        entry_count: int,
        config: Any,
        event_capacity: int,
        event_factory: Any | None = None,
    ) -> None:
        """Initialise the _EmbeddingByteTracker from the supplied arguments."""
        if entry_count < 0:
            raise CATConfigurationError("MovieLens byte tracker entry count must be non-negative.")
        self._entry_count = int(entry_count)
        self.config = config
        self.counter = EmbeddingByteCounter()
        self._steps: list[dict[str, Any]] = []
        if event_capacity <= 0:
            raise CATConfigurationError("MovieLens byte tracker requires a positive event capacity.")
        factory = event_factory or (lambda: torch.cuda.Event(enable_timing=True))
        self._events: list[tuple[Any, Any]] = [
            (factory(), factory()) for _ in range(int(event_capacity))
        ]
        self._step_byte_totals: dict[int, int] = {}
        self._active_start: torch.cuda.Event | None = None
        self._active_step: int | None = None
        self._step_start_total = 0
        self._cat_active_embedding = self._configured_active_embedding_count()
        self._active_coordinate_total = 0
        self._coordinate_total = 0
        self._selected_candidate_total = 0
        self._candidate_total = 0
        self._forced_total = 0
        self._activity_steps = 0
        self._logical_batch_size = 0
        self._logical_unique_user_count = 0
        self._logical_unique_item_count = 0
        self._logical_selected_tile_count = 0

    def begin_step(self, step: int) -> None:
        """Return the begin step result for the supplied inputs."""
        if step < 0 or step >= len(self._events):
            raise CATConfigurationError("MovieLens byte tracker event ring exhausted.")
        if self._active_step is not None:
            raise CATConfigurationError("MovieLens byte tracker step is already active.")
        self._active_step = int(step)
        self._active_start = self._events[step][0]
        self._active_start.record()
        self._step_start_total = self._total_bytes()
        self._logical_batch_size = 0
        self._logical_unique_user_count = 0
        self._logical_unique_item_count = 0
        self._logical_selected_tile_count = 0

    def record_index_transfer(self, *, example_count: int) -> None:
        """Return the record index transfer result for the supplied inputs."""
        self.counter.add("embedding_index_bytes", int(example_count) * 2 * 8)

    def record_dropout_count_transfer(self, byte_count: int) -> None:
        """Return the record dropout count transfer result for the supplied inputs."""
        self.counter.add("embedding_metadata_bytes", int(byte_count))

    def record_forward_lookup(
        self,
        *,
        example_count: int,
        unique_user_count: int | None = None,
        unique_item_count: int | None = None,
    ) -> None:
        """Return the record forward lookup result for the supplied inputs."""
        self.counter.add("embedding_lookup_read_bytes", int(example_count) * 2 * MOVIELENS_EMBEDDING_DIM * 4)
        self._logical_batch_size = int(example_count)
        if unique_user_count is not None:
            self._logical_unique_user_count = int(unique_user_count)
        if unique_item_count is not None:
            self._logical_unique_item_count = int(unique_item_count)

    def record_dense_acquisition(self) -> None:
        """Return the record dense acquisition result for the supplied inputs."""
        self.counter.add("embedding_write_bytes", MOVIELENS_EMBEDDING_COORDINATES * 4)
        self.counter.add("embedding_metadata_bytes", self._entry_count * 2 * 8)
        self._logical_selected_tile_count = MOVIELENS_EMBEDDING_DIM

    def record_dense_update(self) -> None:
        """Return the record dense update result for the supplied inputs."""
        self.counter.add("embedding_update_read_bytes", MOVIELENS_EMBEDDING_COORDINATES * 4)
        self.counter.add("embedding_update_stream_bytes", MOVIELENS_EMBEDDING_COORDINATES * 4)
        self.counter.add("embedding_write_bytes", MOVIELENS_EMBEDDING_COORDINATES * 4)

    def record_cat_acquisition(
        self,
        selection: Any,
        *,
        runtime: Any,
        step: int,
        selected_tile_count: int | None = None,
    ) -> None:
        """Return the record cat acquisition result for the supplied inputs."""
        active_embedding = self._active_embedding_count(selection, runtime=runtime, step=step)
        self.counter.add("embedding_write_bytes", active_embedding * 4)
        self.counter.add("embedding_index_bytes", active_embedding * 8)
        self.counter.add("embedding_metadata_bytes", self._entry_count * 2 * 8)
        self._logical_selected_tile_count = (
            active_embedding // 2625
            if selected_tile_count is None and active_embedding % 2625 == 0
            else int(selected_tile_count or 0)
        )

    def record_cat_update(
        self,
        runtime: Any,
        estimate: Any,
        *,
        selection: Any,
        step: int,
    ) -> None:
        """Return the record cat update result for the supplied inputs."""
        active_embedding = self._active_embedding_count(selection, runtime=runtime, step=step)
        dormant_embedding = max(0, MOVIELENS_EMBEDDING_COORDINATES - active_embedding)
        self.counter.add("embedding_update_read_bytes", MOVIELENS_EMBEDDING_COORDINATES * 4)
        self.counter.add("embedding_update_stream_bytes", active_embedding * 4)
        if estimate is not None and estimate.values is not None:
            self.counter.add("embedding_update_stream_bytes", dormant_embedding * 4)
            self.counter.add("embedding_write_bytes", dormant_embedding * 4)
        self.counter.add("embedding_write_bytes", MOVIELENS_EMBEDDING_COORDINATES * 4)
        self.counter.add("embedding_index_bytes", (active_embedding + dormant_embedding) * 8)
        self.counter.add("embedding_metadata_bytes", self._entry_count * 2 * 8)

    def functional_a_t(self, selection: Any | None = None, *, runtime: Any | None = None, step: int | None = None) -> float:
        """Return the realised MovieLens CAT functional active ratio."""

        if selection is None:
            return 1.0
        return self._active_coordinate_count(selection, runtime=runtime, step=step) / MOVIELENS_TOTAL_COORDINATES

    def _active_coordinate_count(self, selection: Any, *, runtime: Any | None, step: int | None) -> int:
        """Return active embedding and forced MLP coordinates for one step."""

        return self._active_embedding_count(selection, runtime=runtime, step=step) + MOVIELENS_MLP_COORDINATES

    def _active_embedding_count(self, selection: Any, *, runtime: Any | None, step: int | None) -> int:
        """Return the fixed embedding-coordinate count for this selector route."""

        if runtime is not None and step is not None:
            selector = getattr(runtime, "_selector", None)
            if selector is None:
                selector = getattr(runtime, "selector", None)
            selection_is_full_active = getattr(selector, "_selection_is_full_active", None)
            if selection_is_full_active is None:
                selection_is_full_active = getattr(selector, "selection_is_full_active", None)
            if callable(selection_is_full_active) and selection_is_full_active(step):
                return MOVIELENS_EMBEDDING_COORDINATES
        return self._cat_active_embedding

    def _configured_active_embedding_count(self) -> int:
        """Return selected MovieLens embedding coordinates from config-static ratio."""

        if self.config.cat is None:
            return MOVIELENS_EMBEDDING_COORDINATES
        candidate = math.ceil(MOVIELENS_EMBEDDING_COORDINATES * float(self.config.cat.active_ratio))
        return min(MOVIELENS_EMBEDDING_COORDINATES, max(1, candidate))

    def end_step(
        self,
        *,
        global_step: int,
        completed_steps: int,
        active_coordinate_count: int,
    ) -> None:
        """Return the end step result for the supplied inputs."""
        if self._active_start is None:
            raise CATConfigurationError("MovieLens byte tracker step was not started.")
        if self._active_step is None:
            raise CATConfigurationError("MovieLens byte tracker active step is missing.")
        end = self._events[self._active_step][1]
        end.record()
        step_total = self._total_bytes() - self._step_start_total
        active = int(active_coordinate_count)
        selected_candidate = max(0, active - MOVIELENS_MLP_COORDINATES)
        self._active_coordinate_total += active
        self._coordinate_total += MOVIELENS_TOTAL_COORDINATES
        self._selected_candidate_total += selected_candidate
        self._candidate_total += MOVIELENS_EMBEDDING_COORDINATES
        self._forced_total += MOVIELENS_MLP_COORDINATES
        self._activity_steps += 1
        self._step_byte_totals[self._active_step] = step_total
        self._steps.append(
            {
                "checkpoint_id": f"step_{int(completed_steps):012d}",
                "completed_steps": int(completed_steps),
                "global_step": int(global_step),
                "_active_coordinate_total": self._active_coordinate_total,
                "_coordinate_total": self._coordinate_total,
                **logical_embedding_byte_formulas(
                    batch_size=self._logical_batch_size,
                    selected_tile_count=self._logical_selected_tile_count,
                    unique_user_count=self._logical_unique_user_count,
                    unique_item_count=self._logical_unique_item_count,
                ),
                **self.counter.summary(embedding_cuda_time_seconds=None),
            }
        )
        self._active_start = None
        self._active_step = None

    def final_metrics(
        self,
        *,
        source_config: str,
        provenance: MovieLensDataProvenance,
    ) -> dict[str, Any]:
        """Return the final metrics result for the supplied inputs."""
        if not self._steps:
            raise CATConfigurationError("MovieLens embedding byte evidence requires at least one completed step.")
        trajectory_functional_a_t = self._active_coordinate_total / self._coordinate_total
        torch.cuda.synchronize()
        cumulative_seconds = 0.0
        step_rows: list[dict[str, Any]] = []
        for row in self._steps:
            event_step = int(row["completed_steps"]) - 1
            start, end = self._events[event_step]
            step_total = self._step_byte_totals[event_step]
            seconds = float(start.elapsed_time(end)) / 1000.0
            cumulative_seconds += seconds
            self.counter.record_completed_step(
                embedding_total_traffic_bytes=step_total,
                embedding_cuda_time_seconds=seconds,
            )
            step_rate = step_total / seconds if math.isfinite(seconds) and seconds > 0.0 else None
            step_reason = None
            if step_rate is not None and not math.isfinite(step_rate):
                step_rate = None
                step_reason = "nonfinite_embedding_throughput"
            elif step_rate is None:
                step_reason = "zero_or_invalid_embedding_cuda_time"
            enriched = {
                **row,
                "embedding_step_cuda_time_seconds": seconds if math.isfinite(seconds) else None,
                "embedding_step_cuda_time_raw_classification": duration_raw_classification(seconds),
                "embedding_step_total_traffic_bytes": step_total,
                "embedding_step_effective_throughput_bytes_per_second": step_rate,
                "embedding_step_throughput_reason": step_reason,
                **self._source_fields(source_config, provenance),
                **self.counter.summary(embedding_cuda_time_seconds=cumulative_seconds),
                **{key: row[key] for key in (
                    "embedding_lookup_read_bytes", "embedding_update_read_bytes",
                    "embedding_write_bytes", "embedding_update_stream_bytes",
                    "embedding_index_bytes", "embedding_metadata_bytes",
                    "embedding_total_traffic_bytes",
                )},
            }
            if math.isfinite(cumulative_seconds) and cumulative_seconds > 0.0:
                rate = row["embedding_total_traffic_bytes"] / cumulative_seconds
                enriched["embedding_effective_throughput_bytes_per_second"] = rate if math.isfinite(rate) else None
                enriched["embedding_throughput_reason"] = None if math.isfinite(rate) else "nonfinite_embedding_throughput"
            else:
                enriched["embedding_effective_throughput_bytes_per_second"] = None
                enriched["embedding_throughput_reason"] = "zero_or_invalid_embedding_cuda_time"
            enriched["trajectory_functional_a_t"] = enriched.pop("_active_coordinate_total") / enriched.pop("_coordinate_total")
            enriched.pop("format_version", None)
            enriched.pop("checkpoints", None)
            step_rows.append(enriched)
        final_step = step_rows[-1]
        checkpoint = self.counter.checkpoint(
            checkpoint_id=str(final_step["checkpoint_id"]),
            completed_steps=int(final_step["completed_steps"]),
            embedding_cuda_time_seconds=cumulative_seconds,
        )
        checkpoint.update(
            {
                **self._source_fields(source_config, provenance),
                "global_step": int(final_step["global_step"]),
                "trajectory_functional_a_t": float(trajectory_functional_a_t),
            }
        )
        self.counter.checkpoints[-1].update(checkpoint)
        summary = self.counter.summary(embedding_cuda_time_seconds=cumulative_seconds)
        paper_row = {
            **self._source_fields(source_config, provenance),
            **{key: value for key, value in summary.items() if key != "checkpoints"},
            "checkpoint_id": checkpoint["checkpoint_id"],
            "completed_steps": checkpoint["completed_steps"],
            "global_step": checkpoint["global_step"],
            "trajectory_functional_a_t": float(trajectory_functional_a_t),
        }
        scalar_summary = {key: value for key, value in summary.items() if key not in {"format_version", "checkpoints"}}
        logical_fields = {
            key: final_step[key]
            for key in (
                "logical_embedding_forward_read_bytes",
                "logical_selected_embedding_gradient_materialisation_bytes",
                "logical_selected_embedding_touched_contribution_bytes",
                "workbook_selected_embedding_read_write_bytes",
                "logical_forced_mlp_gradient_bytes",
                "logical_dormant_estimate_value_bytes",
                "logical_embedding_update_value_bytes",
            )
        }
        paper_row.update(logical_fields)
        return {
            **self._source_fields(source_config, provenance),
            **scalar_summary,
            **logical_fields,
            "checkpoint_id": checkpoint["checkpoint_id"],
            "completed_steps": checkpoint["completed_steps"],
            "global_step": checkpoint["global_step"],
            "trajectory_functional_a_t": float(trajectory_functional_a_t),
            "trajectory_actual_candidate_a_t": self._selected_candidate_total / self._candidate_total,
            "trajectory_available_for_CAT": self._candidate_total / self._coordinate_total,
            "trajectory_forced_active_fraction": self._forced_total / self._coordinate_total,
            "trajectory_active_coordinate_count_mean": (
                self._active_coordinate_total / float(self._activity_steps)
            ),
            "_embedding_step_byte_rows": tuple(step_rows),
            "_embedding_bytes_summary": summary,
            "_embedding_paper_summary_row": paper_row,
        }

    def _source_fields(self, source_config: str, provenance: MovieLensDataProvenance) -> dict[str, Any]:
        """Implement the source fields operation for the supplied inputs."""
        return {
            "source_config": source_config,
            **provenance.__dict__,
        }

    def _total_bytes(self) -> int:
        """Implement the total bytes operation for the supplied inputs."""
        return int(
            self.counter.embedding_lookup_read_bytes
            + self.counter.embedding_update_read_bytes
            + self.counter.embedding_write_bytes
            + self.counter.embedding_update_stream_bytes
            + self.counter.embedding_index_bytes
            + self.counter.embedding_metadata_bytes
        )


def _selection_embedding_count(selection: Any) -> int:
    """Return active embedding coordinates for CPU unit tests."""

    count_tensor = selection.diagnostics.active_count_device
    count = int(count_tensor)
    if count <= 0:
        return 0
    active = selection.active_indices.narrow(0, 0, count)
    return int((active < MOVIELENS_EMBEDDING_COORDINATES).sum())


def _selected_embedding_tile_tensor(selection: Any, *, runtime: Any, step: int) -> torch.Tensor:
    """Return selected MovieLens embedding tiles without reading CUDA counts."""

    mask = getattr(selection.diagnostics, "selected_unit_mask_device", None)
    full_active = runtime._selection_is_full_active(step)
    if full_active:
        return runtime._movielens_all_tiles
    if isinstance(mask, torch.Tensor):
        if mask.device.type != "cuda":
            raise CATConfigurationError("MovieLens native selected-unit mask must be CUDA.")
        count = int(runtime._movielens_selected_tile_count)
        scores, indices, ordered, order = runtime._movielens_tile_workspace
        torch.topk(mask, count, sorted=False, out=(scores, indices))
        torch.sort(indices, out=(ordered, order))
        return ordered
    selected_ids = tuple(getattr(selection.diagnostics, "selected_unit_ids", ()))
    tiles = []
    for unit_id in selected_ids:
        prefix, _, suffix = str(unit_id).partition(":")
        if prefix == "embedding_dimension_tile" and suffix:
            tiles.append(int(suffix))
    return torch.tensor(tiles, dtype=torch.int64, device=selection.active_indices.device)


def _planned_movielens_steps(config: Any, train_loader: Any) -> int:
    """Return the resolved MovieLens optimiser-step count for event allocation."""

    from ._reference import planned_steps

    return planned_steps(config, train_loader)


def _active_count_for_ratio(config: Any) -> int:
    """Implement the active count for ratio operation for the supplied inputs."""
    if config.cat is None:
        return MOVIELENS_TOTAL_COORDINATES
    candidate = math.ceil(MOVIELENS_EMBEDDING_COORDINATES * float(config.cat.active_ratio))
    return min(MOVIELENS_EMBEDDING_COORDINATES, max(1, candidate)) + MOVIELENS_MLP_COORDINATES


def _require_movielens_config(config: Any) -> None:
    """Implement the require movielens config operation for the supplied inputs."""
    if config.use_case.name != MOVIELENS_USE_CASE_NAME:
        raise CATConfigurationError(
            f"MovieLens DLRM-Lite requires use_case.name={MOVIELENS_USE_CASE_NAME!r}."
        )
    if config.use_case.protocol_id != MOVIELENS_PROTOCOL_ID:
        raise CATConfigurationError(
            f"MovieLens DLRM-Lite requires protocol_id={MOVIELENS_PROTOCOL_ID!r}."
        )
    if config.data.dataset != MOVIELENS_DATASET_NAME:
        raise CATConfigurationError(
            f"MovieLens DLRM-Lite requires data.dataset={MOVIELENS_DATASET_NAME!r}."
        )
    if config.data.batch_size != 256 or config.data.eval_batch_size != 256:
        raise CATConfigurationError("MovieLens DLRM-Lite requires batch_size=256 and eval_batch_size=256.")
    if config.model.name != "dlrm_lite":
        raise CATConfigurationError("MovieLens DLRM-Lite requires model.name='dlrm_lite'.")
    if int(config.model.input_dim) != MOVIELENS_USER_COUNT:
        raise CATConfigurationError("MovieLens DLRM-Lite requires model.input_dim=943.")
    if int(config.model.output_dim) != MOVIELENS_ITEM_COUNT:
        raise CATConfigurationError("MovieLens DLRM-Lite requires model.output_dim=1682.")
    if tuple(config.model.hidden_dims) != (64, 128, 64):
        raise CATConfigurationError("MovieLens DLRM-Lite requires hidden_dims=[64, 128, 64].")
    if config.model.activation != "relu" or not bool(config.model.bias):
        raise CATConfigurationError("MovieLens DLRM-Lite requires relu activation and bias=true.")
    epochs = int(config.training.epochs)
    if not 1 <= epochs <= 100 or (epochs != 100 and not getattr(config, "allow_bounded_horizon", False)):
        raise CATConfigurationError("MovieLens DLRM-Lite requires epochs=100 except bounded test or diagnostic sources (1 to 100).")
    if config.training.loss != "binary_cross_entropy_with_logits":
        raise CATConfigurationError(
            "MovieLens DLRM-Lite requires loss='binary_cross_entropy_with_logits'."
        )
    if config.training.update_rule != "sgd":
        raise CATConfigurationError("MovieLens DLRM-Lite requires update_rule='sgd'.")
    if float(config.training.learning_rate) != 0.001:
        raise CATConfigurationError("MovieLens DLRM-Lite requires learning_rate=0.001.")
    if float(config.training.weight_decay) != 0.0 or float(config.training.grad_clip_norm) != 0.0:
        raise CATConfigurationError("MovieLens DLRM-Lite forbids decay and gradient clipping.")
    if bool(config.training.allow_tf32):
        raise CATConfigurationError("MovieLens DLRM-Lite requires allow_tf32=false.")
    if config.training.precision.policy != "fp32":
        raise CATConfigurationError("MovieLens DLRM-Lite requires fp32 precision.")
    if (
        config.optimizer.rule != "sgd"
        or config.optimizer.learning_rate != 0.001
        or config.optimizer.weight_decay != 0.0
        or config.optimizer.grad_clip_norm != 0.0
        or config.optimizer.lr_schedule.kind != "constant"
        or config.optimizer.grad_clip_scope != "none"
        or config.optimizer.weight_decay_mode != "none"
        or config.optimizer.weight_decay_scope != "none"
    ):
        raise CATConfigurationError("MovieLens DLRM-Lite requires plain SGD optimiser metadata.")
    if config.cat is not None:
        _require_movielens_cat_config(config.cat)


def _require_movielens_cat_config(cat: Any) -> None:
    """Implement the require movielens cat config operation for the supplied inputs."""
    active_ratio = float(cat.active_ratio)
    if active_ratio not in {0.125, 0.25, 0.5, 1.0}:
        raise CATConfigurationError("MovieLens active_ratio must be one of 0.125/0.25/0.5/1.0.")
    if cat.closure != "None" or cat.compute_level != "dense":
        raise CATConfigurationError("MovieLens CAT rows require closure='None' and compute_level='dense'.")
    if cat.selector["unit"] != "embedding_dimension_tile":
        raise CATConfigurationError("MovieLens CAT rows require selector.unit='embedding_dimension_tile'.")


def _verify_manifest(root: Path, manifest: Path) -> None:
    """Implement the verify manifest operation for the supplied inputs."""
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Prepared real MovieLens manifest is required at {manifest.as_posix()}; "
            "silent download and synthetic data are unsupported."
        )
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CATConfigurationError(f"MovieLens prepared manifest is invalid JSON: {manifest}") from exc
    if payload.get("format_version") != "cat_prepared_data_v1":
        raise CATConfigurationError("MovieLens prepared manifest has unsupported format_version.")
    entries = payload.get("datasets")
    if not isinstance(entries, list):
        raise CATConfigurationError("MovieLens prepared manifest requires a datasets list.")
    matches = [entry for entry in entries if entry.get("name") == "movielens100k"]
    if len(matches) != 1:
        raise CATConfigurationError("MovieLens prepared manifest must contain one movielens100k entry.")
    entry = matches[0]
    expected_revision = (
        f"huggingface-{MOVIELENS_DATASET_REPOSITORY.replace('/', '-')}-"
        f"{MOVIELENS_DATASET_REVISION}-u1-base-u1-test"
    )
    if entry.get("revision") != expected_revision:
        raise CATConfigurationError("MovieLens prepared manifest revision is invalid.")
    if tuple(entry.get("relative_paths", ())) != MOVIELENS_REQUIRED_FILES:
        raise CATConfigurationError("MovieLens prepared manifest relative_paths do not match u1 contract.")
    provenance_path = root / "movielens100k/provenance.json"
    try:
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise CATConfigurationError("MovieLens provenance is invalid.") from exc
    if (
        provenance.get("dataset") != "MovieLens-100K"
        or provenance.get("dataset_repository") != MOVIELENS_DATASET_REPOSITORY
        or provenance.get("dataset_revision") != MOVIELENS_DATASET_REVISION
        or provenance.get("protocol") != "api-u1-base-u1-test"
    ):
        raise CATConfigurationError("MovieLens provenance is invalid.")
    sha256 = entry.get("sha256")
    if not isinstance(sha256, Mapping):
        raise CATConfigurationError("MovieLens prepared manifest requires sha256 mapping.")
    for relative_path in MOVIELENS_REQUIRED_FILES:
        path = root / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"Prepared MovieLens required file is missing: {path.as_posix()}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha256.get(relative_path) != digest:
            raise CATConfigurationError(f"Prepared MovieLens SHA-256 mismatch for {relative_path}.")


def _read_source_rows(path: Path, *, expected_rows: int) -> tuple[tuple[tuple[int, int, int, int], ...], bytes]:
    """Implement the read source rows operation for the supplied inputs."""
    raw = path.read_bytes()
    lines = raw.splitlines()
    if len(lines) != expected_rows:
        raise CATConfigurationError(
            f"MovieLens source row count mismatch for {path.as_posix()}: {len(lines)}."
        )
    parsed: list[tuple[int, int, int, int]] = []
    for line_number, line in enumerate(lines, start=1):
        parts = line.decode("ascii").split("\t")
        if len(parts) != 4:
            raise CATConfigurationError(
                f"MovieLens source row {path.as_posix()}:{line_number} must have four tab fields."
            )
        user, item, rating, timestamp = (int(part) for part in parts)
        user_id = user - 1
        item_id = item - 1
        if not 0 <= user_id < MOVIELENS_USER_COUNT:
            raise CATConfigurationError("MovieLens user id is outside zero-based [0, 943).")
        if not 0 <= item_id < MOVIELENS_ITEM_COUNT:
            raise CATConfigurationError("MovieLens item id is outside zero-based [0, 1682).")
        if not 1 <= rating <= 5:
            raise CATConfigurationError("MovieLens rating is outside [1, 5].")
        if timestamp < 0:
            raise CATConfigurationError("MovieLens timestamp must be nonnegative.")
        parsed.append((user_id, item_id, rating, timestamp))
    return tuple(parsed), raw


def _validate_source_partitions(
    train_records: Sequence[tuple[int, int, int, int]],
    validation_records: Sequence[tuple[int, int, int, int]],
) -> None:
    """Implement the validate source partitions operation for the supplied inputs."""
    if len(train_records) != MOVIELENS_TRAIN_SOURCE_ROWS:
        raise CATConfigurationError("MovieLens u1.base must contain 80,000 rows.")
    if len(validation_records) != MOVIELENS_VALIDATION_SOURCE_ROWS:
        raise CATConfigurationError("MovieLens u1.test must contain 20,000 rows.")
    if set(train_records).intersection(validation_records):
        raise CATConfigurationError("MovieLens u1.base and u1.test source rows must be disjoint.")
    union = (*train_records, *validation_records)
    if len(set(union)) != 100_000:
        raise CATConfigurationError("MovieLens source union must contain 100,000 unique ratings.")
    if len({record[0] for record in train_records}) != 943:
        raise CATConfigurationError("MovieLens u1.base must contain 943 users.")
    if len({record[1] for record in train_records}) != 1_650:
        raise CATConfigurationError("MovieLens u1.base must contain 1,650 items.")
    if len({record[0] for record in validation_records}) != 459:
        raise CATConfigurationError("MovieLens u1.test must contain 459 users.")
    if len({record[1] for record in validation_records}) != 1_410:
        raise CATConfigurationError("MovieLens u1.test must contain 1,410 items.")
    if len({record[0] for record in union}) != MOVIELENS_USER_COUNT:
        raise CATConfigurationError("MovieLens source union must contain 943 users.")
    if len({record[1] for record in union}) != MOVIELENS_ITEM_COUNT:
        raise CATConfigurationError("MovieLens source union must contain 1,682 items.")


def _positive_pairs(records: Sequence[tuple[int, int, int, int]]) -> tuple[tuple[int, int], ...]:
    """Implement the positive pairs operation for the supplied inputs."""
    return tuple((user, item) for user, item, rating, _ in records if rating >= 4)


def _negative_pairs(
    observed_pairs: set[tuple[int, int]],
    *,
    root_seed: int,
    count: int,
) -> tuple[tuple[int, int], ...]:
    """Implement the negative pairs operation for the supplied inputs."""
    def candidates() -> Iterator[tuple[int, int, int]]:
        """Return the candidates result for the supplied inputs."""
        for user in range(MOVIELENS_USER_COUNT):
            for item in range(MOVIELENS_ITEM_COUNT):
                if (user, item) not in observed_pairs:
                    yield (_derive_seed(root_seed, "movielens_negative_pair", user, item), user, item)

    selected = heapq.nsmallest(count, candidates())
    if len(selected) != count:
        raise CATConfigurationError("MovieLens negative candidate domain is too small.")
    return tuple((user, item) for _, user, item in selected)


def _validate_negative_pairs(
    observed_pairs: set[tuple[int, int]],
    train_negative_pairs: Sequence[tuple[int, int]],
    validation_negative_pairs: Sequence[tuple[int, int]],
) -> None:
    """Implement the validate negative pairs operation for the supplied inputs."""
    train = set(train_negative_pairs)
    validation = set(validation_negative_pairs)
    if len(train) != len(train_negative_pairs) or len(validation) != len(validation_negative_pairs):
        raise CATConfigurationError("MovieLens negative pairs must be unique within each split.")
    if train.intersection(validation):
        raise CATConfigurationError("MovieLens train/validation negative pairs must be disjoint.")
    if train.intersection(observed_pairs) or validation.intersection(observed_pairs):
        raise CATConfigurationError("MovieLens negatives must be unobserved user/item pairs.")


def _pair_list_sha256(pairs: Sequence[tuple[int, int]]) -> str:
    """Implement the pair list sha256 operation for the supplied inputs."""
    digest = hashlib.sha256()
    digest.update(b"CAT_MOVIELENS_PAIRS\0")
    digest.update(struct.pack("<Q", len(pairs)))
    for user, item in pairs:
        digest.update(struct.pack("<I", int(user)))
        digest.update(struct.pack("<I", int(item)))
    return digest.hexdigest()


def _parameter_entries(model: DLRMLiteRecommenderModel) -> tuple[_ParameterEntry, ...]:
    """Implement the parameter entries operation for the supplied inputs."""
    expected = (
        ("user_embedding.weight", (943, 64), 60_352),
        ("item_embedding.weight", (1682, 64), 107_648),
        ("fc1.weight", (128, 128), 16_384),
        ("fc1.bias", (128,), 128),
        ("fc2.weight", (64, 128), 8_192),
        ("fc2.bias", (64,), 64),
        ("fc3.weight", (1, 64), 64),
        ("fc3.bias", (1,), 1),
    )
    parameters = dict(model.named_parameters())
    roles = dict(
        zip(
            (name for name, _ in model.named_parameters(remove_duplicate=False)),
            explicit_parameter_group_membership(model),
            strict=True,
        )
    )
    entries = []
    start = 0
    for ordinal, (name, shape, size) in enumerate(expected):
        parameter = parameters.get(name)
        if parameter is None or tuple(parameter.shape) != shape:
            raise CATConfigurationError(f"MovieLens DLRM-Lite parameter {name} has wrong shape.")
        entries.append(
            _ParameterEntry(
                name=name,
                param_id=ordinal,
                storage_id=f"storage_{ordinal}",
                offset_start=start,
                offset_end=start + size,
                shape=shape,
                dtype=parameter.dtype,
                device=parameter.device,
                requires_grad=bool(parameter.requires_grad),
                frozen=not bool(parameter.requires_grad),
                cat_managed=True,
                forced_active=start >= MOVIELENS_EMBEDDING_COORDINATES,
                family=MOVIELENS_USE_CASE_NAME,
                parameter_group="decay" if roles[name] else "no_decay",
                aliases=(),
            )
        )
        start += size
    if start != MOVIELENS_TOTAL_COORDINATES:
        raise CATConfigurationError("MovieLens DLRM-Lite coordinate total mismatch.")
    return tuple(entries)


def _embedding_dimension_tile(tile: int) -> _CATUnit:
    """Implement the embedding dimension tile operation for the supplied inputs."""
    user_indices = tuple(row * MOVIELENS_EMBEDDING_DIM + tile for row in range(MOVIELENS_USER_COUNT))
    item_start = MOVIELENS_USER_COUNT * MOVIELENS_EMBEDDING_DIM
    item_indices = tuple(
        item_start + row * MOVIELENS_EMBEDDING_DIM + tile for row in range(MOVIELENS_ITEM_COUNT)
    )
    return _CATUnit(
        unit_id=f"embedding_dimension_tile:{tile}",
        family="embedding_dimension_tile",
        flat_start=None,
        flat_stop=None,
        flat_indices=(*user_indices, *item_indices),
        coordinate_cost=MOVIELENS_USER_COUNT + MOVIELENS_ITEM_COUNT,
        closure_dependencies=("user_ids", "item_ids", "target", "logits"),
        forced_active=False,
        sparsify_enabled=True,
        native_capabilities=(),
    )


def _validate_tile_partition(units: Sequence[_CATUnit]) -> None:
    """Implement the validate tile partition operation for the supplied inputs."""
    flat_indices = [index for unit in units for index in unit.flat_indices]
    if len(units) != 64:
        raise CATConfigurationError("MovieLens DLRM-Lite must emit exactly 64 embedding tiles.")
    if len(flat_indices) != MOVIELENS_EMBEDDING_COORDINATES:
        raise CATConfigurationError("MovieLens embedding tiles must cover 168,000 coordinates.")
    sorted_indices = tuple(sorted(flat_indices))
    if sorted_indices != tuple(range(MOVIELENS_EMBEDDING_COORDINATES)):
        raise CATConfigurationError("MovieLens embedding tiles do not cover exactly the embedding domain.")
    if any(left >= right for left, right in zip(sorted_indices, sorted_indices[1:], strict=False)):
        raise CATConfigurationError("MovieLens embedding tiles must be pairwise disjoint.")


def _evaluate_movielens(model: DLRMLiteRecommenderModel, loader: Any, max_batches: int) -> Mapping[str, Any]:
    """Evaluate host-visible quality while restoring the model's entry mode."""
    if max_batches < 0:
        raise CATConfigurationError("training.validation_max_batches must be non-negative.")
    was_training = model.training
    model.eval()
    scores: list[float] = []
    labels: list[float] = []
    user_ids: list[int] = []
    item_ids: list[int] = []
    losses: list[float] = []
    loss_sum = 0.0
    total = 0
    try:
        with torch.no_grad():
            for batch in islice(loader, max_batches) if max_batches > 0 else loader:
                _host_batch_counts(batch)
                users = batch[0].to(device="cuda", dtype=torch.int64, non_blocking=True)
                items = batch[1].to(device="cuda", dtype=torch.int64, non_blocking=True)
                targets = batch[2].to(device="cuda", dtype=torch.float32, non_blocking=True)
                logits = model(users, items, global_step=None)
                loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)
                loss_value = float(loss.detach().cpu())
                losses.append(loss_value)
                loss_sum += loss_value * int(targets.numel())
                total += int(targets.numel())
                scores.extend(float(value) for value in logits.detach().cpu().to(torch.float64).tolist())
                labels.extend(float(value) for value in targets.detach().cpu().tolist())
                user_ids.extend(int(value) for value in users.detach().cpu().tolist())
                item_ids.extend(int(value) for value in items.detach().cpu().tolist())
        if total == 0:
            raise CATConfigurationError("Evaluation loader produced no MovieLens samples.")
        errors: list[dict[str, Any]] = []
        def nonfinite(values: Sequence[float], field: str, source: str) -> bool:
            """Return the nonfinite result for the supplied inputs."""
            counts = {"nan": sum(math.isnan(value) for value in values),
                      "positive_infinity": sum(value == math.inf for value in values),
                      "negative_infinity": sum(value == -math.inf for value in values)}
            if not any(counts.values()):
                return False
            errors.append({"code": "nonfinite_" + source, "global_step": None, "field": field,
                           "expected": "finite " + source, "observed": counts,
                           "message": "MovieLens " + source + " are non-finite"})
            return True
        if any(label not in (0.0, 1.0) for label in labels):
            raise CATConfigurationError("MovieLens evaluation labels must be binary.")
        positive_count = sum(label == 1.0 for label in labels)
        negative_count = len(labels) - positive_count
        positive_users = {user for label, user in zip(labels, user_ids, strict=True) if label == 1.0}
        invalid_scores = nonfinite(scores, "auc", "scores")
        if invalid_scores:
            nonfinite(scores, "ndcg_at_10", "scores")
            auc, ndcg = None, None
            excluded = len(set(user_ids) - positive_users)
        else:
            if positive_count and negative_count:
                auc = _mann_whitney_auc(scores, labels)
            else:
                auc = None
                errors.append({"code": "undefined_auc", "global_step": None, "field": "auc",
                               "expected": "positive and negative labels",
                               "observed": {"positive_count": positive_count, "negative_count": negative_count},
                               "message": "MovieLens AUC requires both label classes"})
            if positive_users:
                ndcg, excluded = _macro_ndcg_at_10(scores, labels, user_ids, item_ids)
            else:
                ndcg, excluded = None, len(set(user_ids))
                errors.append({"code": "undefined_ndcg", "global_step": None, "field": "ndcg_at_10",
                               "expected": "at least one user with a positive label",
                               "observed": {"positive_user_count": 0, "user_count": excluded},
                               "message": "MovieLens NDCG requires a positive user"})
        invalid_loss = nonfinite(losses, "validation_bce", "loss")
        return {
            "validation_bce": None if invalid_loss else loss_sum / total,
            "auc": auc, "ndcg_at_10": ndcg,
            "ndcg_at_10_excluded_user_count": float(excluded),
            "_quality_errors": errors,
        }
    finally:
        model.train(was_training)


def _mann_whitney_auc(scores: Sequence[float], labels: Sequence[float]) -> float:
    """Implement the mann whitney auc operation for the supplied inputs."""
    if any(not math.isfinite(score) for score in scores):
        raise CATConfigurationError("MovieLens ranking scores must be finite.")
    positives = [score for score, label in zip(scores, labels, strict=True) if label == 1.0]
    negatives = [score for score, label in zip(scores, labels, strict=True) if label == 0.0]
    if not positives or not negatives:
        raise CATConfigurationError("MovieLens AUC requires positive and negative validation labels.")
    ordered = sorted((score, label) for score, label in zip(scores, labels, strict=True))
    rank_sum = 0.0
    cursor = 0
    while cursor < len(ordered):
        end = cursor + 1
        while end < len(ordered) and ordered[end][0] == ordered[cursor][0]:
            end += 1
        average_rank = (cursor + 1 + end) / 2.0
        rank_sum += average_rank * sum(1 for _, label in ordered[cursor:end] if label == 1.0)
        cursor = end
    positive_count = len(positives)
    negative_count = len(negatives)
    return (rank_sum - positive_count * (positive_count + 1) / 2.0) / (
        positive_count * negative_count
    )


def _macro_ndcg_at_10(
    scores: Sequence[float],
    labels: Sequence[float],
    user_ids: Sequence[int],
    item_ids: Sequence[int],
) -> tuple[float, int]:
    """Implement the macro ndcg at 10 operation for the supplied inputs."""
    if any(not math.isfinite(score) for score in scores):
        raise CATConfigurationError("MovieLens ranking scores must be finite.")
    rows_by_user: dict[int, list[tuple[float, int, float]]] = defaultdict(list)
    for score, label, user_id, item_id in zip(scores, labels, user_ids, item_ids, strict=True):
        rows_by_user[int(user_id)].append((float(score), int(item_id), float(label)))
    values: list[float] = []
    excluded = 0
    for rows in rows_by_user.values():
        positive_count = sum(1 for _, _, label in rows if label == 1.0)
        if positive_count == 0:
            excluded += 1
            continue
        ranked = sorted(rows, key=lambda row: (-row[0], row[1]))[:10]
        dcg = sum(label / math.log2(rank + 2) for rank, (_, _, label) in enumerate(ranked))
        ideal = sum(1.0 / math.log2(rank + 2) for rank in range(min(10, positive_count)))
        values.append(dcg / ideal)
    if not values:
        raise CATConfigurationError("MovieLens NDCG@10 requires at least one user with positives.")
    return sum(values) / len(values), excluded


def _derive_seed(root_seed: int, domain: str, *counters: int) -> int:
    """Use the repository-wide CAT_SEED ABI for MovieLens stochastic domains."""

    return derive_seed(int(root_seed), domain, *map(int, counters))


def _minimal_config() -> Any:
    """Implement the minimal config operation for the supplied inputs."""
    class _Config:
        """Represent Config state and behaviour."""
        use_case = SimpleNamespace(name=MOVIELENS_USE_CASE_NAME, protocol_id=MOVIELENS_PROTOCOL_ID)
        data = SimpleNamespace(dataset=MOVIELENS_DATASET_NAME, batch_size=256, eval_batch_size=256)
        model = SimpleNamespace(
            name="dlrm_lite",
            input_dim=943,
            output_dim=1682,
            hidden_dims=(64, 128, 64),
            activation="relu",
            bias=True,
        )
        training = SimpleNamespace(
            epochs=100,
            max_steps=0,
            loss="binary_cross_entropy_with_logits",
            update_rule="sgd",
            learning_rate=0.001,
            weight_decay=0.0,
            grad_clip_norm=0.0,
            allow_tf32=False,
            precision=SimpleNamespace(policy="fp32"),
        )
        optimizer = SimpleNamespace(
            rule="sgd",
            learning_rate=0.001,
            weight_decay=0.0,
            grad_clip_norm=0.0,
            momentum=0.0,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            lr_schedule=SimpleNamespace(kind="constant"),
            grad_clip_scope="none",
            weight_decay_mode="none",
            weight_decay_scope="none",
        )
        cat = None

    return _Config()
