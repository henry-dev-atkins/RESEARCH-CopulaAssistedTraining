"""Host-only contracts for vision subsets and held-out producer identity."""

from __future__ import annotations

import json
import random
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cat.common import CATConfigurationError, derive_seed
from experiments import runner
from experiments.config import DataConfig, DataSubsetConfig, load_and_validate_config
from experiments.errors import EvidenceIntegrityError
from experiments.outputs import (
    _finalize_ordinary_status,
    initial_ordinary_status,
    sha256_file,
)
from experiments.workloads import fashion_mnist, mnist
from tests.experiments.test_vision_loaded_data_identity import _prepared


ROOT = Path(__file__).resolve().parents[2]
PRODUCER = ROOT / "configs/test-suite/heldout_linear_mnist/producer/experiment.toml"
STUDENT = ROOT / "configs/test-suite/non_gaussian/student_mnist49/reference_condition/experiment.toml"
ROUTES = (
    "linear_mnist", "heldout_linear_mnist", "mnist_mlp", "mnist_convnet",
    "fashion_linear", "fashion_mlp", "fashion_convnet", "student_mnist49",
)


@contextmanager
def preserve_cpu_rng() -> Iterator[None]:
    """Restore the process CPU generator after the protected operations."""
    saved = torch.random.get_rng_state()
    try:
        yield
    finally:
        torch.random.set_rng_state(saved)


@pytest.fixture(autouse=True)
def isolated_cpu_rng() -> Iterator[None]:
    """Restore CPU RNG after each test and its dependent fixtures."""
    with preserve_cpu_rng():
        yield


class FakeImages:
    """Provide finite split-labelled example IDs without opening real data."""

    def __init__(self, *, root: str, train: bool, transform: Any, download: bool) -> None:
        """Keep the requested split and require disabled downloads."""
        del root, transform
        assert download is False
        self.train = train
        self.data = torch.zeros((len(self), 28, 28), dtype=torch.uint8)
        self.targets = torch.zeros(len(self), dtype=torch.int64)

    def __len__(self) -> int:
        """Return finite source split size."""
        return 60000 if self.train else 10000

    def __getitem__(self, index: int) -> tuple[int, int]:
        """Return the original source index and split label."""
        return index, int(not self.train)


@pytest.fixture
def fake_vision(monkeypatch: pytest.MonkeyPatch, isolated_cpu_rng: None) -> None:
    """Replace dataset construction without importing or downloading torchvision."""
    del isolated_cpu_rng
    module = SimpleNamespace(
        datasets=SimpleNamespace(MNIST=FakeImages, FashionMNIST=FakeImages),
        transforms=SimpleNamespace(ToTensor=lambda: None),
    )
    monkeypatch.setitem(sys.modules, "torchvision", module)


def route_config(route: str, tmp_path: Path, *, seed: int = 0, subset: DataSubsetConfig | None = None) -> Any:
    """Construct the requested real loader config with a temporary manifest."""
    manifest = tmp_path / "manifest.json"
    if route == "student_mnist49":
        config = load_and_validate_config(STUDENT)
        return replace(config, experiment=replace(config.experiment, seed=seed),
                       data=replace(config.data, root=str(tmp_path), prepared_manifest=str(manifest),
                                    num_workers=0, pin_memory=False, subset=subset))
    dataset = "FashionMNIST" if route.startswith("fashion_") else "MNIST"
    return SimpleNamespace(
        experiment=SimpleNamespace(seed=seed),
        use_case=SimpleNamespace(name=route, protocol_id=mnist.VISION_PROTOCOLS[route]),
        data=DataConfig(dataset=dataset, root=str(tmp_path), prepared_manifest=str(manifest),
                        batch_size=256, eval_batch_size=256, num_workers=0, pin_memory=False,
                        subset=subset),
    )


@pytest.fixture(scope="module")
def prepared_roots(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """Share immutable canonical or count-negative IDX inputs."""
    roots: dict[tuple[str, int], tuple[Path, dict[str, Any]]] = {}

    def get(route: str, train_count: int = 60000) -> tuple[Path, dict[str, Any]]:
        name = "FashionMNIST" if route.startswith("fashion_") else "MNIST"
        key = (name, train_count)
        if key not in roots:
            root = tmp_path_factory.mktemp("subset_data")
            roots[key] = (root, _prepared(root, name, train_count=train_count))
        return roots[key]

    return get


def build_loaders(route: str, config: Any) -> tuple[Any, Any]:
    """Call the public data builder for one vision route."""
    if route == "student_mnist49":
        return mnist.build_student_mnist49_data(config)
    if route.startswith("fashion_"):
        return fashion_mnist.build_fashion_mnist_data(config)
    return mnist.build_mnist_data(config)


def expected_indices(seed: int, domain: str, total: int, count: int) -> list[int]:
    """Independently calculate the specified deterministic subset permutation."""
    indices = list(range(total))
    random.Random(derive_seed(seed, f"data_subset:{domain}")).shuffle(indices)
    return indices[:count]


def batches(loader: Any) -> list[list[int]]:
    """Collect CPU example IDs in their actual loader batch order."""
    return [values.tolist() for values, _ in loader]


@pytest.mark.parametrize("raise_sentinel", [False, True])
def test_cpu_rng_is_restored_after_loader_iteration(raise_sentinel: bool) -> None:
    """Restore CPU RNG after normal and exceptional finite loader iteration."""
    class BoundedImages(FakeImages):
        """Provide the original two-batch RNG control."""

        def __len__(self) -> int:
            """Return the bounded control size."""
            return 400

    original = torch.random.get_rng_state()
    sentinel = RuntimeError("loader sentinel")
    loader = torch.utils.data.DataLoader(
        BoundedImages(root="", train=False, transform=None, download=False),
        batch_size=256, num_workers=0,
    )
    try:
        if raise_sentinel:
            with pytest.raises(RuntimeError) as caught:
                with preserve_cpu_rng():
                    assert len(batches(loader)) == 2
                    assert not torch.equal(torch.random.get_rng_state(), original)
                    raise sentinel
            assert caught.value is sentinel
        else:
            with preserve_cpu_rng():
                assert len(batches(loader)) == 2
                assert not torch.equal(torch.random.get_rng_state(), original)
        assert torch.equal(torch.random.get_rng_state(), original)
    finally:
        torch.random.set_rng_state(original)


@pytest.mark.parametrize("route", ROUTES)
def test_vision_routes_select_both_seeded_subsets(route: str, prepared_roots: Any, fake_vision: None) -> None:
    """Each actual route exposes its deterministic split members and short batches."""
    subset = DataSubsetConfig(257, 257, "first_after_seeded_shuffle")
    tmp_path, _ = prepared_roots(route)
    config = route_config(route, tmp_path, seed=7, subset=subset)
    train, evaluation = build_loaders(route, config)
    domain = "fashion_mnist" if route.startswith("fashion_") else "mnist"
    expected_train = expected_indices(7, f"{domain}_train", 60000, 257)
    expected_eval = expected_indices(7, f"{domain}_validation", 10000, 257)
    assert list(train.dataset.indices) == expected_train
    assert list(evaluation.dataset.indices) == expected_eval
    first, second = batches(train), batches(train)
    assert [len(batch) for batch in first] == [256, 1]
    assert sorted(sum(first, [])) == sorted(expected_train)
    assert sorted(sum(second, [])) == sorted(expected_train)
    assert batches(evaluation) == [expected_eval[:256], expected_eval[256:]]
    repeat, _ = build_loaders(route, config)
    repeat_first, repeat_second = batches(repeat), batches(repeat)
    assert repeat_first == first
    assert repeat_second == second
    changed, _ = build_loaders(route, route_config(route, tmp_path, seed=8, subset=subset))
    assert list(changed.dataset.indices) == expected_indices(8, f"{domain}_train", 60000, 257)
    assert list(changed.dataset.indices) != expected_train


@pytest.mark.parametrize("route", ROUTES)
def test_vision_full_dataset_is_unchanged(route: str, prepared_roots: Any, fake_vision: None) -> None:
    """An absent subset retains the canonical dataset and loader order."""
    tmp_path, _ = prepared_roots(route)
    config = route_config(route, tmp_path)
    train, evaluation = build_loaders(route, config)
    repeated, _ = build_loaders(route, config)
    assert isinstance(train.dataset, FakeImages)
    assert isinstance(evaluation.dataset, FakeImages)
    assert len(train.dataset) == 60000 and len(evaluation.dataset) == 10000
    assert batches(train) == batches(repeated)
    assert batches(evaluation) == [list(range(start, min(start + 256, 10000)))
                                   for start in range(0, 10000, 256)]


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("subset,reason", [
    (DataSubsetConfig(60001, 257, "first_after_seeded_shuffle"), "data.subset.train_examples"),
    (DataSubsetConfig(257, 10001, "first_after_seeded_shuffle"), "data.subset.val_examples"),
    (DataSubsetConfig(257, 257, "invalid"), "data.subset.selection"),
])
def test_vision_rejects_invalid_subset(route: str, subset: DataSubsetConfig, reason: str, prepared_roots: Any, fake_vision: None) -> None:
    """Invalid subsets fail at the actual loader boundary."""
    tmp_path, _ = prepared_roots(route)
    with pytest.raises(CATConfigurationError) as caught:
        build_loaders(route, route_config(route, tmp_path, subset=subset))
    assert reason in str(caught.value)


@pytest.mark.parametrize("subset", [None, DataSubsetConfig(257, 257, "first_after_seeded_shuffle")])
def test_heldout_dataset_matches_producer(subset: DataSubsetConfig | None, prepared_roots: Any, fake_vision: None) -> None:
    """The consumer reconstructs exactly the producer's train members."""
    tmp_path, _ = prepared_roots("heldout_linear_mnist")
    config = route_config("heldout_linear_mnist", tmp_path, seed=7, subset=subset)
    train, _ = build_loaders("heldout_linear_mnist", config)
    consumer = mnist._mnist_train_dataset(config, vision_raw_data_identity=train.vision_raw_data_identity)
    if subset is None:
        assert isinstance(train.dataset, FakeImages) and isinstance(consumer, FakeImages)
        assert len(train.dataset) == len(consumer) == 60000
        assert [train.dataset[index][0] for index in range(60000)] == list(range(60000))
        assert [consumer[index][0] for index in range(60000)] == list(range(60000))
    else:
        expected = expected_indices(7, "mnist_train", 60000, 257)
        assert list(train.dataset.indices) == list(consumer.indices) == expected


@pytest.mark.parametrize("count", [59999, 60001])
@pytest.mark.parametrize("bounded", [False, True])
def test_heldout_consumer_rejects_wrong_source_count(
        count: int, bounded: bool, prepared_roots: Any, monkeypatch: pytest.MonkeyPatch,
        fake_vision: None,
        ) -> None:
    """Reject a noncanonical source before constructing a consumer subset."""
    subset = DataSubsetConfig(257, 257, "first_after_seeded_shuffle") if bounded else None
    tmp_path, identity = prepared_roots("heldout_linear_mnist", count)
    config = route_config("heldout_linear_mnist", tmp_path, subset=subset)
    monkeypatch.setattr(FakeImages, "__len__", lambda self: count)
    calls: list[str] = []
    original_subset = torch.utils.data.Subset

    def record_subset(*args: Any, **kwargs: Any) -> Any:
        """Record subset construction and preserve its original behaviour."""
        calls.append("subset")
        return original_subset(*args, **kwargs)

    monkeypatch.setattr(torch.utils.data, "Subset", record_subset)
    with pytest.raises(EvidenceIntegrityError, match="^heldout snapshot mismatch$") as caught:
        mnist._mnist_train_dataset(config, vision_raw_data_identity=identity)
    cause = caught.value.__cause__
    assert isinstance(cause, CATConfigurationError)
    assert all(value in str(cause) for value in ("MNIST", "train", "60000", str(count)))
    assert calls == []


@pytest.mark.parametrize("stream,draw", [(0, 0), (1, 256)])
def test_heldout_draw_uses_producer_batch_and_stream(stream: int, draw: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """The actual draw uses the specified CPU permutation and full batch."""
    seen: list[int] = []

    class Images:
        """Track source IDs consumed by a held-out gradient."""
        def __len__(self) -> int:
            """Return the finite dataset size."""
            return 300

        def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
            """Return a CPU example and record its index."""
            seen.append(index)
            return torch.tensor([float(index)]), index % 2

    original_to = torch.Tensor.to
    original_tensor = torch.tensor

    def cpu_to(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Keep the requested diagnostic tensor on CPU."""
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return original_to(tensor, *args, **kwargs)

    def cpu_tensor(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Keep the requested target tensor on CPU."""
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return original_tensor(*args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", cpu_to)
    monkeypatch.setattr(torch, "tensor", cpu_tensor)
    monkeypatch.setattr(mnist, "_flatten_current_grads", lambda model, geometry: torch.zeros(1))
    class Model:
        """Compute finite logits without random initialisation."""
        def zero_grad(self, *, set_to_none: bool) -> None:
            """Accept the gradient reset requested by the helper."""
            assert set_to_none

        def __call__(self, inputs: torch.Tensor) -> torch.Tensor:
            """Return differentiable CPU logits for the examples."""
            return torch.cat((inputs, -inputs), dim=1).requires_grad_()

    model = Model()
    seed = derive_seed(7, "heldout_minibatch", stream, draw)
    expected = torch.randperm(300, generator=torch.Generator().manual_seed(seed))[:256].tolist()
    mnist._heldout_full_gradient(model, None, Images(), batch_size=256, draw_seed=seed)
    assert seen == expected
    assert len(set(seen)) == 256
    assert derive_seed(7, "heldout_minibatch", 0, 0) != derive_seed(7, "heldout_minibatch", 1, 256)


def test_heldout_rejects_dataset_smaller_than_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """A short producer subset cannot silently create a smaller held-out draw."""
    reads: list[int] = []

    class SmallDataset:
        """Provide finite examples and record premature reads."""
        def __len__(self) -> int:
            """Report fewer members than the producer batch."""
            return 2

        def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
            """Return a finite example and record its index."""
            reads.append(index)
            return torch.tensor([float(index)]), 0

    original_to, original_tensor = torch.Tensor.to, torch.tensor

    def cpu_to(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Keep any device transfer on CPU if the size guard is missing."""
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return original_to(tensor, *args, **kwargs)

    def cpu_tensor(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Keep any target allocation on CPU if the size guard is missing."""
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return original_tensor(*args, **kwargs)

    class Model:
        """Provide a finite CPU model if the size guard is missing."""
        def zero_grad(self, *, set_to_none: bool) -> None:
            """Accept a gradient reset."""
            assert set_to_none

        def __call__(self, inputs: torch.Tensor) -> torch.Tensor:
            """Return differentiable logits."""
            return torch.cat((inputs, -inputs), dim=1).requires_grad_()

    monkeypatch.setattr(torch.Tensor, "to", cpu_to)
    monkeypatch.setattr(torch, "tensor", cpu_tensor)
    monkeypatch.setattr(mnist, "_flatten_current_grads", lambda model, geometry: torch.zeros(1))
    with pytest.raises(CATConfigurationError):
        mnist._heldout_full_gradient(Model(), None, SmallDataset(), batch_size=3, draw_seed=1)
    assert reads == []


@pytest.mark.parametrize("stop_at_holdout", [True, False])
def test_public_heldout_caller_derives_work_and_holdout_seeds(
        stop_at_holdout: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """Observe the real caller's W/H seeds without process seeding or CUDA work."""
    snapshot_path = tmp_path / "snapshot.pt"
    snapshot_path.write_bytes(b"snapshot")
    producer_config = SimpleNamespace(data=SimpleNamespace(batch_size=256))
    dataset = object()
    calls: list[tuple[Any, int, int]] = []
    seeded: list[Any] = []
    model_calls: list[str] = []
    sentinel = RuntimeError("first holdout")

    class Model:
        """Record only the setup operations on the fake model."""
        def cuda(self) -> Any:
            """Return this CPU-only model."""
            model_calls.append("cuda")
            return self

        def load_state_dict(self, state: Any) -> None:
            """Record loading the supplied fake snapshot."""
            assert state == {}
            model_calls.append("load")

        def eval(self) -> None:
            """Record evaluation mode."""
            model_calls.append("eval")

    def gradient(model: Any, geometry: Any, selected: Any, *, batch_size: int, draw_seed: int) -> torch.Tensor:
        """Record each caller-derived draw and optionally stop at the first H draw."""
        calls.append((selected, batch_size, draw_seed))
        if stop_at_holdout and len(calls) == 257:
            raise sentinel
        return torch.tensor([1.0, 2.0])

    config = SimpleNamespace(
        use_case=SimpleNamespace(name="heldout_linear_mnist", protocol_id="heldout_linear_mnist"),
        experiment=SimpleNamespace(seed=7),
        diagnostic=SimpleNamespace(heldout_gradient=SimpleNamespace(
            work_gradient_count=256, holdout_gradient_count=256, snapshot_epoch=1,
            estimator="none", active_ratio=0.5,
        )),
    )
    producer = {"config": producer_config, "vision_raw_data_identity": object(),
                "snapshot": {"model_state_dict": {}, "model_state_sha256": "model"},
                "provenance": {"source_config": "source", "resolved_toml_sha256": "resolved"},
                "snapshot_entry": {"sha256": "snapshot"}}
    active = {"active_indices": [0], "sha256": "active"}
    original_arange, original_empty, original_tensor = torch.arange, torch.empty, torch.tensor

    def cpu_allocation(factory: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Redirect only explicit CUDA allocations to CPU."""
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return factory(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mnist, "_load_and_verify_producer", lambda config, path, index, digest: producer)
    monkeypatch.setattr(mnist, "_seed_process", lambda config: seeded.append(config))
    monkeypatch.setattr(mnist, "MNISTLinear", Model)
    monkeypatch.setattr(mnist, "_build_linear_geometry", lambda model, config: SimpleNamespace(total_coordinates=2))
    monkeypatch.setattr(mnist, "_heldout_active_set", lambda geometry: active)
    monkeypatch.setattr(mnist, "_heldout_estimator", lambda config, dimension: None)
    monkeypatch.setattr(mnist, "_heldout_capacity_index_buffers", lambda *args, **kwargs: (
        torch.tensor([0]), torch.tensor(1), torch.tensor([1]), torch.tensor(1),
        torch.tensor([0]), torch.tensor([1]),
    ))
    def consumer_dataset(config: Any, *, vision_raw_data_identity: Any) -> Any:
        assert config is producer_config
        assert vision_raw_data_identity is producer["vision_raw_data_identity"]
        return dataset
    monkeypatch.setattr(mnist, "_mnist_train_dataset", consumer_dataset)
    monkeypatch.setattr(mnist, "_heldout_full_gradient", gradient)
    monkeypatch.setattr(torch, "arange", lambda *args, **kwargs: cpu_allocation(original_arange, *args, **kwargs))
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: cpu_allocation(original_empty, *args, **kwargs))
    monkeypatch.setattr(torch, "tensor", lambda *args, **kwargs: cpu_allocation(original_tensor, *args, **kwargs))
    if stop_at_holdout:
        with pytest.raises(RuntimeError) as caught:
            mnist.evaluate_heldout_linear_mnist(config, str(snapshot_path), str(tmp_path / "index.json"), "a" * 64)
        assert caught.value is sentinel
    else:
        result = mnist.evaluate_heldout_linear_mnist(config, str(snapshot_path), str(tmp_path / "index.json"), "a" * 64)
        assert len(result["truth_rows"]) == 256
    assert seeded == [producer_config]
    assert model_calls == ["cuda", "load", "eval"]
    expected = [derive_seed(7, "heldout_minibatch", 0, draw) for draw in range(256)]
    expected += [derive_seed(7, "heldout_minibatch", 1, draw)
                 for draw in range(256, 257 if stop_at_holdout else 512)]
    assert calls == [(dataset, 256, seed) for seed in expected]


def producer_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, subset: bool, seed: int = 0,
                      valid_idx: bool = False) -> tuple[Any, dict[str, str], Path, dict[str, Any]]:
    """Create a temporary producer package with real binding and digest fields."""
    producer = tmp_path / "producer"
    snapshot = producer / "snapshots" / "epoch_001.pt"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(b"host-only-snapshot")
    manifest = tmp_path / "manifest.json"
    raw_paths = [f"MNIST/raw/{name}" for name in ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
                 "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")]
    if valid_idx:
        _prepared(tmp_path, "MNIST")
    else:
        for relative in raw_paths:
            path = tmp_path / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(relative.encode())
    raw_digests = {path: sha256_file(tmp_path / path) for path in raw_paths}
    (tmp_path / "MNIST/provenance.json").write_text(json.dumps({"dataset": "mnist", "downloaded_file_digests": raw_digests}), encoding="utf-8")
    paths = raw_paths + ["MNIST/provenance.json"]
    manifest.write_text(json.dumps({"format_version": "cat_prepared_data_v1", "datasets": [{"name": "mnist", "revision": "torchvision-mnist-test", "relative_paths": paths, "sha256": {path: sha256_file(tmp_path / path) for path in paths}}]}), encoding="utf-8")
    text = PRODUCER.read_text(encoding="utf-8")
    manifest_relative = manifest.resolve().relative_to(ROOT).as_posix()
    root_relative = tmp_path.resolve().relative_to(ROOT).as_posix()
    text = text.replace('prepared_manifest = "data/manifest.json"', f'prepared_manifest = "{manifest_relative}"')
    text = text.replace('root = "data"', f'root = "{root_relative}"')
    text = text.replace("num_workers = 4", "num_workers = 0").replace("pin_memory = true", "pin_memory = false")
    text = text.replace("seed = 0", f"seed = {seed}")
    if subset:
        text += '\n[data.subset]\ntrain_examples = 257\nval_examples = 257\nselection = "first_after_seeded_shuffle"\n'
    resolved = producer / "resolved.toml"
    resolved.write_text(text, encoding="utf-8")
    digest = sha256_file(resolved)
    state: dict[str, Any] = {"linear.weight": torch.zeros((10, 784)), "linear.bias": torch.zeros(10)}
    model_digest = mnist._model_state_sha256(state)
    steps = 2 if subset else 235
    payload = {"format": "cat_heldout_model_snapshot", "producer_seed": seed, "snapshot_epoch": 1,
               "completed_optimizer_steps": steps, "producer_resolved_toml_sha256": digest,
               "model_state_sha256": model_digest, "model_state_dict": state}
    source = "configs/test-suite/heldout_linear_mnist/producer/experiment.toml"
    (producer / "provenance.json").write_text(json.dumps({"source_config": source, "resolved_toml_sha256": digest, "seed": seed, "execution_identity": {"prepared_data_manifest_sha256": sha256_file(manifest)}, "downloaded_file_digests": raw_digests, "vision_raw_data_identity": {"dataset": "MNIST", "manifest_sha256": sha256_file(manifest), "raw_sha256": dict(raw_digests)}}), encoding="utf-8")
    index = snapshot.parent / "index.json"
    index.write_text(json.dumps({"format_version": "cat_heldout_snapshot_index_v1", "producer_seed": seed,
                                 "source_config": source, "resolved_toml_sha256": digest,
                                 "snapshots": [{"snapshot_epoch": 1, "completed_optimizer_steps": steps,
                                                "path": "snapshots/epoch_001.pt", "byte_length": snapshot.stat().st_size,
                                                "sha256": sha256_file(snapshot), "model_state_sha256": model_digest}]}), encoding="utf-8")
    provenance_path = producer / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance["heldout_snapshot_index"] = {"path": "snapshots/index.json", "sha256": sha256_file(index)}
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
    _finalize_ordinary_status(producer, initial_ordinary_status(), state="completed", completed_global_step=10 * steps - 1)
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    config = SimpleNamespace(experiment=SimpleNamespace(seed=seed),
                             diagnostic=SimpleNamespace(heldout_gradient=SimpleNamespace(snapshot_epoch=1)))
    binding = {"path": index.relative_to(tmp_path).as_posix(), "sha256": sha256_file(index),
               "producer_resolved_toml_sha256": digest}
    return config, binding, snapshot, payload


@pytest.mark.parametrize("subset", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bound_producer_reconstructs_dataset(subset: bool, seed: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_vision: None) -> None:
    """Public binding and producer verification feed the same selected dataset."""
    config, binding, snapshot, payload = producer_evidence(tmp_path, monkeypatch, subset=subset, seed=seed,
                                                           valid_idx=True)
    monkeypatch.setattr(torch, "load", lambda path, **kwargs: payload)
    bound = runner._heldout_snapshot_binding(config, {"producer_snapshot_index": binding})
    assert bound == snapshot
    verified = mnist._load_and_verify_producer(config, bound, tmp_path / binding["path"], binding["sha256"])
    producer, _ = mnist.build_mnist_data(verified["config"])
    consumer = mnist._mnist_train_dataset(verified["config"], vision_raw_data_identity=verified["vision_raw_data_identity"])
    if subset:
        expected = expected_indices(seed, "mnist_train", 60000, 257)
        assert list(producer.dataset.indices) == list(consumer.indices) == expected
        assert [producer.dataset[index][0] for index in range(257)] == expected
        assert [consumer[index][0] for index in range(257)] == expected
    else:
        assert isinstance(producer.dataset, FakeImages) and isinstance(consumer, FakeImages)
        assert len(producer.dataset) == len(consumer) == 60000
        assert [producer.dataset[index][0] for index in range(60000)] == list(range(60000))
        assert [consumer[index][0] for index in range(60000)] == list(range(60000))


@pytest.mark.parametrize("subset", [False, True])
def test_bound_producer_rejects_wrong_consumer_source_count(
        subset: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_vision: None,
        ) -> None:
    """A verified producer cannot excuse a noncanonical consumer source."""
    config, binding, snapshot, payload = producer_evidence(tmp_path, monkeypatch, subset=subset, valid_idx=True)
    monkeypatch.setattr(torch, "load", lambda path, **kwargs: payload)
    bound = runner._heldout_snapshot_binding(config, {"producer_snapshot_index": binding})
    assert bound == snapshot
    verified = mnist._load_and_verify_producer(config, bound, tmp_path / binding["path"], binding["sha256"])
    monkeypatch.setattr(FakeImages, "__len__", lambda self: 59999)
    calls: list[str] = []
    original_subset = torch.utils.data.Subset

    def record_subset(*args: Any, **kwargs: Any) -> Any:
        """Record subset construction and preserve its original behaviour."""
        calls.append("subset")
        return original_subset(*args, **kwargs)

    monkeypatch.setattr(torch.utils.data, "Subset", record_subset)
    with pytest.raises(EvidenceIntegrityError, match="^heldout snapshot mismatch$") as caught:
        mnist._mnist_train_dataset(verified["config"], vision_raw_data_identity=verified["vision_raw_data_identity"])
    cause = caught.value.__cause__
    assert isinstance(cause, CATConfigurationError)
    assert all(value in str(cause) for value in ("MNIST", "train", "60000", "59999"))
    assert calls == []


@pytest.mark.parametrize("damage", ["index_hash", "resolved_hash", "subset", "seed"])
def test_bound_producer_rejects_bad_identity_before_loading(damage: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject bad supplied or changed identity before loading snapshot or dataset."""
    config, binding, snapshot, _ = producer_evidence(tmp_path, monkeypatch, subset=True)
    if damage == "index_hash":
        binding["sha256"] = "0" * 64
    elif damage == "resolved_hash":
        binding["producer_resolved_toml_sha256"] = "0" * 64
    else:
        resolved = snapshot.parent.parent / "resolved.toml"
        text = resolved.read_text(encoding="utf-8")
        text = text.replace("train_examples = 257", "train_examples = 258") if damage == "subset" else text.replace("seed = 0", "seed = 1")
        resolved.write_text(text, encoding="utf-8")
    def forbidden(*args: Any, **kwargs: Any) -> None:
        """Reject snapshot loading and dataset construction after bad binding."""
        raise AssertionError("unexpected load or dataset access")
    monkeypatch.setattr(torch, "load", forbidden)
    monkeypatch.setattr(mnist, "_mnist_train_dataset", forbidden)
    with pytest.raises(EvidenceIntegrityError, match="heldout snapshot mismatch"):
        path = runner._heldout_snapshot_binding(config, {"producer_snapshot_index": binding})
        verified = mnist._load_and_verify_producer(config, path, tmp_path / binding["path"], binding["sha256"])
        mnist._mnist_train_dataset(verified["config"], vision_raw_data_identity=verified["vision_raw_data_identity"])


def test_bound_producer_rejects_inner_snapshot_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A valid outer binding cannot hide a mismatched snapshot payload."""
    config, binding, _, payload = producer_evidence(tmp_path, monkeypatch, subset=True)
    payload["completed_optimizer_steps"] = 3
    monkeypatch.setattr(torch, "load", lambda path, **kwargs: payload)
    bound = runner._heldout_snapshot_binding(config, {"producer_snapshot_index": binding})
    with pytest.raises(EvidenceIntegrityError, match="heldout snapshot mismatch"):
        mnist._load_and_verify_producer(config, bound, tmp_path / binding["path"], binding["sha256"])


@pytest.mark.parametrize("damage", ["missing", "mismatch", "bool", "float", "string"])
def test_bound_producer_rejects_missing_or_mismatched_snapshot_seed(
    damage: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject invalid embedded seeds before model or dataset construction."""
    config, binding, _, payload = producer_evidence(tmp_path, monkeypatch, subset=True, seed=0)
    if damage == "missing":
        del payload["producer_seed"]
    else:
        payload["producer_seed"] = {"mismatch": 1, "bool": False, "float": 0.0, "string": "0"}[damage]

    def forbidden(*args: Any, **kwargs: Any) -> None:
        """Fail if rejected evidence reaches model or dataset construction."""
        raise AssertionError("unexpected model or dataset construction")

    monkeypatch.setattr(torch, "load", lambda path, **kwargs: payload)
    monkeypatch.setattr(mnist, "MNISTLinear", forbidden)
    monkeypatch.setattr(mnist, "_mnist_train_dataset", forbidden)
    bound = runner._heldout_snapshot_binding(config, {"producer_snapshot_index": binding})
    with pytest.raises(EvidenceIntegrityError, match="heldout snapshot mismatch"):
        verified = mnist._load_and_verify_producer(config, bound, tmp_path / binding["path"], binding["sha256"])
        mnist.MNISTLinear()
        mnist._mnist_train_dataset(verified["config"], vision_raw_data_identity=verified["vision_raw_data_identity"])
