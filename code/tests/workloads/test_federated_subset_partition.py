"""Host checks for federated subset ownership and round boundaries."""

import copy
import random
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import pytest
import torch

from cat.common import CATConfigurationError, derive_seed
from experiments.workloads import federated
from experiments.workloads._subset import subset_indices


class _Dataset:
    def __len__(self):
        return 50_000

    def __getitem__(self, index):
        return torch.tensor(index), index


def _loader(ids, epochs=1):
    return federated._FederatedEpochLoader(
        dataset=_Dataset(), transform=lambda image, **kwargs: image,
        example_ids=ids, batch_size=128, root_seed=17, epochs=epochs,
    )


def _config(max_steps, epochs=1):
    return SimpleNamespace(training=SimpleNamespace(max_steps=max_steps, epochs=epochs))


def test_shuffled_subset_membership_and_evaluation(tmp_path, monkeypatch):
    manifest = tmp_path / "prepared.json"
    manifest.write_text("{}", encoding="utf-8")
    data = SimpleNamespace(root=str(tmp_path), prepared_manifest=str(manifest), batch_size=128,
                           eval_batch_size=128, num_workers=0, pin_memory=False,
                           subset=SimpleNamespace(selection="first_after_seeded_shuffle",
                                                  train_examples=516, val_examples=257))
    class Dataset(_Dataset):
        def __init__(self, *, train, download, **kwargs):
            assert download is False
            self.train = train

        def __len__(self):
            return 50_000 if self.train else 10_000

    torchvision = ModuleType("torchvision")
    torchvision.datasets = SimpleNamespace(CIFAR10=Dataset)
    torchvision.transforms = SimpleNamespace(Compose=lambda value: value, ToTensor=lambda: None,
                                              Normalize=lambda *args: None)
    monkeypatch.setitem(sys.modules, "torchvision", torchvision)
    monkeypatch.setattr(federated, "_verify_cifar_raw_data", lambda *args, **kwargs: {"fixture": True})
    monkeypatch.setattr(federated, "_SeededCIFAR10TrainTransform",
                        lambda seed: lambda image, **kwargs: image)
    config = SimpleNamespace(data=data, training=SimpleNamespace(max_steps=1, epochs=1),
                             experiment=SimpleNamespace(seed=17))
    loader, evaluation_loader = federated._build_federated_data(config)
    selected = subset_indices(data, "train_examples", 50_000, root_seed=17,
                              domain="federated_cifar10_train")
    evaluation = subset_indices(data, "val_examples", 10_000, root_seed=17,
                                domain="federated_cifar10_validation")
    expected_train = list(range(50_000))
    expected_eval = list(range(10_000))
    random.Random(derive_seed(17, "data_subset:federated_cifar10_train")).shuffle(expected_train)
    random.Random(derive_seed(17, "data_subset:federated_cifar10_validation")).shuffle(expected_eval)
    assert tuple(selected) == tuple(expected_train[:516])
    assert tuple(evaluation) == tuple(expected_eval[:257])
    assert loader.example_ids == tuple(selected)
    assert tuple(evaluation_loader.dataset.indices) == tuple(evaluation)
    batches = list(loader)
    assert sorted(i for batch in batches for i in batch.example_ids) == sorted(selected)
    assert all(i % 4 == batch.client_id for batch in batches for i in batch.example_ids)


def test_unequal_rounds_and_empty_clients():
    ids = tuple(range(0, 4 * 4097, 4)) + (1, 5, 2)
    batches = list(_loader(ids))
    assert [sum(batch.client_id == c for batch in batches) for c in range(4)] == [33, 1, 1, 0]
    assert [i + 1 for i, batch in enumerate(batches) if batch.barrier_after] == [34, 35]
    assert batches[-1].client_id == 0 and batches[-1].epoch_end_barrier
    assert all(i % 4 == batch.client_id for batch in batches for i in batch.example_ids)


def test_two_epoch_local_ordinals_and_barriers():
    ids = tuple(range(0, 4 * 129, 4)) + (1,)
    loader = _loader(ids, epochs=2)
    epochs = [list(loader), list(loader)]
    assert [[batch.local_successful_step for batch in epoch if batch.client_id == 0]
            for epoch in epochs] == [[0, 1], [2, 3]]
    assert [[batch.local_successful_step for batch in epoch if batch.client_id == 1]
            for epoch in epochs] == [[0], [1]]
    assert [[batch.round_id for batch in epoch if batch.barrier_after]
            for epoch in epochs] == [[0], [1]]


def test_barrier_horizon_and_snapshot_schedule():
    ids = tuple(range(0, 4 * 4097, 4)) + (1, 5, 2)
    loader = _loader(ids, epochs=2)
    assert len(loader) == 35
    federated._validate_shortened_federated_horizon(_config(34, 2), loader)
    assert federated._federated_snapshot_schedule(_config(70, 2), loader) == {
        34: "round_0", 35: "round_1", 69: "round_2", 70: "round_3",
    }
    with pytest.raises(CATConfigurationError, match="barrier"):
        federated._validate_shortened_federated_horizon(_config(33, 2), loader)


def test_full_reference_order():
    batches = list(_loader(tuple(range(50_000))))
    assert [i + 1 for i, batch in enumerate(batches) if batch.barrier_after] == [128, 256, 384, 392]
    for client in range(4):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(derive_seed(17, "federated_client_order", client, 0))
        ids = torch.arange(client, 50_000, 4)
        expected = ids[torch.randperm(len(ids), generator=generator)].tolist()
        actual = [i for batch in batches if batch.client_id == client for i in batch.example_ids]
        assert actual == expected


def test_partial_cat_warmup_threshold(monkeypatch):
    loader = _loader(tuple(range(0, 4 * 3968, 4)) + (1, 2, 3, 5))
    config = _config(32)
    config.cat = SimpleNamespace(active_ratio=0.1, warmup_steps=32)
    monkeypatch.setattr(federated, "_require_federated_config", lambda config: None)
    monkeypatch.setattr(federated, "require_cuda_config", lambda *args: None)
    monkeypatch.setattr(federated, "build_federated_partitions", lambda config: None)
    monkeypatch.setattr(federated, "_build_federated_data", lambda config: (loader, None))
    monkeypatch.setattr(federated, "_federated_snapshot_schedule",
                        lambda *args: pytest.fail("warmup validation was not reached"))
    with pytest.raises(CATConfigurationError, match="warmup"):
        federated.build_federated_workload(config)


@pytest.mark.parametrize("ids", [(0, 0, 1, 2), (-1, 1, 2, 3), (0, 1, 2, 50_000)])
def test_duplicate_or_out_of_range_ids_rejected(ids):
    with pytest.raises(CATConfigurationError):
        _loader(ids)


def _barrier_fixture(monkeypatch, empty_clients, failure=None):
    """Use real coordinator and wire accounting with substituted device operations."""
    model = torch.nn.BatchNorm1d(1)
    shadows = {client: torch.nn.BatchNorm1d(1) for client in range(4)}
    calls = []

    class Stream:
        def wait_stream(self, other):
            calls.append("wait")

        def synchronize(self):
            calls.append("join")

    class Owner:
        def __init__(self, client):
            self.client = client

        def _check_replay_device_failure(self, step):
            calls.append(("check", self.client, step))
            if self.client == 1 and failure is not None:
                raise failure

        def report(self):
            return {
                "completed_global_step": 0,
                "first_failed_step": -1,
                "runtime_error": None,
                "estimator_error": None,
            }

    owners = {client: Owner(client) for client in range(4)}
    stream = Stream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda **kwargs: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda value: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(federated, "replay_exact_updates",
                        lambda owner, messages, **kwargs: calls.append(("replay", owner.client)))
    coordinator = federated._FederatedCoordinator(
        config=SimpleNamespace(), model=model, shadow_model=shadows[0],
        runtime=SimpleNamespace(), server_estimator=None, optimiser=None,
        shadow_optimiser=None, live_applier=None, shadow_step=owners[0],
        shadow_steps=owners, shadow_models=shadows, planned_optimizer_steps=3,
    )
    coordinator.live_steps = owners
    coordinator._replay_streams = {client: Stream() for client in range(4)}
    coordinator.current_round = 0
    batch = federated.FederatedBatch(
        inputs=torch.empty(0), targets=torch.empty(0, dtype=torch.int64), example_ids=(1, 5),
        client_id=1, round_id=0, local_successful_step=0, epoch=0,
        client_start=True, client_end=True, barrier_after=True, epoch_end_barrier=True,
    )
    coordinator.current_batch = batch
    coordinator._client_examples = {0: 1, 1: 2, 2: 0, 3: 0}
    coordinator._client_parameters = {}
    coordinator._client_buffers = {}
    coordinator._pending_shadow_messages = {}
    for client in range(4):
        with torch.no_grad():
            shadows[client].weight.fill_(client + 1 if client < 2 else 1)
        coordinator._client_parameters[client] = federated._flat_parameters(shadows[client])
        coordinator._client_buffers[client] = {
            "running_mean": torch.tensor([float(client + 1 if client < 2 else 0)]),
            "running_var": torch.tensor([1.0]),
            "num_batches_tracked": torch.tensor(6 + (client + 1 if client < 2 else 0)),
        }
        if client not in empty_clients:
            coordinator._pending_shadow_messages[client] = [{
                "local_step": 0,
                "capture": SimpleNamespace(
                    local_step=0, full_flag=torch.tensor(1, dtype=torch.uint8),
                    count=torch.tensor(1), indices=torch.tensor([0], dtype=torch.uint32),
                    full_indices=torch.tensor([0], dtype=torch.uint32), values=torch.tensor([1.0]),
                ),
            }]
    return coordinator, batch, calls


def test_empty_client_replay_and_bn_frames(monkeypatch):
    coordinator, batch, calls = _barrier_fixture(monkeypatch, {2, 3})
    coordinator._commit_barrier(batch)
    assert [(row["client_id"], row["local_step"], row["client_local_prefix"])
            for row in coordinator.replay_parameter_digests] == [(0, 0, 1), (1, 0, 1), (2, None, 0), (3, None, 0)]
    assert all(row["round_id"] == 0 and row["equal"] is True
               and row["client_parameter_sha256"] == row["replay_parameter_sha256"]
               for row in coordinator.replay_parameter_digests)
    assert {call[1] for call in calls if isinstance(call, tuple) and call[0] == "replay"} == {0, 1}
    assert "join" in calls
    torch.testing.assert_close(coordinator.model.weight, torch.tensor([5 / 3]))
    torch.testing.assert_close(coordinator.model.running_mean, torch.tensor([5 / 3]))
    assert coordinator.model.num_batches_tracked.item() == 27
    assert sum(row["kind"] == "client_bn" for row in coordinator.counter.barriers) == 4
    assert sum(row["kind"] == "server_model" for row in coordinator.counter.barriers) == 4
    overflow = {client: {"counter": torch.tensor(2**63 - 1 if client == 0 else 1, dtype=torch.int64)}
                for client in range(4)}
    with pytest.raises(CATConfigurationError, match="bounds"):
        federated._average_buffers(overflow, {0: 1, 1: 2, 2: 0, 3: 0})


def test_failed_client_is_not_empty(monkeypatch):
    failure = RuntimeError("client replay failed")
    coordinator, batch, calls = _barrier_fixture(monkeypatch, set(), failure)
    with pytest.raises(RuntimeError, match="client replay failed") as caught:
        coordinator._commit_barrier(batch)
    assert caught.value is failure
    assert ("check", 1, 0) in calls
    assert coordinator.completed_rounds == 0


def test_exhausted_client_keeps_its_confirmed_prefix(monkeypatch):
    """An empty replay segment must retain that client's earlier local prefix."""
    coordinator, batch, calls = _barrier_fixture(monkeypatch, {0, 2, 3})
    coordinator.client_local_prefix[0] = 3
    coordinator._client_examples[0] = 0

    coordinator._commit_barrier(batch)

    rows = {row["client_id"]: row for row in coordinator.replay_parameter_digests}
    assert rows[0]["local_step"] is None
    assert rows[0]["client_local_prefix"] == 3
    assert rows[0]["equal"] is True
    assert rows[0]["client_parameter_sha256"] == rows[0]["replay_parameter_sha256"]
    assert not any(call == ("replay", 0) for call in calls)
    assert coordinator.client_local_prefix[0] == 3


def test_dense_barrier_commits_client_prefixes(monkeypatch):
    """Dense controls publish actual client prefixes at the committed barrier."""
    coordinator, batch, _ = _barrier_fixture(monkeypatch, {2, 3})
    coordinator.runtime = None
    coordinator.completed_messages = 2
    coordinator.training_step_rows = [
        {"round_id": 0, "client_id": 0, "local_step": 0},
        {"round_id": 0, "client_id": 1, "local_step": 0},
    ]

    coordinator._commit_barrier(batch)

    assert coordinator.completed_rounds == 1
    assert coordinator.client_local_prefix == {0: 1, 1: 1, 2: 0, 3: 0}


@pytest.mark.parametrize("boundary", ["replay_models", "digest", "aggregate_models", "serialize_transfer", "checkpoint"])
def test_barrier_failures_restore_coordinator_state(monkeypatch, boundary):
    """A barrier failure retains its primary error and the previous state."""
    coordinator, batch, _ = _barrier_fixture(monkeypatch, {2, 3})
    previous_model = {name: value.clone() for name, value in coordinator.model.state_dict().items()}
    previous_counter = copy.deepcopy(vars(coordinator.counter))
    previous_prefix = dict(coordinator.client_local_prefix)
    failure = RuntimeError(f"injected {boundary} failure")
    reached = []

    def fail(*args, **kwargs):
        reached.append(boundary)
        raise failure

    if boundary == "digest":
        monkeypatch.setattr(federated, "_tensor_sha256", fail)
    elif boundary == "checkpoint":
        monkeypatch.setattr(coordinator.counter, "checkpoint", fail)
        previous_counter = copy.deepcopy(vars(coordinator.counter))
    else:
        measure = coordinator._measure_protocol_phase

        def inject(phase, operation, *args, **kwargs):
            if phase == boundary:
                fail()
            return measure(phase, operation, *args, **kwargs)

        monkeypatch.setattr(coordinator, "_measure_protocol_phase", inject)

    with pytest.raises(RuntimeError, match=f"injected {boundary} failure") as caught:
        coordinator._commit_barrier(batch)
    assert caught.value is failure
    assert reached == [boundary]
    assert coordinator.completed_rounds == 0
    assert coordinator.client_local_prefix == previous_prefix
    assert vars(coordinator.counter) == previous_counter
    for name, value in coordinator.model.state_dict().items():
        torch.testing.assert_close(value, previous_model[name], rtol=0, atol=0)
