"""Host test for raw diagnostic configuration resolution."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experiments import outputs
from validation import case_worker


def test_raw_workload_loads_repo_config_from_another_directory(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
        ) -> None:
    """The real parser reads the repository config independently of caller cwd."""

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(outputs, "_hash_tree", lambda *args: "a" * 64)
    monkeypatch.setattr(
        case_worker, "_RawWorkload",
        lambda config, source_identity, *, config_identity: SimpleNamespace(
            config=config, source_identity=source_identity, config_identity=config_identity),
    )
    payload = {
        "case": "selected_linear_rows",
        "dimensions": {"batch": 32, "input_width": 784, "output_width": 10,
                       "active_rows": 10, "bias": True},
        "repetitions": 7,
    }

    workload = case_worker._prepare_raw_workload(payload)

    assert workload.config.data.batch_size == 32
    assert workload.config.data.num_workers == 0
    repo_root = Path(case_worker.__file__).resolve().parents[2]
    assert Path(workload.config.data.root) == repo_root / "data"
    assert Path(workload.config.data.prepared_manifest) == repo_root / "data/manifest.json"
    assert workload.config_identity["base_path"] == (
        "configs/test-suite/linear_mnist/baseline_torch/experiment.toml"
    )

    monkeypatch.chdir(repo_root)
    repository_workload = case_worker._prepare_raw_workload(payload)
    assert workload.config_identity == repository_workload.config_identity
    assert workload.config.data == repository_workload.config.data


def test_raw_config_loads_real_mnist_from_another_directory(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
        ) -> None:
    """The real loader reads the same prepared batch from either caller cwd."""

    from experiments.workloads.mnist import build_linear_image_data

    repo_root = Path(case_worker.__file__).resolve().parents[2]
    if not (repo_root / "data/manifest.json").is_file():
        pytest.skip("prepared MNIST manifest is unavailable")
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(outputs, "_hash_tree", lambda *args: "a" * 64)
    monkeypatch.setattr(
        case_worker, "_RawWorkload",
        lambda config, source_identity, *, config_identity: SimpleNamespace(
            config=config, config_identity=config_identity),
    )
    payload = {"case": "selected_linear_rows", "repetitions": 7,
               "dimensions": {"batch": 32, "input_width": 784,
                              "output_width": 10, "active_rows": 10, "bias": True}}
    monkeypatch.chdir(tmp_path)
    external = case_worker._prepare_raw_workload(payload)
    train, _ = build_linear_image_data(external.config, dataset_name="MNIST")
    images, labels = next(iter(train))
    monkeypatch.chdir(repo_root)
    internal = case_worker._prepare_raw_workload(payload)
    reference_train, _ = build_linear_image_data(internal.config, dataset_name="MNIST")
    reference_images, reference_labels = next(iter(reference_train))

    assert images.device.type == labels.device.type == "cpu"
    assert images.shape == (32, 1, 28, 28)
    assert torch.equal(images, reference_images)
    assert torch.equal(labels, reference_labels)
    assert external.config_identity == internal.config_identity


def test_raw_config_ignores_symlinked_caller_directory(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
        ) -> None:
    """A symlinked caller cwd does not redirect config or dataset paths."""

    caller = tmp_path / "caller"
    caller.mkdir()
    link = tmp_path / "caller_link"
    try:
        link.symlink_to(caller, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlinks unavailable: {exc}")
    monkeypatch.chdir(link)
    monkeypatch.setattr(outputs, "_hash_tree", lambda *args: "a" * 64)
    monkeypatch.setattr(
        case_worker, "_RawWorkload",
        lambda config, source_identity, *, config_identity: SimpleNamespace(config=config),
    )
    payload = {"case": "selected_linear_rows", "repetitions": 7,
               "dimensions": {"batch": 32, "input_width": 784,
                              "output_width": 10, "active_rows": 10, "bias": True}}
    workload = case_worker._prepare_raw_workload(payload)
    root = Path(case_worker.__file__).resolve().parents[2]
    assert Path(workload.config.data.root).resolve() == (root / "data").resolve()
    assert Path(workload.config.data.prepared_manifest).resolve() == (root / "data/manifest.json").resolve()
