"""Host checks for CIFAR data identity and its real dataset boundary."""

from __future__ import annotations

import builtins
import hashlib
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import json
import os
import pickle
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@contextmanager
def _host_torchvision_import():
    """Import real torchvision without its optional native operations."""
    isolated_prefixes = ("torchvision", "PIL", "av", "accimage")
    original_isolated_modules = {
        name: module for name, module in sys.modules.items()
        if any(name == prefix or name.startswith(f"{prefix}.") for prefix in isolated_prefixes)
    }
    for name in original_isolated_modules:
        del sys.modules[name]
    original_modules = set(sys.modules)
    original_import = builtins.__import__
    original_register = torch.library.register_fake
    original_meta_path = list(sys.meta_path)
    libraries = []
    registrations = []
    installed_path = Path(sys.prefix) / "Lib/site-packages/PIL/_imaging.cp313-win_amd64.pyd"
    for part in (installed_path, *installed_path.parents):
        assert not (os.lstat(part).st_file_attributes & 0x400)
    pillow_path = installed_path.resolve(strict=True)
    assert pillow_path.is_file()
    assert any(pillow_path.name.endswith(suffix) for suffix in importlib.machinery.EXTENSION_SUFFIXES)
    before = hashlib.sha256(pillow_path.read_bytes()).hexdigest()

    class ExtensionLoader(importlib.abc.Loader):
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            def unavailable(name):
                if name not in {"gpu_decoder", "video_reader", "image"}:
                    raise AssertionError(f"Unexpected torchvision library: {name}")
                libraries.append(name)
                raise OSError(f"Optional torchvision library unavailable: {name}")

            def assert_has_ops():
                raise RuntimeError("torchvision native operators unavailable")

            module._HAS_OPS = False
            module._has_ops = lambda: False
            module._check_cuda_version = lambda: -1
            module._assert_has_ops = assert_has_ops
            module._load_library = unavailable

    class ExtensionFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "torchvision.extension":
                return importlib.util.spec_from_loader(fullname, ExtensionLoader())
            if fullname == "av" or fullname.startswith("av.") or fullname == "accimage" or fullname.startswith("accimage."):
                raise ModuleNotFoundError(f"Optional module unavailable: {fullname}", name=fullname)
            if fullname.startswith("PIL._imaging"):
                if fullname != "PIL._imaging":
                    raise ImportError(f"Optional Pillow extension unavailable: {fullname}")
                spec = importlib.machinery.PathFinder.find_spec(fullname, path)
                if spec is None or Path(spec.origin).resolve(strict=True) != pillow_path:
                    raise ImportError("Unexpected Pillow core path")
                return spec
            return None

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "av" or name.startswith("av.") or name == "accimage" or name.startswith("accimage."):
            raise ModuleNotFoundError(f"Optional module unavailable: {name}", name=name)
        return original_import(name, globals, locals, fromlist, level)

    def register_fake(op, *args, **kwargs):
        if op == "torchvision::nms":
            registrations.append(op)
            return lambda fn: fn
        return original_register(op, *args, **kwargs)

    finder = ExtensionFinder()
    sys.meta_path.insert(0, finder)
    builtins.__import__ = guarded_import
    torch.library.register_fake = register_fake
    try:
        package = importlib.import_module("torchvision")
        torch.library.register_fake = original_register
        assert Path(sys.modules["PIL._imaging"].__file__).resolve(strict=True) == pillow_path
        assert hashlib.sha256(pillow_path.read_bytes()).hexdigest() == before
        yield package, libraries, registrations
    finally:
        torch.library.register_fake = original_register
        builtins.__import__ = original_import
        sys.meta_path[:] = original_meta_path
        for name in set(sys.modules) - original_modules:
            if any(name == prefix or name.startswith(f"{prefix}.") for prefix in isolated_prefixes):
                del sys.modules[name]
        sys.modules.update(original_isolated_modules)


def test_cifar_torchvision_import_is_host_only():
    """Check real dataset imports and restore the scoped import boundary."""
    original_import = builtins.__import__
    original_register = torch.library.register_fake
    original_meta_path = list(sys.meta_path)
    original_isolated_modules = {
        name: module for name, module in sys.modules.items()
        if name == "torchvision" or name.startswith("torchvision.")
    }
    with _host_torchvision_import() as (package, libraries, registrations):
        assert package.datasets.CIFAR10.__module__ == "torchvision.datasets.cifar"
        assert package.transforms.ToTensor.__module__ == "torchvision.transforms.transforms"
        package_root = Path(package.__file__).resolve().parent
        assert Path(inspect.getsourcefile(package.datasets.CIFAR10)).resolve() == package_root / "datasets/cifar.py"
        assert Path(inspect.getsourcefile(package.transforms.ToTensor)).resolve() == package_root / "transforms/transforms.py"
        assert sorted(libraries) == ["gpu_decoder", "image", "video_reader"]
        assert registrations == ["torchvision::nms"]
        assert package.extension._has_ops() is False
        with pytest.raises(AssertionError, match="Unexpected torchvision library"):
            package.extension._load_library("unknown")
        with pytest.raises(ImportError):
            importlib.import_module("PIL._imagingmath")
    assert builtins.__import__ is original_import
    assert torch.library.register_fake is original_register
    assert sys.meta_path == original_meta_path
    assert all(sys.modules.get(name) is module for name, module in original_isolated_modules.items())


def test_cifar_torchvision_import_restores_on_failure():
    """Restore import state when a caller fails after the real import."""
    original_import = builtins.__import__
    original_register = torch.library.register_fake
    original_meta_path = list(sys.meta_path)
    original_modules = dict(sys.modules)
    with pytest.raises(RuntimeError, match="injected failure"):
        with _host_torchvision_import():
            raise RuntimeError("injected failure")
    assert builtins.__import__ is original_import
    assert torch.library.register_fake is original_register
    assert sys.meta_path == original_meta_path
    assert all(sys.modules.get(name) is module for name, module in original_modules.items())
    assert all(sys.modules.get(name) is module for name, module in original_modules.items())


def _prepared_cifar(root: Path, dataset_type: type) -> dict:
    """Create canonical-sized local CIFAR files and their prepared-data metadata."""
    folder = root / "cifar-10-batches-py"
    folder.mkdir(parents=True)
    names = [f"data_batch_{index}" for index in range(1, 6)] + ["test_batch"]
    data = np.zeros((10_000, 3072), dtype=np.uint8)
    data[:, 0] = np.arange(10_000, dtype=np.uint16) % 256
    labels = [index % 10 for index in range(10_000)]
    hashes = {}
    md5 = {}
    for name in names:
        payload = pickle.dumps({"data": data, "labels": labels}, protocol=4)
        path = folder / name
        path.write_bytes(payload)
        relative = f"cifar-10-batches-py/{name}"
        hashes[relative] = hashlib.sha256(payload).hexdigest()
        md5[name] = hashlib.md5(payload).hexdigest()
    classes = [f"class_{index}" for index in range(10)]
    payload = pickle.dumps({"label_names": classes}, protocol=4)
    (folder / "batches.meta").write_bytes(payload)
    hashes["cifar-10-batches-py/batches.meta"] = hashlib.sha256(payload).hexdigest()
    dataset_type.train_list = [[name, md5[name]] for name in names[:5]]
    dataset_type.test_list = [[names[5], md5[names[5]]]]
    dataset_type.meta = {"filename": "batches.meta", "key": "label_names", "md5": hashlib.md5(payload).hexdigest()}
    provenance = root / "CIFAR10/provenance.json"
    provenance.parent.mkdir()
    provenance.write_text(json.dumps({"dataset": "cifar10", "torchvision_version": "fixture",
                                      "class_order": classes, "train_examples": 50_000,
                                      "test_examples": 10_000, "downloaded_file_digests": hashes}), encoding="utf-8")
    provenance_name = "CIFAR10/provenance.json"
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"format_version": "cat_prepared_data_v1", "datasets": [{
        "name": "cifar10", "revision": "torchvision-cifar10-fixture-canonical-50000-10000",
        "relative_paths": [*hashes, provenance_name],
        "sha256": {**hashes, provenance_name: hashlib.sha256(provenance.read_bytes()).hexdigest()},
    }]}), encoding="utf-8")
    return {"dataset": "CIFAR10", "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "raw_sha256": hashes}


def _cifar_config(root: Path) -> SimpleNamespace:
    """Describe full host-only CIFAR splits and a valid FP32 data contract."""
    return SimpleNamespace(
        data=SimpleNamespace(dataset="CIFAR10", root=str(root), prepared_manifest=str(root / "manifest.json"),
                             subset=None, batch_size=128, eval_batch_size=128, num_workers=0, pin_memory=False),
        model=SimpleNamespace(output_dim=10), training=SimpleNamespace(precision=SimpleNamespace(policy="fp32")),
        experiment=SimpleNamespace(seed=3),
    )


def test_cifar_loaded_files_and_objects_match_manifest(tmp_path: Path) -> None:
    """Bind the real full CIFAR datasets to the verified fixture bytes."""
    from experiments.workloads import cifar10

    with _host_torchvision_import() as (package, _, _):
        expected = _prepared_cifar(tmp_path, package.datasets.CIFAR10)
        train, evaluation = cifar10.build_cifar10_data(_cifar_config(tmp_path))
        assert len(train.dataset) == 50_000
        assert len(evaluation.dataset) == 10_000
        assert train.dataset.dataset.data[1, 0, 0, 0] == 1
        assert evaluation.dataset.targets[1] == 1
        assert evaluation.dataset.classes == [f"class_{index}" for index in range(10)]
        assert train.vision_raw_data_identity == expected


@pytest.mark.parametrize("split,field", [(None, None)] + [
    (split, field) for split in ("train", "test") for field in ("data", "targets", "classes")
])
def test_cifar_federated_constructed_identity_before_partition(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, split: str | None, field: str | None,
        ) -> None:
    """Verify both constructed CIFAR splits before federated source selection."""
    from cat.common import CATConfigurationError
    from experiments.workloads import federated

    with _host_torchvision_import() as (package, _, _):
        expected = _prepared_cifar(tmp_path, package.datasets.CIFAR10)
        config = _cifar_config(tmp_path)
        config.training.epochs = 1
        config.training.max_steps = 1
        constructed = []
        constructor = package.datasets.CIFAR10.__init__

        def construct(dataset, *args, **kwargs):
            constructor(dataset, *args, **kwargs)
            constructed.append(dataset)
            if split == ("train" if kwargs["train"] else "test"):
                if field == "data":
                    dataset.data[0, 0, 0, 0] ^= 1
                elif field == "targets":
                    dataset.targets[0] = 9
                elif field == "classes":
                    dataset.classes[0] = "different"

        monkeypatch.setattr(package.datasets.CIFAR10, "__init__", construct)
        original_verify = federated._verify_cifar_raw_data
        verifications = []

        def verify(config, **kwargs):
            try:
                result = original_verify(config, **kwargs)
            except CATConfigurationError as exc:
                verifications.append((kwargs, exc))
                raise
            verifications.append((kwargs, result))
            return result

        selection = []
        loader_calls = []
        original_subset = federated.subset_indices
        original_loader = federated._FederatedEpochLoader

        def subset(*args, **kwargs):
            selection.append(kwargs["domain"])
            return original_subset(*args, **kwargs)

        def loader(*args, **kwargs):
            loader_calls.append(True)
            return original_loader(*args, **kwargs)

        monkeypatch.setattr(federated, "_verify_cifar_raw_data", verify)
        monkeypatch.setattr(federated, "subset_indices", subset)
        monkeypatch.setattr(federated, "_FederatedEpochLoader", loader)
        if split is None:
            train, evaluation = federated._build_federated_data(config)
            assert train.vision_raw_data_identity == expected
            assert len(train.example_ids) == 50_000 and len(evaluation.dataset) == 10_000
            assert selection == ["federated_cifar10_train", "federated_cifar10_validation"]
            assert loader_calls == [True] and verifications[0][1] == expected
        else:
            with pytest.raises(CATConfigurationError, match="prepared-data identity is invalid") as caught:
                federated._build_federated_data(config)
            assert str(caught.value.__cause__) == ("loaded CIFAR class mismatch" if field == "classes"
                                                  else "loaded CIFAR batch mismatch")
            assert verifications[0][1] is caught.value
            assert selection == [] and loader_calls == []
        assert len(constructed) == 2 and [len(dataset) for dataset in constructed] == [50_000, 10_000]
        assert len(verifications) == 1
        assert verifications[0][0]["train"] is constructed[0]
        assert verifications[0][0]["test"] is constructed[1]
        assert hashlib.sha256((tmp_path / "manifest.json").read_bytes()).hexdigest() == expected["manifest_sha256"]
        assert {name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
                for name in expected["raw_sha256"]} == expected["raw_sha256"]


@pytest.mark.parametrize("field", [None, "data", "targets", "classes"])
def test_cifar_sampling_reopened_identity_before_staging(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str | None,
        ) -> None:
    """Verify the independently reopened training dataset before sampling staging."""
    from cat.common import CATConfigurationError
    from experiments.workloads import cifar10

    with _host_torchvision_import() as (package, _, _):
        expected = _prepared_cifar(tmp_path, package.datasets.CIFAR10)
        config = _cifar_config(tmp_path)
        constructor = package.datasets.CIFAR10.__init__
        constructed = []

        def construct(dataset, *args, **kwargs):
            constructor(dataset, *args, **kwargs)
            constructed.append(dataset)
            if len(constructed) == 3:
                assert kwargs["train"] is True
                if field == "data":
                    dataset.data[0, 0, 0, 0] ^= 1
                elif field == "targets":
                    dataset.targets[0] = 9
                elif field == "classes":
                    dataset.classes[0] = "different"

        monkeypatch.setattr(package.datasets.CIFAR10, "__init__", construct)
        original_verify = cifar10._verify_cifar_raw_data
        verifications = []

        def verify(config, **kwargs):
            try:
                result = original_verify(config, **kwargs)
            except CATConfigurationError as exc:
                verifications.append((kwargs, exc))
                raise
            verifications.append((kwargs, result))
            return result

        original_subset = cifar10.subset_indices
        sampling_selection = []
        staging = []
        controller_calls = []
        original_from_numpy = torch.from_numpy

        def subset(*args, **kwargs):
            if kwargs["domain"] == "cifar10_loss_sampling_train":
                if field is not None:
                    pytest.fail("sampling selection reached after identity mismatch")
                sampling_selection.append(True)
                return [3, 1]
            return original_subset(*args, **kwargs)

        def from_numpy(array):
            if field is not None:
                pytest.fail("sampling staging reached after identity mismatch")
            staging.append(True)
            return original_from_numpy(array)

        def controller(config, images, labels, source_ids):
            if field is not None:
                pytest.fail("sampling controller reached after identity mismatch")
            controller_calls.append((images, labels, source_ids))
            return SimpleNamespace(draws_per_epoch=2)

        if field is not None:
            with pytest.raises(pytest.fail.Exception, match="sampling selection reached"):
                subset(domain="cifar10_loss_sampling_train")
            with pytest.raises(pytest.fail.Exception, match="sampling staging reached"):
                from_numpy(None)
            with pytest.raises(pytest.fail.Exception, match="sampling controller reached"):
                controller(None, None, None, None)
            assert sampling_selection == [] and staging == [] and controller_calls == []

        original_build = cifar10.build_cifar10_data

        def build(config):
            result = original_build(config)
            assert result[0].vision_raw_data_identity == expected
            monkeypatch.setattr(torch, "from_numpy", from_numpy)
            return result

        monkeypatch.setattr(cifar10, "build_cifar10_data", build)
        monkeypatch.setattr(cifar10, "_verify_cifar_raw_data", verify)
        monkeypatch.setattr(cifar10, "subset_indices", subset)
        monkeypatch.setattr(cifar10, "_CUDACIFARSamplingController", controller)
        if field is None:
            plan, evaluation, _ = cifar10._build_cuda_sampling_data(config)
            assert plan.vision_raw_data_identity == expected and len(evaluation.dataset) == 10_000
            assert sampling_selection == [True] and staging == [True] and len(controller_calls) == 1
            images, labels, ids = controller_calls[0]
            assert images.device.type == labels.device.type == ids.device.type == "cpu"
            assert ids.tolist() == [1, 3] and labels.tolist() == [1, 3]
            assert np.array_equal(images.permute(0, 2, 3, 1).numpy(), constructed[2].data[[1, 3]])
            assert verifications[1][1] == expected
        else:
            with pytest.raises(CATConfigurationError, match="prepared-data identity is invalid") as caught:
                cifar10._build_cuda_sampling_data(config)
            assert str(caught.value.__cause__) == ("loaded CIFAR class mismatch" if field == "classes"
                                                  else "loaded CIFAR batch mismatch")
            assert verifications[1][1] is caught.value
            assert sampling_selection == [] and staging == [] and controller_calls == []
        assert len(constructed) == 3 and constructed[0] is not constructed[2]
        assert [len(dataset) for dataset in constructed] == [50_000, 10_000, 50_000]
        assert len(verifications) == 2 and verifications[0][1] == expected
        assert verifications[0][0]["train"] is constructed[0] and verifications[0][0]["test"] is constructed[1]
        assert verifications[1][0]["train"] is constructed[2] and "test" not in verifications[1][0]
        assert hashlib.sha256((tmp_path / "manifest.json").read_bytes()).hexdigest() == expected["manifest_sha256"]
        assert {name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
                for name in expected["raw_sha256"]} == expected["raw_sha256"]


def test_cifar_corrupt_files_and_loaded_objects_fail_before_consumers(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """Reject modified prepared files and changed constructed dataset contents."""
    from cat.common import CATConfigurationError
    from experiments.workloads import cifar10

    with _host_torchvision_import() as (package, _, _):
        expected = _prepared_cifar(tmp_path, package.datasets.CIFAR10)
        config = _cifar_config(tmp_path)
        original_subset = cifar10.subset_indices
        selection = []

        def subset(*args, **kwargs):
            selection.append(True)
            return original_subset(*args, **kwargs)

        monkeypatch.setattr(cifar10, "subset_indices", subset)
        for relative in expected["raw_sha256"]:
            path = tmp_path / relative
            with path.open("r+b") as stream:
                original = stream.read(1)
                stream.seek(0)
                stream.write(bytes([original[0] ^ 1]))
            try:
                with pytest.raises((CATConfigurationError, FileNotFoundError)):
                    cifar10.build_cifar10_data(config)
                assert selection == []
            finally:
                with path.open("r+b") as stream:
                    stream.write(original)

        constructor = package.datasets.CIFAR10.__init__
        for field in ("data", "targets", "classes"):
            def damaged(dataset, *args, _field=field, **kwargs):
                constructor(dataset, *args, **kwargs)
                if kwargs.get("train"):
                    if _field == "data":
                        dataset.data[0, 0, 0, 0] ^= 1
                    elif _field == "targets":
                        dataset.targets[0] = 9
                    else:
                        dataset.classes[0] = "different"

            monkeypatch.setattr(package.datasets.CIFAR10, "__init__", damaged)
            with pytest.raises(CATConfigurationError):
                cifar10.build_cifar10_data(config)
            assert selection == []
        monkeypatch.setattr(package.datasets.CIFAR10, "__init__", constructor)


def test_cifar_separate_root_and_relative_paths_reject_decoys(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """Resolve real data and manifest independently of a misleading working directory."""
    from experiments.workloads import cifar10

    repo = Path(__file__).resolve().parents[2]
    gate_root = tmp_path.parent / tmp_path.name[-8:]
    data_root = gate_root / "d"
    manifest_root = gate_root / "m"
    cwd = gate_root / "c"
    gate_root.mkdir()
    assert all(not path.exists() for path in (data_root, manifest_root, cwd))
    assert max(len(str(cwd / path.relative_to(repo))) for path in (data_root, manifest_root / "manifest.json")) < 240
    data_root.mkdir()
    manifest_root.mkdir()
    cwd.mkdir()
    with _host_torchvision_import() as (package, _, _):
        expected = _prepared_cifar(data_root, package.datasets.CIFAR10)
        manifest = manifest_root / "manifest.json"
        manifest.write_bytes((data_root / "manifest.json").read_bytes())
        (manifest_root / "CIFAR10").mkdir()
        (manifest_root / "CIFAR10/provenance.json").write_bytes((data_root / "CIFAR10/provenance.json").read_bytes())
        config = _cifar_config(data_root)
        config.data.root = data_root.relative_to(repo).as_posix()
        config.data.prepared_manifest = manifest.relative_to(repo).as_posix()
        decoy_data = cwd / config.data.root
        decoy_manifest = cwd / config.data.prepared_manifest
        decoy_data.mkdir(parents=True)
        decoy_manifest.parent.mkdir(parents=True)
        decoy_manifest.write_bytes(b"decoy")
        original_open = builtins.open

        def no_decoy(file, *args, **kwargs):
            if isinstance(file, (str, os.PathLike)):
                candidate = Path(file).resolve(strict=False)
                assert not candidate.is_relative_to(cwd.resolve())
            return original_open(file, *args, **kwargs)

        monkeypatch.chdir(cwd)
        monkeypatch.setattr(builtins, "open", no_decoy)
        train, evaluation = cifar10.build_cifar10_data(config)
        assert len(evaluation.dataset) == 10_000
        assert train.vision_raw_data_identity == expected


def test_cifar_decodes_the_verified_bytes_under_file_replacement(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """Decode the already-hashed bytes even if the source file changes."""
    from cat.common import CATConfigurationError
    from experiments.workloads import cifar10

    with _host_torchvision_import() as (package, _, _):
        _prepared_cifar(tmp_path, package.datasets.CIFAR10)
        path = tmp_path / "cifar-10-batches-py/data_batch_1"
        original_bytes = path.read_bytes()
        original_sha256 = hashlib.sha256
        original_loads = pickle.loads
        captured = []
        mutated = []

        def hash_bytes(value=b"", *args, **kwargs):
            result = original_sha256(value, *args, **kwargs)
            if isinstance(value, bytes) and value == original_bytes and not mutated:
                with path.open("r+b") as stream:
                    stream.write(bytes([original_bytes[0] ^ 1]))
                mutated.append(True)
            return result

        def decode(value, *args, **kwargs):
            if isinstance(value, bytes) and original_sha256(value).digest() == original_sha256(original_bytes).digest():
                captured.append(value)
            return original_loads(value, *args, **kwargs)

        monkeypatch.setattr(hashlib, "sha256", hash_bytes)
        monkeypatch.setattr(pickle, "loads", decode)
        try:
            try:
                cifar10.build_cifar10_data(_cifar_config(tmp_path))
            except CATConfigurationError:
                pass
            assert mutated == [True]
            assert captured and captured[0] == original_bytes
        finally:
            with path.open("r+b") as stream:
                stream.write(original_bytes[:1])


def test_cifar_prepared_version_and_revision_validation(tmp_path: Path) -> None:
    """Reject malformed prepared versions and revisions while accepting a valid pair."""
    from cat.common import CATConfigurationError
    from experiments.workloads import cifar10

    with _host_torchvision_import() as (package, _, _):
        expected = _prepared_cifar(tmp_path, package.datasets.CIFAR10)
        config = _cifar_config(tmp_path)
        assert cifar10._verify_cifar_raw_data(config) == expected
        manifest_path = tmp_path / "manifest.json"
        provenance_path = tmp_path / "CIFAR10/provenance.json"
        original_manifest = manifest_path.read_bytes()
        original_provenance = provenance_path.read_bytes()
        for version, revision in (("fixture", "torchvision-cifar10-"),
                                  (None, "torchvision-cifar10-fixture-canonical-50000-10000"),
                                  ("", "torchvision-cifar10-fixture-canonical-50000-10000"),
                                  ("other", "torchvision-cifar10-fixture-canonical-50000-10000")):
            manifest = json.loads(original_manifest)
            provenance = json.loads(original_provenance)
            if version is None:
                provenance.pop("torchvision_version")
            else:
                provenance["torchvision_version"] = version
            provenance_bytes = json.dumps(provenance).encode("utf-8")
            provenance_path.write_bytes(provenance_bytes)
            entry = manifest["datasets"][0]
            entry["revision"] = revision
            entry["sha256"]["CIFAR10/provenance.json"] = hashlib.sha256(provenance_bytes).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            try:
                with pytest.raises(CATConfigurationError):
                    cifar10._verify_cifar_raw_data(config)
            finally:
                manifest_path.write_bytes(original_manifest)
                provenance_path.write_bytes(original_provenance)


def test_cifar_reuse_hashes_without_unpickling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Validate saved identity and raw hashes on reuse without decoding raw files."""
    from experiments import outputs, runner

    with _host_torchvision_import() as (package, _, _):
        expected = _prepared_cifar(tmp_path, package.datasets.CIFAR10)
        config = _cifar_config(tmp_path)
        result = tmp_path / "result"
        result.mkdir()
        (result / "provenance.json").write_text(json.dumps({"vision_raw_data_identity": expected}), encoding="utf-8")
        execution = {"prepared_data_manifest_sha256": expected["manifest_sha256"]}

        def deny_unpickle(*args, **kwargs):
            raise AssertionError("reuse must not unpickle CIFAR files")

        monkeypatch.setattr(pickle, "loads", deny_unpickle)
        runner._verify_ordinary_vision_loaded_identity(result, config, execution)
        path = tmp_path / "cifar-10-batches-py/test_batch"
        with path.open("r+b") as stream:
            original = stream.read(1)
            stream.seek(0)
            stream.write(bytes([original[0] ^ 1]))
        try:
            with pytest.raises(outputs.ExistingResultError):
                runner._verify_ordinary_vision_loaded_identity(result, config, execution)
        finally:
            with path.open("r+b") as stream:
                stream.write(original)


def test_cifar_worker_fresh_and_reuse_verify_loaded_identity(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """Publish the real loader identity and reject modified data on public reuse."""
    from experiments import measurements, outputs, runner
    from experiments.config import load_toml
    from experiments.workloads import _reference, cifar10
    from tests.experiments.test_training_sections import _Event, _Workload

    with _host_torchvision_import() as (package, _, _):
        data_root = tmp_path / "data"
        data_root.mkdir()
        expected = _prepared_cifar(data_root, package.datasets.CIFAR10)
        source = Path("configs/test-suite/cifar10_resnet18/lr_0p001_baseline_torch/experiment.toml")
        document = load_toml(runner.REPO_ROOT / source)
        document["data"].update(root=data_root.relative_to(runner.REPO_ROOT).as_posix(),
                                prepared_manifest=(data_root / "manifest.json").relative_to(runner.REPO_ROOT).as_posix(),
                                pin_memory=False, num_workers=0,
                                subset={"train_examples": 8, "val_examples": 8,
                                        "selection": "first_after_seeded_shuffle"})
        document["training"].update(epochs=1, max_steps=1, validation_max_batches=1)
        output_root = tmp_path / "o"
        output_root.mkdir()
        native_root = tmp_path / "native"
        assert not native_root.exists()
        monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(native_root))
        allowed = [["git", "rev-parse", "HEAD"], ["git", "status", "--porcelain=v2", "--untracked-files=no"]]
        git_calls = []

        def git(command, **kwargs):
            assert command in allowed
            assert kwargs == {"cwd": runner.REPO_ROOT.resolve(), "check": True, "capture_output": True,
                              "text": True, "timeout": 5}
            git_calls.append(command)
            return SimpleNamespace(stdout=("a" * 40 + "\n" if command == allowed[0] else ""))

        monkeypatch.setattr(outputs.subprocess, "run", git)
        gpu_calls = []
        gpu_context = {name: None for name in ("hardware_name", "gpu_uuid", "driver_version",
                                                "driver_max_cuda_version", "local_toolkit_cuda_version")}
        gpu_context["availability"] = "unavailable"

        def host_gpu_context():
            gpu_calls.append(True)
            return gpu_context.copy()

        monkeypatch.setattr(outputs, "_collect_gpu_runtime_context", host_gpu_context)
        real_resolve = runner.resolve_extends

        def resolve(*args, **kwargs):
            resolved = real_resolve(*args, **kwargs)
            resolved["data"].update(document["data"])
            resolved["training"].update(document["training"])
            assert resolved == document
            return resolved

        monkeypatch.setattr(runner, "resolve_extends", resolve)
        monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *args: None)
        monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *args: None)
        monkeypatch.setattr(_reference, "seed_process", lambda *args: None)
        monkeypatch.setattr(cifar10, "_seed_process", lambda *args: None)
        monkeypatch.setattr(cifar10, "_evaluate", lambda *args: {"validation_accuracy": 0.75,
                                                                  "validation_cross_entropy": 0.5})
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda *args: None)
        monkeypatch.setattr(torch, "manual_seed", lambda seed: torch.default_generator.manual_seed(seed))
        fork_rng = torch.random.fork_rng
        monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: fork_rng(devices=[]))
        monkeypatch.setattr(torch.nn.Module, "cuda", lambda model: model)
        empty = torch.empty

        def host_empty(*args, **kwargs):
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return empty(*args, **kwargs)

        monkeypatch.setattr(torch, "empty", host_empty)
        original_builder = runner._build_workload
        built = []
        snapshots = []
        evaluations = []
        batches = []

        def build(config, *, recorder_factory):
            monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
            try:
                workload = original_builder(config, recorder_factory=recorder_factory)
            finally:
                monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
            built.append(workload)
            harness = _Workload(planned_steps=1)
            for name in ("forward", "loss", "acquire_exact", "prepare_optimizer_state", "apply_update"):
                setattr(workload, name, getattr(harness, name))

            def host_batch(batch, *, step):
                images, labels = batch
                assert isinstance(images, torch.Tensor) and images.shape == (8, 3, 32, 32)
                assert isinstance(labels, torch.Tensor) and labels.shape == (8,)
                batches.append(True)
                return {"value": 0, "step": step}

            workload.data_to_device = host_batch
            workload.step_flops = None
            workload.completed_work_counts = None
            writer = workload.snapshot_writer
            evaluator = workload.evaluate_after_training_range

            def snapshot(**kwargs):
                value = writer(**kwargs)
                snapshots.append(value)
                return value

            def evaluate(**kwargs):
                value = evaluator(**kwargs)
                evaluations.append(True)
                return value

            workload.snapshot_writer = snapshot
            workload.evaluate_after_training_range = evaluate
            return workload

        monkeypatch.setattr(runner, "_build_workload", build)
        original_init = measurements.UnifiedMeasurements.__init__

        def host_recorder(recorder, *args, **kwargs):
            assert not torch.cuda.is_available()
            original_init(recorder, *args, **kwargs, event_factory=_Event, synchronizer=lambda: None,
                          elapsed_ms=lambda *_: 1.0)

        monkeypatch.setattr(measurements.UnifiedMeasurements, "__init__", host_recorder)

        def unavailable_memory(*args, **kwargs):
            raise RuntimeError("host fixture has no GPU memory measurement")

        monkeypatch.setattr(torch.cuda, "max_memory_allocated", unavailable_memory)
        monkeypatch.setattr(torch.cuda, "max_memory_reserved", unavailable_memory)
        monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", unavailable_memory)
        boundaries = []
        for name in ("verify_ordinary_reusable_or_block", "_verify_ordinary_vision_loaded_identity",
                     "_validate_vision_snapshot_index"):
            original = getattr(runner, name)

            def observe(*args, _name=name, _original=original, **kwargs):
                assert not torch.cuda.is_available()
                boundaries.append(_name)
                return _original(*args, **kwargs)

            monkeypatch.setattr(runner, name, observe)
        launches = []

        def launch(**kwargs):
            launches.append(True)
            runner.run_worker(resolved_toml=kwargs["resolved_toml_path"], result_dir=kwargs["result_dir"],
                                  evidence_mode=kwargs["evidence_mode"],
                              bindings_path=kwargs["bindings_path"])

        monkeypatch.setattr(runner, "launch_fresh_worker", launch)
        result = runner.run_experiment(source, output_root)
        assert launches == [True] and len(built) == 1
        assert batches == [True] and evaluations == [True] and len(snapshots) == 1
        assert getattr(built[0].train_loader, "_iterator", None) is None
        assert built[0].snapshot_after_steps == {1: "epoch_1"}
        rows = json.loads((result / "snapshots/index.json").read_bytes())["snapshots"]
        assert len(rows) == 1
        row = rows[0]
        assert row["checkpoint_id"] == "epoch_1" and row["completed_global_step"] == 1
        assert row["sha256"] == hashlib.sha256((result / row["path"]).read_bytes()).hexdigest()
        metrics = [json.loads(line) for line in (result / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        assert any(metric.get("checkpoint_id") == "epoch_1" and metric.get("sha256") == row["sha256"]
                   for metric in metrics)
        summary = json.loads((result / "summary.json").read_bytes())
        assert any(error["code"] == "cuda_peak_memory_unavailable" for error in summary["checks"]["memory"]["errors"])
        provenance = json.loads((result / "provenance.json").read_bytes())
        assert provenance["vision_raw_data_identity"] == expected
        assert provenance["execution_identity"]["prepared_data_manifest_sha256"] == expected["manifest_sha256"]
        assert provenance["execution_identity"]["gpu_runtime_context"] == gpu_context
        before = {path.relative_to(result): path.read_bytes() for path in result.rglob("*") if path.is_file()}
        assert runner.run_experiment(source, output_root) == result
        assert launches == [True]
        assert all(boundaries.count(name) == 2 for name in
                   ("verify_ordinary_reusable_or_block", "_verify_ordinary_vision_loaded_identity",
                    "_validate_vision_snapshot_index"))
        assert git_calls == allowed * 3 and gpu_calls == [True, True, True]
        path = data_root / "cifar-10-batches-py/test_batch"
        with path.open("r+b") as stream:
            original = stream.read(1)
            stream.seek(0)
            stream.write(bytes([original[0] ^ 1]))
        try:
            count = boundaries.count("_verify_ordinary_vision_loaded_identity")
            with pytest.raises(outputs.ExistingResultError):
                runner.run_experiment(source, output_root)
            assert boundaries.count("_verify_ordinary_vision_loaded_identity") == count + 1
            assert launches == [True]
            assert before == {path.relative_to(result): path.read_bytes() for path in result.rglob("*") if path.is_file()}
        finally:
            with path.open("r+b") as stream:
                stream.write(original)
        provenance_path = result / "provenance.json"
        original_provenance = provenance_path.read_bytes()
        for replacement in (None, {**expected, "manifest_sha256": "0" * 64}):
            altered = json.loads(original_provenance)
            if replacement is None:
                altered.pop("vision_raw_data_identity")
            else:
                altered["vision_raw_data_identity"] = replacement
            provenance_path.write_text(json.dumps(altered), encoding="utf-8")
            try:
                count = boundaries.count("_verify_ordinary_vision_loaded_identity")
                with pytest.raises(outputs.ExistingResultError):
                    runner.run_experiment(source, output_root)
                assert boundaries.count("_verify_ordinary_vision_loaded_identity") == count + 1
                assert launches == [True]
            finally:
                provenance_path.write_bytes(original_provenance)
        assert before == {path.relative_to(result): path.read_bytes() for path in result.rglob("*") if path.is_file()}
        assert runner.run_experiment(source, output_root) == result
        assert launches == [True]
