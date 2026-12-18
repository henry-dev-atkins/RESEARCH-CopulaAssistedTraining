"""Shared fixtures for the v1.7 CPU-safe structural test suite."""

from __future__ import annotations

import gc
import hashlib
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from uuid import uuid4

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPOSITORY_ROOT / "src"
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(REPOSITORY_ROOT / "temp" / "torch_extensions" / "prep_env"))
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(SRC_ROOT))


def _host_cuda_unavailable() -> bool:
    """Report unavailable CUDA without querying a device."""
    return False


def _host_cuda_forbidden(*args: object, **kwargs: object) -> None:
    """Reject a device operation in an explicitly host-only test session."""
    raise AssertionError("host-only test forbids CUDA device access")


def _host_cuda_memory_unavailable(*args: object, **kwargs: object) -> None:
    """Report that host-only tests cannot observe CUDA allocator peaks."""
    raise RuntimeError("host-only CUDA memory unavailable")


def _host_cuda_guard(operation: Callable[..., object]) -> Callable[..., object]:
    """Give each guarded CUDA name a distinct callable identity."""
    def guarded(*args: object, **kwargs: object) -> object:
        """Forward to the shared host-only rejection behaviour."""
        return operation(*args, **kwargs)

    return guarded


def pytest_configure(config: pytest.Config) -> None:
    """Install the opt-in device guard before test collection."""
    if os.environ.get("CAT_TEST_HOST_ONLY") != "1":
        return
    import torch

    guard = pytest.MonkeyPatch()
    config._cat_host_guard = guard
    config._cat_cuda_originals = {}
    guard.setattr(torch.cuda, "is_available", _host_cuda_unavailable)
    guard.setattr(torch.cuda, "_lazy_init", _host_cuda_guard(_host_cuda_forbidden))
    for name in ("max_memory_allocated", "max_memory_reserved"):
        guard.setattr(torch.cuda, name, _host_cuda_guard(_host_cuda_memory_unavailable))
    for name in ("get_device_properties", "get_device_name", "current_device", "set_device",
                 "device_count", "current_stream", "synchronize", "_set_stream_by_id",
                 "_exchange_device", "_maybe_exchange_device",
                 "reset_peak_memory_stats", "memory_allocated", "memory_reserved", "mem_get_info"):
        config._cat_cuda_originals[name] = getattr(torch.cuda, name)
        guard.setattr(torch.cuda, name, _host_cuda_guard(_host_cuda_forbidden))
    config._cat_raw_stream_original = torch._C._cuda_getCurrentRawStream
    guard.setattr(torch._C, "_cuda_getCurrentRawStream", _host_cuda_guard(_host_cuda_forbidden))
    interface_module = sys.modules.get("torch._dynamo.device_interface")
    if interface_module is not None:
        guard.setattr(interface_module, "get_cuda_stream", torch._C._cuda_getCurrentRawStream)
        guard.setattr(interface_module.CudaInterface, "get_raw_stream",
                      staticmethod(torch._C._cuda_getCurrentRawStream))
        for name, alias in (("_set_stream_by_id", "_set_stream_by_id"),
                            ("_exchange_device", "exchange_device"),
                            ("_maybe_exchange_device", "maybe_exchange_device")):
            guard.setattr(interface_module.CudaInterface, alias, staticmethod(getattr(torch.cuda, name)))
    for kind in (torch.cuda.Event, torch.cuda.Stream):
        guard.setattr(kind, "__new__", _host_cuda_guard(_host_cuda_forbidden))
    original_run = subprocess.run

    def guarded_run(args: object, *positional: object, **kwargs: object) -> object:
        """Permit normal subprocesses while rejecting GPU telemetry."""
        executable = args[0] if isinstance(args, (list, tuple)) and args else args
        if isinstance(executable, (str, os.PathLike)) and Path(executable).name.lower() in {"nvidia-smi", "nvidia-smi.exe"}:
            raise AssertionError("host-only test forbids nvidia-smi")
        return original_run(args, *positional, **kwargs)

    guard.setattr(subprocess, "run", guarded_run)


def pytest_unconfigure(config: pytest.Config) -> None:
    """Restore the opt-in host guard when the test session ends."""
    guard = getattr(config, "_cat_host_guard", None)
    if guard is not None:
        import torch

        interface_module = sys.modules.get("torch._dynamo.device_interface")
        if interface_module is not None:
            interface = interface_module.CudaInterface
            for name, original in config._cat_cuda_originals.items():
                if name in interface.__dict__ and getattr(interface, name) is getattr(torch.cuda, name):
                    setattr(interface, name, staticmethod(original))
            for name, alias in (("_exchange_device", "exchange_device"),
                                ("_maybe_exchange_device", "maybe_exchange_device")):
                if getattr(interface, alias) is getattr(torch.cuda, name):
                    setattr(interface, alias, staticmethod(config._cat_cuda_originals[name]))
            if interface_module.get_cuda_stream is torch._C._cuda_getCurrentRawStream:
                interface_module.get_cuda_stream = config._cat_raw_stream_original
            if interface.get_raw_stream is torch._C._cuda_getCurrentRawStream:
                interface.get_raw_stream = staticmethod(config._cat_raw_stream_original)
        guard.undo()
        rules = sys.modules.get("torch._dynamo.trace_rules")
        if rules is not None:
            rules.get_torch_obj_rule_map.cache_clear()


def pytest_collection_finish(session: pytest.Session) -> None:
    """Reject CUDA tests selected for an explicitly host-only session."""
    if os.environ.get("CAT_TEST_HOST_ONLY") == "1" and any(
            "cuda" in item.keywords for item in session.items):
        raise pytest.UsageError("host-only test session cannot select CUDA tests")


@pytest.fixture(scope="session")
def repository_root() -> Path:
    """Return the repository root."""

    return REPOSITORY_ROOT


@pytest.fixture
def tmp_path(request: pytest.FixtureRequest) -> Path:
    """Use a cleaned repo-local temp directory because the sandbox temp path is read-only."""

    node_name = "".join(
        character if character.isalnum() or character in {"_", "-"} else "_"
        for character in request.node.name
    )
    digest = hashlib.sha1(request.node.nodeid.encode("utf-8")).hexdigest()[:12]
    safe_name = f"{node_name[:32]}_{digest}"
    root = REPOSITORY_ROOT / "temp" / "tests" / "pytest_tmp_path"
    requested_root = os.environ.get("CAT_TEST_TMP_ROOT")
    if requested_root is not None:
        override = Path(requested_root)
        if override.is_absolute():
            raise ValueError("CAT_TEST_TMP_ROOT must be relative to the repository pytest temp root")
        if not override.parts or any(part in {"", ".", ".."} for part in override.parts):
            raise ValueError("CAT_TEST_TMP_ROOT must stay under temp/tests/pytest_tmp_path")
        if len(override.parts) == 1:
            root = root / override
        else:
            candidate_root = (REPOSITORY_ROOT / override).resolve(strict=False)
            allowed_root = root.resolve(strict=False)
            if not candidate_root.is_relative_to(allowed_root):
                raise ValueError("CAT_TEST_TMP_ROOT must stay under temp/tests/pytest_tmp_path")
            root = candidate_root
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{safe_name}_{uuid4().hex}"
    path.mkdir()

    def cleanup() -> None:
        """Remove this test's files unless diagnostic retention is explicitly enabled."""
        if os.environ.get("CAT_TEST_RETAIN_TMP") == "1":
            return
        if path.exists():
            shutil.rmtree(path)

    request.addfinalizer(cleanup)
    return path


@pytest.fixture(autouse=True)
def release_cuda_test_resources(request: pytest.FixtureRequest) -> Iterator[None]:
    """Release cyclic test objects and cached CUDA blocks after marked tests."""

    yield
    if "cuda" not in request.node.keywords:
        return
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip target-machine CUDA fixtures when CUDA is unavailable."""

    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
    except Exception:
        cuda_available = False
    if cuda_available:
        return
    skip = pytest.mark.skip(reason="requires the target CUDA environment")
    for item in items:
        if "cuda" in item.keywords:
            item.add_marker(skip)
