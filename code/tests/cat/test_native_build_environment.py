"""Windows native build environment discovery tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from types import SimpleNamespace
from uuid import uuid4
from pathlib import Path

import pytest
import torch

from cat.common import CATConfigurationError, CATSetupError
from cat.kernels.build import (
    _discover_windows_build_environment,
    _load_vcvars_environment,
    _resolve_cuda_home,
    ensure_lowrank_extension_loaded,
)
from cat.kernels import build, registration


@pytest.fixture(autouse=True)
def _select_release_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep native environment tests independent of the calling shell profile."""

    monkeypatch.setenv("CAT_NATIVE_BUILD_PROFILE", "release_5090")


def test_native_build_profile_defaults_to_release_5090(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the pinned release profile when no development profile is selected."""

    monkeypatch.delenv("CAT_NATIVE_BUILD_PROFILE", raising=False)

    profile = build.native_build_profile()

    assert profile.name == "release_5090"
    assert profile.torch_cuda_version == "12.8"
    assert profile.msvc_toolset_prefix == "14.44"
    assert profile.cuda_architectures == ("12.0",)


def test_native_build_profile_selects_laptop_cuda126(monkeypatch: pytest.MonkeyPatch) -> None:
    """Select the explicit CUDA 12.6 laptop profile without changing the default."""

    monkeypatch.setenv("CAT_NATIVE_BUILD_PROFILE", "laptop_cuda126")

    profile = build.native_build_profile()

    assert profile.name == "laptop_cuda126"
    assert profile.torch_cuda_version == "12.6"
    assert profile.msvc_toolset_prefix == "14.29"
    assert profile.cuda_architectures == ("7.5",)


def test_default_build_options_follow_the_selected_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compile the laptop extension only for its declared architecture."""

    monkeypatch.setenv("CAT_NATIVE_BUILD_PROFILE", "laptop_cuda126")

    options = build._default_build_options()

    assert options.build_type == "release"
    assert options.cuda_architectures == ("7.5",)


@pytest.mark.parametrize(
    "kwargs",
    (
        {"build_type": "unsupported", "cuda_architectures": ("12.0",)},
        {"build_type": "release", "cuda_architectures": ()},
        {"build_type": "release", "cuda_architectures": ("12",)},
        {"build_type": "release", "cuda_architectures": ("12.0",), "extra_cxx_flags": ["/O2"]},
        {"build_type": "release", "cuda_architectures": ("12.0",), "verification_callbacks": 1},
    ),
)
def test_build_options_reject_invalid_direct_construction(kwargs: dict[str, object]) -> None:
    """Validate native build policy at the direct constructor boundary."""

    with pytest.raises(CATConfigurationError):
        build.BuildOptions(**kwargs)


def test_build_extension_child_preserves_parent_environment(tmp_path: Path) -> None:
    """Native preparation failure in the child cannot mutate the caller environment."""

    before = dict(os.environ)
    with pytest.raises(CATSetupError, match="CAT native build child failed"):
        build.build_extension(tmp_path, tmp_path / "output", build.BuildOptions("release", ("12.0",)))
    assert dict(os.environ) == before


def test_native_build_profile_rejects_unknown_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject an undeclared native build profile before native setup."""

    monkeypatch.setenv("CAT_NATIVE_BUILD_PROFILE", "unknown")

    with pytest.raises(CATSetupError, match="CAT_NATIVE_BUILD_PROFILE"):
        build.native_build_profile()


def test_laptop_profile_rejects_scientific_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the laptop profile outside every scientific execution route."""

    monkeypatch.setenv("CAT_NATIVE_BUILD_PROFILE", "laptop_cuda126")

    with pytest.raises(CATSetupError, match="development-only"):
        build.require_release_scientific_profile()


def test_cusolver_link_flags_are_explicit_and_required(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Native builds link directly to the selected toolkit's cuSOLVER library."""
    monkeypatch.setattr(build, "_cuda_home_path", lambda: tmp_path)
    monkeypatch.setattr(build.os, "name", "nt")
    with pytest.raises(CATSetupError, match="cuSOLVER library is required"):
        build._cusolver_link_flags()
    library = tmp_path / "lib" / "x64" / "cusolver.lib"
    library.parent.mkdir(parents=True)
    library.touch()
    assert build._cusolver_link_flags() == [f"/LIBPATH:{library.parent}", "cusolver.lib"]


def test_solver_link_flags_reach_both_recipes_and_build_identity() -> None:
    """The explicit dependency is part of each build recipe and its cache identity."""
    source = Path("src/cat/kernels/build.py").read_text(encoding="utf-8")
    assert 'extra_ldflags = _cusolver_link_flags()' in source
    assert '"effective_link_flags": tuple(extra_ldflags)' in source
    assert 'extra_link_args=[*extra_ldflags' in source
    assert 'prepare_ldflags(extra_ldflags or []' in source


def test_registration_rejects_name_only_attribute(monkeypatch: pytest.MonkeyPatch) -> None:
    """An attribute without a dispatcher schema cannot satisfy native setup."""
    monkeypatch.setattr(registration.torch, "ops", SimpleNamespace(CAT=SimpleNamespace(
                        nonexistent_contract_probe=lambda: None)))
    with pytest.raises(CATSetupError, match="nonexistent_contract_probe"):
        registration.require_registered_ops(("nonexistent_contract_probe",))


def test_registration_rejects_missing_operation() -> None:
    """A missing requested schema names the absent operation in its setup error."""
    with pytest.raises(CATSetupError, match="nonexistent_contract_probe"):
        registration.require_registered_ops(("nonexistent_contract_probe",))


def test_registration_rejects_real_schema_without_implementation() -> None:
    """A dispatcher schema alone does not provide an executable native operation."""
    name = "contract_probe_" + uuid4().hex
    library = torch.library.Library("CAT", "FRAGMENT")
    try:
        library.define(name + "(Tensor input) -> Tensor")
        with pytest.raises(CATSetupError, match=name):
            registration.require_registered_ops((name,))
    finally:
        library._destroy()


@pytest.fixture
def prepared_windows_paths(
                            tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                            ) -> tuple[build.WindowsBuildEnvironment, Path, Path]:
    """Provide isolated tool directories and compiler environment without running vcvars."""
    resolved = build.WindowsBuildEnvironment(
                                            cuda_home=tmp_path / "CUDA",
                                            vcvars_script=tmp_path / "vcvars64.bat",
                                            vcvars_version="14.44",
                                            msvc_bin=tmp_path / "msvc",
                                            windows_sdk_bin=tmp_path / "sdk",
                                            )
    caller = tmp_path / "caller Ninja tools"
    vcvars = tmp_path / "vcvars tools"
    for directory in (resolved.msvc_bin, resolved.windows_sdk_bin, caller, vcvars):
        directory.mkdir()
    _touch(resolved.msvc_bin / "cl.exe")
    _touch(resolved.windows_sdk_bin / "rc.exe")
    monkeypatch.setattr(build.os, "name", "nt")
    monkeypatch.setattr(build.torch.version, "cuda", "12.8")
    monkeypatch.setattr("torch.utils.cpp_extension.CUDA_HOME", None)
    for key in ("PATH", "CUDA_HOME", "CUDA_PATH", "DISTUTILS_USE_SDK", "INCLUDE"):
        monkeypatch.setenv(key, "")
    monkeypatch.setenv("PATH", str(caller))
    monkeypatch.setattr(build, "_discover_windows_build_environment", lambda version: resolved)
    monkeypatch.setattr(build, "_load_vcvars_environment", lambda script, version, **_kwargs: {
                        "PATH": str(vcvars), "INCLUDE": "compiler includes",
                        })
    return resolved, caller, vcvars


def test_prepare_environment_preserves_caller_ninja(
                        prepared_windows_paths: tuple[build.WindowsBuildEnvironment, Path, Path],
                        ) -> None:
    """Caller Ninja remains discoverable when vcvars replaces PATH, including spaces."""
    resolved, caller, _ = prepared_windows_paths
    _touch(caller / "ninja.exe")
    build._prepare_native_build_environment()
    assert Path(build.shutil.which("ninja")) == caller / "ninja.exe"
    assert build.os.environ["INCLUDE"] == "compiler includes"
    assert build.os.environ["CUDA_HOME"] == str(resolved.cuda_home)
    assert build.os.environ["CUDA_PATH"] == str(resolved.cuda_home)
    assert build.os.environ["DISTUTILS_USE_SDK"] == "1"


def test_prepare_environment_keeps_compiler_precedence(
                        prepared_windows_paths: tuple[build.WindowsBuildEnvironment, Path, Path],
                        ) -> None:
    """The retained Ninja directory cannot override the selected compiler or SDK."""
    resolved, caller, _ = prepared_windows_paths
    for name in ("ninja.exe", "cl.exe", "rc.exe"):
        _touch(caller / name)
    build._prepare_native_build_environment()
    assert build.os.environ["PATH"].split(build.os.pathsep)[:3] == [
                        str(resolved.msvc_bin), str(resolved.windows_sdk_bin), str(caller),
                        ]
    assert Path(build.shutil.which("cl")) == resolved.msvc_bin / "cl.exe"
    assert Path(build.shutil.which("rc")) == resolved.windows_sdk_bin / "rc.exe"


def test_prepare_environment_accepts_vcvars_only_ninja(
                        prepared_windows_paths: tuple[build.WindowsBuildEnvironment, Path, Path],
                        ) -> None:
    """Ninja supplied only by vcvars remains discoverable."""
    _, _, vcvars = prepared_windows_paths
    _touch(vcvars / "ninja.exe")
    build._prepare_native_build_environment()
    assert Path(build.shutil.which("ninja")) == vcvars / "ninja.exe"


def test_prepare_environment_does_not_invent_missing_ninja(
                        prepared_windows_paths: tuple[build.WindowsBuildEnvironment, Path, Path],
                        ) -> None:
    """Compiler setup leaves an absent Ninja absent."""
    build._prepare_native_build_environment()
    assert build.shutil.which("ninja") is None


def test_prepare_environment_preserves_ninja_on_repeat(
                        prepared_windows_paths: tuple[build.WindowsBuildEnvironment, Path, Path],
                        ) -> None:
    """Repeated setup preserves the same tools without duplicate path entries."""
    _, caller, _ = prepared_windows_paths
    _touch(caller / "ninja.exe")
    build._prepare_native_build_environment()
    first_path = build.os.environ["PATH"]
    build._prepare_native_build_environment()
    assert build.os.environ["PATH"] == first_path
    assert Path(build.shutil.which("ninja")) == caller / "ninja.exe"


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


def _case_root(repository_root: Path, case_name: str) -> Path:
    root = repository_root / "temp" / "native-build-env-tests" / f"{case_name}-{uuid4().hex[:8]}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _fake_cuda(root: Path, version: str) -> Path:
    cuda_home = root / f"v{version}"
    _touch(cuda_home / "bin" / "nvcc.exe")
    return cuda_home


def _fake_vs(root: Path, toolset: str) -> Path:
    vs_root = root / "18" / "Community"
    _touch(vs_root / "VC" / "Auxiliary" / "Build" / "vcvars64.bat")
    bin_dir = vs_root / "VC" / "Tools" / "MSVC" / toolset / "bin" / "Hostx64" / "x64"
    _touch(bin_dir / "cl.exe")
    _touch(bin_dir / "link.exe")
    return vs_root


def _fake_windows_kit(root: Path, version: str) -> Path:
    sdk_bin = root / "bin" / version / "x64"
    _touch(sdk_bin / "rc.exe")
    return sdk_bin


def test_windows_build_environment_prefers_matching_cuda_and_msvc_1444(
    repository_root: Path,
) -> None:
    root = _case_root(repository_root, "ok")
    cuda_root = root / "CUDA"
    _fake_cuda(cuda_root, "12.8")
    _fake_cuda(cuda_root, "13.1")
    vs_base = root / "Microsoft Visual Studio"
    _fake_vs(vs_base, "14.44.35207")
    _fake_vs(vs_base, "14.50.35717")
    sdk_root = root / "Windows Kits" / "10"
    _fake_windows_kit(sdk_root, "10.0.19041.0")
    newest_sdk_bin = _fake_windows_kit(sdk_root, "10.0.26100.0")

    resolved = _discover_windows_build_environment(
        "12.8",
        cuda_roots=(cuda_root,),
        visual_studio_roots=(vs_base,),
        windows_kits_roots=(sdk_root,),
        env={},
    )

    assert resolved.cuda_home == (cuda_root / "v12.8").resolve()
    assert resolved.vcvars_version == "14.44"
    assert resolved.msvc_bin == (
        vs_base / "18" / "Community" / "VC" / "Tools" / "MSVC" / "14.44.35207" / "bin" / "Hostx64" / "x64"
    ).resolve()
    assert resolved.windows_sdk_bin == newest_sdk_bin.resolve()


def test_windows_build_environment_rejects_missing_msvc_1444(
    repository_root: Path,
) -> None:
    root = _case_root(repository_root, "missing-msvc")
    cuda_root = root / "CUDA"
    _fake_cuda(cuda_root, "12.8")
    vs_base = root / "Microsoft Visual Studio"
    _fake_vs(vs_base, "14.29.30133")
    sdk_root = root / "Windows Kits" / "10"
    _fake_windows_kit(sdk_root, "10.0.26100.0")

    with pytest.raises(CATSetupError, match="MSVC 14.44"):
        _discover_windows_build_environment(
            "12.8",
            cuda_roots=(cuda_root,),
            visual_studio_roots=(vs_base,),
            windows_kits_roots=(sdk_root,),
            env={},
        )


def test_cuda_home_must_match_active_torch_cuda_version(
    repository_root: Path,
) -> None:
    """CUDA toolkit discovery rejects a CUDA_HOME version mismatch."""

    root = _case_root(repository_root, "cuda-version")
    cuda_root = root / "CUDA"
    wrong_home = _fake_cuda(cuda_root, "12.7")

    with pytest.raises(CATSetupError, match="PyTorch CUDA 12.8"):
        _resolve_cuda_home(
            "12.8",
            cuda_roots=(root / "empty-cuda-root",),
            env={"CUDA_HOME": str(wrong_home)},
        )


def test_windows_build_environment_rejects_missing_resource_compiler(
    repository_root: Path,
) -> None:
    root = _case_root(repository_root, "missing-rc")
    cuda_root = root / "CUDA"
    _fake_cuda(cuda_root, "12.8")
    vs_base = root / "Microsoft Visual Studio"
    _fake_vs(vs_base, "14.44.35207")
    sdk_root = root / "Windows Kits" / "10"
    (sdk_root / "bin" / "10.0.26100.0" / "x64").mkdir(parents=True)

    with pytest.raises(CATSetupError, match="rc.exe"):
        _discover_windows_build_environment(
            "12.8",
            cuda_roots=(cuda_root,),
            visual_studio_roots=(vs_base,),
            windows_kits_roots=(sdk_root,),
            env={},
        )


def test_vcvars_environment_rejects_failed_process_without_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class Completed:
        returncode = 1
        stdout = None
        stderr = None

    monkeypatch.setattr("cat.kernels.build.subprocess.run", lambda *_args, **_kwargs: Completed())

    with pytest.raises(CATSetupError, match="Failed to initialise MSVC 14.44 build environment"):
        _load_vcvars_environment(tmp_path / "vcvars64.bat", "14.44")


def test_vcvars_environment_rejects_success_without_stdout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class Completed:
        returncode = 0
        stdout = None
        stderr = None

    monkeypatch.setattr("cat.kernels.build.subprocess.run", lambda *_args, **_kwargs: Completed())

    with pytest.raises(CATSetupError, match="produced no environment output"):
        _load_vcvars_environment(tmp_path / "vcvars64.bat", "14.44")


def test_vcvars_environment_rejects_success_without_assignments(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class Completed:
        returncode = 0
        stdout = "Microsoft Visual Studio environment\nReady\n"
        stderr = None

    monkeypatch.setattr("cat.kernels.build.subprocess.run", lambda *_args, **_kwargs: Completed())

    with pytest.raises(CATSetupError, match="produced no KEY=VALUE environment lines"):
        _load_vcvars_environment(tmp_path / "vcvars64.bat", "14.44")


def test_vcvars_environment_parses_key_value_lines(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class Completed:
        returncode = 0
        stdout = "banner\nPATH=C:\\Tools\nINCLUDE=C:\\Include\n"
        stderr = None

    monkeypatch.setattr("cat.kernels.build.subprocess.run", lambda *_args, **_kwargs: Completed())

    assert _load_vcvars_environment(tmp_path / "vcvars64.bat", "14.44") == {
        "PATH": "C:\\Tools",
        "INCLUDE": "C:\\Include",
    }


def test_vcvars_environment_replaces_decode_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, object] = {}

    class Completed:
        returncode = 0
        stdout = "PATH=C:\\Tools\n"
        stderr = None

    def fake_run(*_args: object, **kwargs: object) -> Completed:
        captured.update(kwargs)
        return Completed()

    monkeypatch.setattr("cat.kernels.build.subprocess.run", fake_run)

    assert _load_vcvars_environment(tmp_path / "vcvars64.bat", "14.44") == {"PATH": "C:\\Tools"}
    assert captured["text"] is True
    assert captured["errors"] == "replace"


def test_probe_cuda_rejects_non_cuda_device() -> None:
    with pytest.raises(CATSetupError, match="explicit CUDA device"):
        registration.probe_cuda("cpu")


def test_probe_cuda_rejects_missing_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registration.torch.cuda, "is_available", lambda: False)

    with pytest.raises(CATSetupError, match="available CUDA device"):
        registration.probe_cuda("cuda:0")


def test_probe_cuda_rejects_out_of_range_cuda_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registration.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(registration.torch.cuda, "device_count", lambda: 1)

    with pytest.raises(CATSetupError, match="outside available devices"):
        registration.probe_cuda("cuda:1")


def test_probe_cuda_rejects_op_that_does_not_change_token(monkeypatch: pytest.MonkeyPatch) -> None:
    class Token:
        def item(self) -> int:
            return 0

    monkeypatch.setattr(registration.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(registration.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(registration, "require_registered_ops", lambda _ops: None)
    monkeypatch.setattr(registration.torch, "zeros", lambda *_args, **_kwargs: Token())
    monkeypatch.setattr(registration.torch.cuda, "synchronize", lambda _device: None)
    monkeypatch.setattr(
        registration.torch,
        "ops",
        SimpleNamespace(CAT=SimpleNamespace(probe_cuda=lambda _token: None)),
    )

    with pytest.raises(CATSetupError, match="did not update device token"):
        registration.probe_cuda("cuda:0")


@pytest.mark.cuda
def test_compiled_cuda_probe_executes_registered_op_on_cuda_device() -> None:
    if not torch.cuda.is_available():
        raise CATSetupError("CAT compiled CUDA probe test requires an available CUDA device.")
    prepared_root = Path(os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"))
    prepared = []
    if prepared_root.exists():
        for manifest_path in prepared_root.rglob("cat_lowrank_native.identity.json"):
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                payload = manifest["build_identity_payload"]
                binary = Path(manifest["binary_path"])
            except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue
            if payload.get("build_options", {}).get("cuda_architectures") == ["12.0"] and binary.is_file():
                prepared.append(manifest_path)
    if not prepared:
        pytest.fail("CAT compiled CUDA probe requires a prepared native identity manifest.")
    ensure_lowrank_extension_loaded(".", str(prepared_root))
    device = torch.device("cuda")
    token = torch.zeros(1, dtype=torch.uint8, device=device)

    torch.ops.CAT.probe_cuda(token)
    torch.cuda.synchronize(device)

    assert int(token.item()) == 1


@pytest.mark.cuda
def test_fresh_process_loads_prepared_binary_without_discovery() -> None:
    """A fresh worker loads the real release binary and executes CUDA with discovery disabled."""
    root = Path(__file__).resolve().parents[2]
    child = r'''
import json
import os
import sys
import importlib.abc
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack
import torch
os.environ.pop("CUDA_HOME", None)
os.environ.pop("CUDA_PATH", None)

class NoBuildImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch.utils.cpp_extension" or fullname.startswith("setuptools"):
            raise AssertionError("Runtime imported build-only module " + fullname)
        return None

sys.meta_path.insert(0, NoBuildImports())

def forbidden(*args, **kwargs):
    raise AssertionError("Prepared worker attempted build or external discovery")

with ExitStack() as stack:
    for target in ("shutil.which", "subprocess.run", "subprocess.Popen",
                   "subprocess.check_output", "urllib.request.urlopen", "torch.profiler.profile"):
        stack.enter_context(patch(target, forbidden))
    from cat.kernels import build, registration
    for name in ("_prepare_native_build_environment", "_discover_windows_build_environment",
                 "_toolchain_identity_payload", "_native_build_identity", "build_extension"):
        stack.enter_context(patch.object(build, name, forbidden))
    binary = build.ensure_lowrank_extension_loaded(".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"))
    registration.require_registered_ops(("probe_cuda", "embedding_selected_backward_values_out"))
    registration.probe_cuda("cuda:0")
    assert torch._C._dispatch_find_schema_or_throw("CAT::probe_cuda", "").schema().name == "CAT::probe_cuda"
    assert Path(binary).is_file()
    assert "torch.utils.cpp_extension" not in sys.modules
    assert Path(binary) == Path(os.environ["CAT_EXPECTED_TEST_BINARY"])
    assert sys.dont_write_bytecode and os.environ["PYTHONDONTWRITEBYTECODE"] == "1"
    print(json.dumps({"binary": str(binary), "cuda_probe": True, "bytecode_disabled": True}))
'''
    expected = build.ensure_lowrank_extension_loaded(".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"))
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CAT_EXPECTED_TEST_BINARY=str(expected))
    result = subprocess.run([sys.executable, "-B", "-c", child], cwd=root, text=True,
                            capture_output=True, timeout=90, check=False, env=environment)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["cuda_probe"] is True
    assert report["bytecode_disabled"] is True
    assert Path(report["binary"]).is_file()


@pytest.mark.cuda
def test_fresh_process_memory_capacity_loads_before_workspace_query() -> None:
    """Memory sizing loads the prepared extension before querying native workspace sizes."""
    root = Path(__file__).resolve().parents[2]
    child = r'''
import json
import os
import sys
from pathlib import Path

from cat.kernels import build

assert build._LOADED_BINARY is None
original_query = build.query_workspace_sizes

def checked_query(operation, **static_dimensions):
    assert build._LOADED_BINARY is not None
    return original_query(operation, **static_dimensions)

build.query_workspace_sizes = checked_query
from cat.estimators.lowrank_diagonal import estimate_lowrank_memory_capacity

estimate = estimate_lowrank_memory_capacity(
    dimension=8,
    r_max=1,
    dtype_bytes=4,
    optimiser_state_multiplier=0,
    active_set_regime="always_all_active",
)
assert estimate.observation_workspace_bytes >= 0
binary = build._LOADED_BINARY
assert binary is not None and Path(binary).is_file()
assert sys.dont_write_bytecode and os.environ["PYTHONDONTWRITEBYTECODE"] == "1"
print(json.dumps({"binary": str(binary), "workspace_query_after_load": True}))
'''
    expected = build.ensure_lowrank_extension_loaded(
        ".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions")
    )
    environment = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        TORCH_EXTENSIONS_DIR=os.environ["TORCH_EXTENSIONS_DIR"],
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", child],
        cwd=root,
        text=True,
        capture_output=True,
        timeout=90,
        check=False,
        env=environment,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["workspace_query_after_load"] is True
    assert Path(report["binary"]) == expected


@pytest.mark.cuda
@pytest.mark.parametrize("defect", (
    "binary_bytes", "binary_path", "missing_manifest", "malformed_json", "empty_payload",
    "build_digest", "toolchain_digest", "source_digest", "source_bytes", "source_list",
    "extension_name", "build_options", "runtime_abi", "architecture", "replacement",
))
def test_real_prepared_identity_rejection(defect: str, tmp_path: Path) -> None:
    """Load a real copied binary before isolating one identity defect in a fresh worker."""
    child = r'''
import json
import os
import shutil
import sys
from pathlib import Path
from cat.common import CATSetupError
from cat.kernels import build, loader

assert sys.dont_write_bytecode and os.environ["PYTHONDONTWRITEBYTECODE"] == "1"
root = Path(os.environ["CAT_IDENTITY_CASE_ROOT"])
defect = os.environ["CAT_IDENTITY_DEFECT"]
original_root = Path(os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"))
original_manifest = build._prepared_identity_manifest_path(original_root)
manifest = json.loads(original_manifest.read_text(encoding="utf-8"))
original_binary = Path(manifest["binary_path"])
options = build.BuildOptions("release", ("12.0",))
source_root = root / "source"
for source in build._extension_source_paths(Path.cwd(), options):
    destination = source_root / source.relative_to(Path.cwd())
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
prepared = source_root / "temp" / "torch_extensions" / "prep_env"
prepared.mkdir(parents=True)
manifest["source_digest"] = build._sources_digest(build._extension_source_paths(source_root, options))
manifest["build_identity_payload"]["source_digest"] = manifest["source_digest"]
manifest["toolchain_digest"] = build._stable_digest(manifest["toolchain_identity_payload"])
manifest["build_identity_digest"] = build._stable_digest(manifest["build_identity_payload"])
identity_dir = prepared / f"{build._EXTENSION_NAME}_{manifest['build_identity_digest'][:16]}"
identity_dir.mkdir()
binary = identity_dir / original_binary.name
shutil.copy2(original_binary, binary)
path = identity_dir / "cat_lowrank_native.identity.json"
manifest["binary_path"] = str(binary.resolve())

def save(reseal=True):
    if reseal:
        manifest["toolchain_digest"] = build._stable_digest(manifest["toolchain_identity_payload"])
        manifest["build_identity_digest"] = build._stable_digest(manifest["build_identity_payload"])
    path.write_text(json.dumps(manifest), encoding="utf-8")

save()
assert build.inspect_prepared_extension(source_root, prepared, options).binary_path == binary.resolve()
expected = ""
inspect_only = False
if defect == "binary_bytes":
    altered = root / "altered"
    altered.mkdir()
    copied_binary = altered / binary.name
    shutil.copy2(binary, copied_binary)
    with copied_binary.open("ab") as stream:
        stream.write(b"changed")
    manifest["binary_path"] = str(copied_binary.resolve())
    path = altered / path.name
    binary = copied_binary
    save()
    expected = "binary hash"
    inspect_only = True
elif defect == "binary_path":
    manifest["binary_path"] = str(root / "other.pyd")
    save()
    expected = "targets another binary"
    inspect_only = True
elif defect == "missing_manifest":
    path.rename(path.with_suffix(".saved"))
    expected = "exactly one prepared identity"
elif defect == "malformed_json":
    path.write_text("{", encoding="utf-8")
    expected = "exactly one prepared identity"
elif defect == "empty_payload":
    manifest["build_identity_payload"] = {}
    save()
    expected = "exactly one prepared identity"
elif defect in ("build_digest", "toolchain_digest"):
    key = "build_identity_digest" if defect == "build_digest" else "toolchain_digest"
    manifest[key] = "0" * 64
    save(False)
    expected = "Malformed" if defect == "toolchain_digest" else "exactly one prepared identity"
elif defect == "source_digest":
    manifest["source_digest"] = "0" * 64
    save()
    expected = "Malformed"
elif defect == "source_bytes":
    source = build._extension_source_paths(source_root, options)[0]
    source.write_bytes(source.read_bytes() + b"\n// Changed copied source\n")
    expected = "source identity is stale"
elif defect == "source_list":
    manifest["build_identity_payload"]["sources"] = []
    save()
    expected = "exactly one prepared identity"
elif defect == "extension_name":
    manifest["build_identity_payload"]["extension_name"] = "other_extension"
    save()
    expected = "exactly one prepared identity"
elif defect == "build_options":
    manifest["build_identity_payload"]["build_options"]["build_type"] = "debug"
    save()
    expected = "exactly one prepared identity"
elif defect == "runtime_abi":
    manifest["toolchain_identity_payload"]["python_abi"] = "other-abi"
    manifest["build_identity_payload"]["toolchain_identity"] = manifest["toolchain_identity_payload"]
    save()
    expected = "exactly one prepared identity"
elif defect == "architecture":
    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0"
    expected = "CUDA architecture differs"
elif defect == "replacement":
    replacement = root / "replacement"
    replacement.mkdir()
    copied_binary = replacement / binary.name
    shutil.copy2(binary, copied_binary)
    manifest["binary_path"] = str(copied_binary.resolve())
    path = replacement / path.name
    prepared = replacement
    save()
    expected = "repository-owned preparation directory"
else:
    raise AssertionError(defect)
try:
    if inspect_only:
        loader.inspect_extension_identity(binary)
    else:
        build.inspect_prepared_extension(source_root, prepared, options)
except CATSetupError as error:
    assert expected.lower() in str(error).lower(), str(error)
else:
    raise AssertionError("Accepted invalid prepared identity " + defect)
print(json.dumps({"defect": defect, "baseline_cuda_probe": True, "rejected": True,
                  "bytecode_disabled": sys.dont_write_bytecode}))
'''
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CAT_IDENTITY_DEFECT=defect,
                       CAT_IDENTITY_CASE_ROOT=str(tmp_path))
    result = subprocess.run([sys.executable, "-B", "-c", child],
                            cwd=Path(__file__).resolve().parents[2], text=True,
                            capture_output=True, timeout=30, check=False, env=environment)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report == {"defect": defect, "baseline_cuda_probe": True,
                      "rejected": True, "bytecode_disabled": True}
