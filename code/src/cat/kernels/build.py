"""Build the CAT extension and query construction-only workspace sizes."""

from __future__ import annotations

import errno
import hashlib
import json
import math
import multiprocessing
import os as _process_os
import platform
import re
import shutil
import signal
import subprocess
import sys
import sysconfig
import tempfile
import time
from dataclasses import dataclass
from types import MappingProxyType
from pathlib import Path
from typing import Any, Mapping

import torch

from cat.common import CATConfigurationError, CATSetupError


class _BuildOS:
    """Mutable platform view for build policy without changing process-global os.name."""

    def __init__(self) -> None:
        """Initialise the _BuildOS from the supplied arguments."""
        self.name = _process_os.name
        self.environ = _process_os.environ
        self.pathsep = _process_os.pathsep


os = _BuildOS()


@dataclass(frozen=True)
class BuildOptions:
    """Resolved native build settings from GPU_env/build_kernels.toml."""

    build_type: str
    cuda_architectures: tuple[str, ...]
    extra_cxx_flags: tuple[str, ...] = ()
    extra_cuda_flags: tuple[str, ...] = ()
    verification_callbacks: bool = False

    def __post_init__(self) -> None:
        """Reject direct construction that bypasses native build policy."""

        if self.build_type not in {"debug", "release"}:
            raise CATConfigurationError(f"unsupported native build type: {self.build_type!r}")
        if type(self.cuda_architectures) is not tuple or not self.cuda_architectures:
            raise CATConfigurationError("cuda_architectures must be a non-empty tuple")
        if any(
            type(architecture) is not str or re.fullmatch(r"[0-9]+\.[0-9]+", architecture) is None
            for architecture in self.cuda_architectures
        ):
            raise CATConfigurationError("cuda_architectures must contain canonical numeric strings")
        if tuple(dict.fromkeys(self.cuda_architectures)) != self.cuda_architectures:
            raise CATConfigurationError("cuda_architectures must not contain duplicates")
        for name, flags in (
            ("extra_cxx_flags", self.extra_cxx_flags),
            ("extra_cuda_flags", self.extra_cuda_flags),
        ):
            if type(flags) is not tuple or any(type(flag) is not str for flag in flags):
                raise CATConfigurationError(f"{name} must be an immutable tuple of strings")
        if type(self.verification_callbacks) is not bool:
            raise CATConfigurationError("verification_callbacks must be a Boolean")


@dataclass(frozen=True)
class NativeBuildProfile:
    """Declare one permitted native CUDA development or release toolchain."""

    name: str
    torch_cuda_version: str
    msvc_toolset_prefix: str
    cuda_architectures: tuple[str, ...]
    device_compute_capability: str
    scientific_execution: bool


@dataclass(frozen=True)
class WorkspacePlan:
    """Construction-time native workspace byte plan."""

    algorithm_workspace_bytes: int
    solver_workspace_bytes: int
    algorithm_workspace_alignment: int = 256
    solver_workspace_alignment: int = 256


@dataclass(frozen=True)
class WindowsBuildEnvironment:
    """Resolved CUDA/MSVC/SDK paths for one Windows native extension build."""

    cuda_home: Path
    vcvars_script: Path
    vcvars_version: str
    msvc_bin: Path
    windows_sdk_bin: Path


@dataclass(frozen=True)
class NativeBuildLayout:
    """Resolved output paths for one native extension build."""

    repo_root: Path
    kernel_source_root: Path
    output_root: Path
    build_dir: Path
    non_ninja_temp_dir: Path


@dataclass(frozen=True)
class NativeBuildIdentity:
    """Structured native build identity and its stable digests."""

    source_digest: str
    toolchain_digest: str
    build_identity_digest: str
    build_identity_payload: Mapping[str, Any]
    toolchain_identity_payload: Mapping[str, Any]


@dataclass(frozen=True)
class NativeBuildProcess:
    """One process row used to protect native build lock cleanup."""

    process_id: int
    image_name: str
    command_line: str | None


@dataclass(frozen=True)
class NativeNinjaTarget:
    """One generated Ninja target and its source evidence."""

    kind: str
    name: str
    source_path: Path | None = None


_EXTENSION_NAME = "cat_lowrank_native"
_CAT_NATIVE_SOURCES = (
    "src/cat/kernels/cpp/bindings.cpp",
    "src/cat/kernels/cpp/selection.cpp",
    "src/cat/kernels/cpp/exact_linear.cpp",
    "src/cat/kernels/cpp/exact_convolution.cpp",
    "src/cat/kernels/cpp/exact_pooling.cpp",
    "src/cat/kernels/cpp/exact_batchnorm.cpp",
    "src/cat/kernels/cpp/exact_attention.cpp",
    "src/cat/kernels/cpp/exact_moe.cpp",
    "src/cat/kernels/cpp/exact_dropout.cpp",
    "src/cat/kernels/cpp/exact_embedding.cpp",
    "src/cat/kernels/cpp/exact_residual.cpp",
    "src/cat/kernels/cpp/estimation.cpp",
    "src/cat/kernels/cpp/optimisation.cpp",
    "src/cat/kernels/cpp/observation.cpp",
    "src/cat/kernels/cpp/graph_scaling.cpp",
    "src/cat/kernels/cuda/selection.cu",
    "src/cat/kernels/cuda/exact_acquisition.cu",
    "src/cat/kernels/cuda/estimation.cu",
    "src/cat/kernels/cuda/optimisation.cu",
    "src/cat/kernels/cuda/observation.cu",
    "src/cat/kernels/cuda/graph_scaling.cu",
)
_CAT_VERIFICATION_SOURCES = (
    "src/cat/kernels/cpp/verification.cpp",
)
_REQUIRED_VERIFICATION_OPS = (
    "verification_start",
    "verification_stop",
    "verification_set_section",
    "verification_clear_section",
    "verification_records",
    "verification_had_overflow",
    "verification_record_count",
)
_LOADED_BINARY: Path | None = None
_NATIVE_BUILD_PROFILES = {
    "release_5090": NativeBuildProfile(
        name="release_5090",
        torch_cuda_version="12.8",
        msvc_toolset_prefix="14.44",
        cuda_architectures=("12.0",),
        device_compute_capability="12.0",
        scientific_execution=True,
    ),
    "laptop_cuda126": NativeBuildProfile(
        name="laptop_cuda126",
        torch_cuda_version="12.6",
        msvc_toolset_prefix="14.29",
        cuda_architectures=("7.5",),
        device_compute_capability="7.5",
        scientific_execution=False,
    ),
}


def native_build_profile() -> NativeBuildProfile:
    """Return the explicitly selected native build profile."""

    name = os.environ.get("CAT_NATIVE_BUILD_PROFILE", "release_5090")
    try:
        return _NATIVE_BUILD_PROFILES[name]
    except KeyError as exc:
        raise CATSetupError(
            f"CAT_NATIVE_BUILD_PROFILE must be one of {sorted(_NATIVE_BUILD_PROFILES)}, got {name!r}."
        ) from exc


def require_release_scientific_profile() -> None:
    """Reject development-only profiles before scientific execution or qualification."""

    profile = native_build_profile()
    if not profile.scientific_execution:
        raise CATSetupError(
            f"Native build profile {profile.name!r} is development-only and cannot execute scientific routes."
        )
_IDENTITY_MANIFEST_NAME = "cat_lowrank_native.identity.json"
_NINJA_STALE_MARKER_NAME = "cat_lowrank_native.ninja_build.json"
_NATIVE_SUBPROCESS_TIMEOUT_SECONDS = 10.0
_DEFAULT_NATIVE_BUILD_DEADLINE_SECONDS = 300.0
_NINJA_COMMAND_INTENT = "cat_native_ninja_target_controller"
_NAMED_BUILD_PROCESSES = frozenset(
    {
        "python",
        "uv",
        "ninja",
        "cl",
        "link",
        "nvcc",
        "ptxas",
        "cmd",
        "powershell",
    }
)


def _repo_root(source_root: str | Path) -> Path:
    """Implement the repo root operation for the supplied inputs."""
    root = Path(source_root).resolve()
    return root if (root / "src" / "cat").is_dir() else root.parent.parent.parent


def _require_cuda_build() -> None:
    """Implement the require cuda build operation for the supplied inputs."""
    if not torch.cuda.is_available():
        raise CATSetupError("CUDA is required for CAT native extension build.")
    if torch.version.cuda is None:
        raise CATSetupError("The active PyTorch build has no CUDA toolkit support.")
    profile = native_build_profile()
    if torch.version.cuda != profile.torch_cuda_version:
        raise CATSetupError(
            f"Native build profile {profile.name!r} requires PyTorch CUDA {profile.torch_cuda_version}, "
            f"got {torch.version.cuda}."
        )
    capability = torch.cuda.get_device_capability()
    observed_capability = f"{capability[0]}.{capability[1]}"
    if observed_capability != profile.device_compute_capability:
        raise CATSetupError(
            f"Native build profile {profile.name!r} requires compute capability "
            f"{profile.device_compute_capability}, got {observed_capability}."
        )
    if os.environ.get("CUDA_HOME") is None and os.environ.get("CUDA_PATH") is None:
        from torch.utils.cpp_extension import CUDA_HOME

        if CUDA_HOME is None:
            raise CATSetupError("CUDA toolkit was not found; CAT native build cannot proceed.")


def _prepare_native_build_environment(deadline_seconds: float | None = None) -> None:
    """Apply host build environment needed before torch native extension setup."""

    import torch.utils.cpp_extension as torch_cpp_extension

    if os.name != "nt":
        return
    if torch.version.cuda is None:
        return
    caller_ninja = shutil.which("ninja")
    resolved = _discover_windows_build_environment(torch.version.cuda)
    vcvars_environment = _load_vcvars_environment(
        resolved.vcvars_script,
        resolved.vcvars_version,
        timeout_seconds=deadline_seconds or _NATIVE_SUBPROCESS_TIMEOUT_SECONDS,
    )
    os.environ.update(vcvars_environment)
    os.environ["CUDA_HOME"] = str(resolved.cuda_home)
    os.environ["CUDA_PATH"] = str(resolved.cuda_home)
    os.environ["DISTUTILS_USE_SDK"] = "1"
    tool_paths = (resolved.msvc_bin, resolved.windows_sdk_bin)
    if caller_ninja is not None:
        tool_paths += (Path(caller_ninja).resolve().parent,)
    _prepend_path(tool_paths)
    torch_cpp_extension.CUDA_HOME = str(resolved.cuda_home)


def _discover_windows_build_environment(
    cuda_version: str,
    *,
    cuda_roots: tuple[Path, ...] | None = None,
    visual_studio_roots: tuple[Path, ...] | None = None,
    windows_kits_roots: tuple[Path, ...] | None = None,
    env: Mapping[str, str] | None = None,
) -> WindowsBuildEnvironment:
    """Resolve the supported Windows toolchain for CUDA extension builds."""

    environment = os.environ if env is None else env
    cuda_home = _resolve_cuda_home(cuda_version, cuda_roots=cuda_roots, env=environment)
    profile = native_build_profile()
    if cuda_version != profile.torch_cuda_version:
        raise CATSetupError(
            f"Native build profile {profile.name!r} requires CUDA toolkit {profile.torch_cuda_version}, "
            f"got {cuda_version}."
        )
    vs_root, vcvars_script, msvc_bin = _resolve_msvc(profile.msvc_toolset_prefix, visual_studio_roots)
    del vs_root
    windows_sdk_bin = _resolve_windows_sdk_bin(windows_kits_roots)
    return WindowsBuildEnvironment(
        cuda_home=cuda_home,
        vcvars_script=vcvars_script,
        vcvars_version=profile.msvc_toolset_prefix,
        msvc_bin=msvc_bin,
        windows_sdk_bin=windows_sdk_bin,
    )


def _resolve_cuda_home(
    cuda_version: str,
    *,
    cuda_roots: tuple[Path, ...] | None,
    env: Mapping[str, str],
) -> Path:
    """Implement the resolve cuda home operation for the supplied inputs."""
    candidates: list[Path] = []
    for name in ("CUDA_HOME", "CUDA_PATH"):
        value = env.get(name)
        if value:
            candidates.append(Path(value))
    roots = cuda_roots or _default_cuda_search_roots()
    target_name = f"v{cuda_version}"
    for root in roots:
        candidates.append(root if root.name == target_name else root / target_name)
    for candidate in candidates:
        if candidate.name != target_name:
            continue
        nvcc = candidate / "bin" / "nvcc.exe"
        if nvcc.is_file():
            return candidate.resolve()
    raise CATSetupError(
        f"CUDA toolkit {target_name} with bin/nvcc.exe is required for PyTorch CUDA {cuda_version}."
    )


def _default_cuda_search_roots() -> tuple[Path, ...]:
    """Implement the default cuda search roots operation for the supplied inputs."""
    program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    return (program_files / "NVIDIA GPU Computing Toolkit" / "CUDA",)


def _resolve_msvc(
    toolset_prefix: str,
    visual_studio_roots: tuple[Path, ...] | None,
) -> tuple[Path, Path, Path]:
    """Implement the resolve msvc operation for the supplied inputs."""
    for vs_root in _iter_visual_studio_roots(visual_studio_roots):
        vcvars_script = vs_root / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        tools_root = vs_root / "VC" / "Tools" / "MSVC"
        if not vcvars_script.is_file() or not tools_root.is_dir():
            continue
        toolsets = sorted(
            (
                path
                for path in tools_root.iterdir()
                if path.is_dir() and path.name.startswith(f"{toolset_prefix}.")
            ),
            key=lambda path: _version_key(path.name),
            reverse=True,
        )
        for toolset in toolsets:
            bin_dir = toolset / "bin" / "Hostx64" / "x64"
            if (bin_dir / "cl.exe").is_file() and (bin_dir / "link.exe").is_file():
                return vs_root.resolve(), vcvars_script.resolve(), bin_dir.resolve()
    raise CATSetupError(
        f"MSVC {toolset_prefix} x64 cl.exe/link.exe are required for the selected native build profile."
    )


def _iter_visual_studio_roots(visual_studio_roots: tuple[Path, ...] | None) -> tuple[Path, ...]:
    """Implement the iter visual studio roots operation for the supplied inputs."""
    if visual_studio_roots is not None:
        bases = visual_studio_roots
    else:
        bases = (
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Microsoft Visual Studio",
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio",
        )
    candidates: list[Path] = []
    for base in bases:
        if (base / "VC" / "Auxiliary" / "Build" / "vcvars64.bat").is_file():
            candidates.append(base)
        if not base.is_dir():
            continue
        for version_root in base.iterdir():
            if not version_root.is_dir():
                continue
            for edition_root in version_root.iterdir():
                if (edition_root / "VC" / "Auxiliary" / "Build" / "vcvars64.bat").is_file():
                    candidates.append(edition_root)
    return tuple(candidates)


def _resolve_windows_sdk_bin(windows_kits_roots: tuple[Path, ...] | None) -> Path:
    """Implement the resolve windows sdk bin operation for the supplied inputs."""
    roots = windows_kits_roots or (
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Windows Kits" / "10",
    )
    candidates: list[Path] = []
    for root in roots:
        bin_root = root / "bin"
        if not bin_root.is_dir():
            continue
        candidates.extend(path / "x64" for path in bin_root.iterdir() if path.is_dir())
    valid = sorted(
        (path for path in candidates if (path / "rc.exe").is_file()),
        key=lambda path: _version_key(path.parent.name),
        reverse=True,
    )
    if not valid:
        raise CATSetupError("Windows SDK x64 rc.exe is required for native extension linking.")
    return valid[0].resolve()


def _load_vcvars_environment(
    vcvars_script: Path,
    vcvars_version: str,
    *,
    timeout_seconds: float | None = _NATIVE_SUBPROCESS_TIMEOUT_SECONDS,
) -> dict[str, str]:
    """Implement the load vcvars environment operation for the supplied inputs."""
    command = f'cmd /d /c call "{vcvars_script}" -vcvars_ver={vcvars_version} >nul && set'
    completed = _run_native_subprocess(
        command,
        stage="MSVC environment discovery",
        check=False,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout_seconds,
    )
    stdout = completed.stdout or ""
    stderr = completed.stderr or ""
    if completed.returncode != 0:
        output = (stderr or stdout).strip()
        detail = " with output" if output else ""
        raise CATSetupError(
            f"Failed to initialise MSVC {vcvars_version} build environment with {vcvars_script}{detail}."
        )
    if not stdout.strip():
        raise CATSetupError(
            f"MSVC {vcvars_version} build environment with {vcvars_script} produced no environment output."
        )
    resolved: dict[str, str] = {}
    for line in stdout.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        resolved[key] = value
    if not resolved:
        raise CATSetupError(
            f"MSVC {vcvars_version} build environment with {vcvars_script} produced no KEY=VALUE environment lines."
        )
    return resolved


def _run_native_subprocess(command: Any, *, stage: str, **kwargs: Any) -> subprocess.CompletedProcess[str]:
    """Run one bounded native setup command and convert timeout into setup evidence."""

    try:
        return subprocess.run(command, **kwargs)
    except subprocess.TimeoutExpired as exc:
        timeout = kwargs.get("timeout")
        raise CATSetupError(
            f"CAT native {stage} timed out after {timeout!r} seconds. Command: {command!r}."
        ) from exc


def _prepend_path(paths: tuple[Path, ...]) -> None:
    """Implement the prepend path operation for the supplied inputs."""
    existing = os.environ.get("PATH", "")
    prefix = os.pathsep.join(str(path) for path in paths)
    os.environ["PATH"] = prefix + (os.pathsep + existing if existing else "")


def _version_key(value: str) -> tuple[int, ...]:
    """Implement the version key operation for the supplied inputs."""
    parts: list[int] = []
    for piece in value.split("."):
        try:
            parts.append(int(piece))
        except ValueError:
            break
    return tuple(parts)


def _source_path_identity(repo_root: Path, sources: list[Path]) -> tuple[str, ...]:
    """Return stable source path identity without reading source bytes."""

    resolved_root = repo_root.resolve()
    paths: list[str] = []
    for source in sources:
        resolved = source.resolve()
        try:
            paths.append(resolved.relative_to(resolved_root).as_posix())
        except ValueError:
            paths.append(resolved.as_posix())
    return tuple(paths)


def _stable_digest(payload: Any) -> str:
    """Return one deterministic SHA-256 digest for a JSON-compatible payload."""

    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _freeze_identity(value: Any) -> Any:
    """Return an immutable native identity tree without changing its JSON shape."""

    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze_identity(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_identity(item) for item in value)
    return value


def _json_identity(value: Any) -> Any:
    """Convert an immutable identity tree back to JSON-compatible containers."""

    if isinstance(value, Mapping):
        return {str(key): _json_identity(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_json_identity(item) for item in value]
    return value


def _require_identity_value(payload: dict[str, Any], field: str) -> None:
    """Raise when a required native identity field is absent or empty."""

    value = payload.get(field)
    if value is None or value == "":
        raise CATSetupError(f"CAT native build identity could not collect required field: {field}")


def _run_identity_command(command: list[str], label: str) -> str:
    """Run one bounded version probe for native build identity."""

    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CATSetupError(f"CAT native build identity could not run {label}: {exc}") from exc
    output = "\n".join(piece for piece in (completed.stdout, completed.stderr) if piece).strip()
    if not output:
        raise CATSetupError(f"CAT native build identity could not collect {label}.")
    return output


def _which_required(name: str) -> str:
    """Return a required executable path or fail before native build load."""

    path = shutil.which(name)
    if not path:
        raise CATSetupError(f"CAT native build identity could not find required executable: {name}")
    return str(Path(path).resolve())


def _cuda_toolkit_root() -> str:
    """Return the CUDA toolkit root used by the native build."""

    import torch.utils.cpp_extension as torch_cpp_extension

    value = torch_cpp_extension.CUDA_HOME or os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if not value:
        raise CATSetupError("CAT native build identity could not collect CUDA toolkit root.")
    return str(Path(value).resolve())


def _windows_toolchain_identity(cuda_version: str | None) -> dict[str, Any]:
    """Return Windows compiler, linker, SDK, and CUDA identity fields."""

    if cuda_version is None:
        raise CATSetupError("CAT native build identity requires PyTorch CUDA version on Windows.")
    profile = native_build_profile()
    resolved = _discover_windows_build_environment(cuda_version)
    cl_path = resolved.msvc_bin / "cl.exe"
    link_path = resolved.msvc_bin / "link.exe"
    rc_path = resolved.windows_sdk_bin / "rc.exe"
    nvcc_path = resolved.cuda_home / "bin" / "nvcc.exe"
    return {
        "native_build_profile": profile.name,
        "windows_msvc_policy": f"msvc_{profile.msvc_toolset_prefix}",
        "windows_cl_path": str(cl_path.resolve()),
        "windows_cl_version": _run_identity_command([str(cl_path), "/Bv"], "cl.exe version"),
        "windows_link_path": str(link_path.resolve()),
        "windows_link_version": _run_identity_command([str(link_path), "/?"], "link.exe version"),
        "windows_rc_path": str(rc_path.resolve()),
        "windows_vcvars64_path": str(resolved.vcvars_script),
        "windows_vcvars_version": resolved.vcvars_version,
        "cuda_toolkit_root": str(resolved.cuda_home),
        "nvcc_path": str(nvcc_path.resolve()),
        "nvcc_version": _run_identity_command([str(nvcc_path), "--version"], "nvcc --version"),
    }


def _non_windows_toolchain_identity() -> dict[str, Any]:
    """Return non-Windows compiler, linker, and CUDA identity fields."""

    cxx_path = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not cxx_path:
        raise CATSetupError("CAT native build identity could not find a C++ compiler.")
    linker_path = shutil.which("ld") or shutil.which("ld.gold") or shutil.which("ld.lld") or cxx_path
    nvcc_path = _which_required("nvcc")
    return {
        "cuda_toolkit_root": _cuda_toolkit_root(),
        "nvcc_path": nvcc_path,
        "nvcc_version": _run_identity_command([nvcc_path, "--version"], "nvcc --version"),
        "cxx_path": str(Path(cxx_path).resolve()),
        "cxx_version": _run_identity_command([cxx_path, "--version"], "C++ compiler version"),
        "linker_path": str(Path(linker_path).resolve()),
        "linker_version": _run_identity_command([linker_path, "--version"], "linker version"),
    }


def _toolchain_identity_payload(selected_build_executor: str) -> dict[str, Any]:
    """Return complete native toolchain identity or fail before load."""

    payload: dict[str, Any] = {
        "native_build_profile": native_build_profile().name,
        "python_implementation": platform.python_implementation(),
        "python_version_tuple": tuple(sys.version_info[:3]),
        "python_abi": sysconfig.get_config_var("SOABI") or sys.implementation.cache_tag,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "effective_torch_cuda_arch_list": os.environ.get("TORCH_CUDA_ARCH_LIST", ""),
        "platform_system": platform.system(),
        "platform_machine": platform.machine(),
        "platform_python_compiler": platform.python_compiler(),
        "selected_build_executor": selected_build_executor,
    }
    payload.update(
        _windows_toolchain_identity(torch.version.cuda)
        if os.name == "nt"
        else _non_windows_toolchain_identity()
    )
    for field in (
        "python_implementation",
        "python_version_tuple",
        "python_abi",
        "torch_version",
        "torch_cuda_version",
        "platform_system",
        "platform_machine",
        "platform_python_compiler",
        "selected_build_executor",
        "cuda_toolkit_root",
        "nvcc_path",
        "nvcc_version",
    ):
        _require_identity_value(payload, field)
    return payload


def _build_identity_payload(
    repo_root: Path,
    sources: list[Path],
    options: BuildOptions,
    extra_cflags: list[str],
    extra_cuda_cflags: list[str],
    extra_include_paths: list[str],
    extra_ldflags: list[str],
    toolchain_payload: dict[str, Any],
) -> dict[str, Any]:
    """Return the structured build identity that names the cache directory."""

    return {
        "extension_name": _EXTENSION_NAME,
        "source_digest": _sources_digest(sources),
        "sources": _source_path_identity(repo_root, sources),
        "build_options": {
            "build_type": options.build_type,
            "cuda_architectures": tuple(options.cuda_architectures),
            "extra_cxx_flags": tuple(options.extra_cxx_flags),
            "extra_cuda_flags": tuple(options.extra_cuda_flags),
            "verification_callbacks": options.verification_callbacks,
        },
        "effective_cxx_flags": tuple(extra_cflags),
        "effective_cuda_flags": tuple(extra_cuda_cflags),
        "effective_include_paths": tuple(str(Path(path).resolve()) for path in extra_include_paths),
        "effective_link_flags": tuple(extra_ldflags),
        "toolchain_identity": toolchain_payload,
    }


def _native_build_identity(
    repo_root: Path,
    sources: list[Path],
    options: BuildOptions,
    extra_cflags: list[str],
    extra_cuda_cflags: list[str],
    extra_include_paths: list[str],
    extra_ldflags: list[str],
    selected_build_executor: str,
) -> NativeBuildIdentity:
    """Return cache and provenance identity for one native build."""

    toolchain_payload = _toolchain_identity_payload(selected_build_executor)
    build_payload = _build_identity_payload(
        repo_root,
        sources,
        options,
        extra_cflags,
        extra_cuda_cflags,
        extra_include_paths,
        extra_ldflags,
        toolchain_payload,
    )
    return NativeBuildIdentity(
        source_digest=_sources_digest(sources),
        toolchain_digest=_stable_digest(toolchain_payload),
        build_identity_digest=_stable_digest(build_payload),
        build_identity_payload=_freeze_identity(build_payload),
        toolchain_identity_payload=_freeze_identity(toolchain_payload),
    )


def _sources_digest(sources: list[Path]) -> str:
    """Implement the sources digest operation for the supplied inputs."""
    digest = hashlib.sha256()
    for source in sources:
        digest.update(source.as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(source.read_bytes())
        digest.update(b"\0")
        if source.name == "exact_acquisition.cu":
            dependency_root = source.parent.parent / "third_party"
            for dependency in sorted(dependency_root.rglob("*")):
                if not dependency.is_file():
                    continue
                digest.update(dependency.as_posix().encode("utf-8"))
                digest.update(b"\0")
                digest.update(dependency.read_bytes())
                digest.update(b"\0")
    return digest.hexdigest()


def _non_ninja_build_temp_dir(build_dir: Path) -> Path:
    """Return an intermediate build directory contained by the binary output directory."""

    token = hashlib.sha256(build_dir.name.encode("utf-8")).hexdigest()[:12]
    return build_dir / f"bt_{token}"


def _is_relative_to(path: Path, parent: Path) -> bool:
    """Return whether a resolved path is inside or equal to a resolved parent path."""

    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _reject_kernel_source_output(path: Path, kernel_source_root: Path, label: str) -> None:
    """Raise if a generated build path would live inside the kernel source tree."""

    if _is_relative_to(path, kernel_source_root):
        raise CATSetupError(
            f"CAT native {label} must not be inside the kernel source tree: {path.resolve()}"
        )


def _normalise_process_name(image_name: str) -> str:
    """Return a process image name without path or executable suffix."""

    return Path(image_name).name.lower().removesuffix(".exe")


def _process_may_own_build(row: NativeBuildProcess, build_dir: Path) -> bool:
    """Return whether a process row can safely block selected lock removal."""

    name = _normalise_process_name(row.image_name)
    command_line = row.command_line
    if name not in _NAMED_BUILD_PROCESSES:
        return False
    if command_line is None or command_line.strip() == "":
        return True
    lowered = command_line.lower()
    selected = str(build_dir.resolve()).lower()
    selected_name = build_dir.name.lower()
    return selected in lowered or (selected_name in lowered and _EXTENSION_NAME in lowered)


def _parse_non_windows_process_rows(stdout: str) -> tuple[NativeBuildProcess, ...]:
    """Parse ps process rows into lock-cleanup evidence."""

    rows: list[NativeBuildProcess] = []
    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(None, maxsplit=2)
        if len(parts) < 2:
            raise CATSetupError("Native build process query returned a row without process ID and image name.")
        command_line = parts[2] if len(parts) == 3 and parts[2] else None
        rows.append(NativeBuildProcess(int(parts[0]), parts[1], command_line))
    return tuple(rows)


def _native_build_processes() -> tuple[NativeBuildProcess, ...]:
    """Return process rows used to protect selected native build locks."""

    if os.name == "nt":
        raise CATSetupError(
            "Windows non-privileged liveness evidence is unavailable from process inspection."
        )
    else:
        completed = subprocess.run(
            ["ps", "-eo", "pid=,comm=,args="],
            check=False,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=10,
        )
        parser = _parse_non_windows_process_rows
    if completed.returncode != 0:
        raise CATSetupError(
            "Could not inspect native build processes before stale lock cleanup. "
            f"Error: {(completed.stderr or completed.stdout).strip()}"
        )
    return parser(completed.stdout)


def _clear_abandoned_build_locks(build_dir: Path) -> None:
    """Remove only abandoned lock files inside the selected native build directory."""

    selected = build_dir.resolve()
    if os.name == "nt":
        lock_files: list[Path] = []
        for path in (selected / "lock", selected / ".ninja_lock"):
            try:
                _process_os.lstat(path)
            except FileNotFoundError as exc:
                if exc.errno != errno.ENOENT:
                    raise CATSetupError(f"Could not inspect native build lock: {path}") from exc
            except OSError as exc:
                raise CATSetupError(f"Could not inspect native build lock: {path}") from exc
            else:
                lock_files.append(path)
        if lock_files:
            lock_paths = ", ".join(str(path) for path in lock_files)
            raise CATSetupError(
                f"CAT native Windows build lock is present. Build directory: {selected}. "
                f"Lock paths: {lock_paths}. Lock ownership is unverified."
            )
        return
    lock_files = tuple(path.resolve() for path in (selected / "lock", selected / ".ninja_lock") if path.exists())
    if not lock_files:
        return
    for lock_file in lock_files:
        if lock_file.parent != selected:
            raise CATSetupError(f"Refusing to inspect native lock outside selected build directory: {lock_file}")
    processes = tuple(row for row in _native_build_processes() if _process_may_own_build(row, selected))
    if processes:
        process_ids = ", ".join(str(row.process_id) for row in processes)
        process_names = ", ".join(row.image_name for row in processes)
        lock_paths = ", ".join(str(path) for path in lock_files)
        raise CATSetupError(
            "CAT native build lock is held or may be live. "
            f"Build directory: {selected}. Lock paths: {lock_paths}. "
            f"Process IDs: {process_ids}. Process names: {process_names}."
        )
    for lock_file in lock_files:
        if lock_file.parent != selected:
            raise CATSetupError(f"Refusing to remove native lock outside selected build directory: {lock_file}")
        lock_file.unlink()


def _native_build_layout(
    repo_root: Path,
    output_dir: str | Path,
    build_identity_digest: str,
) -> NativeBuildLayout:
    """Resolve and validate native build paths before any generated output is written."""

    kernel_source_root = (repo_root / "src" / "cat" / "kernels").resolve()
    output_root = Path(output_dir).resolve()
    build_dir = output_root / f"{_EXTENSION_NAME}_{build_identity_digest[:16]}"
    non_ninja_temp_dir = _non_ninja_build_temp_dir(build_dir).resolve()
    _reject_kernel_source_output(output_root, kernel_source_root, "output root")
    _reject_kernel_source_output(build_dir, kernel_source_root, "digest build directory")
    _reject_kernel_source_output(non_ninja_temp_dir, kernel_source_root, "non-ninja temp directory")
    return NativeBuildLayout(
        repo_root=repo_root,
        kernel_source_root=kernel_source_root,
        output_root=output_root,
        build_dir=build_dir.resolve(),
        non_ninja_temp_dir=non_ninja_temp_dir,
    )


def _canonical_native_output_root(repo_root: Path) -> Path:
    """Return the repository-owned native preparation output root."""

    return (repo_root / "temp" / "torch_extensions" / "prep_env").resolve()


def _cat_native_build_deadline_seconds() -> float | None:
    """Return the optional native proof deadline from the environment."""

    value = os.environ.get("CAT_NATIVE_BUILD_DEADLINE_SECONDS")
    if value in (None, ""):
        return None
    try:
        seconds = float(value)
    except ValueError as exc:
        raise CATSetupError("CAT_NATIVE_BUILD_DEADLINE_SECONDS must be a positive number.") from exc
    if seconds <= 0:
        raise CATSetupError("CAT_NATIVE_BUILD_DEADLINE_SECONDS must be a positive number.")
    return seconds


def _require_torch_cpp_helper(name: str) -> Any:
    """Return one required local PyTorch C++ extension helper."""

    import torch.utils.cpp_extension as torch_cpp_extension

    helper = getattr(torch_cpp_extension, name, None)
    if helper is None:
        raise CATSetupError(f"PyTorch C++ extension helper is required but missing: {name}")
    return helper


def _emit_ninja_build_graph(
    name: str,
    sources: list[Path],
    build_dir: Path,
    extra_cflags: list[str],
    extra_cuda_cflags: list[str],
    extra_include_paths: list[str],
    extra_ldflags: list[str],
) -> Path:
    """Emit the PyTorch Ninja graph without running the build."""

    verify_ninja_availability = _require_torch_cpp_helper("verify_ninja_availability")
    get_cxx_compiler = _require_torch_cpp_helper("get_cxx_compiler")
    get_compiler_abi_compatibility_and_version = _require_torch_cpp_helper(
        "get_compiler_abi_compatibility_and_version"
    )
    prepare_ldflags = _require_torch_cpp_helper("_prepare_ldflags")
    write_ninja_file = _require_torch_cpp_helper("_write_ninja_file_to_build_library")
    verify_ninja_availability()
    compiler = get_cxx_compiler()
    get_compiler_abi_compatibility_and_version(compiler)
    with_cuda = True
    with_sycl = False
    is_standalone = False
    resolved_ldflags = prepare_ldflags(extra_ldflags or [], with_cuda, False, is_standalone)
    build_dir.mkdir(parents=True, exist_ok=True)
    build_file = build_dir / "build.ninja"
    write_ninja_file(
        path=str(build_file),
        name=name,
        sources=[str(source) for source in sources],
        extra_cflags=extra_cflags or [],
        extra_cuda_cflags=extra_cuda_cflags or [],
        extra_sycl_cflags=[],
        extra_ldflags=resolved_ldflags or [],
        extra_include_paths=extra_include_paths or [],
        with_cuda=with_cuda,
        with_sycl=with_sycl,
        is_standalone=is_standalone,
    )
    return build_file


def _object_target_for_source(source: Path) -> str:
    """Return the object target name that PyTorch writes for one source."""

    suffix = source.suffix.lower()
    if suffix in {".cu", ".cuh"}:
        return f"{source.stem}.cuda.o"
    return f"{source.stem}.o"


def _expected_ninja_targets(sources: list[Path]) -> tuple[NativeNinjaTarget, ...]:
    """Return the expected compile and link targets for one CAT extension graph."""

    targets = [
        NativeNinjaTarget("compile", _object_target_for_source(source), source)
        for source in sources
    ]
    library_extension = _require_torch_cpp_helper("LIB_EXT")
    targets.append(NativeNinjaTarget("link", f"{_EXTENSION_NAME}{library_extension}", None))
    return tuple(targets)


def _generated_ninja_targets(
    build_dir: Path,
    *,
    timeout_seconds: float | None = _NATIVE_SUBPROCESS_TIMEOUT_SECONDS,
) -> set[str]:
    """Return target names emitted by Ninja for the selected build directory."""

    command = ["ninja", "-t", "targets", "all"]
    completed = _run_native_subprocess(
        command,
        stage="Ninja target inspection",
        cwd=build_dir,
        check=False,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout_seconds,
    )
    if completed.returncode != 0:
        raise CATSetupError(
            "Could not inspect generated CAT native Ninja targets. "
            f"Command: {' '.join(command)}. "
            f"Exit code: {completed.returncode}. "
            f"Stdout: {completed.stdout}. "
            f"Stderr: {completed.stderr}."
        )
    return {
        line.split(":", maxsplit=1)[0].strip()
        for line in completed.stdout.splitlines()
        if ":" in line and line.split(":", maxsplit=1)[0].strip()
    }


def _confirm_expected_ninja_targets(
    build_dir: Path,
    targets: tuple[NativeNinjaTarget, ...],
    *,
    timeout_seconds: float | None = _NATIVE_SUBPROCESS_TIMEOUT_SECONDS,
) -> None:
    """Fail loudly when PyTorch emits a graph without an expected CAT target."""

    generated = _generated_ninja_targets(build_dir, timeout_seconds=timeout_seconds)
    missing = [target for target in targets if target.name not in generated]
    if not missing:
        return
    details = ", ".join(
        f"{target.kind}:{target.name}:{target.source_path}" if target.source_path else f"{target.kind}:{target.name}"
        for target in missing
    )
    raise CATSetupError(f"Generated CAT native Ninja graph is missing expected targets: {details}")


def _write_ninja_stale_marker(build_dir: Path) -> Path:
    """Write local non-privileged evidence before controlled Ninja execution."""

    marker = build_dir / _NINJA_STALE_MARKER_NAME
    payload = {
        "build_dir": str(build_dir.resolve()),
        "process_id": _process_os.getpid(),
        "command_intent": _NINJA_COMMAND_INTENT,
        "start_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write_json_atomically(marker, payload, "cat_native_ninja_")
    return marker


def _write_json_atomically(path: Path, payload: Mapping[str, Any], prefix: str) -> None:
    """Publish one JSON object without exposing a shared or partial temporary file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with _process_os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, sort_keys=True, indent=2)
            stream.flush()
            _process_os.fsync(stream.fileno())
        for attempt in range(5):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.01)
    finally:
        if temporary.exists():
            temporary.unlink()


def _target_timeout(deadline_seconds: float | None, started_at: float) -> float | None:
    """Return remaining timeout seconds for the next target."""

    if deadline_seconds is None:
        return None
    remaining = deadline_seconds - (time.monotonic() - started_at)
    if remaining <= 0:
        raise CATSetupError(
            f"CAT native build deadline expired before launching next Ninja target after {deadline_seconds:.3f}s."
        )
    return remaining


def _run_ninja_target(build_dir: Path, target: NativeNinjaTarget, timeout_seconds: float | None) -> None:
    """Run one Ninja target and report source or library context on failure."""

    command = ["ninja", "-v", "-j", "1", target.name]
    started = time.monotonic()
    process = subprocess.Popen(
        command,
        cwd=build_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        **({"start_new_session": True} if os.name != "nt" else {}),
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        cleanup_timeout = min(timeout_seconds or 1.0, 1.0)
        _terminate_ninja_process_tree(process, timeout_seconds=cleanup_timeout)
        stdout, stderr = _collect_terminated_process(process, cleanup_timeout)
        elapsed = time.monotonic() - started
        context = _ninja_target_context(target)
        raise CATSetupError(
            "CAT native Ninja target timed out. "
            f"Target kind: {target.kind}. "
            f"Target: {target.name}. "
            f"{context}. "
            f"Command: {' '.join(command)}. "
            f"Elapsed seconds: {elapsed:.3f}. "
            f"Stdout: {stdout}. "
            f"Stderr: {stderr}."
        ) from exc
    if process.returncode != 0:
        elapsed = time.monotonic() - started
        context = _ninja_target_context(target)
        raise CATSetupError(
            "CAT native Ninja target failed. "
            f"Target kind: {target.kind}. "
            f"Target: {target.name}. "
            f"{context}. "
            f"Command: {' '.join(command)}. "
            f"Exit code: {process.returncode}. "
            f"Elapsed seconds: {elapsed:.3f}. "
            f"Stdout: {stdout}. "
            f"Stderr: {stderr}."
        )


def _terminate_ninja_process_tree(
    process: Any,
    *,
    timeout_seconds: float | None = _NATIVE_SUBPROCESS_TIMEOUT_SECONDS,
) -> None:
    """Terminate Ninja and every compiler child after a native target timeout."""

    process_id = getattr(process, "pid", None)
    if not isinstance(process_id, int) or process_id <= 0:
        process.kill()
        return
    if os.name == "nt":
        completed = _run_native_subprocess(
            ["taskkill", "/PID", str(process_id), "/T", "/F"],
            stage="Ninja timeout cleanup",
            check=False,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_seconds,
        )
        if completed.returncode != 0:
            process.kill()
            raise CATSetupError(
                "CAT native Ninja timeout could not terminate the process tree. "
                f"PID: {process_id}. Stderr: {completed.stderr}."
            )
        return
    try:
        _process_os.killpg(_process_os.getpgid(process_id), signal.SIGKILL)
    except ProcessLookupError:
        return
    except OSError:
        process.kill()


def _ninja_target_context(target: NativeNinjaTarget) -> str:
    """Return target context text for build errors."""

    if target.source_path is not None:
        return f"Source path: {target.source_path}"
    return f"Library target: {target.name}"


def _run_controlled_ninja_build(
    sources: list[Path],
    build_dir: Path,
    extra_cflags: list[str],
    extra_cuda_cflags: list[str],
    extra_include_paths: list[str],
    extra_ldflags: list[str],
    deadline_seconds: float | None,
    *,
    started_at: float | None = None,
) -> None:
    """Run the PyTorch Ninja graph target by target."""

    started_at = time.monotonic() if started_at is None else started_at
    _emit_ninja_build_graph(
        _EXTENSION_NAME,
        sources,
        build_dir,
        extra_cflags,
        extra_cuda_cflags,
        extra_include_paths,
        extra_ldflags,
    )
    targets = _expected_ninja_targets(sources)
    _confirm_expected_ninja_targets(
        build_dir,
        targets,
        timeout_seconds=_target_timeout(deadline_seconds, started_at),
    )
    marker = _write_ninja_stale_marker(build_dir)
    try:
        for target in targets:
            _run_ninja_target(build_dir, target, _target_timeout(deadline_seconds, started_at))
    except Exception:
        raise
    else:
        if marker.exists():
            marker.unlink()


def _build_extension_in_process(
    source_root: str | Path,
    output_dir: str | Path,
    options: BuildOptions,
) -> Path:
    """Compile one extension binary and return its exact path."""

    from torch.utils.cpp_extension import is_ninja_available

    deadline_seconds = _cat_native_build_deadline_seconds()
    build_started_at = time.monotonic()
    _prepare_native_build_environment(_target_timeout(deadline_seconds, build_started_at))
    _require_cuda_build()
    root = _repo_root(source_root)
    sources = _extension_source_paths(root, options)
    missing = [str(source) for source in sources if not source.is_file()]
    if missing:
        raise CATSetupError(f"Missing CAT native sources: {missing}")

    verification_define = (
        ("/DCAT_VERIFY_CUDA_API=1",)
        if options.verification_callbacks and os.name == "nt"
        else (("-DCAT_VERIFY_CUDA_API=1",) if options.verification_callbacks else ())
    )
    host_optimisation_flags, cuda_optimisation_flags = _release_optimisation_flags()
    extra_cflags = [*host_optimisation_flags, *verification_define, *options.extra_cxx_flags]
    extra_cuda_cflags = [*cuda_optimisation_flags, *options.extra_cuda_flags]
    extra_include_paths = [
        str(root / "src" / "cat" / "kernels" / "third_party" / "cudnn" / "include"),
    ]
    if options.verification_callbacks:
        extra_include_paths.extend(_verification_include_paths())
    extra_ldflags = _cusolver_link_flags()
    extra_ldflags.extend(_cublas_link_flags())
    if options.verification_callbacks:
        extra_ldflags.extend(_verification_link_flags())
    if options.cuda_architectures:
        os.environ["TORCH_CUDA_ARCH_LIST"] = ";".join(options.cuda_architectures)
    if os.name == "nt":
        os.environ.setdefault("MAX_JOBS", "1")
    selected_build_executor = "ninja" if is_ninja_available() else "setuptools"
    identity = _native_build_identity(
        root,
        sources,
        options,
        extra_cflags,
        extra_cuda_cflags,
        extra_include_paths,
        extra_ldflags,
        selected_build_executor,
    )
    del output_dir
    layout = _native_build_layout(root, _canonical_native_output_root(root), identity.build_identity_digest)
    build_dir = layout.build_dir
    build_dir.mkdir(parents=True, exist_ok=True)
    _clear_abandoned_build_locks(build_dir)

    try:
        if selected_build_executor == "ninja":
            _run_controlled_ninja_build(
                sources,
                build_dir,
                extra_cflags,
                extra_cuda_cflags,
                extra_include_paths,
                extra_ldflags,
                _target_timeout(deadline_seconds, build_started_at),
                started_at=build_started_at,
            )
        else:
            _build_extension_without_ninja(
                sources,
                layout,
                extra_cflags,
                extra_cuda_cflags,
                extra_include_paths,
                extra_ldflags,
            )
    except Exception as exc:
        raise CATSetupError(
            "CAT native build failed. Required: CUDA toolkit matching "
            f"PyTorch CUDA {torch.version.cuda}, a working C++ compiler, and native extension "
            f"build support. Original error: {exc}"
        ) from exc
    binary = _validate_built_binary(build_dir)
    _write_identity_manifest(binary, identity)
    return binary


def _build_extension_child(
    source_root: str | Path,
    output_dir: str | Path,
    options: BuildOptions,
    deadline_seconds: float,
    result_queue: Any,
) -> None:
    """Run native preparation and compilation in an isolated child process."""

    try:
        _process_os.environ.setdefault("CAT_NATIVE_BUILD_DEADLINE_SECONDS", str(deadline_seconds))
        result_queue.put(("ok", str(_build_extension_in_process(source_root, output_dir, options))))
    except Exception as exc:
        result_queue.put(("error", f"{type(exc).__name__}: {exc}"))


def build_extension(
    source_root: str | Path,
    output_dir: str | Path,
    options: BuildOptions,
) -> Path:
    """Compile one extension in a child process and return its exact path."""

    context_name = "fork" if _process_os.name != "nt" else "spawn"
    context = multiprocessing.get_context(context_name)
    result_queue = context.Queue()
    deadline_seconds = _cat_native_build_deadline_seconds() or _DEFAULT_NATIVE_BUILD_DEADLINE_SECONDS
    process = context.Process(
        target=_build_extension_child,
        args=(source_root, output_dir, options, deadline_seconds, result_queue),
    )
    process.start()
    process.join(deadline_seconds)
    if process.is_alive():
        process.terminate()
        process.join(1.0)
        if process.is_alive():
            process.kill()
            process.join(1.0)
        raise CATSetupError("CAT native build child exceeded its configured deadline.")
    try:
        status, value = result_queue.get(timeout=1.0)
    except Exception as exc:
        raise CATSetupError(
            f"CAT native build child exited without a result. Exit code: {process.exitcode}."
        ) from exc
    if status != "ok":
        raise CATSetupError(f"CAT native build child failed: {value}")
    return Path(value).resolve()


def _expected_binary_path(build_dir: Path) -> Path:
    """Return the one loadable CAT extension path for a selected build directory."""

    library_extension = _require_torch_cpp_helper("LIB_EXT")
    return (build_dir / f"{_EXTENSION_NAME}{library_extension}").resolve()


def _validate_built_binary(build_dir: Path) -> Path:
    """Require one non-empty canonical binary and reject alternate loadable outputs."""

    expected = _expected_binary_path(build_dir)
    loadable_suffixes = {".pyd", ".so", ".dll"}
    candidates = sorted(
        path.resolve()
        for path in build_dir.glob(f"{_EXTENSION_NAME}*")
        if path.is_file()
        and path.suffix.lower() in loadable_suffixes
        and path.stat().st_size > 0
    )
    if candidates != [expected]:
        names = ", ".join(str(path) for path in candidates) or "none"
        raise CATSetupError(
            "CAT native extension build must produce exactly one canonical CAT native extension output. "
            f"Expected: {expected}. Found: {names}."
        )
    return expected


def _write_identity_manifest(binary_path: Path, identity: NativeBuildIdentity) -> None:
    """Write native extension identity beside a successfully built binary."""

    manifest = binary_path.parent / _IDENTITY_MANIFEST_NAME
    payload = {
        "format_version": "cat_native_extension_identity_v1",
        "binary_path": str(binary_path.resolve()),
        "binary_sha256": hashlib.sha256(binary_path.read_bytes()).hexdigest(),
        "source_digest": identity.source_digest,
        "toolchain_digest": identity.toolchain_digest,
        "build_identity_digest": identity.build_identity_digest,
        "build_identity_payload": _json_identity(identity.build_identity_payload),
        "toolchain_identity_payload": _json_identity(identity.toolchain_identity_payload),
    }
    _write_json_atomically(manifest, payload, "cat_native_identity_")


def _build_extension_without_ninja(
    sources: list[Path],
    layout: NativeBuildLayout,
    extra_cflags: list[str],
    extra_cuda_cflags: list[str],
    extra_include_paths: list[str],
    extra_ldflags: list[str],
) -> None:
    """Build the release extension with setuptools during explicit preparation."""
    from setuptools import Distribution
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    build_dir = layout.build_dir
    staged_sources = _stage_non_ninja_sources(sources, layout)
    extension = CUDAExtension(
        name=_EXTENSION_NAME,
        # Setuptools resolves source names from its working directory. Relative
        # names avoid Windows treating the build root as a second path prefix.
        sources=[str(source.relative_to(build_dir)) for source in staged_sources],
        extra_compile_args={"cxx": extra_cflags, "nvcc": extra_cuda_cflags},
        include_dirs=extra_include_paths,
        extra_link_args=[*extra_ldflags, *_non_ninja_link_output_flags(build_dir)],
    )
    command_class = BuildExtension.with_options(use_ninja=False)
    distribution = Distribution(
        {
            "name": _EXTENSION_NAME,
            "ext_modules": [extension],
            "cmdclass": {"build_ext": command_class},
        }
    )
    command = distribution.get_command_obj("build_ext")
    command.ensure_finalized()
    command.build_lib = str(build_dir)
    command.build_temp = str(layout.non_ninja_temp_dir)
    command.inplace = False
    previous_cwd = Path.cwd()
    try:
        _process_os.chdir(build_dir)
        command.run()
    finally:
        _process_os.chdir(previous_cwd)
    _canonicalise_non_ninja_binary(build_dir)


def _stage_non_ninja_sources(sources: list[Path], layout: NativeBuildLayout) -> list[Path]:
    """Copy native sources into the build root for non-ninja compiler side outputs."""

    staged: list[Path] = []
    stage_root = layout.build_dir / "non_ninja_sources"
    for source in sources:
        relative = source.resolve().relative_to(layout.kernel_source_root)
        target = stage_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        staged.append(target)
    return staged


def _non_ninja_link_output_flags(build_dir: Path) -> list[str]:
    """Return linker flags that keep Windows import files under the build root."""

    if os.name != "nt":
        return []
    link_dir = build_dir / "link"
    link_dir.mkdir(parents=True, exist_ok=True)
    return [f"/IMPLIB:{link_dir / (_EXTENSION_NAME + '.lib')}"]


def _canonicalise_non_ninja_binary(build_dir: Path) -> None:
    """Rename one setuptools platform-tagged binary to CAT's canonical path."""

    expected = _expected_binary_path(build_dir)
    loadable_suffixes = {".pyd", ".so", ".dll"}
    candidates = sorted(
        path.resolve()
        for path in build_dir.glob(f"{_EXTENSION_NAME}*")
        if path.is_file()
        and path.suffix.lower() in loadable_suffixes
        and path.stat().st_size > 0
    )
    if expected.is_file():
        for candidate in candidates:
            if candidate != expected:
                candidate.unlink()
        return
    if len(candidates) == 1:
        candidates[0].replace(expected)


def query_workspace_sizes(operation: str, **static_dimensions: Any) -> dict[str, int]:
    """Return setup-only workspace capacities for one concrete operation."""

    for name in ("d", "r_max"):
        value = static_dimensions.get(name)
        if type(value) is not int or value <= (0 if name == "d" else -1):
            raise CATConfigurationError(f"workspace query {name} must be an exact integer")
    for name in (
        "write_mean", "write_conditional_variance", "write_unconditional_variance",
        "write_conditional_trace", "write_unconditional_trace", "write_rb_gain",
    ):
        if name in static_dimensions and type(static_dimensions[name]) is not bool:
            raise CATConfigurationError(f"workspace query {name} must be an exact boolean")

    if operation == "lowrank_observe_active_compact_out":
        plan = query_lowrank_observe_workspace_plan(
            int(static_dimensions["d"]),
            int(static_dimensions["r_max"]),
            static_dimensions.get("device", "cuda"),
        )
    elif operation == "lowrank_posterior_compact_values_out":
        plan = query_lowrank_posterior_workspace_plan(
            int(static_dimensions["d"]),
            int(static_dimensions["r_max"]),
            static_dimensions.get("device", "cuda"),
            bool(static_dimensions.get("write_mean", True)),
            bool(static_dimensions.get("write_conditional_variance", False)),
            bool(static_dimensions.get("write_unconditional_variance", False)),
            bool(static_dimensions.get("write_conditional_trace", False)),
            bool(static_dimensions.get("write_unconditional_trace", False)),
            bool(static_dimensions.get("write_rb_gain", False)),
        )
    else:
        raise CATConfigurationError(f"Unsupported CAT workspace query: {operation}")
    return {
        "algorithm_workspace_bytes": plan.algorithm_workspace_bytes,
        "solver_workspace_bytes": plan.solver_workspace_bytes,
        "algorithm_workspace_alignment": plan.algorithm_workspace_alignment,
        "solver_workspace_alignment": plan.solver_workspace_alignment,
    }


def _validate_lowrank_dimensions(d: int, r_max: int, device: Any) -> None:
    """Implement the validate lowrank dimensions operation for the supplied inputs."""
    if d <= 1:
        raise CATConfigurationError("LowRankDiagonal requires dimension d > 1.")
    if r_max < 0:
        raise CATConfigurationError("LowRankDiagonal r_max must be nonnegative.")
    if 2 * r_max + 1 >= d:
        raise CATConfigurationError("LowRankDiagonal requires 2*r_max + 1 < d.")
    if torch.device(device).type != "cuda":
        raise CATConfigurationError("LowRankDiagonal workspace queries require a CUDA device.")


def _aligned(size: int, alignment: int = 256) -> int:
    """Implement the aligned operation for the supplied inputs."""
    return int(math.ceil(max(size, 1) / alignment) * alignment)


def query_lowrank_observe_workspace_plan(d: int, r_max: int, device: Any) -> WorkspacePlan:
    """Return construction-only workspace capacities for lowrank observation."""

    _validate_lowrank_dimensions(d, r_max, device)
    device_index = torch.device(device).index
    if device_index is None:
        device_index = torch.cuda.current_device()
    sizes = torch.ops.CAT.lowrank_observe_workspace_sizes(d, r_max, device_index)
    if len(sizes) != 2 or any(type(size) is not int or size <= 0 or size % 256 for size in sizes):
        raise CATSetupError("Native observation workspace sizes must be positive aligned byte counts.")
    return WorkspacePlan(*sizes)


def query_lowrank_posterior_workspace_plan(
    d: int,
    r_max: int,
    device: Any,
    write_mean: bool,
    write_conditional_variance: bool,
    write_unconditional_variance: bool,
    write_conditional_trace: bool,
    write_unconditional_trace: bool,
    write_rb_gain: bool,
) -> WorkspacePlan:
    """Return construction-only workspace capacities for posterior queries."""

    _validate_lowrank_dimensions(d, r_max, device)
    if write_rb_gain and not (write_conditional_trace and write_unconditional_trace):
        raise CATConfigurationError("Lowrank RB gain workspace requires both trace reductions.")
    needs_conditional_workspace = write_conditional_variance or write_conditional_trace or write_rb_gain
    needs_trace_workspace = write_conditional_trace or write_unconditional_trace or write_rb_gain
    algorithm_raw = (
        (d * r_max * 8 if needs_conditional_workspace else 0)
        + (2 * d * 8 if needs_trace_workspace else 0)
    )
    if r_max == 0 or not (write_mean or needs_conditional_workspace):
        solver_raw = 1
    else:
        device_index = torch.device(device).index
        if device_index is None:
            device_index = torch.cuda.current_device()
        solver_query_dimension = max(2 * r_max + 2, 4)
        solver_raw = max(
            1,
            int(
                torch.ops.CAT.lowrank_observe_workspace_sizes(
                    solver_query_dimension, r_max, device_index
                )[1]
            ),
        )
    algorithm = _aligned(algorithm_raw)
    solver = _aligned(solver_raw)
    return WorkspacePlan(algorithm, solver)


def _extension_source_paths(source_root: str | Path, options: BuildOptions) -> list[Path]:
    """Implement the extension source paths operation for the supplied inputs."""
    root = _repo_root(source_root)
    relative_sources = list(_CAT_NATIVE_SOURCES)
    if options.verification_callbacks:
        relative_sources.extend(_CAT_VERIFICATION_SOURCES)
    return [root / source for source in relative_sources]


def _verification_include_paths() -> list[str]:
    """Implement the verification include paths operation for the supplied inputs."""
    cuda_home = _cuda_home_path()
    include = cuda_home / "extras" / "CUPTI" / "include"
    if not include.is_dir():
        raise CATSetupError(f"CUPTI include directory is required for verification builds: {include}")
    return [str(include)]


def _verification_link_flags() -> list[str]:
    """Implement the verification link flags operation for the supplied inputs."""
    cuda_home = _cuda_home_path()
    library = cuda_home / "extras" / "CUPTI" / "lib64"
    if not library.is_dir():
        raise CATSetupError(f"CUPTI library directory is required for verification builds: {library}")
    if os.name == "nt":
        return [f"/LIBPATH:{library}", "cupti.lib"]
    return [f"-L{library}", "-lcupti"]


def _cusolver_link_flags() -> list[str]:
    """Return validated direct cuSOLVER linker flags for every native build."""

    cuda_home = _cuda_home_path()
    if os.name == "nt":
        library = cuda_home / "lib" / "x64" / "cusolver.lib"
        if not library.is_file():
            raise CATSetupError(f"cuSOLVER library is required for CAT native builds: {library}")
        return [f"/LIBPATH:{library.parent}", "cusolver.lib"]
    library = cuda_home / "lib64"
    if not library.is_dir():
        raise CATSetupError(f"cuSOLVER library directory is required for CAT native builds: {library}")
    return [f"-L{library}", "-lcusolver"]


def _cublas_link_flags() -> list[str]:
    """Link the toolkit cuBLAS library used by native all-active Linear GEMM."""

    cuda_home = _cuda_home_path()
    if os.name == "nt":
        library = cuda_home / "lib" / "x64" / "cublas.lib"
        if not library.is_file():
            raise CATSetupError(f"cuBLAS library is required for CAT native builds: {library}")
        return [f"/LIBPATH:{library.parent}", "cublas.lib"]
    library = cuda_home / "lib64"
    if not library.is_dir():
        raise CATSetupError(f"cuBLAS library directory is required for CAT native builds: {library}")
    return [f"-L{library}", "-lcublas"]


def _cuda_home_path() -> Path:
    """Resolve toolkit paths only for explicit verification builds."""
    import torch.utils.cpp_extension as torch_cpp_extension

    value = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or torch_cpp_extension.CUDA_HOME
    if not value:
        raise CATSetupError("CUDA_HOME is required for verification builds.")
    return Path(value)


def _env_verification_callbacks() -> bool:
    """Implement the env verification callbacks operation for the supplied inputs."""
    value = os.environ.get("CAT_VERIFY_CUDA_API")
    if value in (None, "", "0"):
        return False
    if value == "1":
        return True
    raise CATSetupError("CAT_VERIFY_CUDA_API must be unset, 0, or 1.")


def _release_optimisation_flags() -> tuple[list[str], list[str]]:
    """Return C++17 host and CUDA release optimisation flags."""

    host_flags = ["/O2", "/std:c++17"] if os.name == "nt" else ["-O3", "-std=c++17"]
    return host_flags, ["-O3", "-std=c++17"]


def _default_build_options() -> BuildOptions:
    """Implement the default build options operation for the supplied inputs."""
    profile = native_build_profile()
    return BuildOptions("release", profile.cuda_architectures, verification_callbacks=_env_verification_callbacks())


def _cat_ops_have(names: tuple[str, ...]) -> bool:
    """Check requested dispatcher schemas and installed kernels without loading code."""
    from .registration import require_registered_ops

    namespace = getattr(torch.ops, "CAT", None)
    if namespace is None or any(not hasattr(namespace, name) for name in names):
        return False
    try:
        require_registered_ops(names)
    except CATSetupError:
        return False
    return True


def _require_verification_ops_present() -> None:
    """Implement the require verification ops present operation for the supplied inputs."""
    missing = tuple(name for name in _REQUIRED_VERIFICATION_OPS if not _cat_ops_have((name,)))
    if missing:
        raise CATSetupError(
            "CAT verification build did not register required torch.ops.CAT functions: "
            f"{', '.join(missing)}"
        )


def _prepared_identity_manifest_path(output_dir: Path) -> Path:
    """Return the manifest in the one digest-selected prepared build directory."""

    output_root = output_dir.resolve()
    candidates: list[Path] = []
    if output_root.is_dir():
        try:
            children = tuple(path for path in output_root.iterdir() if path.is_dir())
        except OSError as exc:
            raise CATSetupError(f"Cannot inspect prepared CAT native output root: {output_root}.") from exc
    else:
        children = ()
    for child in children:
        manifest_path = child / _IDENTITY_MANIFEST_NAME
        if not manifest_path.is_file() or not child.name.startswith(f"{_EXTENSION_NAME}_"):
            continue
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            digest = payload["build_identity_digest"]
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
        if isinstance(digest, str) and child.name == f"{_EXTENSION_NAME}_{digest[:16]}":
            candidates.append(manifest_path)
    if len(candidates) != 1:
        raise CATSetupError(
            "CAT native runtime requires exactly one prepared identity manifest selected by digest. "
            f"Found {len(candidates)} under {output_root}."
        )
    return candidates[0]


def _collect_terminated_process(process: Any, timeout_seconds: float | None) -> tuple[str, str]:
    """Collect a terminated process without allowing cleanup to hang."""

    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds or _NATIVE_SUBPROCESS_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        stdout, stderr = process.communicate(timeout=_NATIVE_SUBPROCESS_TIMEOUT_SECONDS)
    return stdout, stderr


def inspect_prepared_extension(
    source_root: str | Path | None = None,
    output_dir: str | Path | None = None,
    options: BuildOptions | None = None,
) -> Any:
    """Validate and return the prepared extension identity without loading it."""

    build_options = options or _default_build_options()
    root = _repo_root(source_root or Path(__file__).resolve().parents[3])
    build_dir = _canonical_native_output_root(root)
    if output_dir is not None and Path(output_dir).resolve() != build_dir:
        raise CATSetupError(
            "CAT native runtime output must be the repository-owned preparation directory: "
            f"{build_dir}."
        )
    manifest_path = _prepared_identity_manifest_path(build_dir)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        prepared_binary = Path(manifest["binary_path"]).resolve()
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise CATSetupError(f"Missing or malformed prepared CAT native identity: {manifest_path}") from exc
    from .loader import inspect_extension_identity

    identity = inspect_extension_identity(prepared_binary)
    binary = identity.binary_path
    if (binary.parent / _IDENTITY_MANIFEST_NAME).resolve() != manifest_path.resolve():
        raise CATSetupError("Prepared CAT native manifest does not belong to the selected binary.")
    sources = _extension_source_paths(root, build_options)
    if identity.source_digest != _sources_digest(sources):
        raise CATSetupError("Prepared CAT native source identity is stale.")
    expected_options = {
                        "build_type": build_options.build_type,
                        "cuda_architectures": list(build_options.cuda_architectures),
                        "extra_cxx_flags": list(build_options.extra_cxx_flags),
                        "extra_cuda_flags": list(build_options.extra_cuda_flags),
                        "verification_callbacks": build_options.verification_callbacks,
                        }
    if identity.build_identity_payload.get("build_options") != expected_options:
        raise CATSetupError("Prepared CAT native build options differ from runtime options.")
    if (identity.build_identity_payload.get("extension_name") != _EXTENSION_NAME
            or identity.build_identity_payload.get("sources") != list(_source_path_identity(root, sources))):
        raise CATSetupError("Prepared CAT native source list or extension name differs.")
    runtime_identity = {
                        "python_implementation": platform.python_implementation(),
                        "python_version_tuple": list(sys.version_info[:3]),
                        "python_abi": sysconfig.get_config_var("SOABI") or sys.implementation.cache_tag,
                        "torch_version": torch.__version__,
                        "torch_cuda_version": torch.version.cuda,
                        "platform_system": platform.system(),
                        "platform_machine": platform.machine(),
                        }
    for field, expected in runtime_identity.items():
        if identity.toolchain_identity_payload.get(field) != expected:
            raise CATSetupError(f"Prepared CAT native runtime identity differs for {field}.")
    requested_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    if requested_arch and requested_arch != identity.toolchain_identity_payload.get("effective_torch_cuda_arch_list"):
        raise CATSetupError("Prepared CAT native CUDA architecture differs from the runtime environment.")
    return identity


def ensure_lowrank_extension_loaded(
    source_root: str | Path | None = None,
    output_dir: str | Path | None = None,
    options: BuildOptions | None = None,
) -> Path:
    """Load a prepared native CAT extension without compiling in the worker."""

    global _LOADED_BINARY
    from .loader import load_extension

    build_options = options or _default_build_options()
    identity = inspect_prepared_extension(source_root, output_dir, build_options)
    binary = identity.binary_path
    if _LOADED_BINARY is not None and _LOADED_BINARY != binary:
        raise CATSetupError("A different CAT native binary is already loaded.")
    load_extension(binary)
    _LOADED_BINARY = binary
    if build_options.verification_callbacks:
        _require_verification_ops_present()
    return binary
