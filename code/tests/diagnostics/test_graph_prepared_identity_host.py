"""Host checks for the graph diagnostic's shared prepared identity."""

import hashlib
import json
import platform
import socket
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest
import torch

from cat.common import CATSetupError
from cat.kernels import build, loader
from diagnostics import graph_scaling as graph


@pytest.fixture(autouse=True)
def forbid_external_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forbid native loading, CUDA initialisation, networking and child processes."""
    def forbidden(*args: object, **kwargs: object) -> None:
        """Reject forbidden host-test boundaries."""
        raise AssertionError("identity test reached a forbidden boundary")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(torch.ops, "load_library", forbidden)
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)


def _digest(value: object) -> str:
    """Return the manifest's canonical JSON digest."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@pytest.fixture
def prepared(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Create one fake prepared binary and fully consistent manifest."""
    monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
    root = Path(build.__file__).resolve().parents[3]
    options = build._default_build_options()
    sources = build._extension_source_paths(root, options)
    source_digest = build._sources_digest(sources)
    toolchain = {
            "python_implementation": platform.python_implementation(),
            "python_version_tuple": list(sys.version_info[:3]),
            "python_abi": sysconfig.get_config_var("SOABI") or sys.implementation.cache_tag,
            "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
            "platform_system": platform.system(), "platform_machine": platform.machine(),
            "effective_torch_cuda_arch_list": "",
            }
    build_identity_payload = {
            "source_digest": source_digest, "toolchain_identity": toolchain,
            "extension_name": build._EXTENSION_NAME,
            "sources": list(build._source_path_identity(root, sources)),
            "build_options": {
                    "build_type": options.build_type, "cuda_architectures": list(options.cuda_architectures),
                    "extra_cxx_flags": list(options.extra_cxx_flags),
                    "extra_cuda_flags": list(options.extra_cuda_flags),
                    "verification_callbacks": options.verification_callbacks,
                    },
            }
    build_digest = _digest(build_identity_payload)
    output_dir = tmp_path / f"{build._EXTENSION_NAME}_{build_digest[:16]}"
    output_dir.mkdir()
    binary = output_dir / "fake_binary.pyd"
    binary.write_bytes(b"fake prepared binary for host identity tests")
    manifest = output_dir / "cat_lowrank_native.identity.json"
    manifest.write_text(json.dumps({
            "format_version": "cat_native_extension_identity_v1", "binary_path": str(binary.resolve()),
            "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(), "source_digest": source_digest,
            "toolchain_digest": _digest(toolchain), "build_identity_digest": build_digest,
            "toolchain_identity_payload": toolchain, "build_identity_payload": build_identity_payload,
            }), encoding="utf-8")
    monkeypatch.setattr(build, "_canonical_native_output_root", lambda _root: tmp_path)
    return binary, manifest


def test_prepared_identity_inspection_validates_without_loading(prepared: tuple[Path, Path]) -> None:
    """Pure inspection returns the validated binary and its build identity."""
    binary, manifest = prepared
    identity = build.inspect_prepared_extension(output_dir=manifest.parent.parent)
    assert identity.binary_path == binary.resolve()
    assert identity.binary_sha256 == hashlib.sha256(binary.read_bytes()).hexdigest()


def test_prepared_identity_rejects_missing_manifest(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An absent preparation cannot be used as a graph identity."""
    monkeypatch.setattr(build, "_canonical_native_output_root", lambda _root: tmp_path)
    with pytest.raises(CATSetupError, match="exactly one"):
        build.inspect_prepared_extension(output_dir=tmp_path)


@pytest.mark.parametrize("damage", ["binary", "manifest", "stale_source", "options"])
def test_prepared_identity_rejects_changed_or_ambiguous_preparation(
        prepared: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, damage: str) -> None:
    """Changed preparation cannot pass the common inspection boundary."""
    binary, manifest = prepared
    if damage == "binary":
        binary.write_bytes(b"altered binary")
    elif damage == "manifest":
        manifest.write_text("{}", encoding="utf-8")
    elif damage == "stale_source":
        monkeypatch.setattr(build, "_sources_digest", lambda _sources: "different source digest")
    elif damage == "options":
        monkeypatch.setattr(build, "_default_build_options", lambda: build.BuildOptions("debug", ("12.0",)))
    with pytest.raises(CATSetupError):
        build.inspect_prepared_extension(output_dir=manifest.parent.parent)


def test_existing_loader_uses_the_same_prepared_inspection(
        prepared: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """The existing CAT entry point loads the exact inspected binary."""
    binary, manifest = prepared
    seen: list[Path] = []
    monkeypatch.setattr(build, "_LOADED_BINARY", None)
    monkeypatch.setattr(loader, "load_extension", lambda path: seen.append(path))
    assert build.ensure_lowrank_extension_loaded(output_dir=manifest.parent.parent) == binary.resolve()
    assert seen == [binary.resolve()]


def test_graph_identity_binds_the_validated_prepared_binary(
        prepared: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """Graph identity changes when a valid prepared binary changes."""
    binary, manifest = prepared
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(manifest.parent.parent))
    monkeypatch.setattr(graph, "collect_source_identity", lambda **_kwargs: {
            "git_commit": "test-revision", "python_sources_sha256": "a" * 64})
    monkeypatch.setattr(graph, "_graph_gpu_identity", lambda: {})
    monkeypatch.setattr(graph, "_graph_gpu_environment_identity", lambda: {})
    monkeypatch.setattr(graph, "_graph_lockfile_identity", lambda: {})
    resolved = manifest.parent / "resolved.toml"
    resolved.write_text(Path("tests/fixtures/config/current/graph_scaling/graph_closed.toml").read_text(
            encoding="utf-8"), encoding="utf-8")
    config = graph.load_graph_scaling_config(resolved)
    first = graph._graph_identity(config=config, result_dir=manifest.parent, source_config="configs/graph.toml")
    assert first["prepared_extension"]["binary_sha256"] == hashlib.sha256(binary.read_bytes()).hexdigest()
    graph._verify_graph_identity(result_dir=manifest.parent, identity=first,
                                 expected_resolved_sha256=first["resolved_toml_sha256"],
                                 expected_source_config="configs/graph.toml", expected_algorithm="graph_closed")
    manifest.write_text(manifest.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    manifest_changed = graph._graph_identity(config=config, result_dir=manifest.parent, source_config="configs/graph.toml")
    assert manifest_changed["prepared_extension"]["manifest_sha256"] != first["prepared_extension"]["manifest_sha256"]
    with pytest.raises(graph.ExistingResultError, match="execution identity"):
        graph._verify_graph_identity(result_dir=manifest.parent, identity=first,
                                     expected_resolved_sha256=first["resolved_toml_sha256"],
                                     expected_source_config="configs/graph.toml", expected_algorithm="graph_closed")
    binary.write_bytes(b"different valid prepared binary")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    second = graph._graph_identity(config=config, result_dir=manifest.parent, source_config="configs/graph.toml")
    assert second["prepared_extension"] != first["prepared_extension"]
