"""Native extension build/load ownership and identity tests."""

from __future__ import annotations

import json
import hashlib
import shutil
import subprocess
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch.utils.cpp_extension as cpp_extension

from cat.common import CATSetupError
from cat.kernels import build, loader


_NATIVE_BUILD_ARTEFACT_SUFFIXES = (".obj", ".lib", ".exp", ".pyd", ".so", ".dll")
_VALID_DIGEST = "a" * 64


def test_native_identity_payload_is_immutable_and_json_serialisable() -> None:
    """Native identity snapshots cannot be changed after cache identity is computed."""

    identity = build._freeze_identity(
        {"build_options": {"cuda_architectures": ("12.0",)}, "sources": ("a.cu",)}
    )
    with pytest.raises(TypeError):
        identity["build_options"]["cuda_architectures"] = ("9.0",)
    assert json.loads(json.dumps(build._json_identity(identity))) == {
        "build_options": {"cuda_architectures": ["12.0"]},
        "sources": ["a.cu"],
    }


def test_atomic_json_publication_leaves_one_complete_file(tmp_path: Path) -> None:
    """Atomic native metadata publication leaves no shared temporary file."""

    target = tmp_path / "native.json"
    build._write_json_atomically(target, {"writer": 1}, "native_test_")
    build._write_json_atomically(target, {"writer": 2}, "native_test_")

    assert json.loads(target.read_text(encoding="utf-8")) == {"writer": 2}
    assert tuple(tmp_path.glob("native_test_*.tmp")) == ()


def test_atomic_json_publication_is_safe_for_concurrent_writers(tmp_path: Path) -> None:
    """Concurrent native metadata writers leave one complete final document."""

    target = tmp_path / "native.json"
    with ThreadPoolExecutor(max_workers=4) as executor:
        tuple(
            executor.map(
                lambda value: build._write_json_atomically(target, {"writer": value}, "native_concurrent_"),
                range(8),
            )
        )

    assert json.loads(target.read_text(encoding="utf-8"))["writer"] in range(8)
    assert tuple(tmp_path.glob("native_concurrent_*.tmp")) == ()


def test_cublas_link_flags_use_validated_toolkit_library() -> None:
    """The native GEMM link uses the same explicit CUDA toolkit root as the build."""

    root = _case_directory("cublas_link_flags")
    library_dir = root / "lib" / "x64" if build.os.name == "nt" else root / "lib64"
    library_dir.mkdir(parents=True)
    if build.os.name == "nt":
        (library_dir / "cublas.lib").write_bytes(b"fixture")
    with patch.object(build, "_cuda_home_path", return_value=root):
        flags = build._cublas_link_flags()
    assert flags == (
        [f"/LIBPATH:{library_dir}", "cublas.lib"]
        if build.os.name == "nt"
        else [f"-L{library_dir}", "-lcublas"]
    )


def _repo_temp_directory() -> Path:
    """Return the repo-local temp root required by the sandbox."""

    root = Path(__file__).resolve().parents[2] / "temp" / "kernel_build_cache_tests"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _case_directory(name: str) -> Path:
    """Return a clean deterministic repo-local directory for one test case."""

    base = _repo_temp_directory().resolve()
    path = (base / name).resolve()
    if not build._is_relative_to(path, base):
        raise AssertionError(f"Refusing test temp path outside {base}: {path}")
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def _valid_identity_manifest() -> dict[str, object]:
    """Return one manifest matching the build writer contract."""

    toolchain = {"toolchain": "stable"}
    payload = {"source_digest": _VALID_DIGEST, "toolchain_identity": toolchain}
    return {
        "format_version": "cat_native_extension_identity_v1",
        "binary_path": "",
        "binary_sha256": "",
        "source_digest": _VALID_DIGEST,
        "toolchain_digest": build._stable_digest(toolchain),
        "build_identity_digest": build._stable_digest(payload),
        "build_identity_payload": payload,
        "toolchain_identity_payload": toolchain,
    }


def _write_identity_manifest(root: Path, manifest: dict[str, object]) -> None:
    """Write one native identity manifest beside a fake binary."""

    binary = Path(str(manifest.get("binary_path") or root / "cat_native.so")).resolve()
    manifest["binary_path"] = str(binary)
    manifest["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
    (root / "cat_lowrank_native.identity.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )


def test_prepared_loader_uses_only_digest_build_directory() -> None:
    """A manifest outside the selected digest directory cannot affect loading."""

    root = _case_directory("prepared_digest_selection")
    manifest = _valid_identity_manifest()
    digest_dir = root / f"cat_lowrank_native_{manifest['build_identity_digest'][:16]}"
    digest_dir.mkdir()
    binary = digest_dir / "cat_native.so"
    binary.write_bytes(b"selected")
    manifest["binary_path"] = str(binary.resolve())
    _write_identity_manifest(digest_dir, manifest)
    foreign = root / "foreign"
    foreign.mkdir()
    foreign_binary = foreign / "cat_native.so"
    foreign_binary.write_bytes(b"foreign")
    _write_identity_manifest(foreign, _valid_identity_manifest())

    assert build._prepared_identity_manifest_path(root) == (
        digest_dir / "cat_lowrank_native.identity.json"
    )


def test_preparation_rejects_ambiguous_canonical_identity() -> None:
    """Two digest-selected prepared directories remain an explicit setup error."""

    root = _case_directory("prepared_digest_ambiguity")
    for suffix in ("a", "b"):
        manifest = _valid_identity_manifest()
        manifest["build_identity_digest"] = suffix * 64
        digest_dir = root / f"cat_lowrank_native_{suffix * 16}"
        digest_dir.mkdir()
        binary = digest_dir / "cat_native.so"
        binary.write_bytes(suffix.encode())
        manifest["binary_path"] = str(binary.resolve())
        _write_identity_manifest(digest_dir, manifest)

    with pytest.raises(CATSetupError, match="Found 2"):
        build._prepared_identity_manifest_path(root)


def _registered_namespace() -> SimpleNamespace:
    """Return one populated CAT namespace without asserting an operation catalogue."""

    return SimpleNamespace()


def _layout_for(repo_root: Path, output_dir: Path, sources: list[Path], options: build.BuildOptions) -> build.NativeBuildLayout:
    """Return a build layout through the full native identity path."""

    with patch.object(build, "_toolchain_identity_payload", return_value={"toolchain": "stable"}):
        identity = build._native_build_identity(
            repo_root,
            sources,
            options,
            ["-O2"],
            ["-O2"],
            [],
            [],
            "ninja",
        )
    return build._native_build_layout(repo_root, output_dir, identity.build_identity_digest)


def _native_build_artefacts_in_source_tree(root: Path) -> list[Path]:
    """Return generated native artefacts found beside checked-in kernel sources."""

    kernel_roots = (
        root / "src/cat/kernels/cpp",
        root / "src/cat/kernels/cuda",
    )
    return sorted(
        path
        for kernel_root in kernel_roots
        for path in kernel_root.glob("*")
        if path.is_file() and path.suffix.lower() in _NATIVE_BUILD_ARTEFACT_SUFFIXES
    )


class KernelBuildCacheTests(unittest.TestCase):
    """Check native build identity and cache handling without pytest."""

    def setUp(self) -> None:
        """Isolate fake-loader bookkeeping from the binary loaded by the acceptance command."""
        self.loaded_identity = patch.object(loader, "_LOADED_IDENTITY", None)
        self.loaded_identity.start()
        self.addCleanup(self.loaded_identity.stop)
        self.environment = patch.dict(build.os.environ)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        for name in ("CAT_NATIVE_BUILD_DEADLINE_SECONDS", "TORCH_CUDA_ARCH_LIST", "CAT_VERIFY_CUDA_API"):
            build.os.environ.pop(name, None)

    def test_default_build_options_target_release_architecture_12_0(self) -> None:
        """Use the fixed release compute capability when callers omit options."""

        with patch.dict(build.os.environ, {}, clear=True):
            options = build._default_build_options()

        self.assertEqual(options.build_type, "release")
        self.assertEqual(options.cuda_architectures, ("12.0",))

    def test_release_optimisation_flags_follow_host_compiler_policy(self) -> None:
        """Use MSVC optimisation for host code and GCC/Clang optimisation elsewhere."""

        with patch.object(build.os, "name", "nt"):
            self.assertEqual(build._release_optimisation_flags(), (["/O2", "/std:c++17"], ["-O3", "-std=c++17"]))
        with patch.object(build.os, "name", "posix"):
            self.assertEqual(build._release_optimisation_flags(), (["-O3", "-std=c++17"], ["-O3", "-std=c++17"]))

    def test_native_build_artefact_guard_covers_expected_binary_suffixes(self) -> None:
        """Check the source-tree guard recognises native compiler and linker outputs."""

        root = _case_directory("artefact_guard")
        for suffix in _NATIVE_BUILD_ARTEFACT_SUFFIXES:
            artefact = root / "src/cat/kernels/cpp" / f"native{suffix}"
            artefact.parent.mkdir(parents=True, exist_ok=True)
            artefact.write_bytes(b"generated")

        found = _native_build_artefacts_in_source_tree(root)

        self.assertEqual({path.suffix for path in found}, set(_NATIVE_BUILD_ARTEFACT_SUFFIXES))

    def test_kernel_source_tree_has_no_native_build_artefacts(self) -> None:
        """Reject generated native binaries and intermediates in source directories."""

        root = Path(__file__).resolve().parents[2]

        self.assertEqual(_native_build_artefacts_in_source_tree(root), [])

    def test_repository_root_has_no_legacy_native_build_output_directory(self) -> None:
        """Native build artefacts belong under temp/torch_extensions."""

        root = Path(__file__).resolve().parents[2]

        self.assertFalse((root / "t").exists(), "native build artefacts belong under temp/torch_extensions")

    def test_non_ninja_build_temp_dir_stays_under_binary_output_dir(self) -> None:
        """Keep distutils intermediate files inside the resolved build output root."""

        root = _case_directory("non_ninja_temp_dir")
        build_dir = root / "torch_extensions" / "cat_lowrank_native_digest"
        temp_dir = build._non_ninja_build_temp_dir(build_dir).resolve()

        self.assertEqual(temp_dir.parent, build_dir.resolve())

    def test_native_build_layout_rejects_kernel_source_output_root(self) -> None:
        """Reject a native build output root inside src/cat/kernels."""

        repo_root = _case_directory("layout_rejects_source_output")
        source = repo_root / "src/cat/kernels/cpp/bindings.cpp"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("source", encoding="utf-8")

        with self.assertRaisesRegex(CATSetupError, "output root"):
            _layout_for(
                repo_root,
                repo_root / "src/cat/kernels/generated",
                [source],
                build.BuildOptions("release", ("12.0",)),
            )

    def test_build_directory_key_includes_source_bytes(self) -> None:
        """Prove source edits receive a distinct native build directory."""

        repo_root = _case_directory("build_key_ignores_source_bytes")
        source = repo_root / "src/cat/kernels/cpp/bindings.cpp"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("one", encoding="utf-8")
        options = build.BuildOptions("release", ("12.0",))
        before = _layout_for(
            repo_root,
            repo_root / "temp/torch_extensions",
            [source],
            options,
        ).build_dir
        source.write_text("two", encoding="utf-8")
        after = _layout_for(
            repo_root,
            repo_root / "temp/torch_extensions",
            [source],
            options,
        ).build_dir

        self.assertNotEqual(before, after)

    def test_build_directory_key_changes_for_build_options(self) -> None:
        """Prove different native build options use a different build directory."""

        repo_root = _case_directory("build_key_options_change")
        source = repo_root / "src/cat/kernels/cpp/bindings.cpp"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("source", encoding="utf-8")
        release = _layout_for(
            repo_root,
            repo_root / "temp/torch_extensions",
            [source],
            build.BuildOptions("release", ("12.0",)),
        ).build_dir
        verified = _layout_for(
            repo_root,
            repo_root / "temp/torch_extensions",
            [source],
            build.BuildOptions("release", ("12.0",), verification_callbacks=True),
        ).build_dir

        self.assertNotEqual(release, verified)

    def test_source_edit_changes_provenance_digest(self) -> None:
        """Prove source bytes remain part of extension provenance."""

        repo_root = _case_directory("source_digest_changes")
        source = repo_root / "src/cat/kernels/cpp/bindings.cpp"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("one", encoding="utf-8")
        first = build._sources_digest([source])
        source.write_text("two", encoding="utf-8")
        second = build._sources_digest([source])

        self.assertNotEqual(first, second)

    def test_cudnn_header_edit_changes_exact_acquisition_digest(self) -> None:
        """Prove vendored cuDNN headers remain part of the native identity."""

        repo_root = _case_directory("cudnn_header_digest_changes")
        source = repo_root / "src/cat/kernels/cuda/exact_acquisition.cu"
        header = repo_root / "src/cat/kernels/third_party/cudnn/include/cudnn_graph.h"
        source.parent.mkdir(parents=True, exist_ok=True)
        header.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("source", encoding="utf-8")
        header.write_text("one", encoding="utf-8")

        first = build._sources_digest([source])
        header.write_text("two", encoding="utf-8")
        second = build._sources_digest([source])

        self.assertNotEqual(first, second)

    def test_build_directory_key_changes_for_toolchain_identity(self) -> None:
        """Prove toolchain identity remains part of the native cache key."""

        repo_root = _case_directory("toolchain_key_changes")
        source = repo_root / "src/cat/kernels/cpp/bindings.cpp"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("source", encoding="utf-8")
        options = build.BuildOptions("release", ("12.0",))
        with patch.object(build, "_toolchain_identity_payload", return_value={"toolchain": "one"}):
            first = build._native_build_identity(
                repo_root,
                [source],
                options,
                ["-O2"],
                ["-O2"],
                [],
                [],
                "ninja",
            )
        with patch.object(build, "_toolchain_identity_payload", return_value={"toolchain": "two"}):
            second = build._native_build_identity(
                repo_root,
                [source],
                options,
                ["-O2"],
                ["-O2"],
                [],
                [],
                "ninja",
            )

        self.assertNotEqual(first.build_identity_digest, second.build_identity_digest)

    def test_missing_required_toolchain_identity_raises(self) -> None:
        """Fail before load when a required toolchain identity field is missing."""

        with patch.object(build.os, "name", "posix"):
            with patch.object(build.platform, "python_implementation", lambda: ""):
                with patch.object(
                    build,
                    "_non_windows_toolchain_identity",
                    return_value={
                        "cuda_toolkit_root": "cuda",
                        "nvcc_path": "nvcc",
                        "nvcc_version": "nvcc version",
                        "cxx_path": "cxx",
                        "cxx_version": "cxx version",
                        "linker_path": "ld",
                        "linker_version": "ld version",
                    },
                ):
                    with self.assertRaisesRegex(CATSetupError, "python_implementation"):
                        build._toolchain_identity_payload("ninja")

    def test_abandoned_lock_cleanup_is_limited_to_selected_build_directory(self) -> None:
        """Remove stale lock files only from the selected native build directory."""

        root = _case_directory("lock_cleanup")
        selected = root / "temp/torch_extensions/cat_lowrank_native_selected"
        other = root / "temp/torch_extensions/cat_lowrank_native_other"
        selected.mkdir(parents=True)
        other.mkdir(parents=True)
        for name in ("lock", ".ninja_lock"):
            (selected / name).write_text("stale", encoding="utf-8")
            (other / name).write_text("stale", encoding="utf-8")

        with patch.object(build.os, "name", "posix"):
            with patch.object(build, "_native_build_processes", return_value=()):
                build._clear_abandoned_build_locks(selected)

        self.assertFalse((selected / "lock").exists())
        self.assertFalse((selected / ".ninja_lock").exists())
        self.assertTrue((other / "lock").exists())
        self.assertTrue((other / ".ninja_lock").exists())

    def test_live_build_process_causes_loud_lock_failure(self) -> None:
        """Keep lock files when a matching native build process is still visible."""

        root = _case_directory("live_lock_failure")
        selected = root / "temp/torch_extensions/cat_lowrank_native_selected"
        selected.mkdir(parents=True)
        lock = selected / ".ninja_lock"
        lock.write_text("live", encoding="utf-8")
        evidence = (build.NativeBuildProcess(1234, "ninja.exe", f"ninja -C {selected}"),)

        with patch.object(build.os, "name", "posix"):
            with patch.object(build, "_native_build_processes", return_value=evidence):
                with self.assertRaisesRegex(CATSetupError, "Process IDs: 1234"):
                    build._clear_abandoned_build_locks(selected)

        self.assertTrue(lock.exists())

    def test_unreadable_named_build_process_blocks_lock_cleanup(self) -> None:
        """Treat unreadable command lines as live while selected locks exist."""

        for name in sorted(build._NAMED_BUILD_PROCESSES):
            root = _case_directory(f"unreadable_{name}")
            selected = root / "temp/torch_extensions/cat_lowrank_native_selected"
            selected.mkdir(parents=True)
            lock = selected / "lock"
            lock.write_text("live", encoding="utf-8")
            process = build.NativeBuildProcess(77, f"{name}.exe", None)

            with patch.object(build.os, "name", "posix"):
                with patch.object(build, "_native_build_processes", return_value=(process,)):
                    with self.assertRaisesRegex(CATSetupError, "Process IDs: 77"):
                        build._clear_abandoned_build_locks(selected)

            self.assertTrue(lock.exists())

    def test_windows_selected_lock_blocks_without_local_evidence(self) -> None:
        """Block selected Windows lock cleanup without CIM or local stale evidence."""

        root = _case_directory("windows_lock_no_marker")
        selected = root / "temp/torch_extensions/cat_lowrank_native_selected"
        selected.mkdir(parents=True)
        lock = selected / ".ninja_lock"
        lock.write_text("live", encoding="utf-8")

        with patch.object(build.os, "name", "nt"):
            with patch.object(
                build,
                "_native_build_processes",
                lambda: (_ for _ in ()).throw(AssertionError("CIM must not run")),
            ):
                with self.assertRaisesRegex(CATSetupError, "lock is present"):
                    build._clear_abandoned_build_locks(selected)

        self.assertTrue(lock.exists())

    def test_windows_selected_lock_blocks_with_stale_local_evidence(self) -> None:
        """Preserve selected Windows locks even when the marker appears stale."""

        root = _case_directory("windows_lock_stale_marker")
        selected = root / "temp/torch_extensions/cat_lowrank_native_selected"
        selected.mkdir(parents=True)
        lock = selected / ".ninja_lock"
        lock.write_text("stale", encoding="utf-8")
        marker = selected / "cat_lowrank_native.ninja_build.json"
        marker.write_text(
            json.dumps(
                {
                    "build_dir": str(selected.resolve()),
                    "process_id": 987654,
                    "command_intent": build._NINJA_COMMAND_INTENT,
                    "start_time": "2026-09-05T20:42:16Z",
                }
            ),
            encoding="utf-8",
        )

        marker_bytes = marker.read_bytes()
        with patch.object(build.os, "name", "nt"):
            with self.assertRaisesRegex(CATSetupError, "lock is present"):
                build._clear_abandoned_build_locks(selected)

        self.assertEqual(lock.read_text(encoding="utf-8"), "stale")
        self.assertEqual(marker.read_bytes(), marker_bytes)

    def test_non_ninja_build_command_uses_build_root_for_sources_and_outputs(self) -> None:
        """Route non-ninja sources, objects, binaries, and import files under build_dir."""

        repo_root = _case_directory("non_ninja_build_command")
        cpp_source = repo_root / "src/cat/kernels/cpp/selection.cpp"
        cuda_source = repo_root / "src/cat/kernels/cuda/selection.cu"
        cpp_source.parent.mkdir(parents=True, exist_ok=True)
        cuda_source.parent.mkdir(parents=True, exist_ok=True)
        cpp_source.write_text("cpp", encoding="utf-8")
        cuda_source.write_text("cuda", encoding="utf-8")
        layout = _layout_for(
            repo_root,
            repo_root / "temp/torch_extensions",
            [cpp_source, cuda_source],
            build.BuildOptions("release", ("12.0",)),
        )
        captured: dict[str, object] = {}

        class FakeCommand:
            """Capture build_ext paths without invoking a compiler."""

            def ensure_finalized(self) -> None:
                """Record that setuptools finalisation was requested."""

                captured["finalized"] = True

            def run(self) -> None:
                """Record resolved build paths without compiling."""

                captured["build_lib"] = self.build_lib
                captured["build_temp"] = self.build_temp
                captured["inplace"] = self.inplace
                captured["cwd"] = Path.cwd()

        class FakeDistribution:
            """Capture extension setup without invoking setuptools."""

            def __init__(self, payload: dict[str, object]) -> None:
                self.command = FakeCommand()
                captured["payload"] = payload

            def get_command_obj(self, name: str) -> FakeCommand:
                """Return the fake build command requested by setuptools."""

                captured["command_name"] = name
                return self.command

        with patch("torch.utils.cpp_extension.CUDAExtension", lambda **kwargs: SimpleNamespace(**kwargs)):
            with patch.object(
                cpp_extension.BuildExtension,
                "with_options",
                staticmethod(lambda use_ninja: ("build_ext", use_ninja)),
            ):
                with patch("setuptools.Distribution", FakeDistribution):
                    with patch.object(build.os, "name", "nt"):
                        build._build_extension_without_ninja(
                            [cpp_source, cuda_source],
                            layout,
                            ["-O2"],
                            ["-O2"],
                            [],
                            [],
                        )

        payload = captured["payload"]
        assert isinstance(payload, dict)
        extension = payload["ext_modules"][0]
        staged_sources = [(layout.build_dir / source).resolve() for source in extension.sources]
        self.assertTrue(all(build._is_relative_to(source, layout.build_dir) for source in staged_sources))
        self.assertEqual(
            [Path(source).as_posix() for source in extension.sources],
            [
                "non_ninja_sources/cpp/selection.cpp",
                "non_ninja_sources/cuda/selection.cu",
            ],
        )
        self.assertTrue((layout.build_dir / "non_ninja_sources/cpp/selection.cpp").is_file())
        self.assertTrue((layout.build_dir / "non_ninja_sources/cuda/selection.cu").is_file())
        self.assertEqual(captured["build_lib"], str(layout.build_dir))
        self.assertEqual(captured["build_temp"], str(layout.non_ninja_temp_dir))
        self.assertIs(captured["inplace"], False)
        self.assertEqual(captured["cwd"], layout.build_dir)
        self.assertEqual(Path.cwd(), Path(__file__).resolve().parents[2])
        self.assertTrue(
            any(
                flag.startswith("/IMPLIB:")
                and build._is_relative_to(Path(flag.removeprefix("/IMPLIB:")), layout.build_dir)
                for flag in extension.extra_link_args
            )
        )

    def test_non_ninja_build_restores_working_directory_after_failure(self) -> None:
        """Restore the caller directory when setuptools fails after chdir."""

        repo_root = _case_directory("non_ninja_build_cwd_failure")
        source = repo_root / "src/cat/kernels/cpp/selection.cpp"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("cpp", encoding="utf-8")
        layout = _layout_for(
            repo_root,
            repo_root / "temp/torch_extensions",
            [source],
            build.BuildOptions("release", ("12.0",)),
        )
        caller_cwd = Path.cwd()

        class FailingCommand:
            """Raise after entering the build root."""

            def ensure_finalized(self) -> None:
                pass

            def run(self) -> None:
                self.cwd = Path.cwd()
                raise RuntimeError("setuptools failure")

        class FailingDistribution:
            """Capture a command that fails during execution."""

            def __init__(self, payload: dict[str, object]) -> None:
                self.command = FailingCommand()

            def get_command_obj(self, name: str) -> FailingCommand:
                return self.command

        with patch("torch.utils.cpp_extension.CUDAExtension", lambda **kwargs: SimpleNamespace(**kwargs)):
            with patch.object(
                cpp_extension.BuildExtension,
                "with_options",
                staticmethod(lambda use_ninja: ("build_ext", use_ninja)),
            ):
                with patch("setuptools.Distribution", FailingDistribution):
                    with self.assertRaisesRegex(RuntimeError, "setuptools failure"):
                        build._build_extension_without_ninja(
                            [source],
                            layout,
                            ["-O2"],
                            ["-O2"],
                            [],
                            [],
                        )

        self.assertEqual(Path.cwd(), caller_cwd)

    def test_cat_dispatcher_registration_is_owned_by_bindings_cpp(self) -> None:
        """Check dispatcher registration remains centralised in bindings.cpp."""

        root = Path(__file__).resolve().parents[2]
        implementation_files = tuple(
            (root / "src/cat/kernels/cpp").glob("exact_*.cpp")
        ) + (root / "src/cat/kernels/cpp/selection.cpp",)
        forbidden_tokens = ("TORCH_LIBRARY", "module.def", "module.impl")
        for path in implementation_files:
            source = path.read_text(encoding="utf-8")
            self.assertFalse(any(token in source for token in forbidden_tokens), str(path))

        bindings = (root / "src/cat/kernels/cpp/bindings.cpp").read_text(encoding="utf-8")
        for op_name in (
            "attention_head_backward_values_out",
            "ffn_block_backward_values_out",
            "moe_active_expert_backward_values_from_state_out",
            "seeded_dropout_out",
            "seeded_dropout_backward_out",
            "selector_select_out",
            "selected_mean_energy_fraction_out",
        ):
            self.assertGreaterEqual(bindings.count(f'"{op_name}'), 2)

    def test_compact_indexed_optimiser_abi_is_canonical_in_bindings(self) -> None:
        """The four optimiser names and schemas stay aligned at native boundaries."""

        expected = {
            "compact_indexed_sgd_update_trusted_",
            "compact_indexed_momentum_update_trusted_",
            "compact_indexed_adamw_update_trusted_",
            "compact_indexed_adamw_update_with_second_moment_trusted_",
        }
        bindings = (Path(__file__).resolve().parents[2] / "src/cat/kernels/cpp/bindings.cpp").read_text(
            encoding="utf-8"
        )
        for operation in expected:
            self.assertIn(f'"{operation}"', bindings)

    def test_exact_packing_abi_is_removed_from_bindings(self) -> None:
        """Exact values are emitted by the live compact producers."""

        operation = "pack_exact_compact_values_out"
        root = Path(__file__).resolve().parents[2]
        bindings = (root / "src/cat/kernels/cpp/bindings.cpp").read_text(encoding="utf-8")
        self.assertNotIn(f'"{operation}', bindings)

        for relative_path in (
            "src/cat/kernels/cpp/optimisation.cpp",
            "src/cat/kernels/cuda/exact_acquisition.cu",
        ):
            source = (root / relative_path).read_text(encoding="utf-8")
            self.assertNotIn(operation, source, relative_path)

    def test_build_has_no_global_runtime_operation_catalogue(self) -> None:
        """Keep runtime operation checks at their direct caller boundaries."""

        source = (Path(__file__).resolve().parents[2] / "src/cat/kernels/build.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("_REQUIRED_EXTENSION_OPS", source)

    def test_compact_copy_has_scalar_count_and_alias_contract(self) -> None:
        """Compact copying validates its scalar count and mutable storage boundary."""

        source = (
            Path(__file__).resolve().parents[2] / "src/cat/kernels/cpp/estimation.cpp"
        ).read_text(encoding="utf-8")
        self.assertIn('require_scalar(count, "count")', source)
        self.assertGreaterEqual(source.count("require_no_overlap("), 4)

    def test_selector_publishes_true_scalar_status_outputs(self) -> None:
        """Selection rejects non-scalar count, latch, and diagnostic outputs."""

        source = (
            Path(__file__).resolve().parents[2] / "src/cat/kernels/cpp/selection.cpp"
        ).read_text(encoding="utf-8")
        for name in (
            "fatal_status",
            "active_count",
            "dormant_count",
            "requested_variance_mass",
            "selected_variance_mass",
            "whole_unit_overshoot",
        ):
            self.assertIn(f'require_scalar({name}, "{name}")', source)

    def test_cuda_failure_latches_keep_first_nonzero_error(self) -> None:
        """Every native CUDA failure helper uses an atomic first-error latch."""

        root = Path(__file__).resolve().parents[2]
        for relative_path in (
            "src/cat/kernels/cuda/selection.cu",
            "src/cat/kernels/cuda/optimisation.cu",
            "src/cat/kernels/cuda/observation.cu",
            "src/cat/kernels/cuda/exact_acquisition.cu",
            "src/cat/kernels/cuda/estimation.cu",
        ):
            source = (root / relative_path).read_text(encoding="utf-8")
            self.assertIn("set_first_error", source, relative_path)
            self.assertIn("atomicCAS(status, 0,", source, relative_path)

    def test_optimiser_uses_true_scalar_state_contracts(self) -> None:
        """Optimiser wrappers reject vector-shaped state and scale values."""

        source = (
            Path(__file__).resolve().parents[2] / "src/cat/kernels/cpp/optimisation.cpp"
        ).read_text(encoding="utf-8")
        for name in (
            "clip_scale",
            "fatal_selector_status",
            "fatal_estimator_status",
            "step",
            "count",
            "clip_scale_active",
            "clip_scale_dormant",
        ):
            self.assertIn(f'require_scalar({name}, "{name}")', source)

    def test_optimiser_checks_mutable_storage_ranges(self) -> None:
        """Optimiser validation checks mutable state ranges before launch."""

        source = (
            Path(__file__).resolve().parents[2] / "src/cat/kernels/cpp/optimisation.cpp"
        ).read_text(encoding="utf-8")
        self.assertGreaterEqual(source.count("require_no_overlap("), 10)

    def test_selector_checks_mutable_storage_ranges(self) -> None:
        """Selector validation checks output ranges before launch."""

        source = (
            Path(__file__).resolve().parents[2] / "src/cat/kernels/cpp/selection.cpp"
        ).read_text(encoding="utf-8")
        self.assertGreaterEqual(source.count("require_no_overlap("), 14)

    def test_exact_acquisition_uses_true_scalar_control_contracts(self) -> None:
        """Exact-value wrappers reject vector-shaped counts and failure latches."""

        source = "\n".join(
            path.read_text(encoding="utf-8")
            for path in (Path(__file__).resolve().parents[2] / "src/cat/kernels/cpp").glob("exact_*.cpp")
        )
        self.assertIn('require_scalar(active_count, "active_count")', source)
        self.assertIn('require_scalar(fatal_selector_status, "fatal_selector_status")', source)
        self.assertIn('require_scalar(fatal_status, "fatal_status")', source)

    def test_variance_uses_true_scalar_control_contracts(self) -> None:
        """Variance dispatch rejects vector-shaped width and failure controls."""

        source = (
            Path(__file__).resolve().parents[2] / "src/cat/kernels/cpp/estimation.cpp"
        ).read_text(encoding="utf-8")
        self.assertIn('require_scalar(factor_width, "factor_width")', source)
        self.assertIn('require_scalar(fatal_estimator_status, "fatal_estimator_status")', source)

    def test_lowrank_native_source_list_owns_variance_lane(self) -> None:
        """Check variance kernels remain part of current estimation and observation sources."""

        self.assertNotIn("src/cat/kernels/cpp/variance.cpp", build._CAT_NATIVE_SOURCES)
        self.assertNotIn("src/cat/kernels/cuda/variance.cu", build._CAT_NATIVE_SOURCES)
        self.assertIn("src/cat/kernels/cpp/estimation.cpp", build._CAT_NATIVE_SOURCES)
        self.assertIn("src/cat/kernels/cpp/observation.cpp", build._CAT_NATIVE_SOURCES)
        self.assertIn("src/cat/kernels/cuda/estimation.cu", build._CAT_NATIVE_SOURCES)
        self.assertIn("src/cat/kernels/cuda/observation.cu", build._CAT_NATIVE_SOURCES)

    def test_ensure_does_not_trust_already_registered_dispatcher(self) -> None:
        """Require prepared identity evidence even when dispatcher names are present."""

        root = _case_directory("ensure_rejects_unverified_registered")
        binary = root / "cat_native.so"
        with patch.object(build, "_LOADED_BINARY", binary):
            with patch.object(build.torch, "ops", SimpleNamespace(CAT=_registered_namespace())):
                with patch.object(
                    build,
                    "_prepare_native_build_environment",
                    lambda: None,
                ):
                        with patch.object(build, "_extension_source_paths", return_value=[]):
                            with patch.object(build, "_canonical_native_output_root", return_value=root / "extensions"):
                                with self.assertRaisesRegex(CATSetupError, "exactly one prepared identity"):
                                    build.ensure_lowrank_extension_loaded(root, root / "extensions")

    def test_ensure_reuses_exact_prepared_extension_without_building(self) -> None:
        """Load only the binary named by a current prepared identity manifest."""

        root = _case_directory("ensure_delegates_unregistered")
        compiled = root / "extensions" / "cat_lowrank_native_pending" / "cat_lowrank_native.so"
        compiled.parent.mkdir(parents=True)
        manifest = _valid_identity_manifest()
        toolchain = {
                    "python_implementation": build.platform.python_implementation(),
                    "python_version_tuple": list(build.sys.version_info[:3]),
                    "python_abi": build.sysconfig.get_config_var("SOABI") or build.sys.implementation.cache_tag,
                    "torch_version": build.torch.__version__, "torch_cuda_version": build.torch.version.cuda,
                    "platform_system": build.platform.system(), "platform_machine": build.platform.machine(),
                    }
        manifest["source_digest"] = build._sources_digest([])
        manifest["toolchain_identity_payload"] = toolchain
        manifest["toolchain_digest"] = build._stable_digest(toolchain)
        manifest["build_identity_payload"] = build._build_identity_payload(
                    root, [], build._default_build_options(), [], [], [], [], toolchain)
        manifest["build_identity_digest"] = build._stable_digest(manifest["build_identity_payload"])
        compiled = compiled.parent.parent / f"cat_lowrank_native_{manifest['build_identity_digest'][:16]}" / compiled.name
        compiled.parent.mkdir(parents=True, exist_ok=True)
        compiled.write_bytes(b"prepared")
        manifest.update(
            {
                "binary_path": str(compiled.resolve()),
                "binary_sha256": hashlib.sha256(compiled.read_bytes()).hexdigest(),
            }
        )
        _write_identity_manifest(compiled.parent, manifest)

        with patch.object(build, "_canonical_native_output_root", return_value=root / "extensions"):
            with patch.object(build.torch, "ops", SimpleNamespace()):
                with patch.object(
                    build,
                    "_prepare_native_build_environment",
                    side_effect=AssertionError("runtime must not inspect the compiler"),
                ):
                    with patch.object(
                        build,
                        "_native_build_identity",
                        side_effect=AssertionError("runtime must not rebuild source identity"),
                    ):
                        with patch.object(build, "build_extension", side_effect=AssertionError("unexpected build")):
                            with patch("cat.kernels.loader.load_extension"), patch.object(build, "_extension_source_paths", return_value=[]), patch.object(build, "_LOADED_BINARY", None):
                                result = build.ensure_lowrank_extension_loaded(root, root / "extensions")

        self.assertEqual(result, compiled.resolve())

    def test_ninja_build_uses_controlled_path_and_writes_manifest(self) -> None:
        """Keep Ninja on source paths and write identity only after a binary exists."""

        repo_root = _case_directory("ninja_original_sources_manifest")
        source = repo_root / "src/cat/kernels/cpp/bindings.cpp"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("source", encoding="utf-8")
        captured: dict[str, object] = {}

        def fake_controlled_build(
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
            """Capture controlled Ninja build arguments and create one fake binary."""

            captured["sources"] = sources
            captured["build_dir"] = build_dir
            captured["extra_cflags"] = extra_cflags
            captured["extra_cuda_cflags"] = extra_cuda_cflags
            captured["extra_include_paths"] = extra_include_paths
            captured["extra_ldflags"] = extra_ldflags
            captured["deadline_seconds"] = deadline_seconds
            captured["started_at"] = started_at
            build_dir.mkdir(parents=True, exist_ok=True)
            (build_dir / "cat_lowrank_native.pyd").write_bytes(b"native")

        with patch.object(build, "_prepare_native_build_environment", lambda _deadline=None: None):
            with patch.object(build, "_require_cuda_build", lambda: None):
                with patch.object(build, "_extension_source_paths", return_value=[source]):
                    with patch.object(build, "_toolchain_identity_payload", return_value={"toolchain": "stable"}):
                        with patch("torch.utils.cpp_extension.is_ninja_available", lambda: True):
                            with patch.object(build, "_clear_abandoned_build_locks", lambda _path: None):
                                with patch.object(build, "_run_controlled_ninja_build", fake_controlled_build):
                                    with patch.object(build.torch.ops, "load_library", lambda _path: None):
                                        binary = build._build_extension_in_process(
                                            repo_root,
                                            repo_root / "temp/torch_extensions",
                                            build.BuildOptions("release", ("12.0",)),
                                        )

        self.assertEqual(captured["sources"], [source])
        host_flags, cuda_flags = build._release_optimisation_flags()
        self.assertEqual(captured["extra_cflags"], host_flags)
        self.assertEqual(captured["extra_cuda_cflags"], cuda_flags)
        self.assertIsNone(captured["deadline_seconds"])
        self.assertEqual(binary, build._expected_binary_path(binary.parent))
        self.assertTrue((binary.parent / "cat_lowrank_native.identity.json").is_file())

    def test_build_rejects_noncanonical_or_duplicate_loadable_outputs(self) -> None:
        """Reject outputs that do not equal the active extension path."""

        root = _case_directory("noncanonical_native_outputs")
        build_dir = root / "build"
        build_dir.mkdir()
        expected = build._expected_binary_path(build_dir)
        (build_dir / "cat_lowrank_native.so").write_bytes(b"wrong suffix")
        (build_dir / ("cat_lowrank_native.extra" + expected.suffix)).write_bytes(b"duplicate")

        with self.assertRaisesRegex(CATSetupError, "canonical CAT native extension output"):
            build._validate_built_binary(build_dir)

    def test_build_rejects_missing_canonical_output(self) -> None:
        """Reject a build that leaves only import files or no loadable binary."""

        root = _case_directory("missing_canonical_native_output")
        build_dir = root / "build"
        build_dir.mkdir()
        (build_dir / "cat_lowrank_native.lib").write_bytes(b"import library")
        (build_dir / "cat_lowrank_native.exp").write_bytes(b"exports")

        with self.assertRaisesRegex(CATSetupError, "canonical CAT native extension output"):
            build._validate_built_binary(build_dir)

    def test_non_ninja_build_canonicalises_one_platform_tagged_binary(self) -> None:
        """Map setuptools' one platform-tagged output to the installed CAT name."""

        root = _case_directory("canonicalise_non_ninja_binary")
        build_dir = root / "build"
        build_dir.mkdir()
        tagged = build_dir / "cat_lowrank_native.cp313-win_amd64.pyd"
        tagged.write_bytes(b"binary")

        build._canonicalise_non_ninja_binary(build_dir)

        expected = build._expected_binary_path(build_dir)
        self.assertTrue(expected.is_file())
        self.assertFalse(tagged.exists())

    def test_non_ninja_build_removes_tagged_duplicate_when_canonical_exists(self) -> None:
        """Keep one canonical output when setuptools leaves a tagged duplicate."""

        root = _case_directory("canonicalise_existing_non_ninja_binary")
        build_dir = root / "build"
        build_dir.mkdir()
        expected = build._expected_binary_path(build_dir)
        expected.write_bytes(b"canonical")
        tagged = build_dir / "cat_lowrank_native.cp313-win_amd64.pyd"
        tagged.write_bytes(b"duplicate")

        build._canonicalise_non_ninja_binary(build_dir)

        self.assertTrue(expected.is_file())
        self.assertFalse(tagged.exists())

    def test_expected_target_derivation_for_current_source_list(self) -> None:
        """Derive PyTorch object targets and the final library target for current sources."""

        root = Path(__file__).resolve().parents[2]
        sources = [root / relative for relative in build._CAT_NATIVE_SOURCES]

        targets = build._expected_ninja_targets(sources)

        target_names = [target.name for target in targets]
        self.assertIn("selection.o", target_names)
        self.assertIn("selection.cuda.o", target_names)
        self.assertIn(f"cat_lowrank_native{build._require_torch_cpp_helper('LIB_EXT')}", target_names)
        self.assertEqual(len([target for target in targets if target.kind == "compile"]), len(sources))

    def test_missing_generated_ninja_target_fails_loudly(self) -> None:
        """Fail when the generated graph is missing an expected compile target."""

        root = _case_directory("missing_ninja_target")
        source = root / "src/cat/kernels/cpp/bindings.cpp"
        source.parent.mkdir(parents=True)
        source.write_text("source", encoding="utf-8")
        targets = build._expected_ninja_targets([source])

        with patch.object(build, "_generated_ninja_targets", return_value={targets[-1].name}):
            with self.assertRaisesRegex(CATSetupError, "bindings.cpp"):
                build._confirm_expected_ninja_targets(root, targets)

    def test_compile_target_failure_includes_source_path_and_command(self) -> None:
        """Report source path and command when a compile target fails."""

        root = _case_directory("compile_target_failure")
        source = root / "src/cat/kernels/cpp/bindings.cpp"
        source.parent.mkdir(parents=True)
        source.write_text("source", encoding="utf-8")
        target = build.NativeNinjaTarget("compile", "bindings.o", source)

        class FailedProcess:
            """Fake failed subprocess for a compile target."""

            returncode = 2

            def communicate(self, timeout: float | None = None) -> tuple[str, str]:
                """Return captured process output."""

                return "compile stdout", "compile stderr"

        with patch.object(build.subprocess, "Popen", lambda *_args, **_kwargs: FailedProcess()):
            with self.assertRaisesRegex(CATSetupError, "bindings.cpp.*ninja -v -j 1 bindings.o"):
                build._run_ninja_target(root, target, None)

    def test_link_target_failure_includes_library_target_and_command(self) -> None:
        """Report library target and command when the link target fails."""

        root = _case_directory("link_target_failure")
        target = build.NativeNinjaTarget("link", "cat_lowrank_native.pyd", None)

        class FailedProcess:
            """Fake failed subprocess for a link target."""

            returncode = 1

            def communicate(self, timeout: float | None = None) -> tuple[str, str]:
                """Return captured process output."""

                return "link stdout", "link stderr"

        with patch.object(build.subprocess, "Popen", lambda *_args, **_kwargs: FailedProcess()):
            with self.assertRaisesRegex(CATSetupError, "Library target: cat_lowrank_native.pyd.*ninja -v -j 1"):
                build._run_ninja_target(root, target, None)

    def test_compile_target_timeout_includes_source_path_and_target(self) -> None:
        """Report source path and target when a compile target times out."""

        root = _case_directory("compile_target_timeout")
        source = root / "src/cat/kernels/cpp/bindings.cpp"
        source.parent.mkdir(parents=True)
        source.write_text("source", encoding="utf-8")
        target = build.NativeNinjaTarget("compile", "bindings.o", source)

        class TimeoutProcess:
            """Fake timed-out subprocess for a compile target."""

            returncode = None
            calls = 0

            def communicate(self, timeout: float | None = None) -> tuple[str, str]:
                """Raise timeout once and then return captured output."""

                self.calls += 1
                if self.calls == 1:
                    raise subprocess.TimeoutExpired(["ninja"], timeout)
                return "timeout stdout", "timeout stderr"

            def kill(self) -> None:
                """Record process termination."""

                self.returncode = -9

        with patch.object(build.subprocess, "Popen", lambda *_args, **_kwargs: TimeoutProcess()):
            with self.assertRaisesRegex(CATSetupError, "timed out.*bindings.o.*bindings.cpp"):
                build._run_ninja_target(root, target, 0.01)

    def test_target_timeout_terminates_the_process_tree(self) -> None:
        """Terminate the Ninja process tree before collecting timed-out output."""

        root = _case_directory("target_timeout_process_tree")
        target = build.NativeNinjaTarget("link", "cat_lowrank_native.pyd", None)
        calls: list[list[str]] = []

        class TimeoutProcess:
            """Fake timed-out subprocess with a process identifier."""

            pid = 1234
            returncode = None

            def communicate(self, timeout: float | None = None) -> tuple[str, str]:
                """Raise timeout before returning output after termination."""

                if not calls:
                    raise subprocess.TimeoutExpired(["ninja"], timeout)
                return "timeout stdout", "timeout stderr"

            def kill(self) -> None:
                """Record fallback process termination."""

                calls.append(["kill"])
                self.returncode = -9

        def record_kill(command: list[str], **kwargs: object) -> SimpleNamespace:
            """Record the platform tree-kill command."""

            calls.append(command)
            return SimpleNamespace(returncode=0)

        with patch.object(build.subprocess, "Popen", lambda *_args, **_kwargs: TimeoutProcess()):
            with patch.object(build.os, "name", "nt"):
                with patch.object(build.subprocess, "run", record_kill):
                    with self.assertRaisesRegex(CATSetupError, "timed out.*cat_lowrank_native.pyd"):
                        build._run_ninja_target(root, target, 0.01)

        self.assertTrue(any("1234" in value for command in calls for value in command))

    def test_proof_deadline_is_optional_by_default(self) -> None:
        """Leave ordinary native builds unlimited unless the proof deadline is explicit."""

        with patch.dict(build.os.environ, {}, clear=True):
            self.assertIsNone(build._cat_native_build_deadline_seconds())

    def test_loader_rejects_missing_binary(self) -> None:
        """Reject missing native binary paths."""

        root = _case_directory("loader_missing_binary")
        with self.assertRaisesRegex(CATSetupError, "does not exist"):
            loader.load_extension(root / "missing.so")

    def test_loader_wraps_dynamic_loader_failure(self) -> None:
        """Wrap dynamic loader errors without hiding the failed operation."""

        root = _case_directory("loader_wraps_failure")
        binary = root / "cat_native.so"
        binary.write_bytes(b"native")
        _write_identity_manifest(root, _valid_identity_manifest())
        with patch.object(
            loader.torch.ops,
            "load_library",
            lambda _path: (_ for _ in ()).throw(OSError("bad binary")),
        ):
            with self.assertRaisesRegex(CATSetupError, "Failed to load CAT native extension"):
                loader.load_extension(binary)

    def test_extension_identity_hashes_exact_binary(self) -> None:
        """Hash the loaded binary separately from the native build directory key."""

        root = _case_directory("extension_identity")
        binary = root / "cat_native.so"
        binary.write_bytes(b"native-binary")
        with self.assertRaisesRegex(CATSetupError, "Missing"):
            loader.inspect_extension_identity(binary)

    def test_extension_identity_reads_manifest_digests(self) -> None:
        """Use manifest source and toolchain digests for build-produced binaries."""

        root = _case_directory("extension_identity_manifest")
        binary = root / "cat_native.so"
        binary.write_bytes(b"native-binary")
        _write_identity_manifest(root, _valid_identity_manifest())

        identity = loader.inspect_extension_identity(binary)

        self.assertEqual(identity.source_digest, _VALID_DIGEST)
        self.assertEqual(identity.toolchain_digest, build._stable_digest({"toolchain": "stable"}))

    def test_extension_identity_rejects_manifest_missing_each_required_field(self) -> None:
        """Fail loudly when a present manifest omits any required proof field."""

        required_fields = (
            "format_version",
            "binary_path",
            "binary_sha256",
            "source_digest",
            "toolchain_digest",
            "build_identity_digest",
            "build_identity_payload",
            "toolchain_identity_payload",
        )
        for field in required_fields:
            root = _case_directory(f"extension_identity_missing_{field}")
            binary = root / "cat_native.so"
            binary.write_bytes(b"native-binary")
            manifest = _valid_identity_manifest()
            manifest["binary_path"] = str(binary.resolve())
            manifest["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
            del manifest[field]
            (root / "cat_lowrank_native.identity.json").write_text(json.dumps(manifest), encoding="utf-8")

            with self.subTest(field=field):
                with self.assertRaisesRegex(CATSetupError, "Malformed"):
                    loader.inspect_extension_identity(binary)

    def test_extension_identity_rejects_missing_build_identity_digest(self) -> None:
        """Fail loudly when a present manifest omits the build identity digest."""

        root = _case_directory("extension_identity_missing_build_digest")
        binary = root / "cat_native.so"
        binary.write_bytes(b"native-binary")
        manifest = _valid_identity_manifest()
        del manifest["build_identity_digest"]
        _write_identity_manifest(root, manifest)

        with self.assertRaisesRegex(CATSetupError, "Malformed"):
            loader.inspect_extension_identity(binary)

    def test_extension_identity_rejects_missing_build_identity_payload(self) -> None:
        """Fail loudly when a present manifest omits the build identity payload."""

        root = _case_directory("extension_identity_missing_build_payload")
        binary = root / "cat_native.so"
        binary.write_bytes(b"native-binary")
        manifest = _valid_identity_manifest()
        del manifest["build_identity_payload"]
        _write_identity_manifest(root, manifest)

        with self.assertRaisesRegex(CATSetupError, "Malformed"):
            loader.inspect_extension_identity(binary)

    def test_extension_identity_rejects_missing_toolchain_identity_payload(self) -> None:
        """Fail loudly when a present manifest omits the toolchain identity payload."""

        root = _case_directory("extension_identity_missing_toolchain_payload")
        binary = root / "cat_native.so"
        binary.write_bytes(b"native-binary")
        manifest = _valid_identity_manifest()
        del manifest["toolchain_identity_payload"]
        _write_identity_manifest(root, manifest)

        with self.assertRaisesRegex(CATSetupError, "Malformed"):
            loader.inspect_extension_identity(binary)

    def test_extension_identity_rejects_wrong_build_identity_payload_type(self) -> None:
        """Fail loudly when the build identity payload is not a JSON object."""

        root = _case_directory("extension_identity_bad_build_payload")
        binary = root / "cat_native.so"
        binary.write_bytes(b"native-binary")
        manifest = _valid_identity_manifest()
        manifest["build_identity_payload"] = []
        _write_identity_manifest(root, manifest)

        with self.assertRaisesRegex(CATSetupError, "Malformed"):
            loader.inspect_extension_identity(binary)

    def test_extension_identity_rejects_wrong_toolchain_identity_payload_type(self) -> None:
        """Fail loudly when the toolchain identity payload is not a JSON object."""

        root = _case_directory("extension_identity_bad_toolchain_payload")
        binary = root / "cat_native.so"
        binary.write_bytes(b"native-binary")
        manifest = _valid_identity_manifest()
        manifest["toolchain_identity_payload"] = []
        _write_identity_manifest(root, manifest)

        with self.assertRaisesRegex(CATSetupError, "Malformed"):
            loader.inspect_extension_identity(binary)

    def test_extension_identity_rejects_wrong_digest_type(self) -> None:
        """Fail loudly when a required digest is not a string."""

        for field in ("source_digest", "toolchain_digest", "build_identity_digest"):
            root = _case_directory(f"extension_identity_bad_{field}")
            binary = root / "cat_native.so"
            binary.write_bytes(b"native-binary")
            manifest = _valid_identity_manifest()
            manifest[field] = []
            _write_identity_manifest(root, manifest)

            with self.subTest(field=field):
                with self.assertRaisesRegex(CATSetupError, "Malformed"):
                    loader.inspect_extension_identity(binary)

    def test_extension_identity_rejects_non_sha256_digest(self) -> None:
        """Reject digest claims that are not lower-case SHA-256 values."""

        for field, value in (("source_digest", "A" * 64), ("toolchain_digest", "z" * 64)):
            root = _case_directory(f"extension_identity_non_sha256_{field}")
            binary = root / "cat_native.so"
            binary.write_bytes(b"native-binary")
            manifest = _valid_identity_manifest()
            manifest[field] = value
            _write_identity_manifest(root, manifest)

            with self.subTest(field=field):
                with self.assertRaisesRegex(CATSetupError, "Malformed"):
                    loader.inspect_extension_identity(binary)

    def test_extension_identity_rejects_malformed_manifest(self) -> None:
        """Fail loudly when a present manifest is malformed."""

        root = _case_directory("extension_identity_bad_manifest")
        binary = root / "cat_native.so"
        binary.write_bytes(b"native-binary")
        (root / "cat_lowrank_native.identity.json").write_text("[]", encoding="utf-8")

        with self.assertRaisesRegex(CATSetupError, "Malformed"):
            loader.inspect_extension_identity(binary)


if __name__ == "__main__":
    unittest.main()
