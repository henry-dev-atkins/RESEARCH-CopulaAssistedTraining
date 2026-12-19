"""Prepare the repository environment, native extension, data and CUDA smoke test."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPO_ROOT / "src"
DEFAULT_SYNC_ARGS: tuple[str, ...] = ("uv", "sync", "--frozen")
PREPARATION_REPORT = REPO_ROOT / "outputs" / "preparation.json"
PREPARATION_SYNC_TIMEOUT_SECONDS = 300
DEFAULT_NATIVE_CACHE = REPO_ROOT / "temp" / "torch_extensions" / "prep_env"
NATIVE_IDENTITY_MANIFEST = "cat_lowrank_native.identity.json"

def build_parser() -> argparse.ArgumentParser:
    """Build the clone-to-ready command parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the frozen environment only.")
    parser.add_argument("--_continue", action="store_true", help=argparse.SUPPRESS)
    return parser


def _report(payload: dict[str, Any]) -> None:
    """Write the one factual preparation report."""

    PREPARATION_REPORT.parent.mkdir(parents=True, exist_ok=True)
    PREPARATION_REPORT.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _runtime_facts() -> dict[str, Any]:
    """Return interpreter, platform and CUDA facts."""

    facts: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import torch

        facts.update({"torch": torch.__version__, "torch_cuda": torch.version.cuda, "cuda_available": bool(torch.cuda.is_available())})
    except Exception as exc:
        facts["torch_error"] = f"{type(exc).__name__}: {exc}"
    return facts


def _native_identity_manifests(cache_root: Path) -> tuple[Path, ...]:
    """Return native identity manifests beneath the selected cache root."""

    return tuple(sorted(cache_root.rglob(NATIVE_IDENTITY_MANIFEST)))


def prepare_environment(*, check: bool = False) -> int:
    """Run sync, build, load, schema, data and CUDA smoke checks in order."""

    if str(SOURCE_ROOT) not in sys.path:
        sys.path.insert(0, str(SOURCE_ROOT))
    from cat.kernels.build import require_release_scientific_profile
    require_release_scientific_profile()
    env = os.environ.copy()
    env.setdefault("UV_CACHE_DIR", str(REPO_ROOT / "temp" / ".uv-cache"))
    env.setdefault("TORCH_EXTENSIONS_DIR", str(DEFAULT_NATIVE_CACHE))
    env["PYTHONPATH"] = str(REPO_ROOT / "src") if not env.get("PYTHONPATH") else str(REPO_ROOT / "src") + os.pathsep + env["PYTHONPATH"]
    Path(env["UV_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(env["TORCH_EXTENSIONS_DIR"]).mkdir(parents=True, exist_ok=True)
    steps: list[dict[str, Any]] = []
    report: dict[str, Any] = {"format_version": "cat_preparation_v1", "command": "python scripts/prep_env.py", "steps": steps, "versions": {}, "failures": []}
    sync = [*DEFAULT_SYNC_ARGS, "--check"] if check else list(DEFAULT_SYNC_ARGS)
    try:
        completed = subprocess.run(
            sync,
            cwd=REPO_ROOT,
            env=env,
            check=False,
            timeout=PREPARATION_SYNC_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        report["failures"].append(
            {
                "step": "sync",
                "error": f"dependency sync exceeded {PREPARATION_SYNC_TIMEOUT_SECONDS} seconds",
            }
        )
        _report(report)
        print(f"environment preparation failed: {exc}", file=sys.stderr)
        return 1
    except FileNotFoundError:
        report["failures"].append(
            {
                "step": "sync",
                "error": f"required bootstrap command is unavailable: {sync[0]}",
            }
        )
        _report(report)
        print(f"environment preparation failed: required bootstrap command is unavailable: {sync[0]}", file=sys.stderr)
        return 1
    steps.append({"argv": sync, "exit_code": int(completed.returncode)})
    if completed.returncode != 0 or check:
        if completed.returncode != 0:
            report["failures"].append({"step": "sync", "exit_code": int(completed.returncode)})
        _report(report)
        return int(completed.returncode)
    report["versions"] = _runtime_facts()
    try:
        from cat.kernels import build, loader, registration
        if __package__:
            from . import prep_data
        else:
            import prep_data

        cache_root = Path(env["TORCH_EXTENSIONS_DIR"]).resolve()
        binary = build.build_extension(REPO_ROOT, cache_root, build._default_build_options())
        steps.append({"call": "cat.kernels.build.build_extension", "result": str(binary)})
        identity_count = len(_native_identity_manifests(cache_root))
        if identity_count != 1:
            raise RuntimeError(
                "CAT native preparation did not leave exactly one identity manifest. "
                f"Expected one identity under {cache_root}, found {identity_count}."
            )
        loader.load_extension(binary)
        steps.append({"call": "cat.kernels.loader.load_extension", "result": str(binary)})
        data_argv = ["all", "--root", "data", "--jobs", "1", "--max-minutes", "10"]
        data_result = prep_data.main(data_argv)
        steps.append({"call": "scripts.prep_data.main", "argv": data_argv, "result": int(data_result)})
        if data_result != 0:
            raise RuntimeError(f"data preparation returned {data_result}")
        registration.probe_cuda("cuda")
        steps.append({"call": "cat.kernels.registration.probe_cuda", "result": "passed"})
        report["build"] = {"binary": str(binary), "identity": str(loader.inspect_extension_identity(binary))}
        report["data"] = {"ready": True}
        report["smoke"] = {"passed": True}
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        report["failures"].append({"step": "preparation", "error": error})
        report["data"] = {"ready": False}
        report["smoke"] = {"passed": False}
        _report(report)
        print(f"environment preparation failed: {error}", file=sys.stderr)
        return 1
    _report(report)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the sole clone-to-ready entry point."""

    args = build_parser().parse_args(argv)
    if args._continue:
        if os.environ.get("CAT_PREP_BOOTSTRAPPED") != "1":
            print("environment preparation failed: private continuation requires bootstrap marker", file=sys.stderr)
            return 2
        return prepare_environment(check=args.check)
    uv = shutil.which("uv")
    if uv is None:
        print("environment preparation failed: required bootstrap command is unavailable: uv", file=sys.stderr)
        return 1
    env = os.environ.copy()
    env["CAT_PREP_BOOTSTRAPPED"] = "1"
    env["PYTHONPATH"] = str(SOURCE_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("UV_CACHE_DIR", str(REPO_ROOT / "temp" / ".uv-cache"))
    env.setdefault("TORCH_EXTENSIONS_DIR", str(DEFAULT_NATIVE_CACHE))
    sync = [uv, "sync", "--frozen"] + (["--check"] if args.check else [])
    completed = subprocess.run(sync, cwd=REPO_ROOT, env=env, check=False)
    if completed.returncode:
        return int(completed.returncode)
    configured_environment = os.environ.get("UV_PROJECT_ENVIRONMENT")
    environment_root = Path(configured_environment) if configured_environment else REPO_ROOT / ".venv"
    if not environment_root.is_absolute():
        environment_root = REPO_ROOT / environment_root
    interpreter = environment_root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not interpreter.is_file():
        print(f"environment preparation failed: synced interpreter is unavailable: {interpreter}", file=sys.stderr)
        return 1
    child = [str(interpreter), str(Path(__file__).resolve()), "--_continue"]
    if args.check:
        child.append("--check")
    return int(subprocess.run(child, cwd=REPO_ROOT, env=env, check=False).returncode)


if __name__ == "__main__":
    raise SystemExit(main())
