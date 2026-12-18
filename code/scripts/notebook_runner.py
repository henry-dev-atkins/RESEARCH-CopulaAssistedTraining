"""Execute one explicitly named notebook in a fresh kernel."""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any


NOTEBOOK_ROOT = Path("notebooks")
OUTPUT_ROOT = Path("outputs/notebooks")
DEFAULT_EXECUTE_TIMEOUT_SECONDS = 300
WORKER_CLEANUP_RESERVE_SECONDS = 30
WORKER_TIMEOUT_ENVIRONMENT = "CAT_NOTEBOOK_WORKER_TIMEOUT_SECONDS"
SRC_ROOT = Path("src")


def _default_environment(
    result_root: Path,
    *,
    execute_timeout: int,
    batch_index: int | None = None,
    batch_count: int | None = None,
) -> dict[str, str]:
    """Build the notebook execution environment from the current process."""

    environment = os.environ.copy()
    environment["CAT_NOTEBOOK_OUTPUT_ROOT"] = str(result_root)
    if batch_index is not None:
        environment["CAT_NOTEBOOK_BATCH_INDEX"] = str(batch_index)
    if batch_count is not None:
        environment["CAT_NOTEBOOK_BATCH_COUNT"] = str(batch_count)
    worker_timeout = execute_timeout - WORKER_CLEANUP_RESERVE_SECONDS
    if worker_timeout <= 0:
        raise ValueError(
            "execute_timeout must leave room for worker cleanup; "
            f"use a value greater than {WORKER_CLEANUP_RESERVE_SECONDS} seconds"
        )
    environment[WORKER_TIMEOUT_ENVIRONMENT] = str(worker_timeout)
    existing_pythonpath = environment.get("PYTHONPATH")
    src = str(SRC_ROOT.resolve())
    environment["PYTHONPATH"] = (
        src if not existing_pythonpath else os.pathsep.join((src, existing_pythonpath))
    )
    environment.setdefault("UV_CACHE_DIR", "temp/.uv-cache")
    environment.setdefault("PYTHONPYCACHEPREFIX", "temp/pycache/notebook_runner")
    environment.setdefault("TORCH_EXTENSIONS_DIR", "temp/torch_extensions/prep_env")
    environment.setdefault("RUFF_CACHE_DIR", "temp/.ruff_cache")
    environment.setdefault("IPYTHONDIR", "temp/ipython")
    environment.setdefault("JUPYTER_CONFIG_DIR", "temp/jupyter/config")
    environment.setdefault("JUPYTER_DATA_DIR", "temp/jupyter/data")
    environment.setdefault("JUPYTER_RUNTIME_DIR", "temp/jupyter/runtime")
    environment.setdefault("JUPYTER_ALLOW_INSECURE_WRITES", "1")
    return environment


@contextmanager
def _temporary_environment(environment: dict[str, str]) -> Iterator[None]:
    """Temporarily replace the process environment for one notebook kernel.

    Inputs are a string environment mapping. The context yields no value and
    restores the previous process environment after the notebook completes.
    The operation isolates notebook paths and cache locations. The use case is
    one explicit fresh-process notebook execution.
    """

    previous = os.environ.copy()
    try:
        os.environ.clear()
        os.environ.update(environment)
        yield
    finally:
        os.environ.clear()
        os.environ.update(previous)


def _execute_preprocessor_class() -> type[Any]:
    """Return nbconvert's notebook execution preprocessor class.

    The output is the installed ``ExecutePreprocessor`` class. Importing it
    inside the function keeps the command parser usable without nbconvert.
    The use case is executing one named notebook after dependency validation.
    """

    from nbconvert.preprocessors import ExecutePreprocessor

    return ExecutePreprocessor


def _nbformat_module() -> Any:
    """Return the installed nbformat module or raise a named setup error.

    The output is the imported nbformat module. The operation defers the
    optional import until execution. The use case is reading and writing the
    explicit notebook artefact.
    """

    try:
        import nbformat
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "notebook execution requires nbformat; install the project dependencies first"
        ) from error
    return nbformat


def _execute_notebook_file(
    notebook: Path,
    executed: Path,
    *,
    execute_timeout: int,
    environment: dict[str, str],
) -> None:
    """Execute one notebook and write its executed document.

    Inputs are the source notebook, output path, timeout and process
    environment. The operation reads version-four notebook content, executes
    it in the repository working directory and writes the result. The use case
    is one explicit notebook trajectory without config discovery.
    """

    with _temporary_environment(environment):
        nbformat = _nbformat_module()
        document = nbformat.read(notebook, as_version=4)
        preprocessor = _execute_preprocessor_class()(timeout=execute_timeout)
        preprocessor.preprocess(document, {"metadata": {"path": str(Path.cwd())}})
        nbformat.write(document, executed)


def notebook_slug(notebook: Path) -> Path:
    """Return the repository-relative notebook path without its suffix."""
    resolved = notebook.resolve()
    root = NOTEBOOK_ROOT.resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError as error:
        raise ValueError(f"notebook must be beneath {NOTEBOOK_ROOT}") from error
    if relative.suffix != ".ipynb":
        raise ValueError("notebook must have the .ipynb suffix")
    return relative.with_suffix("")


def _validate_output_root(output_root: Path, notebook: Path, slug: Path) -> Path:
    """Validate the final output root belongs to the requested notebook."""

    from experiments.outputs import validate_notebook_output_root

    repository_root = NOTEBOOK_ROOT.resolve().parent
    default_root = (repository_root / "outputs" / "notebooks").resolve()
    requested_root = output_root.resolve()
    result_root = (
        requested_root / slug
        if requested_root == default_root
        else requested_root
    )
    validated = validate_notebook_output_root(
        result_root,
        repo_root=repository_root,
    )
    expected = Path("outputs") / "notebooks" / slug
    if validated != expected:
        raise ValueError(
            f"output root must be owned by the requested notebook: {notebook}"
        )
    return result_root


def execute_notebook(
    notebook: Path,
    *,
    output_root: Path | None = None,
    execute_timeout: int = DEFAULT_EXECUTE_TIMEOUT_SECONDS,
    allow_existing_output: bool = False,
    batch_index: int | None = None,
    batch_count: int | None = None,
) -> Path:
    """Execute the named notebook without discovering configs or other notebooks."""

    from cat.kernels.build import require_release_scientific_profile

    require_release_scientific_profile()
    if execute_timeout <= 0:
        raise ValueError("execute_timeout must be positive")
    if (batch_index is None) != (batch_count is None):
        raise ValueError("batch_index and batch_count must be supplied together")
    if batch_count is not None and (batch_count <= 0 or batch_index < 0 or batch_index >= batch_count):
        raise ValueError("batch_index must be within the positive batch_count")
    if not notebook.is_file():
        raise FileNotFoundError(notebook)
    slug = notebook_slug(notebook)
    result_root = _validate_output_root(output_root or OUTPUT_ROOT, notebook, slug)
    report_root = result_root / "notebook_execution"
    report_root.mkdir(parents=True, exist_ok=True)
    executed = report_root / f"{notebook.stem}.executed.ipynb"
    if executed.exists() and not allow_existing_output:
        raise FileExistsError(
            f"executed notebook already exists: {executed}; pass --allow-existing-output to overwrite"
        )
    _execute_notebook_file(
        notebook,
        executed,
        execute_timeout=execute_timeout,
        environment=_default_environment(
            result_root,
            execute_timeout=execute_timeout,
            batch_index=batch_index,
            batch_count=batch_count,
        ),
    )
    return executed


def build_parser() -> argparse.ArgumentParser:
    """Build the explicit-notebook command parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--execute-timeout", type=int, default=DEFAULT_EXECUTE_TIMEOUT_SECONDS)
    parser.add_argument("--allow-existing-output", action="store_true")
    parser.add_argument("--batch-index", type=int)
    parser.add_argument("--batch-count", type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute exactly one requested notebook."""
    args = build_parser().parse_args(argv)
    print(
        execute_notebook(
            args.notebook,
            output_root=args.output_root,
            execute_timeout=args.execute_timeout,
            allow_existing_output=args.allow_existing_output,
            batch_index=args.batch_index,
            batch_count=args.batch_count,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
