"""Enforce the repository's production Python source-style contracts."""

from __future__ import annotations

import ast
from pathlib import Path


SOURCE_ROOT = Path(__file__).parents[1] / "src"


def _source_files() -> tuple[Path, ...]:
    """Return production Python files without generated directories."""

    return tuple(
        path
        for path in sorted(SOURCE_ROOT.rglob("*.py"))
        if "__pycache__" not in path.parts
    )


def _missing_docstrings(path: Path) -> list[str]:
    """Return qualified production symbols without contract docstrings."""

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    missing: list[str] = []

    def visit(node: ast.AST, prefix: tuple[str, ...]) -> None:
        """Visit nested production symbols and retain their source names."""

        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            name = (*prefix, node.name)
            if ast.get_docstring(node) is None:
                missing.append(".".join(name))
            prefix = name
        for child in ast.iter_child_nodes(node):
            visit(child, prefix)

    visit(tree, ())
    return missing


def test_production_symbols_have_contract_docstrings() -> None:
    """Require every production class and function to document its contract."""

    missing = [
        f"{path.relative_to(SOURCE_ROOT.parent)}:{name}"
        for path in _source_files()
        for name in _missing_docstrings(path)
    ]
    assert missing == [], "production symbols lack docstrings:\n" + "\n".join(missing)
