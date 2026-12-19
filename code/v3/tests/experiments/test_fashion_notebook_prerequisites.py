"""Check preparation instructions in the Fashion use-case notebooks."""

import json
from pathlib import Path

import pytest


@pytest.mark.parametrize("family", ["fashion_linear", "fashion_mlp", "fashion_convnet"])
def test_fashion_notebook_states_preparation_before_execution(family: str) -> None:
    """Each notebook states the repository-root preparation command before its run cell."""
    path = Path("notebooks/use_cases") / f"{family}.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    run_index = next(
        index for index, cell in enumerate(cells)
        if cell["cell_type"] == "code" and "run_experiment(" in "".join(cell["source"])
    )
    instructions = "\n".join(
        "".join(cell["source"]) for cell in cells[:run_index]
        if cell["cell_type"] == "markdown"
    )
    assert "python scripts/prep_env.py" in instructions
    assert "repository root" in instructions
    assert "before" in instructions.lower()
