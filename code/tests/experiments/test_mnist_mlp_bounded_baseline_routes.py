"""Check the bounded MNIST MLP notebook routes without executing cells."""

import ast
import copy
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/use_cases/mnist_mlp.ipynb"
BOUNDED = [
    "configs/test-suite/mnist_mlp/baseline_cpp/experiment.toml",
    "configs/test-suite/mnist_mlp/baseline_torch/experiment.toml",
]
CONDITIONS = (
    "baseline_cpp", "baseline_torch", "cat_all_active_lre_random_gradient_cpp",
    "cat_ar0p1_lre_max_var_gradient_cpp", "cat_ar0p1_lre_min_var_gradient_cpp",
    "cat_ar0p1_lre_r16_random_gradient_cpp", "cat_ar0p1_lre_r32_random_gradient_cpp",
    "cat_ar0p1_lre_r4_random_gradient_cpp", "cat_ar0p1_lre_r8_random_gradient_cpp",
    "cat_ar0p1_lre_random_gradient_cpp", "cat_ar0p1_lre_random_gradient_cpp_kernel",
    "cat_ar0p1_lre_random_gradient_tensor", "cat_ar0p1_lre_random_sparse_architectural_gradient_cpp",
    "cat_ar0p1_zero_random_gradient_cpp", "cat_ar0p25_lre_random_gradient_cpp",
    "cat_ar0p25_zero_random_gradient_cpp", "cat_ar0p5_lre_random_gradient_cpp",
    "cat_ar0p5_zero_random_gradient_cpp", "cat_ar0p9_lre_random_gradient_cpp",
    "cat_ar0p9_zero_random_gradient_cpp",
)
PAPER = [f"configs/paper-suite/mnist_mlp/{condition}/seed{seed}/experiment.toml"
         for condition in CONDITIONS for seed in range(3)]
BOUNDED_CELL = """from pathlib import Path
import json
from IPython.display import display
from experiments.outputs import _os_path, load_ordinary_status

bounded_results = {}
batch_index = int(os.environ.get('CAT_NOTEBOOK_BATCH_INDEX', '0'))
if batch_index == 0:
    for config_path in BOUNDED_TOMLS:
        bounded_results[config_path] = run_experiment(config_path, NOTEBOOK_OUTPUT_ROOT)
        result_dir = bounded_results[config_path]
        status = load_ordinary_status(result_dir)
        summary = json.loads(Path(_os_path(result_dir / 'summary.json')).read_text(encoding='utf-8'))
        if not isinstance(summary, dict) or not isinstance(summary.get('checks'), dict):
            raise ValueError('summary.json must contain an object-valued checks field')
        display({'config': config_path, 'result_dir': result_dir, 'status': status, 'summary': summary})
bounded_results
"""
PAPER_CELL = """import json
from IPython.display import display

batch_environment = __import__('os').environ
batch_index = int(batch_environment.get('CAT_NOTEBOOK_BATCH_INDEX', '0'))
batch_count = int(batch_environment.get('CAT_NOTEBOOK_BATCH_COUNT', '1'))
if batch_count <= 0 or batch_index < 0 or batch_index >= batch_count:
    raise ValueError('invalid CAT notebook batch selection')
TOMLS[:] = TOMLS[batch_index::batch_count]
results = {}
for config_path in TOMLS:
    results[config_path] = run_experiment(
        config_path,
        NOTEBOOK_OUTPUT_ROOT,
    )
    from experiments.outputs import _os_path, load_ordinary_status
    import json
    from IPython.display import display
    result_dir = results[config_path]
    status = load_ordinary_status(result_dir)
    summary = json.loads(Path(_os_path(result_dir / 'summary.json')).read_text(encoding='utf-8'))
    if not isinstance(summary, dict) or not isinstance(summary.get('checks'), dict):
        raise ValueError('summary.json must contain an object-valued checks field')
    display({'config': config_path, 'result_dir': result_dir, 'status': status, 'summary': summary})
results
"""
SETUP_PREFIX = """from pathlib import Path
import os
from experiments.runner import run_experiment
NOTEBOOK_OUTPUT_ROOT = Path(os.environ.get(
    'CAT_NOTEBOOK_OUTPUT_ROOT',
    'outputs/notebooks/use_cases/mnist_mlp',
))
PRIMARY_QUALITY_METRIC = 'validation_accuracy'
"""


def _assignment(tree: ast.Module, name: str) -> object:
    """Extract one literal list from a setup cell."""
    nodes = [node for node in tree.body if isinstance(node, ast.Assign)
             and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
             and node.targets[0].id == name]
    assert len(nodes) == 1, name
    return ast.literal_eval(nodes[0].value)


def _check(document: dict) -> None:
    """Check the literal route and its independent status display."""
    cells = document["cells"]
    setup = [i for i, cell in enumerate(cells) if cell["cell_type"] == "code"
             and "TOMLS = [" in "".join(cell["source"])]
    assert len(setup) == 1
    tree = ast.parse("".join(cells[setup[0]]["source"]))
    expected_setup = ast.parse(SETUP_PREFIX)
    assert [ast.dump(node) for node in tree.body[:len(expected_setup.body)]] == [
        ast.dump(node) for node in expected_setup.body
    ]
    assert _assignment(tree, "TOMLS") == PAPER
    assert _assignment(tree, "BOUNDED_TOMLS") == BOUNDED
    assert "60 paper" in "".join(cells[0]["source"])
    assert "two bounded" in "".join(cells[0]["source"])
    bounded = [i for i, cell in enumerate(cells) if cell["cell_type"] == "code"
               and "for config_path in BOUNDED_TOMLS" in "".join(cell["source"])]
    paper = [i for i, cell in enumerate(cells) if cell["cell_type"] == "code"
             and "for config_path in TOMLS" in "".join(cell["source"])]
    assert len(bounded) == len(paper) == 1
    assert setup[0] < bounded[0] < paper[0]
    assert "bounded" in "".join(cells[bounded[0] - 1]["source"]).lower()
    actual = ast.dump(ast.parse("".join(cells[bounded[0]]["source"])), include_attributes=False)
    assert actual == ast.dump(ast.parse(BOUNDED_CELL), include_attributes=False)
    assert ast.dump(ast.parse("".join(cells[paper[0]]["source"]))) == ast.dump(ast.parse(PAPER_CELL))


def _example() -> dict:
    """Build an independent valid example for mutation controls."""
    setup = SETUP_PREFIX + f"TOMLS = {PAPER!r}\nBOUNDED_TOMLS = {BOUNDED!r}\n"
    return {"cells": [
        {"cell_type": "markdown", "source": ["60 paper and two bounded configs"]},
        {"cell_type": "code", "source": [setup]},
        {"cell_type": "markdown", "source": ["Bounded baselines"]},
        {"cell_type": "code", "source": [BOUNDED_CELL]},
        {"cell_type": "code", "source": [PAPER_CELL]},
    ]}


def test_live_mnist_mlp_bounded_routes() -> None:
    """The real notebook exposes both bounded baselines in order."""
    _check(json.loads(NOTEBOOK.read_text(encoding="utf-8")))


@pytest.mark.parametrize("mutation", ["cpp", "torch", "path_import", "json_import", "display_import",
                                    "status_import", "os_path_import", "root", "setup_root", "order",
                                    "paper_dependency", "display", "swallow", "paper_order", "paper_loop"])
def test_route_controls_reject_mutation(mutation: str) -> None:
    """Each independent mutation breaks a required route contract."""
    document = _example()
    _check(document)
    damaged = copy.deepcopy(document)
    if mutation in {"cpp", "torch"}:
        path = BOUNDED[0 if mutation == "cpp" else 1]
        assert path in damaged["cells"][1]["source"][0]
        damaged["cells"][1]["source"][0] = damaged["cells"][1]["source"][0].replace(path, "missing.toml")
    elif mutation == "order":
        damaged["cells"][3], damaged["cells"][4] = damaged["cells"][4], damaged["cells"][3]
    elif mutation == "paper_order":
        text = damaged["cells"][1]["source"][0]
        assert repr(PAPER) in text
        damaged["cells"][1]["source"][0] = text.replace(repr(PAPER), repr(list(reversed(PAPER))))
    elif mutation == "setup_root":
        text = damaged["cells"][1]["source"][0]
        assert "CAT_NOTEBOOK_OUTPUT_ROOT" in text
        damaged["cells"][1]["source"][0] = text.replace("CAT_NOTEBOOK_OUTPUT_ROOT", "OTHER_ROOT")
    elif mutation == "paper_loop":
        text = damaged["cells"][4]["source"][0]
        assert "NOTEBOOK_OUTPUT_ROOT" in text
        damaged["cells"][4]["source"][0] = text.replace("NOTEBOOK_OUTPUT_ROOT", "OTHER_ROOT")
    else:
        changes = {
            "path_import": ("from pathlib import Path\n", ""),
            "json_import": ("import json\n", ""),
            "display_import": ("from IPython.display import display\n", ""),
            "status_import": ("from experiments.outputs import _os_path, load_ordinary_status\n", "from experiments.outputs import _os_path\n"),
            "os_path_import": ("from experiments.outputs import _os_path, load_ordinary_status\n", "from experiments.outputs import load_ordinary_status\n"),
            "root": ("run_experiment(config_path, NOTEBOOK_OUTPUT_ROOT)", "run_experiment(config_path, other_root)"),
            "paper_dependency": ("bounded_results = {}", "bounded_results = results"),
            "display": ("    display({'config': config_path, 'result_dir': result_dir, 'status': status, 'summary': summary})\n", ""),
            "swallow": ("raise ValueError(", "print("),
        }
        old, new = changes[mutation]
        source = damaged["cells"][3]["source"][0]
        assert old in source
        damaged["cells"][3]["source"][0] = source.replace(old, new)
    with pytest.raises(AssertionError):
        _check(damaged)
