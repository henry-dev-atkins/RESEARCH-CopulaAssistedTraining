"""Check the CIFAR bounded notebook route without executing notebook code."""

import ast
import copy
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/use_cases/cifar10_resnet18.ipynb"
BOUNDED = [
    "configs/test-suite/cifar10_resnet18/baseline_cpp/experiment.toml",
    "configs/test-suite/cifar10_resnet18/baseline_torch/experiment.toml",
    "configs/test-suite/cifar10_resnet18/cat_ar0p1_zero_random_gradient_cpp/experiment.toml",
]
CELL = """import json
from IPython.display import display
from experiments.outputs import _os_path, load_ordinary_status

bounded_results = {}
for config_path in BOUNDED_TOMLS if batch_index == 0 else ():
    bounded_results[config_path] = run_experiment(config_path, NOTEBOOK_OUTPUT_ROOT)
    result_dir = bounded_results[config_path]
    status = load_ordinary_status(result_dir)
    summary = json.loads(Path(_os_path(result_dir / 'summary.json')).read_text(encoding='utf-8'))
    if not isinstance(summary, dict) or not isinstance(summary.get('checks'), dict):
        raise ValueError('summary.json must contain an object-valued checks field')
    display({'config': config_path, 'result_dir': result_dir, 'status': status, 'summary': summary})
"""
COUNT = "This notebook lists 135 paper configs and three bounded configs."


def _assignment(tree: ast.Module, name: str) -> ast.AST:
    """Find one named assignment in a parsed cell."""
    nodes = [node.value for node in tree.body if isinstance(node, ast.Assign)
             and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
             and node.targets[0].id == name]
    literal_lists = [node for node in nodes if isinstance(node, ast.List)]
    if literal_lists:
        nodes = literal_lists
    assert len(nodes) == 1, name
    return nodes[0]


def _check(document: dict, paper_order: list[str]) -> None:
    """Check setup and bounded cells against the independent route contract."""
    cells = document["cells"]
    code = [(index, ast.parse("".join(cell["source"])))
            for index, cell in enumerate(cells) if cell["cell_type"] == "code"]
    setup = [(index, tree) for index, tree in code
             if any(isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TOMLS"
                    for t in n.targets) for n in tree.body)]
    assert len(setup) == 1
    setup_index, tree = setup[0]
    paper = ast.literal_eval(_assignment(tree, "TOMLS"))
    assert paper == paper_order and len(paper) == len(set(paper)) == 135
    bounded = ast.literal_eval(_assignment(tree, "BOUNDED_TOMLS"))
    assert bounded == BOUNDED and not set(bounded).intersection(paper)
    assert all((ROOT / path).is_file() for path in bounded)
    imports = {(node.module, alias.name) for node in tree.body if isinstance(node, ast.ImportFrom)
               for alias in node.names}
    assert ("pathlib", "Path") in imports and ("experiments.runner", "run_experiment") in imports
    _assignment(tree, "NOTEBOOK_OUTPUT_ROOT")
    loops = [(index, candidate) for index, candidate in code
                 if any(isinstance(n, ast.For) and any(
                        isinstance(iter_node, ast.Name) and iter_node.id == "BOUNDED_TOMLS"
                        for iter_node in ast.walk(n.iter)) for n in ast.walk(candidate))]
    assert len(loops) == 1
    bounded_index, bounded_tree = loops[0]
    paper_indices = [index for index, candidate in code
                     if any(isinstance(n, ast.For) and any(
                                isinstance(iter_node, ast.Name) and iter_node.id == "EXECUTION_TOMLS"
                            for iter_node in ast.walk(n.iter)) for n in ast.walk(candidate))]
    assert len(paper_indices) == 1 and setup_index < bounded_index < paper_indices[0]
    assert ast.dump(bounded_tree) == ast.dump(ast.parse(CELL))
    assert sum(COUNT in "".join(cell["source"]) for cell in cells
               if cell["cell_type"] == "markdown") == 1


def _paper(document: dict) -> list[str]:
    """Read the current paper list from the setup cell."""
    for cell in document["cells"]:
        if cell["cell_type"] == "code":
            tree = ast.parse("".join(cell["source"]))
            if any(isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TOMLS"
                   for t in n.targets) for n in tree.body):
                return ast.literal_eval(_assignment(tree, "TOMLS"))
    raise AssertionError("paper setup missing")


def _cell_index(document: dict, role: str) -> int:
    """Find the unique code cell containing the named assignment or loop."""
    matches = []
    for index, cell in enumerate(document["cells"]):
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        if role == "setup":
            found = any(isinstance(node, ast.Assign) and any(
                        isinstance(target, ast.Name) and target.id == "TOMLS"
                        for target in node.targets) for node in tree.body)
        else:
            found = any(isinstance(node, ast.For) and any(
                        isinstance(iter_node, ast.Name) and iter_node.id == "BOUNDED_TOMLS"
                        for iter_node in ast.walk(node.iter)) for node in ast.walk(tree))
        if found:
            matches.append(index)
    assert len(matches) == 1, role
    return matches[0]


def test_cifar_bounded_route_is_independent() -> None:
    """The real notebook declares two independently executable baseline routes."""
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    _check(document, _paper(document))


@pytest.mark.parametrize("mutation", [
    "missing_cpp", "missing_torch", "json", "display_import", "os_path",
    "status_import", "before_setup", "paper_dependency", "count", "root",
    "display", "swallow", "paper_order",
])
def test_cifar_bounded_route_rejects_mutations(mutation: str) -> None:
    """Each in-memory route defect fails the static contract."""
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    paper = _paper(document)
    _check(document, paper)
    changed = copy.deepcopy(document)
    setup_index = _cell_index(changed, "setup")
    bounded_index = _cell_index(changed, "bounded")
    setup = changed["cells"][setup_index]
    if mutation in {"missing_cpp", "missing_torch"}:
        path = BOUNDED[0 if mutation == "missing_cpp" else 1]
        tree = ast.parse("".join(setup["source"]))
        bounded = _assignment(tree, "BOUNDED_TOMLS")
        assert isinstance(bounded, ast.List)
        assert sum(isinstance(node, ast.Constant) and node.value == path for node in bounded.elts) == 1
        bounded.elts = [node for node in bounded.elts
                        if not (isinstance(node, ast.Constant) and node.value == path)]
        setup["source"] = [ast.unparse(tree)]
        assert path not in ast.literal_eval(_assignment(ast.parse(setup["source"][0]), "BOUNDED_TOMLS"))
    elif mutation == "before_setup":
        changed["cells"][setup_index], changed["cells"][bounded_index] = (
            changed["cells"][bounded_index], changed["cells"][setup_index])
        assert _cell_index(changed, "bounded") < _cell_index(changed, "setup")
    elif mutation == "count":
        matches = [cell for cell in changed["cells"] if cell["cell_type"] == "markdown"
                   and COUNT in "".join(cell["source"])]
        assert len(matches) == 1
        source = "".join(matches[0]["source"])
        matches[0]["source"] = [source.replace(COUNT, "This notebook lists 135 configs.")]
        assert COUNT not in matches[0]["source"][0]
    elif mutation == "paper_order":
        tree = ast.parse("".join(setup["source"]))
        paths = _assignment(tree, "TOMLS")
        assert isinstance(paths, ast.List) and len(paths.elts) >= 2
        paths.elts[0], paths.elts[1] = paths.elts[1], paths.elts[0]
        setup["source"] = [ast.unparse(tree)]
        assert _paper(changed) != paper
    else:
        source = "".join(changed["cells"][bounded_index]["source"])
        replacements = {
            "json": ("import json\n", ""),
            "display_import": ("from IPython.display import display\n", ""),
            "os_path": ("_os_path, ", ""),
            "status_import": (", load_ordinary_status", ""),
            "paper_dependency": ("bounded_results = {}", "bounded_results = paper_results"),
            "root": ("NOTEBOOK_OUTPUT_ROOT)", "OTHER_ROOT)"),
            "display": ("    display(", "    ignored("),
            "swallow": ("bounded_results = {}", "bounded_results = {}\ntry:\n    pass\nexcept Exception:\n    pass"),
        }
        old, new = replacements[mutation]
        assert old in source
        mutated = source.replace(old, new, 1)
        assert mutated != source
        changed["cells"][bounded_index]["source"] = [mutated]
    with pytest.raises(AssertionError):
        _check(changed, paper)
