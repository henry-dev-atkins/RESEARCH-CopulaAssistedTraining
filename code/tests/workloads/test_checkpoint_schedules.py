"""Static checkpoint schedule ownership tests for P044 paper workloads."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


SCHEDULED_WORKLOADS = (
    (
        "MNIST linear",
        "src/experiments/workloads/mnist.py",
        "_with_mnist_checkpoints",
        "_mnist_checkpoint_evaluator",
    ),
    (
        "MNIST MLP",
        "src/experiments/workloads/mnist.py",
        "_with_mnist_checkpoints",
        "_mnist_checkpoint_evaluator",
    ),
    (
        "MNIST ConvNet",
        "src/experiments/workloads/mnist.py",
        "_with_mnist_checkpoints",
        "_mnist_checkpoint_evaluator",
    ),
    (
        "Fashion-MNIST linear",
        "src/experiments/workloads/fashion_mnist.py",
        "_with_fashion_mnist_checkpoints",
        "_fashion_mnist_checkpoint_evaluator",
    ),
    (
        "Fashion-MNIST MLP",
        "src/experiments/workloads/fashion_mnist.py",
        "_with_fashion_mnist_checkpoints",
        "_fashion_mnist_checkpoint_evaluator",
    ),
    (
        "Fashion-MNIST ConvNet",
        "src/experiments/workloads/fashion_mnist.py",
        "_with_fashion_mnist_checkpoints",
        "_fashion_mnist_checkpoint_evaluator",
    ),
    (
        "WikiText-2 Transformer",
        "src/experiments/workloads/wikitext2.py",
        "_build_workload",
        "_wikitext_checkpoint_evaluator",
    ),
    (
        "WikiText-2 MoE",
        "src/experiments/workloads/wikitext2.py",
        "_build_workload",
        "_wikitext_checkpoint_evaluator",
    ),
    (
        "BERT GLUE full",
        "src/experiments/workloads/glue.py",
        "_build_workload",
        "_glue_checkpoint_evaluator",
    ),
    (
        "BERT GLUE Houlsby PEFT",
        "src/experiments/workloads/glue.py",
        "_build_workload",
        "_glue_checkpoint_evaluator",
    ),
    (
        "MovieLens",
        "src/experiments/workloads/movielens.py",
        "build_movielens_workload",
        "evaluate_after_training_range",
    ),
    (
        "Federated",
        "src/experiments/workloads/federated.py",
        "build_federated_workload",
        "evaluate_after_training_range",
    ),
)


def _module_tree(relative_path: str) -> ast.Module:
    """Return the parsed syntax tree for one repository module."""

    return ast.parse((REPOSITORY_ROOT / relative_path).read_text(encoding="utf-8"))


def _function_node(tree: ast.Module, name: str) -> ast.FunctionDef:
    """Return the first function node with the requested name."""

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")


def _nested_function_node(node: ast.AST, name: str) -> ast.FunctionDef:
    """Return the first nested function node with the requested name."""

    for child in ast.walk(node):
        if isinstance(child, ast.FunctionDef) and child.name == name:
            return child
    raise AssertionError(f"missing nested function {name}")


def _source_segment(relative_path: str, node: ast.AST) -> str:
    """Return exact source text for one parsed node."""

    source = (REPOSITORY_ROOT / relative_path).read_text(encoding="utf-8")
    segment = ast.get_source_segment(source, node)
    assert segment is not None
    return segment


def _string_constants(node: ast.AST) -> set[str]:
    """Return string literals below a parsed node."""

    return {
        child.value
        for child in ast.walk(node)
        if isinstance(child, ast.Constant) and isinstance(child.value, str)
    }


@pytest.mark.parametrize(
    ("family", "relative_path", "schedule_owner", "_metric_owner"),
    SCHEDULED_WORKLOADS,
)
def test_p044_scheduled_workloads_declare_snapshot_writers(
    family: str,
    relative_path: str,
    schedule_owner: str,
    _metric_owner: str,
) -> None:
    """Every P044 scheduled family must expose a snapshot writer beside its schedule."""

    tree = _module_tree(relative_path)
    owner = _function_node(tree, schedule_owner)
    source = _source_segment(relative_path, owner)

    assert "snapshot_after_steps" in source, family
    assert "snapshot_writer" in source, family
    assert source.index("snapshot_after_steps") < source.index("snapshot_writer")


@pytest.mark.parametrize(
    ("family", "relative_path", "_schedule_owner", "metric_owner"),
    SCHEDULED_WORKLOADS,
)
def test_p044_scheduled_workloads_return_post_range_checkpoint_metric_rows(
    family: str,
    relative_path: str,
    _schedule_owner: str,
    metric_owner: str,
) -> None:
    """Every P044 scheduled family must build post-range checkpoint metric rows."""

    tree = _module_tree(relative_path)
    schedule_node = _function_node(tree, _schedule_owner)
    owner = (
        _nested_function_node(schedule_node, metric_owner)
        if metric_owner == "evaluate_after_training_range"
        else _function_node(tree, metric_owner)
    )
    source = _source_segment(relative_path, owner)

    assert "_checkpoint_metric_rows" in _string_constants(owner), family
    assert "checkpoint_metric_rows_from_snapshot_evidence" in source, family
    assert "snapshot_completion" in source or "completion_rows" in source, family
    assert "snapshot_index" in source, family
