"""Workload-family decomposition tests."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys


def test_workloads_are_split_by_family() -> None:
    modules = (
        "experiments.workloads.mnist",
        "experiments.workloads.fashion_mnist",
        "experiments.workloads.cifar10",
        "experiments.workloads.wikitext2",
        "experiments.workloads.movielens",
        "experiments.workloads.quantum",
        "experiments.workloads.federated",
        "experiments.workloads.glue",
        "experiments.workloads.synthetic",
    )
    for module in modules:
        assert importlib.import_module(module) is not None


def test_workloads_propagate_missing_torch() -> None:
    """A missing required framework must fail at the workload import boundary."""

    code = """
import builtins

real_import = builtins.__import__

def blocked_import(name, *args, **kwargs):
    if name == 'torch' or name.startswith('torch.'):
        raise ModuleNotFoundError("No module named 'torch'")
    return real_import(name, *args, **kwargs)

builtins.__import__ = blocked_import
import experiments.workloads
"""
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "No module named 'torch'" in result.stderr
