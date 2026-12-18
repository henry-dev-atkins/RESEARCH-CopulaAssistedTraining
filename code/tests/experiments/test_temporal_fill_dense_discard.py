"""Check that dense linear acquisition discards its private gradient scratch."""

import ast
from pathlib import Path
from typing import Any

import pytest
import torch


def _dense_callback(monkeypatch: pytest.MonkeyPatch, *, fail_copy: bool) -> tuple[Any, Any, dict[str, Any]]:
    """Bind the actual acquisition callback body to CPU tensors and a compact-copy double."""
    source = Path("src/experiments/workloads/mnist.py")
    tree = ast.parse(source.read_text(encoding="utf-8"))
    callback = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "cat_exact"
        and any(isinstance(child, ast.Constant) and child.value == "dense_values"
                for child in ast.walk(node))
    )
    model = torch.nn.Linear(2, 1, bias=False)
    state = {
        "input_flat": torch.ones(1, 2),
        "linear_full_row_residual_workspace": torch.zeros(1),
        "dense_values": torch.empty(2),
        "coordinate_count": torch.tensor(2),
        "fatal_selector_status": torch.tensor(0),
        "dense_copy_failed_step": torch.tensor(-1),
    }

    def compact_copy(dense: torch.Tensor, indices: torch.Tensor, count: torch.Tensor,
                     total: torch.Tensor, out: torch.Tensor, *args: Any) -> None:
        """Copy selected CPU values or raise after observing the full gradient."""
        assert dense.tolist() == ([4.0, 5.0] if int(count) else [0.0, 0.0])
        if fail_copy:
            raise RuntimeError("compact copy failed")
        out[:int(count)] = dense[indices[:int(count)]]

    monkeypatch.setattr(torch.ops.CAT, "compact_indexed_values_copy_out", compact_copy, raising=False)
    namespace = {
        "torch": torch, "model": model, "state": state, "dense_cat": True,
        "native_cat": False, "parameter_spans": (("weight", 0, 2),),
        "temporal_dense_steps": [], "CATConfigurationError": RuntimeError,
    }
    exec(compile(ast.Module(body=[callback], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["cat_exact"], model, state


@pytest.mark.parametrize("fail_copy", [False, True])
@pytest.mark.parametrize("indices", [[], [0], [0, 1]])
def test_dense_acquisition_discards_scratch_after_compaction(
    monkeypatch: pytest.MonkeyPatch, fail_copy: bool, indices: list[int],
) -> None:
    """Keep the active output and clear scratch on success and failed compaction."""
    callback, model, state = _dense_callback(monkeypatch, fail_copy=fail_copy)
    loss = model(torch.tensor([[4.0, 5.0]])).sum()
    output = torch.full((2,), -1.0)

    def acquire() -> None:
        callback(loss, active_indices=torch.tensor(indices, dtype=torch.int64), active_count=torch.tensor(len(indices)),
                 exact_out=output, step=0)

    if fail_copy:
        with pytest.raises(RuntimeError, match="compact copy failed"):
            acquire()
    else:
        acquire()
        assert output.tolist() == [([4.0, 5.0][i] if i < len(indices) else -1.0) for i in range(2)]
    assert state["dense_values"].tolist() == [0.0, 0.0]
    assert model.weight.grad is None
