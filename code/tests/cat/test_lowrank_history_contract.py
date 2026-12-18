"""Source-level parity checks for the LowRank observation history ABI."""

from __future__ import annotations

import ast
import re
from pathlib import Path


HISTORY_NAMES = (
    "history_count",
    "history_pending_index",
    "history_epoch",
    "history_sequence_base",
    "history_sequence",
    "history_negative_rows",
)


def _native_history_names(source: str) -> tuple[str, ...]:
    match = re.search(
        r"launch_lowrank_observe_active_compact_out\((?P<signature>.*?)\);",
        source,
        flags=re.DOTALL,
    )
    assert match is not None
    names = tuple(re.findall(r"at::Tensor\s+(\w+)", match.group("signature")))
    start = names.index("history_count")
    return names[start : start + len(HISTORY_NAMES)]


def _python_call_names(source: str, operation: str) -> tuple[str, ...]:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = ast.unparse(node.func)
        if function != operation:
            continue
        names = tuple(
            argument.attr
            for argument in node.args
            if isinstance(argument, ast.Attribute)
        )
        start = names.index("history_count")
        return names[start : start + len(HISTORY_NAMES)]
    raise AssertionError(f"Could not find call to {operation}")


def _reset_call_names(source: str) -> tuple[str, ...]:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if ast.unparse(node.func) != "torch.ops.CAT.lowrank_observation_history_reset":
            continue
        names = tuple(
            argument.attr
            for argument in node.args
            if isinstance(argument, ast.Attribute)
        )
        return names
    raise AssertionError("Could not find the observation history reset call")


def test_lowrank_observation_history_argument_order_is_shared(repository_root: Path) -> None:
    """Keep the appended history tensors in one order across every ABI layer."""

    cpp_observation = (
        repository_root / "src" / "cat" / "kernels" / "cpp" / "observation.cpp"
    ).read_text(encoding="utf-8")
    cpp_estimation = (
        repository_root / "src" / "cat" / "kernels" / "cpp" / "estimation.cpp"
    ).read_text(encoding="utf-8")
    cuda_observation = (
        repository_root / "src" / "cat" / "kernels" / "cuda" / "observation.cu"
    ).read_text(encoding="utf-8")
    python_estimator = (
        repository_root / "src" / "cat" / "estimators" / "lowrank_diagonal.py"
    ).read_text(encoding="utf-8")

    assert _native_history_names(cpp_observation) == HISTORY_NAMES
    assert _native_history_names(cpp_estimation) == HISTORY_NAMES
    assert _native_history_names(cuda_observation) == HISTORY_NAMES
    assert _python_call_names(python_estimator, "torch.ops.CAT.lowrank_observe_active_compact_out") == HISTORY_NAMES


def test_lowrank_observation_history_reset_keeps_eight_argument_contract(
    repository_root: Path,
) -> None:
    """Keep reset lifecycle state and status tensors in the accepted order."""

    source = (
        repository_root / "src" / "cat" / "estimators" / "lowrank_diagonal.py"
    ).read_text(encoding="utf-8")

    assert _reset_call_names(source) == (
        *HISTORY_NAMES,
        "fatal_selector_status",
        "fatal_estimator_status",
    )


def test_lowrank_observation_history_is_validated_before_candidate_commit(
    repository_root: Path,
) -> None:
    """Reject an invalid history slot before published state can change."""

    source = (
        repository_root / "src" / "cat" / "kernels" / "cuda" / "observation.cu"
    ).read_text(encoding="utf-8")

    assert source.index("validate_observation_history_commit_kernel<<<") < source.index(
        "commit_projected_candidate_kernel<<<"
    )
    assert source.index("finalise_candidate_metadata_kernel<<<") < source.index(
        "commit_projected_candidate_kernel<<<"
    )
