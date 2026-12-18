"""Graph notebook failure through the real worker without process control."""

from __future__ import annotations

import hashlib
import json
import os
import tomllib
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest


ROOT = Path(__file__).resolve().parents[2]
CASES = (
    ("mask_after_backward", "notebooks/diagnostics/mask_after_backward.ipynb", "outputs/notebooks/diagnostics/mask_after_backward"),
    ("graph_closed_16expert", "notebooks/use_cases/graph_closed_16expert.ipynb", "outputs/notebooks/use_cases/graph_closed_16expert"),
)


@pytest.mark.parametrize("case,notebook,root", CASES, ids=["mask_after_backward", "graph_closed_16expert"])
def test_real_graph_notebook_inprocess_cuda_failure(
                                                    case: str,
                                                    notebook: str,
                                                    root: str,
                                                    monkeypatch: pytest.MonkeyPatch,
                                                    ) -> None:
    """Run notebook cells and the actual worker with CUDA hidden before imports."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "hide CUDA before starting pytest"
    import torch
    import diagnostics.graph_scaling as graph
    from experiments.outputs import result_path, validate_notebook_output_root

    assert not torch.cuda.is_initialized(), "CUDA was already initialised"
    assert not torch.cuda.is_available(), "CUDA must be unavailable for this test"
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("CAT_NOTEBOOK_OUTPUT_ROOT", raising=False)
    run_id = uuid4().hex
    source = Path("temp/graph_alignment") / f"{case}_inprocess_cpu_{run_id}.toml"
    (ROOT / source).parent.mkdir(parents=True, exist_ok=True)
    with (ROOT / "configs/diagnostics/graph_scaling/full_backward.toml").open("rb") as stream:
        document = tomllib.load(stream)
    document["experiment"]["name"] = f"{case}_inprocess_cpu_{run_id}"
    document["graph_scaling"]["steps"] = 16
    document["graph_scaling"]["batch_size"] = 256
    with (ROOT / source).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(graph._serialise_toml(document))

    config = graph.validate_graph_scaling_config(document, source_config=source)
    digest = hashlib.sha256(graph._serialise_toml(config.raw).encode("utf-8")).hexdigest()
    output_root = validate_notebook_output_root(root, repo_root=ROOT)
    target = ROOT / result_path(output_root, source_config=source, resolved_toml_sha256=digest)
    assert not target.exists(), f"result already exists: {target}"
    reserved = False
    worker_called = False
    real_reserve = graph.reserve_result_directory
    real_verify = graph._verify_graph_scaling_worker_result

    def reserve_owned(path: Path) -> Path:
        """Reserve only this test's calculated result directory."""
        nonlocal reserved
        assert path == target and not reserved
        result = real_reserve(path)
        reserved = True
        return result

    def verify_owned(**kwargs: Any) -> Any:
        """Reject reuse of a result that this test did not reserve."""
        assert reserved, "refusing to reuse another process's result"
        return real_verify(**kwargs)

    def worker_inline(*, resolved_path: Path, result_dir: Path, resolved_sha256: str, source_config: str) -> None:
        """Call the real worker without starting a process."""
        nonlocal worker_called
        assert reserved and result_dir == target.resolve()
        worker_called = True
        graph._run_graph_scaling_worker(
                                        resolved_path=resolved_path,
                                        result_dir=result_dir,
                                        expected_resolved_sha256=resolved_sha256,
                                        source_config=source_config,
                                        )

    def reject_process(*args: Any, **kwargs: Any) -> None:
        """Fail if this test reaches the process launcher."""
        raise AssertionError("process launch is forbidden in this test")

    monkeypatch.setattr(graph, "reserve_result_directory", reserve_owned)
    monkeypatch.setattr(graph, "_verify_graph_scaling_worker_result", verify_owned)
    monkeypatch.setattr(graph, "_launch_graph_scaling_worker", worker_inline)
    monkeypatch.setattr(graph, "run_bounded", reject_process)
    shown: list[Any] = []
    namespace: dict[str, Any] = {"display": shown.append}
    notebook_document = json.loads((ROOT / notebook).read_text(encoding="utf-8"))
    loop = None
    for cell in notebook_document["cells"]:
        if cell.get("cell_type") != "code":
            continue
        code = "".join(cell.get("source", []))
        if "for config_path in TOMLS" in code:
            loop = code
            break
        exec(compile(code, notebook, "exec"), namespace)
    assert loop is not None
    assert namespace["NOTEBOOK_OUTPUT_ROOT"] == Path(root)
    namespace["TOMLS"] = [source.as_posix()]
    with pytest.raises(RuntimeError, match="^CUDA is required for graph-scaling validation"):
        exec(compile(loop, notebook, "exec"), namespace)
    assert reserved and worker_called
    status = json.loads((target / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert status["failure_stage"] == "setup"
    assert status["exception_type"] == "RuntimeError"
    assert status["exception_message"] == "CUDA is required for graph-scaling validation"
    assert status["completed_global_step"] == -1
    assert shown == []
    print(json.dumps({"config": source.as_posix(), "result": str(target), "status": status}))
