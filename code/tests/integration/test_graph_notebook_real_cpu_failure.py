"""Real graph notebook failure propagation with CUDA hidden in a fresh process."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
CASES = (
    ("mask_after_backward", "notebooks/diagnostics/mask_after_backward.ipynb", "outputs/notebooks/diagnostics/mask_after_backward"),
    ("graph_closed_16expert", "notebooks/use_cases/graph_closed_16expert.ipynb", "outputs/notebooks/use_cases/graph_closed_16expert"),
)


CHILD = r'''
import functools
import hashlib
import json
import os
import sys
import tomllib
import uuid
from pathlib import Path

import diagnostics.graph_scaling as graph
from experiments.outputs import result_path, validate_notebook_output_root

case, notebook, root = sys.argv[1:]
repo = graph.REPO_ROOT
run_id = uuid.uuid4().hex
config_path = Path("temp/graph_alignment") / f"{case}_cpu_{run_id}.toml"
(repo / config_path).parent.mkdir(parents=True, exist_ok=True)
with (repo / "configs/diagnostics/graph_scaling/full_backward.toml").open("rb") as stream:
    document = tomllib.load(stream)
document["experiment"]["name"] = f"{case}_cpu_{run_id}"
document["graph_scaling"]["steps"] = 16
document["graph_scaling"]["batch_size"] = 256
with (repo / config_path).open("x", encoding="utf-8", newline="\n") as stream:
    stream.write(graph._serialise_toml(document))

config = graph.validate_graph_scaling_config(document, source_config=config_path)
resolved = graph._serialise_toml(config.raw)
digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()
output_root = validate_notebook_output_root(root, repo_root=repo)
target = repo / result_path(output_root, source_config=config_path, resolved_toml_sha256=digest)
assert not target.exists(), f"result already exists: {target}"
reserved = False
reserve = graph.reserve_result_directory
verify = graph._verify_graph_scaling_worker_result
launch = graph._launch_graph_scaling_worker

def reserve_owned(path):
    global reserved
    assert Path(path) == target and not reserved
    result = reserve(path)
    reserved = True
    return result

def verify_owned(**kwargs):
    assert reserved, "refusing to reuse a result reserved by another process"
    return verify(**kwargs)

graph.reserve_result_directory = reserve_owned
graph._verify_graph_scaling_worker_result = verify_owned
graph._launch_graph_scaling_worker = functools.partial(launch, timeout_seconds=240)
os.environ.pop("CAT_NOTEBOOK_OUTPUT_ROOT", None)
shown = []
namespace = {"display": shown.append}
notebook_document = json.loads((repo / notebook).read_text(encoding="utf-8"))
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
namespace["TOMLS"] = [config_path.as_posix()]
try:
    exec(compile(loop, notebook, "exec"), namespace)
except Exception as error:
    propagated = {"type": type(error).__name__, "message": str(error)}
else:
    raise AssertionError("graph runner did not propagate the CUDA setup failure")
assert reserved, "the graph runner did not reserve the expected result"
status = json.loads((target / "status.json").read_text(encoding="utf-8"))
assert status["state"] == "failed"
assert status["failure_stage"] == "setup"
assert status["exception_type"] == "RuntimeError"
assert status["exception_message"] == "CUDA is required for graph-scaling validation"
assert shown == []
print(json.dumps({"config": config_path.as_posix(), "experiment_name": document["experiment"]["name"],
                  "notebook_root": root, "target": str(target), "reserved": reserved,
                  "propagated": propagated, "status": status}))
'''


@pytest.mark.parametrize("case,notebook,root", CASES, ids=["mask_after_backward", "graph_closed_16expert"])
def test_real_graph_notebook_propagates_cuda_setup_failure(case: str, notebook: str, root: str) -> None:
    """Run each notebook through the real runner and inspect its failed status."""
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = "-1"
    environment["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
                                [sys.executable, "-c", CHILD, case, notebook, root],
                                cwd=ROOT,
                                env=environment,
                                capture_output=True,
                                text=True,
                                check=False,
                                )
    assert completed.returncode == 0, f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    print(completed.stdout)
