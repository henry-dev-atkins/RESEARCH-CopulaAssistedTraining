# Actual CPU execution gate

The repository has a real PyTorch CPU training path. A GPU is not required to
test it. The delivery session currently has neither PyTorch nor pytest; official
CPU-wheel and PyPI requests both returned HTTP 403. Therefore the CPU training
gate remains blocked by unavailable dependencies, not by a GPU requirement.

Run `bash runs/cpu_smoke.sh` on a machine with dependency download access, or
`python -m scripts.selfcheck` after installing the dependencies. The latter:

1. Runs the full tensor test suite, including dense/CAT midpoint resume.
2. Prepares local byte-tokenized synthetic text.
3. Trains CAT for four real updates, including fitted conditional completion.
4. Generates text from its saved checkpoint.
5. Audits CPU backward gradient parity and omitted weight-gradient operators.
6. Trains all seven methods in the CPU comparison.
7. Generates reports and checks every run completed.

All subprocesses have bounded CPU threads. Logs, JUnit test results and
`selfcheck.json` are retained under the printed output directory. A failed or
skipped stage prevents a PASS result. `--timeout 300` allows a slower CPU more
time per stage. These tiny runs establish execution, not meaningful model quality.

## Offline dependencies

For this specific delivery environment, an offline wheel bundle must target
Linux x86_64 and CPython 3.12. It needs CPU PyTorch >=2.5,<3, pytest >=8,<10,
NumPy >=1.26,<3, and their dependencies (including PyTorch's filelock,
typing-extensions, networkx, jinja2, fsspec and sympy dependencies). Use trusted
official distribution sources. A wheel bundle is executable software.

On a matching network-enabled Linux/Python 3.12 machine:

```bash
mkdir -p cpu-wheels
python -m pip download --dest cpu-wheels --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu 'torch>=2.5,<3'
python -m pip download --dest cpu-wheels --only-binary=:all: 'numpy>=1.26,<3' 'pytest>=8,<10'
python -m zipfile -c cpu-wheels.zip cpu-wheels
```

Attach that bundle to make local installation possible here. On an offline
machine with those wheels, install with `python -m pip install --no-index
--find-links cpu-wheels torch numpy pytest` and run the selfcheck from the repo
root. The exact selected package versions will be recorded when execution runs.

The current source has not yet passed this gate. The last attempt exited with
missing PyTorch/pytest; it did not execute any tensor-training stage.

## Checks completed without PyTorch

`python -m scripts.check_offline` runs the available data, configuration,
benchmark/report and independent NumPy mathematical checks. The delivery run
passed 71 tests and explicitly skipped one tensor-dependent batch test. Its
JSON output includes full per-suite logs and source identity. Independent math
oracles validate the underlying Gaussian and Muon identities; they do not
execute the production PyTorch estimator or optimizer. Run the CPU gate above
to resolve that remaining verification boundary.
