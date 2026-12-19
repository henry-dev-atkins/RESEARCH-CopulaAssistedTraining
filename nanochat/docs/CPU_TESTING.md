[CAT home](../../README.md) / [nanochat](../README.md) / CPU testing

# Check the CPU installation

Use the environment from the [small example](../README.md#run-a-small-example). Run the commands on this page inside `nanochat/`. The `dev` extra installs pytest and the `report` extra installs Plotly, which the reporting tests import.

## Test training and reporting

```bash
python -m pip install -e '.[dev,report]'
python -m scripts.selfcheck
```

After installation the check uses local synthetic text. It runs the tensor tests, including checkpoint resume, then trains a small CAT model for four updates. It checks generation and the backward pass, runs a seven-method comparison and builds the report. [selfcheck.py](../scripts/selfcheck.py) checks that partial updates occurred and that the fitted covariance had positive rank.

The output directory under `outputs/cpu_selfcheck/` includes log files, `pytest.xml` and `selfcheck.json`. The check fails on skipped tests. For a slow CPU, use `python -m scripts.selfcheck --timeout 300` to give each stage more time.

## Check individual stages

```bash
python -m pytest -q tests
python -m scripts.profile_backward --device cpu --dtype float32 --out-dir outputs/audit-cpu
```

The backward audit compares all-active gradients with dense gradients and counts omitted operations in this small example. Its timing is specific to the check.

## Limited checks without PyTorch

From the source checkout, install NumPy and Plotly in a separate environment if you only want to inspect data handling, configuration, report fixtures and the numerical references.

```bash
python -m pip install "numpy>=1.26,<3" "plotly>=6,<7"
python -m scripts.check_offline
```

Read `outputs/offline_checks.json` for skipped tests and errors. This command does not train a model.
