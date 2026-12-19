[Experiment code](../README.md) / [Reproduction guide](../reproduction.md) / GPU profiling

# GPU profiling

Start in `code/` after [preparing the native environment](../reproduction.md). The profiler runs below examine selected operations and execution order. Keep their results separate from ordinary timing runs.

## Nsight Compute

The [launcher](../src/validation/ncu_launcher.py) checks for version `2026.4.1.0`. This example profiles a selected-row linear operation. Run it in a shell that passes the quoted JSON as a single argument.

```bash
uv run python -m validation.ncu_launcher --case-name selected_linear_rows --dimensions-json '{"batch":32,"input_width":64,"output_width":32,"active_rows":8,"bias":true}' --repetitions 1 --output-root GPU_env/ncu/qualification_artifacts
```

## Nsight Systems

The recorded setup used version `2026.6.1`. The [qualification script](../scripts/qualify_gpu.py) uses a [short linear MNIST control](../configs/test-suite/linear_mnist/baseline_torch/experiment.toml) to inspect the execution timeline.

```powershell
uv run python scripts/qualify_gpu.py --nsys-source-config configs/test-suite/linear_mnist/baseline_torch/experiment.toml --result-dir GPU_env/nsys/qualification_artifacts/WS-004 --nsys-executable nsys
```

Inspect the `CAT_ROUTE_VALIDATION` range for synchronisation, data transfers, allocation and ordering. The [NCU](ncu/qualification_artifacts/) and [NSYS](nsys/qualification_artifacts/) directories hold local evidence generated on the host being measured.
