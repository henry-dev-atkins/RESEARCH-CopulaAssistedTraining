# GPU operational environment

`GPU_env/` is the sole active authority for native-build, ordinary preflight,
bounded NCU validation, and NSYS qualification inputs. These files
are operational facts, never scientific conditions or paper inventory.

The repository commits closed task files and non-runnable `*.example` shapes.
Machine-local active evidence is ignored by Git and must be generated on the
actual measurement host.

Prepare and verify the pinned environment:

```bash
python scripts/prep_env.py --check
```

Generate the target-qualified bounded NCU profile and certificate only on the
pinned GPU/toolchain host:

```bash
uv run python -m validation.ncu_launcher --case-name selected_linear_rows --dimensions-json '{"batch":32,"input_width":64,"output_width":32,"active_rows":8,"bias":true}' --repetitions 1 --output-root GPU_env/ncu/qualification_artifacts
```

Ordinary experiment preflight and bounded NCU validation fail before reserving a
result folder when the corresponding generated active files are absent,
malformed, unqualified, or hash-inconsistent. No example file is accepted as
evidence.

## Profiler versions

Nsight Compute is pinned to version `2026.4.1.0` by the direct launcher and
qualification task. A different NCU version is an environment mismatch.

Nsight Systems is pinned to version `2026.6.1` by the host qualification
procedure. Record the actual `nsys --version` in host qualification evidence.
The version alone does not qualify stage attribution. The structural trace
checks must also pass.

## Current direct acceptance inputs

Acceptance uses the current direct entrypoints and explicit notebook execution.
There is no single round-two certificate command.

Build and qualify the native environment with:

```bash
python scripts/prep_env.py --check
```

Run bounded NCU and NSYS qualification with:

```bash
uv run python -m validation.ncu_launcher --case-name selected_linear_rows --dimensions-json '{"batch":32,"input_width":64,"output_width":32,"active_rows":8,"bias":true}' --repetitions 1 --output-root GPU_env/ncu/qualification_artifacts
uv run python scripts/qualify_gpu.py --nsys-source-config configs/test-suite/linear_mnist/baseline_torch/experiment.toml --result-dir GPU_env/nsys/qualification_artifacts/WS-004 --nsys-executable nsys
```
