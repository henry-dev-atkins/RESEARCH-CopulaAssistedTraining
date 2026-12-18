# Delivery validation

The current suite passes 241 tests, including tensor training and benchmark reporting tests.

The RTX 5090 validation used PyTorch 2.9.1 with CUDA 12.8 and BF16 automatic dtype selection.

The completed CUDA smoke pair recorded token accuracy, timing phases, memory, and FLOP proxy fields.

The CUDA backward audit passed all-active gradient parity and observed operator omission.

WikiText-2 was downloaded and verified with 2,415,651 train tokens, 249,750 validation tokens and 286,178 test tokens.

The clean-source two-seed, source-matched RTX 5090 WikiText-2 timing cohort completed successfully after the final code cleanup.

The self-contained Plotly report is at `outputs/real_wikitext2_long_20260920/report/results.html`.

The retained cohort has two seeds per treatment and remains descriptive evidence rather than a statistical claim.

## Executed

- All 26 delivered Python source files passed syntax compilation; the CPU shell script passed `bash -n`.
- Data: 19 tests passed; 1 tensor-batch test explicitly skipped because PyTorch is absent. Checks include malformed metadata, document counts, out-of-vocabulary tokens, split identity, source-overwrite protection and sampler replay.
- Configuration: 12 tests passed, including presets, types/finite values, large seeds, dtype resolution, checkpoint identity validation, log recovery and source fingerprints.
- Benchmark/reporting: 27 tests passed. These run orchestration/report fixtures with mocked trainers; they are **not training runs**. They check data/source/result tampering, metric trajectory integrity, resumed attempts, parameter grouping and ranking exclusions.
- CPU selfcheck configuration: 4 tests passed, covering arguments, bounded threads and a preset that reaches partial CAT acquisition after fitting.
- Independent Gaussian NumPy references: 3 tests passed, including 108 conditional-mean comparisons, 594 incremental covariance updates and rank-truncation trace checks.
- Independent Muon NumPy references: 6 tests passed, using SVD singular-value polynomials, norm constraints, zero/history cases, rank deficiency, sign symmetry and closed-form momentum. These independent math tests do **not** execute production CAT or optimizer tensors.
- Package construction and isolated local installation succeeded with `pip --no-index --no-deps`; five installed command-line parsers ran. The installed module prepared and verified 7,252 training tokens, 1,776 validation tokens and 1,806 test tokens from local synthetic documents.
- A seven-method pilot and a 120-job, 12-method grid were generated; effective trainer configurations validated without launching training.
- Archive contents, source manifest, required files and ZIP integrity were checked before delivery.
- `python -m pytest -q` passed 241 tests in 5.44 seconds.
- `python -m compileall -q nanochat scripts` passed.
- `uv lock --check --offline` passed after adding the Plotly report extra.
- A four-step dense and CAT CUDA smoke pair completed on the RTX 5090.
- `python -m scripts.profile_backward --device cuda --out-dir temp/benchmark_cuda_audit_20260916_154842` passed.
- A CPU task-evaluation smoke run and self-contained Plotly report completed successfully.
- `python -m scripts.prepare_data --source wikitext2 --tokenizer gpt2 --output data/wikitext2` completed with the repository data getter.
- `python -m scripts.prepare_data --verify --output data/wikitext2` verified all three WikiText-2 token files.
- The clean-source rerun measured dense AdamW at 217.91 mean training seconds and 222.56 mean wall seconds.
- The clean-source rerun measured CAT at 0.5 at 198.04 mean training seconds and 204.09 mean wall seconds.
- The clean-source rerun measured CAT at 0.1 at 221.38 mean training seconds and 229.10 mean wall seconds.
- Mean validation token accuracy was 21.60% for dense AdamW, 22.64% for CAT at 0.5 and 21.84% for CAT at 0.1.
- Matched-accuracy wall-time speedups were 1.62x at 0.5 and 1.22x at 0.1 against dense AdamW.
- Matched-accuracy FLOP costs were 0.87x at 0.5 and 1.48x at 0.1 against dense AdamW.
- CAT omits inactive estimator state when inactive updates are disabled, reducing peak memory to about 7.4 GiB.
- Strict inverse-fraction scaling remains unproven because the fixed forward prefix and output head dominate the low-fraction path.

Reproduce the available subset with `python -m scripts.check_offline`.
`results/offline_checks.json` contains its full test logs and source identity;
`results/delivery_validation.json` records package and delivery checks. No model
performance data is included under `results/`.

## Fixes from the additional review

The revision fixes overflow-sensitive CAT moment/Gram arithmetic, validates and
stages checkpoint state before mutation, and handles noncontiguous parameters.
The model uses stable RMS normalization, handles entirely ignored losses and
restores generation modes. Resume binds executable source, precision and
PyTorch version, recovers duplicate/torn logs and avoids reevaluating step zero.
Bounded native GradScaler retries replay the same data and CAT selection after
overflow. Data and reporting now reject additional corruption/mismatch cases;
Muon sweeps scale both learning-rate groups and expose complete settings.
Tensor regression tests cover these changes and passed in the current full suite.

## Reproduce key checks

```bash
python -m pytest -q tests
python -m scripts.prepare_data --source demo --output data/demo
python -m scripts.train --config configs/smoke.json --data data/demo --out-dir outputs/smoke
python -m scripts.profile_backward --device cuda --out-dir outputs/audit
```

The tensor tests cover Gaussian conditioning against a dense solve; incremental covariance against an independent dense update; exact-only and pre-step observation handling; missing-gradient acquisition; forced-exact/domain accounting; all-active AdamW trajectory parity; overflow preflight and transactional state loading; model causality; GQA; activation and loss checkpointing gradient parity; Muon formula/state/GradScaler behavior; and full trainer resume/accumulation equivalence. New native CPU GradScaler tests inject an actual gradient overflow to exercise replay; they do not purport to validate CUDA FP16 numerics.

A numerical or integration failure in those tests is an unresolved implementation defect until fixed. A passing test suite does not imply improved quality or speed. Run the real GPU comparisons in README and inspect quality, timing, memory, exact fractions, probe costs and failure rates before making competitive claims.

The implementation passes the available code and RTX 5090 benchmark gates.

The retained cohort has two seeds and does not establish statistical or competitive claims.
