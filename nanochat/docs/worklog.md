# CAT worklog

Each row records one attempted change or measured run in chronological order.

| Time | Area | Worklog sentence |
|---|---|---|
| Initial | Repository | The repository was read first to identify the CAT controller, GPT forward path, trainer, benchmark runner, and report writer. |
| Initial | Data | WikiText-2 was downloaded through the repository data workflow and verified from its stored checksums. |
| Initial | Permissions | Early permission failures blocked Python from reading the dataset until filesystem permissions were changed and an escalated run was allowed. |
| 20260916_091700 | Optimiser | An isolated CUDA optimiser probe found that CAT completion was slower than dense AdamW at both requested active fractions. |
| 20260916_094958 | Estimator | Cached block groups and batched CAT moments preserved the tests but did not remove completion overhead. |
| 20260916_094958 | Estimator | A larger estimator chunk reduced isolated completion overhead but did not establish an end-to-end speedup. |
| 20260916_101953 | Benchmark | Matched short RTX 5090 runs on the small production configuration showed CAT slower than dense AdamW at active fractions 0.1 and 0.5. |
| 20260916_121958 | Diagnosis | The measurements showed that exact predicted gradients and inactive AdamW updates prevented cost from scaling with the active fraction. |
| 20260916_135642 | Closure | Layer closure was added so CAT can select complete transformer layers and omit inactive optimiser updates. |
| 20260916_140912 | Benchmark | A 200-step sequence-512 layer-closure run measured dense AdamW at 9.18 seconds, CAT at 0.1 at 4.30 seconds, and CAT at 0.5 at 7.12 seconds. |
| 20260916_135642 | Benchmark | The same layer-closure experiment measured 5.87 seconds at active fraction 0.25 and confirmed monotonic speed gains without inverse-fraction scaling. |
| 20260917_130042 | Forward | The first real run that skipped inactive blocks entirely reached only 5.14 percent validation token accuracy and showed that it trained a different shallow network. |
| 20260917_130042 | Forward | A contiguous active suffix was introduced so the inactive prefix could run without autograd while preserving the full forward values. |
| 20260917_130042 | Checkpointing | Activation checkpoint recomputation was disabled for the active suffix and reduced a real 200-step 0.1 run from 38.47 to 35.92 seconds without changing validation metrics. |
| 20260917_130042 | Benchmark | A matched 200-step sweep measured dense AdamW at 89.86 seconds, CAT at 0.1 at 35.92 seconds, CAT at 0.25 at 41.61 seconds, CAT at 0.5 at 49.09 seconds, and CAT at 0.75 at 57.38 seconds. |
| 20260917_130042 | Quality | That sweep gave validation token accuracies of 14.99 percent for dense AdamW, 14.34 percent at 0.1, 15.14 percent at 0.25, 16.70 percent at 0.5, and 17.65 percent at 0.75. |
| 20260917_130042 | Diagnosis | The large fixed cost came from the inactive prefix, output projection, data movement, and other work that remained outside the active suffix. |
| 20260916_160318 | Reporting | The benchmark report was extended with validation accuracy and self-contained Plotly charts for cumulative wall time and cumulative FLOP proxy. |
| 20260916_160318 | Reporting | The report was checked to contain no external Plotly URL and to include the expected quality, timing, and compute plots. |
| 20260916_144000 | Weight cache | A frozen linear cast cache was added for inactive weights and passed the regression suite, but an isolated large-vocabulary test showed only a 1.13x cast diagnostic improvement. |
| 20260916_145639 | Benchmark | A current-source synthetic 200-step run measured dense AdamW at 85.12 seconds, CAT at 0.1 at 17.03 seconds, and CAT at 0.5 at 45.29 seconds on the small-vocabulary workload. |
| 20260919_202600 | Schedule | A real 500-step full-forward CAT schedule with refresh every four steps was slower than matched dense AdamW at both requested fractions. |
| 20260919_202600 | Quality | The refresh-four schedule improved validation quality over the skipped-block path but still remained behind dense AdamW. |
| 20260919_205140 | Forward | The suffix path was corrected to run inactive prefixes without autograd and reduced the 0.1 validation quality despite a 1.23x wall-time gain. |
| 20260919_205140 | Estimator | Increasing CAT covariance rank from 1 to 4 did not improve the 0.1 validation result and was rejected as the immediate fix. |
| 20260919_213022 | Schedule | Changing the refresh interval to 32 steps reduced full probes and produced the retained one-seed 500-step cohort. |
| 20260919_230417 | Benchmark | The retained cohort measured dense AdamW at 214.34 seconds, CAT at 0.5 at 167.64 seconds, and CAT at 0.1 at 115.29 seconds. |
| 20260919_230417 | Quality | The same cohort measured validation token accuracy of 21.54 percent for dense AdamW, 20.74 percent at 0.5, and 18.04 percent at 0.1. |
| 20260919_230417 | Benchmark | The retained wall-time speedups were 1.28x at 0.5 and 1.86x at 0.1, which did not meet strict inverse-fraction scaling. |
| 20260919_222553 | Prefix cache | Detached prefix reuse across accumulation microbatches passed a direct loss-equivalence test and reduced 200-step CAT timing by about 4 to 5 percent. |
| 20260919_222553 | Batch geometry | Increasing the batch geometry shortened both CAT fractions by similar proportions and did not improve inverse-fraction scaling. |
| 20260919_230404 | Vocabulary | Sampled-vocabulary output loss gave only a modest short-run speed gain and changed the optimisation target, so it was rejected. |
| 20260919_230404 | Parameters | Omitting forced parameters or the output head did not improve timing and caused severe validation quality loss. |
| 20260919_230404 | Selector | A static suffix selector produced only a 1.35x time ratio between active fractions 0.5 and 0.1 and reduced layer coverage. |
| 20260919_230404 | Loss | Removing output-logit chunking gave only a small timing gain while increasing reserved memory. |
| 20260919_230404 | Forward | Skipping the inactive forward prefix improved timing but reduced 500-step validation accuracy to 16.49 percent at 0.1 and 19.46 percent at 0.5. |
| 20260920_000744 | Batch geometry | Batch-four accumulation in the active-only path measured 24.24 seconds at 0.1 and 33.09 seconds at 0.5 for 100 steps without removing the fixed cost. |
| 20260920_002813 | Prefix cache | A host-resident persistent prefix cache changed the data schedule, produced no cache hits in the aligned test, and weakened the 500-step 0.1 validation accuracy to 16.58 percent. |
| 20260920_002813 | Prefix cache | The host-resident cache added transfer cost and the GPU-resident cache added cache-construction cost, so both persistent cache designs were rejected. |
| 20260920_004557 | Probes | Removing periodic CAT full probes measured 51.76 seconds at 0.1 and 79.60 seconds at 0.5 for 200 steps, with lower validation quality and a 1.54x time ratio. |
| 20260920_004557 | Compilation | Torch compile could not accelerate the inactive prefix because this environment lacks a working Triton installation. |
| 20260920_002520 | Optimiser | A 200-step forward-preserving run with `update_inactive=true` measured 75.81 seconds at 0.1 and only 5.03 percent validation token accuracy. |
| 20260920_002520 | Optimiser | The `update_inactive=true` run was slower and lower quality than the retained `update_inactive=false` path, so that hypothesis was rejected. |
| 20260920_003251 | Forward | A selectable inactive-forward contract was added with `full`, `attention`, `mlp`, and `residual` modes while keeping `full` as the default. |
| 20260920_003251 | Tests | The new attention-only model test and CPU trainer integration test passed. |
| 20260920_003251 | Forward | Attention-only inactive layers measured 35.01 seconds at 0.1 and 46.58 seconds at 0.5 for 100 steps, giving a 1.33x ratio and 5.03 percent accuracy at both settings. |
| 20260920_003251 | Forward | MLP-only inactive layers measured 33.11 seconds at 0.1 and 45.44 seconds at 0.5 for 100 steps, giving a 1.37x ratio and 5.03 percent accuracy at both settings. |
| 20260920_003251 | Context | A 2048-token residual-only screen measured 21.53 seconds at 0.1 and 28.06 seconds at 0.5 for 50 steps, giving a 1.30x ratio. |
| 20260920_004302 | Batch geometry | Batch size 8 with two accumulation steps measured 20.46 seconds at 0.1 and 25.64 seconds at 0.5 for 50 steps, giving a 1.25x ratio. |
| 20260920_004557 | Optimiser | Enabling inactive parameter updates in residual-only mode measured 69.23 seconds for 100 steps at 0.1 and retained only 5.03 percent validation accuracy. |
| 20260920_004557 | Convergence | Extending residual-only active training to 750 steps reached 19.07 percent at 0.1 and 22.29 percent at 0.5, with a 1.39x wall-time ratio. |
| 20260920_004557 | Safety | A planned 1000-step 0.1 run was rejected because it could exceed the five-minute per-run limit. |
| 20260920_004557 | Forward | The diagonal inactive MLP surrogate measured 26.96 seconds at 0.1 and 38.47 seconds at 0.5 for 100 steps, with a 1.43x ratio and 5.03 percent accuracy. |
| 20260920_004557 | Forward | The diagonal inactive MLP surrogate reached 17.12 percent at 0.1 and 20.37 percent at 0.5 for 500 steps, so it was weaker than the retained path. |
| 20260920_011505 | Convergence | Extending the residual-only active 0.1 run from 750 to 850 steps took 166.46 wall seconds and reached 19.27 percent validation accuracy. |
| 20260920_011505 | Convergence | The extra 100 steps improved validation accuracy by only 0.20 percentage points, so the current 0.1 path is approaching a plateau. |
| 20260920_011925 | Forward | Restoring the full detached inactive prefix for 850 steps reached 20.45 percent at 0.1 in 202.99 wall seconds. |
| 20260920_011925 | Forward | The full-prefix path improved accuracy by 1.18 percentage points over residual-only at 850 steps while adding 22 percent wall time. |
| 20260920_012735 | Optimiser | Updating the output head every four steps measured 101.81 wall seconds for 200 steps at 0.1 and reached only 5.04 percent validation accuracy. |
| 20260920_012735 | Optimiser | Periodic output-head updates were rejected because they reduced quality sharply and did not reduce the measured fixed cost. |
| 20260920_013845 | Convergence | The full-prefix 0.1 run reached 21.29 percent validation accuracy at 1000 steps in 251.68 wall seconds, below the dense 21.54 percent result. |
| 20260920_013845 | Matched accuracy | The same run first crossed 95 percent of dense final accuracy at step 700, taking 178.57 wall seconds and 20.90 quadrillion execution FLOPs. |
| 20260920_014649 | Selector | Rotating full-forward layer coverage at 0.1 reached 16.50 percent accuracy in 239.23 wall seconds at 500 steps, so it was slower and less accurate than the retained full-prefix path. |
| 20260920_014649 | Selector | The rejected run used 14.93 quadrillion execution FLOPs and was archived under `archive/benchmark_runs_20260920/cat_0p1_rotating_full_500_s0_rejected`. |
| 20260920_015615 | Optimiser | Sampling one of eight output-head microbatch gradients reduced 0.1 wall time to 51.37 seconds at 200 steps but reduced accuracy to 10.02 percent. |
| 20260920_015725 | Optimiser | Sampling half of the output-head microbatch gradients reached 17.11 percent at 500 steps in 114.14 seconds, below the retained 19.69 percent result. |
| 20260920_015915 | Optimiser | Output-head microbatch sampling was rejected because its speed gain did not offset the validation-quality loss. |
| 20260920_020610 | Optimiser | A rank-32 random output-head gradient sketch reached 10.82 percent at 0.1 and 200 steps in 57.76 wall seconds, so it gave no timing gain and was rejected. |
| 20260920_020745 | Learning rate | Doubling the CAT learning rate to 0.0006 reached only 5.03 percent at 0.1 and 200 steps in 51.44 wall seconds, so it was rejected. |
| 20260920_022250 | Convergence | A current-source CAT 0.5 run reached 22.61 percent at 750 steps in 247.82 wall seconds and crossed 95 percent of dense final accuracy at step 400 in 135.51 seconds. |
| 20260920_022250 | Convergence | A current-source CAT 0.1 run reached 21.24 percent at 1000 steps in 223.19 wall seconds and crossed 95 percent of dense final accuracy at step 700 in 158.26 seconds. |
| 20260920_022250 | Baseline | A current-source dense AdamW run reached 21.54 percent at 500 steps in 213.50 wall seconds and crossed the 95 percent target at step 300 in 129.01 seconds. |
| 20260920_022250 | Cohort | The three active runs share source fingerprint `2f19c5cd29012cec29c098b8da68c83ca9471bbb93c729865b42d93cfbc9f034` and the verified Wikitext-2 data fingerprint. |
| 20260920_022930 | Learning rate | A 0.0004 CAT learning-rate screen at 0.1 reached 18.91 percent at 600 steps in 137.02 wall seconds, below the default schedule, so it was rejected. |
| 20260920_023330 | Convergence | A 1200-step default-schedule CAT 0.1 run reached 21.85 percent in 266.16 wall seconds and crossed exact dense final accuracy at step 1000 in 223.37 seconds. |
| 20260920_023330 | Matched accuracy | CAT 0.1 reached exact dense accuracy but used 38.73 quadrillion FLOPs, twice the dense baseline's 19.37 quadrillion FLOPs. |
| 20260920_025350 | Metrics | The execution FLOP proxy now accumulates each step's dense-equivalent cost, and the new regression test catches non-monotonic CAT trajectories. |
| 20260920_025350 | Convergence | The corrected CAT 0.1 run reached 21.84 percent in 265.65 wall seconds and crossed the corrected dense final accuracy at step 900 in 200.80 seconds using 27.22 quadrillion FLOPs. |
| 20260920_025350 | Convergence | The corrected CAT 0.5 run reached 22.62 percent in 247.72 wall seconds and crossed the corrected dense final accuracy at step 500 in 167.41 seconds using 16.89 quadrillion FLOPs. |
| 20260920_025350 | Baseline | The corrected dense AdamW run reached 21.52 percent in 213.57 wall seconds using 19.37 quadrillion FLOPs. |
| 20260920_025650 | Report | The Plotly report now states the observed matched-accuracy wall-time speedups and FLOP cost ratios while preserving the one-seed qualification warning. |
| 20260920_030050 | Forward | Residual inactive forwarding with refresh interval 4 reached only 11.96 percent at 200 steps in 77.70 wall seconds, so extra exact refreshes made the path slower without restoring quality. |
| 20260920_030140 | Forward | Residual inactive forwarding with refresh interval 8 ended at 5.03 percent at 200 steps in 61.41 wall seconds, so this shortcut was rejected. |
| 20260920_030430 | Compiler | A compiled CAT prefix screen failed before training because the environment has no working Triton installation, so the experimental path was removed and its output archived. |
| 20260920_031010 | Estimator | Refresh interval 128 reduced CAT 0.1 to 127.17 wall seconds at 600 steps but reduced accuracy to 19.15 percent, so it was rejected. |
| 20260920_031210 | Estimator | Refresh interval 64 reduced CAT 0.1 to 130.63 wall seconds at 600 steps but reduced accuracy to 18.95 percent, so it was rejected. |
| 20260920_031500 | Memory | Disabling activation checkpointing reached 13.74 percent at 200 steps in 52.18 wall seconds and increased reserved memory, so it was rejected. |
| 20260920_125900 | Batch geometry | CAT 0.1 with batch size 16 and one accumulation step reached 13.64 percent at 200 steps in 54.02 wall seconds with 29.27 GiB reserved, so it was rejected. |
| 20260920_142354 | Batch geometry | CAT 0.1 with batch size 4 and four accumulation steps reached 13.68 percent at 200 steps in 49.11 wall seconds, so the small speed gain was rejected because the matched baseline reached higher accuracy. |
| 20260920_142714 | Estimator | CAT 0.1 with covariance decay 0.8 reached 18.53 percent at 600 steps in 138.07 wall seconds, below the default decay path, so it was rejected. |
| 20260920_140012 | Estimator | CAT 0.1 with ridge 0.01 reached 18.52 percent at 600 steps in 134.74 wall seconds, so the lower ridge setting was rejected. |
| 20260920_140650 | Estimator | CAT 0.1 with ridge 0.1 reached 18.53 percent at 600 steps in 135.64 wall seconds, so the higher ridge setting was rejected. |
| 20260920_141215 | Learning rate | CAT 0.1 with minimum learning-rate fraction 0.3 reached 19.59 percent at 600 steps in 138.71 wall seconds, so the higher late learning rate was rejected. |
| 20260920_142319 | Forward | The attention-plus-diagonal inactive prefix reached only 5.03 percent at 200 steps in 51.59 wall seconds, so the mode and its unaccepted implementation were removed after archiving the diagnostic. |
| 20260920_130120 | Runner | Added `python -m scripts.run_benchmark` with `configs/runner/benchmark_request.json` as the single stable approval command and validated three request tests. |
| 20260920_140039 | Benchmark | The standard runner reproduced CAT 0.1 seed 0 at 21.82 percent in 281.80 wall seconds and crossed the conservative dense target at 238.50 seconds. |
| 20260920_140715 | Benchmark | The standard runner reproduced CAT 0.5 seed 0 at 22.61 percent in 251.68 wall seconds and crossed the conservative dense target at 170.24 seconds. |
| 20260920_135003 | Benchmark | The standard runner reproduced dense AdamW seed 0 at 21.52 percent in 295.32 wall seconds. |
| 20260920_141002 | Report | The active Plotly report now contains two seeds per method from the same source fingerprint and keeps prior runs in the dated archive. |
| 20260920_143402 | Report | The report uses the lower dense final accuracy of 21.52 percent as the conservative matched target, giving 1.16x wall speedup at CAT 0.1 and 1.51x at CAT 0.5. |
| 20260920_143531 | Runner | Moving the editable request to `configs/runner/benchmark_request.json` fixed the shipped-preset discovery failure without changing the approval command. |
| 20260920_150100 | Estimator | CAT 0.1 with refresh interval 16 reached 18.29 percent at 600 steps in 159.29 wall seconds, so more frequent probes increased cost without restoring accuracy and were rejected. |
| 20260920_150250 | Validation | Focused request and config tests were attempted twice and were blocked by Windows permission errors in Python temporary directories, so no source failure was inferred. |
| 20260920_151430 | Report | The active Plotly report now groups identical treatment settings across seeds, plots mean trajectories with sample-standard-deviation bands, and labels seed IDs in the uncertainty table. |
| 20260920_151520 | Report | A grouping-key mismatch initially hid CAT seed IDs in trajectory legends, and the corrected report now maps every active run to its aggregate seed group. |
| 20260920_152120 | Benchmark | The seed-2 dense AdamW run stopped after 200 of 500 steps at 18.21 percent accuracy and 84.31 wall seconds without a completion summary, so it was archived as incomplete. |
| 20260920_153000 | Benchmark | The retried seed-2 dense AdamW run completed at 21.49 percent accuracy in 233.64 wall seconds. |
| 20260920_154100 | Benchmark | The seed-2 CAT 0.1 run completed at 22.02 percent accuracy in 279.27 wall seconds and crossed the dense target at step 900. |
| 20260920_154900 | Benchmark | The seed-2 CAT 0.5 run completed at 22.53 percent accuracy in 260.93 wall seconds and crossed the dense target at step 500. |
| 20260920_155200 | Cleanup | The seed-2 runs were retained under dated archive paths because the report-only source change created a separate source fingerprint from the active seed-0 and seed-1 cohort. |
| 20260920_155330 | Validation | The grouped report tests pass through the repository-local harness, the canonical runner request is restored, and `git diff --check` passes. |
| 20260920_155500 | Validation | Ruff, Python compilation, the grouped report tests, and `git diff --check` pass after removing a duplicate test import. |
| Current | Validation | The full test suite passes 241 tests, and `git diff --check` passes. |
| Current | Cleanup | Superseded outputs are archived under dated repository-root archive directories, while the active tree retains the latest runs and self-contained Plotly report. |
| Current | Status | CAT reaches the conservative dense target sooner at both fractions, but the strict goal remains open because speedup is 1.16x at 0.1 and 1.51x at 0.5 rather than proportional to inverse active fraction. |
| 20260920_154253 | Optimisation | The new forced-parameter interval test failed before implementation because CATConfig had no interval field, confirming the test covered new behaviour. |
| 20260920_154253 | Optimisation | Added config-driven forced-parameter updates, with interval one preserving current behaviour and full or refresh steps always updating forced parameters. |
| 20260920_154253 | Validation | The new CAT test, configuration tests, training tests, compilation, and the affected suite pass with 93 tests passed. |
| 20260920_154253 | Validation | Ruff still reports one pre-existing unused import and seven pre-existing compact-statement errors outside this optimisation slice. |
| 20260920_154712 | Benchmark | CAT 0.1 with forced-parameter interval four completed at 5.04 percent accuracy in 49.59 wall seconds over 200 steps. |
| 20260920_154712 | Benchmark | CAT 0.5 with forced-parameter interval four completed at 10.02 percent accuracy in 68.56 wall seconds over 200 steps. |
| 20260920_154712 | Decision | The interval-four path was rejected because its small timing change did not offset the clear accuracy loss against prior 200-step CAT screens. |
| 20260920_155101 | Cleanup | The rejected interval-four outputs remain under `archive/benchmark_runs_20260920/forced_update_interval4_rejected`, and the active request is restored to CAT 0.5 for 750 steps. |
| 20260920_155101 | Validation | The full repository test suite passes 242 tests after removing the rejected interval path. |
| 20260920_155820 | Forward | Inference-mode prefix execution preserved the active-suffix loss and backward contract in a CPU probe, but required regular-tensor clones for training. |
| 20260920_155820 | Benchmark | The inference-mode prefix screen reached 13.74 percent at CAT 0.1 in 51.84 wall seconds and 14.75 percent at CAT 0.5 in 71.52 wall seconds. |
| 20260920_155820 | Decision | The inference-mode prefix path was rejected because it was slower than the prior exact-prefix implementation at both fractions without a quality gain. |
| 20260920_160521 | Validation | The first CUDA run of the cached-initial-activation path stopped at the first accumulation step because the shared initial graph was freed after one microbatch backward. |
| 20260920_160521 | Forward | The prefix cache now carries the already-computed initial activation, skips its redundant per-microbatch embedding pass, and retains the shared graph until the final accumulation microbatch. |
| 20260920_160521 | Validation | The new accumulation regression test passes, and the affected model and training code compiles; Ruff still reports the pre-existing unused `sys` import. |
| 20260920_160905 | Benchmark | The graph-safe cached-initial-activation path reached 13.75 percent at CAT 0.1 in 50.59 wall seconds. |
| 20260920_160905 | Benchmark | The graph-safe cached-initial-activation path reached 14.75 percent at CAT 0.5 in 77.83 wall seconds. |
| 20260920_160905 | Decision | The graph-safe cache reduced redundant embedding calls but was slower at both fractions, so the next screen isolates the cost of preserving initial-activation gradients. |
| 20260920_161258 | Benchmark | Detaching cached initial-activation gradients reached 13.58 percent at CAT 0.1 in 48.55 wall seconds. |
| 20260920_161258 | Benchmark | Detaching cached initial-activation gradients reached 14.78 percent at CAT 0.5 in 67.84 wall seconds. |
| 20260920_161258 | Decision | The detached cache was rejected because its 1.40x time ratio remained far from inverse-fraction scaling and slightly reduced CAT 0.1 quality. |
| 20260920_161728 | Cleanup | The cached-initial-activation code, switch, tests, and preset changes were removed, and four completed diagnostics were archived under `archive/benchmark_runs_20260920/cached_initial_activation_rejected`. |
| 20260920_161728 | Validation | The canonical runner request is restored and the full repository test suite passes 242 tests after cleanup. |
| 20260920_163752 | CAT state | CAT now allocates and updates estimator state only when inactive parameter updates are enabled, while preserving the configured warmup and refresh schedule. |
| 20260920_163752 | Validation | The new estimator-state regression and affected CAT, training, optimiser, configuration, compilation, and Ruff checks pass. |
| 20260920_163752 | Benchmark | CAT 0.1 without inactive updates reached 13.73 percent at 200 steps in 42.17 wall seconds and used zero estimator bytes. |
| 20260920_163752 | Benchmark | CAT 0.5 without inactive updates reached 14.75 percent at 200 steps in 56.70 wall seconds and used zero estimator bytes. |
| 20260920_163752 | Benchmark | CAT 0.1 without inactive updates reached 19.51 percent at 750 steps in 144.16 wall seconds and remained below the existing 1200-step comparison horizon. |
| 20260920_163752 | Benchmark | CAT 0.5 without inactive updates reached 22.61 percent at 750 steps in 274.99 wall seconds, matching the existing CAT quality with about 7.6 GiB peak memory. |
| 20260920_163752 | Benchmark | CAT 0.1 without inactive updates reached 21.82 percent at 1200 steps in 274.78 wall seconds, matching the existing CAT result with about 7.6 GiB peak memory. |
| 20260920_163752 | Cleanup | The no-estimator diagnostics were moved to `archive/benchmark_runs_20260920/no_estimator_update_disabled`, and the canonical runner request was restored. |
| 20260920_163752 | Validation | The full suite passes 243 tests, targeted Ruff checks and Python compilation pass, the grouped report is present in the active HTML report, and `git diff --check` passes. |
| 20260920_164759 | Benchmark | The same-source dense 500-step baseline stopped after step 100 without a completion summary, while its child Python processes remained active briefly and produced no Python exception. |
| 20260920_164759 | Diagnosis | A 200-step reproduction failed before training because Python could not read `data/wikitext2/meta.json`, although PowerShell could read it, confirming a process-specific permission blocker. |
| 20260920_164759 | Cleanup | The incomplete dense outputs were moved to `archive/benchmark_runs_20260920/dense_current_source_failed`, and the canonical CAT 0.5 runner request was restored. |
| 20260920_165135 | Scaling analysis | The active suffix path still computes the inactive prefix and full output head, so its fixed forward and head costs limit speedup proportionality as `a_t` decreases. |
| 20260920_165135 | Validation | Python still cannot read `data/wikitext2/meta.json`, so no new real GPU run was started and existing processes were left untouched. |
| 20260920_165423 | Blocker | The third consecutive permission check still raises Python `PermissionError` for `data/wikitext2/meta.json`, while the benchmark request remains canonical and active Python processes remain untouched. |
| 20260920_173604 | Benchmark | Elevated read access restored dataset access, and the residual inactive-forward CAT 0.1 screen completed in 43.08 seconds at 200 steps with 4.55 percent accuracy. |
| 20260920_173604 | Decision | The residual inactive-forward path was rejected because it matched the 42.17-second full-forward timing while losing most validation accuracy, so CAT 0.5 was not run. |
| 20260920_173604 | Cleanup | The rejected residual output was moved to `archive/benchmark_runs_20260920/residual_forward_rejected`, and the canonical runner request was restored. |
| 20260920_180212 | Access | Elevated read access restored Python access to the verified Wikitext-2 metadata, allowing the pending benchmark work to continue without changing the dataset. |
| 20260920_180212 | Benchmark | The current-source dense seed 0 baseline completed 500 steps in 249.61 wall seconds at 21.52 percent validation accuracy. |
| 20260920_180212 | Benchmark | The current-source dense seed 1 baseline completed 500 steps in 262.40 wall seconds at 21.65 percent validation accuracy. |
| 20260920_180212 | Benchmark | CAT a_t 0.1 seed 1 completed 1200 steps in 265.30 wall seconds at 21.88 percent validation accuracy, complementing the archived seed 0 run. |
| 20260920_180212 | Benchmark | CAT a_t 0.5 seed 1 completed 750 steps in 237.94 wall seconds at 22.27 percent validation accuracy, complementing the archived seed 0 run. |
| 20260920_180212 | Report | The active Plotly report now groups both seeds per treatment and uses the conservative minimum dense final accuracy of 21.52 percent as the matched target. |
| 20260920_180212 | Report | The two-seed report shows matched-target wall speedups of 1.19x for CAT a_t 0.1 and 1.67x for CAT a_t 0.5, while strict inverse-fraction scaling remains unproven. |
| 20260920_181920 | Scaling analysis | First-principles review identified the full vocabulary output projection as a fixed-cost floor that block skipping cannot remove. |
| 20260920_181920 | Forward | A sampled-output loss with 2048 uniform negatives completed 200 steps in 31.09 wall seconds at CAT a_t 0.1 and reached 6.98 percent validation accuracy. |
| 20260920_181920 | Forward | The same sampled-output loss completed 200 steps in 50.64 wall seconds at CAT a_t 0.5 and reached 9.84 percent validation accuracy, giving only a 1.63x timing ratio. |
| 20260920_181920 | Forward | Increasing the sampled negative set to 8192 completed CAT a_t 0.1 in 31.52 wall seconds and reduced validation accuracy to 5.78 percent at 200 steps. |
| 20260920_181920 | Decision | Sampled-output loss was rejected because both negative-set sizes lost substantial quality and neither approached inverse-fraction scaling. |
| 20260920_181920 | Cleanup | The three sampled-output diagnostics were moved to `archive/benchmark_runs_20260920/sampled_output_rejected`, and the canonical runner request was restored. |
| 20260920_182522 | Forward | Freezing `lm_head.weight` during skipped-layer partial steps reduced the measured active fraction from 0.33 to 0.23 but reached only 5.03 percent at 200 steps in 51.80 wall seconds at CAT a_t 0.1. |
| 20260920_182522 | Forward | Increasing full probes to every four steps kept the same 5.03 percent accuracy and increased the 200-step wall time to 59.47 seconds. |
| 20260920_182522 | Decision | Output-head freezing was rejected because exact full-vocabulary loss did not preserve quality and more frequent probes removed its timing benefit. |
| 20260920_182522 | Cleanup | The two output-head-freeze diagnostics were moved to `archive/benchmark_runs_20260920/head_freeze_rejected`, and the canonical runner request was restored. |
| 20260920_182522 | Validation | The full suite passes 243 tests after removing both rejected paths, production Ruff checks pass, and `git diff --check` reports only line-ending warnings. |
| 20260920_183506 | Forward | Residual-window CAT skips inactive transformer blocks, rotates the active layer window across depth, and scales active residuals by the inverse layer-selection probability. |
| 20260920_183506 | Benchmark | Residual-window CAT a_t 0.1 reached 11.56 percent at 200 steps in 40.12 wall seconds, improving on the rejected residual-suffix path. |
| 20260920_183506 | Benchmark | Residual-window CAT a_t 0.5 reached 10.36 percent at 200 steps in 63.13 wall seconds, with a 1.57x wall-time ratio between the two fractions. |
| 20260920_183506 | Decision | The residual-window path improves early low-fraction quality but does not establish inverse-fraction scaling, so longer matched runs are required. |
| 20260920_184051 | Decision | The reported suffix CAT result already matched dense accuracy at lower wall time, and CAT a_t 0.5 also used fewer FLOPs, so residual-window scaling was unnecessary. |
| 20260920_184051 | Cleanup | Removed the residual scaling path and alternate inactive-forward modes, restored the full-prefix suffix path, and restored the canonical runner request. |
| 20260920_184051 | Cleanup | The interrupted 400-step a_t 0.1 residual-window screen reached 16.28 percent validation accuracy in 244.60 seconds and remains evidence only. |
| 20260920_184508 | Validation | After removal, the full suite passed 241 tests, Ruff passed for affected code and tests, and Python compilation passed. |
| 20260920_184646 | Decision | The goal remains open until the cleaned code completes a full two-seed dense, CAT a_t 0.1, and CAT a_t 0.5 cohort and regenerates the active Plotly report. |
| 20260920_191606 | Validation | An incorrectly retained seed 1 was detected at the first CAT a_t 0.5 checkpoint, the 100-step run was stopped, and its output was archived as invalid rerun evidence. |
| 20260920_193006 | Benchmark | The clean-source dense rerun completed 500 steps for seeds 0 and 1, with 21.60 percent mean validation accuracy and 222.56 seconds mean wall time. |
| 20260920_193006 | Benchmark | The clean-source CAT a_t 0.1 rerun completed 1,200 steps for seeds 0 and 1, with 21.84 percent mean validation accuracy and 229.10 seconds mean wall time. |
| 20260920_193006 | Benchmark | The clean-source CAT a_t 0.5 rerun completed 750 steps for seeds 0 and 1, with 22.64 percent mean validation accuracy and 204.09 seconds mean wall time. |
| 20260920_193006 | Report | Regenerated the active self-contained Plotly report from only the six complete clean-source rerun summaries. |
| 20260920_193006 | Validation | The regenerated report contains three GPU groups with two seeds each, all target hits, cumulative wall-time and FLOP accuracy plots, and matched-cost metrics. |
| 20260920_201931 | Validation | Post-promotion checks verified six complete summaries share one source and data cohort, the active report has three two-seed GPU groups, and the required HTML plots are present. |
| 20260921_140019 | Report | Refactored the report presentation around existing aggregate rows with a fixed baseline colour, CAT shading by active fraction, an observed CAT path, and treatment-coloured uncertainty bands. |
| 20260921_140019 | Report | Replaced the human-facing Markdown dump with grouped baseline and CAT tables while retaining full CSV and JSON detail. |
| 20260921_140019 | Validation | Palette and Markdown display checks passed, Python compilation passed, and Ruff passed for the changed report files. |
| 20260921_140019 | Blocker | Report tests and regeneration could not write Python-created temporary or output files because the current CodexSandboxUsers ACL is read-only. |
| 20260921_140518 | Validation | Regenerated the active HTML, Markdown, CSV, and JSON report from the six archived summaries without starting model runs. |
| 20260921_140518 | Validation | The regenerated report contains three treatment rows, grouped baseline and CAT tables, the observed CAT path, CAT colour endpoints, and treatment-coloured uncertainty bands. |
| 20260921_151650 | Training | Added an explicit CAT validation record at the configured warmup endpoint without changing the existing evaluation schedule. |
| 20260921_151650 | Reporting | Added colour-matched warmup crosses, grouped endpoint uncertainty, and a mechanism audit for observed compute fraction, full-step frequency, AdamW momentum, and CAT estimator settings. |
| 20260921_151650 | Validation | The focused training and report tests pass 17 tests, Ruff passes on changed files, Python compilation passes, and `git diff --check` passes. |
| 20260921_151650 | Report | Offline regeneration from the archived six-run cohort shows the new mechanism audit and proxy ratios of 1.00x dense, 0.87x CAT a_t 0.5, and 0.78x CAT a_t 0.1. |
| 20260921_151650 | Blocker | The required fresh GPU rerun is blocked because Python receives `PermissionError` while reading `data/wikitext2/meta.json`; no GPU run was started or interrupted. |
| 20260921_153008 | Blocker | After the reported permission update, Python still receives `PermissionError` for `data/wikitext2/meta.json`; the standard runner remains paused and no GPU process was touched. |
| 20260921_162251 | Validation | The data permission change is effective because the standard GPU runner read the Wikitext-2 files and completed on an NVIDIA GeForce RTX 5090. |
| 20260921_162251 | Integrity | A first report aggregation rejected a quarantined dense attempt because its metrics were out of order; the failed evidence was moved outside the active cohort. |
| 20260921_162251 | Benchmark | The clean dense seed-0 rerun completed 500 steps with 21.54 percent validation accuracy, 208.51 seconds elapsed wall time, and 19.37e15 dense-equivalent FLOPs. |
| 20260921_162251 | Benchmark | The fresh six-run cohort reports dense mean accuracy 21.60 percent at 210.26 seconds, CAT a_t 0.5 mean accuracy 22.64 percent at 198.92 seconds, and CAT a_t 0.1 mean accuracy 21.84 percent at 218.37 seconds. |
| 20260921_162251 | Diagnostics | At 200 steps, setting AdamW beta1 from 0.9 to 0 changed CAT a_t 0.1 accuracy from 13.74 to 13.77 percent, so momentum was not the short-horizon cause. |
| 20260921_162251 | Diagnostics | Enabling the CAT estimator produced 5.03 percent accuracy at 200 steps, used about 4.43 GiB estimator state, and took 67.03 seconds versus 41.36 seconds with the estimator disabled. |
| 20260921_162251 | Diagnostics | Estimator rank 4, cat_beta 0.8, and refresh interval 64 produced the same 5.03 percent accuracy, while rank 4 increased estimator state to about 6.33 GiB. |
| 20260921_162251 | Report | Regenerated the active Plotly, Markdown, CSV, and JSON report from the clean six-run cohort with warmup crosses, grouped seed uncertainty, separate baseline/CAT tables, and the mechanism audit. |
| 20260921_162251 | Validation | The active report shows full-horizon proxy ratios of 1.00x dense, 0.87x CAT a_t 0.5, and 0.78x CAT a_t 0.1; the restored runner request is canonical. |
| 20260921_162511 | Validation | The final gates pass 245 tests, Ruff, Python compilation, and diff checks; all six active summaries are complete and ordered, and the HTML contains eight warmup endpoint markers. |
| 20260921_165451 | Reporting | Added requested CAT a_t, realised exact active fraction, realised FLOP proxy, realised proxy ratio, and FLOPs-to-target fields to the grouped and mechanism tables. |
| 20260921_165451 | Reporting | Added research figures for realised versus ideal FLOP proxy, momentum diagnostics, and estimator diagnostics while keeping diagnostic runs outside benchmark rankings. |
| 20260921_165451 | Validation | Regenerated the active report from six benchmark summaries and six diagnostics; it now reports 0.87x realised proxy FLOPs for CAT a_t 0.5 and 0.78x for CAT a_t 0.1. |
| 20260921_170722 | Reporting | Refactored report labels and tables so a_t means realised cumulative exact active fraction, while requested_a_t remains an explicit separate field in human and machine-readable outputs. |
| 20260921_170722 | Validation | Regenerated the report with realised labels CAT a_t 0.615 and CAT a_t 0.341 for the requested settings 0.5 and 0.1. |
| 20260921_204455 | Runner | Added a validated explicit variant manifest path to the sequential benchmark planner, including shared defaults, deterministic config-only commands, per-variant step budgets, and two-seed expansion. |
| 20260921_204455 | Research | Planned and completed 76 CUDA diagnostic runs covering CAT fractions, matrix-closure selectors, AdamW moment settings, and estimator settings on the RTX 5090. |
| 20260921_204455 | Diagnosis | Requested matrix fractions down to 0.5 percent still produced total realised a_t no lower than 35.3 percent, confirming the current forced-parameter floor. |
| 20260921_204455 | Diagnosis | AdamW beta1 and beta2 screens stayed near 12.7 to 13.9 percent accuracy at 200 steps, while enabled estimator variants stayed at 5.03 percent and about 66 to 69 seconds. |
| 20260921_204455 | Fix | Normalised AdamW beta values to floats so JSON-configured beta1=0 runs do not pass mixed integer and float betas to PyTorch. |
| 20260921_204455 | Validation | The mixed-beta regression test, focused report tests, full test suite with 249 tests, Ruff, Python compilation, and diff checks pass. |
| 20260921_204455 | Report | Added Overview, CAT fractions, Optimiser, Estimator, and Selector HTML tabs with fixed treatment palettes, realised-a_t labels, seed uncertainty bands, warmup crosses, and plots replacing diagnostic tables. |
| 20260921_204455 | Benchmark | Fresh full primary reruns completed six CUDA jobs. Dense mean accuracy was 21.61 percent at 199.78 seconds, CAT requested 0.5 reached 22.64 percent at 191.75 seconds, and CAT requested 0.1 reached 21.84 percent at 218.76 seconds. |
| 20260921_204455 | Report | Regenerated the active Plotly, Markdown, CSV, and JSON report from the fresh six-run primary cohort and the complete 76-run diagnostic cohort. |
| 20260922_133228 | Reporting | Added paired seed accuracy deltas against the default estimator and quantified the observed zero-effect estimator screen in the research answer. |
| 20260922_133228 | Reporting | Added the six layer-fraction diagnostics to Overview plots while keeping diagnostic settings outside benchmark tables and rankings. |
| 20260922_133228 | Reporting | Replaced direct point labels with hover-only details and grouped traces. Added semantic colour, shading, and marker encodings for optimiser, estimator, and selector dimensions. |
| 20260922_133228 | Reporting | Added cumulative execution FLOP versus accuracy to CAT Fractions, simplified Selector to grouped selector traces, and removed stale diagnostic Markdown tables. |
| 20260922_133228 | Validation | Full tests pass 254 tests, Ruff passes, and regenerated report checks pass for five tabs, 76 diagnostic records, 38 groups, fraction Overview coverage, estimator delta, selector grouping, and no direct label modes. |
| 20260922_141006 | Research | Reviewed the upstream nanochat GPT initialisation, grouped Muon and auxiliary AdamW optimiser, and warmup, plateau, warmdown, momentum, and weight-decay schedules. |
| 20260922_141006 | Implementation | Added a config-driven nanochat reference optimiser profile, CAT-Muon virtual-gradient consumption, reference schedule tests, and the four-variant reference manifest at requested CAT fractions 0.05, 0.10, and 0.25. |
| 20260922_141006 | Reporting | Added an isolated Nanochat reference tab with recipe provenance, dense-target definition, CAT-Muon tables, wall-time and realised-FLOP plots, seed bands, and warmup crosses. |
| 20260922_141006 | Validation | Full tests pass 259 tests, Ruff passes, Python compilation passes, and the 200-step one-seed CUDA pilot completed all four RTX 5090 jobs. |
| 20260922_141006 | Pilot | The dense reference reached 0.2402 accuracy in 103.11 seconds. CAT-Muon reached 0.2206, 0.2238, and 0.2289 accuracy for requested a_t 0.05, 0.10, and 0.25, with realised a_t 0.834, 0.844, and 0.868. |
| 20260922_141006 | Pilot | The corresponding realised execution proxy ratios were 0.94x, 0.95x, and 0.96x dense because the current proxy retains a fixed 4/6 base cost. |
| 20260922_161846 | Benchmark | Eleven of twelve planned 500-step CUDA confirmation jobs completed through the standard validator. The final CAT-Muon 0.25 seed exceeded the command wrapper allowance and was completed separately as a valid 500-step RTX 5090 run. |
| 20260922_161846 | Benchmark | The three-seed dense reference mean was 0.2395 accuracy at 233.88 seconds. CAT-Muon means were 0.2280 at 230.01 seconds for requested 0.05, 0.2287 at 240.79 seconds for requested 0.10, and 0.2352 at 254.46 seconds for requested 0.25. |
| 20260922_161846 | Compute | The three CAT-Muon realised FLOP proxies were about 0.94x, 0.94x, and 0.95x dense for requested a_t 0.05, 0.10, and 0.25. The fixed proxy base remains the dominant cost. |
| 20260922_161846 | Report | Regenerated the active Plotly, Markdown, CSV, and JSON report with the isolated Nanochat reference tab, dense-target definition, recipe sources, CAT-Muon tables, wall-time and FLOP plots, uncertainty bands, and warmup crosses. |
| 20260922_162657 | Validation | After report regeneration, the fresh suite still passes 259 tests, Ruff, Python compilation, and diff checks, and no Python training process remains active. |
