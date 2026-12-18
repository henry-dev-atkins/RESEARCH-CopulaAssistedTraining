# CAT research repository

This repository implements the notebook-led CAT v1.8 research pipeline. CAT
mathematics lives under `src/cat`; ordinary
execution and evidence handling live under `src/experiments`; notebooks name
the literal TOMLs they execute and own their output directories.

The repository deliberately has no suite registry, root `run.py`, run-ID
service, retry manager, resume path, directory-discovery executor, or general
monitoring framework.

## Current aligned inventory

The current literal inventory contains 1,979 experiment TOMLs under `configs/`:

- 1,419 paper-suite TOMLs.
- 75 shortened test-suite TOMLs.
- 485 diagnostic TOMLs.
- 0 validation TOMLs.

The literal inventory is the active execution scope.
Other config files are outside the current condition inventory.

`src/experiments/runner.py` owns the literal 279-cell SPEC section 6.12 support table:
21 claim-bearing cells, 38 diagnostic cells, and 220 excluded cells using only
the closed reason codes. Graph-sensitive support is resolved only after a
workload has constructed and validated its factual graph, parameter map,
dropout sites, optimiser semantics, allocation sites, and operation census.

## Diagnostic identity and conformance

The authorised Option-D SPEC resolution keeps `mnist_linear_v3` as the support
family and distinguishes the two closed diagnostics with
`diagnostic.kind = "linear_mnist_temporal_fill"` or
`"linear_mnist_history"`; the support matrix remains exactly 279 cells.

The six CAT-disabled sparse application surfaces are executable and have
explicit signatures. Direct known-answer and lifecycle tests cover empirical
margins, Student-t copulas, fixed depth-two vines, vine-d8 truth/schedules and
MNIST49 pooling, lifting, coordinate maps, budgets and selected-gradient parity.
The lightweight analytic VQC diagnostic is functional but cannot satisfy a paper
VQC protocol.

The CPU-safe repository suite uses explicit skips for target CUDA execution,
prepared CIFAR data, and the optional Hugging Face `datasets` runtime. These
skips are capability gates. They are not fallback execution. Use `uv run pytest`
for the current source check result.

## Target-machine qualification

`GPU_env/` is the sole active authority for native-build, ordinary preflight,
NCU, and NSYS operational inputs. The repository commits non-runnable
`*.example` shapes and closed qualification tasks. It does **not** fabricate a
GPU UUID, clocks, power limit, NCU metric vector, or qualification report.

On the actual pinned host, run the direct qualification and optional profiler
commands documented in `GPU_env/README.md`. Ordinary preflight fails before
result reservation when required inputs are absent or malformed. Passing
CPU-safe tests establishes repository/source alignment. It does not prove
target RTX 5090/SM120 performance qualification.

## Start here

1. Install the pinned environment with `uv sync --extra test`.
2. Prepare datasets and immutable prerequisites with
   `uv run python scripts/prep_data.py --help`.
3. Generate and verify target-host operational evidence with
   `uv run python scripts/qualify_gpu.py --help`.
4. Execute one notebook with
   `uv run python scripts/notebook_runner.py notebooks/use_cases/mnist/linear.ipynb`.
5. Run the complete suite with `uv run pytest`.

Every measured TOML launches in a fresh process. Ordinary measurement is the
single execution path. Bounded NCU validation is separate qualification evidence.
Scientific snapshots are immutable evaluation evidence only and are never
restart checkpoints.

## Evidence ownership

Each notebook owns results beneath `outputs/notebooks/<notebook-slug>/`.
Result directories are derived from the source TOML path and complete
resolved-TOML digest. A completed result is reused only when status, provenance,
execution identity, required files, byte lengths, and SHA-256 hashes all match.
Any incomplete, failed, invalid, or mismatching result blocks with an explicit
human-review error; nothing is automatically overwritten, retried, or resumed.


# TODO:

List of global things. 

- We need to programattically check that all functions have docstrings that adhere to our code style.
- English spelling checks. Ctrl+F: `ize`, etc.
- Anywhere we have `validate` we need an explicit review for 'is this actually needed?', 'can we make this clearer'. A blind 'validate' is not very useful and we have loads of them polluting the codebase.
- We seem to hash a lot. Why? The toml paths are unique so we can use that and it'll be way more explainable. Is there another reason why we need them that I misunderstood?
- Can we programattically test for our indentation code-style? We may not, or a solution may be buggy. Not worth lots of work, just if its easy.
- We physically have a lot of code volume, and the implementations seem more complex than I imagined. For example:
   - Workflows are very large files. I expected each dataset to have a getter and a batcher, with nothing else needed. Why so much surrounding logic?
   - Lots of `validation`, `qualification`, all over the place. Lots of error handling throughout rather than early in the programs. 
   - Training step is done through an object (training state) rather than just calling the operations (backward, loss, etc) as is standard. 
   - We do 'comparisons' which is pointless because we can jsut choose which ones to compare within the notebooks, we need no software to handle these, only plotter helpers. 
   - We do `evidence` work throughout, which is wasteful. We shoudl instead do simple: `if config.record X: x.to_json` simpler stuff without the surrounding software BS.
   - We seem to hash everywhere. Pointless. 
   - Metrics shoudl just be functions `get_flops`, `get_federated_bytes`, ... not entire classes and libraries for each one!
   - `QUALITY_METRICS`, `SUMMARY_SCHEMAS`, etc are irrelevant. If a notebook generates an output, we will know in that notebook the available metrics. And even so, we can load 'all' metrics which are in teh output in a structured way as standard, no hardcoding, no fluff, no extra ops. 
   - `derive_seed` -> wasteeful, we provide a seed in config: 0, 1, 2, 3...
- `temporal fill` logic has drifted outside the library and had special treatment. Its just a CAT estimator with time based estimator, nothing fancy, nothing special. It needs merging back in. 
- `graph_scaling` is not clear. What is scaling? Size of graph? I was under the impression that working with differrent sized active sets was a key claim of the general CAT library, and so graph scaling shoudl be a native part of the library with no special logic/code needed for it. Am I right?
- We have two differnt VQC files in cat, when al that is different is parameterisations. 
- we also have dedicated quantum_accounting, which shoudl be jusut part of the metrics etc.
- cat/flops -> metrics!
- dense guard...? software bloat!
- We have cat/diagnostics and src/diagnostics... Wasteful!
- `index_domain` sounds pointless and irrelevant. Why do we need to special case code this? Why is it so large if all we're doing is interleaving sparse vectors efficiently?
- I am getting the feeling that the `GPU_env/` is bloating out and complicating things. What is going on?



## Wishlist:
- We have two runners: 
   - cat
   - diagnostic NCU. 
   We shoudl make it clear that these are alternatives, in file structure. 
   For example: we could have src/cat/run/validate_flop_expressions.py and src/cat/run/runner.py. 

- One linting operation. Merge all lints to ruff. 
- runners output progress bar through global toml list and per through current toml run.





















































# Historical CAT run hierarchy

The grouped register below is a historical presentation. It is not the current
literal configuration inventory. The current inventory is stated above and is
checked by `tests/experiments/test_config_inventory.py`.

**1,541 runs · 553 grouped leaves · 12 fixed columns.**

Seeds are grouped: `×3` means seeds **0, 1 and 2**; `×1` means **seed 0**. Every original run is retained. Columns keep the same order:

Suite → Purpose → Dataset → Use case → Architecture → Distribution → Estimator → Selector → Condition → Compute → Closure → Seed.

The empty header slot before Seed is spacing only, not another hierarchy level.

**One row per grouped run.** Follow each horizontal chain to its seed/reference. A new row appears only at a branch: `┬` opens it, `├` adds a sibling and `└` marks the last sibling. Fields to the left of that branch are inherited; `│` keeps the shared branches visible. Single-child chains stay on the same line.

The three trees use **553 run rows instead of 3,683 tree rows — 85% fewer**, while remaining at most **90 characters wide**, including references. Short labels affect this document only. The hierarchy retains the configuration names and settings of the historical register. Current bounded caps are identified separately below.

A condition such as `10%/001` shows the CAT active ratio and a unique settings key. Different suffixes remain different conditions, even when their percentages match. Full optimiser, learning-rate, warmup, horizon, batch-size and study labels are in the condition key below.

`C271` is the existing configuration reference. `+` means a planned addition; `~` means projected saved corrections; `!` retains the unresolved History-fixture inconsistency. Within a newly drawn path, a connector crossing a column without a label means that field does not apply; later columns do not move. `None` is the actual enabled-CAT closure value, not a skipped field.

| Suite | Grouped leaves | Seeds per leaf | Runs |
|---|---:|---|---:|
| paper-suite | 459 | ×3: 0, 1, 2 | 1,377 |
| diagnostics | 35 | ×3: 0, 1, 2 | 105 |
| test-suite | 59 | ×1: 0 | 59 |
| **Total** | **553** | | **1,541** |

This remains an inventory view, not an execution or conformance claim: 1,434 entries have supplied files and 107 are planned additions. The 60 planned retirements, three superseded samples and ten supported tuples without literal runs remain outside the trees. The companion `RUN_REFERENCE.md` retains their details and all configuration paths.

## Current bounded vision caps

The hierarchy and condition key retain the historical register, including its 32-step caps. The following limited mapping identifies the current `training.max_steps` in these TOMLs. It does not establish configuration validity, execution, CAT correctness, outputs or readiness.

| Row | Historical key | Current configuration | Current cap |
|---|---|---|---:|
| C526 | `10%/228` | `configs/test-suite/linear_mnist/cat_ar0p1_zero_random_gradient_cpp/experiment.toml` | 33 |
| C527 | `10%/228` | `configs/test-suite/linear_mnist/reference_condition/experiment.toml` | 33 |
| C531 | `10%/234` | `configs/test-suite/mnist_convnet/reference_condition/experiment.toml` | 33 |
| C530 | `50%/240` | `configs/test-suite/mnist_convnet/conv_out_channel_reference_condition/experiment.toml` | 33 |
| C514 | `10%/229` | `configs/test-suite/fashion_linear/reference_condition/experiment.toml` | 64 |
| C517 | `10%/229` | `configs/test-suite/fashion_mlp/reference_condition/experiment.toml` | 64 |
| C511 | `10%/235` | `configs/test-suite/fashion_convnet/reference_condition/experiment.toml` | 64 |
| C510 | `50%/241` | `configs/test-suite/fashion_convnet/conv_out_channel_reference_condition/experiment.toml` | 64 |
| C534 | `10%/235` | `configs/test-suite/mnist_mlp/reference_condition/experiment.toml` | 33 |

## Quick key

`C++ / Den / Ten` = native `cpp_kernel` / `dense` / `tensor`. `grad / par / None` = `gradient` / `parameter` / `"None"`. `G+c` = Gaussian with cumulative mean; `G` retains the unqualified Gaussian label. `LR16` = low-rank diagonal, rank 16. `R` = architectural random selector; `r` = flat random selector; `+ / -` = maximum / minimum variance; `C` = cyclic; `F` = fixed diagnostic selector. The suffix after `:` identifies the selection unit; `R:lr` means architectural random selection of linear rows.

<details>
<summary>Full short-label key</summary>

All aliases are scoped to their column. For example, `CNN` in architecture is not a selector unit. The names below expand to the exact labels used in the supplied hierarchy.

### Suite

| Tree label | Full label |
|---|---|
| `Paper` | paper-suite |
| `Diag` | diagnostics |
| `Test` | test-suite |

### Purpose

| Tree label | Full label |
|---|---|
| `Vis` | vision compute |
| `Lang` | language compute |
| `Embed` | embedding traffic |
| `Shots` | quantum shots |
| `Fed` | federated payload |
| `BERT` | full BERT fine-tuning |
| `PEFT` | parameter-efficient tuning |
| `Teach` | teacher production |
| `KD` | knowledge distillation |
| `Samp` | loss-prioritised sampling |
| `GenG` | generated-gradient estimation |
| `NonG` | non-Gaussian estimation |
| `VineQ` | online vine and quantum shots |
| `Snap` | snapshot production |
| `Froz` | frozen held-out estimation |
| `Hist` | online History ablation |
| `Sweep` | fixed hyperparameter sweeps |
| `Fill` | temporal-fill convergence |
| `Graph` | graph arithmetic |
| `Bound` | bounded integration |
| `bTch` | bounded teacher production |
| `bSnap` | bounded snapshot production |
| `bFroz` | bounded frozen estimation |

### Use case

| Tree label | Full label |
|---|---|
| `LinM` | linear_mnist |
| `LinF` | fashion_linear |
| `MLP-F` | fashion_mlp |
| `CNN-M` | mnist_convnet |
| `CNN-F` | fashion_convnet |
| `MLP-M` | mnist_mlp |
| `RN18` | cifar10_resnet18 |
| `Trans` | transformer_wikitext2 |
| `MoE` | moe_wikitext2 |
| `DLRM` | movielens_dlrm |
| `VQC252` | quantum_vqc |
| `VQC120` | synthetic_binary_vqc120 |
| `Fed18` | federated_cifar10_resnet18 |
| `BERT` | bert_glue_full |
| `PEFT` | bert_glue_houlsby_peft |
| `KD` | cifar10_kd |
| `Sample` | cifar10_loss_sampling |
| `SynG` | synthetic_gradient |
| `Vine8` | vine_d8_synthetic |
| `Stu49` | student_mnist49 |
| `Tail` | synthetic_heavy_tail_copula |
| `VineQ` | quantum_vqc_vine_252 |
| `HeldM` | heldout_linear_mnist |
| `Graph` | graph_closed_16expert |

### Dataset / task

| Tree label | Full label |
|---|---|
| `MNIST` | MNIST |
| `FMNST` | Fashion-MNIST |
| `C10` | CIFAR-10 |
| `WT2` | WikiText-2 |
| `ML100` | MovieLens-100K |
| `Moons` | TwoMoonsVQC252 |
| `Syn2D` | Synthetic binary 2D |
| `CoLA` | GLUE CoLA |
| `MRPC` | GLUE MRPC |
| `RTE` | GLUE RTE |
| `SST2` | GLUE SST-2 |
| `Quad` | Quadratic-rank4 updates64 |
| `Var` | Variance-only updates64 |
| `Toepl` | Weak-Toeplitz updates64 |
| `Vine8` | Generated vine updates8 |
| `MN49` | MNIST downsampled to 7x7 |
| `Heavy` | Heavy-tail updates64 |
| `Held` | MNIST: 256 work + 256 holdout |
| `CUDA` | CUDA x,y: batch256 x 64 |

### Architecture / trainable scope

| Tree label | Full label |
|---|---|
| `Lin784` | Linear 784->10 + bias |
| `MLP` | MLP 784->128->64->10; ReLU |
| `CNN` | ConvNet 16/32; head 1568->64->10 |
| `RN18` | CIFAR ResNet18; all trainable |
| `Dec6` | Decoder 6L/256d/8H; FFN1024 |
| `MoE4` | Decoder 6L; MoE layers3/6; 4 experts |
| `MoEall` | Decoder 6L; all-four expert control |
| `DLRM` | DLRM-lite: emb64 + MLP128/64 |
| `VQC252` | VQC252: 6 qubits, 20 layers |
| `VQC120` | VQC120: 6 qubits, 10 layers |
| `BERTft` | BERT-base + head; full fine-tune |
| `Houl64` | Frozen BERT; 24 Houlsby64 + head |
| `RN34` | CIFAR ResNet34; teacher |
| `Vec64` | Trainable FP32 vector theta[64] |
| `Lin8` | Linear 8->1, bias=false; direct update |
| `Lin49` | Linear 49->10 + bias |
| `Lin-fr` | Frozen Linear 784->10 + bias |
| `Exp16` | 16 experts: Linear64->128->64; GELU |

### Compute

| Tree label | Full label |
|---|---|
| `C++` | cpp_kernel |
| `Den` | dense |
| `Ten` | tensor |

### Closure

| Tree label | Full label |
|---|---|
| `grad` | gradient |
| `par` | parameter |
| `None` | "None" |

### Distribution

| Tree label | Full label |
|---|---|
| `G+c` | gaussian_mvn / cumulative |
| `G` | gaussian_mvn |
| `Vine` | vine_copula |
| `tCop` | student_t_copula |

### Estimator

| Tree label | Full label |
|---|---|
| `Zero` | zero |
| `LR16` | lowrank_diagonal [r=16] |
| `LR32` | lowrank_diagonal [r=32] |
| `LR4` | lowrank_diagonal [r=4] |
| `LR8` | lowrank_diagonal [r=8] |
| `LR2` | lowrank_diagonal [r=2] |
| `Law` | known_law_conditional |
| `Wmean` | warmup_historical_mean |
| `Vine` | vine_copula |
| `tCop` | student_t_copula |
| `LR3` | lowrank_diagonal [r=3] |
| `H16` | history_svd_ridge [r=16] |
| `Mean` | cumulative_mean |
| `EMA` | ema |
| `Last` | last_exact |
| `LBack` | max_lookback_mean |

### Selector / unit

| Tree label | Full label |
|---|---|
| `R:lr` | random_sparse_architectural / linear_row |
| `-:lr` | min_var / linear_row |
| `+:lr` | max_var / linear_row |
| `R:cn` | random_sparse_architectural / convnet_natural_component |
| `+:cn` | max_var / convnet_natural_component |
| `-:cn` | min_var / convnet_natural_component |
| `R:rn` | random_sparse_architectural / resnet_natural_component |
| `+:rn` | max_var / resnet_natural_component |
| `-:rn` | min_var / resnet_natural_component |
| `R:co` | random_sparse_architectural / conv_out_channel |
| `R:rb` | random_sparse_architectural / residual_block |
| `R:tr` | random_sparse_architectural / transformer_natural_component |
| `+:tr` | max_var / transformer_natural_component |
| `-:tr` | min_var / transformer_natural_component |
| `R:ex` | random_sparse_architectural / expert |
| `+:ex` | max_var / expert |
| `-:ex` | min_var / expert |
| `R:ah` | random_sparse_architectural / attention_head |
| `R:ff` | random_sparse_architectural / ffn_block |
| `R:em` | random_sparse_architectural / embedding_dimension_tile |
| `R:qp` | random_sparse_architectural / quantum_parameter |
| `R:ad` | random_sparse_architectural / adapter_rank16_block |
| `+:ad` | max_var / adapter_rank16_block |
| `-:ad` | min_var / adapter_rank16_block |
| `r:fp` | random / flat_parameter |
| `+:fp` | max_var / flat_parameter |
| `-:fp` | min_var / flat_parameter |
| `R:v8` | random_sparse_architectural / vine_d8_window |
| `R:vq` | random_sparse_architectural / vqc_vine_window |
| `F:lr` | fixed_linear_row [diagnostic] |
| `C:lr` | cyclic / linear_row |

</details>

## Paper suite

459 run rows; seeds 0, 1 and 2 at each `×3` leaf.

```text
Suite| Aim  | Data | Case  | Arch  | Dist| Est  | Sel | Cond     | Cmp| Clos|  | Seed

Paper┬ Vis──┬ MNIST┬ LinM─── Lin784┬────── Zero── R:lr┬ 10%/001─── C++─ grad──── ×3 C271
     │      │      │               │                  ├ 25%/006─── C++─ grad──── ×3 C273
     │      │      │               │                  ├ 50%/011─── C++─ grad──── ×3 C275
     │      │      │               │                  └ 90%/016─── C++─ grad──── ×3 C277
     │      │      │               ├ G+c─┬ LR16─┬ -:lr─ 10%/001─── C++─ grad──── ×3 C260
     │      │      │               │     │      ├ +:lr─ all/043─── C++─ grad──── ×3 C257
     │      │      │               │     │      └ R:lr┬ 10%/048──┬ C++─ grad┬─── ×3 C261
     │      │      │               │     │            │          │          ├─── ×3 C265
     │      │      │               │     │            │          │          ├─── ×3 C266
     │      │      │               │     │            │          │          └─── ×3 C269
     │      │      │               │     │            │          ├ Den─ grad──── ×3 C267
     │      │      │               │     │            │          └ Ten─ grad──── ×3 C268
     │      │      │               │     │            ├ 25%/053─── C++─ grad──── ×3 C272
     │      │      │               │     │            ├ 50%/058─── C++─ grad──── ×3 C274
     │      │      │               │     │            └ 90%/063─── C++─ grad──── ×3 C276
     │      │      │               │     ├ LR32── R:lr─ 10%/048─── C++─ grad──── ×3 C262
     │      │      │               │     ├ LR4─── R:lr─ 10%/048─── C++─ grad──── ×3 C263
     │      │      │               │     └ LR8─── R:lr─ 10%/048─── C++─ grad──── ×3 C264
     │      │      │               ├─────────────────── cpp/033───────────────── ×3 C255
     │      │      │               └─────────────────── torch/038─────────────── ×3 C256
     │      │      ├ CNN-M── CNN───┬────── Zero── R:cn┬ 10%/003─── C++─ grad──── ×3 C292
     │      │      │               │                  ├ 25%/008─── C++─ grad──── ×3 C294
     │      │      │               │                  ├ 50%/013─── C++─ grad──── ×3 C296
     │      │      │               │                  └ 90%/018─── C++─ grad──── ×3 C298
     │      │      │               ├ G+c─┬ LR16─┬ +:cn┬ 10%/003─── C++─ grad──── ×3 C282
     │      │      │               │     │      │     └ all/045─── C++─ grad──── ×3 C281
     │      │      │               │     │      ├ -:cn─ 10%/003─── C++─ grad──── ×3 C283
     │      │      │               │     │      ├ R:cn┬ 10%/050──┬ C++─ grad┬─── ×3 C284
     │      │      │               │     │      │     │          │          ├─── ×3 C288
     │      │      │               │     │      │     │          │          ├─── ×3 C289
     │      │      │               │     │      │     │          │          └─── ×3 C291
     │      │      │               │     │      │     │          └ Ten─ grad──── ×3 C290
     │      │      │               │     │      │     ├ 25%/055─── C++─ grad──── ×3 C293
     │      │      │               │     │      │     └ 90%/065─── C++─ grad──── ×3 C297
     │      │      │               │     │      └ R:co─ 50%/060─── C++─ grad──── ×3 C295
     │      │      │               │     ├ LR32── R:cn─ 10%/050─── C++─ grad──── ×3 C285
     │      │      │               │     ├ LR4─── R:cn─ 10%/050─── C++─ grad──── ×3 C286
     │      │      │               │     └ LR8─── R:cn─ 10%/050─── C++─ grad──── ×3 C287
     │      │      │               ├─────────────────── cpp/035───────────────── ×3 C279
     │      │      │               └─────────────────── torch/040─────────────── ×3 C280
     │      │      └ MLP-M── MLP───┬────── Zero── R:lr┬ 10%/004─── C++─ grad──── ×3 C312
     │      │                      │                  ├ 25%/009─── C++─ grad──── ×3 C314
     │      │                      │                  ├ 50%/014─── C++─ grad──── ×3 C316
     │      │                      │                  └ 90%/019─── C++─ grad──── ×3 C318
     │      │                      ├ G+c─┬ LR16─┬ +:lr┬ 10%/004─── C++─ grad──── ×3 C302
     │      │                      │     │      │     └ all/046─── C++─ grad──── ×3 C301
     │      │                      │     │      ├ -:lr─ 10%/004─── C++─ grad──── ×3 C303
     │      │                      │     │      └ R:lr┬ 10%/051──┬ C++─ grad┬─── ×3 C304
     │      │                      │     │            │          │          ├─── ×3 C308
     │      │                      │     │            │          │          ├─── ×3 C309
     │      │                      │     │            │          │          └─── ×3 C311
     │      │                      │     │            │          └ Ten─ grad──── ×3 C310
     │      │                      │     │            ├ 25%/056─── C++─ grad──── ×3 C313
     │      │                      │     │            ├ 50%/061─── C++─ grad──── ×3 C315
     │      │                      │     │            └ 90%/066─── C++─ grad──── ×3 C317
     │      │                      │     ├ LR32── R:lr─ 10%/051─── C++─ grad──── ×3 C305
     │      │                      │     ├ LR4─── R:lr─ 10%/051─── C++─ grad──── ×3 C306
     │      │                      │     └ LR8─── R:lr─ 10%/051─── C++─ grad──── ×3 C307
     │      │                      ├─────────────────── cpp/036───────────────── ×3 C299
     │      │                      └─────────────────── torch/041─────────────── ×3 C300
     │      ├ FMNST┬ LinF─── Lin784┬────── Zero── R:lr┬ 10%/002─── C++─ grad──── ×3 C220
     │      │      │               │                  ├ 25%/007─── C++─ grad──── ×3 C222
     │      │      │               │                  ├ 50%/012─── C++─ grad──── ×3 C224
     │      │      │               │                  └ 90%/017─── C++─ grad──── ×3 C226
     │      │      │               ├ G+c─┬ LR16─┬ +:lr┬ 10%/002─── C++─ grad──── ×3 C209
     │      │      │               │     │      │     └ all/044─── C++─ grad──── ×3 C208
     │      │      │               │     │      ├ -:lr─ 10%/002─── C++─ grad──── ×3 C210
     │      │      │               │     │      └ R:lr┬ 10%/049──┬ C++─ grad┬─── ×3 C211
     │      │      │               │     │            │          │          ├─── ×3 C215
     │      │      │               │     │            │          │          ├─── ×3 C216
     │      │      │               │     │            │          │          └─── ×3 C219
     │      │      │               │     │            │          ├ Den─ grad──── ×3 C217
     │      │      │               │     │            │          └ Ten─ grad──── ×3 C218
     │      │      │               │     │            ├ 25%/054─── C++─ grad──── ×3 C221
     │      │      │               │     │            ├ 50%/059─── C++─ grad──── ×3 C223
     │      │      │               │     │            └ 90%/064─── C++─ grad──── ×3 C225
     │      │      │               │     ├ LR32── R:lr─ 10%/049─── C++─ grad──── ×3 C212
     │      │      │               │     ├ LR4─── R:lr─ 10%/049─── C++─ grad──── ×3 C213
     │      │      │               │     └ LR8─── R:lr─ 10%/049─── C++─ grad──── ×3 C214
     │      │      │               ├─────────────────── cpp/034───────────────── ×3 C206
     │      │      │               └─────────────────── torch/039─────────────── ×3 C207
     │      │      ├ MLP-F── MLP───┬────── Zero── R:lr┬ 10%/002─── C++─ grad──── ×3 C240
     │      │      │               │                  ├ 25%/007─── C++─ grad──── ×3 C242
     │      │      │               │                  ├ 50%/012─── C++─ grad──── ×3 C244
     │      │      │               │                  └ 90%/017─── C++─ grad──── ×3 C246
     │      │      │               ├ G+c─┬ LR16─┬ +:lr┬ 10%/002─── C++─ grad──── ×3 C230
     │      │      │               │     │      │     └ all/044─── C++─ grad──── ×3 C229
     │      │      │               │     │      ├ -:lr─ 10%/002─── C++─ grad──── ×3 C231
     │      │      │               │     │      └ R:lr┬ 10%/049──┬ C++─ grad┬─── ×3 C232
     │      │      │               │     │            │          │          ├─── ×3 C236
     │      │      │               │     │            │          │          ├─── ×3 C237
     │      │      │               │     │            │          │          └─── ×3 C239
     │      │      │               │     │            │          └ Ten─ grad──── ×3 C238
     │      │      │               │     │            ├ 25%/054─── C++─ grad──── ×3 C241
     │      │      │               │     │            ├ 50%/059─── C++─ grad──── ×3 C243
     │      │      │               │     │            └ 90%/064─── C++─ grad──── ×3 C245
     │      │      │               │     ├ LR32── R:lr─ 10%/049─── C++─ grad──── ×3 C233
     │      │      │               │     ├ LR4─── R:lr─ 10%/049─── C++─ grad──── ×3 C234
     │      │      │               │     └ LR8─── R:lr─ 10%/049─── C++─ grad──── ×3 C235
     │      │      │               ├─────────────────── cpp/034───────────────── ×3 C227
     │      │      │               └─────────────────── torch/039─────────────── ×3 C228
     │      │      └ CNN-F── CNN───┬────── Zero── R:cn┬ 10%/004─── C++─ grad──── ×3 C199
     │      │                      │                  ├ 25%/009─── C++─ grad──── ×3 C201
     │      │                      │                  ├ 50%/014─── C++─ grad──── ×3 C203
     │      │                      │                  └ 90%/019─── C++─ grad──── ×3 C205
     │      │                      ├ G+c─┬ LR16─┬ +:cn┬ 10%/004─── C++─ grad──── ×3 C189
     │      │                      │     │      │     └ all/046─── C++─ grad──── ×3 C188
     │      │                      │     │      ├ -:cn─ 10%/004─── C++─ grad──── ×3 C190
     │      │                      │     │      ├ R:cn┬ 10%/051──┬ C++─ grad┬─── ×3 C191
     │      │                      │     │      │     │          │          ├─── ×3 C195
     │      │                      │     │      │     │          │          ├─── ×3 C196
     │      │                      │     │      │     │          │          └─── ×3 C198
     │      │                      │     │      │     │          └ Ten─ grad──── ×3 C197
     │      │                      │     │      │     ├ 25%/056─── C++─ grad──── ×3 C200
     │      │                      │     │      │     └ 90%/066─── C++─ grad──── ×3 C204
     │      │                      │     │      └ R:co─ 50%/061─── C++─ grad──── ×3 C202
     │      │                      │     ├ LR32── R:cn─ 10%/051─── C++─ grad──── ×3 C192
     │      │                      │     ├ LR4─── R:cn─ 10%/051─── C++─ grad──── ×3 C193
     │      │                      │     └ LR8─── R:cn─ 10%/051─── C++─ grad──── ×3 C194
     │      │                      ├─────────────────── cpp/036───────────────── ×3 C186
     │      │                      └─────────────────── torch/041─────────────── ×3 C187
     │      └ C10─── RN18─── RN18──┬────── Zero── R:rn┬ 10%/005─── C++─ grad──── ×3 C140
     │                             │                  ├ 25%/010─── C++─ grad──── ×3 C142
     │                             │                  ├ 50%/015─── C++─ grad──── ×3 C144
     │                             │                  ├ 90%/020─── C++─ grad──── ×3 C146
     │                             │                  ├ 10%/021─── C++─ grad──── ×3 C152
     │                             │                  ├ 10%/022─── C++─ grad──── ×3 C158
     │                             │                  ├ 10%/023─── C++─ grad──── ×3 C164
     │                             │                  └ 10%/024─── C++─ grad──── ×3 C170
     │                             ├ G+c─┬ LR16─┬ +:rn┬ 10%/005─── C++─ grad──── ×3 C130
     │                             │     │      │     └ all/047─── C++─ grad──── ×3 C129
     │                             │     │      ├ -:rn─ 10%/005─── C++─ grad──── ×3 C131
     │                             │     │      ├ R:rn┬ 10%/052──┬ C++─ grad┬─── ×3 C132
     │                             │     │      │     │          │          ├─── ×3 C136
     │                             │     │      │     │          │          ├─── ×3 C137
     │                             │     │      │     │          │          └─── ×3 C139
     │                             │     │      │     │          └ Ten─ grad──── ×3 C138
     │                             │     │      │     ├ 25%/057─── C++─ grad──── ×3 C141
     │                             │     │      │     ├ 50%/062─── C++─ grad──── ×3 C143
     │                             │     │      │     ├ 90%/067─── C++─ grad──── ×3 C145
     │                             │     │      │     ├ 10%/068──┬ C++─ grad──── ×3 C149
     │                             │     │      │     │          └ Ten─ grad──── ×3 C150
     │                             │     │      │     ├ 10%/069──┬ C++─ grad──── ×3 C155
     │                             │     │      │     │          └ Ten─ grad──── ×3 C156
     │                             │     │      │     ├ 10%/070──┬ C++─ grad──── ×3 C161
     │                             │     │      │     │          └ Ten─ grad──── ×3 C162
     │                             │     │      │     └ 10%/071──┬ C++─ grad──── ×3 C167
     │                             │     │      │                └ Ten─ grad──── ×3 C168
     │                             │     │      └ R:rb┬ 10%/068─── C++─ par───── ×3 C151
     │                             │     │            ├ 10%/069─── C++─ par───── ×3 C157
     │                             │     │            ├ 10%/070─── C++─ par───── ×3 C163
     │                             │     │            └ 10%/071─── C++─ par───── ×3 C169
     │                             │     ├ LR32── R:rn─ 10%/052─── C++─ grad──── ×3 C133
     │                             │     ├ LR4─── R:rn─ 10%/052─── C++─ grad──── ×3 C134
     │                             │     └ LR8─── R:rn─ 10%/052─── C++─ grad──── ×3 C135
     │                             ├─────────────────── cpp/025───────────────── ×3 C147
     │                             ├─────────────────── cpp/026───────────────── ×3 C153
     │                             ├─────────────────── cpp/027───────────────── ×3 C159
     │                             ├─────────────────── cpp/028───────────────── ×3 C165
     │                             ├─────────────────── torch/029─────────────── ×3 C148
     │                             ├─────────────────── torch/030─────────────── ×3 C154
     │                             ├─────────────────── torch/031─────────────── ×3 C160
     │                             ├─────────────────── torch/032─────────────── ×3 C166
     │                             ├─────────────────── cpp/037───────────────── ×3 C127
     │                             └─────────────────── torch/042─────────────── ×3 C128
     ├ Lang── WT2──┬ Trans── Dec6──┬────── Zero── R:tr┬ 10%/072─── C++─ grad──── ×3 C473
     │             │               │                  ├ 1%/074──── C++─ grad──── ×3 C481
     │             │               │                  ├ 1%/075──── C++─ grad──── ×3 C485
     │             │               │                  └ 1%/076──── C++─ grad──── ×3 C487
     │             │               ├ G+c─┬ LR4──┬ +:tr─ 10%/072─── C++─ grad──── ×3 C458
     │             │               │     │      ├ -:tr─ 10%/072─── C++─ grad──── ×3 C459
     │             │               │     │      ├ R:tr┬ all/089─── C++─ grad──── ×3 C455
     │             │               │     │      │     ├ 1%/090──── C++─ grad──── ×3 C456
     │             │               │     │      │     ├ 5%/091──── C++─ grad──── ×3 C457
     │             │               │     │      │     ├ 10%/092──┬ C++─ grad┬─── ×3 C462
     │             │               │     │      │     │          │          ├─── ×3 C466
     │             │               │     │      │     │          │          ├─── ×3 C467
     │             │               │     │      │     │          │          └─── ×3 C472
     │             │               │     │      │     │          ├ Den─ grad──── ×3 C468
     │             │               │     │      │     │          └ Ten─ grad──── ×3 C469
     │             │               │     │      │     ├ 25%/093─── C++─ grad──── ×3 C474
     │             │               │     │      │     ├ 1%/097──── C++─ grad──── ×3 C480
     │             │               │     │      │     ├ 1%/098──── C++─ grad──── ×3 C484
     │             │               │     │      │     └ 1%/099──── C++─ grad──── ×3 C486
     │             │               │     │      ├ R:ah─ 10%/092──┬ C++─ grad──── ×3 C464
     │             │               │     │      │                └ Ten─ grad──── ×3 C465
     │             │               │     │      └ R:ff─ 10%/092──┬ C++─ par───── ×3 C470
     │             │               │     │                       └ Ten─ par───── ×3 C471
     │             │               │     ├ LR16── R:tr─ 10%/092─── C++─ grad──── ×3 C460
     │             │               │     ├ LR2─── R:tr─ 10%/092─── C++─ grad──── ×3 C461
     │             │               │     └ LR8─── R:tr─ 10%/092─── C++─ grad──── ×3 C463
     │             │               ├─────────────────── cpp/080───────────────── ×3 C476
     │             │               ├─────────────────── cpp/081───────────────── ×3 C478
     │             │               ├─────────────────── cpp/082───────────────── ×3 C482
     │             │               ├─────────────────── torch/083─────────────── ×3 C477
     │             │               ├─────────────────── torch/084─────────────── ×3 C479
     │             │               ├─────────────────── torch/085─────────────── ×3 C483
     │             │               ├─────────────────── cpp/086───────────────── ×3 C453
     │             │               ├─────────────────── cpp/087───────────────── ×3 C475
     │             │               └─────────────────── torch/088─────────────── ×3 C454
     │             └ MoE───┬ MoE4──┬────── Zero── R:ex┬ 50%/073─── C++─ grad──── ×3 C337
     │                     │       │                  ├ 50%/077─── C++─ grad──── ×3 C347
     │                     │       │                  ├ 50%/078─── C++─ grad──── ×3 C351
     │                     │       │                  └ 50%/079─── C++─ grad──── ×3 C353
     │                     │       ├ G+c─┬ LR4──┬ +:ex─ 50%/073─── C++─ grad──── ×3 C324
     │                     │       │     │      ├ -:ex─ 50%/073─── C++─ grad──── ×3 C325
     │                     │       │     │      ├ R:ex┬ all/089─── C++─ grad──── ×3 C322
     │                     │       │     │      │     ├ 25%/093─── C++─ grad──── ×3 C323
     │                     │       │     │      │     ├ 50%/094──┬ C++┬ grad┬─── ×3 C328
     │                     │       │     │      │     │          │    │     ├─── ×3 C332
     │                     │       │     │      │     │          │    │     └─── ×3 C336
     │                     │       │     │      │     │          │    └ par───── ×3 C334
     │                     │       │     │      │     │          └ Ten┬ grad──── ×3 C333
     │                     │       │     │      │     │               └ par───── ×3 C335
     │                     │       │     │      │     ├ 50%/095─── C++─ grad──── ×3 C331
     │                     │       │     │      │     ├ 75%/096──┬ C++┬ grad──── ×3 C338
     │                     │       │     │      │     │          │    └ par───── ×3 C339
     │                     │       │     │      │     │          └ Ten─ par───── ×3 C340
     │                     │       │     │      │     ├ 50%/100─── C++─ grad──── ×3 C346
     │                     │       │     │      │     ├ 50%/101─── C++─ grad──── ×3 C350
     │                     │       │     │      │     └ 50%/102─── C++─ grad──── ×3 C352
     │                     │       │     │      └ R:ah─ 50%/094─── C++─ grad──── ×3 C330
     │                     │       │     ├ LR16── R:ex─ 50%/094─── C++─ grad──── ×3 C326
     │                     │       │     ├ LR2─── R:ex─ 50%/094─── C++─ grad──── ×3 C327
     │                     │       │     └ LR8─── R:ex─ 50%/094─── C++─ grad──── ×3 C329
     │                     │       ├─────────────────── cpp/080───────────────── ×3 C342
     │                     │       ├─────────────────── cpp/081───────────────── ×3 C344
     │                     │       ├─────────────────── cpp/082───────────────── ×3 C348
     │                     │       ├─────────────────── torch/083─────────────── ×3 C343
     │                     │       ├─────────────────── torch/084─────────────── ×3 C345
     │                     │       ├─────────────────── torch/085─────────────── ×3 C349
     │                     │       ├─────────────────── cpp/086───────────────── ×3 C320
     │                     │       ├─────────────────── cpp/087───────────────── ×3 C341
     │                     │       └─────────────────── torch/088─────────────── ×3 C321
     │                     └ MoEall──────────────────── torch/088─────────────── ×3 C319+
     ├ Embed─ ML100─ DLRM─── DLRM──┬────── Zero── R:em─ 25%/103─── Den─ None──── ×3 C357
     │                             ├─────────────────── torch/104─────────────── ×3 C354
     │                             └ G+c── LR16── R:em┬ all/105─── Den─ None──── ×3 C359
     │                                                ├ 12.5%/106─ Den─ None──── ×3 C355
     │                                                ├ 25%/107─── Den─ None──── ×3 C356
     │                                                └ 50%/108─── Den─ None──── ×3 C358
     ├ Shots┬ Moons─ VQC252─ VQC252┬ G──── Zero── R:qp┬ 5%/109──── Den─ grad──── ×3 C362~
     │      │                      │                  └ 10%/110─── Den─ grad──── ×3 C364~
     │      │                      ├─────────────────── full/112──────────────── ×3 C360~
     │      │                      └ G+c── LR16── R:qp┬ all/113─── Den─ grad──── ×3 C365~
     │      │                                         ├ 5%/115──── Den─ grad──── ×3 C361~
     │      │                                         └ 10%/116─── Den─ grad──── ×3 C363~
     │      └ Syn2D─ VQC120─ VQC120┬────── Zero── R:qp┬ 5%/109──── Den─ grad──── ×3 C379
     │                             │                  └ 10%/110─── Den─ grad──── ×3 C381
     │                             ├─────────────────── torch/111─────────────── ×3 C382
     │                             └ G+c── LR16── R:qp┬ all/114─── Den─ grad──── ×3 C377~
     │                                                ├ 5%/115──── Den─ grad──── ×3 C378
     │                                                └ 10%/116─── Den─ grad──── ×3 C380
     ├ Fed─── C10─── Fed18── RN18──┬────── Zero── R:rn┬ 10%/117─── Den─ None──── ×3 C250
     │                             │                  ├ 25%/118─── Den─ None──── ×3 C252
     │                             │                  └ 50%/119─── Den─ None──── ×3 C254
     │                             ├─────────────────── torch/120─────────────── ×3 C247
     │                             └ G+c── LR16── R:rn┬ all/121─── Den─ None──── ×3 C248~
     │                                                ├ 10%/122─── Den─ None──── ×3 C249~
     │                                                ├ 25%/123─── Den─ None──── ×3 C251~
     │                                                └ 50%/124─── Den─ None──── ×3 C253~
     ├ BERT─┬ CoLA── BERT─── BERTft┬────── Zero── R:tr─ 10%/125─── Ten─ grad──── ×3 C040~
     │      │                      ├ G+c── LR2──┬ +:tr─ 10%/126─── Ten─ grad──── ×3 C038~
     │      │                      │            └ R:tr┬ all/129─── Ten─ grad──── ×3 C037~
     │      │                      │                  └ 10%/130─── Ten─ grad──── ×3 C039~
     │      │                      ├─────────────────── torch/127─────────────── ×3 C036~
     │      │                      └─────────────────── torch/128─────────────── ×3 C041~
     │      ├ MRPC── BERT─── BERTft┬────── Zero── R:tr─ 10%/125─── Ten─ grad──── ×3 C046~
     │      │                      ├ G+c── LR2──┬ +:tr─ 10%/126─── Ten─ grad──── ×3 C044~
     │      │                      │            └ R:tr┬ all/129─── Ten─ grad──── ×3 C043~
     │      │                      │                  └ 10%/130─── Ten─ grad──── ×3 C045~
     │      │                      ├─────────────────── torch/127─────────────── ×3 C042~
     │      │                      └─────────────────── torch/128─────────────── ×3 C047~
     │      ├ RTE─── BERT─── BERTft┬────── Zero── R:tr─ 10%/125─── Ten─ grad──── ×3 C052~
     │      │                      ├ G+c── LR2──┬ +:tr─ 10%/126─── Ten─ grad──── ×3 C050~
     │      │                      │            └ R:tr┬ all/129─── Ten─ grad──── ×3 C049~
     │      │                      │                  └ 10%/130─── Ten─ grad──── ×3 C051~
     │      │                      ├─────────────────── torch/127─────────────── ×3 C048~
     │      │                      └─────────────────── torch/128─────────────── ×3 C053~
     │      └ SST2── BERT─── BERTft┬────── Zero── R:tr─ 10%/125─── Ten─ grad──── ×3 C058~
     │                             ├ G+c── LR2──┬ +:tr─ 10%/126─── Ten─ grad──── ×3 C056~
     │                             │            └ R:tr┬ all/129─── Ten─ grad──── ×3 C055~
     │                             │                  └ 10%/130─── Ten─ grad──── ×3 C057~
     │                             ├─────────────────── torch/127─────────────── ×3 C054~
     │                             └─────────────────── torch/128─────────────── ×3 C059~
     ├ PEFT─┬ CoLA── PEFT─── Houl64┬────── Zero── R:ad┬ 10%/125─── Ten─ grad──── ×3 C065~
     │      │                      │                  ├ 25%/131─── Ten─ grad──── ×3 C067~
     │      │                      │                  └ 50%/132─── Ten─ grad──── ×3 C069~
     │      │                      ├ G+c── LR8──┬ +:ad─ 10%/125─── Ten─ grad──── ×3 C062~
     │      │                      │            ├ -:ad─ 10%/125─── Ten─ grad──── ×3 C063~
     │      │                      │            └ R:ad┬ all/133─── Ten─ grad──── ×3 C061~
     │      │                      │                  ├ 10%/130─── Ten─ grad──── ×3 C064~
     │      │                      │                  ├ 25%/134─── Ten─ grad──── ×3 C066~
     │      │                      │                  └ 50%/135─── Ten─ grad──── ×3 C068~
     │      │                      └─────────────────── torch/127─────────────── ×3 C060~
     │      ├ MRPC── PEFT─── Houl64┬────── Zero── R:ad┬ 10%/125─── Ten─ grad──── ×3 C075~
     │      │                      │                  ├ 25%/131─── Ten─ grad──── ×3 C077~
     │      │                      │                  └ 50%/132─── Ten─ grad──── ×3 C079~
     │      │                      ├ G+c── LR8──┬ +:ad─ 10%/125─── Ten─ grad──── ×3 C072~
     │      │                      │            ├ -:ad─ 10%/125─── Ten─ grad──── ×3 C073~
     │      │                      │            └ R:ad┬ all/133─── Ten─ grad──── ×3 C071~
     │      │                      │                  ├ 10%/130─── Ten─ grad──── ×3 C074~
     │      │                      │                  ├ 25%/134─── Ten─ grad──── ×3 C076~
     │      │                      │                  └ 50%/135─── Ten─ grad──── ×3 C078~
     │      │                      └─────────────────── torch/127─────────────── ×3 C070~
     │      ├ RTE─── PEFT─── Houl64┬────── Zero── R:ad┬ 10%/125─── Ten─ grad──── ×3 C085~
     │      │                      │                  ├ 25%/131─── Ten─ grad──── ×3 C087~
     │      │                      │                  └ 50%/132─── Ten─ grad──── ×3 C089~
     │      │                      ├ G+c── LR8──┬ +:ad─ 10%/125─── Ten─ grad──── ×3 C082~
     │      │                      │            ├ -:ad─ 10%/125─── Ten─ grad──── ×3 C083~
     │      │                      │            └ R:ad┬ all/133─── Ten─ grad──── ×3 C081~
     │      │                      │                  ├ 10%/130─── Ten─ grad──── ×3 C084~
     │      │                      │                  ├ 25%/134─── Ten─ grad──── ×3 C086~
     │      │                      │                  └ 50%/135─── Ten─ grad──── ×3 C088~
     │      │                      └─────────────────── torch/127─────────────── ×3 C080~
     │      └ SST2── PEFT─── Houl64┬────── Zero── R:ad┬ 10%/125─── Ten─ grad──── ×3 C095~
     │                             │                  ├ 25%/131─── Ten─ grad──── ×3 C097~
     │                             │                  └ 50%/132─── Ten─ grad──── ×3 C099~
     │                             ├ G+c── LR8──┬ +:ad─ 10%/125─── Ten─ grad──── ×3 C092~
     │                             │            ├ -:ad─ 10%/125─── Ten─ grad──── ×3 C093~
     │                             │            └ R:ad┬ all/133─── Ten─ grad──── ×3 C091~
     │                             │                  ├ 10%/130─── Ten─ grad──── ×3 C094~
     │                             │                  ├ 25%/134─── Ten─ grad──── ×3 C096~
     │                             │                  └ 50%/135─── Ten─ grad──── ×3 C098~
     │                             └─────────────────── torch/127─────────────── ×3 C090~
     ├ Teach─ C10─── KD───── RN34────────────────────── torch/136─────────────── ×3 C114~
     ├ KD──── C10─── KD───── RN18──┬────── Zero── R:rn┬ 10%/137─── C++─ grad──── ×3 C106~
     │                             │                  └ 10%/141─── C++─ grad──── ×3 C112~
     │                             ├ G+c── LR8─── R:rn┬ 10%/138─── C++─ grad──── ×3 C104+
     │                             │                  ├ 10%/142─── C++─ grad──── ×3 C110+
     │                             │                  ├ all/145─── C++─ grad──── ×3 C101~
     │                             │                  ├ 2%/146──── C++─ grad──── ×3 C102~
     │                             │                  ├ 5%/147──── C++─ grad──── ×3 C103~
     │                             │                  ├ 10%/148─── C++─ grad──── ×3 C105~
     │                             │                  ├ all/149─── C++─ grad──── ×3 C109~
     │                             │                  └ 10%/150─── C++─ grad──── ×3 C111~
     │                             ├─────────────────── torch/139─────────────── ×3 C100~
     │                             ├─────────────────── torch/140─────────────── ×3 C107~
     │                             ├─────────────────── torch/143─────────────── ×3 C108~
     │                             └─────────────────── torch/144─────────────── ×3 C113~
     ├ Samp── C10─── Sample─ RN18──┬────── Zero── R:rn┬ 10%/151─── C++─ grad──── ×3 C119~
     │                             │                  └ 10%/159─── C++─ grad──── ×3 C125~
     │                             ├ G+c── LR8─── R:rn┬ 10%/152─── C++─ grad──── ×3 C117+
     │                             │                  ├ all/155─── C++─ grad──── ×3 C116~
     │                             │                  ├ 10%/156─── C++─ grad──── ×3 C118~
     │                             │                  ├ all/157─── C++─ grad──── ×3 C122~
     │                             │                  ├ 10%/158─── C++─ grad──── ×3 C124~
     │                             │                  └ 10%/160─── C++─ grad──── ×3 C123+
     │                             ├─────────────────── torch/153─────────────── ×3 C115~
     │                             ├─────────────────── dAdam/154─────────────── ×3 C120+
     │                             ├─────────────────── torch/161─────────────── ×3 C121~
     │                             └─────────────────── dAdam/162─────────────── ×3 C126+
     ├ GenG─┬ Quad── SynG─── Vec64─┬ G+c─┬ LR16─┬ r:fp┬ all/163─── Den─ None──── ×3 C383
     │      │                      │     │      │     ├ 10%/169─── Den─ None──── ×3 C389~
     │      │                      │     │      │     ├ 10%/170─── Den─ None──── ×3 C391~
     │      │                      │     │      │     ├ 10%/171─── Den─ None──── ×3 C395~
     │      │                      │     │      │     ├ 10%/172─── Den─ None──── ×3 C397~
     │      │                      │     │      │     ├ 10%/173─── Den─ None──── ×3 C399~
     │      │                      │     │      │     ├ 10%/174─── Den─ None──── ×3 C401~
     │      │                      │     │      │     ├ 50%/175─── Den─ None──── ×3 C390~
     │      │                      │     │      │     ├ 50%/176─── Den─ None──── ×3 C392~
     │      │                      │     │      │     ├ 50%/177─── Den─ None──── ×3 C396~
     │      │                      │     │      │     ├ 50%/178─── Den─ None──── ×3 C398~
     │      │                      │     │      │     ├ 50%/179─── Den─ None──── ×3 C400~
     │      │                      │     │      │     └ 50%/180─── Den─ None──── ×3 C402~
     │      │                      │     │      ├ +:fp─ 10%/171─── Den─ None──── ×3 C393
     │      │                      │     │      └ -:fp─ 10%/171─── Den─ None──── ×3 C394
     │      │                      │     ├ Law─── r:fp┬ 10%/164─── Den─ None──── ×3 C387
     │      │                      │     │            └ 50%/166─── Den─ None──── ×3 C388+
     │      │                      │     └ Wmean─ r:fp┬ 10%/165─── Den─ None──── ×3 C385
     │      │                      │                  └ 50%/167─── Den─ None──── ×3 C386+
     │      │                      ├────── Zero── r:fp┬ 10%/165─── Den─ None──── ×3 C403
     │      │                      │                  └ 50%/167─── Den─ None──── ×3 C404+
     │      │                      └─────────────────── full/168──────────────── ×3 C384
     │      ├ Var─── SynG─── Vec64─┬ G+c─┬ LR16─┬ r:fp┬ all/163─── Den─ None──── ×3 C427
     │      │                      │     │      │     ├ 10%/169─── Den─ None──── ×3 C433~
     │      │                      │     │      │     ├ 10%/170─── Den─ None──── ×3 C435~
     │      │                      │     │      │     ├ 10%/171─── Den─ None──── ×3 C439~
     │      │                      │     │      │     ├ 10%/172─── Den─ None──── ×3 C441~
     │      │                      │     │      │     ├ 10%/173─── Den─ None──── ×3 C443~
     │      │                      │     │      │     ├ 10%/174─── Den─ None──── ×3 C445~
     │      │                      │     │      │     ├ 50%/175─── Den─ None──── ×3 C434~
     │      │                      │     │      │     ├ 50%/176─── Den─ None──── ×3 C436~
     │      │                      │     │      │     ├ 50%/177─── Den─ None──── ×3 C440~
     │      │                      │     │      │     ├ 50%/178─── Den─ None──── ×3 C442~
     │      │                      │     │      │     ├ 50%/179─── Den─ None──── ×3 C444~
     │      │                      │     │      │     └ 50%/180─── Den─ None──── ×3 C446~
     │      │                      │     │      ├ +:fp─ 10%/171─── Den─ None──── ×3 C437
     │      │                      │     │      └ -:fp─ 10%/171─── Den─ None──── ×3 C438
     │      │                      │     ├ Law─── r:fp┬ 10%/164─── Den─ None──── ×3 C431
     │      │                      │     │            └ 50%/166─── Den─ None──── ×3 C432+
     │      │                      │     └ Wmean─ r:fp┬ 10%/165─── Den─ None──── ×3 C429
     │      │                      │                  └ 50%/167─── Den─ None──── ×3 C430+
     │      │                      ├────── Zero── r:fp┬ 10%/165─── Den─ None──── ×3 C447
     │      │                      │                  └ 50%/167─── Den─ None──── ×3 C448+
     │      │                      └─────────────────── full/168──────────────── ×3 C428
     │      └ Toepl─ SynG─── Vec64─┬ G+c─┬ LR16─┬ r:fp┬ all/163─── Den─ None──── ×3 C405
     │                             │     │      │     ├ 10%/169─── Den─ None──── ×3 C411~
     │                             │     │      │     ├ 10%/170─── Den─ None──── ×3 C413~
     │                             │     │      │     ├ 10%/171─── Den─ None──── ×3 C417~
     │                             │     │      │     ├ 10%/172─── Den─ None──── ×3 C419~
     │                             │     │      │     ├ 10%/173─── Den─ None──── ×3 C421~
     │                             │     │      │     ├ 10%/174─── Den─ None──── ×3 C423~
     │                             │     │      │     ├ 50%/175─── Den─ None──── ×3 C412~
     │                             │     │      │     ├ 50%/176─── Den─ None──── ×3 C414~
     │                             │     │      │     ├ 50%/177─── Den─ None──── ×3 C418~
     │                             │     │      │     ├ 50%/178─── Den─ None──── ×3 C420~
     │                             │     │      │     ├ 50%/179─── Den─ None──── ×3 C422~
     │                             │     │      │     └ 50%/180─── Den─ None──── ×3 C424~
     │                             │     │      ├ +:fp─ 10%/171─── Den─ None──── ×3 C415
     │                             │     │      └ -:fp─ 10%/171─── Den─ None──── ×3 C416
     │                             │     ├ Law─── r:fp┬ 10%/164─── Den─ None──── ×3 C409
     │                             │     │            └ 50%/166─── Den─ None──── ×3 C410+
     │                             │     └ Wmean─ r:fp┬ 10%/165─── Den─ None──── ×3 C407
     │                             │                  └ 50%/167─── Den─ None──── ×3 C408+
     │                             ├────── Zero── r:fp┬ 10%/165─── Den─ None──── ×3 C425
     │                             │                  └ 50%/167─── Den─ None──── ×3 C426+
     │                             └─────────────────── full/168──────────────── ×3 C406
     ├ NonG─┬ Vine8─ Vine8── Lin8──┬────── Zero── R:v8┬ k2/181──── Den─ None──── ×3 C491
     │      │                      │                  └ k4/182──── Den─ None──── ×3 C494
     │      │                      ├ Vine─ Vine── R:v8┬ k2/181──── Den─ None──── ×3 C490
     │      │                      │                  └ k4/182──── Den─ None──── ×3 C493
     │      │                      ├─────────────────── full/168──────────────── ×3 C488
     │      │                      └ G+c── LR3─── R:v8┬ k2/186──── Den─ None──── ×3 C489
     │      │                                         └ k4/187──── Den─ None──── ×3 C492
     │      ├ MN49── Stu49── Lin49─┬────── Zero── R:lr┬ 10%/183─── C++─ grad──── ×3 C373
     │      │                      │                  └ 50%/184─── C++─ grad──── ×3 C376
     │      │                      ├ tCop─ tCop── R:lr┬ 10%/183─── C++─ grad──── ×3 C372
     │      │                      │                  └ 50%/184─── C++─ grad──── ×3 C375
     │      │                      ├─────────────────── full/185──────────────── ×3 C370
     │      │                      └ G+c── LR16── R:lr┬ 10%/188─── C++─ grad──── ×3 C371
     │      │                                         └ 50%/190─── C++─ grad──── ×3 C374
     │      └ Heavy─ Tail─── Vec64─┬────── Zero── r:fp─ 50%/167─── Den─ None──── ×3 C452~
     │                             ├ tCop─ tCop── r:fp─ 50%/167─── Den─ None──── ×3 C451~
     │                             ├─────────────────── full/168──────────────── ×3 C449
     │                             └ G+c── LR16── r:fp─ 50%/189─── Den─ None──── ×3 C450~
     ├ VineQ─ Moons─ VineQ── VQC252┬────── Zero── R:vq─ 10%/191─── Den─ grad──── ×3 C369~
     │                             ├ Vine─ Vine── R:vq─ 10%/191─── Den─ grad──── ×3 C368~
     │                             ├─────────────────── full/112──────────────── ×3 C366
     │                             └ G+c── LR16── R:vq─ 10%/192─── Den─ grad──── ×3 C367~
     ├ Snap── MNIST─ HeldM── Lin784──────────────────── snap/193──────────────── ×3 C278
     ├ Froz── Held── HeldM── Lin-fr┬────── H16─── F:lr┬ e10/194───────────────── ×3 C183
     │                             │                  ├ e1/195────────────────── ×3 C171
     │                             │                  ├ e2/196────────────────── ×3 C174
     │                             │                  ├ e5/197────────────────── ×3 C177
     │                             │                  └ e9/198────────────────── ×3 C180
     │                             ├────── Zero── F:lr┬ e10/194───────────────── ×3 C185
     │                             │                  ├ e1/195────────────────── ×3 C173
     │                             │                  ├ e2/196────────────────── ×3 C176
     │                             │                  ├ e5/197────────────────── ×3 C179
     │                             │                  └ e9/198────────────────── ×3 C182
     │                             └ G──── LR16── F:lr┬ e10/194───────────────── ×3 C184
     │                                                ├ e1/195────────────────── ×3 C172
     │                                                ├ e2/196────────────────── ×3 C175
     │                                                ├ e5/197────────────────── ×3 C178
     │                                                └ e9/198────────────────── ×3 C181
     └ Hist── MNIST─ LinM─── Lin784┬────── Zero── C:lr─ 10%/199─── Den─ None──── ×3 C270~
                                   └ G+c─┬ H16─── C:lr─ 10%/199─── Den─ None──── ×3 C259~
                                         └ LR16── C:lr─ 10%/199─── Den─ None──── ×3 C258~
```

## Diagnostics

35 run rows; seeds 0, 1 and 2 at each `×3` leaf.

```text
Suite| Aim  | Data | Case  | Arch  | Dist| Est  | Sel | Cond     | Cmp| Clos|  | Seed

Diag─┬ Sweep─ MNIST─ LinM─── Lin784┬ G+c─┬ LR16── R:lr┬ all/200─── Den─ None──── ×3 C017+
     │                             │     │            ├ 10%/201─── Den─ None──── ×3 C018+
     │                             │     │            ├ 10%/202─── Den─ None──── ×3 C019+
     │                             │     │            ├ 10%/203─── Den─ None──── ×3 C020+
     │                             │     │            ├ 10%/204─── Den─ None──── ×3 C021+
     │                             │     │            ├ 5%/205──── Den─ None──── ×3 C012+
     │                             │     │            ├ 10%/206─── Den─ None──── ×3 C013+
     │                             │     │            ├ 25%/207─── Den─ None──── ×3 C014+
     │                             │     │            ├ 50%/208─── Den─ None──── ×3 C015+
     │                             │     │            ├ 10%/048─── Den─ None──── ×3 C022+
     │                             │     │            ├ 10%/209─── Den─ None──── ×3 C026+
     │                             │     │            ├ 10%/210─── Den─ None──── ×3 C027+
     │                             │     │            ├ 10%/211─── Den─ None──── ×3 C028+
     │                             │     │            └ 10%/212─── Den─ None──── ×3 C029+
     │                             │     ├ LR32── R:lr─ 10%/048─── Den─ None──── ×3 C023+
     │                             │     ├ LR4─── R:lr─ 10%/048─── Den─ None──── ×3 C024+
     │                             │     └ LR8─── R:lr─ 10%/048─── Den─ None──── ×3 C025+
     │                             └─────────────────── torch/038─────────────── ×3 C016+
     ├ Fill── MNIST─ LinM─── Lin784┬────── Zero── R:lr─ 10%/001─── Den─ None──── ×3 C035
     │                             └ G+c─┬ Mean── R:lr─ 10%/001─── Den─ None──── ×3 C030
     │                                   ├ EMA─── R:lr─ 10%/001─── Den─ None──── ×3 C031
     │                                   ├ Last── R:lr─ 10%/001─── Den─ None──── ×3 C032
     │                                   ├ LR16── R:lr─ 10%/001─── Den─ None──── ×3 C033
     │                                   └ LBack─ R:lr─ 10%/001─── Den─ None──── ×3 C034
     └ Graph─ CUDA── Graph── Exp16─┬─────────────────── fullB/213─────────────── ×3 C001+
                                   ├─────────────────── graph/214─────────────── ×3 C003
                                   ├─────────────────── graph/215─────────────── ×3 C006
                                   ├─────────────────── graph/216─────────────── ×3 C005
                                   ├─────────────────── graph/217─────────────── ×3 C004
                                   ├─────────────────── graph/218─────────────── ×3 C002
                                   ├─────────────────── maskB/219─────────────── ×3 C008
                                   ├─────────────────── maskB/220─────────────── ×3 C011
                                   ├─────────────────── maskB/221─────────────── ×3 C010
                                   ├─────────────────── maskB/222─────────────── ×3 C009
                                   └─────────────────── maskB/223─────────────── ×3 C007
```

## Test suite

59 run rows; seed 0 at each `×1` leaf.

```text
Suite| Aim  | Data | Case  | Arch  | Dist| Est  | Sel | Cond     | Cmp| Clos|  | Seed

Test─┬ Bound┬ Vine8─ Vine8── Lin8─── Vine─ Vine── R:v8─ k4/224──── Den─ None──── ×1 C543~
     │      ├ WT2──┬ Trans── Dec6──┬ G+c── LR4─── R:tr─ 1%/225──── C++─ grad┬─── ×1 C552~
     │      │      │               │                                        └─── ×1 C553~
     │      │      │               ├─────────────────── cpp/245───────────────── ×1 C550~
     │      │      │               └─────────────────── torch/251─────────────── ×1 C551~
     │      │      └ MoE──── MoE4──┬ G+c── LR4─── +:ex─ 50%/239─── C++─ grad┬─── ×1 C537~
     │      │                      │                                        └─── ×1 C538~
     │      │                      ├─────────────────── cpp/245───────────────── ×1 C535~
     │      │                      └─────────────────── torch/251─────────────── ×1 C536~
     │      ├ ML100─ DLRM─── DLRM─── G+c── LR16── R:em─ 12.5%/226─ Den─ None──── ×1 C539
     │      ├ SST2─┬ BERT─── BERTft─ G+c── LR2─── R:tr─ 10%/227─── Ten─ grad──── ×1 C495~
     │      │      └ PEFT─── Houl64─ G+c── LR8─── R:ad─ 10%/227─── Ten─ grad──── ×1 C496~
     │      ├ MNIST┬ LinM─── Lin784┬────── Zero── R:lr─ 10%/228─── C++─ grad──── ×1 C526
     │      │      │               ├ G+c── LR16─┬ +:lr┬ 10%/228─── C++─ grad──── ×1 C527
     │      │      │               │            │     └ 10%/238─── C++─ grad──── ×1 C521~!
     │      │      │               │            └ R:lr┬ all/262─── C++─ grad──── ×1 C524
     │      │      │               │                  └ 10%/263─── C++─ grad──── ×1 C525
     │      │      │               ├─────────────────── cpp/246───────────────── ×1 C522
     │      │      │               └─────────────────── torch/252─────────────── ×1 C523
     │      │      ├ CNN-M── CNN───┬ G+c── LR16─┬ +:cn─ 10%/234─── C++─ grad──── ×1 C531
     │      │      │               │            └ R:co─ 50%/240─── C++─ grad──── ×1 C530
     │      │      │               ├─────────────────── cpp/248───────────────── ×1 C528
     │      │      │               └─────────────────── torch/254─────────────── ×1 C529
     │      │      └ MLP-M── MLP───┬ G+c── LR16── +:lr─ 10%/235─── C++─ grad──── ×1 C534
     │      │                      ├─────────────────── cpp/249───────────────── ×1 C532
     │      │                      └─────────────────── torch/255─────────────── ×1 C533
     │      ├ FMNST┬ LinF─── Lin784┬ G+c── LR16── +:lr─ 10%/229─── C++─ grad──── ×1 C514
     │      │      │               ├─────────────────── cpp/247───────────────── ×1 C512
     │      │      │               └─────────────────── torch/253─────────────── ×1 C513
     │      │      ├ MLP-F── MLP───┬ G+c── LR16── +:lr─ 10%/229─── C++─ grad──── ×1 C517
     │      │      │               ├─────────────────── cpp/247───────────────── ×1 C515
     │      │      │               └─────────────────── torch/253─────────────── ×1 C516
     │      │      └ CNN-F── CNN───┬ G+c── LR16─┬ +:cn─ 10%/235─── C++─ grad──── ×1 C511
     │      │                      │            └ R:co─ 50%/241─── C++─ grad──── ×1 C510
     │      │                      ├─────────────────── cpp/249───────────────── ×1 C508
     │      │                      └─────────────────── torch/255─────────────── ×1 C509
     │      ├ Moons┬ VQC252─ VQC252┬ G+c── LR16── R:qp─ 10%/230─── Den─ grad──── ×1 C545~
     │      │      │               └─────────────────── full/257──────────────── ×1 C544~
     │      │      └ VineQ── VQC252─ Vine─ Vine── R:vq─ 10%/231─── Den─ grad──── ×1 C540~
     │      ├ Syn2D─ VQC120─ VQC120─ G+c── LR16── R:qp─ 10%/230─── Den─ grad──── ×1 C546
     │      ├ Var─── SynG─── Vec64── G+c── LR16── +:fp─ 10%/165─── Den─ None──── ×1 C547
     │      ├ Quad── SynG─── Vec64── G+c── LR16── r:fp─ 10%/232─── Den─ None──── ×1 C548~
     │      ├ Toepl─ SynG─── Vec64── G+c── LR16── r:fp─ 10%/232─── Den─ None──── ×1 C549~
     │      ├ MN49── Stu49── Lin49── tCop─ tCop── R:lr─ 10%/233─── C++─ grad──── ×1 C541~
     │      ├ C10──┬ RN18─── RN18──┬ G+c── LR16── +:rn─ 10%/236─── C++─ grad──── ×1 C507
     │      │      │               ├─────────────────── cpp/250───────────────── ×1 C505
     │      │      │               └─────────────────── torch/256─────────────── ×1 C506
     │      │      ├ Fed18── RN18─── G+c── LR16── R:rn─ 10%/237─── Den─ None──── ×1 C518~
     │      │      ├ KD───── RN18──┬ G+c── LR8─── R:rn─ 10%/242─── C++─ grad──── ×1 C499~
     │      │      │               ├─────────────────── cpp/243───────────────── ×1 C497~
     │      │      │               └─────────────────── torch/244─────────────── ×1 C498~
     │      │      └ Sample─ RN18──┬ G+c── LR8─── R:rn┬ 10%/258─── C++─ grad──── ×1 C504~
     │      │                      │                  └ 10%/261─── C++─ grad──── ×1 C503+
     │      │                      ├─────────────────── cpp/259───────────────── ×1 C501~
     │      │                      └─────────────────── torch/260─────────────── ×1 C502~
     │      └ Heavy─ Tail─── Vec64── tCop─ tCop── r:fp─ 50%/167─── Den─ None──── ×1 C542~
     ├ bTch── C10─── KD───── RN34────────────────────── torch/264─────────────── ×1 C500+
     ├ bSnap─ MNIST─ HeldM── Lin784──────────────────── snap/193──────────────── ×1 C520~
     └ bFroz─ Held── HeldM── Lin-fr─ G──── LR16── F:lr─ e1/195────────────────── ×1 C519
```

## Condition key

<details>
<summary>Expand all 264 condition definitions</summary>

The suffix is a document key, not a new configuration field. The prefix is only an arm hint: percentages are requested CAT active ratios; `all` is CAT all-active; `kN` is an exact active count; `torch`, `cpp`, `full` and `dAdam` name the corresponding control; `snap` is a snapshot producer; `eN` is a frozen epoch; `fullB`, `graph` and `maskB` identify the graph-arithmetic algorithms. Rank, learning-rate, warmup, KD and sampler variants remain distinct through their complete definition.

In the source labels, `rho` is the active ratio, `w` is warmup steps, `E` is epochs, `cap` is a positive maximum-step cap and `B` is batch size. Additional settings and planned changes remain in the source audit under each `C…` reference.

**`10%/001`** — CAT rho=0.1; momentum lr=1; w=32; E=10; B=256.

**`10%/002`** — CAT rho=0.1; sgd lr=0.0001; w=32; E=20; B=256.

**`10%/003`** — CAT rho=0.1; sgd lr=0.05; w=32; E=10; B=256.

**`10%/004`** — CAT rho=0.1; sgd lr=0.05; w=32; E=20; B=256.

**`10%/005`** — CAT rho=0.1; sgd lr=0.1; w=32; E=100; B=512.

**`25%/006`** — CAT rho=0.25; momentum lr=1; w=32; E=10; B=256.

**`25%/007`** — CAT rho=0.25; sgd lr=0.0001; w=32; E=20; B=256.

**`25%/008`** — CAT rho=0.25; sgd lr=0.05; w=32; E=10; B=256.

**`25%/009`** — CAT rho=0.25; sgd lr=0.05; w=32; E=20; B=256.

**`25%/010`** — CAT rho=0.25; sgd lr=0.1; w=32; E=100; B=512.

**`50%/011`** — CAT rho=0.5; momentum lr=1; w=32; E=10; B=256.

**`50%/012`** — CAT rho=0.5; sgd lr=0.0001; w=32; E=20; B=256.

**`50%/013`** — CAT rho=0.5; sgd lr=0.05; w=32; E=10; B=256.

**`50%/014`** — CAT rho=0.5; sgd lr=0.05; w=32; E=20; B=256.

**`50%/015`** — CAT rho=0.5; sgd lr=0.1; w=32; E=100; B=512.

**`90%/016`** — CAT rho=0.9; momentum lr=1; w=32; E=10; B=256.

**`90%/017`** — CAT rho=0.9; sgd lr=0.0001; w=32; E=20; B=256.

**`90%/018`** — CAT rho=0.9; sgd lr=0.05; w=32; E=10; B=256.

**`90%/019`** — CAT rho=0.9; sgd lr=0.05; w=32; E=20; B=256.

**`90%/020`** — CAT rho=0.9; sgd lr=0.1; w=32; E=100; B=512.

**`10%/021`** — LR sweep: CAT rho=0.1; sgd lr=0.001; w=32; E=100; B=512.

**`10%/022`** — LR sweep: CAT rho=0.1; sgd lr=0.01; w=32; E=100; B=512.

**`10%/023`** — LR sweep: CAT rho=0.1; sgd lr=0.1; w=32; E=100; B=512.

**`10%/024`** — LR sweep: CAT rho=0.1; sgd lr=1; w=32; E=100; B=512.

**`cpp/025`** — LR sweep: baseline_cpp; sgd lr=0.001; E=100; B=512.

**`cpp/026`** — LR sweep: baseline_cpp; sgd lr=0.01; E=100; B=512.

**`cpp/027`** — LR sweep: baseline_cpp; sgd lr=0.1; E=100; B=512.

**`cpp/028`** — LR sweep: baseline_cpp; sgd lr=1; E=100; B=512.

**`torch/029`** — LR sweep: baseline_torch; sgd lr=0.001; E=100; B=512.

**`torch/030`** — LR sweep: baseline_torch; sgd lr=0.01; E=100; B=512.

**`torch/031`** — LR sweep: baseline_torch; sgd lr=0.1; E=100; B=512.

**`torch/032`** — LR sweep: baseline_torch; sgd lr=1; E=100; B=512.

**`cpp/033`** — baseline_cpp; momentum lr=1; E=10; B=256.

**`cpp/034`** — baseline_cpp; sgd lr=0.0001; E=20; B=256.

**`cpp/035`** — baseline_cpp; sgd lr=0.05; E=10; B=256.

**`cpp/036`** — baseline_cpp; sgd lr=0.05; E=20; B=256.

**`cpp/037`** — baseline_cpp; sgd lr=0.1; E=100; B=512.

**`torch/038`** — baseline_torch; momentum lr=1; E=10; B=256.

**`torch/039`** — baseline_torch; sgd lr=0.0001; E=20; B=256.

**`torch/040`** — baseline_torch; sgd lr=0.05; E=10; B=256.

**`torch/041`** — baseline_torch; sgd lr=0.05; E=20; B=256.

**`torch/042`** — baseline_torch; sgd lr=0.1; E=100; B=512.

**`all/043`** — rank: CAT all-active; momentum lr=1; w=0; E=10; B=256.

**`all/044`** — rank: CAT all-active; sgd lr=0.0001; w=0; E=20; B=256.

**`all/045`** — rank: CAT all-active; sgd lr=0.05; w=0; E=10; B=256.

**`all/046`** — rank: CAT all-active; sgd lr=0.05; w=0; E=20; B=256.

**`all/047`** — rank: CAT all-active; sgd lr=0.1; w=0; E=100; B=512.

**`10%/048`** — rank: CAT rho=0.1; momentum lr=1; w=32; E=10; B=256.

**`10%/049`** — rank: CAT rho=0.1; sgd lr=0.0001; w=32; E=20; B=256.

**`10%/050`** — rank: CAT rho=0.1; sgd lr=0.05; w=32; E=10; B=256.

**`10%/051`** — rank: CAT rho=0.1; sgd lr=0.05; w=32; E=20; B=256.

**`10%/052`** — rank: CAT rho=0.1; sgd lr=0.1; w=32; E=100; B=512.

**`25%/053`** — rank: CAT rho=0.25; momentum lr=1; w=32; E=10; B=256.

**`25%/054`** — rank: CAT rho=0.25; sgd lr=0.0001; w=32; E=20; B=256.

**`25%/055`** — rank: CAT rho=0.25; sgd lr=0.05; w=32; E=10; B=256.

**`25%/056`** — rank: CAT rho=0.25; sgd lr=0.05; w=32; E=20; B=256.

**`25%/057`** — rank: CAT rho=0.25; sgd lr=0.1; w=32; E=100; B=512.

**`50%/058`** — rank: CAT rho=0.5; momentum lr=1; w=32; E=10; B=256.

**`50%/059`** — rank: CAT rho=0.5; sgd lr=0.0001; w=32; E=20; B=256.

**`50%/060`** — rank: CAT rho=0.5; sgd lr=0.05; w=32; E=10; B=256.

**`50%/061`** — rank: CAT rho=0.5; sgd lr=0.05; w=32; E=20; B=256.

**`50%/062`** — rank: CAT rho=0.5; sgd lr=0.1; w=32; E=100; B=512.

**`90%/063`** — rank: CAT rho=0.9; momentum lr=1; w=32; E=10; B=256.

**`90%/064`** — rank: CAT rho=0.9; sgd lr=0.0001; w=32; E=20; B=256.

**`90%/065`** — rank: CAT rho=0.9; sgd lr=0.05; w=32; E=10; B=256.

**`90%/066`** — rank: CAT rho=0.9; sgd lr=0.05; w=32; E=20; B=256.

**`90%/067`** — rank: CAT rho=0.9; sgd lr=0.1; w=32; E=100; B=512.

**`10%/068`** — rank: LR sweep: CAT rho=0.1; sgd lr=0.001; w=32; E=100; B=512.

**`10%/069`** — rank: LR sweep: CAT rho=0.1; sgd lr=0.01; w=32; E=100; B=512.

**`10%/070`** — rank: LR sweep: CAT rho=0.1; sgd lr=0.1; w=32; E=100; B=512.

**`10%/071`** — rank: LR sweep: CAT rho=0.1; sgd lr=1; w=32; E=100; B=512.

**`10%/072`** — CAT rho=0.1; adamw lr=0.01; w=200; E=100; B=32.

**`50%/073`** — CAT rho=0.5; adamw lr=0.01; w=200; E=100; B=32.

**`1%/074`** — LR sweep: CAT rho=0.01; adamw lr=0.001; w=200; E=100; B=32.

**`1%/075`** — LR sweep: CAT rho=0.01; adamw lr=0.01; w=200; E=100; B=32.

**`1%/076`** — LR sweep: CAT rho=0.01; adamw lr=0.1; w=200; E=100; B=32.

**`50%/077`** — LR sweep: CAT rho=0.5; adamw lr=0.001; w=200; E=100; B=32.

**`50%/078`** — LR sweep: CAT rho=0.5; adamw lr=0.01; w=200; E=100; B=32.

**`50%/079`** — LR sweep: CAT rho=0.5; adamw lr=0.1; w=200; E=100; B=32.

**`cpp/080`** — LR sweep: baseline_cpp; adamw lr=0.0001; E=100; B=32.

**`cpp/081`** — LR sweep: baseline_cpp; adamw lr=0.001; E=100; B=32.

**`cpp/082`** — LR sweep: baseline_cpp; adamw lr=0.01; E=100; B=32.

**`torch/083`** — LR sweep: baseline_torch; adamw lr=0.0001; E=100; B=32.

**`torch/084`** — LR sweep: baseline_torch; adamw lr=0.001; E=100; B=32.

**`torch/085`** — LR sweep: baseline_torch; adamw lr=0.01; E=100; B=32.

**`cpp/086`** — baseline_cpp; adamw lr=0.001; E=100; B=32.

**`cpp/087`** — baseline_cpp; conditional_adam lr=0.01; E=100; B=32.

**`torch/088`** — baseline_torch; adamw lr=0.001; E=100; B=32.

**`all/089`** — rank: CAT all-active; conditional_adam lr=0.01; w=0; E=100; B=32.

**`1%/090`** — rank: CAT rho=0.01; conditional_adam lr=0.01; w=200; E=100; B=32.

**`5%/091`** — rank: CAT rho=0.05; adamw lr=0.01; w=200; E=100; B=32.

**`10%/092`** — rank: CAT rho=0.1; adamw lr=0.01; w=200; E=100; B=32.

**`25%/093`** — rank: CAT rho=0.25; adamw lr=0.01; w=200; E=100; B=32.

**`50%/094`** — rank: CAT rho=0.5; adamw lr=0.01; w=200; E=100; B=32.

**`50%/095`** — rank: CAT rho=0.5; conditional_adam lr=0.01; w=200; E=100; B=32.

**`75%/096`** — rank: CAT rho=0.75; adamw lr=0.01; w=200; E=100; B=32.

**`1%/097`** — rank: LR sweep: CAT rho=0.01; adamw lr=0.001; w=200; E=100; B=32.

**`1%/098`** — rank: LR sweep: CAT rho=0.01; adamw lr=0.01; w=200; E=100; B=32.

**`1%/099`** — rank: LR sweep: CAT rho=0.01; adamw lr=0.1; w=200; E=100; B=32.

**`50%/100`** — rank: LR sweep: CAT rho=0.5; adamw lr=0.001; w=200; E=100; B=32.

**`50%/101`** — rank: LR sweep: CAT rho=0.5; adamw lr=0.01; w=200; E=100; B=32.

**`50%/102`** — rank: LR sweep: CAT rho=0.5; adamw lr=0.1; w=200; E=100; B=32.

**`25%/103`** — CAT rho=0.25; sgd lr=0.001; w=32; E=100; B=256.

**`torch/104`** — baseline_torch; sgd lr=0.001; E=100; B=256.

**`all/105`** — rank: CAT all-active; sgd lr=0.001; w=0; E=100; B=256.

**`12.5%/106`** — rank: CAT rho=0.125; sgd lr=0.001; w=32; E=100; B=256.

**`25%/107`** — rank: CAT rho=0.25; sgd lr=0.001; w=32; E=100; B=256.

**`50%/108`** — rank: CAT rho=0.5; sgd lr=0.001; w=32; E=100; B=256.

**`5%/109`** — CAT rho=0.05; sgd lr=0.01; w=10; E=100; B=32.

**`10%/110`** — CAT rho=0.1; sgd lr=0.01; w=10; E=100; B=32.

**`torch/111`** — baseline_torch; sgd lr=0.01; E=100; B=32.

**`full/112`** — full_control; sgd lr=0.01; E=100; B=32.

**`all/113`** — rank: CAT all-active; sgd lr=0.01; w=0; E=100; B=32.

**`all/114`** — rank: CAT all-active; sgd lr=0.01; w=10; E=100; B=32.

**`5%/115`** — rank: CAT rho=0.05; sgd lr=0.01; w=10; E=100; B=32.

**`10%/116`** — rank: CAT rho=0.1; sgd lr=0.01; w=10; E=100; B=32.

**`10%/117`** — CAT rho=0.1; sgd lr=0.1; w=32; E=100; B=128.

**`25%/118`** — CAT rho=0.25; sgd lr=0.1; w=32; E=100; B=128.

**`50%/119`** — CAT rho=0.5; sgd lr=0.1; w=32; E=100; B=128.

**`torch/120`** — baseline_torch; sgd lr=0.1; E=100; B=128.

**`all/121`** — rank: CAT all-active; sgd lr=0.1; w=0; E=100; B=128.

**`10%/122`** — rank: CAT rho=0.1; sgd lr=0.1; w=32; E=100; B=128.

**`25%/123`** — rank: CAT rho=0.25; sgd lr=0.1; w=32; E=100; B=128.

**`50%/124`** — rank: CAT rho=0.5; sgd lr=0.1; w=32; E=100; B=128.

**`10%/125`** — CAT rho=0.1; adamw lr=0.0002; w=200; E=25; B=192.

**`10%/126`** — CAT rho=0.1; conditional_adam lr=0.0002; w=200; E=25; B=192.

**`torch/127`** — baseline_torch; adamw lr=2e-05; E=25; B=192.

**`torch/128`** — baseline_torch; conditional_adam lr=0.0002; E=25; B=192.

**`all/129`** — rank: CAT all-active; conditional_adam lr=0.0002; w=0; E=25; B=192.

**`10%/130`** — rank: CAT rho=0.1; adamw lr=0.0002; w=200; E=25; B=192.

**`25%/131`** — CAT rho=0.25; adamw lr=0.0002; w=200; E=25; B=192.

**`50%/132`** — CAT rho=0.5; adamw lr=0.0002; w=200; E=25; B=192.

**`all/133`** — rank: CAT all-active; adamw lr=0.0002; w=0; E=25; B=192.

**`25%/134`** — rank: CAT rho=0.25; adamw lr=0.0002; w=200; E=25; B=192.

**`50%/135`** — rank: CAT rho=0.5; adamw lr=0.0002; w=200; E=25; B=192.

**`torch/136`** — baseline_torch; momentum lr=0.1; E=200; B=512.

**`10%/137`** — KD: CAT rho=0.1; adamw lr=0.01; w=200; E=100; B=512.

**`10%/138`** — KD: CAT rho=0.1; conditional_adam lr=0.01; w=200; E=100; B=512.

**`torch/139`** — KD: baseline_torch; adamw lr=0.001; E=100; B=512.

**`torch/140`** — KD: baseline_torch; conditional_adam lr=0.01; E=100; B=512.

**`10%/141`** — no-KD: CAT rho=0.1; adamw lr=0.01; w=200; E=100; B=512.

**`10%/142`** — no-KD: CAT rho=0.1; conditional_adam lr=0.01; w=200; E=100; B=512.

**`torch/143`** — no-KD: baseline_torch; adamw lr=0.001; E=100; B=512.

**`torch/144`** — no-KD: baseline_torch; conditional_adam lr=0.01; E=100; B=512.

**`all/145`** — rank: KD: CAT all-active; conditional_adam lr=0.01; w=0; E=100; B=512.

**`2%/146`** — rank: KD: CAT rho=0.02; conditional_adam lr=0.01; w=200; E=100; B=512.

**`5%/147`** — rank: KD: CAT rho=0.05; conditional_adam lr=0.01; w=200; E=100; B=512.

**`10%/148`** — rank: KD: CAT rho=0.1; adamw lr=0.01; w=200; E=100; B=512.

**`all/149`** — rank: no-KD: CAT all-active; conditional_adam lr=0.01; w=0; E=100; B=512.

**`10%/150`** — rank: no-KD: CAT rho=0.1; adamw lr=0.01; w=200; E=100; B=512.

**`10%/151`** — loss_prioritised: CAT rho=0.1; adamw lr=0.01; w=200; E=100; B=128.

**`10%/152`** — loss_prioritised: CAT rho=0.1; conditional_adam lr=0.01; w=200; E=100; B=128.

**`torch/153`** — loss_prioritised: baseline_torch; adamw lr=0.001; E=100; B=128.

**`dAdam/154`** — loss_prioritised: dense_conditional_adam; conditional_adam lr=0.01; E=100; B=128.

**`all/155`** — rank: loss_prioritised: CAT all-active; conditional_adam lr=0.01; w=0; E=100; B=128.

**`10%/156`** — rank: loss_prioritised: CAT rho=0.1; adamw lr=0.01; w=200; E=100; B=128.

**`all/157`** — rank: uniform: CAT all-active; conditional_adam lr=0.01; w=0; E=100; B=128.

**`10%/158`** — rank: uniform: CAT rho=0.1; adamw lr=0.01; w=200; E=100; B=128.

**`10%/159`** — uniform: CAT rho=0.1; adamw lr=0.01; w=200; E=100; B=128.

**`10%/160`** — uniform: CAT rho=0.1; conditional_adam lr=0.01; w=200; E=100; B=128.

**`torch/161`** — uniform: baseline_torch; adamw lr=0.001; E=100; B=128.

**`dAdam/162`** — uniform: dense_conditional_adam; conditional_adam lr=0.01; E=100; B=128.

**`all/163`** — CAT all-active; sgd lr=0.01; w=0; E=1; cap=2304; B=1.

**`10%/164`** — CAT rho=0.1; sgd lr=0.01; w=0; E=1; cap=2304; B=1.

**`10%/165`** — CAT rho=0.1; sgd lr=0.01; w=256; E=1; cap=2304; B=1.

**`50%/166`** — CAT rho=0.5; sgd lr=0.01; w=0; E=1; cap=2304; B=1.

**`50%/167`** — CAT rho=0.5; sgd lr=0.01; w=256; E=1; cap=2304; B=1.

**`full/168`** — full_control; sgd lr=0.01; E=1; cap=2304; B=1.

**`10%/169`** — warmup: CAT rho=0.1; sgd lr=0.01; w=1024; E=1; cap=2304; B=1.

**`10%/170`** — warmup: CAT rho=0.1; sgd lr=0.01; w=128; E=1; cap=2304; B=1.

**`10%/171`** — warmup: CAT rho=0.1; sgd lr=0.01; w=256; E=1; cap=2304; B=1.

**`10%/172`** — warmup: CAT rho=0.1; sgd lr=0.01; w=32; E=1; cap=2304; B=1.

**`10%/173`** — warmup: CAT rho=0.1; sgd lr=0.01; w=512; E=1; cap=2304; B=1.

**`10%/174`** — warmup: CAT rho=0.1; sgd lr=0.01; w=64; E=1; cap=2304; B=1.

**`50%/175`** — warmup: CAT rho=0.5; sgd lr=0.01; w=1024; E=1; cap=2304; B=1.

**`50%/176`** — warmup: CAT rho=0.5; sgd lr=0.01; w=128; E=1; cap=2304; B=1.

**`50%/177`** — warmup: CAT rho=0.5; sgd lr=0.01; w=256; E=1; cap=2304; B=1.

**`50%/178`** — warmup: CAT rho=0.5; sgd lr=0.01; w=32; E=1; cap=2304; B=1.

**`50%/179`** — warmup: CAT rho=0.5; sgd lr=0.01; w=512; E=1; cap=2304; B=1.

**`50%/180`** — warmup: CAT rho=0.5; sgd lr=0.01; w=64; E=1; cap=2304; B=1.

**`k2/181`** — CAT active_count=2; sgd lr=0.01; w=256; E=1; cap=2304; B=1.

**`k4/182`** — CAT active_count=4; sgd lr=0.01; w=256; E=1; cap=2304; B=1.

**`10%/183`** — CAT rho=0.1; sgd lr=0.05; w=256; E=10; B=256.

**`50%/184`** — CAT rho=0.5; sgd lr=0.05; w=256; E=10; B=256.

**`full/185`** — full_control; sgd lr=0.05; E=10; B=256.

**`k2/186`** — rank: CAT active_count=2; sgd lr=0.01; w=256; E=1; cap=2304; B=1.

**`k4/187`** — rank: CAT active_count=4; sgd lr=0.01; w=256; E=1; cap=2304; B=1.

**`10%/188`** — rank: CAT rho=0.1; sgd lr=0.05; w=256; E=10; B=256.

**`50%/189`** — rank: CAT rho=0.5; sgd lr=0.01; w=256; E=1; cap=2304; B=1.

**`50%/190`** — rank: CAT rho=0.5; sgd lr=0.05; w=256; E=10; B=256.

**`10%/191`** — CAT rho=0.1; sgd lr=0.01; w=256; E=100; B=32.

**`10%/192`** — rank: CAT rho=0.1; sgd lr=0.01; w=256; E=100; B=32.

**`snap/193`** — producer; sgd lr=0.1; E=10; B=256.

**`e10/194`** — frozen epoch=10; ratio=0.1.

**`e1/195`** — frozen epoch=1; ratio=0.1.

**`e2/196`** — frozen epoch=2; ratio=0.1.

**`e5/197`** — frozen epoch=5; ratio=0.1.

**`e9/198`** — frozen epoch=9; ratio=0.1.

**`10%/199`** — CAT rho=0.1; sgd lr=1; w=32; E=10; B=256.

**`all/200`** — CAT all-active; momentum lr=1; w=0; E=10; B=256.

**`10%/201`** — LR sweep: learning_rate: CAT rho=0.1; momentum lr=0.01; w=32; E=10; B=256.

**`10%/202`** — LR sweep: learning_rate: CAT rho=0.1; momentum lr=0.1; w=32; E=10; B=256.

**`10%/203`** — LR sweep: learning_rate: CAT rho=0.1; momentum lr=10; w=32; E=10; B=256.

**`10%/204`** — LR sweep: learning_rate: CAT rho=0.1; momentum lr=1; w=32; E=10; B=256.

**`5%/205`** — active_ratio: CAT rho=0.05; momentum lr=1; w=32; E=10; B=256.

**`10%/206`** — active_ratio: CAT rho=0.1; momentum lr=1; w=32; E=10; B=256.

**`25%/207`** — active_ratio: CAT rho=0.25; momentum lr=1; w=32; E=10; B=256.

**`50%/208`** — active_ratio: CAT rho=0.5; momentum lr=1; w=32; E=10; B=256.

**`10%/209`** — warmup: CAT rho=0.1; momentum lr=1; w=128; E=10; B=256.

**`10%/210`** — warmup: CAT rho=0.1; momentum lr=1; w=2; E=10; B=256.

**`10%/211`** — warmup: CAT rho=0.1; momentum lr=1; w=32; E=10; B=256.

**`10%/212`** — warmup: CAT rho=0.1; momentum lr=1; w=8; E=10; B=256.

**`fullB/213`** — full_backward; fraction=1; steps=2048.

**`graph/214`** — graph_closed; fraction=0.0625; steps=2048.

**`graph/215`** — graph_closed; fraction=0.125; steps=2048.

**`graph/216`** — graph_closed; fraction=0.25; steps=2048.

**`graph/217`** — graph_closed; fraction=0.5; steps=2048.

**`graph/218`** — graph_closed; fraction=1; steps=2048.

**`maskB/219`** — mask_after_backward; fraction=0.0625; steps=2048.

**`maskB/220`** — mask_after_backward; fraction=0.125; steps=2048.

**`maskB/221`** — mask_after_backward; fraction=0.25; steps=2048.

**`maskB/222`** — mask_after_backward; fraction=0.5; steps=2048.

**`maskB/223`** — mask_after_backward; fraction=1; steps=2048.

**`k4/224`** — CAT active_count=4; sgd lr=0.01; w=256; E=1; cap=257; B=1.

**`1%/225`** — CAT rho=0.01; conditional_adam lr=0.01; w=200; E=6; B=32.

**`12.5%/226`** — CAT rho=0.125; sgd lr=0.001; w=32; E=100; B=256.

**`10%/227`** — CAT rho=0.1; adamw lr=0.0002; w=200; E=25; cap=201; B=192.

**`10%/228`** — CAT rho=0.1; momentum lr=1; w=32; E=10; cap=32; B=256.

**`10%/229`** — CAT rho=0.1; sgd lr=0.0001; w=32; E=20; cap=32; B=256.

**`10%/230`** — CAT rho=0.1; sgd lr=0.01; w=10; E=100; cap=2; B=32.

**`10%/231`** — CAT rho=0.1; sgd lr=0.01; w=256; E=100; cap=257; B=32.

**`10%/232`** — CAT rho=0.1; sgd lr=0.01; w=32; E=1; cap=2304; B=1.

**`10%/233`** — CAT rho=0.1; sgd lr=0.05; w=256; E=10; cap=257; B=256.

**`10%/234`** — CAT rho=0.1; sgd lr=0.05; w=32; E=10; cap=32; B=256.

**`10%/235`** — CAT rho=0.1; sgd lr=0.05; w=32; E=20; cap=32; B=256.

**`10%/236`** — CAT rho=0.1; sgd lr=0.1; w=32; E=100; cap=32; B=512.

**`10%/237`** — CAT rho=0.1; sgd lr=0.1; w=32; E=100; cap=4; B=128.

**`10%/238`** — CAT rho=0.1; sgd lr=1; w=32; E=10; cap=33; B=256.

**`50%/239`** — CAT rho=0.5; adamw lr=0.01; w=200; E=6; B=32.

**`50%/240`** — CAT rho=0.5; sgd lr=0.05; w=32; E=10; cap=32; B=256.

**`50%/241`** — CAT rho=0.5; sgd lr=0.05; w=32; E=20; cap=32; B=256.

**`10%/242`** — KD: CAT rho=0.1; conditional_adam lr=0.01; w=200; E=100; cap=201; B=512.

**`cpp/243`** — KD: baseline_cpp; conditional_adam lr=0.01; E=100; cap=2; B=512.

**`torch/244`** — KD: baseline_torch; conditional_adam lr=0.01; E=100; cap=2; B=512.

**`cpp/245`** — baseline_cpp; adamw lr=0.01; E=6; B=32.

**`cpp/246`** — baseline_cpp; momentum lr=1; E=10; cap=32; B=256.

**`cpp/247`** — baseline_cpp; sgd lr=0.0001; E=20; cap=32; B=256.

**`cpp/248`** — baseline_cpp; sgd lr=0.05; E=10; cap=32; B=256.

**`cpp/249`** — baseline_cpp; sgd lr=0.05; E=20; cap=32; B=256.

**`cpp/250`** — baseline_cpp; sgd lr=0.1; E=100; cap=32; B=512.

**`torch/251`** — baseline_torch; adamw lr=0.01; E=6; B=32.

**`torch/252`** — baseline_torch; momentum lr=1; E=10; cap=32; B=256.

**`torch/253`** — baseline_torch; sgd lr=0.0001; E=20; cap=32; B=256.

**`torch/254`** — baseline_torch; sgd lr=0.05; E=10; cap=32; B=256.

**`torch/255`** — baseline_torch; sgd lr=0.05; E=20; cap=32; B=256.

**`torch/256`** — baseline_torch; sgd lr=0.1; E=100; cap=32; B=512.

**`full/257`** — full_control; sgd lr=0.01; E=100; cap=2; B=32.

**`10%/258`** — loss_prioritised: CAT rho=0.1; conditional_adam lr=0.01; w=200; E=100; cap=201; B=128.

**`cpp/259`** — loss_prioritised: baseline_cpp; conditional_adam lr=0.01; E=100; cap=2; B=128.

**`torch/260`** — loss_prioritised: baseline_torch; conditional_adam lr=0.01; E=100; cap=2; B=128.

**`10%/261`** — one full epoch: loss_prioritised: CAT rho=0.1; conditional_adam lr=0.01; w=200; E=1; cap=391; B=128.

**`all/262`** — rank: CAT all-active; momentum lr=1; w=0; E=10; cap=32; B=256.

**`10%/263`** — rank: CAT rho=0.1; momentum lr=1; w=32; E=10; cap=33; B=256.

**`torch/264`** — baseline_torch; momentum lr=0.1; E=1; B=512.

</details>

## References and checks

`RUN_REFERENCE.md` contains one source-path entry per grouped leaf, along with the exclusions and outstanding acceptance notes. `CAT_run_hierarchy_source_audit.md` retains the complete per-configuration settings and saved projection authorities from the supplied package.

Formatting checks independently reconstructed all **553 twelve-column paths** from the reordered trees. After restoring the previous field order, the complete records match the supplied condensed hierarchy, including skipped fields, seed groups, condition IDs, configuration references and status markers. Only their grouping and display order changed in that historical presentation. The unchanged source register expands to **1,541 unique literal paths**. The short-label key, historical condition key, source register and source audit are unchanged. The current bounded cap mapping above identifies later TOML settings separately. These checks validate the historical presentation, not the implementation.
