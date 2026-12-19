[CAT home](../../README.md) / [Experiment code](../README.md) / Configurations

# Experiment configurations

Each `experiment.toml` describes a condition. The [notebooks](../notebooks/) specify which paths to execute. A file can exist before a run is complete.

| Directory | Purpose | Files named `experiment.toml` |
| --- | --- | ---: |
| [paper-suite](paper-suite/) | Main experiments and controls | 1,602 |
| [test-suite](test-suite/) | Short runs for implementation checks | 76 |
| [diagnostics](diagnostics/) | Targeted measurements and investigations | 590 |

These are counts of files in this snapshot. [The inventory test](../tests/experiments/test_config_inventory.py) expects an earlier set of 1,419, 76 and 470 respectively, so its count assertion differs from this tree. The [historical run register](../RUN_HISTORY.md) uses an older grouping by condition and seed.

## Read one condition

Open the [linear MNIST configuration](paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/seed0/experiment.toml). Check `[CAT]` for the requested active ratio, warm-up and execution settings. Then follow `[CAT.selector]`, `[CAT.distribution]` and `[CAT.estimator]` to see what is observed, how dependence is modelled and how the remaining gradients are estimated.

The [linear MNIST notebook](../notebooks/use_cases/mnist/linear.ipynb) names this file alongside its dense and sparse controls. The [configuration loader](../src/experiments/config.py) resolves inherited settings. Keep the full path with any reported result, since names can repeat across seeds and workloads.
