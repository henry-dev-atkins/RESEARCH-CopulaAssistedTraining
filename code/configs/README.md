# Experiment TOMLs

`configs/` contains 1,964 current ordinary, diagnostic, and test experiment TOMLs in the literal inventory.
The active inventory is:

- `paper-suite/`: 1,419 literal paper TOMLs;
- `test-suite/`: 75 shortened conformance TOMLs.
- `diagnostics/`: 470 explicitly non-paper diagnostic TOMLs.
- `validation/`: no active validation TOMLs.

Every active TOML passes the production parser and closed executable-support
validation. Paper TOMLs are explicitly owned by notebook literal lists.

There is no suite index, directory discovery, grid expansion, dependency
scheduler, run registry, or automatic hidden paper collation. Producer and
consumer relationships, such as the CIFAR-10 KD teacher snapshot, are explicit in
notebook code and are passed as exact path/SHA-256 bindings after the producer
completes.

The CIFAR-10 ResNet-18 learning-rate sweep uses the five identity-skip
`residual_block` units for all sparse gradient and parameter closure arms.
The separate natural-component experiments retain eight blocks and ten classifier rows.
