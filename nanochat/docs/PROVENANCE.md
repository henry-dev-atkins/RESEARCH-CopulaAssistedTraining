[CAT home](../../README.md) / [nanochat](../README.md) / Provenance

# Sources and adaptations

## nanochat

The model and optimiser draw on [nanochat](https://github.com/karpathy/nanochat) by Andrej Karpathy and contributors. The original implementation notes record a review of the upstream `master` branch on 12 September 2026. They identify [gpt.py](https://github.com/karpathy/nanochat/blob/master/nanochat/gpt.py) and [optim.py](https://github.com/karpathy/nanochat/blob/master/nanochat/optim.py) without a pinned upstream revision.

The [upstream MIT notice](../LICENSE.nanochat) applies to the upstream material. See the [original licence](https://github.com/karpathy/nanochat/blob/master/LICENSE).

The [local GPT implementation](../nanochat/gpt.py) retains rotary position embeddings, query and key normalisation, squared ReLU, value embeddings, gates and residual scaling. It uses PyTorch scaled dot-product attention, FP32 parameters, optional activation checkpointing and chunked cross-entropy.

The [local optimiser](../nanochat/optim.py) implements Muon on a single device with an auxiliary AdamW group. The learning rates and schedules are configurable. This repository focuses on pretraining and evaluation on a single device. Upstream chat training, serving, distributed execution and leaderboard recipes are outside its scope.

## CAT

The Gaussian implementation was developed from Henry Atkins’s *CAT Workbook*. The original notes cite a 123-page version dated 2 September 2026. Its recorded SHA-256 digest is `adc94cab0330cdb88ca1f54c65a744fd777fbdf74ccaa0c3cd74039392e118e5`.

The [workbook in this repository](../../CAT_WorkBook_doc.pdf) is the 130-page version dated 14 December 2026. The [method notes](METHOD.md) use its page numbers and describe the streaming low-rank approximation implemented in [the controller](../nanochat/cat.py).

The [general CAT suite](../../code/) and the nanochat controller have separate implementations, environments and experiment settings.
