# Provenance and scope

Source material:

- Andrej Karpathy and nanochat contributors, [nanochat repository](https://github.com/karpathy/nanochat), MIT license. Public `master` source inspected September 12, 2026, principally `nanochat/gpt.py`, `nanochat/optim.py`, and README single-GPU/precision guidance.
- Henry Atkins, *CAT Workbook*, September 2, 2026. User-supplied PDF named `CAT_WorkBook_doc (3)(3).pdf`, 123 pages. The source is a research workbook, not a supplied runnable Python package. Section 12.1.2 describes a historical full-backward-then-mask POC; this implementation is new.

The environment allowed readable GitHub pages but blocked repository archive/clone access, and page extraction did not preserve source indentation. Accordingly, the delivered source is a self-contained adaptation reconstructed from inspected architecture/API/mathematics with explicit changes. **No claim is made that this is a byte-identical upstream checkout or a pinned upstream commit.** A source SHA256 manifest records this delivered repository's own content.

Preserved model features include RoPE convention, QK normalization/scaling, ReLU-squared MLPs, value embeddings/gates, smear/backout, residual scalars and initialization choices. Native SDPA replaces optional remote FlashAttention kernels. Full-context attention is the default; short-window attention is supported with an explicit mask. Model parameters remain FP32 with caller-controlled autocast. Activation checkpointing and checkpointed chunked cross-entropy provide a small-GPU path.

RMS normalization accumulates in FP32 and restores the input activation dtype. This deliberate numerical choice may differ slightly from upstream low-precision reductions. Entirely ignored target batches return a differentiable zero loss. Generation restores the caller's training and inference modes before yielding each token.

The modern Muon matrix update includes MuonEq, Polar Express, Muon+ norm adjustment, NorMuon variance reduction and cautious decay. Its auxiliary group learning rates and training schedule are explicit portable choices, not the upstream speedrun's width-scaled and group-specific recipe. AdamW and SGD use native PyTorch optimizers. Single-device Muon removes distributed sharding and communication.

The deliverable covers pretraining, local corpus preparation, experiments, validation tests and generation from the resulting base model. It does not import upstream chat SFT/RL datasets, chat UI, CORE evaluation assets, pretrained weights or distributed launch scripts. Generation is uncached next-token generation from a base model, not chat instruction tuning. Data, model weights and third-party Python wheels are downloaded/created locally by the user and are not included in the ZIP.

The attached workbook is referenced, not relicensed or redistributed. The MIT license in the repository covers the delivered source adaptations/new code and retains nanochat attribution.

Attached workbook SHA256: `adc94cab0330cdb88ca1f54c65a744fd777fbdf74ccaa0c3cd74039392e118e5`.
