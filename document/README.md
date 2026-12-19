[CAT home](../README.md) / Workbook · [Experiment code](../code/) · [nanochat](../nanochat/)

# CAT workbook

[**Read the PDF**](../CAT_WorkBook_doc.pdf) · Henry Atkins · 14 December 2026 · 130 pages

This is a working research notebook in LaTeX. The preamble collects open questions and revision notes. For the method itself, turn to **page 22**.

## Start with one step

1. **Page 22, Algorithm 1 and Figure 2.** Follow one iteration after warm-up. The selector chooses the active set $A^t$. The model uses the exact gradients there to estimate the remaining entries in $S^t$.
2. **Page 35, §8.5.1.** Work through the Gaussian example. Observe coordinates 1 and 3, estimate coordinate 2, then put the three entries back in order.
3. **Page 23, §6.3.** Check what the estimator knows at each point. It predicts using the previously fitted model. Only exact observations enter the next fit.

![Illustrative Gaussian prediction from two observed coordinates](figures/cat-step.svg)

The [project overview](../README.md) adds numbers to the symbolic example. For a fitted rule $\hat g_2 = 0.5g_1 + 0.25g_3$, the observations $g_1 = 0.8$ and $g_3 = -0.4$ give $\hat g_2 = 0.3$. These values are illustrative.

## Reading guide

| Question | Workbook | LaTeX source |
| --- | --- | --- |
| What do the symbols mean? | §§2–3, pp. 9–12 | [Introduction](introduction.tex) · [Notation](notation_index.tex) |
| Where do copulas enter? | §4.2, p. 14 | [Foundations](foundations.tex) |
| How does CAT relate to other methods? | §5, p. 17 | [Related work](related_work.tex) |
| How do reconstruction error and optimisation error differ? | §7, p. 23 | [Analysis](copula_assisted_training.tex) |
| Which backward operations can be skipped? | §8.3.5, p. 33 | [Implementation](copula_assisted_training.tex) |
| How does the low-rank estimator work? | §8.11.2, p. 46 | [Estimator](copula_assisted_training.tex) |
| Where might prediction fail? | §10, p. 55 | [Limitations](limitations.tex) |
| What other resources could be saved? | §11, p. 56 | [Applications](applications.tex) |
| Where are the assumptions and proofs? | Appendices A–C, pp. 87, 88 and 92 | [Justification](appendix.tex) · [Assumptions](assumptions.tex) · [Proofs](proofs.tex) |

## Experiments by version

[Version 0](experiments_v0.tex) begins on page 60 with an early prototype that masks gradients after backpropagation. [Version 1](experiments_v1.tex) begins on page 68 and studies how predictable held-out gradients are. [Versions 2 and 3](experiments_v2.tex) begin on pages 70 and 72 and discuss execution, controls and resource accounting.

The workbook labels historical results, diagnostics, planned work and hypotheses. A planned experiment can have a configuration before it has a result. For material you can inspect now, see the [experiment figures](../code/plots/) and the [nanochat report guide](../nanochat/docs/VALIDATION.md).

## Build the workbook

[main.tex](main.tex) sets the order of the sections. It uses [references.bib](references.bib), the [CAT schematic](CAT_figure.tex) and the [figure sources](figures/). With a TeX installation that includes the packages in the preamble, including NewTX, run from the repository root.

```bash
cd document
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

This writes `document/main.pdf`. The PDF at the repository root is the dated reading copy.
