# ICML plot rebuild plan

Work type: CAPABILITY.RESEARCH

## Guide review

The authoritative plotting contract is `.codex/ai_space/prompts/PLOTTING_GOAL.md`.
It requires ICML-width vector PDFs, Times-family embedded fonts, exact literal
condition groups, three-seed reductions, resource-aligned quality trajectories,
paired savings against matched references, and audit records containing plotted
values and exact input paths.

The current added ablation PDFs do not meet that contract. They use final-point
summary panels, omit resource-aligned quality, do not show measured speedup,
and their first implementation selected duplicate authored conditions. They are
superseded evidence and must not support a scientific claim.

## Desired result

Produce publication-ready plots for all six vision families. Each family must
use its literal authored conditions only. Budget, selector, rank and compute
comparisons remain separate. No cross-family or cross-condition pooling occurs.

The main four figures follow the guide exactly:

1. Quality at equal recorded cost. Use epoch, FLOPs, wall time and GPU time.
2. Cumulative expenditure and paired savings against the matched dense/native
   reference, using recorded FLOPs, wall time and GPU time.
3. Budget, selector and rank trade-offs in separate panels with final quality,
   final resource and realised activity metrics.
4. Implementation overhead with resource, memory and final quality panels.

The explicit selector investigation is separate from the main speedup claim.
It uses `max_var`, `min_var` and `random_sparse_architectural` only where the
literal family inventory contains all three matched three-seed groups. It has
two one-axis studies. One varies active ratio at fixed rank. The other varies
rank at fixed active ratio. It does not create an un-authored Cartesian grid.

## Ordered implementation

1. Replace the current ad hoc ablation renderer with guide-defined panels.
   Preserve the existing trajectory and paired-savings mechanisms where they
   satisfy the contract. Add resource interpolation over each condition's
   three-seed common support and record the interpolated arrays.
2. Add exact family condition discovery and validation. The group identity must
   retain source role, model, data, optimiser, horizon, warmup, estimator,
   distribution, selector, rank, closure, compute level and active budget.
3. Bind all six vision families to their literal notebook/config inventories.
   Omit incomplete comparisons with an audit reason. Never fill missing arms
   with another family or another selector.
4. Add the max-variance study using existing authored conditions first. Add
   configurations and runs only where the requested matched arm does not exist.
   Use ranks 2, 4, 8, 16 and 32 where literal rank sweeps support them. Use
   active ratios 1%, 5% and 10% only when the authored condition is complete.
5. Render into a fresh staged output. Verify physical dimensions, font
   embedding, raster absence, finite values, exact three-seed groups and audit
   coverage before publishing.
6. Run focused grouping and reduction tests, then the complete plot script
   against `prod_v0/outputs`. Inspect every new family figure at inclusion size.

## Acceptance evidence

- Six family directories have the guide-defined four core PDFs where required
  recorded inputs exist.
- Every speedup claim uses measured wall time, GPU time or FLOPs. No active
  ratio is labelled as a speedup.
- Every quality-cost trajectory uses the three-seed common resource support and
  no extrapolation.
- Every paired saving uses same-seed reference subtraction.
- Max-variance active and rank studies have exact fixed-condition signatures.
- `_audit.json` records paths, seeds, varied fields, fixed fields, units,
  plotted arrays, omissions and PDF checks.
- `prod_v0/outputs` is unchanged except for additive completed result records.
- Independent scientific review remains explicitly outstanding until a human
  reviewer checks the rendered figures.

## Protected scope

Do not delete or overwrite result records. Do not invent missing experiment
conditions. Do not claim an efficiency result from dense diagnostic runs.
Do not expand the plotting inventory with unrelated metrics or families.
