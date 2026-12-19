# Plan review: observation efficiency implementation

Verdict: ACCEPT

## Findings

- The revised plan has explicit edit authority and a bounded optimisation scope.
- It preserves the current estimator and experiment semantics.
- It separates profiling, workspace reuse, product reuse, fusion, specialisation, and solver changes into independently reversible slices.
- It defines a primary speed metric, a 10% viability threshold, hard numerical and failure gates, memory limits, and 120-second command limits.
- It requires focused validation after every slice and a full seven-point confirmation sweep at the end.
- It prevents solver changes from being mixed with kernel fusion.

## Simpler alternative

A single fused-kernel rewrite would be shorter, but it would mix memory, numerical, and failure-order risks. The sliced plan is the simpler reviewable route for a native CUDA change.

## Scope and dependency review

The plan changes only CAT observation implementation and focused validation. Workspace and product reuse precede fusion. Specialisation follows generic correctness. Solver changes are last because they carry the highest numerical risk.

## Required changes

None.

## Conclusion

Accepted for implementation under the newly explicit repository-edit authority.
