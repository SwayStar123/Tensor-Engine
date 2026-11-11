Derive per-tensor position counts, gradient reach and per-use loss normalization from graph structure and primitive rules. A parameter reads the positions its loss gradient reaches, divided by that loss's normalization count.

## Behavior

- Physical position axes establish correspondence through joins; equal total counts cannot certify a position broadcast. Contractions, attention and feature concatenations retain verified layouts.
- Contractions retain physical query/key counts separately from reader restrictions. Causal softmax and sink softmax normalize over min(physical queries, physical keys); explicit contradictory counts refuse. Fixed score-bias tables accept canonical `(batch, queries, keys, *features)` layouts.
- Gradient reach follows selections, stopped gradients and masks. Pairwise objectives average over queries; independent broadcast feature coordinates survive position averaging.
- Automatic rank uses reached outer products and refuses when their finite base count is unproved. Fixed-window convolutions, unfolds and bounded stochastic dropout invalidate that count. Scale refuses zero or unrecorded multipliers with `multiplier gradient support not derived`.
- Block masks derive min(K, Q/r) visible keys under the explicit `nonempty block-mask coverage` premise Q >= 2r and K >= 1. Underived correspondence, coverage and intersections refuse.

## Assumptions and evidence

Transported effective counts assume uniform position covariance. Init gradient means retain their shrinkage under the stated noncancellation premise. These are conditional readings; the Lean composition theorem remains open.

Regressions cover default rectangular causal normalization and its exact zero-score row energy, canonical score biases, skipped convolution gradients with one outer product, deterministic zero multiplier tables, crossed position broadcasts, block coverage and stopped auxiliary paths.

The coupled 14-seed pool W_z graph, including overlap, remains unchecked. Certification refuses with `pool operating-point calibration not derived`. The isolated uniform Gaussian primitive's exact chi-square null/power test does not calibrate this coupled graph.

## Verification

Final cloud suites, regenerated formal artifacts and behavior goldens, and the Windows reference execution-golden check are pending. No runtime verification is claimed. Execution-golden regeneration belongs to the Windows reference owner. Final source and generated diffs require independent review before merge.
