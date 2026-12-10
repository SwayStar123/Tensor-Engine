# Compute, don't prove: plan (lead)

Question: can each Stated "limit quantity nonzero / non-cancelling" premise become a decided check by computing the
infinite-width limit quantity with certified (interval) error bounds at the user's constants, at k <= 3?

Sources: `tensor_engine/assumptions.py`, `onset.py`, `tp/`, `softmax_moments.py`, `formal/TensorEngine/Core/` (origin/master);
`results/specs/p450_followups_v3.md`, `results/pro_answers/P450*`, `P452*`, `results/audits/*`,
`results/research/generic_dichotomy/`, `onset_open_problems/`, `trained_clt_release/` (origin/pro-answers);
`results/research/generic_dichotomy_r2/` (local, round 2 running).

## Lead's audit (2026-12-10)

- Premises named: READOUT_COHERENCE_GENERIC (assumptions.py ~580), SUMMED_BACKWARD_NONCANCELLATION (~702),
  MOMENTUM_NONCANCELLATION (~1240), PRODUCT_CHANGE_MOMENTS (~1246), NONCANCELLING_CHANGE_TERMS (~2134),
  TRAINED_ALIGNMENT (`onset.py` ~62), INIT_NONATOMIC (spec v3 only, not on master).
- The dichotomy referee (§4) already says: "certify by a C2 enclosure at c0 itself, which needs no dichotomy". This
  research tests that route at scale.
- `tp/` is Monte Carlo over particles (Z-hat by conditioning, Z-dot by Stein regression in-sample, Adam outer maps by a
  fixed coordinate sample); a validation tool, never an input, no error bounds. Its parity bookkeeping gives exact zeros
  structurally (a D1-type certificate). `softmax_moments.py` (#681) is the one certified quadrature: trapezoid on a
  strip with Trefethen-Weideman bounds, float64 roundoff budgeted, not checked in Lean.
- Several premises are not pure "fixed-k scalar != 0": uniformity in B, P, uses, depth (SUMMED_BACKWARD, PRODUCT_CHANGE),
  signs (NONCANCELLING_CHANGE_TERMS), k(n) (TRAINED_ALIGNMENT), data-event masses (INIT_NONATOMIC). Expect a split.

## Work split (10 Sonnet workers)

| W | Target | File |
|---|---|---|
| I1 | inventory: READOUT_COHERENCE(_GENERIC), SUMMED_BACKWARD_NONCANCELLATION, PRODUCT_CHANGE_MOMENTS, NONCANCELLING_CHANGE_TERMS | I1_inventory_a.md |
| I2 | inventory: MOMENTUM_NONCANCELLATION, TRAINED_ALIGNMENT, INIT_NONATOMIC, spec v3's new premises | I2_inventory_b.md |
| M | certified-enclosure methods, dimension growth, exact-zero problem | M_methods.md |
| T | `tp/` and verified-core audit: what exists, what is missing, Lean as certificate checker | T_tp_core.md |
| D | the data obstruction: options (a)(b)(c), fixed vs fresh batch, P452 T3 lift, theory-only | D_data.md |
| X | adversarial: premises where computation cannot work | X_obstructions.md |
| A1 | core design, attempt 1 (wave 2), incl. cost per release model | A1_design.md |
| A2 | core design, attempt 2, independent (wave 2) | A2_design.md |
| R1 | adversarial referee of the RESULT draft + all files | R1_referee.md |
| R2 | cold referee: RESULT draft only | R2_cold.md |

## Status log
- 2026-12-10: wave 1 (I1, I2, M, T, D, X) dispatched.
- 2026-12-10: wave 1 back (I1, I2, M, T, D, X). Coordinator: dichotomy round 2 finished (`../generic_dichotomy_r2/RESULT.md`,
  unrefereed): its 3(b) (E2: no data away from c0 certifies N(c0); value at c0 + bound (R, M) gives a zero-free radius;
  factor rule FP) is the soundness core; its §4 cells and §5 premise map are used, not redone.
- Lead's synthesis after wave 1: every premise splits into (L) a fixed-(k, B, P, L, c, data) limit scalar != 0, computable
  in principle, and (U) uniformity / sign over growing axes / k(n) / persistence / finite-width rate, not computable.
  Open design question: dimension at step >= 2 is ~ the token count B*P of the update batches (feature learning couples
  every token's gradient into every coordinate), so release-scale B*P looks infeasible for deterministic intervals.
- 2026-12-10: wave 2 (A1, A2 designs, independent) dispatched.
- 2026-12-10: A1, A2 back; RESULT draft written; R1 (adversarial) and R2 (cold) dispatched.
- 2026-12-10: R1, R2 back; all must-fix accepted; RESULT revised (class reduction added as open route, WB repaired, pair types corrected, reach corrected).
- 2026-12-10: RESULT revised and trimmed under 300 lines; done.
