# F200-V33 preregistration (todo O30): joint_router's sharp-softmax change under Adam

Frozen before any measurement on this branch (master bbf02df).

## Quantity
F = N rms(dp) / rms(ds) for `tests/joint_router.joint_router()` (N = members = 32 fixed), ds / dp the logits' and
weights' change after one Adam step on `validate.measure`'s path (GraphModel, `_measuring_param_groups`, base lr 1e-3,
`mean_loss`), exactly as `experiments/softmax_change_audit.measured` but at source widths 64..2048
(ratios 2, 4, ..., 64 over base 32), 3 seeds (0, 1, 2). Statistic: per seed, the least-squares slope of log F
against log width; mean over seeds. Primary window: widths 64, 128, 256 (the sharp end). Secondary: each adjacent
pair's local slope and the full 64..2048 fit.

Arms (2 x 2): objective {CE (shipped `joint_router`), value (same graph, loss `Objective("value", "sum", "mean",
"mean")`: linear in p, cotangent R^T 1 independent of p)} x step {whole (every group), own (W_logits alone)}.

## Predictions (frozen)
- **E, engine / conditional model:** every arm's slope equals the conditional model's (`change_factor_slope`,
  cotangent independent of p; about -1/3 over a 4x span at the sharp end, flattening toward 0 as the logits shrink
  like width^-1/2). The model curve is computed at the same widths before the measurement is read.
- **H, p-dependent cotangent:** CE readout through the peaked softmax makes the cotangent shrink with the peak p,
  so CE arms read about -1/2 at the sharp end; the value arms (cotangent independent of p) read E's -1/3.
- Control: the value arms must agree with E under both hypotheses; if they do not, the control fails and neither
  is supported by this run.

## Decision rule
A prediction is consistent when |measured - predicted| <= max(2 SE_seed, 0.05). H is supported iff CE-whole fits H
and not E while value-whole fits E. If CE-own fits E (as 2026-12-01 found at ratios 1,2,4) while CE-whole does not,
the cotangent is not the mechanism: the gap lives in the propagated part (the logits' input changing), which this
run then isolates by the whole-minus-own share of ds and its correlation with p.
