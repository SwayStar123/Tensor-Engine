# MOE-M1 preregistration (written before any script was run; master bbf02df)

## Claim under test (M1, static, unexecuted)

`rules.param_activation` reads the mean gradient's coherent part as one use's. For a route's member stack
(`W_gate` / `W_up` / `W_down`, N blocks, k selected per position) one position's gradient is nonzero on k of N blocks
(RMS over the stack a sqrt(k/N), `ROUTE_BACKWARD_VALUES`). The mean over P positions gives block e at most the fraction
P_e / P ~ k/N of a selected use's block gradient, so the coherent mean's RMS over the stack is at most
sqrt(k/N) x one use's. The engine reads it as one use's: over-read by up to (N/k)^1/2, an exponent error of -1/2
along `experts` (k fixed). `solve._use_sum_stated` states `USE_SUM_NONCANCELLATION` only where a per-example count
grows, so at fixed seq nothing is stated. The init (incoherent) reading is exact.

## Part 0: the bound, numerically (no engine)

Synthetic stack gradients: per position a random k-subset of N blocks; block gradient = c u_e + noise (shared direction
u_e per block, coherence c). Compare RMS(mean over P) / RMS(one use) at c = 1 (coherent) and c = 0 (incoherent),
N in {4, 8, 16, 32, 64}, k = 2, P = 512, 6 seeds.
- Predicted: coherent ratio = sqrt(k/N) (slope -1/2 in N), independent of P; incoherent ratio = P^-1/2 (slope 0 in N).
- Also the exact inequality: for any per-use gradients, ||mean_p g_p||_block_e <= (P_e/P) max_p ||g_p,e||; checked on
  the samples (0 violations expected).
- Fails if the coherent slope is outside -0.5 +- 0.05.

## Part 1: shipped conformance

`validate.conformance(moe_block("sqrt_softplus", shared_act="softplus"), opt, "experts", ratios=(1, 2, 4, 8),
base=MOE_BASE, batch=8, seq=64, seeds=6, gradient_scale="training", step=2)` for opt = SGD and ADAM (the shipped call,
no reimplementation; API names as found in `tensor_engine.validate`; any change forced by the API is recorded in the
report).

Rows read: quantity `param`, names `W_down`, `W_up`, `W_gate` (control rows: `W_shared_up`, `W_shared_down`, `unembed`).
- M1 CONFIRMED: under SGD, each of the three member rows has measured - engine <= -0.25 (`validate.SMALL_SIZES`, the
  route case's allowance), predicted about -0.5 (engine about -1/2, measured about -1), while the control rows stay
  within +-0.25.
- NEGATIVE: all three member rows within +-0.25 of the engine AND the diagnostic below shows the coherent part
  dominates the measured gradient (so the run had power).
- INCONCLUSIVE (reported as such, not as confirmed): rows within +-0.25 but the diagnostic shows the step-2 gradient
  is noise-dominated at these sizes, or rows undetermined / refused by the engine. Refusals and undetermined rows are
  reported verbatim.
- ADAM: reported, not a decision criterion (the param row is the same raw-gradient quantity, so the same gap may show;
  Adam's update does not read it except through eps).

Diagnostic (only to classify power, same model path): the step-2 member gradient's coherent share, from
`torch_model.GraphModel` gradients at two disjoint data draws of the same parameters (cosine between the two mean
gradients; coherent share >= 0.5 counts as "coherent dominates").

No thresholds, seeds, sizes or rows are changed after seeing results; extra runs are labelled exploratory.

## Part 2: route invariance with a selection bias

`Route.invariance` returns `{SCALE}` on the scores of a normalised route without `LOCAL`, also when
`selection_bias` is set. Trace `tests.test_frontend_moe._MoE(variant="nonzero_bias")`, print the route's invariance
kinds, and with `torch_ops.route` show a finite rescale c of the scores (bias fixed) changes the output
(top-k of c s + b re-ranks) while the zero-bias route's output is unchanged.
- CONFIRMED if the kinds on the scores contain SCALE without LOCAL and some c in {0.25, 0.5, 2, 4} changes the biased
  output by more than 1e-6 relative while the unbiased output moves by less than 1e-6.
- NEGATIVE if LOCAL is present, or no tested c changes the output.

## Limits

One model, one base, 6 seeds (the task's setting; the repo's three-seed rule is met). Results are validation of a
static reading, not engine input. Nothing lands; no master push.
