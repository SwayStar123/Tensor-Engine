# T4 kill test: "a scale-up that cannot blow up" (preregistration)

Target: with every matrix on a norm-constrained manifold, a normalised stream and norm-dual steps,
`lipschitz.certify` at `lipschitz.projected_norms` bounds every step's output change deterministically, at any width
and step, with width exponent 0.

## Protocol (frozen before any training was measured)

- Arms (`arms.py`): `prenorm_mlp_stack(stream="normalized")` (mlp) and `deep_transformer(stream="normalized")`, one
  block, with fixed heads (tf) and heads growing with width (tf_heads); d_model 64 to 2048; float32.
- Optimizer: `Assignment` of `DUAL` to every parameter, matrices on `Stiefel(step="raw")` (measured), `SpectralBall()`
  (bound only, seed 0); vectors (the stream's step gains, QK-norm gains) unconstrained. Base lr 0.02, no schedule.
- Bound (`bound.py`): sum over weight uses of L_s delta_s. L_s: the certificate's constant at norms that hold for
  200 steps (`projected_norms`; an unconstrained vector's norm + 200 delta). delta_s = |multiplier| lr c (1 + kappa):
  c = 1.21 (the Newton-Schulz band's hi) for a spectral block, 1 for lines and the sign; kappa bounds the retraction
  (1 for a spectral block, sqrt(lines) for a column lookup). Inputs: the data's largest RMS; tokens l1 = 1.
  - unconditional: no premise (normalisers at 1/sqrt(eps), eps = 1e-12; head spreads at sqrt(heads)): the certified
    bound the target is about.
  - premised: floors at half and head spreads at twice their values at the first step on the probes. Not certified:
    reported to locate the slack.
- Measured: the max over probe slots of the RMS of one step's output change, every step, three seeds; 200 steps
  (25 at width 2048, ~25 s a step), and the first 25 at every width.
- Predicted width exponent: 0 (the target). The engine's own derivation (`lipschitz_growth`) gives n^0 for mlp and tf
  and up to n^1 for tf_heads in the worst case (n^0 with spreads stated Theta(1)).
- Kill: the unconditional bound's fitted width exponent beyond +-0.1, or the bound above 10x the measured maximum at
  any width. Faults (bound unsound, not a kill): a change above a bound, a weight change above delta_s, a norm above
  its horizon value.

## Frozen bounds

## mlp: frozen bound on one step's output change (max-slot RMS), horizon bound unless said
| width | unconditional | premised | premised, one step | ball unconditional | ball premised |
|---|---|---|---|---|---|
| 64 | 1.5e+18 | 59.8 | 13.7 | 5.32e+18 | 186 |
| 128 | 1.46e+18 | 52.5 | 12.2 | 5.17e+18 | 160 |
| 256 | 1.44e+18 | 50.3 | 11.7 | 4.77e+18 | 125 |
| 512 | 1.45e+18 | 49.1 | 11.5 | 4.72e+18 | 111 |
| 1024 | 1.45e+18 | 46.9 | 11 | 4.48e+18 | 99 |
| 2048 | 1.44e+18 | 46.1 | 10.8 | 4.47e+18 | 97.5 |
- stiefel unconditional: fitted width exponent -0.008
- stiefel premised: fitted width exponent -0.069
- ball unconditional: fitted width exponent -0.054
- ball premised: fitted width exponent -0.198
- derived growth of the constants (`lipschitz_growth`, worst case / spreads Theta(1)): ['n^0'] / ['n^0']
- largest terms at 2048: unconditional: W_e__0 100%, W_a__0 0%, W_b__0 0%; premised: W_e__0 75%, W_a__0 14%, W_b__0 10%
- Frobenius sphere, largest certified weight norm at [64, 128, 256, 512]: [11.4, 15.9, 22.6, 32.0] (fitted exponent +0.50)

## tf: frozen bound on one step's output change (max-slot RMS), horizon bound unless said
| width | unconditional | premised | premised, one step | ball unconditional | ball premised |
|---|---|---|---|---|---|
| 64 | 9.64e+39 | 4.11e+07 | 3.03e+04 | 3.98e+41 | 2.21e+09 |
| 128 | 9.39e+39 | 2.2e+07 | 1.68e+04 | 3.4e+41 | 1.05e+09 |
| 256 | 9.55e+39 | 1.88e+07 | 1.45e+04 | 3.08e+41 | 6.01e+08 |
| 512 | 9.47e+39 | 1.49e+07 | 1.17e+04 | 2.87e+41 | 4.63e+08 |
| 1024 | 9.44e+39 | 1.4e+07 | 1.11e+04 | 2.7e+41 | 3.68e+08 |
| 2048 | 9.43e+39 | 1.27e+07 | 1.01e+04 | 2.54e+41 | 3.15e+08 |
- stiefel unconditional: fitted width exponent -0.004
- stiefel premised: fitted width exponent -0.308
- ball unconditional: fitted width exponent -0.124
- ball premised: fitted width exponent -0.542
- derived growth of the constants (`lipschitz_growth`, worst case / spreads Theta(1)): ['n^0'] / ['n^0']
- largest terms at 2048: unconditional: embed__0 100%, W_q__0 0%, W_k__0 0%; premised: embed__0 88%, W_k__0 6%, W_q__0 6%
- Frobenius sphere, largest certified weight norm at [64, 128, 256, 512]: [11.3, 16.0, 22.6, 32.0] (fitted exponent +0.50)

## tf_heads: frozen bound on one step's output change (max-slot RMS), horizon bound unless said
| width | unconditional | premised | premised, one step | ball unconditional | ball premised |
|---|---|---|---|---|---|
| 64 | 9.64e+39 | 4.11e+07 | 3.03e+04 | 3.98e+41 | 2.21e+09 |
| 128 | 2.66e+40 | 7.68e+07 | 5.77e+04 | 9.61e+41 | 3.15e+09 |
| 256 | 7.64e+40 | 1.7e+08 | 1.29e+05 | 2.46e+42 | 5.69e+09 |
| 512 | 1.51e+41 | 2.25e+08 | 1.73e+05 | 4.59e+42 | 6.48e+09 |
| 1024 | 3.02e+41 | 2.71e+08 | 2.1e+05 | 8.64e+42 | 8.83e+09 |
| 2048 | 6.03e+41 | 2.95e+08 | 2.28e+05 | 1.63e+43 | 1.36e+10 |
- stiefel unconditional: fitted width exponent +1.181
- stiefel premised: fitted width exponent +0.574
- ball unconditional: fitted width exponent +1.062
- ball premised: fitted width exponent +0.507
- derived growth of the constants (`lipschitz_growth`, worst case / spreads Theta(1)): ['n^0', 'n^1', 'n^1/2'] / ['n^0']
- largest terms at 2048: unconditional: embed__0 100%, W_q__0 0%, W_k__0 0%; premised: embed__0 88%, W_k__0 6%, W_q__0 6%
- Frobenius sphere, largest certified weight norm at [64, 128, 256, 512]: [11.3, 16.0, 22.6, 32.0] (fitted exponent +0.50)

# Outcome (measured after the freeze above; commit b6a78c8 holds the frozen part)

Deviations from the protocol, for run time (~25 s a step at 2048): tf and tf_heads at width 1024 were measured for 25
steps, not 200; tf_heads at 2048 was not measured (its kill is by the frozen exponent). Rows say their steps.

Verdict: **killed** on all three arms. The certified bound is sound (no fault: no change above a bound, no weight
change above its step bound, no norm above its horizon value) but vacuous: 1e18 (mlp) to 1e40 (transformer) times the
measured maximum. Its width exponent is 0 for mlp and tf with fixed heads, and +1.18 fitted (n^1 derived) when heads
grow with width. The measured change is flat or falling in width (exponent -0.04 to -0.31).

What dominates, largest first:

- Normalisers' 1/sqrt(eps) = 1e6 each (eps 1e-12), multiplied along the path: 3 on the mlp's (1e18), 7 on the
  transformer's embedding path. Nothing in the certificate floors a normaliser's input, so the constraint on the
  weights does not reach it. Stating floors at half their first-step values removes all of it (premised column), but
  that is a premise, and it broke in training (`branch_norm`'s input RMS fell below half its first-step value at
  every mlp width up to 1024; `res_mlp_norm`'s at two tf widths).
- Unconstrained gain vectors. The stream's step gains and the QK-norm gains take a sign step of lr per step, so their
  certified norm grows linearly in the step count (1.0 to 5.0 over 200 steps): the bound is not uniform in the step.
  This costs 4x on the mlp and 1,300x on the transformer (premised bound, horizon against one step), since the score
  path carries both QK gains and the stream gains.
- Attention's head spread. With no premise each of the two head-reading ops takes sqrt(heads): the constants in
  embed, W_q, W_k and the QK gains grow like heads (n^1), W_v and W_o like n^1/2. At spread 1 the transformer's
  structural constant is 34 (embedding), 12.5 (W_q), with no dependence on the sequence length.
- Step bounds: the matrices move 0.4 to 0.47 of delta (half is the retraction's triangle inequality, the rest the
  Newton-Schulz band's 1.21); the embedding 0.06 (kappa = sqrt(vocab) for a column lookup on a Stiefel matrix).
- Left after measured norms, premises and weight changes (local bound / change): 19 to 31x on the mlp, 1e3 to 2e4x
  on the transformer: sums of per-parameter worst cases over a composition of normalisers.
- A Frobenius sphere (`Manifold`) certifies a spectral norm of its Frobenius radius: n^1/2 per matrix, so that
  constraint has no width-0 certificate at all. A spectral ball's is 2 to 3x looser than Stiefel's.

A tighter bound would need: a derived floor for each normaliser's input (the normalised residual h + a(b - h) has
RMS >= 1 - 2|a| once the gains are capped, which the rules do not derive; the branch and QK norms have none without
a lower singular-value bound, which Stiefel gives for tall matrices but a relu or a head slice loses); a constraint
or clip on the gain vectors; a derived head-spread bound; and the retraction's own bound in place of the triangle
inequality.
## mlp: measured (max over 3 seeds and steps) vs frozen bound
| width | steps | measured max | max, first 25 | unconditional / measured | premised / measured | local bound / change, worst | stated premises broken |
|---|---|---|---|---|---|---|---|
| 64 | 200 | 0.614 | 0.163 | 2.44e+18 | 97.4 | 31.3 | 1/rms|branch_norm |
| 128 | 200 | 0.614 | 0.167 | 2.37e+18 | 85.5 | 24.9 | 1/rms|branch_norm |
| 256 | 200 | 0.505 | 0.151 | 2.85e+18 | 99.6 | 26.5 | 1/rms|branch_norm |
| 512 | 200 | 0.547 | 0.144 | 2.65e+18 | 89.8 | 25.4 | 1/rms|branch_norm |
| 1024 | 200 | 0.496 | 0.145 | 2.91e+18 | 94.5 | 23.8 | 1/rms|branch_norm |
| 2048 | 25 | 0.145 | 0.145 | 9.95e+18 | 317 | 19 | none |
- measured width exponent (first 25 steps): -0.043
- verdict: KILLED (constant 9.95e+18x the measured maximum)
- soundness faults: none

## tf: measured (max over 3 seeds and steps) vs frozen bound
| width | steps | measured max | max, first 25 | unconditional / measured | premised / measured | local bound / change, worst | stated premises broken |
|---|---|---|---|---|---|---|---|
| 64 | 200 | 0.626 | 0.165 | 1.54e+40 | 6.56e+07 | 2.42e+03 | none |
| 128 | 200 | 0.336 | 0.105 | 2.8e+40 | 6.56e+07 | 2.66e+03 | 1/rms|res_mlp_norm |
| 256 | 200 | 0.309 | 0.0929 | 3.09e+40 | 6.06e+07 | 2.7e+03 | none |
| 512 | 200 | 0.296 | 0.0787 | 3.2e+40 | 5.05e+07 | 2.41e+03 | 1/rms|res_mlp_norm |
| 1024 | 25 | 0.0741 | 0.0741 | 1.27e+41 | 1.89e+08 | 1.1e+03 | none |
| 2048 | 25 | 0.075 | 0.075 | 1.26e+41 | 1.69e+08 | 1.03e+03 | none |
- measured width exponent (first 25 steps): -0.212
- verdict: KILLED (constant 1.27e+41x the measured maximum)
- soundness faults: none

## tf_heads: measured (max over 3 seeds and steps) vs frozen bound
| width | steps | measured max | max, first 25 | unconditional / measured | premised / measured | local bound / change, worst | stated premises broken |
|---|---|---|---|---|---|---|---|
| 64 | 200 | 0.626 | 0.165 | 1.54e+40 | 6.56e+07 | 2.42e+03 | none |
| 128 | 200 | 0.423 | 0.11 | 6.28e+40 | 1.82e+08 | 5.09e+03 | none |
| 256 | 200 | 0.312 | 0.0844 | 2.44e+41 | 5.42e+08 | 8.6e+03 | none |
| 512 | 200 | 0.237 | 0.0731 | 6.38e+41 | 9.46e+08 | 2.45e+04 | none |
| 1024 | 25 | 0.0681 | 0.0681 | 4.44e+42 | 3.99e+09 | 6.59e+03 | none |
- measured width exponent (first 25 steps): -0.314
- verdict: KILLED (width exponent +1.18; constant 4.44e+42x the measured maximum)
- soundness faults: none
