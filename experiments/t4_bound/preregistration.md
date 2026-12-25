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
