# F200-V16 report: executed Adamax running max, Adamax step bound, centred RMSprop drift

Master bbf02df, torch 2.16.0+cpu, float64, seeds 0/1/2. Criteria: `PREREG.md` (committed first). Raw: `out/*.jsonl`.
Scripts: `adamax_max.py`, `theory.py`, `adamax_bound.py`, `rmsprop_drift.py`. No engine, test or doc edits.

## C1 Adamax running max, Gaussian noise: PASS (rival REJECTED)

Stationary mean of `exp_inf` / sigma:

| beta2 | frozen | seed 0 | seed 1 | seed 2 | exact quadrature | rival sqrt(2 ln 1/(1-b2)) |
|---|---|---|---|---|---|---|
| 0.9     | 1.36 | 1.3569 | 1.3573 | 1.3575 | 1.3571 | 2.146 |
| 0.99    | 2.08 | 2.0841 | 2.0846 | 2.0847 | 2.0843 | 3.035 |
| 0.999   | 2.76 | 2.7570 | 2.7572 | 2.7563 | 2.7564 | 3.717 |
| 0.9999  | 3.35 | 3.3515 | 3.3536 | 3.3523 | 3.3517 | 4.292 |
| 0.99999 | 3.88 | 3.8840 | 3.8840 | 3.8853 | 3.8840 | 4.799 |

Largest |measured - frozen| is 0.0053 (limit 0.015). The rival is 0.79 to 0.95 too high everywhere.
The frozen values are the exact stationary mean, integral of 1 - prod_k erf(x beta2^-k / sqrt 2), to two decimals.

## Control, Student-t (nu = 3, unit variance): BITES

| beta2 | Gaussian frozen | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| 0.9     | 1.36 | 1.404 | 1.402 | 1.403 |
| 0.99    | 2.08 | 3.208 | 3.200 | 3.204 |
| 0.999   | 2.76 | 7.015 | 6.992 | 7.020 |
| 0.9999  | 3.35 | 15.39 | 15.00 | 15.17 |
| 0.99999 | 3.88 | 32.93 | 32.48 | 32.80 |

At beta2 >= 0.999 the values are 2.5x to 8.5x the Gaussian ones (criterion: > 10%). M is a property of the noise law's
tail, not of beta2 alone: it grows like (1-beta2)^-1/3 here (x2.2 per decade) against the Gaussian's slow sqrt-log.

## C2 Adamax step bound 1.00909 at defaults: PASS, with one preregistration error

- (a) Max |step|/lr over all default-beta runs (Gaussian and Student-t, 3 seeds each): 1.00030 <= 1.00909.
- (b) The prereg named g_t = beta2^-t as the equality case. That was my error: it gives 1.0000 (run as registered,
  it fails the "within 1e-3" clause). The equality case is g_t = beta2^t (each past gradient sits on the decayed
  max): 1.0090909 against the bound 1.0090909, not exceeded. Torch's bias correction 1/(1 - beta1^t) does not break
  the bound (the truncated sum's ratio (1 - (b1/b2)^t)/(1 - b1^t) is < 1).
- Off defaults, beta1 = beta2 = 0.9 (formula undefined): steps up to 1.0999 observed; the engine's stated bound
  requires beta1 < beta2, as it says.

## C3 centred RMSprop drift: PASS

Mean step/lr at alpha 0.99 (seeds 0/1/2):

| SNR | centred | uncentred | mu/sqrt(mu^2+sigma^2) |
|---|---|---|---|
| 0.01 | 0.01040 / 0.01005 / 0.00988 | 0.01027 / 0.00993 / 0.00976 | 0.01000 |
| 0.1  | 0.10096 / 0.10063 / 0.10045 | 0.09922 / 0.09890 / 0.09872 | 0.09950 |
| 1    | 1.0065 / 1.0064 / 1.0061 | 0.7057 / 0.7056 / 0.7055 | 0.7071 |
| 10   | 10.062 / 10.064 / 10.063 | 0.99501 / 0.99501 / 0.99501 | 0.99504 |

Log-log slope over SNR <= 0.1: 0.987, 1.000, 1.007 (criterion 1 +- 0.05). The centred drift is 1.006 x SNR at every
SNR measured, not only small ones: it does not saturate. The uncentred drift saturates at 1.

## Engine comparison (`tensor_engine/stock_reading.py`)

- Adamax is refused. Its refusal text states the bound (1-beta1)/(1-beta1/beta2) u_t for beta1 < beta2: confirmed on
  executed torch, tight, bias correction included. The engine holds no M(beta2) constant anywhere (grep: none), which
  is right for a theory-only engine: M depends on the gradient noise law (control above), so it is not a
  structural constant.
- `RMSprop(centered=True)` is refused because "its size is the gradient's signal-to-noise ratio" and is unbounded:
  confirmed (drift = 1.006 SNR up to SNR 10, steps of 10 lr).
- Uncentred RMSprop is read as `PostSecondMoment(Identity, ENTRY, beta=alpha)`, a bounded degree-0 step: consistent
  (drift saturates at 1).

No disagreement with the engine found.
