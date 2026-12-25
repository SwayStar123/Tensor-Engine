# F200-T07: the fixed-memory joint-match refusal

Status: DONE (derivation + numpy check; engine not run, see Limits). Check: `python fleet/T07/check_joint_match.py`
(numpy only, 16 s, 24 checks pass).

## What refuses

`Reason.rows` (`formal/TensorEngine/Core/TimeProgram.lean:285`, text `sde.NO_JOINT_DRIFT_DIFFUSION_SCALING`).
Golden audit: 740 rows, 480 release cells + 1,740 zoo cells (the task says 1,716). Every one is

- under the mean-dominated scale (`mean_noise_ratio=100`, `tests/derivation_grid.py:111`), none under the weak scales;
- in a `muon` (412 rows) or `hyperp` (328) section, on a vector parameter (gains, biases): the fixed-memory Adam step
  `Orthogonal` gives vectors. Matrices there are refused earlier (`underived`).

The same gains under hybrid Adam at the same scale get the drift-only rule (lr `B D^-1`, 188 of 216 rows; the rest
carry depth factors).

## Why: the covariance law is the weak-regime one

`prepare` (`TimeProgram.lean:487-497`) on fixed memory sets f = b + k, u = p_a f + p_b b, m = A + k - f + u,
Gamma = 2u, with b the dominant moment. Then 2m - Gamma = 2(A - b):

- noise-dominated, b = stepNoise: 2(A - s) = H on the iso-horizon family. Derived.
- mean-dominated, b = A: 2m - Gamma = 0 != H for **every** grade. Refused.

Under mean dominance Gamma = 2u is the readout's squared *size*, not its covariance. m = u is right; Gamma is not.
The refusal is therefore grade-independent and says nothing about the transform.

## No-family lemma (what lr and betas cannot do)

Frozen gradient law, K = D/B steps, step = lr * phi(filtered states). Drift = lr m K, diffusion^2 = lr^2 Gamma K, so

    R := diffusion^2 / drift^2 = Gamma / (m^2 K)        (lr cancels)

A joint match is "R is the same at both scales", which is 2m - Gamma = H. No lr family changes R. For a linear
filter m = G A and Gamma = G^2 s^2 (DC gain squared times per-step variance), so R = s^2 / (A^2 K) at every beta and
gain: no beta family changes it either (check 4, exact; planted per-step variance in Gamma's place fails it).
Consequence: the identity is a property of the data family and the readout's noise response, never of lr or betas.

## Mean-dominated classification

Expand phi around the mean state; chi = DC gain of its first-order noise response.

| class | example | true Gamma (exponent) | 2m - Gamma | verdict |
|---|---|---|---|---|
| chi != 0 | linear / momentum; Adam with co-scaled eps > 0 (chi = eps/(A+eps)^2); fixed dominant eps | 2(u - b + s) | H | joint match **holds**; lr = H - m + Delta, exact |
| chi = 0 | zero-eps Adam with both moments normalised to unit DC gain; sign | 2u + 4(s - b) | 2H | **no family**; drift-only |

chi = 0 for zero-eps Adam: phi = 1 + (L1 - L2) + O(x^2), x = s/A, L1 and L2 the two unit-DC-gain filters of the
noise; their difference has zero DC gain, so its partial sums stay bounded and the integrated covariance starts at
x^4. Check 3: slope 3.99 / 4.10 / 3.98 in x for three beta pairs (shipped law predicts 0, linearised 2: both
rejected); with eps = A the slope is 2.04 and the constant 0.063 against eps^2/(A+eps)^4 = 0.0625.

**Theorem (no family, chi = 0).** Fixed-memory zero-eps Adam, mean-dominated on the iso-horizon family
(A/s = rho K^-1/2): R = c(beta) (s/A)^4 / K = c K / rho^4, so R(4K)/R(K) = 4 for every lr and every fixed beta pair.
**Two-model witness** (check 5): the runs at K and 4K give R ratios 3.96 / 4.45 / 3.90; the eps = A control gives
1.05. Paper derivation with Gaussian noise; the x^4 constant is measured, not derived.

## Drift-only relaxation

In the chi = 0 class the unmatched term is small, not matched: R = c (s/A)^4 / K < c / K inside the dominance box
(A > s at every corner, which `dominant` already certifies, and K >= 1). At s/A = 0.2, Gamma = 8e-4. The rule is
lr = H - m + Delta (`Forms.horizon_response`, shift 0), eps and decay as the hybrid drift branch computes them: for
the refused gains lr = `B D^-1`, the hybrid row. It is a bounded-error rule, not a limit: along the family R grows
like K, so the statement must be "over the stated ranges", never asymptotic.

## Claim statement (proposed, not landed)

`sde_mean_dominated_covariance`: on fixed memory with the mean dominant over the stated ranges,

1. if the readout's first-order noise response has nonzero DC gain at the mean state, Gamma = 2(u - b + stepNoise)
   and 2m - Gamma = 2(A - stepNoise) = H on the iso-horizon family: lr = H - m + Delta, joint;
2. otherwise Gamma <= 2u + 4(stepNoise - b), no lr or beta makes R scale-free, and lr = H - m + Delta matches the
   drift alone with diffusion^2/drift^2 <= c (s/A)^4 / K over the ranges (stated premise, with c undetermined).

Engine-visible split: `i.zeroEps` / `i.dominant` / grade (1, 0) decide chi for entrywise steps; other readouts need a
per-transform DC-susceptibility fact (a rule datum, like `monotone`).

## Code location

- `TimeProgram.lean:487-497` (`prepare`): `cov` uses `fixed_integrated_covariance u v` in every regime. Under
  `mode == .drift` it should be the class-1 form or absent with the class-2 premise.
- `TimeProgram.lean:285` (`rows`) and `:353` (`finish`): the refusal; `:371` `joint` also feeds `step_diffusion` and
  the `.coupled` L2 refusal from the same `cov`.
- Statement: `assumptions.py:3200` (`CENTRED_RESPONSE_LAW`: "Gamma = 2 (p_a f + p_b b) - v" is stated without the
  noise-dominance condition it needs); claim `sde_fixed_integrated_covariance` (`claims/schedules.py:207`).
- Test pinning today's behaviour: `tests/test_batch_duration.py:760` (a declared response; unaffected).

## Limits

- The verified core was not built here (it needs Lean's runtime built from source), so the engine was not run. The
  algebra is transcribed from `TimeProgram.lean` and tied to the goldens only through the audit. That the refused
  rows carry grade (1, -1) is read from `Orthogonal`'s docstring ("vectors run Adam"), not from a trace.
- Whether the refused rows' eps is zero or co-scaled (class 1 or 2) was not read off the engine; both classes give
  the same lr, so the rule does not depend on it, only its credit (joint vs drift-only) does.
- Scalar frozen-law model, iid Gaussian noise, betas <= 0.9, s/A in [0.05, 0.2]. One seed per configuration
  (16,384 chains each): a check, not a finding-grade result (three seeds needed before it enters findings).
- Whole-vector normalised readouts (tangential noise response) and sign-of-momentum were argued, not simulated.
- The zero-eps slope uses the sum with the zero-DC first-order term removed (its window sum is bounded, so the
  long-run variance is unchanged); raw slopes at 4,096 steps are 3.4-3.8 from that edge term and are printed.
