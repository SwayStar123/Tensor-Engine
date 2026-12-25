# F200-T09: lr batch exponent in the SNR crossover window; Adam with eps comparable to sqrt(v)

Verdict: **NEGATIVE for an exponent in the window (refusal proved), positive rule for eps.** Master bbf02df, no engine
edits. Check: `python fleet/T09/check.py` (numpy, 5 s, all assertions pass). The engine itself was not run here (no
compiled core on this VM), so the ~300 refusing cells were not re-enumerated; the code was read.

## Setting

Per entry, per step: g = A + s xi, s = sigma / sqrt(B), theta = A / s (theta^2 = B A^2 / sigma^2 = B / B_simple).
u = the step per unit lr, J(theta, e) = E u, Gamma(theta, e) = lim Var(sum u) / n, e = eps / s.
Over a run of D tokens (D/B steps): drift per token lr J / B, diffusion per token lr^2 Gamma / B.

**Lemma (exact).** B -> kappa B has an lr keeping both iff R = J^2 / (Gamma theta^2) is equal at the two ends
(sigma fixed; eliminate lr from the two conditions). Then lr ~ B theta / J. This is the engine's row identity
`2 * mean_response - integrated_covariance = batch/tokens` without the power-law reading.

## 1. No single lr batch exponent in the window: refusal

- **Model (deterministic preconditioner: v = A^2 + s^2, exact for the model).** u = m / (sqrt(v) + eps) is linear in g,
  so R = 1 for every theta and eps, and the joint match is
  **lr ~ B (sqrt(A^2 + sigma^2 / B) + eps)**; at eps = 0, lr ~ sqrt(B (1 + theta^2)).
  Local exponent d log lr / d log B = 1/2 + theta^2 / (2 (1 + theta^2)) at fixed A, sigma: 1/2 below the window, 1
  above, every value between inside.
- **Two-model witness (exact).** Models M1, M2 with identical exponents (A ~ B^0, sigma ~ B^0), theta0 = 0.1 and 3,
  kappa = 4: realised exponents 0.5106 and 0.9719. The answer reads theta0, which no exponent declares, so any
  `Mono` the engine emitted would be wrong for one of them. With theta0 declared (`mean_noise_ratio`) the rule is the
  closed form above, not a monomial (its exponent over kappa = 2 and 64 at theta0 = 1 differs by > 0.1): outside the
  engine's `Mono` output type. Further inputs it needs that are not declared: theta per entry (one group lr matches
  entries of different theta only if they agree) and theta along the path.
- **Where an exponent does exist (exact).** On a ray where theta is invariant (exponents of A^2 B / sigma^2 vanish
  along the move; on the iso-horizon family A ~ sigma D^-1/2 this is fixed step count D/B) both regimes agree and
  lr ~ B s. The engine already reads this (`equal`: "A and the step's noise share an exponent").
- **Fixed memory makes it worse (model + Monte Carlo).** With v fluctuating, R moves with theta, so *no* lr matches
  drift and diffusion across the window even with theta0 declared. Sign step (betas 0, 0), closed form:
  R = erf(theta/sqrt2)^2 / ((1 - erf^2) theta^2), 2/pi at 0, x4 by theta = 2. Measured: betas (0.9, 0.5):
  R = 1.00, 1.00, 2.71, 12.2 at theta = 0.05, 0.1, 1, 2; betas (0.9, 0.999) over 1.2 / (1 - beta2) steps (not
  converged in the window): 1.02, 1.02, 1.46, 1.87. Cause: g feeds v, and over times past 1 / (1 - beta2) that feedback
  cancels a theta^2 / (1 + theta^2) share of the step's long-run noise. The same term is O(1) for a v whose clock is
  the run (slow class), so the closed form above is the frozen-v model only (**stated**, not a slow-class theorem).
  Below the window R is constant (control), which is the regime the shipped rule covers.

**Proposed claim (refusal).** "For A and sigma with different effective exponents along a move whose corners put
A sqrt(B) / sigma on both sides of 1, the lr batch factor is not a function of the declared exponents: two scales
with equal exponents and different A/sigma at the base have different exact factors." Proof: the two-model witness
(algebra on the Lemma; Lean-sized). It verifies `TimeProgram.lean:133` (`throw .crossing`) and `.boundary`,
surfaced by `sde._REASONS["crossing" | "boundary"]` and `TrainingScale.dominance`: the refusals are correct and
should stay. No exponent rule to add.

## 2. Adam with eps comparable to sqrt(v)

- **Rule (exact).** g -> c g, eps -> c eps leaves Adam's step unchanged, so u depends on (theta, e, xi) only. Holding
  e fixed, i.e. **eps ~ the root second moment b = sqrt(A^2 + sigma^2 / B)** read where the lr is read, keeps J and
  Gamma as functions of theta alone for *any* e >= 0, fixed betas included: the lr exponents are those of eps = 0, and
  e enters only the base constants. Below the window: eps ~ sigma B^-1/2 along batch. Along duration eps follows
  b's path average: D^0 under the assumption `eps_premise` already states (noise scale does not move with D);
  above the window b = A, so eps ~ D^-1/2 on the iso-horizon family (**stated**: path averages of A).
  Not checked against `docs/papers/`; Complete(d)P's eps law stays the recorded disagreement.
- **So "eps not negligible" needs no refusal when eps is co-scaled** (`EpsilonResponse` co-scaled): the response
  claims' "eps negligible" condition can be replaced by "e fixed along the move". Monte Carlo at e = 1, betas
  (0.9, 0.5), B x4: J/theta ratio 0.997, Gamma ratio 0.992.
- **Fixed eps comparable to sqrt(v): refusal (exact in the frozen-v model).** lr ~ B (s + eps) below the window:
  exponent 0.563 at e0 = 0.1, 0.966 at e0 = 10 (kappa = 4), 1/2 at e0 = 0 (control). It reads e0 = eps / s0; s0 is
  an undeclared base constant. Monte Carlo control (absolute eps held, B x4): J/theta ratio 0.65, Gamma ratio 0.43.
  This verifies `_STATED["fixedEps"]`; the two exits are the existing ones (co-scaled, or `FIXED_DOMINANT`, e -> inf,
  where only lr * eps^p is fixed).
- In the window with co-scaled eps, section 1's refusal is inherited (b is not a monomial).

## Code locations

- `tensor_engine/sde.py`: `TrainingScale._dominant` / `moments` / `dominance` (window refusal), `_REASONS`
  ("crossing", "boundary", "uncertain", "rows"), `eps_premise` (`CO_SCALED_EPS`), `_STATED["fixedEps"]`,
  `schedule` (`dominant = ...`, the eps output `damping`).
- `formal/TensorEngine/Core/TimeProgram.lean`: `.crossing` / `.boundary` (line 34, 133), `Input.epsReadsUnit` (349).
- Candidate engine change (not made): where the fixed-beta response claim is refused for non-negligible eps under a
  *co-scaled* declaration, admit it with the premise "e = eps / b fixed along the move" (covariance, exact). Needs a
  check of which core row emits that refusal; not located in the time available.

## Status of each statement

| Statement | Kind |
|---|---|
| Lemma; two-model witnesses; theta-invariant ray; eps covariance | exact |
| lr ~ B (sqrt(v) + eps) closed form | exact for frozen v; model for slow-class Adam |
| R moves with theta under fixed memory | closed form (sign), Monte Carlo otherwise (one seed, 20,000 chains) |
| eps along duration | stated (path averages) |
