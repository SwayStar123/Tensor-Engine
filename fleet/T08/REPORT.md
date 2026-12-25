F200-T08 | DONE | Stage calculus: four laws with stated multiplication conditions; exponents compose, constants do not; quintic-NS Muon and Lion's carrier case stay refused

# Stage calculus for composed transforms (batch / duration response)

Unreviewed derivation plus a one-seed numpy check. The engine was not run (no compiled core, no torch on this VM):
"refusals replaced" is from reading `Core/TimeProgram.lean`'s `gate`, and the ~2,100-cell count was not re-measured.

## Setting

Frozen parameter, g_t = A mu + b xi_t, xi iid Gaussian, weak force A/b = h^1/2 (h = B/D), as in
`docs/research/optimizer_calculus.md` ("Accumulated covariance"). A stage's signature is what the next stage reads:

    (mean m, stationary scale s, lag correlation rho_j, long-run covariance Gamma = sum_j Cov(U_0, U_j), law class)

law class: Gaussian / concentrated (CV -> 0) / other. The composite's lr follows from 2m - Gamma = h as today.

## Laws

- **L1 linear filter** (EMA, heavy ball, Nesterov, Lion's interpolation; taps f, gamma = sum f, S2 = sum f^2). Exact
  for any input law: m -> gamma m, Gamma -> gamma^2 Gamma, rho -> rho * (f corr f). Filters compose by convolution:
  gamma multiplies, S2 does not. Output is Gaussian if the input is, or as S2 / gamma^2 -> 0 (CLT).
- **L2 degree-p map T of a Gaussian state** (sign, unit lines, polar). chi = E DT(R) = s^(p-1) chi_1, chi_1 =
  E[T(Z) Z^T] (Stein) a function of the state's correlation shape only; Gamma_T = s^2p sum_j C_T(rho_j) with Mehler's
  sandwich rho_j^k0 |J_k0|^2 <= C_T <= rho_j Var T (nonnegative rho). Hence the exponents are the filter's (gamma, v)
  and the map's grade; the constant is a functional of the whole sequence rho_j (sign: (2/pi) sum asin rho_j), not of
  (gamma, S2).
- **L3 pooled scalar rescaler** U = Q / N(Q), N a norm over n entries. E DU = E[1/N] E[DQ] + Cov(1/N, DQ) +
  E[Q grad(1/N)^T]; the last two are O(CV(N)^2) = O(1/n) relative. Exact (zero remainder) where N is constant on the
  inner's range: `UnitRMS(by="actual")` over the exact polar factor at full rank (||U V^T||_F^2 = r). Sinkhorn
  (`Balanced`) is a chain of L3 stages over rows (m entries) and columns (n).
- **L4 concentrated-state preconditioner** U = P(V) M, P of degree -1 in a state V that is an EMA of a pooled
  quadratic (Adam-mini / row moments, `PostSecondMoment`, Shampoo's Grams). E U = E[P] E[M] + Cov(P, M), the
  covariance of relative size c / n_eff, n_eff = pool x (1 + beta2) / (1 - beta2). It multiplies iff n_eff -> infinity
  along the family (slow second moment, or a pool growing with a fan). Entrywise fixed beta2 does not: that is
  Adam's own response (the ADAM_SDE claims), not a product.

**Composition theorem (claim).** For a chain of stages, the composite mean response is the product of stage
responses, and its long-run covariance the product of stage factors, each evaluated at the upstream stage's output
signature, provided every nonlinear stage's input is (i) Gaussian and (ii) independent of every upstream Jacobian up
to a remainder that vanishes along the scaled family: (i) by L1 with S2 / gamma^2 -> 0 or pooling over a growing fan,
(ii) by L3 / L4's n_eff -> infinity. The exponents then equal those the engine already reads from the composite
grade (p_a, p_b) and the first filter's (gamma, v): m = A + gamma + (p_a - 1)(b + gamma + v/2) + p_b b. Where a
condition fails the product is wrong at O(1) (constants) and nothing is claimed for the exponent.

Claim statement for `tensor_engine/claims/` (name suggestion `STAGE_RESPONSE_PRODUCT`): hypotheses = stage list with
kinds {filter, homogeneous map, pooled rescaler, concentrated preconditioner}, Gaussian iid innovations, nonnegative
taps, n_eff -> infinity for each L3 / L4 stage; conclusion = |m_composite / prod m_stage - 1| <= sum_stages C_k /
n_eff,k and the Mehler sandwich on Gamma. L1 and L3-exact are algebraic identities (Lean-easy); L3 / L4 remainders
need the negative-moment bounds already proved for Adam (`ADAM_SDE_NEG_MOMENT`).

## Check (`check_stage_calculus.py`, output in `check_output.txt`, 45 s, numpy only, one seed)

18 / 18 verdicts. Positives pass within 5 Monte Carlo SE; controls must miss by 10 SE (or > 10%).

| case | law | result |
|---|---|---|
| Lion mean response (beta 0.9 / 0.95) | L1+L2 | 4.0019 vs 4.0010 (SE 0.005) |
| Lion long-run covariance, window 400 | L2 arcsine | 15.89 vs 15.96 (SE 0.026, 3 SE); inside the Mehler sandwich [15.24, 23.94] |
| control: linear Gamma/Var carried through sign | - | 15.89 vs 23.94: misses |
| sign(EMA_0.98(sign g)) | L2 L1 L2 | 6.350 vs product 6.334 (SE 0.03) |
| control: sign(sign g), no filter between | - | 0.799 vs product 0.637: misses |
| muon_rms over exact polar 12x16 | L3 exact | equal to rounding |
| muon_rms over quintic NS, 6x8 to 48x64 | L3 | relative gap -3.7e-3, -1.1e-3, -2.1e-4, -5.7e-5 |
| Balanced 8x12, 32x48, 128x192 | L3 chain | gap to its first row stage -0.027, -0.0083, -0.0020 (about -0.25 / n) |
| moment-RMS, n_eff 304 / 768 / 1999 | L4 | gap x n_eff = -1.9, -1.5, -2.0 |
| control: entry, beta2 0.5 (n_eff 3) | - | 0.830 vs product 1.259: misses |
| Shampoo 8x12, beta2 0.9 / 0.99 | L4 | gap x n_eff = -1.06, -1.17 |
| control: Shampoo beta2 0.3 | - | 0.264 vs 0.401: misses |

Caveats: the L4 pass bound |gap x n_eff| < 4 is a chosen order-one cap, the constant is not derived; Shampoo's n_eff
omits its fan dependence; the Balanced row tests the remainder's order, not a closed form; isotropic noise only.

## Where it lands

- `tensor_engine/calculus.py`: a per-transform `stages` declaration (kind, pooled count or clock) next to `output`
  (`Transform`, line 583; `Wrapper` 969; `Kronecker` 2641; `update_norms.UnitRMS` / `PostSecondMoment` / `Balanced`;
  `dual.Dual`), carried on `TransformRuleData` (line 491) with the n_eff exponents from `ParamGeometry` fans and
  `MemoryClocks`.
- `tensor_engine/core.py:775` passes the stage list; the decision itself belongs in the verified core:
  `formal/TensorEngine/Core/TimeProgram.lean` `gate` (line ~268), a new branch before `.refuse .underived`.
- `tensor_engine/sde.py`: new `_PREMISES` entries (concentrated state, pooled rescaler, Gaussianised interface) and
  `_REASONS` for a stage whose n_eff does not grow.

## Refusals replaced (by reading `gate`; not executed)

- `.underived` at grade (1, -1) without `centred_response`: Shampoo, `PostSecondMoment` rows / columns, Adam-mini
  blocks, when L4's n_eff grows (slow / hybrid clock, or a block over a growing fan) -> declared, premise stated.
- `monotone != some true` for `UnitRMS(by="actual")` and `ball none` for a rescaled LMO: L3 passes the inner's
  verdict through (exactly over the exact polar factor, else with the 1/n premise).
- `Balanced` (no declared ball): L3 chain over unit-line LMOs, premise n, m growing.

Not replaced: shipped quintic Newton-Schulz Muon under anisotropic noise (non-monotone, so muon_rms over it inherits
the refusal; L3 only says the rescale adds nothing); `SignOrthogonal` (two nonlinear stages, no filter between: the
sign(sign) control's case); Lion's `carrier` refusal (a time-scale question, not a composition one); entry
`PostSecondMoment` at fixed beta (n_eff fixed: needs its own response claim, as Adam has).
