# F200-T26: pools of normalised, correlated positions (todo O35 (c))

Status: rule derived and checked numerically. No engine edit (task rule), so the refusal is **not** replaced in code;
the replacement is specified below. The DeepSeek refusal itself was not re-run here (no scipy / torch on the VM).

## Setting

One block of N slots, rows h_s in R^d with exact Gram <h_s, h_t> = d C_st, C_ss = 1 (normalised inputs: the Gram is
fixed, not Wishart). Fresh Gaussian value map V and logit map w: v_s = V h_s, z ~ N(0, sigma^2 C), p = softmax(z),
J = diag(p) - p p^T, out = sum_s p_s v_s. Given h, V and w are independent, so p is independent of the values.

## Rule (any C)

Per output coordinate, given p, out ~ N(0, p^T C p). With loss gradient g on out and one SGD step (lr eta):

| quantity | value | independent reading |
|---|---|---|
| output power | E p^T C p | E p^T p |
| output kurtosis | 3 E (p^T C p)^2 / (E p^T C p)^2 | same with C = I |
| change through the value map | -eta d g p^T C p | -eta d g p^T p |
| mean change through the logit map | -eta d sigma^2 g E tr(J C J C) | -eta d sigma^2 g E tr(J^2) |
| two blocks A, B | E out_A out_B = E p_A^T C_AB p_B | 0 |

Proofs: Delta V = -eta g (sum p_s h_s)^T gives the value row; dz_t = p_t (v_t - out) . g, Delta z = -eta d sigma^2 C dz,
Delta out = V^T J Delta z and E_V v^i^T M v^j = delta_ij tr(M C) give the logit row.

## Closed form: equicorrelated C = (1 - rho) I + rho 11^T

z_s = a + sqrt(1 - rho) z'_s with a shared; softmax drops a, so **p is an i.i.d. softmax at logit RMS
sigma sqrt(1 - rho)** (the reduction `softmax_moments` already states for equicorrelated keys without constant mass).
Since sum p = 1 and J1 = 0, with S2 = E sum p^2, S22 = E (sum p^2)^2, TJ = E tr J^2 at that RMS:

- power = (1 - rho) S2 + rho = 1 / N_eff. Mean pool (sigma = 0, S2 = 1/N): **N_eff = N / (1 + (N - 1) rho)**; sum pool:
  N^2 / N_eff.
- E (p^T C p)^2 = (1 - rho)^2 S22 + 2 rho (1 - rho) S2 + rho^2.
- value-map energy factor = power / S2' = ((1 - rho) S2 + rho) / S2' (S2' at the uncorrected RMS; N / N_eff at mean pool).
- logit-map energy: tr(J C J C) = (1 - rho)^2 tr J^2 exactly, so the factor is (1 - rho)^2 TJ / TJ'.
- outputs of two blocks sharing the cross correlation rho': E out_A out_B = rho' exactly; correlation rho' / power.
- Mean / sum pool, **any** C: power = 1^T C 1 / N^2 = (1 + (N - 1) rho_bar) / N, rho_bar the mean pair correlation.

A change Delta h_s of the input with pair correlation rho_D pools the same way: power ((1 - rho_D) S2 + rho_D) |Delta h|^2
(exact at zero logits; at random logits it reads p independent of Delta h, an approximation).

## Check

`python fleet/T26/check_pool_correlated.py` (numpy only, ~25 s; output in `check_output.txt`). Reference: 1-D Gamma
integral quadrature, no simulation. Measured: Monte Carlo with exact Grams and a real SGD step on each map
(20,000 draws, 7 points, N 4-16, rho 0-0.6, sigma 0-2.5). Derived rule: every quantity within 2 standard errors.
Negative control (rho ignored): rejected at 15-1,500 standard errors wherever its prediction differs; agrees at
rho = 0. General-Gram mean pool: 0.3233 measured, 0.3242 derived, 0.1250 independent.

## Claim statement (proposed, `tensor_engine/claims/`)

`POOLED_EQUICORRELATED_GRAM`: for C = (1 - rho) I + rho 11^T, 0 <= rho < 1, p in the simplex, J = diag p - p p^T:
p^T C p = (1 - rho) p^T p + rho and tr(J C J C) = (1 - rho)^2 tr J^2; and softmax(a 1 + x) = softmax(x). Three
algebraic identities (Lean: finite sums, no measure theory). Premise to state (`POOLED_SHARED_INPUT`): the slots' Gram
is fixed and equicorrelated (normalised rows; rho's O(d^-1/2) fluctuation dropped), maps fresh Gaussian.

## Code location

`tensor_engine/primitives/pool.py`:
- `_shared_input`: `gaussian_widths(h, sc, refuse)` refuses any h that is not an i.i.d. Gaussian chain
  ("not a Gaussian map" / "lacks the independent Gaussian position statistics"): DeepSeek's refusal. New branch: h a
  norm's output whose slot Gram (`sc.uses_of(values)` lifted by `keys.lift`) passes `softmax._require_equicorrelated`
  returns `_Shared` from `softmax_moments.enclose` at RMS sigma sqrt(1 - rho) with the factors above (certified
  enclosures, no `gram_softmax` chain; zero logits covered by the same formulas).
- `_uncorrelated_outputs`: its refusal goes for this branch; correlations are rho' / power at the branch's own power.
- `backward`'s "zero output gradient correlations" refusal stays (gradient correlations not derived here).

## Not covered

- Non-equicorrelated C at sigma > 0 (token collisions give rho_st in {rho, 1}): the general row needs
  E over N(0, sigma^2 C); only the mean / sum pool closes (rho_bar). DeepSeek's source must be shown equicorrelated
  before the branch applies; unverified here.
- The gated norm upstream ((a)) and `c_norm` ((d)) still refuse first.
- Sign / Adam steps: measured for SGD only; the engine's reading of the factors as uniform variance scales is unchanged.
- Finite-width fluctuation of rho; correlated output gradients.
