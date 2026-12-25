# F200-T24: the norm of a gated mix of correlated streams (todo O35 a, d)

Status: derivation and numpy check done for (a); (d) stays refused (reason below). No engine, test or doc edits
(task rule), so the refusal is specified here, not replaced in code. Master bbf02df.

## Rule (general: any norm of a mixture with a fixed number of gates)

Per use: streams X in R^{n x d}, gates a_j = phi(alpha z_j + b_j) + delta, v = sum_j a_j X_j, m = |v|^2 / d,
y = v / sqrt(m + e), t = m / (m + e).

1. **The gate latent's law is exact.** z = W r with r = rms_norm(vec X), |r|^2 = nd, W i.i.d. N(0, 1/(nd)): given the
   streams z ~ N(0, I_n), and two uses have correlation rho = <r, r'> / (nd) per coordinate, independent over j.
2. **The streams enter through their Gram only.** m = a^T G a, G = X X^T / d (n x n, second moments: no deviation
   bound kappa is needed). With K(a) = X P^2 X^T / (d (m + e)), P = I - y y^T / d:
   K_jk = (G_jk - (2 - t) (Ga)_j (Ga)_k / (m + e)) / (m + e).
3. **Init backward**, for a cotangent g on y with E g g^T = I, independent of z (dX_j = a_j dv, da_j = <X_j, dv>):
   - E <dX_j, dX_k> / d = E_z[ a_j a_k (1 - t (2 - t) / d) / (m + e) ]
   - E da_j da_k / d = E_z[ K_jk(a) ]
   - E y^2 = E_z t.
4. **After one step** (first order): dv = X^T (phi' . eta) + dX^T a, dy = P dv / sqrt(m + e), with the gate argument's
   change eta_j = mu_j(z) + N(0, s^2) and D = dX dX^T / d, H = X dX^T / d, q = phi' . mu:
   E |dy|^2 / d = E_z[ (q^T G q + 2 q^T H a + a^T D a - (2 - t)(a^T G q + a^T H a)^2 / (m + e)) / (m + e)
   + s^2 sum_j phi'_j^2 K_jj ].
   A change of W alone gives mu = 0, s^2 = alpha^2 (|dW|^2-scale + |dr|^2 / (nd)); alpha and bias changes give
   mu_j = dalpha z_j + db_j.
5. **Two uses** sharing W: E f(z) f'(z') = sum_kappa rho^|kappa| c_kappa c'_kappa (Mehler; c the n-dimensional
   Hermite coefficients of f on the same grid), e.g. E <y, y'> / d = sum_jk (X X'^T / d)_jk E w_j(z) w'_k(z'),
   w = a / sqrt(m + e).
6. Every expectation is an n-dimensional Gaussian integral of a function analytic on the real axis: quadrature over
   the stated input law, no fit. **Regime (decided, else refuse):** m > 0 on the gates' range, certified by G positive
   definite, or G entrywise >= 0 with positive diagonal and gates bounded below. Anti-aligned streams fail it and
   E 1/m diverges: that refusal is genuine.
7. **Closed forms.** Exact copies (G = s 11^T): y is gate-free, K = O(e), dX_j = (a_j / S) P g / rms(x), and
   E (a_j / S)^2 = (1 + c^2 (1 - 1/n)) / n^2 + O(alpha^4), c = alpha phi'(0) / phi(0). The at-mean reading agrees to
   O(alpha^4) on dX but is off by relative c^2 on the gate gradient E da da near copies.

Premises to state: g isotropic and independent of this mix's gate rows (other rows of the same projection are
independent Gaussians); G read at its per-use value (its O(1/sqrt d) spread over uses is the existing
`NORM_STATISTIC_AT_MEAN` reading); the step's eta given z is supplied by the gate's own rule.

## Check: `fleet/T24/check_gated_norm_mixture.py` (numpy, 22 s, exit 0)

Monte Carlo executes the real path (W drawn, z = W rms_norm(vec X), mix, norm, backward, a finite parameter step);
4e5 trials, pass band 5 standard errors over about 50 entries.

| check | result |
|---|---|
| backward formula vs central differences | 2.6e-9 relative |
| rule vs Monte Carlo, stress case (alpha 1.5, biases, unequal correlated streams, e 0.05): t, BX, BA, one step | worst 2.18 s.e. |
| quadrature K 24 vs 32, stress | 6.8e-3 s.e. (see caveat) |
| two uses, Mehler vs Monte Carlo | 0.486759 vs 0.486809 +- 9.0e-5 |
| DeepSeek point (n 4, d 64, alpha 0.01, delta 1e-6, e 2.2e-16), kappa 0 and 0.05 | K 8 vs 12: 2e-14 |
| copies closed form | 5.9e-10 relative |
| P480's at-mean gap at copies, alpha <= 0.05 | 2.920e-7 (reproduces its 2.9e-7) |
| **negative control**: at-mean reading | rejected, 114 s.e. |
| **negative control**: Gram without off-diagonal (streams read independent) | rejected, 472 s.e. |
| **negative control**: independent gates across uses | rejected, 20 s.e. |
| **negative control**: anti-aligned streams | certificate fails, quadrature diverges |

At the DeepSeek point the exact rule moves E|dX|^2 by under 3e-7 relative from the at-mean reading (kappa <= 0.05)
and the gate gradient by 2.5e-5 relative (= alpha^2 / 4), measured in a side probe, not in the script.

## Claim statement (proposed, `tensor_engine/claims/`)

`gated_mix_norm_moments`: for n fixed, phi analytic and bounded with the gates' range in [lo, hi], lo > 0 or G
positive definite, z ~ N(0, I_n) independent of g, E g g^T = I: the identities of 3 and 4 hold exactly given X, and 5
holds for jointly Gaussian (z, z') of coordinate correlation rho. Lean route: 3 and 4 are algebra on P^2 = I - (2 - t)
y y^T / d plus E_g; 1 is Gaussian linearity; 5 is Mehler (`Mehler.sound` is already a core op).

## Code location and the refusal

- Refusal: `Norm._concentrates`, `tensor_engine/primitives/norm.py:577` (`x.gated`), called at `norm.py:509`.
- Carry the law instead of the flag: `Stat.gated: bool` (`step_constants.py:246`) becomes the gate law (phi, alpha,
  bias, delta, latent correlation across uses), set where `mix` sets the flag (`primitives/mix.py:83` and `:454`);
  the streams' Gram is already there (`x.along.second(over)`, `mix.py:65`).
- Replace the `x.gated` raise by: if the law and the Gram are carried and the regime certificate holds, read the
  expectations of 3-5; else refuse naming the missing one (gate law, Gram, or positivity).
- The evaluator belongs to O35's one evaluator: the same integrand on the core's nested integral (`Ival`) for a
  certified enclosure. The numpy tensor Gauss-Hermite here is uncertified.

## Not done / caveats

- **(d) `c_norm` stays refused.** The rule is conditional on G; over a fixed 16 features of the pool's output G does
  not concentrate and its law is not derived (it needs (c)).
- Quadrature convergence is slow when m + e nears 0 on the gates' range (stress case: 1.3e-4 at K 16, 8e-7 at K 32);
  a certified error bound needs the pole distance (min m + e), not derived here.
- The real update's dW is correlated with W through this use's own gradient; step 4 takes eta's conditional law as an
  input and that coupling is not wired or checked.
- Sinkhorn-mixed streams enter only through G; G's own law after `hyper_residual` (todo: sinkhorn) is not addressed.
- Not run: the engine, its suite, Lean.
