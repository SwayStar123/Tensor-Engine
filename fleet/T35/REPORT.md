F200-T35 | DONE | Sinkhorn expansion around the uniform matrix for any n, n-free remainder constants, numpy check passes with a failing negative control

# F200-T35: Sinkhorn perturbation expansion around the uniform matrix, any n

Base: master bbf02df. No engine, test or doc edits. Check: `python fleet/T35/check_sinkhorn_expansion.py`
(numpy only, ~17 s, exit 0; output in `check_output.txt`).

## Status of each statement

| Statement | Status |
|---|---|
| Expansion and remainder bounds for the limit map (eps = 0, T = inf) | proved below (elementary), unrefereed, not in Lean |
| Finite-T forward gap (eps = 0), any spread | proved below from Birkhoff's contraction, unrefereed |
| Finite-T Jacobian gap | **not proved**; the check reads the T = 20 Jacobian against the limit bounds |
| eps > 0 correction | **not proved**; measured only (section 3 of the check) |
| Gaussian moments | leading order only; the sigma^4 coefficients are not derived |

## Setting

`torch_ops.sinkhorn` (`tensor_engine/torch_ops.py:62`): row softmax, a column step, T - 1 row / column pairs.
Z is n x n, P = I - 11^T/n, Zh = P Z P (B depends on Z only through Zh at eps = 0), spread h = max |Zh_ij|
(h <= 2 (max Z - min Z)). R = I - P(x)P is the Frobenius-orthogonal projection onto row-plus-column sums.
phi(x) = e^x - 1 - x.

## Claim (eps = 0, T = inf, any n >= 2, h <= 0.2; all constants n-free)

Write n B = exp(w). Then **w = Zh - R phi(w)** exactly, and with W = max |w|:

1. W <= 1.5 h.
2. Forward: n B = 1 + Zh + P (Zh∘Zh / 2) P + R2, with |n B - 1 - Zh| <= 2.5 h^2 and |R2| <= 16 h^3 entrywise.
3. Jacobian (operator 2-norm on vec): n J = P(x)P + (P(x)P) diag(Zh) (P(x)P) + R_J, with
   ||n J - P(x)P||_2 <= 3.2 h and ||R_J||_2 <= 7 h^2; n J has rank <= (n-1)^2, so
   | ||n J||_F - (n-1) | <= 3.2 h (n-1).
4. Finite T, **any h**: |log(B_T / B_inf)| <= tanh(h)^(2T-1) osc(v), v the limit's column potential;
   for h <= 0.2, osc(v) <= phi(W) <= 1.25 h^2, so the gap is <= 1.25 h^(2T+1).

Scales the rules read: forward B = (1/n)(1 + Zh + O(h^2)); Jacobian J = (1/n) P(x)P (1 + O(h)),
||J||_2 = 1/n, ||J||_F = (n-1)/n. For i.i.d. N(0, sigma^2) logits: E B = 1/n exactly (eps = 0, any T: unit column
sums and row exchangeability); E[v_a v_b] = sigma^2 P_ik P_jl + O(sigma^4) for v = nB - 1, i.e. the engine's four
pair kinds same / row / col / other = sigma^2 times (1-1/n)^2, -(1-1/n)/n, -(1-1/n)/n, 1/n^2 (n = 4: 0.5625 sigma^2
for `v_same`); E[J^T S J] = n^-2 (P(x)P) S (P(x)P) + O(sigma^2) ||S||.

## Proof sketch

- Fixed point. n B_ij = exp(Zh_ij + u_i + v_j). Unit row means give u_i + mean(v) = -rowmean_i phi(w), columns
  likewise, the grand mean fixes the constant: u_i + v_j = -(R phi(w))_ij.
- (1). phi(w) is in [0, phi(W)], so |R phi(w)| <= 2 phi(W) and W - 2 phi(W) <= h. The left side increases up to
  W = ln 1.5 where it is 0.216 > 0.2; along t -> t Z the solution is continuous from W = 0, so it stays on the lower
  branch: W <= 0.3, there phi(W) <= 0.554 W^2, hence W <= h / (1 - 0.333) = 1.5 h.
- (2). n B - 1 - Zh = (I - R) phi(w), entries within 2 phi(W) <= 2.5 h^2. For R2: phi(w) - Zh^2/2 =
  f (2 Zh + f)/2 + psi(w) with f = w - Zh, |f| <= 2 phi(W), |psi| <= W^3 e^W / 6; ||I - R||_inf <= 4.
- (3). d w = d Zh - R (phi'(w) ∘ d w); R has Frobenius norm 1 and |phi'(w)| <= kappa = e^W - 1 <= 2.03 h, so
  ||d w||_F <= ||d Zh||_F / (1 - kappa). n dB = d Zh + (I - R)(phi'(w) ∘ d w) gives kappa / (1 - kappa) <= 3.2 h, and
  (2 phi(W) + h kappa) / (1 - kappa) <= 7 h^2 for the first-order remainder.
- (4). The kernel exp(Z) has projective diameter <= 4 h, so each half-step contracts Hilbert's metric by
  tanh(h) (Birkhoff); the start b = 1 is osc(v) from the limit; unit column sums of both matrices remove the scalar.

## Limits of the result

- Deterministic in h. Under Gaussian logits h grows like sigma sqrt(2 log(2 n^2)), so the sigma range in which
  the bounds apply shrinks like 1 / sqrt(log n); a moment certificate needs the complement handled separately
  (as P474 does at n = 4).
- The constants are crude: observed worst / bound is 0.21 (R1), 0.02 (R2), 0.32 (J0), 0.14 (J1).
- At n = 2 the first-order Jacobian term is identically zero (n J - P(x)P is O(h^2)).
- This is not a replacement for `sinkhorn_moments` (n = 4, degree 10, arb enclosures): it gives the sigma^0 and
  sigma^2 coefficients for any n and nothing beyond.

## Numpy check (`check_sinkhorn_expansion.py`)

n in {2, 3, 4, 8, 16, 32}, h in {0.01, 0.05, 0.1, 0.2}, five logit shapes (Gaussian, sign, diagonal, rank one, one
hot); Jacobians by complex step for n <= 16, on the executed T = 20 map.

1. Every bound holds (ratios above).
2. Log-log slopes in h: 1.994, 2.996, 1.000, 1.998 (expected 2, 3, 1, 2).
3. eps = 1e-6, measured: n |B_eps - (1 - eps) B_0| / eps = 0.40, 1.55, 3.07 at n = 4, 16, 32, h = 0.1 (about n h).
4. Monte Carlo, sigma = 0.03, n = 4 / 16 / 32, one seed: pair moments match sigma^2 P_ik P_jl inside 6 sd plus
   3 sigma^4; |E v| ~ 3e-17.
5. **Negative control**, h in {2, 4, 8}: the same sweep must fail and does: W <= 1.5 h (ratio 1.48), the
   order-2 truncation is 11 times worse than the uniform matrix's own error (ratio 44 against a quarter), the Jacobian
   remainder is 8.4 times ||n J(0)||, the T = 20 gap is 2.5 instead of < 1e-9. The any-h bound (4) still holds there.
   The absolute bounds C h^k cannot be the control: B is bounded and C h^k is not, so they hold vacuously at large h.

## Code location

- Consumer: `tensor_engine/sinkhorn_moments.py` (`STREAMS = 4`, line 31; `premises`, `_entries`, `forward`,
  `backward`). An any-n leading-order path would supply `sc["v_same" | "v_row" | "v_col" | "v_other"]`'s sigma^2
  coefficient and `c.g`'s sigma^0 Jacobian from the closed forms above, and refuse beyond what is bounded.
- Claim home: `tensor_engine/claims/sinkhorn_sensitivity.py`, proofs beside
  `formal/TensorEngine/Proofs/SinkhornSensitivity/` (its `HessianUniform.lean` and `Taylor.lean` were not read
  here; whether they already cover part of this is unchecked).
- The spread premise is the existing `BOUNDED_LOGITS` / `assumptions.SINKHORN_RANGE_CHECK`, read on Zh.

## Not done

Lean statement, referee, finite-T Jacobian proof, eps > 0 proof, sigma^4 coefficients, comparison with the engine's
n = 4 arb coefficients (python-flint is not installed here; not run).
