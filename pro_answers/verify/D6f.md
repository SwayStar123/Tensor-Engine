# D6f referee (Claude Opus, native, 2026-11-27), verdicts in brief

## Proved, at small gain
- **Floor:** every executed and cavity path has RMS ≥ r0/2 with probability ≥ 1 − exp(−(8−2log9)n) per matrix (ε-net, ‖W‖ ≤ 8s). The condition is |a|(8σ2+η) ≤ r0/2.
- **Cavity sizes:** K_X, K_V = O(h).
- **K_S for the trained suffix covector:** by sol's route (Gaussian query conditioning plus Stein, Hölder, in fourth moment). It needs a line-by-line referee: the C_D fourth-norm transfer to the empirical span, the n^{1/4} spike factor, and the 1_E localisation.
- **Counterexample excluded:** astra's τ=L² counterexample needs a free head variance; a fixed τ excludes it.
- **Exact finite-width cavity-mean formulas.**

## Practical meaning: none
- The gain range g < r0/(2σ2+η) (≈0.15) means the residual sum is smaller than the embedding, so a realistic a* is very likely outside it. The restriction comes from the triangle-inequality proof.
- The constants are e^3–e^8 up to e^54.
- There is no n≫L rate. It is a qualitative O(1/L) mechanism only.

## d6 still not proved
- **The failures are valid:**
  - sol's oscillating overlap (the risks differ by 4c, not 2c);
  - astra's zero-label flat risk.
- **The fixes:**
  - The Gram-convergence fix is too weak, because entrywise Adam needs convergence of the joint empirical coordinate law in W2 (the TP input condition).
  - R∞'' ≥ κ at a* ≠ 0 inside the small-gain range is a stated assumption.
- **Missing:**
  - (A) the depth-limit comparison dynamics, a forward–backward McKean–Vlasov system at T=1;
  - (B) cavity tracking to O(h);
  - (C) the same for the gain derivative, uniformly.

## Plain Adam and T=2
- **Plain Adam:** the raw L² sign change is Θ(√h); only a weighted Taylor remainder works.
- **T=2:** the second training adjoint is a trained adjoint, so the machinery must be redone.

## Next, if continued
(A)+(B) under the joint-law input condition: a deterministic forward–backward recursion for the cavity context, with O(h) tracking.
