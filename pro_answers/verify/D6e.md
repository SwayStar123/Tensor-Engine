# P154 referee (Claude Opus, native, 2026-11-27), verdicts in brief

## Counterexamples (both correct)
- **Astra:** a head correlated with the sum of writes, with N(0,1) marginals. It gives R'(0) ∝ L^-1/2 (√L·E⟨w,u'⟩ ≈ 0.62).
- **Sol:** a shared Pareto head amplitude K with E K³=∞. The risk error is L^{2−ν}; a (3+δ)-th moment kills it.

## Standard-init hypothesis
- **Form:** head i.i.d., centred, symmetric, sub-Gaussian and independent of the hidden matrices and embeddings; embeddings fixed with RMS ≥ r0, or i.i.d.
- **Excludes:** both smoothed counterexamples.
- **Misses:** sol's plain-Adam exact-fit counterexample (an L≫n effect), which needs a margin on the training residual and width-first R2 (n≫L), not uniform-in-width.

## Plain Adam
The deterministic-radius rate does not imply the random-radius one. The right condition: E[|T|1{|x|≤r} | D] ≤ κ(D) r with E[κ(D)D²] < ∞, or astra's (1+D)^p with p>2.

## Astra's reduction (not a proof)
- **Proved:** the cavity lemma |E⟨S,V−b⟩| ≤ (M_S K_V + K_S M_V) h; the C¹ telescoping; DN ≤ 1/r0 and D²N ≤ 3/r0²; the Adam tangent jump 4|Sv|/ε².
- **Open:** width-uniform O(h) conditional-L² bounds on K_S and K_V (the one-layer-removal change of the trained suffix covector and of the executed increment), and matching the cavity mean b to the deterministic drift. Nothing at T≥2.

## Lookup floor
- **Astra:** ρ ≥ ρ(e_s) − o_P(1) for the mean comparison streams only (scalar Gaussian independent head, frozen embeddings with RMS ≥ r0, T=1). No tail control.
- **Sol:** covers the actual paths, but only at small gain.

## Strongest theorem
G1, plus a conditional two-matrix smoothed-Adam O(1/L) under (H) + K_S, K_V = O(h) + moment bounds.

## Next
- **Theory:** one target, the K_S cavity estimate (independent symmetric Gaussian head, smoothed Adam, T=1, width-first).
- **Empirical check, now worth more:** hypergradient error vs L (L^-1 vs L^-1/2) at n≫L under standard init; plain Adam with a residual margin; log min ρ.
