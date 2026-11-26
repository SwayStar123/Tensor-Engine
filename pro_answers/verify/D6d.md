# P153 referee (Claude Opus, native, 2026-11-27), verdicts in brief

## Counterexamples (both correct, verified numerically)
- **Sol:** a vanishing embedding (input RMS 1/n) makes ρ=aσ/√L, and RMSNorm's 1/ρ gives an L^-1/2 hypergradient error. Not realistic.
- **Astra:** the held-out terminal stream (S+c_L)b+δZ. The trained drift cancels the input direction on the strip S≈−c, so the terminal RMS is ~L^-1/2 with positive density. Input RMS bounded below does not imply terminal RMS bounded below. φ≡1 is not essential; the essential feature is a held-out law with a continuous amplitude along a direction the drift cancels.
- A token-lookup LM (finite set of terminal streams) is not covered, but its terminal RMS floor is unproved.

## Minimal hypothesis (H)
Every RMSNorm input on the comparison streams (training and held-out) has RMS ≥ r0>0, uniformly in L and in a near a*, with tail control at finite width. The weaker form P(ρ≤r) ≤ C r^k: k>2 gives O(1/L), k=2 gives O(log L/L). Under (H), R2 at T=1 is only conjectured (O(1/L) expected for smoothed Adam).

## Small-ball (correct)
- P(|UV|≤r) ~ (2/π) r log(1/r).
- The weighted versions are linear.
- Astra's masked-coordinate failure is harmless.
- E[1/r]=∞ for a repeated example, so G3's multi-step inverse-radius condition is generically false.
- Fix: restate G3 with the actual crossing weight, E Σ|T_ij||Δx_ij|1{|x_ij|≤|Δx_ij|} ≤ Ch².

## Other results
- **§3:** correct but auxiliary. (7) at T≥2 is unproved in both.
- **§5:** the Talay–Tubaro correction a_L = a* − c_R'/(L R∞''), conditional on a closed finite-dimensional state with uniform moments (not shown for the network). Terminal s², d² don't determine it.

## Strongest theorem
G1 (T=1, one example, plain Adam, Gaussian W1, zero-init W2, R∞''≥κ), which implicitly needs a nonzero terminal stream. With two nonzero matrices: false without (H), conjectured under it.

## Next
Prove (7) and R2 at T=1 under (H): smoothed Adam, tanh, two nonzero Gaussian matrices, one training and one held-out example, with the suffix weight inside the conditional expectation. Then plain Adam with the crossing weight = suffix sensitivity × tangent jump.
