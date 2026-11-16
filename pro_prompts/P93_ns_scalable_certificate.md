I need a computable certificate, at the scale of real network layers, that the Newton–Schulz quintic's mean linear response ("susceptibility") to a given Gaussian gradient covariance is positive definite. A scaling engine runs this check on a user's model. The result will be implemented and formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample (with rigorous enclosures) and the strongest true replacement. Write everything in your reply; no attached files. If you settle the targets, go further: the strongest general statement you can prove.

## The map
- **Setting.** p(t) = 3.4445t − 4.7750t³ + 2.0315t⁵ (exact decimals), q = p∘p∘p∘p∘p. For G ∈ ℝ^{m×n} with thin SVD U diag(s) Vᵀ and ε ≥ 0, Φ(G) = U diag(q(s_i/(‖G‖_F+ε))) Vᵀ.
- **Facts you may use:**
  - q > 0 on (0,1], q(t) ≥ (17/25)t on [0,1], q′(0) = a⁵ ≈ 484.9.
  - q′ takes both signs; for example q′(1/√2) ≈ −1.88 and q′(1/2) ≈ −5.44.
  - Φ is odd, bi-orthogonally equivariant, and 0-homogeneous with ε co-scaled.
- Susceptibility: for G ~ N(0, Σ), J_Σ = d/dμ E[Φ(μ+G)] at μ = 0; "positive" means sym J_Σ ≻ 0.

## Problem
- **Conjectured (numerically supported, unproved):** for Σ = FFᵀ + δI with rank F = k ≥ 2, at ε = 0 and δ → 0, J restricted to range(F)⊥ tends to E[1/χ_k]·E_{ŵ∈S^{k−1}}[sym DΦ(Fŵ)]|_⊥. Generic rank-2 F gives an indefinite limit (least eigenvalue −0.3 to −13.5 rms at 4×4..16×16); rank 8 and 31 read positive.
- **Setting.** The map Φ is as defined above. The law is Σ = FFᵀ + λP, with F an (mn)×k factor (k ≤ 64) and P a known projector or the identity; m, n ~ 10³ and ε₀ ∈ [10⁻⁷, 1].
- **Known:** certificates of the form λ_min(J) ≥ a₀E[1/(R+ε)]·(…) − E[pointwise residual] are vacuous whenever sym DΦ(G) is indefinite on G⊥ for almost every G. That is almost sure at ε = 0, h ≥ 3.
- **Ask:**
  - Give a certificate for λ_min(sym J) > 0 that keeps the averaging. Example: split J into the range(F) block, the ⊥ block (a ray average over S^{k−1}) and their coupling.
  - Give explicit bias and variance bounds, using variance or Bernstein rather than Hoeffding with range L_q/ε.
  - It must be computable with O(k) SVDs of m×n matrices per quadrature node, plus Lanczos on the ⊥ block.
  - Say what it costs at m = n = 1000, k = 31.

