I need an exact characterisation of the sign of the Newton–Schulz quintic's mean linear response ("susceptibility") to Gaussian gradient noise whose covariance is near low rank, and how damping ε moves it. A scaling engine must decide from a sampled gradient covariance whether the Muon batch/duration rule's premise holds. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample (with rigorous enclosures) and the strongest true replacement. Write everything in your reply; no attached files. If you settle the targets, go further: the strongest general statement you can prove.

## The map
- **Setting.** p(t) = 3.4445t − 4.7750t³ + 2.0315t⁵ (exact decimals), q = p∘p∘p∘p∘p. For G ∈ ℝ^{m×n} with thin SVD U diag(s) Vᵀ and ε ≥ 0, Φ(G) = U diag(q(s_i/(‖G‖_F+ε))) Vᵀ.
- **Facts you may use:**
  - q > 0 on (0,1], q(t) ≥ (17/25)t on [0,1], q′(0) = a⁵ ≈ 484.9.
  - q′ takes both signs; for example q′(1/√2) ≈ −1.88 and q′(1/2) ≈ −5.44.
  - Φ is odd, bi-orthogonally equivariant, and 0-homogeneous with ε co-scaled.
- Susceptibility: for G ~ N(0, Σ), J_Σ = d/dμ E[Φ(μ+G)] at μ = 0, a linear map on ℝ^{m×n}; "positive" means sym J_Σ ≻ 0.

## Problem
- **Setting.** The map Φ is as defined above. Σ = F Fᵀ + δI with rank F = k, and ε = ε₀√tr Σ.
- **Ask:**
  1. Prove that as δ → 0 at ε = 0, J restricted to range(F)⊥ → E[1/χ_k]·E_{ŵ∈S^{k−1}}[sym DΦ(Fŵ)]|_{⊥} for k ≥ 2, and diverges like log(1/δ) times DΦ(Â) for k = 1. Give rates.
  2. **Generic negativity.** Numerically, random rank-2 F gives a negative least eigenvalue at 4×4 through 16×16 (−0.3 to −13.5 rms), and rank-8 or rank-31 F gives a positive one.
     - Prove or refute: for generic F, the limit is indefinite for k ≤ k₀(m,n) and positive definite with high probability for k ≥ k₁(m,n).
     - Find k₀ and k₁ explicitly or asymptotically.
  3. **Hurwitz–Radon subspaces** (every nonzero element a scaled orthogonal matrix, e.g. the 4-dim quaternion one at 4×4). The limit is negative iff q′(1/√h) < 0 combined with the share of symmetric directions: 4×4 is negative at κ ≈ 101. Prove this with the exact constant.
  4. **Damping.** On the 2×2 family with dominant plane = traceless symmetric matrices, the sign change is at κ ≈ 846 at ε₀ = 0 and κ ≈ 20–25 at ε₀ ≈ 0.5, with positivity again at ε₀ = 1. Characterise the set of (κ, ε₀) where J ≻ 0. Also find the infimal ε₀* above which J ≻ 0 for every law; a rigorous one is 310, and a heuristic is ≈ 1/t*, where t* is q′'s first zero.

