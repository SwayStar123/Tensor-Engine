I need the exact finite-V bias of a particle estimator of a wide network's first-step gain, curvature and their ratio κ, together with an estimator that is unbiased at every V (or has bias O(V⁻³)). A scaling engine replaces each width-n average by an average over V i.i.d. particles. It currently corrects the bias by extrapolating from widths V and 2V, which leaves an unknown remainder. The result will be implemented and formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit constants. If a target is false, give the counterexample and the corrected statement. Write everything in your reply; don't put proofs in attached files. If you settle the targets, go further: give the general rule for a program built from i.i.d. particle means passed through smooth maps (normalisers, softmax) and products, including which statistics must be computed exactly for an unbiased estimator to exist.

## Setting
- **Particles.** Particles i = 1..V are i.i.d. pairs (w_i, ρ_i), with w_i ~ N(0, I/d₀) and ρ_i ~ N(0, I_K).
- **Inputs and features.** The inputs x_T (training) and x_H (held out) are fixed, and h_i(x) = tanh(w_i·x).
- **The normaliser.** q̂(x) = V⁻¹ Σ_i h_i(x)² + ε, with ε > 0. Fix r₀ = 1/K − e_y and H₀ = I/K − 11ᵀ/K².
- **The tangent** (for one SGD step on the w's, logits through an RMSNorm):

  ḟ_V = −η (x_T·x_H) V⁻¹ Σ_i ρ_i (ρ_i·r₀) φ′_{H,i} φ′_{T,i}/√(q̂_H q̂_T) + the RMSNorm cross terms −h_i (Σ_j h_j Δ_j)/(V q̂^{3/2}),

  where φ′_{x,i} = 1 − h_i(x)² and Δ_i is the step on particle i.
- **Estimators.** â = −r₀·ḟ_V, b̂ = ḟ_Vᵀ H₀ ḟ_V and κ_V = E b̂/E â. The V → ∞ limits are A, B and κ = B/A.

## Facts you may quote (proved)
- For an average of i.i.d. tangent particles followed by a quadratic contraction, E b̂ = B + d/V exactly, with d the single-particle variance term. The U-statistic (off-diagonal pairs only) is exactly unbiased.
- Cross-fitting the *full* program, with its empirical normalisers, is biased at O(1/V).
- The readout Gram G_V = V⁻¹ Σ ρ_i ρ_iᵀ is Wishart: E[G_V J G_V] = (1 + 1/V) J + tr(J) I/V. So a readout second moment formed from particles carries the relative factor 1 + K/V.
- For mean-one Z with E Z² = 1, E[1/mean_V(Z²)] = V/(V−2).

## Targets
1. **The 1/V and 1/V² coefficients** of E â, E b̂ and κ_V, given exactly in terms of particle moments. Say how they scale with K. The engine runs at K up to 5·10⁴ with V ≈ 64.
2. **An unbiased estimator of B and of A** at every V ≥ 2, or one with O(V⁻³) bias, with its variance. Candidates: U-statistics carried through the normaliser, a delete-one jackknife, or replacing q̂ by its exact population value. Say which upstream statistics must be computed exactly, rather than from particles, for exact unbiasedness.
3. **Richardson extrapolation.** Give the residual of 2κ_{2V} − κ_V, and of the three-width extrapolation using V, 2V and 4V. Say for which V/K the difference |κ_V − κ_{2V}| upper-bounds |κ_{2V} − κ|.
4. **Sign steps.** For sign(·) applied to a particle-averaged quantity with mean μ and standard deviation σ/√V: does E[sign] have a power-series expansion in 1/V uniformly in μ? If not, give the correct expansion, which is non-uniform near μ = 0, and say what it implies for the bias of a sign-descent κ estimator.
