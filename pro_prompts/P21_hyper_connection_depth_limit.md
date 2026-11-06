I need the depth limit of residual networks whose streams are mixed by a learned, input-dependent, nearly doubly stochastic matrix (manifold-constrained hyper-connections, mHC). It decides how the learning rates and multipliers of such networks must scale with depth for hyperparameters to transfer across depth. It will be formalised in Lean 4 + Mathlib.

Give the complete end-goal result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, and use named lemmas, explicit constants and explicit exponents. If the target is false, give the counterexample and the strongest true replacement. Generalise where you can.

## The width-limit recursion (take as the model; a separate result supplies it)
There are n fixed streams and L blocks. Write τ = ℓ/L. At infinite width each stream coordinate is an exchangeable random vector X_ℓ ∈ ℝ^n (one entry per stream). Given finitely many scalar summaries of the current state, the block-ℓ mixer is a random n×n matrix
M_ℓ = S(α·Z_ℓ + b),
where:
- Z_ℓ ∈ ℝ^{n×n} is a Gaussian readout whose covariance is a continuous function of the second moments of X_ℓ;
- b is a static bias;
- α is a scalar gate;
- S is the executed Sinkhorn map: A = softmax_row(·) + ε, then a column normalisation, then K − 1 rounds of row and column normalisation, each x/(Σ + ε), with ε = 1e-6 and K = 20.

The update is X_{ℓ+1} = M_ℓᵀ X_ℓ + L^{−γ} c_ℓ · F_ℓ(aᵀ X_ℓ), where F_ℓ is a block with Θ(1) output and a, c are pre / post weights from similar gated readouts. In the published configuration α = 0.01 at every size, and the gates are trained. The initialisation of b is not specified; consider both:
- **(R1) mixing with a spectral gap:** b = 0 or any b for which M_ℓ stays near a fixed matrix whose deviation-from-mean contraction is < 1. The streams' deviation from their mean is killed geometrically.
- **(R2) near-identity mixing:** b large on the diagonal, or b scaled with L, so that M_ℓ = I + L^{−β} G_ℓ + … for a generator G_ℓ.

Training is a fixed number t of steps in a maximal-update parametrisation in width. The question is only the depth exponents.

## Take as given (proved elsewhere; don't re-prove)
- **The finite feedback expansion (P18).** Compare two parameter snapshots. The stream change obeys Δ_{ℓ+1} = (A_ℓ + B_ℓ)Δ_ℓ + f_ℓ:
  - A_ℓ transports the previous change (M_ℓᵀ);
  - B_ℓ is the mixer's change through its dependence on the stream (the feedback);
  - f_ℓ is the block's write plus the mixer's parameter change acting on the stream.
  Unrolled, Δ_L = Σ_{k≤L} V_k, where V_k is the sum of paths with k feedback occurrences. The tail after r feedback occurrences is bounded by S·P·λ^{r+1}/(r+1)!·e^{λ}, with P = Π max(1, ‖A_ℓ‖), λ = Σ ‖B_ℓ‖/a_ℓ and S = |Δ_0| + Σ|f_ℓ|. The coefficients are not determined by the initialisation.
- **Sinkhorn sensitivity (P19).** For 0 < ε ≤ ½:
  - the column sums c_K of S satisfy ‖Dc_K‖ ≤ ε C₁ ρ^{K−1}, with C₁ and ρ < 1 explicit in the logit range H and independent of n;
  - ‖D log S‖ ≤ 2 + 8/δ, uniformly in K.
  So the mixer's change annihilates the stream mean up to ε C₁ ρ^{K−1}, and its operator norm is O(α) times the readout's change.

## Target
1. **Nondegenerate depth limits.** For each of R1 and R2, find the exponents γ (write), β (mixing generator), and the depth exponents of the gate α and of the lr of the mixer's projection, such that as L → ∞:
   - the forward stream has a nondegenerate limit (an ODE or SDE in τ for R2; for R1, describe what survives);
   - every block's update moves its output by Θ(1/L), and the total by Θ(1);
   - the cumulative feedback gain λ = Σ_ℓ ‖B_ℓ‖ stays bounded, so P18's expansion converges uniformly in L.
   Prove the limit, or identify exactly which quantity diverges.
2. **The published choice.** Does α constant in L (= 0.01), with the published structure, give a nondegenerate depth limit, a degenerate one (the mixing freezes or the streams collapse), or no limit? If it collapses, at what depth does the mixing's effect become negligible?
3. **The feedback in the limit.** In the limit, does the feedback B contribute at leading order, or does it vanish? If it contributes, give the limiting equation for the stream change: a linear ODE in τ with a feedback term. Say whether its solution's size is fixed by quantities known at initialisation (compare P18: at finite L it is not).
4. **Generality.** Restate for any residual mixer M = S(α Z + b) with S smooth into (nearly) column-stochastic matrices, isolating where Sinkhorn's ε, K and the entry floor enter.

Beyond these: the joint width–depth limit, and the same question when the mixer is replaced by a stream-dependent gate on the residual (a highway gate).
