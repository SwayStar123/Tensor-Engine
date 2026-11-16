I need the first-step gain and curvature of the held-out loss under sign descent at a wide network's initialisation, on data events where the leading gradient cancels only in the infinite-width limit (limit-only ties), not at finite width. The result will become an engine rule and later a Lean 4 + Mathlib proof.

Give complete results with full proofs. Label every claim
**proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the
counterexample and the strongest true replacement. Write everything in the reply; no attached files.

## Common setting

Setting:
- Width m → ∞. Batch size B (N loss rows), K classes, depth and sequence length fixed.
- μP initialisation: hidden weights i.i.d. N(0, σ²/fan_in). Readout R = (λ_R/m)Z, Z i.i.d. N(0, 1), untied, read
  only at the output: logits f_i = R x_i(θ), with x_i the final features.
- One first step on a hidden parameter group h (all coordinates indexed by the width axis, e.g. an m × m matrix),
  sign descent: θ ← θ − c·η_h·sign(g).
- a = −dL_held/dc and b = d²L_held/dc² at c = 0, on an independent held-out batch:
  - a = −E[rᵀḟ] and b = E[ḟᵀHḟ] + E[rᵀf̈], with r = p − e_y and H = diag p − ppᵀ;
  - at the m → ∞ limit p = 1/K, r₀ = 1/K − e_y and H₀ = (I − 11ᵀ/K)/K.
- The "leading model" uses the leading gradient G = Σᵢ r₀ᵢᵀ R Jᵢ, where Jᵢ = ∂xᵢ/∂θ_e, with sign(0) = 0.
- An *exact-tie atom* is a data event of positive probability on which Σᵢ r₀ᵢᵀ R Jᵢ = 0 identically at every finite
  width. Example: N identical token sequences with label counts balanced, n_k = N/K for every k.


Further setting: as above, but the leading cancellation holds only in the m → ∞ limit. At finite width the relevant feature
combination is m^{-1/2}·Y + o(m^{-1/2}), where Y is the features' CLT fluctuation (even under R ↦ −R). The readout
fluctuation is m^{-1/2}·F (odd). Example: causal uniform attention without positional encoding, where rows "AB" and
"BA" at position 1 tie in the limit.

Give:
1. The limiting sign on the tie event, which is the sign of a sum of an even and an odd Gaussian part.
2. The corrected W, and whether E a changes (W is no longer odd).
3. The increment to E b and the dimension of the Gaussian environment, with the joint law of (Y, F) expressed through
   Tensor-Programs second-order (fluctuation) quantities.
4. A worked example: one causal attention layer, uniform in the limit, then a linear readout; K = 2; batch {AB, BA}
   with labels (1, 2) at position 1.

