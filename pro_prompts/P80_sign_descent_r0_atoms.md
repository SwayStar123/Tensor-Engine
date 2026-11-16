I need to know when, at a wide network's initialisation, sign descent's first step sees gradient entries that are exactly zero with positive probability, and how that changes the expected curvature of the held-out loss along the step. The result will become an engine rule (derive or refuse), and later a Lean 4 + Mathlib proof.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample and the strongest true replacement. Write everything in your reply; don't put proofs in attached files. If you settle the targets, go further: give the most general statement you can.

## Setting
- **Width and init.** Width m → ∞, with batch size B, sequence length T, depth and vocabulary size K fixed. μP initialisation: weights i.i.d. N(0, σ²/fan_in). The readout R ∈ ℝ^{K×m} is i.i.d. N(0, λ_R²/m²), untied and used only at the output. As a separate case, R = 0 exactly.
- **Data.** Inputs are sequences of tokens from a finite vocabulary, so identical feature rows (for example, the same token at position 0) occur with positive probability. Targets come from a declared law.
- **The step.** One step on a training batch: θ_h ← θ_h − c·η_h·u_h for a parameter group h. The step is either sign descent, u = sign(g), or damped Adam, u = g/(|g| + ε_A).
- **Gain and curvature.** L_held(c) is the loss on an independent held-out batch after the step. Define a = −dL_held/dc and b = d²L_held/dc², both at c = 0. With ḟ the logit tangent, r = p − e_y and H = diag(p) − ppᵀ, we have a = −E[rᵀḟ] and b = E[ḟᵀHḟ] + E[rᵀf̈].
- **Leading order.** "r⁰" means the m → ∞ limit at fixed everything else. At r⁰ the logits vanish, so p = 1/K.

## Known example (proved; quote it)
Take one token, K = 2, B = 2, class-1 probability q ∈ (0, 1), i.i.d. standard Gaussian features, and the readout group under sign descent with readout factor λ/m. Put μ = √(2/π). Then:
- A_zero = A_Gauss = λμ(2q − 1)²;
- B_zero = [q² + (1 − q)²] λ²μ², but B_Gauss = λ²μ².

The reason: a balanced training batch (probability 2q(1 − q)) has gradient exactly 0 at R = 0. At a Gaussian readout, though, its gradient is proportional to p₁ − ½. That gradient's magnitude vanishes as m → ∞, but its sign stays ±1 almost surely. Monte Carlo agrees: 0.369 against 0.637 at the example's parameters.

A general rule was claimed but not shown: on the event that the leading gradient vanishes, keep the Gaussian fluctuation of √m·f. Then A_Gauss = A_zero and B_Gauss = B_zero + E[WᵀH₀W] ≥ B_zero, where the extra Gaussian environment W has dimension at most rank(C_train)(K − 1).

## Targets
1. **When atoms occur.** Characterise exactly when a sign or Adam group's r⁰ gradient entries are zero with positive probability at this init. Examine at least:
   - repeated identical feature rows whose residuals r₀ = 1/K − e_y balance across the batch;
   - hidden groups, whose r⁰ gradient is a backward kernel times a forward feature;
   - groups whose features are exactly zero on some rows, such as zero-initialised branches, or masked or causal rows.

   Give necessary and sufficient conditions in terms of the data law, K, B and the architecture.
2. **The correction.** State and prove the general rule above, for any group, not only the readout: E a unchanged, and E b gains E[WᵀH₀W]. Define W precisely, prove the dimension bound, and give the remaining integral's closed form or quadrature with an error bound.
3. **Damped Adam with scaled ε.** Let ε_A/s_m → ε* > 0, where s_m is the gradient's typical scale. Does the correction vanish, so that E a and E b are continuous in the readout's scale, to O(1/m)? Give E a and E b as functions of ε*, and their limits as ε* → 0 and ε* → ∞.
4. **A decidable condition.** State a condition that an engine can decide from the computation graph and the declared data law, telling whether a group is at risk of atoms. A sufficient condition is enough if the exact one isn't checkable. For example: "some two training rows that can be identical with positive probability enter the group's gradient with residuals that can sum to zero."
