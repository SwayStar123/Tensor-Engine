I need explicit finite-width error bounds and first-order correction terms for a proved infinite-width result about the readout group's first sign-descent step at initialisation when the leading gradient has exact-zero atoms. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim
**proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the
counterexample and the strongest true replacement. Write everything in the reply; no attached files.

## Common setting (definitions of a, b, r, H)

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


Setting:
- readout-only first step, sign descent;
- features with i.i.d. columns (V_j, H_j) ~ ν;
- R = (λ_R/m)Z, step factor λ/m;
- exact-tie atoms;
- the limit result is E a = A₀ and E b = B₀ + E[WᵀH₀W], with W_k(F) = −λ·E_ν[H·1{G_k(V) = 0}·sign(Vᵀ(FH₀)_{:k})]
  and F = λ_R C^{1/2} Z.

Give:
1. Explicit finite-m error bounds for E a_m and E b_m, under a declared small-ball condition on the law of |a_kᵀV|/‖V‖
   near 0. Expected order m^{-1/2}.
2. The first-order term a₁/√m with a₁ = E[−(H₀F_held)ᵀW], and the analogous first-order term for b.

Monte Carlo reference values (known example: one token, K = 2, B = 2, q = 0.7, λ = λ_R = 1):

| m | 64 | 256 | 1024 | 4096 |
|---|---|---|---|---|
| E[a_G − a_lead] | 0.0210 | 0.0139 | 0.0086 | 0.0031 |
| ± | 0.0026 | 0.0026 | 0.0026 | 0.0026 |
| a₁/√m, a₁ = 0.189 | 0.0236 | 0.0118 | 0.0059 | 0.0030 |
