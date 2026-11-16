I need the sharp finite-width expansion, to O(1/m) with an explicit O(m^{-2}) remainder, of the first-step gain and curvature of a held-out cross-entropy loss in a minimal residual model. A scaling engine computes the ratio κ = E b / E a in the width limit and needs its finite-width correction. Existing bounds give only an m^{-1/2} rate; a Monte Carlo says the true error is O(1/m). The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit constants and the polynomial in K made explicit. If a target is false, give the counterexample and the corrected statement. Write everything in your reply; don't put proofs in attached files. If you settle the targets, go further: give the expansion to O(m^{-2}), and the same expansion for a sign-descent step on W_o.

## Setting
- **Model.** h = x + α W_o y and f = R h ∈ ℝ^K, where:
  - x ∈ ℝ^m is deterministic, with ‖x‖²/m = C_x;
  - W_o ∈ ℝ^{m×m} has i.i.d. N(0, σ_o²/m) entries;
  - R ∈ ℝ^{K×m} has i.i.d. N(0, 1/m²) entries;
  - y ∈ ℝ^m is random, independent of W_o and R, and Q = ‖y‖²/m has moments q_p = E Q^p.
- **Loss.** Cross-entropy with a deterministic target class j. The held-out example is the same as the training example (one example), and the step uses the training gradient.
- **The step.** One SGD step on W_o with learning rate η, along the direction frozen at init: W_o(c) = W_o − c·η·∇_{W_o} L. Then, with G = m RRᵀ ∈ ℝ^{K×K}, r = softmax(f) − e_j and H(f) = diag(p) − ppᵀ:
  - a = ηα² Q rᵀ G r;
  - b = η² α⁴ Q² rᵀ G H(f) G r.
- **Facts you may quote (proved):**
  - G is Wishart: E[GJG] = (1 + 1/m) J + tr(J) I/m for symmetric J.
  - E r₀ᵀ G H₀ G r₀ = w_K (1 + K/m) exactly, where r₀ = 1/K − e_j, H₀ = I/K − 11ᵀ/K² and w_K = (K−1)/K².

## Targets
1. With φ₁ = C_x + α²σ_o² q₂/q₁, prove that:
   - E a = η α² q₁ (K−1)/K · [1 + φ₁/(K m) + ρ_a];
   - E b = η² α⁴ q₂ (K−1)/K² · [1 + K/m + ρ_b];
   - |ρ_a|, |ρ_b| ≤ C · poly(K) · m^{-2}, with C and the polynomial explicit, stating which moments of Q are used.
2. Prove or refute that the O(1/m) contributions of the logits to E b cancel exactly. A Monte Carlo suggests that fᵀH₀³f contributes (K−1)σ²/K³ and −r₀ᵀ(H₀f)(H₀f)ᵀr₀ contributes −(K−1)σ²/K³.
3. Hence give κ_m = E b / E a = (η α²/K)(q₂/q₁)·[1 + (K − φ₁/K)/m + O(m^{-2})] with an explicit remainder. Also give the smallest m, as a function of K and φ₁, at which the bound is non-vacuous.
