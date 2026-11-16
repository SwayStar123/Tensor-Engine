I need an explicit O(1/n) bias bound for the logit tangent kernel of a wide μP residual RMSNorm network after one SGD step at initialisation, and the resulting O(1/n) rate for the first-step gain and curvature of the held-out loss. A scaling engine computes these in the width limit and states the finite-width error; numerically the rate is 1/n with coefficient about 12 times the limit. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample and the strongest true replacement. Write everything in your reply; no attached files. If you settle the targets, go further: the strongest general statement you can prove.

- **Network.** A residual network of width n: x⁰ = W⁰x, then x^{ℓ+1} = x^ℓ + αW_down^ℓ φ(W_up^ℓ N(x^ℓ)) for ℓ = 1..L, then f = R·N(x^L) ∈ ℝ^K.
  - N(z) = z/√(‖z‖²/n + ε), with ε > 0 fixed and no gains.
  - W⁰ has entries N(0, σ²/d₀) and ‖x‖² ≤ d₀M_x.
  - W_up^ℓ ∈ ℝ^{rn×n} has entries N(0, σ²/n); W_down^ℓ ∈ ℝ^{n×rn} has entries N(0, σ²/(rn)).
  - R has i.i.d. N(0, 1/n²) entries, is untied and is used only at the output.
  - φ ∈ C⁵, with |φ^{(j)}(u)| ≤ C_φ(1+|u|)^p for j ≤ 5.
- **Step and jets.** One SGD step from init on W_up^{ℓ*} with lr η and the realised cross-entropy residual over a batch (x_i, y_i), i = 1..B. On a held-out (x, y), let T_n = df/dc and W_n = d²f/dc² at c = 0, with H(f) = diag p − ppᵀ, r(f) = p − e_y and r⁰ = 1/K − e_y. Then:
  - b_n = T_nᵀH(f)T_n + r(f)ᵀW_n;
  - a_n = −r(f)ᵀT_n.
- **Known facts (may be used).**
  - T_n = −(1/B)Σ K_n(x, x_i) r_n(x_i), where K_n is the logit kernel.
  - K_n → k·I with k = ηV^L(x,z)/(s_L(x)s_L(z)), where s_j = √(Q^j(x,x) + ε), N_j = Q^j/(s_j s_jᵀ), Q⁰ = σ²xᵀz/d₀, A_j = E φ(G)φ(G′) and Ȧ_j = E φ′(G)φ′(G′) with (G, G′) ~ N(0, σ²N_j).
  - The recursions are: Q^{j+1} = Q^j + α²σ²A_j; V^{ℓ*+1} = α²σ²Ȧ_{ℓ*}N_{ℓ*}; V^{j+1} = V^j(1 + α²σ⁴Ȧ_j/(s_j s_j)).
  - ‖K_n − kI‖_{L²} ≤ C/√n.
  - The tensor 𝒯_n = η²D²f[J(x′)ᵀa, J(x″)ᵀb] has ‖𝒯_n‖_{L²} ≤ C·polylog(n)/√n.
- **Prove, with explicit constants:**
  1. (bias) ‖E K_n(x,z) − k(x,z)I‖ ≤ C_b/n;
  2. ‖E T_n − T∞‖ ≤ C/n, where T∞ = −(1/B)Σ k(x, x_i) r⁰_i;
  3. |E b_n − T∞ᵀH₀T∞| ≤ C/n and |E a_n + r⁰ᵀT∞| ≤ C/n, allowing polylog factors if needed;
  4. sup_n E‖T_n‖⁴ < ∞, explicitly.
- **Also:** give the exact 1/n coefficient of E b_n for L = 1, or show that none exists in closed form. If any statement is false, give a counterexample and the strongest true replacement. Label each claim proved, heuristic or numerical.

