I need the limit logit kernel recursion and convergence premises for the first SGD step on the projections of a causal softmax attention block in a wide μP residual RMSNorm network. A scaling engine computes the first-step gain and curvature in the width limit and must state their finite-width error. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample and the strongest true replacement. Write everything in your reply; no attached files. If you settle the targets, go further: the strongest general statement you can prove.

## Base network, step and known facts (SGD case)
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

## Problem
- **Network.** Replace each MLP block of the base network by causal attention over P positions: Attn(z) = W_o Σ_{t′≤t} softmax_{t′}(q_tᵀk_{t′}/d_h) v_{t′}, where:
  - q, k and v are per-head projections W_q, W_k, W_v of N(z), with entries N(0, σ²/n);
  - the head dimension d_h is fixed, with H = n/d_h heads;
  - W_o has entries N(0, σ²/n).

  Keep the final RMSNorm and the N(0, 1/n²) readout.
- **Targets.** For SGD on each of W_q, W_k, W_v and W_o:
  1. give the limit logit kernel as an explicit recursion. At fixed d_h the scores stay random in the limit, so the recursion is an expectation over the d_h-dimensional head law;
  2. prove, with explicit constants, the four premises ‖T_n − T∞‖_{L²} ≤ E/√n, sup_n E‖T_n‖⁴ ≤ M4², sup_n E‖W_n‖² ≤ M_W², and E‖W_n − W_n⁰‖ ≤ D/√n (W_n⁰: training residuals replaced by r⁰), or give a counterexample;
  3. state where the uniform-integrability of T_n fails, if anywhere.
