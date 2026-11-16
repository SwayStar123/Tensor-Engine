I need the first-order (m^{-1/2}) boundary term in the finite-width expansion of the first-step gain of a readout group under sign descent when its leading gradient has exact-zero atoms. A scaling engine reports this correction and currently uses a formula that misses the boundary term on partial ties. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample and the strongest true replacement. Write everything in your reply; no attached files. If you settle the targets, go further: the strongest general statement you can prove.

- Setting:
  - readout-only first sign step, step factor λ/m;
  - R = (λ_R/m)Z with Z i.i.d. N(0,1); K classes; N training rows;
  - feature columns (V_j, H_j) i.i.d. ~ ν, where V ∈ ℝᴺ holds the training features and H the held feature;
  - leading gradients G_k(V) = a_kᵀV, with a_{ik} = 1/K − 1{y_i = k};
  - limit tangent d = T₀ + W, with T₀ = −λE_ν[H·sgn G_k] and W_k(F) = −λE_ν[H·1{G_k = 0}·sgn(VᵀFH₀e_k)];
  - F has independent class columns with covariance λ_R²E[UUᵀ], where U = (V, H), and is correlated with F_held;
  - t = m^{-1/2}.
- Known:
  - E a_m = A₀ + t(α + α_bd(t)) + O(t²);
  - α = −E[(H₀F_held)ᵀW];
  - α_bd(t) = −t⁻¹·r₀ᵀE[d_t − d], where d_t uses the exact sign sgn(G_k(V) + Σᵢ Vᵢ(p_k(tFᵢ) − 1/K)).
- Target 1. Assume a C³ softmax expansion, and that the law of \|G_k\|/‖V‖ away from the atom has a density f_k(0⁺) at 0⁺. Prove α_bd → α_atom + α_cont, with explicit remainders:
  - α_atom comes from the atom stratum. It involves f_{L\|V}(0)·E[Q₂ \| L = 0, V], where L = VᵀFH₀e_k and Q₂ = Σᵢ Vᵢ·½·D²p_k[Fᵢ, Fᵢ].
  - α_cont comes from the continuous part of G_k near zero.
- Target 2. Verify on four examples:
  - (a) one token, K = 2, B = 2, H ~ N(0,1): α_bd = 0;
  - (b) K = N = 4, V = (1,3,0,0), H = 1, held label 1: α_bd = (21/20)·√(2/(3π))·λλ_R;
  - (c) K = N = 2, V = (1, 1+S), H = 1, S = 0 with probability ¼ and Uniform(0,1] with probability ¾, held label 1: α_bd = 2c₀E[(−Q/2)₊], with c₀ = ¾ and Q ~ N(0, 2E(2+S)²); numerically 1.0147;
  - (d) one token, H ~ N(0,1), K = 4, training labels (1,1,2,3), held label law q: α_bd = −λλ_R√(2/π)·Σ_{k tied}(1/K − q_k)·(K−2)/√(2πK(K−1)), which is 0.0551 for q = (0.1, 0.4, 0.4, 0.1).
- Target 3. Give:
  - the analogous b₁, with numerical targets (b) q*/20 where q* = √(2/(3π)), (c) −1.015 and (a) 0;
  - a decidable condition on ν under which the small-ball condition (excluding the atom) holds with an explicit constant;
  - the true rate when it fails. Example: P(0 < S ≤ s) = ¾·√s in (c) gives E a_m − A₀ ≈ 2c₀E√X·m^{-1/4} with X = (−Q/2)₊; the measured exponent is −0.28.
