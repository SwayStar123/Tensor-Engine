I need exact formulas for the expected first-step gain and curvature of a held-out cross-entropy loss with a Gaussian readout, integrated in closed form given a hidden-feature tape, keeping the realised (nonzero-logit) residual. A scaling engine estimates these by particles; sampling the readout gives a bias that grows linearly with the vocabulary size (relative bias ≈ 970 at K = 50304), so it must be integrated analytically. The result will be implemented and formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample and the strongest true replacement. Write everything in your reply; no attached files. If you settle the targets, go further: the strongest general statement you can prove.

- **Setting.** Fix a V×V real matrix Q and vectors h_H, h_T ∈ ℝ^V; they are deterministic, standing for a hidden
  particle tape. R ∈ ℝ^{K×V} has i.i.d. N(0, 1/V²) entries. The logits are f_H = R h_H and f_T = R h_T. Let
  r(f) = softmax(f) − e_y and H(f) = diag(p) − ppᵀ. The tangent is ḟ = −λ V R Q Rᵀ r(f_T), with a = −r(f_H)ᵀḟ and
  b = ḟᵀ H(f_H) ḟ.
- **Prove** exact formulas for E[a] and E[b] as expectations over the 2K-dimensional Gaussian (f_H, f_T) alone, with
  every other Gaussian degree of freedom integrated in closed form. Use the conditioning R = (conditional mean given
  f_H, f_T) + R̃·Π, with Π the projector orthogonal to span(h_H, h_T).
- Give the closed-form coefficients as traces of Q, Π and their products. State the cost in V and K.
- Check the case h_H = h_T, Q = I/V, which must reduce to E[rᵀGr] = A(v) + J(v)/V and
  E[rᵀGHGr] = B + D₁/V + D₂/V² with G = (zzᵀ + W)/V, W ~ Wishart(V−1, I_K).

