# HDEPTH after one gradient step (external proof, 2026-10-12)

Unverified transcription of a gpt-6-astra-pro result (its proofs are not in the repo); numbers are the source's.
Model: the pre-norm residual MLP stack of `prenorm_adam_trained_alpha_half` (RMS norm without gain, eps ≥ 0 inside,
untied Gaussian blocks, c = c0 L^−½, m/n → ρ), fixed nonzero input, Gaussian embedding (coordinate variance q0 > 0),
readout V/n with fixed output dimension, loss gradient bounded, continuous at 0 and ∇ℓ(0) ≠ 0.

## Result

- **HDEPTH, one step, width first.** For one genuine SGD step (μP rates, no small-lr assumption) or one first-step
  Adam step (ε_n = c e/n, e ≥ 0, sign included), tanh or ReLU, the width-limit Gram Γ^L of the propagated changes
  P_l = c B_l^0 [φ(A_l^0 N(x_l^1)) − φ(A_l^0 N(x_l^0))] satisfies, for every j ≤ L,
  Σ_{i,k<j} Γ_ik ≤ (1 + (j − 1)c²/(q0 + ε)) Σ_{i<j} Γ_ii, so κ ≤ 1 + c0²/(q0 + ε) uniformly in L, and
  |Γ_ik| ≤ c²/(r_i r_k) sqrt(Γ_ii Γ_kk) (r_l² = q_l + ε): cross-depth correlations are O(1/L), not zero.
- **Mechanism.** Gaussian conditioning on the full forward/backward transcript (W = a uᵀ/|u|² + v d⊥ᵀ/|v|² + fresh
  projected noise, valid for adaptive queries) gives P_l = c(M_l + μ_l Z_{l+1}): M_l fresh, independent across blocks
  (untied initialisation is what makes them fresh) and of the backward process Z; the anticipative part is
  controlled by the same overlap T_l = E[X_l^1 Z_l]/g_l that lower-bounds the fresh variance, giving
  μ_l² g_{l+1} ≤ (c²/r_l²) E M_l². The optimizer enters only through square-integrable functions of Z, so sign
  updates need no derivative. True gradients make updates of block i depend on later blocks; that dependence is the
  Z drift, one factor L^−½ smaller than the fresh part.
- **Non-void constants.** sup_l g_l ≤ σ_p²/(q0 + ε) exp(c0²/(q0 + ε)) (ReLU: q_l g_l constant, sup g ≤ σ_p²/q0); the
  trained norm input stays ≥ q0²/(q0 + c0² v_max) (v_max = 1 tanh, ½ ReLU), uniform in depth and in the learning rate.
- **Trained HORTH is false** (both arguments after the step): explicit SGD and sign-Adam counterexamples with
  E⟨x_l^1, b_l^1⟩/n > 0. The replacement is |E[X_l^1 b_l^1]| ≤ cB ‖X_l^1‖, an O(1/L) contribution to the stream energy.
  The engine's HORTH is a base-point (initialisation) hypothesis, where it holds; this does not affect it.
- **Checks (source):** quadrature recursion κ_L ≈ 1.195 (L = 16), 1.210, 1.213, 1.214 at L = 64, 128, 256; finite
  network L = 16, n = 512, 48 seeds κ = 1.201 [1.182, 1.220]. Joint ray n = m = L ≤ 128: κ ≈ 1.14–1.23. Three steps
  at n = L = 64: 0.98 (SGD), 0.95 (Adam), empirical only.

## Open

- The joint ray L ≍ n: the fixed-depth convergence constants are not controlled uniformly in L.
- Two or more steps (T3): the next adjoint depends on trained features and readout; cross-history Grams needed.
- Not formalized: it needs the Gaussian conditioning / Tensor Programs width limit, which the Lean development lacks.
