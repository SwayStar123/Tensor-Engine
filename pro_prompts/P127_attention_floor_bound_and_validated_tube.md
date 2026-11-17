# Certified attention head-law expectations through depth: a Jensen-floor remainder for the softmax expansion, and a validated tube from per-layer defects to the curvature-to-gain ratio

## What this is for

I'm building a scaling engine. It derives, from a network's computation graph, the per-parameter rules that make hyperparameters transfer. It works in the infinite-width limit (Tensor Programs) and never fits constants: everything comes from theory with stated assumptions and certified numerics.

To transfer a learning rate between architectures, it computes κ_h = E b_h / E a_h per parameter group: the curvature over the gain of the held-out loss along the first optimizer step, in the width limit. For attention at **fixed head dimension** (d_h = 8, heads ∝ width), κ depends on the forward covariances C^ℓ and adjoints P^ℓ through depth. Each block updates them by an expectation over the head law, a 2Md_h-dimensional Gaussian integral of softmax products (M = B·T positions). The results will be implemented in the engine and later formalised in Lean 4 + Mathlib.

**The key observation.** The deterministic second-order closure in the score scale, Ω ≈ Ω₀ + θ²Ω₂, is already accurate to 0.013% of ‖C_L‖ through 4 blocks. Only its certificate is 531–2457× loose, because the remainder bound uses a fourth central moment bounded by the score *range* (μ₄ ≤ r⁴/12), which grows with T. So the problem is a remainder problem, not an integration problem. I want a certified remainder that does not grow with T, and a way to turn per-layer certificates into a certified κ interval.

Please give the complete theory and construction, as far as it goes. Be ambitious: prove general theorems, give algorithms with their costs, and go beyond the targets where the mathematics leads. **Constants must be informative at the engine's scale** (T up to 256, B = 2–4, depth 4–12). Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. For any target that is false, give the counterexample and the strongest true replacement. Write everything in your reply, not in attached files.

## Setting

**Network.**
- Pre-norm residual transformer: x^{ℓ+1} = x^ℓ + α F_ℓ(N(x^ℓ)), where N = RMSNorm_ε, ε > 0.
- A final RMSNorm, then logits f = R·N(x^L), with R i.i.d. N(0, 1/n²).
- Width n → ∞, H = n/d_h heads, d_h = 8.

**Attention.**
- Per head, q, k, v ~ N(0, C^ℓ ⊗ σ²I_{d_h}) after the normaliser.
- Causal softmax p_t = softmax_{u≤t}(θ⟨q_t, k_u⟩/d_h), with θ = 1 at init in μP-1/d scaling.
- Output o_t = Σ_u p_tu v_u, then W_o.

**Value-integrated head law.**
- The forward map is C^{ℓ+1} = C^ℓ + α² E[P_θ C P_θᵀ], with P_θ the T×T (block-diagonal over sequences) matrix of weights. Entry-wise, Ω_ts = E[p_tᵀ C p_s].
- Given the query q_t, the scores g_u = θ⟨q_t, k_u⟩/d_h are jointly Gaussian across u, with covariance determined by C and ‖q_t‖.
- The adjoint needs degree-4 monomials E[p_tu p_tv p_sw p_sx] and the derivative of the softmax.

**Uniform baseline.** a_t = uniform causal weights (1/t on u ≤ t).

## Known results (refereed and executed; quote freely)

1. **Ω₂ in closed form.** Ω₂ = ½∂²_θΩ|₀ has a closed form by Wick contraction and matches brute force (it reproduces (Ω_θ − Ω₀)/θ² = 0.0128 at d = 8, T = 8 and 32). The true remainder at θ = 1 is 3–4% of the θ² term.
2. **One-step derivative bounds** of the population head map are tight to 0.77 and 0.91 of their bounds.
3. **The fresh-sample multilevel estimator** is unbiased with level variance N^{−3/2} for rough maps and N^{−2} for smooth ones. It gives no deterministic certificate.
4. **A Jensen-floor sanity check** (Monte Carlo moments, same-row entries, toy C, d = 8):
   - The construction: centre each score row, g̃ = g − a·g. Then Z̃ = Σ_u a_u e^{g̃_u} ≥ 1 by Jensen. Write p_u p_v = a_u a_v y_u y_v / Z̃² with y = e^{g̃}, expand 1/Z̃² around m = E Z̃, and bound the remainder through the floor.
   - The result: the bound is 1.3–2× the true remainder, flat in T for T = 8–128 (for example, at T = 128 the order-6 remainder is 1.2e-7 against a bound of 2.0e-7).
   - The small parameter is sd(Z̃) ≈ 0.025, not the score range.
5. **The lognormal moment problem is indeterminate.** E[y_u y_v Z̃^k] are closed-form lognormal moments conditional on q, so q is integrated by a χ or Wishart quadrature.

## Targets

1. **The Jensen-floor remainder theorem.**
   - Prove, for same-row entries, a remainder bound for the order-n expansion of E[a_u a_v y_u y_v / Z̃²] around m = E Z̃, with explicit constants, using Z̃ ≥ 1. The expected shape is (n+1)·mⁿ·E[|1 − Z̃/m|ⁿ · y_u y_v] for even n, a closed-form moment.
   - Extend to cross-row entries (two rows t ≠ s, two floors Z̃_t, Z̃_s ≥ 1, correlated through the keys they share).
   - Extend to the degree-4 monomials and softmax derivatives the adjoint needs.
   - Show the bound does not grow with T at fixed θ and score variance, or say exactly how it grows.
2. **Moment-problem brackets.**
   - For PSD numerators, μ(dz) = E[yᵀRy; Z̃ ∈ dz] is a positive measure on [1, ∞) with exactly known moments, and z⁻² is completely monotone.
   - Give the Gauss and Gauss–Radau (node at 1) two-sided bounds from the first k moments, their convergence, and where they stall because of indeterminacy, as a function of score variance.
   - Give a bivariate version for sign-indefinite cross-row numerators, through the PSD block [[R_tt, R_ts], [R_st, R_ss]].
   - Compare with target 1 at equal moment order.
3. **The cheapest exact contraction.**
   - The k-th moment naively costs T^{k+2} per row. Give the cheapest exact algorithm for all needed moments over M = B·T positions (M up to 1024), using the causal and Toeplitz-like structure, the lognormal closed forms, and the quadrature in ‖q‖ (or the Wishart variables for cross rows).
   - Give the total cost at T = 32 and T = 256 for the order needed to certify 10⁻³·‖Ω‖.
4. **The validated tube through depth.**
   - Take the computed closure trajectory C̃^ℓ, P̃^ℓ as the centre. Suppose per-layer defect bounds δ_ℓ at C̃^ℓ (from targets 1–2), a local Lipschitz bound L_ℓ on a ball of radius r_ℓ, and a local Hessian bound H_ℓ on that ball.
   - Give the radii-polynomial / Newton–Kantorovich recursion and the condition under which ‖C^L − C̃^L‖ ≤ r_L.
   - Do the same for the linear adjoint P^ℓ (linear in P, nonlinear in C).
   - Give the resulting certified interval for κ_h = E b_h / E a_h, for every parameter group downstream of attention blocks (attention W_q, W_k, W_v, W_o; MLP and SwiGLU; embeddings; readout), under SGD, damped Adam and sign descent. The per-coordinate Adam/sign gain is already reduced to a 1-D certified integral given the covariances.
   - Give the local constants L_ℓ and H_ℓ as computable quantities at C̃^ℓ, not global sups. The previous global constants were 10²⁴–10¹³².
5. **First block exactly.**
   - At block 0, C⁰ is the token-identity Gram: positions with the same token are identical; different tokens are independent. Given ‖q‖, the scores are independent across distinct tokens and identical across repeats, so Z = Σ_c m_c e^{g_c} with multiplicities m_c.
   - Give the exact block-0 Ω and adjoint monomials by the Gamma/Laplace trick (1/Z^m = (1/Γ(m))∫t^{m−1}e^{−tZ}dt) with χ quadrature in ‖q‖, and a certified error.
   - Then include rotary position embeddings, which correlate repeats through the query's plane norms. Say how many extra integration dimensions RoPE adds and give the construction.
6. **The engine rule.** State what is now certified deterministically (which groups, depths and T), at what cost, what still needs the unbiased multilevel estimator, and what must stay stated.
