# How strongly a routed mixture-of-experts update aligns across experts under the first sign-descent step: the complete law

## What this is for

I'm building a scaling engine that derives, from a network's computation graph and its optimizer, the per-parameter rules (init scale, learning-rate multiplier, Adam ε, and so on) that make hyperparameters transfer across width, depth, batch size, training length and the number and size of experts. It takes the infinite-width limit with Tensor Programs.

For a routed MoE layer the output is y_p = Σ_{e ∈ top-k} s_pe v_pe, a sum over the k selected experts of score × expert output. Its first-order change under one optimizer step contains the routed product X_pe = Δs_pe·Δv_pe. Whether the k members' products add coherently (size ∝ k) or as independent terms (size ∝ √k) sets the exponent of the router's and experts' learning rates in k and in the granularity N = k/κ.

The engine reads this through the stated assumption that the routed product has "aligned gain k". It writes the alignment as a cross-member correlation:

ρ = E Σ_{e≠f∈S_p} ⟨X_pe, X_pf⟩ / ((k−1)·E Σ_{e∈S_p} ‖X_pe‖²),

so that E‖Σ_e X_pe‖²/EΣ_e‖X_pe‖² = 1 + (k−1)ρ ∈ [0, k]. The gain k is the upper bound.

It used to state ρ ≈ c/D with a fitted c ≈ 1/16. That was retracted: the constant came from a fit at stream width D = 2 with a finite step size, outside any regime the theory covers.

I need the complete law of ρ in every scaling regime the engine meets: width D, expert width F, members k, granularity N, positions P and vocabulary V. Cover μP's per-group learning rates, and the conditions under which the aligned gain is attained. The result is implemented in the engine, as a derived statement replacing a fitted one, and later formalised in Lean 4 + Mathlib.

Please give the complete theory, as far as it goes. Be ambitious: prove general theorems with explicit constants and closed forms, not only examples, and go beyond the targets where the mathematics leads. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. For any target that is false, give the counterexample and the strongest true replacement. Write everything in your reply; don't put proofs in attached files.

## Setting

- **Positions and tokens.** Positions p = 1..P with i.i.d. uniform tokens t_p ∈ {1..V} and i.i.d. uniform labels c_p.
- **Stream.** x_p = E[:, t_p] with E ∈ ℝ^{D×V}, entries N(0, σ_E²). The stream may be trainable, frozen, or RMS-normalised.
- **Router.** Rows r_e with entries N(0, 1/D); logits z_pe = ⟨r_e, x_p⟩; scores s_pe = φ(z_pe) with φ = √softplus (smooth, positive, increasing); selection S_p = top-k of z_p over N = k/κ members.
- **Experts.** G_e, U_e ∈ ℝ^{F×D} with entries N(0, 1/D), and B_e ∈ ℝ^{D×F} with entries N(0, 1/F). Hidden a_pe = silu(G_e x_p) ⊙ (U_e x_p); output v_pe = B_e a_pe.
- **Routing.** Unnormalised: y_p = Σ_{e∈S_p} s_pe v_pe, out_p = x_p + y_p.
- **Readout and loss.** W ∈ ℝ^{V×D} with entries N(0, 1/D); loss (1/P)Σ_p CE(W out_p, c_p).
- **The step.** One step θ ← θ − η·sign(∇_θ L) on every parameter, the selection held fixed, η → 0 (X/η² → ṡ·v̇ exactly). Also the μP variant with per-group steps η_θ = η·D^{a_θ}F^{b_θ}:
  - embedding 1;
  - router, G and U 1/D;
  - B 1/F;
  - readout 1/D.

## What is known (refereed; you may quote these)

1. **Exact conditional structure.** Signs depend on B only through WB. The cross term is dw_e dw_f⟨m_e, m_f⟩, with m_pe = M_eᵀδ_p and δ_p = softmax(ℓ_p) − e_{c_p}. The four natural sources interact inside the signs and are not additive:
   - (1) the shared stream;
   - (2) the loss Hessian;
   - (3) top-k selection;
   - (4) signs summed over shared positions.
2. **Stein alignment.** E_B⟨g_p, v_pe⟩ = sτ²E tr H_p ≥ 0. The loss Hessian biases each member's sign positively. Bound: VDσ_W²/(2P).
3. **Reflection nulls.** P = 1, V = 2 with E frozen gives ρ₀ = 0 at every finite size. If δ_p is independent of the M's, M_e ↦ −M_e makes the cross term odd, so it is 0. Hence **c comes entirely from source 2, the loss Hessian**: with the experts' term dropped from the logits, c = 0.003 ± 0.004 against 0.075 ± 0.005.
4. **Top-k law.** E[r_e | e ∈ S_p, x] = σ_r m_{N,k} x/‖x‖.
5. **The wide-stream limit (proved).** D → ∞ with V, F, P and k fixed: ρ₀ = c/D + o(1/D), with c an explicit finite Gaussian integral (eq. (30) of the earlier answer). The same c holds with E frozen and with the stream normalised, since stream terms are O(D^{-1/2}) relative. Structure, all numerical from (30):
   - c ≈ c₁F with c₁ ≈ 0.022: c = 0.010 / 0.031 / 0.075 / 0.171 / 0.33 / 0.74 / 1.40 at F = 1 / 2 / 4 / 8 / 16 / 32 / 64 (V = 4, P = 4, k = 2, κ = ½);
   - c = 0 at P = F = 1, and ≈ 0 at V = 2 (δ's direction is then fixed);
   - c rises with V: 0.003 / 0.077 / 0.13 / 0.20 / 0.23 at V = 2 / 4 / 8 / 16 / 32;
   - c rises with P: 0.021 / 0.054 / 0.075 / 0.114 / 0.157 at P = 1 / 2 / 4 / 8 / 16;
   - c falls with k: 0.075 / 0.063 / 0.042 at k = 2 / 4 / 8;
   - κ = 1 gives 0.069 against 0.075 at κ = ½, so top-k is a modulation, not a separate O(1/D) term;
   - simulated D·ρ₀ = 0.099 ± 0.036 at D = 256 against c = 0.075.

   The mechanism: Σ_h M_aeh β_eh is coherent along δ_p, of size √F; the Hessian biases every member's sign τ_e; so c ≈ F × (sign bias)².
6. **Many members at fixed width.**
   - With a trained stream feeding both scores and values, ρ₀ → ρ_∞ > 0, so the count is Θ(k) and the aligned gain is attained in exponent: ρ₀ = 0.047 / 0.045 / 0.036 at k = 8 / 32 / 128 (D = 2, P = V = 4, F = 2).
   - With E frozen, ρ₀ → 0, the count stays 1, and there is an O((PDκ/k)^{1/4}) upper bound. The true leading order is unknown; measured ρ₀ ≈ 0 already at k = 32.
   - A solved example: at D = P = F = 1, V = 2, κ = 1, ρ₀ → r* = 𝒜/ℬ ∈ (0, 1) with r* = 0.0221, from two 1-D integrals per x. φ′(z) > φ′(−z) for z > 0 makes r* > 0. ρ₁ = 0 by evenness in η, and ρ₀(k−1) → ∞.
7. **Granularity** (F·k fixed): the count stays 1 + O(1/D) and tends to 1, so the uncorrelated √k reading is right there.
8. **F ∝ D leaves the wide-stream regime.** With F = D, ρ₀ = 0.045 / 0.043 / 0.036 / 0.035 / 0.029 at D = 8 / 16 / 32 / 64 / 128, so D·ρ₀ rises from 0.36 to 3.6. Under μP's F ∝ D, ρ is not c/D.
9. **Exact normalisation of a trainable Gaussian embedding at low D** (2, 3, 4) changes the small-η orders to η², η³ and η⁴ log(1/η), with infinite second moments. The engine's RMSNorm has ε > 0, so this is engine-irrelevant.
10. **The engine's executed check** runs at D ≤ 32 < V = 64 and η = 0.1, which is in neither regime: there η = 0.1 and η → 0 differ by up to 60×.

## Targets

1. **c in closed form.** Reduce eq. (30)'s c to a finite-dimensional Gaussian integral of dimension ≤ V + O(P), computable by quadrature. Prove c ≥ 0, c = c₁F + O(1) as F → ∞ with c₁ explicit, c = 0 when the logits omit the members' term, and c's leading order at V = 2.
2. **The joint width limit.** Derive lim ρ as D, F → ∞ with F/D = γ fixed, (i) at fixed V, and (ii) at V/D = ν fixed, including ν ≥ 1, where W's row space is all of ℝ^D. This is the regime μP models actually run in. Give the first correction.
3. **μP learning rates.** Repeat target 2 with the per-group steps η_θ. Is ρ still η-independent as η → 0? Which group's update carries the cross term? Give the first correction in η.
4. **Many members.** Give the exact leading order of ρ₀(k) and of ρ₀(k)(k − 1) as N = k/κ → ∞ at fixed D, F, P, V, with E frozen and with E trained. The logits grow like √k, so the softmax saturates; say whether near-tie tokens dominate. Generalise the solved example r* to any (D, P, F, V).
5. **Renormalised routing and Adam.** Repeat the key results for normalised routing (scores renormalised over the selected set) and for Adam's first step g/(|g| + ε).
6. **The statement to ship.** State the law of the count 1 + (k−1)ρ over the regimes (D, F, k, N, P, V, trained or frozen stream, step rule) as a theorem with hypotheses an engine can check from the graph. Say when the engine may claim the aligned gain k, when √k, and when neither, together with the stated assumptions each needs.
