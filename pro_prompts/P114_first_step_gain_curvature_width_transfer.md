# First-step gain and curvature of wide pre-norm transformers: the infinite-width limit, its exact recursions, and the finite-width correction

## What this is for

I'm building a scaling engine that derives, from a network's computation graph, the per-parameter rules (init scale, learning-rate multiplier, Adam ε, and so on) that make hyperparameters transfer across width, depth, batch size and training length. It takes the infinite-width limit with Tensor Programs.

To transfer a tuned base learning rate **between architectures**, it computes, per parameter group h, the first-step curvature-to-gain ratio κ_h. The motivating case is a dense Llama-style transformer against a hybrid that replaces 3 of every 4 attention blocks by gated-delta-rule (GDN) or KDA linear-attention blocks. κ_h is computed in the width limit, by an exact kernel recursion where one exists and otherwise by a particle program. Its error bound currently has no finite-width term, and its premises are proved for almost no architecture.

I need the complete theory: a deterministic recursion for the limits of E a and E b through every block the engine ships, for every optimizer it ships, a quantitative transfer theorem with explicit rates, and the finite-width correction. The result is implemented in the engine and later formalised in Lean 4 + Mathlib.

Please give the complete theory, as far as it goes. Be ambitious: prove general theorems with explicit constants, not just examples, and go beyond the targets where the mathematics leads. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. For any target that is false, give the counterexample and the strongest true replacement. Write everything in your reply; don't put proofs in attached files.

## Setting

- **Width.** n → ∞. Hidden widths are r·n for fixed ratios r. The batch size B, sequence length T, depth L and vocabulary K are fixed. Attention and delta-rule heads grow ∝ n at a fixed head dimension d_h (d_k for q and k, d_v for v; d_v may differ from d_k).
- **Network.** A pre-norm residual stream x^{ℓ+1} = x^ℓ + α F_ℓ(N(x^ℓ)) with α fixed, then a final norm and logits f = R·N(x^L) ∈ ℝ^K.
  - N(z) = z/√(ms(z) + ε), RMSNorm with ε > 0 fixed and gains 1. LayerNorm also subtracts the mean.
- **Blocks F_ℓ.**
  - **(M) MLP:** W_down φ(W_up z), or SwiGLU W_down(silu(W_gate z) ⊙ W_up z). φ ∈ C⁵ with polynomially bounded derivatives.
  - **(A) Causal softmax attention:** q, k, v = W_q z, W_k z, W_v z per head, scores ⟨q_t, k_u⟩/d_h (μP 1/d scaling), softmax over u ≤ t, output W_o Σ_u p_tu v_u.
  - **(D) Gated delta rule (GDN):**
    - S_t = α_t S_{t−1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ with S_{−1} = 0, and o_t = S_t q_t;
    - q and k are L2-normalised, q/max(‖q‖, 10⁻¹²), usually after a short causal convolution and silu;
    - β_t = sigmoid(·) of a linear map; α_t ∈ (0, 1) is a decay gate, per head (GDN) or per channel (KDA);
    - then a per-head RMS_ε over the d_v channels, an output gate, and W_o.
- **Initialisation (μP).** Weights i.i.d. N(0, σ²/fan_in). The readout R ∈ ℝ^{K×n} is i.i.d. N(0, 1/n²), untied, and read only at the output (a "BP-like" readout). Gains 1, biases 0. Token embeddings are i.i.d.; the data law is declared and has signal.
- **The step.** One step from init on a training batch with the realised cross-entropy residual: θ_h ← θ_h − c·η_h·u_h, with η_h the μP learning-rate factor. The step direction u is one of:
  - SGD: u = g;
  - damped Adam: u = g/(|g| + ε_A), with ε_A/|g| = Θ(1) coordinatewise or → 0;
  - sign: u = sign(g).
- **Quantities.** On an independent held-out batch:
  - T_n = df/dc and W_n = d²f/dc² at c = 0;
  - r = softmax(f) − e_y and H = diag(p) − ppᵀ;
  - a = −E[rᵀT] and b = E[TᵀHT] + E[rᵀW];
  - κ = E b/E a.
  - At the limit the logits vanish: r₀ = 1/K − e_y and H₀ = I/K − 11ᵀ/K².

## What is known (refereed; you may quote these)

1. **Frozen-direction decomposition.** a = −E rᵀT and b = E TᵀHT + E rᵀW, with ‖r‖ ≤ √2, ‖H‖_op ≤ ½, Lip p ≤ ½ and Lip H ≤ 3/2 (the sharp constant is about 0.27). This holds by dominated differentiation.
2. **Negative results for the unrestricted class.** With polynomially bounded but wild activations (φ(x) = sin(e^{x⁴})), E a = ∞ is possible, b may not exist, and E b may be undefined. Sign descent's limit is not determined by covariances alone. Forward/backward variables are not jointly Gaussian in general. So hypotheses must exclude these; the engine's primitives (C² activations with polynomially bounded derivatives, norms with ε > 0, softmax, sigmoid gates, clamped L2 normalisation at d_k ≥ 5) do.
3. **The network-curvature part vanishes at a BP-like readout.**
   - Proved, conditional: with the residual frozen at r₀ and an odd step map, E[r₀ᵀW] = 0 at finite n, since T flips with R, D²features is even, and W is odd. This is Tensor Programs' BP-like oddness.
   - With the realised residual, b̊_NC → 0. In a toy it is O(1/n): n·E b_NC ≈ −8, and dropping NC is an O(1/n) error of the same order as the curvature deviation.
   - Hence b̊ = E ḟ̊ᵀH₀ḟ̊, where ḟ̊_k = η⟨∇f_k, u⟩ is the first-order tangent: the same contraction as a with the class-k backward. No second jet is needed.
   - Uniform integrability is needed to pass to expectations: T ∈ L^{2+δ}, W ∈ L^{1+δ}. For F.normalize under SGD with first-token coincidence, T ∝ ‖q‖⁻², so this needs d_k > 4 + 2δ.
4. **The transfer theorem (proved).** If ‖T_n − T∞‖_{L²} ≤ E/√n, sup E‖T_n‖⁴ ≤ M4², sup E‖W_n‖² ≤ M_W² and E‖W_n − W_n⁰‖ ≤ D/√n (W_n⁰ with training residuals at r₀), then the gain and curvature converge at an explicit rate. Explicit transfer constants are given by (17)–(21) of that proof, (18) essentially sharp. For sign, the realised-residual step adds a heuristic rate O(n^{−α/(4(α+2))}) under Pr(0 < |G0| ≤ t) ≤ L t^α.
5. **The premises for residual RMSNorm MLP and SwiGLU stacks** (hidden matrices, SGD at μP lr, final RMSNorm, BP-like readout):
   - E (rate n^{-½}) proved;
   - M_W proved;
   - D proved, at the better rate polylog(n)/n;
   - **M4 open.** A suggested route is degree-2 Gaussian hypercontractivity.
   - The explicit constants are useless as numbers (C_K about 6·10⁵, 6·10²⁷ and 7·10⁷⁶ at depth 1, 2 and 3).

   Limit kernel, with the final norm:
   - k(x,z) = ησ_R² V^L(x,z)/(s_L(x)s_L(z)), with s_j = √(Q^j(x,x) + ε), N_j = Q^j/(s_j s_jᵀ), Q⁰ = σ²xᵀz/d₀, A_j = E φ(G)φ(G′) and Ȧ_j = E φ′(G)φ′(G′) for (G, G′) ~ N(0, σ²N_j);
   - Q^{j+1} = Q^j + α²σ²A_j;
   - V^{ℓ*+1} = α²σ²Ȧ_{ℓ*}N_{ℓ*};
   - V^{j+1} = V^j(1 + α²σ⁴Ȧ_j/(s_j s_j)).

   Omitting the final-norm factor makes the error stop shrinking with width.
6. **Rates measured on the executed network** (L = 2, K = 3, B = 4, ε = 0.1, tanh and SiLU, n = 16..1024):
   - n·E‖T_n − T∞‖² is flat (0.0169 → 0.0160 tanh);
   - n·E‖W_n − W_n⁰‖ is flat, so D is O(1/n);
   - n·(E b_n − b∞) gives a 1/n coefficient of about 12·b∞ (tanh) and 8·b∞ (SiLU), with no detectable n^{-½} term;
   - n·(E a_n − a∞) ≈ −0.02 to −0.04;
   - ‖W‖² ≈ 5.9·10⁻⁵/n + 7·10⁻³/n², so the 1/n² part dominates below n ≈ 120.
7. **A sharp finite-width expansion in a minimal model (proved).** h = x + αW_o y, f = Rh, with x deterministic (‖x‖²/m = C_x), W_o i.i.d. N(0, σ_o²/m), R i.i.d. N(0, 1/m²), Q = ‖y‖²/m with moments q_p, and an SGD step on W_o:
   - E a = ηα²q₁(K−1)/K · [1 + φ₁/(Km) + O(m⁻²)] with φ₁ = C_x + α²σ_o²q₂/q₁;
   - E b = η²α⁴q₂(K−1)/K² · [1 + K/m + O(m⁻²)];
   - the O(1/m) logit terms of E b cancel exactly;
   - κ_m = κ∞[1 + (K − φ₁/K)/m + c₂/m² + …], with c₂ = −4C/K + 3(K−2)C²/(2K²) for deterministic Q;
   - second-order coefficients u₂ = φ₁ + (K−6)φ₂/(2K²) and v₂ = 2(K−2)ψ₁/K + (2K−7)ψ₂/K²;
   - E a ≥ a∞ at every m;
   - no accuracy threshold in m depends on (K, φ₁) alone.

   Under sign descent, the result depends on ‖y‖₁, not only on the q_p. The zero-logit sign formulas are proved for all K, and the nonzero-logit sign expansion only for K = 2.
8. **Attention and the delta rule.**
   - Softmax attention at μP 1/d scores is uniform at init up to fluctuations: E ss = σ_q²σ_k²CC/d and E‖p_t − 1/t‖² ≤ σ²σ²tM²/(4d). Unit-L2 q, k with 1/d scaling gives d^{-3}.
   - The delta scan has an exact compact finite-width form, S_t = V_t B_t K_tᵀ.
   - At position 0, o_0 = β_0 v_0 (k_0·q_0) and the per-head RMS_ε is ε-dominated near s = β q·k = 0. Proved rules:
     - transverse groups (W_q, W_k and upstream) diverge under SGD with first-token coincidence (gain ~ ε^{-½}, curvature ~ ε⁻¹);
     - otherwise finite;
     - bounded steps have an ε^{1/3} correction in the presence of a background gradient;
     - the decay gate contributes exactly 0;
     - the β gate contributes 0 or Θ(√ε);
     - low d_v changes everything (d_v = 1 diverges logarithmically).
   - With growing d_k, the RMS after the delta rule is ε-dominated on every row, so the engine refuses that branch.
9. **Cross-architecture ratios.** Nothing cancels except true multiplicative factors:
   - shared groups' κ ratios are not 1 (for the readout, κ is a closed form in each model's last-layer kernel);
   - the matched W_o ratio is a ratio of branch-energy statistics E Q²/E Q;
   - a matched-W_o example gives κ_A/κ_D ~ εd/(3β²) in a regime with growing d_k.

## Targets

1. **The recursion.** Give a deterministic recursion for lim E a_h and lim E b_h (= E ḟ̊ᵀH₀ḟ̊ under target 3) for every parameter group h of a pre-norm transformer with blocks (M), (A), (D) and KDA, under SGD, damped Adam and sign:
   - per-primitive maps of forward covariances, backward covariances, and the cross terms the step creates;
   - for damped Adam and sign, the form E[X ψ(Y)] with explicit covariance recursions through norms, residuals and the final norm;
   - where an expectation is not closed-form, its dimension (attention over T positions, the delta scan, the head law at fixed d_h).
2. **The quantitative transfer theorem.** Prove the four premises E, M4, M_W, D, with explicit constants and with the best rates, for every group above, including attention (W_q, W_k, W_v, W_o), the delta rule's projections, gates, conv and W_o, the embedding and the first matrix. Say exactly where uniform integrability fails (F.normalize, position 0, low d_v) and what must be refused there. Close M4 for the MLP case.
3. **The O(1/n) rate and its coefficient.** Prove |E b_n − b∞| and |E a_n − a∞| are O(1/n): the kernel bias ‖E K_n − kI‖ ≤ C_b/n, parity killing E[K_n H₀ f], and second-order Gaussian interpolation. Give the exact 1/n coefficient as a deterministic recursion, a second-order or fluctuation Tensor Programs computation. That lets the engine report κ_n = κ∞(1 + c₁/n) at the executed width. Check it against item 7 and the measured 12·b∞.
4. **Sign and Adam rates.** The best explicit rates for sign descent under the anticoncentration condition, and for damped Adam as ε_A/s → 0. Include the nonzero-logit general-K sign expansion for the minimal model of item 7.
5. **The cross-architecture ratio.** For two networks sharing embedding, MLP blocks, readout and data and differing in replacing some (A) by (D) or KDA blocks, give κ^{(A)}/κ^{(D)} for shared and matched groups. Say what can and cannot be computed from each model separately, and the error of the ratio at finite n given target 3's coefficients.
6. **Depth.** Extend to residual multipliers α = L^{-γ} with L → ∞ jointly with n, as far as the theory goes.
