I need proofs of three results about the first optimizer step of a wide transformer-type network at initialisation: an exact infinite-width formula for the curvature of the held-out loss along that step, the exact contribution of one degenerate row of a gated delta-rule layer, and the bias of a finite-particle estimator of both. The results will be implemented in a scaling engine and formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants (no "for some C"), at a level that can be formalised: named lemmas and explicit constants. If a target is false, prove that, give the counterexample, and give the strongest true replacement. Write everything in your reply; don't put proofs in attached files. If you settle all three targets, go further: give the strongest general statement you can.

## Setting
- **Width.** Width n → ∞. Hidden dimensions are r·n for fixed ratios r. The batch size B, sequence length T, depth and vocabulary size K are fixed. Heads grow ∝ n at a fixed head dimension d_k for q and k and a fixed d_v for v, where d_v may differ from d_k.
- **Initialisation (μP).** Weights are i.i.d. N(0, σ²/fan_in). Gains start at 1 and biases at 0.
- **The readout** R ∈ ℝ^{K×n} has i.i.d. N(0, 1/n²) entries. It is untied, meaning no other parameter shares it. It is used only at the output, so no hidden layer reads it.
- **Network.** A residual stream x^{ℓ+1} = x^ℓ + α F_ℓ(RMSNorm_ε(x^ℓ)) with α fixed, where RMSNorm_ε(z) = z/√(ms(z) + ε) with ε > 0 fixed and a gain. Each block F_ℓ is one of:
  - **(M)** an MLP W_down φ(W_up z), or SwiGLU, with φ ∈ C² and φ′, φ″ polynomially bounded;
  - **(A)** causal softmax attention: q = W_q z, k = W_k z, v = W_v z, scores ⟨q_t, k_u⟩/d_k, softmax over u ≤ t, output W_o Σ_u p_{tu} v_u;
  - **(D)** a gated delta rule over positions t = 0..T−1, per head:
    - S_t = α_t S_{t−1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ with S_{−1} = 0, and o_t = S_t q_t;
    - q_t and k_t are L2-normalised: q/max(‖q‖, 10⁻¹²);
    - β_t = sigmoid(·) of a linear map of z, and α_t ∈ (0, 1) is a decay gate;
    - then a per-head RMS_ε over the d_v channels of o_t, and W_o.
- **Loss.** Logits f = R x^L (after a final RMSNorm), and cross-entropy over K classes. Targets come from a declared law with signal.

## The quantity
- **The step.** Fix a parameter group h, for example all W_up of one block. Take one optimizer step from θ₀ on a training batch: θ_h ← θ_h − c·η_h·u_h, where η_h is the group's μP learning-rate factor. The step direction u_h is one of:
  - SGD: u = g, the gradient of the training loss;
  - sign descent: u = sign(g);
  - damped Adam: u = g/(|g| + ε_A).
- **Gain and curvature.** L_held(c) is the loss on an independent held-out batch after the step. Define a = −dL_held/dc and b = d²L_held/dc², both at c = 0, and κ = E[b]/E[a].
- **Leading order.** "r⁰" means the n → ∞ limit at fixed everything else. A ring (˚) marks the deterministic or limiting object.

## Take as given (proved; quote, do not re-derive)
- **G1. Frozen-direction decomposition.** Write f for the logits of a held-out row, ḟ = df/dc and f̈ = d²f/dc². Let r = softmax(f) − e_y and H = diag(p) − ppᵀ. Then a = −E[rᵀḟ] and b = E[ḟᵀHḟ] + E[rᵀf̈], with ‖r‖ ≤ √2 and ‖H‖_op ≤ ½. Call the first term of b the Gauss–Newton part b_GN and the second the network-curvature part b_NC.
- **G2. Odd-readout cancellation, at finite n.** Fix the residual at r₀(y) = 1/K − e_y, its value at zero logits. Suppose the joint law is invariant under R ↦ −R and the step map is odd: SGD, sign and damped Adam all are. Then E[r₀ᵀf̈] = 0 whenever it is integrable. The mechanism: ḟ flips sign with R, D²(features) is even in R, so f̈ = R·D²h + 2Ṙḣ is odd. This is the same mechanism as the Tensor Programs "BP-like" oddness.
- **G3. Logits at r⁰.** Under the readout above, f → 0 at r⁰, so p → 1/K and H → H̊ = I/K − 11ᵀ/K².
- **G4. Tangent at r⁰.** ḟ_k = η⟨∇_θh f_k, u_h⟩, the contraction of the class-k backward with the step. At r⁰ it converges to a deterministic ḟ̊_k given by the same kernel contraction as a, with the residual-weighted backward replaced by the class-k backward. For SGD it is a product of a backward kernel and a forward kernel. For a sign or Adam step it is E[X^{(k)} ψ(Y)], with X, Y jointly Gaussian and ψ the step map.

## Targets
**(i) The curvature at r⁰.** Prove that b̊_NC = 0 for every hidden group, with the realised residual r in place of the frozen r₀, and with a rate in n. Prove

b̊ = E_train E_{(x,y) held} [ ḟ̊(x)ᵀ H̊ ḟ̊(x) ],

with an explicit rate of convergence. State exactly where untied, centred and sign-symmetric are used, and which uniform-integrability condition is needed to pass from almost-sure to L¹ convergence.

**(ii) The position-0 row of (D).** At t = 0, o_0 = β_0 v_0 (k_0·q_0). The scalar s = β_0 (q_0·k_0) has a density p_s with p_s(0) > 0, so the RMS_ε over d_v is ε-dominated near s = 0.
- Write F(s) for the row's normalised output as a function of s; with Gaussian v of variance σ_v² per channel and m_v = d_v channels, F(s) = s/√(ε + s²σ_v²).
- Give this row's exact r⁰ contribution to E a and E b for SGD, sign and damped Adam, with ε → 0 expansions. Do it separately for two cases:
  - **No coincidence:** the held-out row's first token never opens a training sequence.
  - **Coincidence:** it does, with positive probability, as it can over a finite vocabulary, since position-0 features depend only on the token. Then s_train = s_held, so SGD's step contains F′(s_held).
- Prove or correct these referee heuristics:
  - (H1) For bounded step maps (sign, Adam) the contribution is O(1) and ε-free. E[F′(s)φ(s)] → 2p_s(0)φ(0)/√m_v with an O(ε log(1/ε)) error.
  - (H2) Under SGD with coincidence, ḟ̊ ∝ E[F′(s)²] = p_s(0)(3π/8)(m_v ε)^{−1/2}, so a ~ ε^{−1/2} and b ~ ε^{−1}.
  - (H3) Without coincidence, SGD's contribution is O(1) and ε-free.
  - (H4) With d_k = d_v = d and Gaussian v independent of q and k, (q·k)v has the law of sZω. The row-0 output then vanishes to order 1 in s, and its energy deficit is 1 − E Q ≈ √(πεd/2)/(β s).

**(iii) The particle estimator.** The engine estimates E a, E b and κ by a particle program of virtual width V: each width-n LLN average is replaced by an average over V i.i.d. particles, with R independent replicas.
- Give the 1/V expansion of each estimator's bias for E a, E b and κ, with the leading coefficient in terms of the limit's moments.
- Measured on an MLP group: κ_V = κ∞ + c/V fits V = 2..64 with no 1/V² term (χ² 8.6 on 9 dof). Explain this, or say what predicts a 1/V² term.
- The cross-fitted estimator: compute each product of two particle averages, such as ḟ̂ᵀH̊ḟ̂, from disjoint particle halves (more generally, a U-statistic for each product). Prove whether it is unbiased for the limit at every V, and give its variance relative to the plain estimator.
- Say whether, at finite V, the realised-residual b_NC term carries an O(1/V) piece that cancels the Gauss–Newton self-term, and to what order.
