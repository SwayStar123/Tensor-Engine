# Bounded cross-architecture κ under Adam with attention and delta-rule heads at fixed head dimension: closing the nested head law

## What this is for

I'm building a scaling engine that derives, from a network's computation graph, the per-parameter rules (init scale, learning-rate multiplier, Adam ε, ...) that make hyperparameters transfer across width, depth, batch size and training length. It works in the infinite-width limit with Tensor Programs, and it never fits constants: everything comes from theory, with stated assumptions and certified numerics.

To transfer a tuned base learning rate **between architectures**, the engine computes, per parameter group h, the ratio κ_h = E b_h / E a_h of the curvature to the gain of the held-out loss along the first optimizer step, in the width limit. The release demo transfers from a dense Llama-style transformer to hybrids that replace 3 of every 4 attention blocks with gated-delta-rule (GDN) or KDA blocks. It runs at vocabulary K = 50304, under Adam with tiny ε (effectively sign descent).

The goal of this prompt is the whole remaining theory: **an exact or certified computation, at fixed head dimension, of every head-law quantity the first-step gain and curvature need, for every attention and delta-rule parameter group, through any number of blocks.** The result has to make κ_h bounded at the demo with R ≈ 32 replicas. If that is impossible, I need the proof and the strongest computable replacement. The result will be implemented in the engine and formalised in Lean 4 + Mathlib.

Please give the complete theory and construction, as far as it goes. Be ambitious: prove general theorems, reduce as far as the symmetries allow, and give algorithms with their costs. Go beyond the targets where the mathematics leads. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. For any target that is false, give the counterexample and the strongest true replacement. Write everything in your reply, not in attached files.

## Setting

**Network.**
- Pre-norm residual transformer: x^{ℓ+1} = x^ℓ + α F_ℓ(N(x^ℓ)), where N = RMSNorm_ε (ε > 0, gains 1).
- A final RMSNorm, then logits f = R·N(x^L).
- Width n → ∞, hidden widths r·n. Batch B, sequence length T, depth L and vocabulary K are fixed.

**Attention blocks.**
- Causal softmax with H = n/d_h heads, d_h fixed (demo: d_h = 8).
- q_t, k_t, v_t = W_q, W_k, W_v applied to N(x_t), each in ℝ^{d_h} per head.
- Scores ⟨q_t, k_u⟩/d_h, softmax over u ≤ t; output W_o of the concatenated heads.

**Delta-rule blocks (GDN).** Per head:
- S_t = α_t S_{t−1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ, with S_{−1} = 0, and o_t = S_t q_t.
- q and k are L2-normalised (clamped) after a short causal convolution and silu.
- β_t = sigmoid(linear), and α_t is a decay gate, per head (GDN) or per channel (KDA).
- Then a per-head RMS_ε over d_v, an output gate, and W_o.
- The scan has the exact compact form S_t = V_t B_t K_tᵀ.

**Initialisation (μP).**
- Weights i.i.d. N(0, σ²/fan_in).
- The readout R is i.i.d. N(0, 1/n²), untied and read only at the output (BP-like).
- Token embeddings i.i.d. N(0, 1).

**The step.**
- One step from init on a training batch with the realised cross-entropy residual: θ_p ← θ_p − η_p ψ(G_p), coordinatewise.
- ψ(g) = g/(|g| + e), e ≥ 0 the effective damping (e → 0 is sign descent). Also SGD (ψ = id).
- At the width limit the residuals are frozen: r_i = 1/K − e_{c_i} and H₀ = I/K − 11ᵀ/K².

**Quantities.** On an independent held-out batch:
- a_h = −E[r(f)ᵀḟ] and b_h = E[ḟᵀH(f)ḟ];
- network curvature vanishes at the BP-like readout;
- κ_h = E b_h / E a_h.

**Width-limit structure.**
- In the limit, heads are i.i.d. particles from a head law.
- A block's forward map on the T×T stream covariance is C^{ℓ+1} = Φ_ℓ(C^ℓ) = C^ℓ + α² E_head[o oᵀ] (after RMS normalisation).
- E_head is an integral of dimension 2Md_k for attention and M(2d_k + 2d_v + 2) for GDN (M positions): 16 384 dimensions per attention block at T = 256.
- The engine currently estimates every head-law expectation with V particle heads per width unit and R replicas.

## Known results (refereed and checked numerically; you may quote these)

1. **Gaussian readout elimination through Adam (exact, finite n, given the hidden variables).**
   - Given all hidden variables, the gradient of coordinate p is G_p = Σ_i w_i r_iᵀ R D_ip with D_ip = ∂N(x_i^L)/∂θ_p. Because R is Gaussian and independent of the hidden tape, (G_p, the held-out tangent) are jointly Gaussian.
   - Define S_ai^pp = ⟨D_ap, D_ip⟩/n² and Γ_pp = Σ_ij w_i w_j (δ_{c_i c_j} − 1/K) S_ij^pp.
   - The exact Adam gain is then a = Σ_p η_p Σ_{a,i} (coefficients) S_ai^pp L_e(Γ_pp), with L_e(v) = E[e/(e + √v|Z|)²] = K(e/√v)/√v and K(t) = ∫₀^∞ 2t/(x+t)² φ(x) dx.
   - At e = 0 this gives L₀ = √(2/π)/√Γ.
   - The exact curvature is a 2-D Gaussian integral per coordinate pair. With per-coordinate τ_ai = Σ_p η_p S_ai^pp L_e(Γ_pp), the curvature is Σ_{a,i,j} ω_a w_i w_j D_ij τ_ai τ_aj, plus a covariance term that vanishes in the width limit.
   - Stein: E[X ψ_e(Y)] = Cov(X, Y)·E ψ_e′(Y) for jointly Gaussian (X, Y).
2. **Distinct-head U-statistic (exact).** For i.i.d. heads Z_h, the distinct-index U-statistic of E[Z]ᵀM E[Z] is unbiased and needs only E‖Z‖² < ∞ (its exact variance formula is known).
3. **Fixed-cap impossibility.** No estimator using a fixed number V of i.i.d. head samples is unbiased for a nonpolynomial function of a head expectation, e.g. L_e(E_head[·]) or RMSNorm of E_head[·]. A randomised multilevel (Rhee–Glynn) estimator is unbiased given smoothness certificates of the layer maps, which nobody has yet.
4. **Exact label-pattern integration.**
   - E over i.i.d. training labels sums over equality partitions of the training rows: Bell(N) terms, with closed-form Möbius pattern probabilities.
   - Class multiplicities are not sufficient.
   - Sampling the pattern is unbiased.
5. **Uniform attention is false at fixed d_h.**
   - At fixed d_h the scores q·k/d_h are O(1) random, so W_Q/W_K have generically nonzero first-step gain.
   - A₀ = B₀ = 0 holds only in the growing-d_h (deterministic score) limit.
6. **Two-key softmax.** An exact 1-D formula: E[σ′(D)] = ∫ ω/sinh(πω)·φ_D(ω) dω for the score difference D.
7. **The finite-width coefficient for attention W_o under SGD** (d_h = 8, T = 3, K = 3, B = 4, ε = 0.1) is n(b/b∞ − 1) ≈ 105. Its decomposition:
   - head fluctuation 60.3 (with the normaliser responding);
   - W_o's own Wishart term 1.9;
   - cross term 6.6;
   - **input-Gram (W₀ Wishart) fluctuation 34.1**;
   - kernel-fluctuation total 102.85 ± 0.09 (measured 103.5 ± 2.6 at n = 128);
   - about +6 ± 3.5 on the readout side, measured but not derived.
8. **What currently blocks κ.**
   - Item 1 is exact only given the population S and Γ.
   - For any block after the first, these depend on earlier attention or delta-rule blocks' head-law expectations: the forward Gram C^ℓ and the backward kernel Π through later blocks.
   - The engine estimates them with particles and passes them through RMSNorm, softmax and L_e, which leaves an O(1/V) nested bias.
   - At the tiny depth-4 demo models (B = 4, T = 32, R = 12, V = 8), every hidden group's error bound on E[a] exceeds E[a].

## Targets

1. **The per-coordinate law for projections at fixed head dimension.**
   - Take a projection W ∈ ℝ^{(H d_h)×n} applied to N(x_t), and a coordinate p = (head h, head channel j, input coordinate β).
   - Prove or refute, in the Tensor-Programs limit:
     - (S_ai^pp, Γ_pp) = (xᵀB^{h,j}_{ai}x, xᵀA^{h,j}x), where x = (N(x_t)_β)_t ~ N(0, C) is independent of head h at leading order;
     - A and B are explicit in head h's realised q, k, v and attention probabilities (or delta-rule state), and in the population backward kernel Π_{(a,s),(i,s′)} = lim ⟨∂N(x_a^L)/∂y_s, ∂N(x_i^L)/∂y_{s′}⟩/n of the block output y.
   - Give A and B for attention W_q, W_k, W_v, W_o and for GDN/KDA W_q, W_k, W_v, W_β, W_decay, the conv, W_o and the output gate.
   - Reduce each head's gain to the fewest integrals: for example, one 1-D integral per head through the determinant representation E_x[xᵀBx L_e(xᵀAx)] = ∫ (det-form) dt.
   - Give certified quadrature for that integral. The known truncation-only bound is not enough; the discretisation error must be bounded too.
2. **Curvature without the Π tensor.**
   - Give an algorithm for Σ_{a,i,j} ω_a w_i w_j D_ij τ_ai τ_aj that never forms Π, which is (N_H T) × (N_T T) ≈ 1.7·10¹⁰ entries per layer at the demo.
   - Low-rank structure, streaming over held-out rows, and factoring through the per-head d_h-dimensional state are all welcome.
   - Give exact cost and memory at T = 256, N_H = N_T = 512, d_h = 8, and at T = 32, B = 4.
3. **The nested head law: exact or certified closure.** This is the core target.
   - Compute the forward covariances C^ℓ and the backward kernels Π^ℓ through attention and delta-rule blocks at fixed d_h exactly, or with certified error, without particle averages inside nonlinear maps. Possible routes:
     - **(a) Causal-softmax pair moments.** For q_t, k_u ∈ ℝ^d Gaussian fields (q = σ_q L Z_q, k = σ_k L Z_k, C = LLᵀ), find the smallest exact integral representation of E[p_tu p_sv] and of E[p_tu p_sv v-terms] for all t, s, u, v, for instance by conditioning on (q_t, q_s), using the scale-mixture structure of the scores, and a Fourier or Mellin form of the m-key softmax that generalises the two-key formula. Give certified bounds and the cost at T = 256, or prove that no o(T)-dimensional exact representation exists.
     - **(b) Delta-rule moments.** Use the scan's polynomial structure in β, k, q and the compact form S_t = V_t B_t K_tᵀ to give the second moments E_head[o_t o_sᵀ] and the backward analogues in closed form or as low-dimensional certified integrals (clamped L2 normalisation, silu conv, sigmoid β, decay gate).
     - **(c) If exact closure is out of reach, certified unbiasedness.** Bound sup‖D²Φ_ℓ‖ and the Lipschitz constant of D²Φ_ℓ on {C : λ_min(C) ≥ c₀}, explicitly in ε, c₀, d_h, T and the clamp, for attention and GDN. Use these to give the variance and expected cost of the Rhee–Glynn antithetic estimator of F(C^L) for the engine's smooth final functional, with each layer's population moment replaced by a mean over 2^ℓ heads. Give the cost to bound κ at R = 32.
     - **(d) Hybrids.** Any route that works for some depths and not others: say exactly where.
4. **Fixed-dimension parameters after elimination.**
   - Take a parameter whose gradient, given all hidden variables, is G = Σ_i w_i r_iᵀ R u_i, with u_i a sum over heads, so Γ is a mean over H heads of PSD per-head terms.
   - Prove or refute: E[J ψ(G)] = Cov(J, G)·L_e(Γ) exactly, and the V-particle plug-in L_e(Γ̂_V)·Ĉov_V has bias with a pure 1/V expansion (no V^{−½} term) when Γ ≥ γ₀ > 0, including e = 0.
   - Give explicit constants in γ₀, the per-head moments and e. Give the same for curvature.
   - State when Γ = 0 has positive probability, and what replaces the formula then.
5. **The readout-side finite-width term.** Derive in closed form the remaining ≈ +6 of item 7. It comes from:
   - the realised residual r(f) = softmax(f) − e_y;
   - the realised Hessian H(f) at logits f = R·N(x) = O(n^{−½});
   - the second-order network curvature.

   Also give the general finite-width κ correction per group: kernel fluctuation including the input-Gram term, plus the readout side.
6. **The engine rule.** For each group (attention W_q, W_k, W_v, W_o; GDN/KDA q, k, v, β, decay, conv, W_o, output gate; MLP/SwiGLU; embeddings; readout) and each optimizer (SGD, damped Adam, sign), state:
   - what the engine can compute exactly;
   - what it can estimate without bias, at what cost;
   - what it must refuse, and why the refusal is principled.

   Include memory and time at d_h = 8, T = 256, B = 2, K = 50304, depth 12 with 3:1 hybrids, and at the tiny depth-4 models.
