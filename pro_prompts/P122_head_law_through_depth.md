# Unbiased or certified head-law expectations through depth for attention and delta-rule transformers, and the full finite-width readout correction

## What this is for

I'm building a scaling engine that derives, from a network's computation graph, the per-parameter rules (init scale, learning-rate multiplier, Adam ε, ...) that make hyperparameters transfer across width, depth, batch size and training length. It works in the infinite-width limit with Tensor Programs. It never fits constants: everything comes from theory, with stated assumptions and certified numerics.

To transfer a tuned learning rate **between architectures**, the engine computes, per parameter group h, the ratio κ_h = E b_h / E a_h. This is the curvature over the gain of the held-out loss along the first optimizer step, in the width limit. The release demo transfers from a dense Llama-style transformer to hybrids that replace 3 of every 4 attention blocks with gated-delta-rule (GDN) or KDA blocks. It runs at vocabulary K = 50304, under Adam with tiny ε, which is effectively sign descent.

**The single obstacle left is depth.** At depth 1 every group's κ is now exact or unbiased. From depth 2 onwards, the layer covariances the exact formulas need are **nonlinear functions of other blocks' head-law expectations**. Particle estimates of them leave an O(1/V) nested bias, which no fixed-V estimator can remove. I need the theory that removes or certifies that bias at practical cost, and the complete finite-width readout correction for every group.

Please give the complete theory and construction, as far as it goes. Be ambitious: prove general theorems, reduce as far as the structure allows, and give algorithms with their costs. Go beyond the targets where the mathematics leads. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. For any target that is false, give the counterexample and the strongest true replacement. Write everything in your reply, not in attached files.

## Setting

**Network.**
- Pre-norm residual transformer: x^{ℓ+1} = x^ℓ + α F_ℓ(N(x^ℓ)), where N = RMSNorm_ε (ε > 0, gains 1).
- A final RMSNorm, then logits f = R·N(x^L).
- Width n → ∞. Batch B, sequence length T, depth L and vocabulary K are fixed.
- Demo values: d_h = 8, T = 256, B = 2. Tiny test models: depth 4, B = 4, T = 32.

**Attention blocks.**
- Causal softmax with H = n/d_h heads, d_h fixed.
- q, k, v ∈ ℝ^{d_h} per head, from W_q, W_k, W_v applied to N(x_t).
- Scores ⟨q_t, k_u⟩/d_h, softmax over u ≤ t; output W_o.

**GDN/KDA blocks.** Per head:
- S_t = α_t S_{t−1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ, with o_t = S_t q_t.
- q and k are L2-normalised with a clamp, after a short causal convolution and silu.
- β = sigmoid(linear); α_t a decay gate, per head (GDN) or per channel (KDA).
- Then a per-head RMS_ε, an output gate, and W_o.

**Initialisation (μP).**
- Weights i.i.d. N(0, σ²/fan_in).
- Readout R i.i.d. N(0, 1/n²), untied.
- Embeddings N(0, 1).

**Width-limit structure.**
- Heads are i.i.d. particles from a head law.
- The forward map on the M×M stream covariance (M = B·T positions) is C^{ℓ+1} = Φ_ℓ(C^ℓ) = C^ℓ + α² E_head[o oᵀ], where q, k, v ~ N(0, C^ℓ) are passed through the block's normaliser.
- The adjoint P^ℓ (the backward covariance) obeys an analogous linear-in-P, nonlinear-in-C recursion.
- E_head is a 2Md_h-dimensional integral for attention, and higher for GDN.

**The step and the quantities.**
- One step θ ← θ − η ψ(g), coordinatewise, with ψ(g) = g/(|g| + e) (e → 0 is sign descent), or SGD.
- On an independent held-out batch: a_h = −E[r(f)ᵀḟ] and b_h = E[ḟᵀH(f)ḟ].
- In the limit, r₀ = 1/K − e_y and H₀ = I/K − 11ᵀ/K².

## Known results (refereed and checked numerically; quote freely)

1. **Readout elimination through Adam (exact given the hidden variables).**
   - Since R is Gaussian and independent of the hidden tape, each coordinate's gradient and the held-out tangent are jointly Gaussian.
   - With S_ai^pp = ⟨D_ap, D_ip⟩/n² and Γ_pp = Σ_ij w_iw_j(δ_{c_ic_j} − 1/K)S_ij^pp, the gain is Σ_p η_p (coefficients)·S_ai^pp·L_e(Γ_pp).
   - Here L_e(v) = E[e/(e + √v|Z|)²], so L₀(v) = √(2/π)/√v. The curvature is a 2-D Gaussian integral per coordinate pair.
2. **Per-head reduction.**
   - For a projection's coordinate p = (head, channel j, input coordinate β): S = xᵀB x and Γ = xᵀA x, with x = N(x)_{·β} ~ N(0, C) independent of the head at leading order.
   - Leave-one-head backward isotropy is assumed here, and holds numerically.
   - E_x[xᵀBx·L_e(xᵀAx)] reduces exactly to a 1-D determinant integral over the range of A, with truncation and discretisation certificates.
   - Labels must be class-contracted first: individual τ_ai diverge like log(1/e) under sign descent, but the contracted τU converges.
3. **Curvature without the M×M×(rows) tensor Π.**
   - One adjoint covariance propagation and one forward covariance propagation suffice.
   - Layer transport: (4.9) δC^{ℓ+1} = δC^ℓ + α² D Φ_ℓ[δC^ℓ].
   - These are exact given the population C^ℓ and P^ℓ, and checked against an explicit Π at n up to 4096.
4. **Distinct-head U-statistics.** These are unbiased for quadratic functionals of head expectations, needing only a finite second moment.
5. **One-level plug-in bias.**
   - For one nonlinear map of a head mean with population variance ≥ γ₀ > 0, the V-particle plug-in bias has a pure 1/V expansion, with no V^{−½} term, including sign descent.
   - Measured: V·bias = −0.0708 → −0.0678 against a predicted −0.0718.
   - This is proved for one level only, not through depth.
6. **Fixed-V impossibility.** No estimator using a fixed number of i.i.d. head samples is unbiased for a nonpolynomial function of a head expectation.
7. **Multilevel (Rhee–Glynn antithetic) estimator.**
   - Each layer's population moment is replaced by a mean over 2^ℓ heads.
   - It is unbiased with finite variance under uniform sample-map bounds.
   - The recursion needs a correction for the (M₂/2)‖x_F − m‖² term: b_{j+1} = (M₁ + M₀M₂)b_j + M₁a_j/√2 + M₂a_j²/2, or an L⁴ induction.
   - On a depth-3 toy: E Δ_k² ∝ 4^{−k}, the estimator is unbiased (z = 0.5), and its cost is 3.7× level 0.
   - **The hypotheses fail for attention**, whose values are Gaussian and unbounded.
   - **For GDN**, the clamp forces a likelihood-ratio repair with variance (2/√3)^D, D ≈ 10⁴.
8. **Smoothness of Φ_ℓ on {C ⪰ c₀I}.** Population derivative bounds exist with explicit constants, even through hard clamps, by differentiating the Gaussian density rather than the clamped function. They are tight in rank-one directions.
9. **The finite-width readout term (one attention block, SGD on W_o, d_h = 8, T = 3, K = 3, B = 4, ε = 0.1).**
   - The total coefficient n(b/b∞ − 1) ≈ 112.7 splits into a kernel part of 102.85 and a readout part c_ro = +9.82 ± 0.04 (exact simulation 9.79 ± 0.03).
   - The readout part's terms: (i) readout Wishart +3.00, (ii) final-norm projection −3.14, (iii) realised residual and Hessian +23.77, (iv) network curvature rᵀf̈ −13.81.
   - Term (iv) is a closed form in the same tape.

## Targets

1. **Multilevel through attention with unbounded values.**
   - Give L⁴ (or L^p) sample-map bounds for x ↦ f(R(x)^{½}Z) as they arise in attention's head law. Here Z is the Gaussian source, R(x) the input covariance, and f the score-softmax-value map with its RMS normaliser.
   - The constants should be explicit in c₀, ε, d_h, T and the softmax temperature.
   - Then give the corrected multilevel recursion, the variance and the expected cost of the antithetic estimator of the engine's final functional F(C^L, P^L) through L blocks, at T = 32 and T = 256.
   - If uniform bounds are impossible, find the weakest moment condition that works and verify it for attention.
2. **A smooth, exact-in-law replacement for the GDN clamp.**
   - Find a representation of the clamped L2 normalisation q/max(‖q‖, c) (and k likewise) that keeps the head law exact and makes the multilevel sample maps smooth. One route is polar coordinates with the radius integrated analytically. The aim is to remove the (2/√3)^D likelihood-ratio variance.
   - Give the resulting bounds and cost for GDN and KDA.
3. **Bias through depth for the plug-in.**
   - Prove the nested pure-1/V expansion of the plug-in estimator through L layers (each layer's head mean estimated from V particles, then passed through Φ_ℓ and the final nonlinear functional), with an explicit O(V^{−2}) remainder in terms of the derivative bounds of item 8.
   - This is what a Richardson extrapolation over V/2, V, 2V needs to be certified.
   - Give the extrapolated estimator, its certified bias bound and its variance, and compare its cost with the multilevel estimator.
4. **Deterministic closure where it exists.**
   - Identify any architecture or regime where C^ℓ and P^ℓ through depth are exactly computable without sampling, for instance:
     - attention at small scores, with an explicit remainder;
     - the delta rule's polynomial structure in β, k, q at init;
     - the decay-dominated regime.
   - Say how far each reaches in depth and T before the certified error exceeds a given tolerance.
5. **The finite-width readout correction for every group.**
   - Give c_ro in closed form for every parameter group (attention W_q, W_k, W_v, W_o; GDN/KDA projections, gates, conv, W_o, output gate; MLP/SwiGLU; embeddings; readout) under SGD, damped Adam and sign descent.
   - Include all four terms (i)–(iv), the sign step's atom and boundary terms, and the general cross-Gram.
   - Check your formula against the one-block value +9.82.
6. **The engine rule.** For each group and optimizer, state:
   - what is exact;
   - what is unbiased at what cost (multilevel or extrapolated);
   - what is certified-biased;
   - what must stay stated or refused.

   Include time and memory at the tiny depth-4 models and at the demo (depth 12, 3:1 hybrids, T = 256, B = 2, K = 50304), with R = 32 replicas.
