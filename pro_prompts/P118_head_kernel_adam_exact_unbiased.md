# First-step gain and curvature of attention and gated-delta-rule groups at fixed head dimension under Adam: exact or unbiased computation in the width limit

## What this is for

I'm building a scaling engine that derives, from a network's computation graph, the per-parameter rules (init scale, learning-rate multiplier, Adam ε, and so on) that make hyperparameters transfer across width, depth, batch size and training length. It takes the infinite-width limit with Tensor Programs.

To transfer a tuned base learning rate **between architectures**, the engine computes, per parameter group h, the ratio κ_h = E b_h / E a_h of the curvature to the gain of the held-out loss along the first optimizer step, in the width limit. The release demo transfers it from a dense Llama-style transformer to hybrids that replace 3 of every 4 attention blocks by gated-delta-rule (GDN) or KDA blocks, at vocabulary K = 50304, under Adam.

**Where it stands now.**
- The readout is solved. It is taken in its width limit, with exact class contractions and labels integrated exactly under SGD. No K-sized arrays remain, and the old path's K/V bias is gone.
- For MLP and SwiGLU hidden groups there is an exact kernel recursion for the gain a_h, under SGD and Adam alike, checked against the executed first step to within 1σ.
- **Attention and delta-rule heads are what block it.** Heads grow ∝ n at a fixed head dimension d_h. Their first-step kernels are expectations over the head law: a high-dimensional integral per head, of dimension 528 in the demo configuration (d_h = 8, a few positions).
- So the engine estimates them by a particle program: V i.i.d. particle heads, R replicas. Under Adam that estimate's error bound on E[a] exceeds E[a] itself for every hidden group. The tiny depth-4 models (B = 4, T = 32, V = 8, R = 12) give κ values of 0.01–0.18, all unbounded. No paired cross-architecture ratio is determined.

I need a way to compute these head-law expectations exactly, or unbiasedly with variance small enough to bound κ at R ≈ 32 replicas. It has to cover every attention and delta-rule parameter group, under Adam's first step (damped sign). Give it with a complete error analysis. The result is implemented in the engine and later formalised in Lean 4 + Mathlib.

Please give the complete theory and construction, as far as it goes. Be ambitious: prove general theorems, reduce the integrals as far as the symmetries allow, give algorithms with their costs, and go beyond the targets where the mathematics leads. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. For any target that is false, give the counterexample and the strongest true replacement. Write everything in your reply, not in attached files.

## Setting

- **Network.** A pre-norm residual transformer: x^{ℓ+1} = x^ℓ + α F_ℓ(N(x^ℓ)), with N = RMSNorm_ε (ε > 0, gains 1), then a final RMSNorm and logits f = R·N(x^L). Width is n → ∞, with hidden widths r·n. Batch B, sequence length T, depth L and vocabulary K are fixed.
- **Attention blocks.** Causal softmax attention with H = n/d_h heads, fixed d_h:
  - per head, q_t, k_t, v_t = W_q, W_k, W_v applied to N(x_t) ∈ ℝ^{d_h};
  - scores ⟨q_t, k_u⟩/d_h, softmax over u ≤ t;
  - output W_o of the concatenated heads.
- **Delta-rule blocks (GDN).** Per head:
  - S_t = α_t S_{t−1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ, with S_{−1} = 0, and o_t = S_t q_t;
  - q, k are L2-normalised (clamped) after a short causal convolution and silu;
  - β_t = sigmoid(·) of a linear map, and α_t a decay gate, per head (GDN) or per channel (KDA);
  - then a per-head RMS_ε over d_v, an output gate, and W_o.
- **Initialisation (μP).** Weights are i.i.d. N(0, σ²/fan_in). The readout R is i.i.d. N(0, 1/n²), untied and read only at the output (BP-like). Token embeddings are i.i.d. N(0, 1).
- **The step.** One step from init on a training batch with the realised cross-entropy residual: θ_h ← θ_h − c·η_h·u_h, where u = ψ(g) = g/(|g| + ε_A) is Adam's first step (ε_A → 0 is sign descent). Also SGD, u = g.
- **Quantities.** On an independent held-out batch:
  - a_h = −E[r(f)ᵀḟ] and b_h = E[ḟᵀH(f)ḟ] (network curvature vanishes at the BP-like readout);
  - κ_h = E b_h / E a_h.
  - At the limit, r₀ = 1/K − e_y and H₀ = I/K − 11ᵀ/K².

## What is known (refereed; you may quote these)

1. **The readout in its width limit.**
   - The tangent is ḟ_a = −λ Σ_i q_i k_ai r_{c_i}, with class contractions r_cᵀr_d = δ_cd − 1/K and r_cᵀH₀r_d = (δ_cd − 1/K)/K.
   - For SGD with i.i.d. labels from π:
     - A = λ(‖π‖² − 1/K) Σ_a v_a Σ_i q_i k_ai;
     - B = (λ²/K) Σ_a v_a[(1 − 1/K) Σ_i q_i² k_ai² + (‖π‖² − 1/K) Σ_{i≠j} q_i q_j k_ai k_aj].
   - Here k_ai is the group's hidden kernel between held row a and training row i.
2. **Exact kernels where they exist.** For MLP and SwiGLU groups under SGD the kernel factorises into forward and backward NNGP kernels, with exact recursions through RMSNorm and residuals:
   - k(x,z) = ησ_R² V^L(x,z)/(s_L(x)s_L(z)), with s_j = √(Q^j(x,x) + ε);
   - Q^{j+1} = Q^j + α²σ²A_j and V^{j+1} = V^j(1 + α²σ⁴Ȧ_j/(s_j s_j)).

   For damped Adam the gain has the form E[X ψ(Y)] with (X, Y) jointly Gaussian:
   - E[X sign Y] = C√(2/π)/√V;
   - E[X·Y/(|Y|+ε)] = C·K(ε/√V)/√V, with K(e) = ∫₀^∞ 2e/(x+e)² φ(x)dx.
3. **Attention and delta-rule forward maps at fixed head dimension.**
   - In the width limit heads are i.i.d. particles; the forward covariance step is a head-law integral.
   - Its dimension is 2Md_k for attention and M(2d_k + 2d_v + 2) for GDN, with M the number of positions involved.
   - μP 1/d attention is uniform at init up to fluctuations: E‖p_t − 1/t‖² ≤ σ²σ²tM²/(4d).
   - The delta scan has an exact compact form S_t = V_t B_t K_tᵀ.
4. **Groups that are undefined or refused at leading order.**
   - W_Q and W_K at uniform attention: A₀ = B₀ = 0, so κ is undefined.
   - GDN W_o: a∞ ≈ 0 (measured E[a] = 0.0105 ± 0.045).
   - SGD on q/k projections with unclamped L2 normalisation at d_k ≤ 8: the fourth moment is infinite.
5. **Finite-width correction.** Attention W_o's 1/n coefficient is large, n(b/b∞ − 1) ≈ 105, conjecturally a head-fluctuation term Σ_h = d_h·Cov_head.
6. **Position 0 of the delta rule.** Certified interval-Taylor quadrature at the actual ε is implemented. W_v, the decay and the β gate derive; transverse q/k groups are refused under SGD with first-token coincidence.
7. **Particle estimators.**
   - Distinct-index U-statistics of polynomial particle statistics are unbiased at every V ≥ degree, via the collision-partition identity.
   - Empirical normalisers inside a U-statistic are biased.
   - Three-width Richardson in V leaves an uncertifiable O(V⁻³) remainder.
   - E[sign] of a particle mean has a V^{-1/2} term near zero margin.
   - No polynomial-expectation estimator exists for a nonpolynomial function of a mean.
8. **Measured (demo-scale tiny models, Adam, K = 50304, Zipf labels).**
   - Every hidden group's E[a] error bound exceeds E[a].
   - Hidden gain and curvature shrink several-fold between V = 2 and V = 16, at both K = 64 and K = 50304, so the bias is in the hidden layers, not the readout.
   - Memory: 6–8 GiB per replica at V = 4–16, T = 32–256.

## Targets

1. **Reduce the head-law integrals.** For each attention group (W_v, W_o, and W_q/W_k wherever their κ is defined) and each delta-rule group (q, k, v projections, the β and decay gates, the conv, W_o, the output gate), write the width-limit first-step a_h and b_h under SGD and under damped Adam as explicit head-law expectations. Then reduce them as far as the symmetries allow:
   - rotation invariance within a head;
   - exchangeability of heads and positions;
   - the uniform-attention structure at init;
   - the low rank of the delta scan's state over T steps.

   Say exactly what dimension remains, as a function of d_h, d_v, T and B. Where closed forms exist (Gaussian integrals of softmax at small logits; the delta scan's polynomial structure in β, k, q), give them.
2. **An exact or unbiased estimator.** For what remains, give either an exact quadrature with a certified error, or an unbiased estimator of E a_h and E b_h whose variance is small enough that κ_h is bounded at R ≈ 32, V ≤ 64. Damped Adam's ψ is nonpolynomial in the particle mean, and an unbiased estimator of E[X ψ(Y)] from particles is obstructed in general. Find the structure that avoids this, for example conditioning on the head's Gaussian sources so that ψ acts on a Gaussian with known moments, as in the known E[X ψ(Y)] closed form. Or prove that it can't be avoided, and give the smallest-bias construction.
3. **Adam with label integration.** Under Adam, the hidden Gaussians have covariance ∝ r_{c_i}ᵀr_{c_j} = δ − 1/K, which depends on the training labels' equality pattern. Give E over i.i.d. labels of the curvature U-statistic in closed form, summing over equality patterns, so that Adam groups don't sample labels.
4. **A certified sampling error.** Give a structural bound on the variance or range of the estimator, for example through the training labels' class multiplicities, tight enough that the error bound on E b is much smaller than E b at R = 32, so that κ's interval is computable from the run.
5. **The finite-width correction.** Derive the head-fluctuation coefficient for attention W_o, the conjectured Σ_h = d_h·Cov_head plus the stream-Gram fluctuation, and check it against n(b/b∞ − 1) ≈ 105 at d_h = 8, T = 3, K = 3, B = 4.
6. **The engine rule.** State, per group and per optimizer, what the engine can compute exactly, what it can estimate without bias and at what cost, and what it must refuse. Include the memory and time at d_h = 8, T = 256, B = 2, K = 50304.
