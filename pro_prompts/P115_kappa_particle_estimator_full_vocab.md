# An estimator of the infinite-width first-step gain and curvature that is exact or unbiased at a 50,000-token vocabulary

## What this is for

I'm building a scaling engine that derives, from a network's computation graph, the per-parameter rules (init scale, learning-rate multiplier, Adam ε, and so on) that make hyperparameters transfer across width, depth, batch size and training length. It takes the infinite-width limit with Tensor Programs.

To transfer a tuned base learning rate between architectures, it computes, per parameter group, the ratio κ = E b/E a of the curvature to the gain of the held-out loss along the first optimizer step at initialisation, **in the infinite-width limit**. The motivating case is a dense Llama-style transformer against hybrids with gated-delta-rule layers.

**How κ is computed now.** A "particle program" replaces each width-n law-of-large-numbers average by an average over V i.i.d. particles, with V ≈ 8–64 and R independent replicas. The bias is removed by extrapolating from widths V and 2V.

**Why that fails.** That approach fails at the real vocabulary (K = 50304):
- When the readout is sampled as particles, the bias coefficients in 1/V are **affine in K**. In a test model κ₁/κ = 2.75 + 1.23K. At K = 50304 and V = 64 the relative bias is about 970.
- The two-width Richardson residual is about 8.6κ.
- The raw unbiased U-statistic has a relative s.d. of about 6 per replica.
- The memory cost of the current representation, one masked copy of the weights per vocabulary row, is ≥ 160 GB.
- And |κ_V − κ_{2V}| is not a valid bound on κ_{2V}'s bias: both equal κ₁/(2V) at leading order.

I need an estimator that is exact, or unbiased at every V, for the networks the engine ships, at full vocabulary and with bounded memory, with a complete error analysis. The result is implemented in the engine and later formalised in Lean 4 + Mathlib.

Please give the complete theory and construction, as far as it goes. Be ambitious: prove general theorems and give algorithms with costs, not only examples, and go beyond the targets where the mathematics leads. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. For any target that is false, give the counterexample and the strongest true replacement. Write everything in your reply; don't put proofs in attached files.

## Setting

- **Network.** A wide μP pre-norm residual transformer:
  - x^{ℓ+1} = x^ℓ + αF_ℓ(N(x^ℓ)), where N is RMSNorm with ε > 0;
  - blocks are MLP/SwiGLU, causal softmax attention with 1/d scores, or a gated delta rule (L2-normalised q, k, sigmoid β, decay gate, per-head RMS_ε);
  - then a final RMSNorm and logits f = R·N(x^L).
- **Readout.** R ∈ ℝ^{K×n} is i.i.d. N(0, 1/n²), untied and read only at the output (BP-like).
- **Sizes.** Width n → ∞ with hidden widths r·n and heads ∝ n at fixed head dimension. Batch B, sequence length T, depth and K are fixed, with K up to 5·10⁴.
- **The step.** One step from init on a training batch with the realised cross-entropy residual: θ_h ← θ_h − c·η_h·u_h, with u = g (SGD), g/(|g| + ε_A) (damped Adam) or sign(g).
- **The quantities.** On an independent held-out batch:
  - a = −E[r(f)ᵀḟ] and b = E[ḟᵀH(f)ḟ] + E[r(f)ᵀf̈];
  - r = softmax(f) − e_y and H = diag p − ppᵀ;
  - the limit values are A = lim E a, B = lim E b and κ = B/A;
  - at the limit, r₀ = 1/K − e_y and H₀ = I/K − 11ᵀ/K².
- **The particle program.** Particles i = 1..V are i.i.d. copies of the per-coordinate limit variables (the Tensor Programs Z-variables of each width-indexed vector). Each LLN average (1/n)Σ_j φ(x_j) becomes (1/V)Σ_i φ(Z_i). Empirical normalisers q̂ = (1/V)Σ h_i² + ε enter nonlinearly.

## What is known (refereed; you may quote these)

1. **Exact Gaussian conditioning.**
   - W given (WX = Y, WᵀU = V) equals M + Q_U W̃ Q_X, with M = YX† + (U†)ᵀVᵀQ_X. No full rank is needed.
   - The sequential form is g = ω + σΠ_V^⊥z (TP3 Lemma K.9 / condTrick), with rank-one updates.
   - Inverse perturbation: ‖G_n⁻¹ − G⁻¹‖ ≤ 2‖Δ‖/λ² whenever ‖Δ‖ ≤ λ/2.
2. **The readout Gram is Wishart.** E[G_V J G_V] = (1 + 1/V)J + tr(J)I/V. A V-particle readout second moment therefore carries the relative factor 1 + K/V: E r₀ᵀGH₀Gr₀ = w_K(1 + K/m) exactly, with w_K = (K−1)/K².
3. **Network curvature at a BP-like readout.** The network-curvature part vanishes in the limit, so B = E ḟ̊ᵀH₀ḟ̊, a contraction of the first-order tangent; no second jet is needed. At finite V the realised-residual NC term carries an O(1/V) piece that only partly cancels the Gauss–Newton self-term (V·NC ≈ −5.4 ± 0.5 against +7.6 in a toy).
4. **Exact readout integration at fixed r₀, H₀.** Given the hidden-particle tape, E_ρ[â | w] and E_ρ[b̂ | w] are closed-form traces of the V×V hidden kernel Q, including the normaliser projections. The finite-V bias then has coefficients that are K-free in the gain (α_j), and affine in K in the curvature (β_j). The K-term is exactly tr(H)·tr(QQᵀ)/N², the readout Wishart term.

   In the tanh–RMSNorm toy:
   - β₁/β₀ = 2.75 + 1.23K and β₂/β₀ = 1.74 + 0.98K;
   - E b̂ is exactly affine in K at every V.
5. **Unbiased construction for polynomial statistics (proved).** With exact population normalisers, a distinct-index U-statistic of the remaining polynomial in particle means is unbiased at every V ≥ 2, with Hoeffding variance.
   - Empirical normalisers inside a U-statistic are biased (+68% at V = 4).
   - Cross-fitting the full program through the normalisers leaves O(1/V).
   - A collision-partition identity gives a convergent normaliser series.
   - No polynomial-expectation estimator exists for a nonpolynomial function of a mean (a Bernoulli-type obstruction).
6. **Extrapolation.**
   - Three-width extrapolation (V/2, V, 2V) leaves O(V⁻³), with the remainder bound |r(2V)| ≤ |c₂|/(4V²) stated, not derived. The remainder constants proved so far are vacuous (L⁶ ≈ 10⁸, ε^{-10} factors).
   - A delete-one jackknife leaves V⁻².
   - The ratio κ_V = E b̂/E â has its own k₂ term.
7. **Sign steps.** E sign of a particle mean has a V^{-1/2} term from Edgeworth: −γφ(t)(1−t²)/3, with √V·E sign → −0.2047 at t = 0. Richardson in integer powers of V does not remove it.
8. **Exact kernel recursions exist for SGD rows.** For example, the residual RMSNorm MLP limit kernel with the final-norm factor 1/(s_L(x)s_L(z)). The engine computes the hidden LLN statistics (normalisers, kernels) exactly where such recursions exist.
9. **The finite-width model itself** deviates from the limit at O(1/n): κ_n = κ∞[1 + (K − φ₁/K)/n + …] in a minimal residual model. That is separate from the particle bias.

## Targets

1. **Exact readout integration with the realised residual.**
   - Setting: a fixed V×V hidden kernel Q and vectors h_H, h_T ∈ ℝ^V (the hidden-particle tape); R ∈ ℝ^{K×V} i.i.d. N(0, 1/V²); f_H = R h_H and f_T = R h_T; ḟ = −λV R Q Rᵀ r(f_T).
   - Integrate every Gaussian degree of freedom except the 2K-dimensional (f_H, f_T) in closed form, via R = (conditional mean given f_H, f_T) + R̃Π.
   - Express E a and E b as expectations over (f_H, f_T) alone, with coefficients given by traces of Q, Π and their products.
   - Then reduce the remaining 2K-dimensional softmax expectation. At K = 5·10⁴ it cannot be done by brute quadrature. Use the exchangeability of the classes and the near-zero logits (f = O(n^{-½}) at a μP readout) to reduce it to low-dimensional integrals, or to an expansion in the logit scale with explicit remainders.
   - Give the cost in V and K. Sanity check: with h_H = h_T and Q = I/V, it must reduce to E[rᵀGr] = A + J/V and E[rᵀGHGr] = B + D₁/V + D₂/V², with G = (zzᵀ + W)/V, W ~ Wishart(V−1, I_K).
2. **The finite-V bias after exact readout integration.** With exact normalisers and the readout integrated as in target 1:
   - give E 𝒜 = A + A₁/V + O(V⁻²) and E ℬ = B + B₁/V + O(V⁻²) with A₁, B₁ explicit;
   - prove the remainder constants are bounded uniformly in K, or give a counterexample;
   - decide whether an estimator of B unbiased at every V exists, given that the softmax is nonpolynomial in the logit Gaussian. If none exists, give the smallest-bias construction from one draw of V particles and its variance.
3. **Normalisers.** For the norms the engine ships (RMSNorm, LayerNorm, the per-head RMS after the delta rule, F.normalize of q and k), say which statistics must be computed exactly for unbiasedness, and give their exact recursions, or the cheapest unbiased substitute where an exact recursion is out of reach.
4. **Sign and damped Adam.** Give the analogue of targets 1–2 when the step is sign or damped Adam of a particle-averaged gradient: the correct expansion in V (with V^{-1/2} terms near zero margin, non-uniform in the margin), whether the terms cancel in κ, and an estimator or extrapolation rule with a valid error bound.
5. **A valid error bound.** For the estimator you construct, give a confidence statement for |κ̂ − κ| that the engine can compute from its own replicas: bias bound plus Student-t sampling error, with no unverified remainder assumption. Include the K-dependence and the memory and time cost at K = 50304, V = 64, R = 32 replicas, B = 2, T = 256.
6. **Generalise.** Give the general rule for a program built from i.i.d. particle means passed through smooth maps (normalisers, softmax, sigmoid gates) and products: when an exactly unbiased or exact estimator exists, which statistics must be computed exactly, and the best achievable bias order otherwise.
