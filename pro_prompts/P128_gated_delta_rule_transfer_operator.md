# Exact head-law second moments of gated delta-rule (GDN/KDA) linear attention at fixed head dimension, by a transfer operator in head space

## What this is for

I'm building a scaling engine that derives, from a network's computation graph, the per-parameter rules that make hyperparameters transfer. It works in the infinite-width limit (Tensor Programs) and never fits constants: everything comes from theory with stated assumptions and certified numerics.

To transfer a learning rate between a dense transformer and hybrids that replace 3 of every 4 attention blocks with gated-delta-rule (GDN) or KDA blocks, the engine needs, at **fixed head dimension** d_k = d_v = 8 (heads ∝ width), each block's head-law second moments. These are the forward covariance of the block's output across positions, and the adjoint's analogue. They are expectations over the head law: high-dimensional integrals with no small parameter, because the delta-rule scan is O(1) nonlinear at init. GDN blocks are 9 of the demo's 12 blocks, so this is the largest piece still estimated by Monte Carlo. The results will be implemented in the engine and later formalised in Lean 4 + Mathlib.

Please give the complete theory and construction, as far as it goes. Be ambitious: prove general theorems, reduce as far as the symmetries allow, give algorithms with costs, and go beyond the targets where the mathematics leads. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. For any target that is false, give the counterexample and the strongest true replacement. Write everything in your reply, not in attached files.

## The block (per head)

**Inputs.** At each position t, the block reads x_t ∈ ℝⁿ (after RMSNorm). Projections give q_t, k_t ∈ ℝ^{d_k}, v_t ∈ ℝ^{d_v}, a scalar β_t-logit and a decay-gate logit. In the width limit, for one head, these are jointly Gaussian across positions, with covariance C (the M×M position covariance, M = B·T, block-diagonal over sequences), times σ²I in head coordinates. Heads are i.i.d.

**Preprocessing.** q and k pass through a short causal convolution of width w (typically 4), then silu, then clamped L2 normalisation, k̂ = k/max(‖k‖, c), and the same for q.
- β_t = sigmoid(β-logit_t).
- α_t = exp(−softplus(decay-logit_t)·A) is a scalar per head (GDN) or a diagonal d_k×d_k matrix per channel (KDA).

**Scan.** S_t = α_t S_{t−1}(I − β_t k̂_t k̂_tᵀ) + β_t v_t k̂_tᵀ, with S_{−1} = 0. Output o_t = S_t q̂_t, then a per-head RMS_ε over d_v, an output gate, and W_o.

**Wanted.** E_head[o_t o_sᵀ] for all t, s, and the adjoint's analogue: the expected Jacobian products that give the backward covariance.

## Known results (refereed; quote freely)

1. **The scan's compact form** S_t = V_t B_t K_tᵀ (WY representation), and the tangent and reverse scans, are exact and checked by finite differences.
2. **Value elimination.** The values v enter linearly, so they can be integrated out exactly (Gaussian). What remains is a function of the q, k, β, α histories. The per-head RMS_ε can be handled by a Laplace representation.
3. **No smooth exact-in-law replacement of the clamp exists.** The clamp itself is Lipschitz, and its Jacobian gives a multilevel level-variance rate N^{−3/2} (measured). The unbiased multilevel Monte Carlo estimator works, but gives no deterministic answer.
4. **Block-0 independence.** At the first block, positions with distinct tokens have independent inputs, and identical tokens have identical inputs. Deeper blocks have dense C.

## Targets

1. **Transfer operator under independence.**
   - Suppose the keys k̂_t are independent across t, and independent of the gates. This holds exactly at block 0 for distinct tokens before the convolution, or conditionally on a low-rank factor of C (target 3).
   - Then the second moments of S_t follow an exact linear recursion: the transfer operator 𝒯 on S ⊗ S (or on E[S_t ⊗ S_t] and the mixed E[S_t ⊗ S_s]).
   - Write 𝒯 explicitly. Its coefficients are moments of the clamped normalised Gaussian (E[k̂k̂ᵀ], E[k̂k̂ᵀ ⊗ k̂k̂ᵀ], and so on, each a certified 1-D or 2-D integral) and of the gates.
   - Give E[o_t o_sᵀ] from it, including q̂'s moments and the per-head RMS.
2. **Symmetry reduction.**
   - Rotation invariance in head space reduces 𝒯 to the commutant of the stabiliser of the mean or factor span. Give the invariant subspace and its dimension as a function of d_k, d_v and r = rank of the conditioning span.
   - Expect a handful of scalars when r = 0. Give the reduced recursion for GDN (scalar α) and KDA (diagonal α, which breaks full rotation invariance down to permutations and signs).
3. **Restoring independence deeper.**
   - For dense C, write C = D + FFᵀ + E: diagonal, plus rank r, plus a small remainder.
   - Conditional on the r factor projections, the keys are independent again. Give the conditioned transfer operator, the (r + small)-dimensional outer integral, and a certified bound on the E-remainder via Price's theorem, with first-order correction and second-order bound.
4. **The causal convolution.**
   - A width-w causal convolution before the nonlinearity makes consecutive keys dependent, even at block 0.
   - Give the exact treatment: a Markov chain over w-windows, an augmented state for 𝒯, or a certified bound. State the cost as a function of w and d_k.
5. **The adjoint.**
   - Give the analogous exact recursion for the backward covariance: the reverse scan's second moments and the Jacobians of the clamp, silu, β and α. The clamp's Jacobian is discontinuous at ‖k‖ = c, so say how its moments are certified.
6. **Certified error and cost.**
   - Give the certified total error of E[o_t o_sᵀ] (quadrature for the clamped-Gaussian moments, the E-remainder, truncation of any series).
   - Give the cost at T = 32 (B = 4) and at T = 256 (B = 2), d_k = d_v = 8, w = 4, for GDN and KDA.
   - Say where the construction stops being exact and what must remain sampled or stated.
