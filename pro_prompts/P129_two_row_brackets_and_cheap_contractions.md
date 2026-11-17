# Certified softmax pair moments under correlated Gaussian scores: two-row moment brackets, sub-clique exact contractions, the large-query tail, and propagation from an exact first block

## What this is for

I'm building a scaling engine. It derives, from a network's computation graph, the per-parameter rules that make hyperparameters transfer. It works in the infinite-width limit (Tensor Programs) and never fits constants: everything comes from theory with stated assumptions and certified numerics.

To transfer a learning rate between architectures, it needs the attention block's head-law expectations at **fixed head dimension d_h = 8**, through depth. A new construction now **certifies** these at the tiny test models: T = 32, score scale θ = 1, certified error below 10⁻³ of the largest entry. It does not scale. At the demo, T = 256, the certified cross-row entries would cost about 300 CPU-days. This prompt asks for the mathematics that removes that wall and closes the remaining non-rigorous steps. The results will be implemented in the engine and later formalised in Lean 4 + Mathlib.

Please give the complete theory and construction, as far as it goes. Be ambitious: prove general theorems, give algorithms with their costs, and go beyond the targets where the mathematics leads. Constants must be informative at T = 32–256 and d_h = 8. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. For any target that is false, give the counterexample and the strongest true replacement. Write everything in your reply, not in attached files.

## The quantity

**Scores.** Per head, q, k, v ~ N(0, C ⊗ σ²I_{d_h}), with C the M×M position covariance and M = B·T (block-diagonal over sequences). Causal softmax p_t = softmax_{u≤t}(θ⟨q_t, k_u⟩/d_h).

**Value-integrated forward map.** Ω_ts = E[p_tᵀ R p_s] for all t, s, where R is the value covariance (= C, up to scale). The adjoint also needs degree-4 monomials Ψ, i.e. E[p_tu p_tv p_sw p_sx] contracted with fixed matrices.

**Conditioning on queries.**
- Given q_t (and q_s), the scores of row t are exactly Gaussian, with covariance |q_t|²·C_kk/d_h² restricted to u ≤ t (when q is independent of k).
- Two rows need the 2×2 Gram matrix of (q_t, q_s), which is Wishart.

## The construction that works (verified numerically)

1. **The floor.** Centre each score row at its baseline mean: g̃ = g − a·g, with a the uniform causal weights (1/t on u ≤ t). Then Z̃_t = Σ_u a_u e^{g̃_u} ≥ 1 on every draw, by Jensen (minimum 1.00003 over 10⁶ draws). Write p_tu = a_u y_u / Z̃_t with y = e^{g̃}.
2. **Single rows.**
   - Expand 1/Z̃² around m = E Z̃. Given q, every E[num·Z̃^k] is an exact multiset sum of lognormal moments.
   - The exact worst-case remainder constant is c* = Σ_{j≥n} C(j+pw−1, j)(1−1/m)^{j−n}; for pw = 2 it is m² + nm.
   - Bound/true ratio: 1.09–1.51 at typical |q|, 1.36–3.71 at the 99.9% quantile. It is flat in T.
3. **Stieltjes brackets, for the PSD diagonal case.**
   - μ(dz) = E[yᵀRy; Z̃ ∈ dz] is a positive measure on [1, ∞) with exact moments. Gauss gives a lower bound and Gauss–Radau (node at 1) an upper bound.
   - At equal moment order these are far sharper than the Taylor bracket: relative half-width 1.7e-5 at K = 4 and 4.3e-6 at K = 5, against 4.6e-5 for Taylor at K = 4 (T = 32 median). At fixed |q|, K = 6 Stieltjes is 10–80× narrower than Taylor n = 6.
   - The lognormal indeterminacy stalls the brackets only where the query law has no mass (|q|² ≥ 64, tail probability about 1e-10).
4. **Cross rows.**
   - Two floors. The upper bound is a sum of single-row remainders; the lower bound uses a tangent plane, the exact product term, or a Cauchy–Schwarz product.
   - The binding entries are off-diagonal pairs involving short-prefix rows, at about 1e-3 per entry. There the n = 2 two-floor bound is 1.19× the true remainder.
5. **The query integral.**
   - χ_d for single rows; the Wishart law of the 2×2 query Gram for pairs. It is truncated at |q| ≤ 9√R_tt, with the tail charged at the trivial bound.
   - **Unconditional moments over q diverge for k ≳ 5** at θ = 1, d = 8. So the moment problem must be posed conditional on q.
   - At large |q|, w = Z̃/m > 2 has mass, so the Taylor series in (1 − w) leaves its radius of convergence.
6. **Block 0 is exact.**
   - C⁰ is the token-identity Gram, so distinct tokens are independent and repeats identical. The Gamma/Laplace trick then works with token multiplicities, plus χ quadrature in |q|.
   - Verified against 10⁶-head Monte Carlo: max |z| 3.15.
   - With RoPE, same-row entries are exact with the 4 plane norms as outer variables (+3 dimensions). Cross-row RoPE entries would need +3 (same token) or +9 (different tokens) dimensions.
7. **Deeper blocks have no low-rank factor structure.** For ℓ ≥ 1, C^ℓ is not diagonal + low rank + small at any rank ≤ 40 of 128. The residual decays smoothly with no gap.
8. **Cost.**
   - An exact moment is a contraction over a complete graph on k + 2 indices. Multisets save k!, and no cheaper exact contraction is known for a dense covariance.
   - T = 32 full Ω takes 14 s (diagonal) plus 307 s (496 pairs).
   - T = 256 is about 1.8·10³ s for all rows and about 2.6·10⁷ s for all pairs at n = 2. One pair needed about 17 GB.

## Targets

1. **Two-row moment brackets.**
   - Give a two-dimensional Chebyshev–Markov–Krein (or Stieltjes) bound for E[num/(Z̃_t Z̃_s)] (and E[num/(Z̃_t² Z̃_s²)] for the adjoint) from the joint moments of (Z̃_t, Z̃_s) on [1, ∞)². The numerators are sign-indefinite.
   - Compare it with reducing to the product V = Z̃_t·Z̃_s ≥ 1 and using one-dimensional brackets.
   - Give the bracket width as a function of the moment order and of the rows' shared-key structure. This is the binding term.
2. **Sub-clique exact contractions.**
   - The k-th multiset lognormal moment over T keys costs a complete-graph contraction on k + 2 indices. Is there an exact algorithm faster than T^{k+2} for structured covariances: Toeplitz, semiseparable (as causal mixing produces), or token-class block plus low rank?
   - Or prove that none exists for a generic PSD covariance, and give the best certified approximate contraction with its error bound.
   - Give concrete costs at T = 256, k ≤ 4, for both rows and pairs.
3. **A rigorous large-query replacement.**
   - Where w > 2 has mass, replace the Taylor bracket by something rigorous: for example, an expansion in 1/Z̃ about the floor, or the Stieltjes brackets at large |q| combined with an explicit tail bound on the χ / Wishart law.
   - Derive the |q| truncation and its charged tail instead of choosing 9√R_tt. Give the total certified error contributed by large |q|.
4. **Degree-4 constants.**
   - Give sharper two-floor remainder constants for the degree-4 monomials Ψ (pw = 2 per row), and a Radau analogue for the 4-index monomials.
   - The current brackets are 1.6e-3 to 4.2e-3 relative for Ψ_ts, against 1.1e-4 for Ψ_tt.
5. **Propagation from an exact first block.**
   - Block 0 is computed exactly. Give the certified propagation of its result into C¹ (through the RMS normalisation N_ε(S)_{ij} = S_{ij}/√((S_ii+ε)(S_jj+ε))), then into the next block's bracket, through depth.
   - Use local sensitivities measured at the computed trajectory, not worst-case global constants.
   - State the condition under which the certified error at depth L stays below a tolerance τ, and its cost.
6. **A cross-row bound from one-row quantities that does not grow with T.**
   - An independent check found that every cross-row pair needs a 3-D Wishart quadrature with mixed-moment states growing like binom(2T+5, 6). That is about 6.4 core-years at T = 32 and 1.4·10⁷ at T = 256.
   - A cheaper bound uses only same-row quantities by Cauchy–Schwarz, with an exact θ⁴ closure. It reaches 5.0e-4 relative at T = 8 and 7.9e-4 at T = 32, but rises to 1.1–1.2e-3 at T = 64–128, because the θ-series radius π/range shrinks as T grows.
   - Give a cross-row bound built from one-row quantities by expanding around the floor (in Z̃) rather than in θ, whose relative error does not grow with T, with explicit constants.
7. **The θ⁴ term in closed form.** Give Ω₄ = (1/4!)∂⁴_θΩ|₀ by Wick contraction, as Ω₂ was, with its cost, so the closure Ω₀ + θ²Ω₂ + θ⁴Ω₄ is exact to fourth order.
8. **A uniform remainder-derivative bound for a closure-centred tube.**
   - Centre the validated tube through depth on the closed-form closure map, whose Jacobian (measured 1.2–1.3) and Hessian (≈ 0.05) are exact and cheap. The exact head map then enters only through its defect from the closure.
   - Prove a bound on that defect and on its first derivative, uniform on a ball of radius r around the closure trajectory, so the tube is rigorous without certified derivatives of the exact map.
   - The tube needs a separate defect for the adjoint: state it.
   - On a depth-4 toy (T = 8) this tube, with estimated constants, bounded the final deviation by 1.73e-3 against an actual 8.8e-4, and certified a toy readout κ to a relative half-width of 2·10⁻³.
9. **The engine rule.** Given 1–8, state what can now be certified (forward Ω, the adjoint Ψ, κ intervals), for which T and depth, at what cost, and what still needs the unbiased multilevel Monte Carlo estimator.
