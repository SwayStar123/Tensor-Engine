You are a research mathematician. Work only in this reply: no files, no tools needed. Give complete derivations and proofs; label each claim **proved**, **heuristic** or **numerical**; give explicit constants and an algorithm with its cost.

# A certified bracket for E[N/(Z_t² Z_s²)] from low-order mixed moments

## Setting (all of it is given; nothing here is a conjecture)

Fix a head dimension d = 8 and a score scale θ = 1. Positions 1..T; row t attends causally to u ≤ t. Let a_t be the uniform distribution on row t's prefix (a_tu = 1/t for u ≤ t, else 0).

Condition on two query vectors q_t, q_s ∈ ℝ^d (t ≠ s, both rows of the same sequence). Keys are an independent centred Gaussian family with per-coordinate covariance K (a PSD T×T matrix). Define

- K^{ts}_{uv} = (e_u − a_t)ᵀ K (e_v − a_s);
- centred scores X_tu = (θ/d) q_tᵀ(k_u − k̄_t), jointly Gaussian with Cov(X_tu, X_sv) = Γ_{tu,sv} = (θ² q_tᵀq_s / d²) K^{ts}_{uv};
- x_tu = a_tu e^{X_tu}, Z_t = Σ_u x_tu, p_tu = x_tu / Z_t.

Because Σ_u a_tu X_tu = 0, Jensen gives **Z_t ≥ 1 pointwise**. For every nonnegative integer multiplicity vector n, E[e^{nᵀX} | q] = e^{nᵀΓn/2}, so every conditional polynomial moment is an exact finite sum.

**The target** is the adjoint cross-row entry

  I = E[ N / (Z_t² Z_s²) | q_t, q_s ],  N = x_tu x_tv x_sw x_sx  (summed against fixed matrices over u, v ≤ t and w, x ≤ s; N ≥ 0 termwise),

i.e. E[p_tu p_tv p_sw p_sx] contracted. Equivalently I = ∫ z^{-2} w^{-2} dμ(z, w) for the positive measure μ(dz, dw) = E[N; Z_t ∈ dz, Z_s ∈ dw] on [1, ∞)².

**Cost model.** A mixed moment m_ab = E[N Z_t^a Z_s^b] is a contraction over a complete graph on **4 + a + b vertices** (each factor of Z adds one summation index). The affordable budget at T = 256 is **≤ 8 vertices, i.e. a + b ≤ 4**. Pure moments E[Z_t^a Z_s^b] without N (a + b vertices), same-row moments E[x_tu x_tv Z_t^k] (2 + k vertices) and any other contraction are also allowed, counted the same way.

## What is known

- **Single rows** are solved: Gauss / Gauss–Radau (node at 1) brackets on the 1-D measure E[num; Z_t ∈ dz] reach 1e-5 relative at moment order 4–5.
- **Two-floor Taylor bracket.** With e_t = 1 − Z_t² P_t for polynomial P_t (even truncation so e ≥ 0): N/(Z_t²Z_s²) − N P_t P_s = N(e_t + e_s − e_t e_s)/(Z_t²Z_s²). It gives 1.6e-3 to 4.2e-3 relative on these entries: too wide.
- **Moment-matrix bracket.** For D = z²w² and a basis φ of total degree h: bᵀA†b ≤ I ≤ m₀₀ − cᵀB†c with b = ∫φ dμ, A = ∫Dφφᵀ dμ, c = ∫(D−1)φ dμ, B = ∫D(D−1)φφᵀ dμ. Its upper side needs degree 2h + 8, beyond budget even at h = 0.
- **Product reduction.** V = Z_t Z_s ≥ 1, I = ∫ v^{-2} dμ̂(v), with μ̂'s j-th moment = m_jj. Gauss / left-Radau with rational nodes gives rigorous envelopes. Relative width per query node at (t, s) = (7, 6): **1.9e-5 at |q|² = 8 and 1.8e-3 at |q|² = 26**, but only at degree 8 (m_44, **12 vertices**). Within budget it has only m_00, m_11, m_22, which is far too wide.
- **Joint SOS certificate.** Any polynomials L, U with 1 − z²w²L ≥ 0 and z²w²U − 1 ≥ 0 on [1, ∞)² give Σ L_ab m_ab ≤ I ≤ Σ U_ab m_ab. Positivity via σ₀₀ + (z−1)σ₁₀ + (w−1)σ₀₁ + (z−1)(w−1)σ₁₁, with σ sums of squares. A referee suggested this in residual variables (z − 1, w − 1, or u = 1 − z/m_z) might beat product Radau within budget; that is unverified.

## Targets

1. **The bracket.** Give a rigorous bracket for I using only contractions with ≤ 8 vertices, whose relative width is ≈ 1e-3 or better at the regime above (|q|² from 8 to 26, short prefixes t, s ≈ 6–8, θ = 1, d = 8). It may combine mixed moments m_ab (a + b ≤ 4), pure Z moments, same-row brackets already certified to 1e-5, Z ≥ 1, the lognormal structure of the x's, positivity of each x, Cauchy–Schwarz / Hölder across rows, and conditional structure (e.g. conditioning on a shared key). Make it a checkable dual certificate (explicit polynomials or explicit inequalities), valid in outward-rounded rational arithmetic.
2. **Width theorem.** Give the certified width as an explicit function of computable moments, and say which features of (K, q) make it small or large (e.g. Cov(Z_t, Z_s), the variance of each Z, shared keys).
3. **Impossibility, if it applies.** If no bracket from moments of total degree ≤ 4 can reach 1e-3 in this regime, prove it: give two positive measures on [1, ∞)² (or two lognormal-structured laws) that agree on all allowed moments and whose I differ by more than 1e-3 relative. Then give the cheapest extra information (which contraction, how many vertices) that closes the gap, and the resulting bracket.
4. **Cost.** For T = 256, give the cost of the construction per pair (t, s) and per query node, and the total over the ~3·10⁴ pairs.

Be ambitious and go beyond these targets where the mathematics leads. For any target that is false, give the counterexample and the strongest true replacement.
