Common block for every prompt below (paste it at the top):

> **Setting.** p(t) = 3.4445t − 4.7750t³ + 2.0315t⁵ (exact decimals), q = p∘p∘p∘p∘p. For G ∈ ℝ^{m×n} with thin SVD
> U diag(s) Vᵀ and ε ≥ 0, Φ(G) = U diag(q(s_i/(‖G‖_F+ε))) Vᵀ. For G ~ N(0, Σ), J_Σ = d/dμ E Φ(μ+G)|₀; "positive" means
> sym J ≻ 0. Facts: q > 0 on (0,1], q(t) ≥ (17/25)t on [0,1], q′(0) = a⁵ ≈ 484.9 = max|q′| on [−1,1]; q′ first
> vanishes at t* ≈ 0.0041114; h(u) = √u·q(√u) has h′ < 0 on 11 t-intervals of (0,1] (the first [0.00621, 0.00801];
> also at t = 1/√2: h′(1/2) ≈ −0.15667). J = E DΦ(G) for ε > 0 or rank Σ ≥ 2. Give complete proofs; label every
> claim proved / heuristic / numerical with explicit constants; if a target is false, give a counterexample with
> rigorous enclosures and the strongest true replacement. Results will be formalised in Lean 4 + Mathlib.

**Q1 — two-sided Kronecker with bounded condition numbers.**
- Known (proved): for independent entries G_ij ~ N(0, V_ij), the diagonal susceptibility j_ij can be negative, even for
  separable V = a cᵀ. The separable counterexample has row and column variance ratios ~10⁶⁴·κ: a corner of variance κ,
  two arms of total variance 1 each, and a bulk of total 1/κ that dilutes the Frobenius norm, so that both arm singular
  values land where h′ < 0. Positivity is proved for one-sided V_ij = a_i (bound (17/25)/(η + √(1+2a_i/S)), η = ε/√S)
  and for iid entries. SEPARABLE_LINE
- Ask:
  1. Is there K > 1 such that V = a cᵀ with max a/min a ≤ K and max c/min c ≤ K gives j_ij > 0 for all m, n and ε ≥ 0?
     Find the largest such K, or an explicit K with a proof, plus a lower bound on √S·j_ij.
  2. Otherwise, give the sharp condition in terms of the two spectra (for example a "no dilution" condition bounding
     the share of S outside the top block), and the counterexample showing it is sharp.
  3. Give the same for Σ = A ⊗ C with A, C positive definite (this reduces to separable V by bi-orthogonal equivariance).

**Q2 — the rank threshold for Gaussian factors.**
- Law: Σ = FFᵀ, where F ∈ ℝ^{mn×k} has iid N(0,1) entries. Hence, for every unit w, Fw is an m×n matrix with iid N(0,1)
  entries, and J₀ = E[χ_k⁻¹]·E_{w∈S^{k−1}}[DΦ₀(Fw)]. (Proved: J₀ is the δ → 0 limit of J at FFᵀ + δI, and both signs
  occur on open sets of F for every k ≥ 2.)
- Numerics, 5–8 draws per cell, at 4×4, 8×8, 6×10, 16×16 and 4×32: k = 2 is indefinite in 34/34 draws (λ_min·rms −0.05
  to −11.6); k = 3 in 13/34; k = 4, 6, 8, 16 and 31 are positive in 154/154 (λ_min·rms ≥ +0.17, growing with k to
  ≈ 1.5–2.4 at k = 31).
- Ask:
  1. Prove that for k = 2, P(sym J₀ indefinite) → 1 as min(m,n) → ∞ with m/n fixed, or for all m, n ≥ 2 with an
     explicit probability bound.
  2. Prove that for k ≥ 4 (or the smallest k you can reach), P(sym J₀ ≻ 0) → 1, with an explicit margin.
  3. Explain k = 3, and give the limiting λ_min/‖F‖_F as min(m,n) → ∞ for each fixed k (a free-probability /
     Marchenko–Pastur computation over the ray family is a natural route).
  4. Say which deterministic property of F (beyond rank) the proof uses, so that it can be checked on a sampled F.

**Q3 — a one-sided certificate that is feasible at d = 10⁶.**
- Known (proved): with H(w) = e_{k,1}·sym DΦ₀(Fw) (bounded by B = 1024·e_{k,1}/σ_min(F)), matrix Bernstein plus a
  Schur complement and randomized Lanczos gives a valid lower bound on λ_min(E H). Implemented at m = n = 64, k = 31,
  with F Gaussian, the true λ_min·rms is +3.98. The certified error at N = 1000 is ρ·rms ≈ 260, so N ≈ 6·10⁷ is
  needed, and 625 Lanczos steps of N operator applications each. Even the true E‖H − cI‖² needs N ≈ 5·10⁶. The spread
  comes from single-sample eigenvalues up to a⁵·e_{k,1}/‖Fw‖ ≈ 500/rms on singular modes near 0, which are
  *positive*. The negative single-sample eigenvalues come from q′ < 0.
- Ask:
  1. Build a certificate for λ_min(E H) > 0 that uses only *lower* operator bounds. For example, the spectral
     truncation H ⪰ min(H, cI) drops the large positive tail; then concentrate with intrinsic-dimension or empirical
     Bernstein.
  2. Give explicit bias, variance and sample counts N(margin, m, n, k, η) and the Lanczos/Krylov cost, with the
     failure probability.
  3. Target: N ≲ 10³ and ≲ 10⁵ applications of the one-SVD operator at m = n = 1000, k = 31, for a margin of
     ≈ 1/rms. If that is impossible, prove a lower bound on N for any estimator based on i.i.d. ray samples.

**Q4 — the sign of the damped rank-two limit.**
- Law: Σ = ½P_S in ℝ^{2×2}, S = traceless symmetric matrices, ε = ε₀. The transverse eigenvalue is
  Λ(ε₀) = √2 ∫₀^∞ r e^{−r²/2}/(r + √2ε₀) · q′(r/(√2(r + √2ε₀))) dr; the longitudinal one is positive.
- Numerics: Λ changes sign at ε₀ ≈ 0.011, 0.209, 0.711, 2.357, 10.72, 48.29 and 66.71 (negative first, positive
  beyond 66.71 up to 1000). Proved: Λ(60) < 0; universal positivity holds for ε₀ ≥ 301 for any law.
- Ask:
  1. Prove the sign changes are tied to the sign windows of q′ under the map ε₀ ↦ t ≈ 1/(√2(1 + √2ε₀·c)); give the
     exact count and certified locations.
  2. Find the sharp ε* for 2×2 Gaussian laws: is it attained by this law at ≈ 66.71?
  3. Give the dimension-uniform ε* (known: 110 < ε* ≤ 301), or improve both bounds.
