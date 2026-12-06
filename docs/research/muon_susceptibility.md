# Muon susceptibility: gpt-6-pro proofs (2026-11-01, unverified)

This is an external answer to problem P2. Labels are the source's (all
"proved"). Notation: P is the polar factor, J(M) = d/dr|₀ E P(rM + Ξ) is the susceptibility, and χ(M) = ⟨J(M), M⟩ is
the alignment.

## Exact polar: negative alignment is impossible
- **Monotonicity.** P(X) ∈ ∂‖X‖_* (since ‖P‖_op ≤ 1 and ⟨P(X), X⟩ = ‖X‖_*), so ⟨P(A) − P(B), A − B⟩ ≥ 0 for all A, B.
  Hence χ(M) ≥ 0 whenever it exists, for **every** noise law. With sign-symmetric noise,
  E⟨P(Ξ + rM), M⟩ ≥ 0 for every r ≥ 0.
- **Every positive-definite Gaussian Σ.** T(H) = E P(X + H) is smooth, and
  J(M) = E[P(X)⟨Σ⁻¹vec X, vec M⟩]. J is the Hessian of E‖X + H‖_* at 0, so it is symmetric and PSD. Two-sided bounds:
  c_{m,n}·λ_-^{(D−1)/2}/√det Σ ≤ J ≤ c_{m,n}·λ_+^{(D−1)/2}/√det Σ.
  So **J ≻ 0 for every Σ ≻ 0, with no condition-number threshold**.
- **Isotropic.** J = c_{m,n} I with c_{m,n} = E‖Z‖_*/(mn), and 1/√(m+n+1) ≤ c_{m,n} ≤ 1/√n. Closed form
  c_{1,n} = √2 Γ((n+1)/2)/(n Γ(n/2)). As m/n → ρ, √n c_{m,n} → μ_ρ (a Marchenko–Pastur integral), with μ₁ = 8/(3π).
- **Kronecker Σ = C ⊗ R.** J is diagonal in the eigenbases, with
  1/√(2λ_+(m+n+1)) ≤ j_ij ≤ min(κ_c/√(λ_-n), κ_r/√(λ_-m)). So χ(M) = Θ(n^{-1/2})‖M‖_F² for bounded spectra. There is an
  exact formula (19) through the kernel 𝒦(H) = E[Hzzᵀ/(1 + zᵀHz)].
- **Remainder.** |g_M(r) − rχ(M)| ≤ (√6/6)‖M‖_* v^{3/2}|r|³, with v = vec(M)ᵀΣ⁻¹vec(M).
- **Pointwise differential.** ⟨DP(X)[M], M⟩ = Σ_{i<j}(A_ij − A_ji)²/(s_i + s_j) + Σ B_iα²/s_i ≥ 0. Caution: J = E DP
  can miss a rank-loss boundary term for square matrices (m = n = 1: P = sign).

## Product noise Ξ = ABᵀ (the router-gradient shape; A is m×k, B is n×k)
- **k < m:** the expected update has a positive jump at zero signal, lim_{r↓0} g_M(r) = E‖Q_L M Q_R‖_* > 0. There is
  no finite linear response.
- **k = m:** the susceptibility is infinite, g_M(r)/r → ∞.
- **k > m:** J = c_{m,n,k} I with 1/(4√(nk)) ≤ c ≤ u_{k−m+1}/√n. That is χ = Θ((nk)^{-1/2}) for k/m → κ > 1.
- **Momentum.** A sum of L independent products moves the threshold to Lk versus m; an infinite geometric EMA of fresh
  products is finite and positive. EMA of Gaussian innovations scales J by √((1+β)/(1−β)).

## Regularised and non-Gaussian noise
- **P_ε.** P_ε = (XXᵀ + ε²)^{-1/2}X gives ε²/(‖X‖²_op + ε²)^{3/2} ≤ ⟨DP_ε[M], M⟩/‖M‖_F² ≤ 1/ε. So χ_ε > 0 for
  **every** noise law.
- **Counterexamples.** Rademacher scalar noise gives χ = 0. A degenerate rank-2 Gaussian gives χ = 0.
- **Positive cases.** A density bounded below by a Gaussian gives J ⪰ αJ_{Σ₀} ≻ 0. Gaussian scale mixtures and
  Student-t (even without a finite mean) give positive J.

## Fixed Newton–Schulz, the shipped map
This is the quintic (3.4445, −4.775, 2.0315) with Frobenius normalisation, K steps.
- **Scaling differs.** For isotropic noise, c_K ~ α^K/√(mn) as m, n → ∞ at fixed K: **Θ(1/n), against exact polar's
  Θ(n^{-1/2})**. For product noise, c_K ~ α^K/√(mnk), uniformly in k (rank-deficient included).
- **Positive cases.** Isotropic Gaussian noise gives positivity at every size. One step on 2×2 is positive for all
  Kronecker covariances. Bounded-κ Kronecker noise is eventually positive under an explicit sufficient condition (61).
- **Negative alignment is possible.** One step at a non-Kronecker 2×2 Σ with eigenvalues (1, 1e-4, 1e-4, 1e-4) gives
  χ(E₂) < −1/10. Five steps give an explicit Gaussian construction with χ < 0. This matches the interval certificate in
  `experiments/muon_susceptibility.py` on `cl-sde` (#68), which is for the executed `orthogonalise`. The mechanism: the
  covariance concentrates near multiples of I, and the quintic decreases the output in directions that split equal
  singular values. The Frobenius normalisation can break monotonicity even for a globally monotone quintic. A
  denominator ε does not remove the counterexample.

## Engine consequences (to adjudicate)
- **The refusal is correct only for the shipped map.** The engine's refusal to derive a fixed-memory Muon SDE rule is
  right for Newton–Schulz, not for exact polar. Exact polar (or P_ε) has χ > 0 always, so it is derivable.
  Under isotropic noise the shipped NS map has χ = jI, j > 0 (Lean `MuonSusceptibility`, Stein as a hypothesis), and
  P440 gives a positive long-run covariance under every nondegenerate Gaussian Σ (findings 2026-12-06).
- **Batch and duration rules depend on the map.** A Muon SDE / batch rule must use the executed map's susceptibility
  scaling: NS gives Θ(1/n) and polar Θ(n^{-1/2}), and for ABᵀ the k vs m regime matters. The engine currently treats
  NS as polar for width rules. That is fine for deterministic μP width exponents, but not for noise-response rules.
- **#71's open Muon split.** For routed Muon, the "singular-value law of a product of Gaussians" question is answered by
  the k < m / k = m / k > m classification above.
