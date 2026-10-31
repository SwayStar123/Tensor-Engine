# Adam's batch / duration rule from Gaussian innovations (task 47; end-goal statement)

Status: statement (2026-10-31). Each part says what is proved where; until then it is a target, not a result.

## Setting

One coordinate of the executed Adam step (`Elementwise.execute`, damped, power 1) at steps t = 1..K:

  m̂_t = Σ_{k≤t} a_{t,k} g_k,  v̂_t = Σ_{k≤t} c_{t,k} g_k²,  u_t = m̂_t ψ_ε(v̂_t),  ψ_ε(x) = 1/(√x + ε),

with a_{t,k} = (1−β1)β1^{t−k}/(1−β1^t), c_{t,k} likewise with β2 (bias-corrected EMA weights; each row is
nonnegative with unit sum). Parts A–D hold for every nonnegative unit-sum weight array, so for any β schedule.

- **(G) Gaussian innovations, frozen parameter:** g_k = f + s ξ_k, ξ_k iid N(0, 1), s > 0, f fixed; r = f/s.
- **Co-scaled damping:** ε = e s with e > 0 (the engine's ε ∝ b = B^-1/2).
- ρ_t² = Σ_k c_{t,k}² (the denominator's effective-sample reciprocal; ≈ (1−β2)/2 after burn-in, ≈ 1/t before).
- M_K = Σ_{t≤K} m̂_t / s, S_K = Σ_{t≤K} u_t, W_k = Σ_t a_{t,k}, so Var M_K = Σ_k W_k² exactly.

## Theorem

**A (exact, every t, K).** (1) The law of (u_1..u_K) depends only on (r, e, a, c) (scale invariance). (2) Centring:
E u_t(−r) = −E u_t(r), so the stationary offset is exactly 0 at every batch size (no B ≫ √D condition, unlike
skewed token laws). (3) At r = 0: Cov(u_s, u_t) = Σ_k a_{s,k} a_{t,k} E[ξ_k² ψ_e(V_s) ψ_e(V_t)] ≥ 0, where
V_t = Σ_k c_{t,k} ξ_k² (cross terms vanish by per-coordinate sign symmetry).

**B (susceptibility).** R_t(r) = E u_t is differentiable at 0 with
J_t = R_t'(0) = Σ_k a_{t,k} E[ξ_k² ψ_e(V_t)], and
- bounds: ψ_e(1 + 2 max_k c_{t,k}) ≤ J_t ≤ 1/e (Jensen under the tilted law ξ_k² dP; ψ_e convex, decreasing);
- denominator concentration: |J_t − 1/(1+e)| ≤ C_B ρ_t / e;
- linear response: |R_t(r) − J_t r| ≤ L_t r², L_t finite and bounded uniformly in t (explicit).

**C (denominator concentration, uniform in time).** With Ṽ_t = v̂_t / (s²(1 + r²)):
E(Ṽ_t − 1)² ≤ 2ρ_t², E(Ṽ_t − 1)⁴ ≤ C_4 ρ_t⁴, hence P(max_{t∈W} |Ṽ_t − 1| ≥ λ) ≤ C_4 Σ_{t∈W} ρ_t⁴ / λ⁴.
After burn-in ρ_t² ≤ (1−β2): concentration holds uniformly on a window of N steps when N(1−β2)² → 0.
**β regime:** on the response / covariance window N ≍ 1/(1−β1) this is (1−β2)² = o(1−β1); on the horizon K = D/B it
is K(1−β2)² → 0. Both hold for hybrid (β1 fixed, 1−β2 ∝ B/D) and slow (1−β1, 1−β2 ∝ B/D) memory; fixed β2 never
concentrates (and the fixed-memory rule does not need it: parts A, B bounds and D's two-sided bound suffice).

**D (integrated covariance at r = 0).** Two-sided: Var M_K / (√6 + e)² ≤ Var S_K ≤ Var M_K / e², and with
concentration |Var S_K − Var M_K / (1+e)²| ≤ C_D (Σ_k W_k Σ_t a_{t,k} ρ_t) / e (≤ C_D (max_t ρ_t) Var M_K / e).
Var M_K = K − O(1/(1−β1)) for fixed β1; the integrated-OU value for 1−β1 ∝ 1/K.

**E (scaling; identification with `sde.schedule`).** Put s = σ B^-1/2, f = φ D^-1/2 (weak force), K = D/B steps,
increment Δ = −η S_K. By B, E Δ = −η K J̄ r + O(η K r²) with J̄ = Θ(1); by D, Var Δ = Θ(η² K). Both are Θ(1) iff
η ∝ √(B/D), in each memory class (fixed: β fixed; hybrid: β1 fixed, 1−β2 → 0; slow: (1−β1)K = Θ(1)). With ε = e s:
ε ∝ B^-1/2, D^0. Decay: decoupled per-step η λ ∝ B/D (retention over K steps), lr-coupled λ ∝ √(B/D). These are
`sde.schedule(Elementwise(memory_class=...), TrainingScale.weak_force())`'s exponents for all three classes.

**Not covered (stays stated):** a moving parameter (state-dependent f, s; the second moment's moving target, which
is what fixes 1−β2 ∝ B/D rather than any 1−β2 → 0), the SDE limit itself (tightness, well-posedness), non-Gaussian
innovations (skew: the offset condition), the r-dependence of Var S_K beyond r = 0 (fixed-β continuity).

## Muon (executed polynomial)

Φ = `Ops.orthogonalise` (Frobenius normalisation + ε, five shipped quintic steps), Y = F + G, G a centred Gaussian
matrix with covariance Σ, ε co-scaled. (M1) Φ is odd and scale covariant, so E Φ(G) = 0 for every Σ. (M2) the
susceptibility operator J_Σ = D_F E Φ(F + G)|_{F=0}: positive definite under a spectral condition on Σ (to be
found), or a degenerating-spectrum family with λ_min(J_Σ) ≤ 0 (counterexample).
