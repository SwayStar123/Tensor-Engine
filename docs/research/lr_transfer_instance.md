# A provable learning-rate transfer instance: gpt-6-pro proof (2026-11-02, unverified)

This is the external answer to `results/pro_prompts/P4_lr_transfer_instance.md` (full text `results/pro_answers/p4.txt`). It is
the formalisation target for an instance of `tanh_argmin_transfer` (moonshot 53). Labels are the source's. Setting: the
executed μP tanh MLP of `MlpDefs` (input (1, 0), squared loss, lr η·n on every weight), one step, T = t = 1.

## 1. Exact one-step limit (proved)
With φ = tanh, d = sech², q = E φ(U)², β = E d(√q Z)², B ~ N(0, β), u_s = U + s d(U)B, X_s = φ(u_s):
C(s) = E[φ(U)X_s], Q(s) = E X_s², D(s) = E[d(U)d(u_s)], J(s) = s(C(s) + D(s)); (H, G_s) centred Gaussian with covariance
((q, C), (C, Q)), V ~ N(0, 1) independent, H_s⁺ = G_s + J(s)V d(H). Then f₁^∞(η; y) = F(ηy) with
F(s) = E[(V + sφ(H)) φ(H_s⁺)]. The term sC(s) is the explicit A update; sD(s) is the transpose (reuse) correction, and
dropping it gives the wrong law. Proof: two exact Gaussian conditionings of A (on Ah = z, then on b = Aᵀp). Stein form:
F(s) = J(s) E[d(H)d(H_s⁺)] + s E[φ(H)φ(H_s⁺)]; a 2-D outer integral form; F is odd.

## 2. Instances (proved)
- **y = 1 on [3.69, 3.71]:** unique zero-loss minimiser, by an exact-integer interval certificate (quadrature and
  Gaussian-tail bounds). Numerically η* ≈ 3.7003, not the earlier 3.76. Superseded in Lean by the wide window [1/4, 5]
  (p4b's 1-D route: monotonicity criterion, erf-mixture smoothing, dyadic certificate; `tanh_one_step_lr_transfer_order_one`).
- **y = 1/512 on [1/2, 2] (the cheap one, no quadrature):** F(s) = sA_s with A_0 = K = χ + β(q + α₀), 2/3 ≤ K ≤ 1;
  a Gaussian coupling gives |A_s − A_t| ≤ 20|s − t| for |s|, |t| ≤ 1/8; hence F(t) − F(s) > ½(t − s) on [0, 1/256],
  f₁^∞(½)/y ≤ 69/128 < 1 < 113/96 ≤ f₁^∞(2)/y, a unique root η* ∈ (½, 2), and |f₁^∞ − y| ≥ (y/2)|η − η*|. All three
  layers move Θ(1) (limits of the update norms are positive).

## 3. Two steps, argmin sets, rates
- **t = 2, y = ±1 (pro answer, not formalised):** at least two distinct zero-loss minimisers on [0, 3.71]; uniqueness
  genuinely fails.
- **Argmin-set transfer (proved):** with uniform convergence of the loss on a compact I, every executed minimiser
  converges in probability to the limiting argmin set.
- **Rates (proved reduction):** |F − y| ≥ c|η − η*| gives |η̂_n − η*| ≤ 2e_n/c with e_n the uniform output error, so a
  separate e_n = O_P(n^{-1/2}) would give the optimizer rate; that fluctuation estimate is not proved. In Lean at y = 1
  (`tanh_one_step_order_one_argmin_rate`): O_P(n^{-1/3}) without a uniform e_n, from pointwise n^{-1/2} tails on an
  η-net plus the η-Lipschitz bound on `initialGood`.

> **P5d/P5e (gpt-6-pro, unverified; certificates not reproduced).** At y = 1, T = 2: 7829/10⁴ < K < 7832/10⁴; f₂^∞ has a zero ρ ∈ (7/5, 7/4) (f₂(7/5) ≤ 0.9976, f₂(7/4) ≥ 1.0022) with ρ − 1/K > 3/25, distinct from the one-step root η₁*; f₂^∞ < 49/50 on J = [1250/979, 10000/7829] ∋ 1/K, so L₂ > 1/5000 there and no two-step loss minimiser on [1/4, 5] lies within 1/15000 of the frozen-kernel optimum 1/K; ρ and η₁* stay zero-loss optima at every T ≥ 2. The two-step law is identified query by query by exact Gaussian conditioning (five hidden-matrix queries, explicit hat covariances and transpose corrections); the checks use 439 one-dimensional and 2100 two-dimensional midpoint cells with second-order jets (about 4.5·10⁶ interval operations) plus a 1536-cell Simpson certificate for K. Not claimed: S₂ = {ρ, η₁*}, global separation, nonresonance at ρ.

  **Status (2026-11-03).** Verified in Lean: the identification of the two-step law (`limitingOutput_two_step`,
  pivots F ≠ 1, ω > 0), the reductions (34), (35), and every consequence from the numeric bounds
  (`tanh_two_step_order_one_displacement_of_bounds`), and the bounds themselves: the certificate is re-derived
  (`tools/order_one_cert/two_step.py`, fresh adaptive partitions; K ∈ [0.783026, 0.783065]) and checked in Lean
  (`two_step_bounds`, fourth-order quadrature), so `tanh_two_step_order_one_displacement` is unconditional; p5e's 300–400 2-D cells
  per integral are not reproducible with second-order bounds. **Correction to the gpt-6-pro answer:** p5e's claim v₀, ω > 1/8 on [1, 2] (after (30)) is false for ω near s = 1
  (ω(1) ≈ 0.115, ω < 1/8 for s ≲ 1.09; v₀ ≥ 0.138 holds); only ω > 0 at 7/5, 7/4 and on J is used.
