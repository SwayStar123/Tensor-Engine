# Adam's batch / duration rule from Gaussian innovations (task 47)

Paper proofs, 2026-10-31; Lean status per part below and in `docs/formalization.md` (AdamSde, PostFilter). Numerics (float64, the shipped
`Elementwise().execute`, 2·10⁵ paths) agree with every exact formula within 2 SE; they validate, they are not inputs.

## Theorem (one coordinate of the shipped Adam step, frozen parameter)

Setting and notation in §1: steps t = 1..K, u_t = m̂_t/(√v̂_t + ε), weights a, c ≥ 0 with unit row sums (any β
schedule; bias-corrected EMA as shipped), g_k = f + sξ_k with ξ_k iid N(0,1) (G), r = f/s, ε = es (e > 0),
ρ_t² = Σ_k c_{t,k}², W_k = Σ_t a_{t,k}, M_K = Σ_k W_kξ_k, S_K = Σ_t u_t.

- **A (exact).** The law of (u_t) depends only on (r, e, a, c); E u_t is odd in r, so the stationary offset is exactly
  0 at every batch size; at r = 0, Cov(u_s, u_t) = Σ_k a_{s,k}a_{t,k} E[ξ_k²ψ(V_s)ψ(V_t)] ≥ 0. (2) and (3) need only
  iid sign-symmetric innovations. *Lean:* `adam_sde_scale_invariance`, `_centring`, `_cross_covariance`.
- **B (susceptibility).** R_t(r) = E u_t is C^∞ with J_t = R_t'(0) = Σ_k a_{t,k}E[ξ_k²ψ(V_t)];
  Σ_k a_{t,k}ψ(1 + 2c_{t,k}) ≤ J_t ≤ 1/e (so J_t ≥ 1/(√3 + e)); |J_t − 1/(1+e)| ≤ √6ρ_t/(e(1+e)) (and e-free and
  O(ρ_t²) forms); |R_t(r) − J_t r| ≤ L r² with L uniform in t ≥ 3 for all β1, β2 ∈ (0,1) (β1² < β2 is not needed).
  *Lean:* `adam_sde_susceptibility` (differentiable, R'(0) = J), `_susceptibility_bounds` (the Jensen lower bound, the
  1/e upper bound, the e-dependent |J − φ1| bound, and the e-free upper bound √(2/π)Σ_k a_k/√c_k), `_linear_response`
  (|R − Jr| ≤ (1 + 2Λ)r²/e², Λ = (Σa²/c)^{1/2}), `_ema_lambda` (Λ_t bounded in t iff β1² < β2).
  *Paper-only:* C^∞, the e-free O(ρ) / O(ρ²) forms, and Lemma N with the β-free L_t.
- **C (denominator concentration).** With Ṽ_t = v̂_t/(s²(1+r²)): E(Ṽ_t − 1)² = 2ρ_t²(1+2r²)/(1+r²)²,
  E(Ṽ_t − 1)⁴ ≤ 48Σc⁴ + 12ρ_t⁴ ≤ 60ρ_t⁴, sub-exponential tails, and for the EMA
  ρ_t² = ((1−β2)/(1+β2))((1+β2^t)/(1−β2^t)). **β regime (sharp up to constants):** concentration uniform on a window
  of N steps holds iff (1−β2)·log N → 0; on the response window N ≍ 1/(1−β1) that is (1−β2)·log(1/(1−β1)) → 0
  (fails e.g. at 1−β1 = exp(−1/(1−β2)²)); on a horizon it also needs a burn-in t ≥ t0 → ∞ (ρ_1 = 1). Hybrid and
  slow clocks satisfy it; a fixed β2 never concentrates, and the fixed class does not need it.
  *Lean:* `adam_sde_denominator_second_moment`, `_fourth_moment`, `_window` (the union bound, sufficient only),
  `_ema_rho`. *Paper-only:* sub-exponential tails, the sharp (1−β2)·log N regime and its converse.
- **D (integrated covariance).** Var M_K/(√3+e)² ≤ Var S_K(0) ≤ Var M_K/e²;
  |Var S_K(0) − Var M_K/(1+e)²| ≤ (2√6/(e²(1+e)))Σ_k W_kΣ_t a_{t,k}ρ_t; K ≤ Var M_K ≤ (2.7822√K + 1.2826)² in every
  class (bias-corrected EMA: K + (π²/6 + o(1))/(1−β1) for fixed β1 → 1; v(κ)K, not the integrated-OU value, for
  1−β1 = κ/K); Var S_K(r) = Θ(K) for |r| ≤ r*, explicit r*.
  *Lean:* `adam_sde_integrated_covariance` (the two-sided bounds, the e-dependent identification, the e-free upper
  bound), `_var_m_lower` (Var M_K ≥ K). *Paper-only:* the Var M_K upper bound and asymptotics (D3), Var S_K(r) = Θ(K)
  for r ≠ 0 (D4).
- **E (scaling).** With s ∝ B^-½, f ∝ D^-½ (weak force), K = D/B: drift and diffusion of the frozen-parameter
  increment are both Θ(1) iff η ∝ √(B/D), in all three memory classes; ε ∝ B^-½ D^0 (the law depends strictly on e);
  decoupled per-step decay ∝ B/D, lr-coupled ∝ √(B/D). These are `sde.schedule`'s exponents for FIXED, HYBRID and SLOW
  memory: no rule changes. *Paper-only* (rests on D3, D4); `adam_sde_executed_tie` ties the frozen-parameter model to
  `Ops.adamUpdate`.

**Stays stated.** (H1) frozen parameter (the moving second-moment target is what fixes 1−β2 ∝ B/D among all
1−β2 → 0); (H2) Gaussian innovations for B's constants; (H3) the SDE limit itself (only the first two moments of the
increment are controlled); (H4) the exact Var S_K(r)/K at r ≠ 0; (H5) the β clocks come from the memory class.

## 1. Setting, notation, standard facts

One coordinate, steps t = 1..K. g_k = f + s ξ_k with ξ_k iid N(0,1), s > 0, r = f/s, ε = e s (e > 0).
Weights: a_{t,k}, c_{t,k} ≥ 0 for k ≤ t, Σ_k a_{t,k} = Σ_k c_{t,k} = 1 (zero for k > t). Bias-corrected EMA:
a_{t,k} = (1−β1)β1^{t−k}/(1−β1^t), and c likewise with β2. Write x_k = r + ξ_k,

  m_t = Σ_k a_{t,k} x_k,   V_t = Σ_k c_{t,k} x_k²,   C_t = Σ_k c_{t,k} x_k,   ψ(x) = ψ_e(x) = 1/(√x + e),
  u_t = m_t ψ(V_t),   ρ_t² = Σ_k c_{t,k}²,   φ1 = ψ(1) = 1/(1+e),   W_k = Σ_t a_{t,k},   W^c_k = Σ_t c_{t,k},
  M_K = Σ_k W_k ξ_k = Σ_t (m_t − r),   S_K = Σ_t u_t,   c_max,t = max_k c_{t,k}.

V_t, m_t, C_t depend on r; when r is not shown it is the current r. "General" below means: for every nonnegative
unit-row-sum weight array. "EMA" means the bias-corrected EMA weights.

**Gaussian moments used (named).** For ξ ~ N(0,1): E ξ² = 1, E ξ⁴ = 3, E ξ⁶ = 15, E ξ⁸ = 105, odd moments 0,
E|ξ| = √(2/π). With ζ = ξ² − 1: E ζ = 0, E ζ² = 2, E ζ⁴ = 60 (= 105 − 4·15 + 6·3 − 4 + 1), E[ξ² ζ] = 2,
E[ξ² ζ²] = 10 (= 15 − 6 + 1), E[ξ⁴ ζ²] = 78 (= 105 − 30 + 3). For w = (r + ξ)² − (1 + r²) = ζ + 2rξ (the centred
noncentral χ²₁, noncentrality r²): E w² = κ2 = 2(1 + 2r²), E w⁴ = 60 + 240r² + 48r⁴, κ4 = E w⁴ − 3κ2² = 48(1 + 4r²)
(expand: E ζ⁴ = 60, E ζ²(2rξ)² = 4r²·10, E (2rξ)⁴ = 48r⁴, odd terms vanish; agrees with κ_n = 2^{n−1}(n−1)!(1 + n r²)).
χ² Laplace transform: E e^{−λ c ξ²} = (1 + 2λc)^{−1/2}, E[ξ² e^{−λ c ξ²}] = (1 + 2λc)^{−3/2} (λ c > −1/2).

**Standard tools (named).**
- (Stein) E[ξ_k G(ξ)] = E[∂_k G(ξ)] for G absolutely continuous in ξ_k on almost every line, with E|∂_k G| < ∞.
- (Sign flip) The law of ξ is invariant under ξ_k ↦ −ξ_k for any single k, and under ξ ↦ −ξ.
- (Anderson, 1-D) P(|τ + ξ| ≤ a) ≤ P(|ξ| ≤ a) for all τ, a; so (τ + ξ)² ≥_st ξ², and since V is an
  increasing function of the independent squares, V(τ) ≥_st V(0): E h(V(τ)) ≤ E h(V(0)) for nonincreasing h ≥ 0.
- (Gaussian Poincaré) Var G(ξ) ≤ Σ_k E (∂_k G)² for locally Lipschitz G with square-integrable gradient.
- (Jensen, tilted) dQ_k = ξ_k² dP is a probability measure; for convex h, E[ξ_k² h(X)] ≥ h(E[ξ_k² X]).

**Properties of ψ (P1–P5).** With y = √x:
- (P1) 0 < ψ ≤ 1/e; ψ is decreasing; ψ'(x) = −1/(2y(y+e)²); ψ''(x) = (3y + e)/(4y³(y+e)³) > 0, so ψ is convex
  (equivalently: t ↦ 1/(t+e) is convex and decreasing, and √ is concave). ψ'' is decreasing in x
  (d log ψ''/dy = 3/(3y+e) − 3/y − 3/(y+e) < 0).
- (P2) ψ(x) − φ1 = (1 − x)/((√x+e)(1+√x)(1+e)), hence |ψ(x) − φ1| ≤ |x−1|/(e(1+e)) and ≤ |x−1|/((1+e)√x).
- (P3) |ψ(x) − ψ(x')| ≤ |√x − √x'|/e² ≤ √|x − x'|/e².
- (P4) g(x) := ψ(x) − φ1 − ψ'(1)(x−1) satisfies 0 ≤ g(x) ≤ K2(e)(x−1)² with
  K2(e) = max{(3/2 + e)/(1/2 + e)³, (16/9)(1/(e(1+e)) − 1/(2(1+e)²))}.
  Proof: g ≥ 0 by convexity. For x ≥ 1/4, Taylor with integral remainder and P1 (ψ'' decreasing) give
  g(x) ≤ ½ψ''(1/4)(x−1)² = (3/2+e)/(1/2+e)³·(x−1)². For x < 1/4, g' = ψ'(x) − ψ'(1) ≤ 0 on [0,1], so
  g(x) ≤ g(0) = 1/(e(1+e)) − 1/(2(1+e)²) and (x−1)² ≥ 9/16. (Numerically, sup g(x)/(x−1)² is g(0).)
- (P5) |C_t| ≤ √V_t (Cauchy–Schwarz with Σc = 1), so |C ψ'(V)| ≤ 1/(2(√V+e)²) ≤ 1/(2e²).

## 2. Part A (exact)

**A(1).** u_t = Σ a(f + sξ)/(√(Σ c (f+sξ)²) + es) = Σ a(r + ξ)/(√(Σ c(r+ξ)²) + e) pointwise (divide numerator and
denominator by s > 0). So (u_1..u_K) is a fixed function of (ξ_1..ξ_K) and (r, e, a, c). □
Numerics: the shipped step at s = 1 and s = 3.7 on the same ξ differs by ≤ 8.3·10⁻¹⁶ (all configurations).

**A(2).** u_t(−r; −ξ) = −u_t(r; ξ) pointwise (m flips sign, V is unchanged), and −ξ =d ξ, so
(u_1..u_K)(−r) =d −(u_1..u_K)(r). With |u_t| ≤ |m_t|/e integrable, E u_t(−r) = −E u_t(r) and E u_t(0) = 0 for every
t, at every batch size. Only the symmetry ξ =d −ξ and independence across k are used (not Gaussianity). □
Numerics: max |u(r, ξ) + u(−r, −ξ)| = 0 exactly in float64 on the shipped path; E u_t(0) = 0 within 2 SE everywhere.

**A(3).** At r = 0, Cov(u_s,u_t) = E[u_s u_t] = Σ_{k,l} a_{s,k} a_{t,l} E[ξ_k ξ_l ψ(V_s)ψ(V_t)] (finite: |·| ≤ |ξ_kξ_l|/e²).
For k ≠ l flip ξ_k alone: V_s, V_t are unchanged and ξ_kξ_l changes sign, so the term is 0. Hence
Cov(u_s,u_t) = Σ_k a_{s,k}a_{t,k} E[ξ_k² ψ(V_s)ψ(V_t)] ≥ 0. Again only per-coordinate sign symmetry is used. □
Numerics: empirical covariances match the formula within 2 SE at 30 (s,t) pairs (table in §7).

## 3. Part B (susceptibility)

### B1. Smoothness and the formula
Let F(y) = (Σ_k a_k y_k) ψ(Σ_k c_k y_k²) on ℝ^t (row t). |F(y)| ≤ ‖y‖₁/e. R_t(r) = ∫ F(y) γ_t(y − r𝟙) dy (γ_t the
standard density). For |r| ≤ r0, |∂_r γ_t(y − r𝟙)| = |Σ_l(y_l − r)| γ_t(y − r𝟙) ≤ (‖y‖₁ + t r0)(2π)^{−t/2}
exp(−‖y‖²/2 + r0‖y‖₁), and ‖y‖₁(‖y‖₁ + t r0)·that is integrable. By dominated differentiation (repeatedly), R_t ∈ C^∞(ℝ)
and R_t'(r) = E[F(ξ + r𝟙) Σ_l ξ_l]. At r = 0, sign flips kill k ≠ l:

  J_t = R_t'(0) = Σ_k a_{t,k} E[ξ_k² ψ(V_t)]  (V_t at r = 0).   □

No differentiability of √ at 0 is needed (the derivative falls on the Gaussian density). At t = 1:
R_1(r) = E[(r+ξ)/(|r+ξ| + e)], J_1 = E[ξ²/(|ξ| + e)]. By A(2) R_t is odd, so R_t''(0) = 0.

*Integrand-derivative form (consistency).* For a.e. ξ, V(r) > 0 for all r (V(r) = 0 forces ξ_1 = … = ξ_t = −r,
a null event for t ≥ 2; for t = 1, u = x/(|x|+e) is C¹ with u' = e/(|x|+e)²). Then
u' = ψ(V) + 2mCψ'(V), |u'| ≤ 1/(√V+e) + |m|/(√V+e)² ≤ 1/e + |m|/e² (P5), an integrable bound locally uniform in r,
so R'(r) = E u'(r). Stein on G = ξ_k ψ(V) (|∂_kG| ≤ 1/e + |ξ_k|/(2√c_k e²) when c_k > 0) gives
E[ξ_k²ψ(V)] = Eψ(V) + 2c_k E[ξ_k²ψ'(V)], and Σ_k a_k of this is E u'(0) (sign flips again). Both forms agree.

### B2. Two-sided bounds
Under Q_k (dQ_k = ξ_k² dP), E_{Q_k} V_t = Σ_{l≠k} c_l E[ξ_k²]E[ξ_l²] + c_k E ξ⁴ = 1 + 2c_{t,k}. Jensen (P1):

  Σ_k a_{t,k} ψ(1 + 2c_{t,k}) ≤ J_t ≤ 1/e,   so J_t ≥ ψ(1 + 2 c_max,t) ≥ ψ(3) = 1/(√3 + e).

e-free upper bound (t ≥ 3, EMA): J_t ≤ Σ_k a_k E[ξ_k² V^{−1/2}] ≤ √3 √(E V^{−1}) ≤ √(3K_V) (Lemma N). □

### B3. Denominator concentration
(i) e-dependent, general weights. By P2 and Cauchy–Schwarz with E ξ⁴ = 3 and C1 (E(V−1)² = 2ρ² at r = 0):

  |J_t − φ1| ≤ Σ_k a_k E[ξ_k²|V−1|]/(e(1+e)) ≤ √6 ρ_t/(e(1+e)),   C_B = √6/(1+e).

(ii) e-free, EMA, t ≥ 3. By P2, |ψ(x) − φ1| ≤ |x−1|/((1+e)√x), and
E[ξ_k⁴(V−1)²] = Σ_{l≠k}c_l²·3·2 + c_k²·78 = 6ρ² + 72c_k² (cross terms vanish: a lone centred ζ_l). Hence

  |J_t − φ1| ≤ (√K_V/(1+e)) Σ_k a_k √(6ρ_t² + 72c_{t,k}²) ≤ √K_V ρ_t √(6 + 288ρ_t²)/(1+e)

(c_max ≤ 2ρ², C4). This is the useful form when e ≪ 1 (shipped ε = 1e-8 makes e tiny).

(iii) The true order is ρ_t² (general weights). E[ξ_k²(V−1)] = 2c_k and E[ξ_k²(V−1)²] = 2ρ² + 8c_k²
(cross terms vanish; E ξ²ζ² = 10). Writing ψ(V) = φ1 + ψ'(1)(V−1) + g(V) with P4:

  −Σ_k a_k c_k/(1+e)² ≤ J_t − φ1 ≤ −Σ_k a_k c_k/(1+e)² + K2(e)(2ρ_t² + 8Σ_k a_k c_k²).

For EMA (Σ a c ≤ c_max ≤ 2ρ²): |J_t − φ1| ≤ ρ_t² [2/(1+e)² + K2(e)(2 + 32ρ_t²)]. □

### B4. Linear response, L_t uniform in t
For |τ| ≤ 1 and a.e. ξ, u is C^∞ in τ (B1); with C' = 1, m' = 1, V' = 2C:
u'' = 4Cψ'(V) + 2mψ'(V) + 4mC²ψ''(V). By P1, P5 (C² ≤ V, 3y + e ≤ 3(y+e)):

  |u''| ≤ 2/(√V+e)² + 4|m|/(√V(√V+e)²) ≤ (2 + 4|m|/√V)/e².

Since R is C^∞ and R'(τ) − R'(0) = ∫_0^τ E u''(σ)dσ (Fubini, with the integrable bound below),
|R_t(r) − J_t r| ≤ (r²/2) sup_{|τ|≤|r|} E|u''(τ)|. Bounds on E|m|/√V:
- t = 1: direct, u'' = −2e·sgn(x)/(|x|+e)³, |u''| ≤ 2/e²: L_1 = 1/e².
- t = 2: pointwise Cauchy–Schwarz |m| ≤ Λ_2 √V with Λ_2² = Σ_k a_{2,k}²/c_{2,k} = (1+β2)(β2+β1²)/(β2(1+β1)²):
  L_2 = (1 + 2Λ_2)/e².
- t ≥ 3: E|m|/√V ≤ ‖m‖₂ ‖V(τ)^{−1/2}‖₂ ≤ √(τ² + Σa²)·√(E V(0)^{−1}) ≤ √2 √K_V (Anderson, Lemma N):
  **L_t = (1 + 2√(2K_V))/e²**, K_V = 1.4427 + 3.0025 β2^{−3}.
- |r| > 1: |R_t(r) − J_t r| ≤ E|m|/e + |r|/e ≤ (2|r| + 1)/e ≤ 3r²/e.
So |R_t(r) − J_t r| ≤ L r² for all r with L = max(L_t, 3/e), uniform in t ≥ 3 and in β1 ∈ (0,1), with β2 entering only
through β2^{−3} (bounded as β2 → 1; it blows up as β2 → 0, where the t ≤ 2 constants do too). □

**Where β1² < β2 comes from (a proof artefact).** The pointwise route bounds |m_t|/√V_t ≤ Λ_t = (Σ_k a²/c)^{1/2};
for EMA weights Σ_j (β1²/β2)^j makes Λ_t bounded in t iff β1² < β2 (the classical bounded-Adam-step condition). It
bounds the update pathwise; the expectation needs only E V^{−1} < ∞ (Lemma N), which holds for t ≥ 3 at every β.

**Lemma N (negative moments; general weights, sorted c_(1) ≥ c_(2) ≥ …).**
E V^{−1} ≤ 1/ln2 + 3.0025 (c_(1)/c_(3))^{3/2} and E V^{−2} ≤ 1/(ln2)² + 12.748 (c_(1)/c_(5))^{5/2} at r = 0, and the
same bounds for V(τ), any τ (Anderson). For EMA weights at t ≥ 3 (resp. t ≥ 5): K_V = 1.4427 + 3.0025β2^{−3},
K_{V,2} = 2.0814 + 12.748β2^{−10}.
*Proof.* E V^{−p} = Γ(p)^{−1}∫_0^∞ λ^{p−1} Π_k(1+2λc_k)^{−1/2} dλ (Tonelli, χ² Laplace transform). Let
Λ = 1/(2c_(1)). On λ ≤ Λ every 2λc_k ≤ 1 and log(1+x) ≥ x ln2 on [0,1], so the product is ≤ 2^{−λ}, contributing at
most ∫_0^∞ λ^{p−1}2^{−λ}dλ = Γ(p)/(ln2)^p. On λ > Λ, let S be the indices of the 2p+1 largest weights: the factors
off S are decreasing in λ, so ≤ 2^{−Λ(1−Σ_S c)} ≤ 2^{−Λ+(2p+1)/2}; the factors on S are ≤ (2λc_(2p+1))^{−(2p+1)/2}.
For p = 1: ∫_Λ^∞ (2λc_(3))^{−3/2}dλ = (c_(1)/c_(3))^{3/2}·2Λ, so the tail is ≤ 2^{3/2}(c_(1)/c_(3))^{3/2}·2Λ2^{−Λ}
≤ 2^{3/2}·(2/(e_E ln2))·(c_(1)/c_(3))^{3/2} (max of 2Λ2^{−Λ} at Λ = 1/ln2; e_E Euler's number). For p = 2 the same
steps give 2^{7/2}Λ²2^{−Λ}(c_(1)/c_(5))^{5/2} ≤ 2^{7/2}(2/(e_E ln2))²(c_(1)/c_(5))^{5/2}. EMA: c_(j)/c_(1) = β2^{j−1}. □
Numerics (quadrature of the Laplace integral, exact): E V_t^{−1} = 3.000, 1.667, 1.020, 1.001 at t = 3, 5, 100, 3000
(β2 = 0.999, K_V = 4.454); 4.22 / 2.95 at t = 3 / ∞ for β2 = 0.3 (K_V = 112.6); E V^{−2} = 8.33, 1.06 at t = 5, 100
(β2 = 0.999, K_{V,2} = 14.96). (A Monte Carlo of E[1/V_3] is unreliable: 1/V_3 has infinite variance.)

## 4. Part C (denominator concentration)

Ṽ_t = v̂_t/(s²(1+r²)) = Σ_k c_k w̃_k + 1 with w̃_k = w_k/(1+r²) (w as in §1), iid centred.

**C1 (exact second moment, every r).** E(Ṽ_t − 1)² = ρ_t² κ2/(1+r²)² = 2ρ_t²(1 + 2r²)/(1+r²)² ≤ 2ρ_t²
(since 1 + 2r² ≤ (1+r²)²). □

**C2 (exact fourth moment, every r).** Induction on S_n = S_{n−1} + c_n w̃_n with S_{n−1} ⟂ w̃_n, E w̃ = 0:
E S_n⁴ = E S_{n−1}⁴ + 6c_n² E S_{n−1}² E w̃² + c_n⁴ E w̃⁴ (the terms with one factor of w̃_n or of E S_{n−1} vanish).
Summing: E(Ṽ−1)⁴ = [κ4 Σc⁴ + 3κ2² ρ⁴]/(1+r²)⁴ = [48(1+4r²)Σ_k c_k⁴ + 12(1+2r²)²ρ⁴]/(1+r²)⁴
≤ 48Σ_k c_k⁴ + 12ρ_t⁴ ≤ 60ρ_t⁴ (1+4r² ≤ (1+r²)⁴, (1+2r²)² ≤ (1+r²)⁴, Σc⁴ ≤ ρ⁴). C_4 = 60 is attained (t = 1, r = 0);
for EMA after burn-in Σc⁴ ≈ (1−β2)³/4 ≪ ρ⁴ ≈ (1−β2)²/4, so the effective constant is 12. □

**C3 (union bound).** Markov on the fourth power and a union bound: P(max_{t∈W}|Ṽ_t−1| ≥ λ) ≤ Σ_{t∈W}(48Σc⁴ + 12ρ_t⁴)/λ⁴
≤ 60 Σ_{t∈W} ρ_t⁴/λ⁴. □

**C4 (EMA closed forms).** Σ_k c_{t,k}² = (1−β2)²(1−β2^{2t})/((1−β2²)(1−β2^t)²), i.e.

  ρ_t² = [(1−β2)/(1+β2)]·[(1+β2^t)/(1−β2^t)],   Σ_k c_{t,k}⁴ = (1−β2)⁴(1−β2^{4t})/((1−β2⁴)(1−β2^t)⁴),

ρ_1 = 1, ρ_t² ↓ (1−β2)/(1+β2), ρ_t² ≥ 1/t. Burn-in: ρ_t² ≤ 1−β2 ⟺ β2^{t−1}(2+β2) ≤ 1, i.e.
t ≥ 1 + ln(2+β2)/ln(1/β2) (≈ 1.1/(1−β2)). Uniformly: since 1 − β^t ≥ tδ/(1+tδ) (δ = 1−β),
ρ_t² ≤ 2(1/t + 1−β2)/(1+β2). Also c_max,t = (1−β2)/(1−β2^t) ≤ (1+β2)ρ_t²/(1+β2^t) ≤ 2ρ_t². □

**C5 (sub-exponential tails).** X = Σc_k(ξ_k²−1). For 0 ≤ θ < 1/(2c_max): log E e^{θX} = Σ[−½log(1−2θc_k) − θc_k]
≤ Σθ²c_k²/(1−2θc_k) (series: (2y)^n/(2n) ≤ y²(2y)^{n−2} for n ≥ 2) ≤ θ²ρ²/(1−2θc_max); θ = λ/(2(ρ² + c_maxλ)) gives
P(X ≥ λ) ≤ exp(−λ²/(4(ρ² + c_maxλ))). For θ ≥ 0, −½log(1+2y) + y ≤ y² gives P(X ≤ −λ) ≤ exp(−λ²/(4ρ²)).
For r ≠ 0, Ṽ − 1 = (X + 2rG)/(1+r²) with G = Σc_kξ_k ~ N(0, ρ²) and (1+r²)²/r² ≥ 4, so

  P(|Ṽ_t − 1| ≥ λ) ≤ 2exp(−λ²/(16ρ_t² + 8c_max λ)) + 2exp(−λ²/(8ρ_t²)) ≤ 4exp(−λ²/(16ρ_t²(1+λ)))  (EMA). □

**C6 (the β regime, sharp).** Let δ = 1 − β2.
- Sufficient (window W of N steps after burn-in, ρ_t² ≤ δ): P(max_W|Ṽ−1| ≥ λ) ≤ 4N exp(−λ²/(16δ(1+λ))) → 0
  whenever δ log N → 0 (more precisely, limsup δ log N < λ²/(16(1+λ))).
- Converse (r = 0, δ ≤ ½, any window of N steps, no burn-in needed): let L = ⌈1/δ⌉ and split W into ⌊N/L⌋
  disjoint blocks; for a block ending at t_j, F_j = Σ_{i<L} c_{t_j,t_j−i} ξ²_{t_j−i} ≤ V_{t_j} (nonnegative terms),
  F_j independent across blocks, c_{t,t−i} ≥ δβ2^{L−1} ≥ δ e_E^{−2} (β2^{1/δ} ≥ e_E^{−1/(1−δ)}). On
  {ξ² ≥ e_E²(1+λ) on the whole block}, F_j ≥ δe_E^{−2}·L·e_E²(1+λ) ≥ 1+λ. With q(λ) = P(ξ² ≥ e_E²(1+λ)):
  P(max_W Ṽ_t < 1+λ) ≤ (1 − q^L)^{⌊N/L⌋} ≤ exp(−(Nδ/2 − 1) q^{1+1/δ}), which → 0 as soon as
  liminf (δ log N − log(1/q(λ))) > 0. (For r ≠ 0 use q(λ, r) = P(ξ² ≥ e_E²(1+λ)(1+r²)), by Anderson.)
- So uniform concentration on a window of N steps holds iff δ·log N → 0, up to the constants
  λ²/(16(1+λ)) ≤ threshold ≤ log(1/q(λ)). **On the response window N ≍ 1/(1−β1) the condition is
  (1−β2)·log(1/(1−β1)) → 0.** The fourth-moment condition (1−β2)² = o(1−β1) implies it (it gives δ log(1/(1−β1)) ≤ 2δ log(1/δ) + o(1))
  but is not necessary: 1−β1 = (1−β2)³ satisfies δ log → 0 while N(1−β2)² → ∞ (the fourth-moment union bound fails there,
  the Bernstein one does not). **Counterexample regime:** 1−β1 ≤ exp(−C/(1−β2)) with C > log(1/q(λ)), e.g.
  1−β1 = exp(−1/(1−β2)²): uniform concentration at level λ fails with probability → 1.
- On the horizon: uniform concentration on [t0, K] holds if t0 → ∞ and δ log K → 0 (split t with 1/t ≥ δ, where
  ρ_t² ≤ 4/t and the terms 4exp(−λ²t/(64(1+λ))) sum to o(1) from t0, from t with 1/t < δ, at most K terms each
  ≤ 4exp(−λ²/(64δ(1+λ)))). It never holds on [1, K] (ρ_1 = 1): a burn-in t0 → ∞ is needed.
- Classes: hybrid (β1 fixed, δ = κ2 B/D = κ2/K) and slow (both clocks ∝ 1/K): δ log K = κ2 log K/K → 0 ✓.
  Fixed β2: ρ_t² → (1−β2)/(1+β2) > 0 and the converse shows the max deviation does not vanish ✓.
Numerics (shipped step, λ = 0.5, 2000 paths): P(max_W Ṽ ≥ 1.5) = 0.82 / 1.00 at δ = 0.1, N = 10² / 10³ (δ ln N = 0.46 /
0.69); 0.09 / 0.60 / 1.00 at δ = 0.03, N = 10² / 10³ / 10⁴; 0.000 / 0.002 / 0.018 / 0.052 at δ = 0.01,
N = 10² … 3·10⁴: the transition sits at δ ln N ≈ 0.1–0.3, between the two constants (0.0104 and 7.04).

## 5. Part D (integrated covariance)

**D1 (two-sided, r = 0, general weights).** By A(3), Var S_K = Σ_k E[ξ_k² Y_k²] with Y_k = Σ_t a_{t,k}ψ(V_t) ∈ [0, W_k/e].
Upper: ≤ Σ_k W_k²/e² = Var M_K/e². Lower: Jensen under Q_k (E_Q Y² ≥ (E_Q Y)²) and B2 for each t:

  Var M_K/(√3+e)² ≤ Σ_k (Σ_t a_{t,k}ψ(1 + 2c_{t,k}))² ≤ Var S_K ≤ Var M_K/e².   □


**D2 (identification with concentration).** Y_k² − (W_kφ1)² = (Y_k − W_kφ1)(Y_k + W_kφ1), |Y_k + W_kφ1| ≤ 2W_k/e,
|Y_k − W_kφ1| ≤ Σ_t a_{t,k}|V_t−1|/(e(1+e)) (P2), and E[ξ_k²|V_t−1|] ≤ √6ρ_t:

  |Var S_K − Var M_K/(1+e)²| ≤ (2√6/(e²(1+e))) Σ_k W_k Σ_t a_{t,k} ρ_t,  C_D = 2√6/(1+e).

The power of e is 2 (for e ≥ 1 the true scale is
1/e³, for e → 0 the e-free form below is the meaningful one).
*e-free form (EMA).* ψ_sψ_t − φ1² = (ψ_s − φ1)ψ_t + φ1(ψ_t − φ1); for s, t ≥ 5, by P2, Hölder (2,4,4) and
E[ξ_k⁴(V_s−1)²] = 6ρ_s² + 72c_{s,k}²:
|E ξ_k²(ψ_s−φ1)ψ_t| ≤ √(6ρ_s² + 72c_{s,k}²)·√K_{V,2}/(1+e), |φ1 E ξ_k²(ψ_t−φ1)| ≤ √(6ρ_t² + 72c_{t,k}²)√K_V/(1+e)².
So the pairs with s, t ≥ 5 contribute at most ((√K_{V,2} + √K_V)/(1+e)) Σ_k W_k Σ_t a_{t,k}ρ_t√(6 + 288ρ_t²); the
pairs with min(s,t) ≤ 4 contribute at most 2·4·max_k W_k·(max(4/β2³, √(3K_{V,2})) + φ1²)
(E[ξ_k²ψ_s²] ≤ E[ξ_k²/V_s] ≤ 1/c_{s,k} ≤ s/β2³ for s ≤ 4, Cauchy–Schwarz for the product), an O(1) term.
*Size.* Σ_kW_kΣ_ta_{t,k}ρ_t ≤ max_kW_k·Σ_tρ_t ≤ (2 + 1/e_E + min(ln K, ln(1 + 1/(1−β1))))·√2(2√K + K√(1−β2))
(D3, C4), against Var M_K ≥ K: the relative error is O(log·(K^{−1/2} + (1−β2)^{1/2})) → 0 iff β2 → 1, i.e. in the
hybrid and slow classes; for fixed β2 only D1 holds (numerics: 9% off at β2 = 0.6, 0.8% at β2 = 0.999). □

**D3 (Var M_K for bias-corrected EMA).**
- Exact: expanding 1/(1−β^t) = Σ_{i≥0}β^{it}, W_k = (1−β1)Σ_{i≥0} β1^{ik}(1 − β1^{(i+1)(K−k+1)})/(1−β1^{i+1})
  (the i = 0 term is the uncorrected 1 − β1^{K−k+1}); Var M_K = Σ_k W_k² (each Σ_k is then geometric).
- Lower, general weights: Σ_k W_k = Σ_tΣ_k a_{t,k} = K, so by Cauchy–Schwarz **Var M_K ≥ K**, for every β schedule.
- Upper, EMA, every β1: a_{t,k} ≤ β1^{t−k}(1/t + 1−β1) gives
  W_k ≤ 1 + 1/k + min(ln(K/k), 1/e_E + ln(1 + 1/(k(1−β1)))), and Minkowski with Σ1/k² = π²/6,
  Σ_{k≤K}ln²(K/k) ≤ 2K, Σ_k ln²(1+1/(kδ)) ≤ ∫_0^∞ ln²(1+1/(xδ))dx = π²/(3δ) yields
  √Var M_K ≤ 1.3679√K + 1.2826 + min(√(2K), 1.8138/√(1−β1)), in particular Var M_K ≤ (2.7822√K + 1.2826)².
  So K ≤ Var M_K ≤ 7.75K + O(√K) in every memory class (same bounds for Σ_k(W^c_k)² with β2).
- Fixed β1: Var M_K − K → C(β1) = −2β/(1−β) + β²/(1−β²) + 2(1−β)Σ_{i≥1}β^i/((1−β^i)(1−β^{i+1}))
  + (1−β)²Σ_{i,j≥1}β^{i+j}/((1−β^{i+j})(1−β^{i+1})(1−β^{j+1})) (β = β1), C(β1) ≥ 0, and
  **C(β1)(1−β1) → π²/6** as β1 → 1: Riemann sums give ∫_0^∞(W(x)² − 1)dx − ∫_0^∞(1 − (1−e^{−y})²)dy with the
  bias-corrected head W(x) = −e^x ln(1−e^{−x}); the second integral is 3/2, and with y = e^{−x},
  ln²(1−y) = Σ_{n≥2}(2H_{n−1}/n)y^n, the first is Σ_{n≥3}2H_{n−1}/(n(n−2)) = H_2 + H_3/2 + Σ_{j≥3}(1/j² + 1/(j(j+1)))
  = π²/6 + 3/2. (Numerics: C(0.5) = 0.7582, C(0.9) = 12.2516, C(0.99) = 157.989, exact sums vs the series agree to
  10⁻⁹; (1−β1)C = 1.636 at β1 = 0.999.) K − O(1/(1−β1)) holds only without bias correction; the shipped step
  gets K **+** (π²/6 + o(1))/(1−β1).
- Slow (1−β1 = κ/K): Var M_K/K → v(κ) = κ^{−1}∫_0^κ e^{2x} ln²((1−e^{−κ})/(1−e^{−x})) dx (Riemann sum of the
  bias-corrected weights W(x) = e^x ln((1−e^{−κ})/(1−e^{−x}))), v ∈ [1, 7.75], v(κ) → 2 as κ → 0 and
  v(κ) = 1 + π²/(6κ) + o(1/κ) as κ → ∞. v(0.5, 2, 8) = 1.882, 1.607, 1.205 (exact sums at K = 3·10⁴: 1.8816, 1.6066,
  1.2049). The plain integrated-OU value 1 − 2(1−e^{−κ})/κ + (1−e^{−2κ})/(2κ) (0.381 at κ = 2) is not the shipped
  step's.

**D4 (new: Var S_K(r) = Θ(K) for small r, EMA).** Let ψ3 = ψ(3), ω² = Σ_k(W^c_k)²/Var M_K (≤ 7.75 + O(K^{−1/2}), D3).
*Lower.* M = Σ_kW_kξ_k; Var S ≥ Cov(S,M)²/Var M. Cov(S(r),M) = Σ_kW_k G_k(r), G_k(r) = E[ξ_k S(r)]. At r = 0,
G_k(0) = Σ_t a_{t,k}E[ξ_k²ψ(V_t)] ≥ ψ3 W_k (B2). G_k'(τ) = E[ξ_k S'(τ)] (dominated: |ξ_kS'| ≤ |ξ_k|Σ_t(1/e + |m_t|/e²))
= E[∂_k S'(τ)] (Stein on a.e. line: S' is smooth off the point x = 0). With ∂_k u' = 2c_kx_kψ' + 2a_kCψ' + 2mc_kψ' +
4mCc_kx_kψ'' and P1, P5:

  E|∂_k u_t'(τ)| ≤ (1/e²)[a_{t,k} + c_{t,k}Θ_t],  Θ_t = sup_{|τ|≤1,k} E[|x_k|/√V_t + |m_t|/√V_t + 3|m_t||x_k|/V_t].

For t ≥ 5, |τ| ≤ 1: E m² ≤ 2, E m⁴ ≤ 10 (m = τ + n, Var n ≤ 1), same for x_k, so Θ_t ≤ 2√(2K_V) + 3√(10K_{V,2}) =: Θ.
For t ≤ 4 the pointwise bounds |x_k|/√V ≤ c_{t,k}^{−1/2}, |m|/√V ≤ Λ_t give c_{t,k}·(…) ≤ √c_{t,k}(1+3Λ_t) + c_{t,k}Λ_t,
a finite early term E_k (k ≤ 4 only). Hence for |r| ≤ 1,
Cov(S(r),M) ≥ Var M_K[ψ3 − (|r|/e²)(1 + Θω + Σ_{k≤4}W_kE_k/K)], and for

  |r| ≤ r* := ψ3 e²/(2(1 + Θω + Σ_{k≤4}W_kE_k/K)):   Var S_K(r) ≥ ψ3² Var M_K/4 ≥ K/(4(√3+e)²).

*Upper (Gaussian Poincaré).* ∂_kS = Σ_t[a_{t,k}ψ(V_t) + 2c_{t,k}m_tx_kψ'(V_t)], |2ψ'(V)| ≤ 1/(√V e²);
‖m_tx_k/√V_t‖₂ ≤ (E m⁸E x⁸)^{1/8}K_{V,2}^{1/4} ≤ 764^{1/4}K_{V,2}^{1/4} =: μ3 for t ≥ 5 (E(τ+n)⁸ ≤ 764 for |τ| ≤ 1,
Var n ≤ 1), while for t ≤ 4, c_{t,k}|m||x_k|/√V ≤ √c_{t,k}|m| has L² norm ≤ √(2c_{t,k}). Poincaré and Minkowski:
√Var S_K(r) ≤ √Var M_K/e + μ3√(Σ_k(W^c_k)²)/e² + O(1). So Var S_K(r) = Θ(K) for |r| ≤ r*, all three classes. □
Numerics: Var S_K(0.5)/Var S_K(0) = 0.62–0.77 across configurations (Θ(1), as claimed; r = 0.5 is outside r*, which
is conservative).

## 6. Part E (scaling; identification with `sde.schedule`)

Put s = σB^{−1/2}, f = φD^{−1/2}, K = D/B, h = B/D, so r = (φ/σ)h^{1/2} → 0, and Δ = −η S_K (frozen parameter).
- Drift: E Δ = −η Σ_t R_t(r) = −ηKJ̄_K r + E_1, J̄_K = K^{−1}Σ_tJ_t ∈ [ψ(3), 1/e] (B2), |E_1| ≤ ηK L r² (B4).
  With η = c h^γ: ηKr = c(φ/σ)h^{γ−1/2} is Θ(1) iff γ = 1/2, and then |E_1| ≤ cL(φ/σ)²h^{1/2} → 0.
- Diffusion: Var Δ = η² Var S_K(r) ∈ [η²K/(4(√3+e)²), η²·O(K)] for r ≤ r* (D4; at r = 0 D1), i.e. Θ(η²K) = Θ(h^{2γ−1}):
  Θ(1) iff γ = 1/2. Drift and diffusion are both Θ(1) only at **η ∝ (B/D)^{1/2}**, in every memory class (D3 makes
  Var M_K = Θ(K) whatever β1 does; B2 makes J̄ = Θ(1) whatever β2 does).
- ε: by A(1) the per-step law is invariant iff (r, e, a, c) are; the law depends on e strictly (E u_t² at r = 0 is
  strictly decreasing in e), so matching laws across B forces e fixed: **ε ∝ s ∝ B^{−1/2}D^0**.
- Decay (frozen gradient, AdamW decoupled): θ_K = (1−ηλ)^Kθ_0 − ηΣ_t(1−ηλ)^{K−t}u_t. Fixed retention (1−ηλ)^K → e^{−ℓ}
  needs the per-step **ηλ ∝ 1/K = B/D**, i.e. the lr-coupled **λ ∝ h/η = (B/D)^{1/2}**. The weights (1−ηλ)^{K−t} ∈
  [e^{−ℓ}, 1] leave B2 and D1/D4 intact (A(3) holds for any nonnegative weights, with W_k replaced by
  Σ_t w_ta_{t,k} ∈ [e^{−ℓ}W_k, W_k]).
- β clocks are inputs (memory class), not outputs, of the frozen model: it is consistent with all three.
- Hybrid / slow constants: J̄_K → 1/(1+e) (B3(i): K^{−1}Σ_t|J_t − φ1| ≤ (√6/(e(1+e)))√2(2K^{−1/2} + (1−β2)^{1/2}))
  and Var S_K(0)/Var M_K → 1/(1+e)² (D2), with Var M_K/K → 1 (hybrid) or v(κ1) (slow, D3).
- Fixed class, stationary limits (FIXED_MEMORY_RESPONSE): for constant β, the weight rows converge in ℓ² to the
  stationary EMA rows; u_t → u_t^∞ in L² (|u − u^∞| ≤ |m − m^∞|/e + |m^∞|√|V − V^∞|/e², P3), so J_t → J_∞ and, by
  the domination |Cov(u_s,u_t)| ≤ e^{−2}Σ_ka_{s,k}a_{t,k} ≤ C β1^{|s−t|} and Cesàro, Var S_K(0)/K → Γ_∞ ∈ [ψ(3)², 1/e²].

**Engine comparison** (`sde.schedule(Elementwise(memory_class=…), TrainingScale.weak_force())`, run 2026-10-31):

| class | steps | lr | eps | weight_decay | weight_decay_decoupled | 1−β1 | 1−β2 | theory |
|---|---|---|---|---|---|---|---|---|
| fixed | B^−1 D | B^½ D^−½ | B^−½ | B^½ D^−½ | B D^−1 | 1 | 1 | agree |
| hybrid | B^−1 D | B^½ D^−½ | B^−½ | B^½ D^−½ | B D^−1 | 1 | B D^−1 | agree |
| slow | B^−1 D | B^½ D^−½ | B^−½ | B^½ D^−½ | B D^−1 | B D^−1 | B D^−1 | agree |

(Identity, fixed: lr B D^−½, decay D^−½: the degree-1 law is exact for any centred noise,
E u_t = f, Var = s²Var M_K.)

**Which stated assumptions are discharged under (G) + frozen parameter.** The fixed branch reads them when
`memory_class` is FIXED and `stationary_response_degree` is not None (transform data; the fixed branch of `sde.schedule`): damped
`Elementwise` (degree 0; also Adafactor, not executed) and `Identity` (degree 1); `Assignment` clears the degree when a
manifold normalises after the filter.
- CENTRED_RESPONSE_LAW (m = A + (q−1)b, Γ = 2qb, 2m − Γ = h): degree 0 with damping (0,1) co-scaled: m = A − b from B
  (E u ∝ r = f/s), Γ = 0 from D1/D4, 2(A − b) = h ✓. Degree 1: exact algebra. **Proved** for both executed triggers.
- CENTRED_RESPONSE_SUSCEPTIBILITY: J ∈ [ψ(3), 1/e] and the covariance bounds D1/D4. **Proved.**
- FIXED_MEMORY_RESPONSE: existence of J_∞, Γ_∞ (above). **Proved** at r = 0 (Γ) and for R_∞(r).
- Fixed-memory offset condition (b_B = o(√h)): the offset is **exactly 0** at every B (A(2)) for any iid
  sign-symmetric law. The engine's certificate is a distribution-free sufficient condition on ρ3 = E|z|³ (Gaussian:
  2√(2/π)) and stays UNCHECKED/FAILED even though the offset vanishes. Shipped: `TrainingScale.innovations`
  (`Innovations`) plus the transform data `centring_claims` / `response_claims` (damped power-1 `Elementwise`): a stated
  law passes the offset certificate; Gaussian also replaces CENTRED_RESPONSE_LAW and _SUSCEPTIBILITY by "Gaussian
  innovations, frozen parameter" (`response_source` "derived"). Lion and `Identity` are not yet covered.
- The proofs use only: entrywise; output homogeneity (1,−1); a convex, nonincreasing, bounded, scale-covariant ψ
  (damping (0,p) co-scaled; p = 2 gives ψ = (x+e)^{−1/2}, with |ψ'| ≤ e^{−3/2}/2 replacing P2/P3's constants); E u odd.
  So a rule keyed on that transform data, not on "adam", is justified.

**Remaining hypotheses (stay stated).** (H1) frozen parameter: f, s constant over the horizon (the moving target that
fixes 1−β2 ∝ B/D, and the slow class's joint convergence); (H2) Gaussian innovations for B's formula and constants
(A(2), A(3) need only sign symmetry); (H3) the SDE / weak limit itself (only the first two moments of the horizon
increment are controlled, at the Θ level, plus the hybrid/slow constants); (H4) the exact value of Var S_K(r)/K at r ≠ 0
(only Θ for |r| ≤ r*); (H5) the β clocks are declared by the memory class.

## Muon (executed polynomial): susceptibility under a spectral condition, and a counterexample

Validation numerics are evidence, not inputs; `experiments/muon_susceptibility.py` (float64, the shipped `orthogonalise` and quintic).
*Lean:* M1 only (`post_filter_muon_odd`, `_scale`, `_zero_mean`). Theorems I, P and Γ are paper proofs; the
counterexample (§5) is an interval certificate (`muon_susceptibility.py cert`), not Lean.

### Setting

Φ_ε(G) = `orthogonalise(G, steps=5, eps=ε)` (`tensor_engine/newton_schulz.py`; Lean `Ops.orthogonalise`):
N(G) = G / (‖G‖_F + ε), then five steps X ← aX + (b XXᵀ + c (XXᵀ)²) X with (a, b, c) = (3.4445, −4.7750, 2.0315),
iterating on Xᵀ when m > n. Per singular value this is q = p∘p∘p∘p∘p, p(s) = as + bs³ + cs⁵, applied to the singular values
x_i of X = N(G) (Lean: `nsIter_mul`, `phi_iterate_eq`): Φ(G) = U diag(q(x_i)) Vᵀ. q is odd, q(x) > 0 for x > 0
(`stepFactor_pos`), 0 ≤ q ≤ 121/100 on [0, 1] (`nsPoly_iterate`), so ‖Φ(G)‖_F² ≤ (121/100)² min(m, n)
(`RankCap.orthogonalise_frobenius_le`). Φ is a polynomial in N(G); N is real-analytic off G = 0 and globally Lipschitz
when ε > 0 (‖DN(G)‖ ≤ 1/(‖G‖+ε)). Hence Φ_ε is Lipschitz (constant ≤ K_{m,n}/ε), C^∞ off 0, real-analytic off 0.

Y = F + G, G ~ N(0, Σ) on R^{m×n}, Σ a PSD operator. J_Σ[M] = d/dτ E Φ(τM + G)|_{τ=0}. "Positive" below means the
Frobenius quadratic form: λ_min(J) := min_{‖M‖=1} ⟨M, J M⟩ (the symmetric part; J itself is not symmetric in general, see
§2). Where J has an invariant subspace on which it is scalar I also report that real eigenvalue.

### 1. (M1) oddness, scale covariance, zero mean — verified, with one caveat

**Exact arithmetic.** Φ_ε(−G) = −Φ_ε(G): ‖−G‖ = ‖G‖, N is odd, the step map is odd (XXᵀ is even). Φ_{cε}(cG) = Φ_ε(G) for
c > 0: N_{cε}(cG) = N_ε(G). So with ε co-scaled with the noise scale (ε = ε₀ σ) the law of Φ(G) depends on Σ/σ² and ε₀ only.

**Shipped code (IEEE).** Oddness is *bitwise exact*: torch.equal(orthogonalise(−g), −orthogonalise(g)) held in 11 360/11 360
trials (float32 and float64; shapes 2×2 … 128×128 including the transposed branch 3×2, 5×3, 64×16; ε ∈ {0, 1e−7, 1e−3, 1};
log-normal scales over e^{±9}). Reason: round-to-nearest is sign-symmetric, so every product, sum and the norm commute with
negation exactly. Scale covariance is exact for powers of two and holds to ≤ 2.3e−15 (float64) otherwise.

**Zero mean.** For *any* law of G symmetric under G ↦ −G (no Gaussianity, any Σ), Φ bounded ⇒ E Φ(G) = −E Φ(G) = 0. No
spectral hypothesis is needed for M1.

**Caveat (ε = 0).** `orthogonalise(0, eps=0)` returns NaN (0/0); with ε > 0 it returns 0. For ε = 0 the statements hold for
Σ ≠ 0 (G = 0 has probability zero) but the executed map is not defined at 0. The engine's default ε > 0, so this only
matters for a user passing eps = 0 with an exactly-zero filtered gradient.

### 2. Representations of J_Σ

(R1) **Pathwise.** For every Σ ≠ 0 and ε > 0: J_Σ = E DΦ(G). (Φ Lipschitz ⇒ difference quotients bounded by Lip·‖M‖,
and DΦ exists at G a.s. since P(G = 0) = 0; dominated convergence.) For ε = 0 the same holds when rank Σ ≥ 2 (then
E 1/‖G‖ < ∞).

(R2) **Stein / density form.** For Σ ≻ 0, J_Σ[M] = E[Φ(G) ⟨Σ⁻¹M, G⟩], i.e. J_Σ = C Σ⁻¹ with C = E[Φ(G) ⊗ G]. Only
boundedness of Φ is used (differentiate the Gaussian density under the integral).

(R3) **Equivariance.** Φ(UGVᵀ) = UΦ(G)Vᵀ for orthogonal U, V. Hence J_{(U⊗V)Σ(U⊗V)ᵀ} = (U⊗V) J_Σ (U⊗V)ᵀ, and J commutes with
every U⊗V that fixes Σ.

J is not symmetric in general: DΦ = DP(X)·DN(G) is a product of two symmetric operators (DP is the Hessian of the spectral
function Σ_i Q(x_i), Q' = q; DN = (I − ĝĝᵀ ‖G‖/(‖G‖+ε))/(‖G‖+ε)), and Φ is not a gradient field.

Spectral Hessian (for reference; X = diag(x), distinct x_i > 0): DP(X) acts as q'(x_i) on E_ii, as the divided difference
(q(x_i) − q(x_j))/(x_i − x_j) on (E_ij + E_ji)/√2, as (q(x_i) + q(x_j))/(x_i + x_j) on (E_ij − E_ji)/√2, and as q(x_i)/x_i on
E_ij with j beyond the square block. Since q > 0 on (0, 1], only q' and the first divided difference can be negative, and q
is far from monotone: q' < 0 on twelve intervals of [0, 1], including [0.6832, 0.7506] ∋ 1/√2 (q'(1/√2) = −1.8804) and
[0.4315, 0.5545] ∋ 1/2 (q'(1/2) = −5.44); min q' ≈ −159.5 at x ≈ 0.0064. Even h(x²) := x q(x), whose divided differences
are what a sign-symmetric off-diagonal entry sees, is decreasing on eleven intervals (min h' ≈ −7.75 at 0.867).

### 3. Isotropic Σ = σ² I: positive, with an explicit constant (theorem)

**Theorem I.** For Σ = σ² I on R^{m×n} and ε ≥ 0 (ε > 0, or mn ≥ 2): J = j I with

  σ j = E⟨Φ(Z), Z⟩/(mn) ≥ (17/25) c_k² / (mn (c_k + ε₀)),  Z standard, k = mn, ε₀ = ε/σ, c_k = E‖Z‖_F = √2 Γ((k+1)/2)/Γ(k/2),

and with ε₀ = 0 the bound is ≥ (17/25)/√(mn + 1).

*Proof.* R^m ⊗ R^n is an absolutely irreducible O(m)×O(n) module, so by (R3) and Schur J = jI. Trace via (R2):
mn·j = tr(C)/σ² = E⟨Φ(G), G⟩/σ². Descent (`Capture.orthogonalise_descent`): ⟨G, Φ(G)⟩ ≥ (17/25)‖G‖²/(‖G‖ + ε) pointwise;
x ↦ x²/(x+ε) is convex, so Jensen gives E ≥ (17/25)(E‖G‖)²/(E‖G‖ + ε), and E‖G‖ = σ c_k with c_k ≥ k/√(k+1). ∎

Numbers (σ = 1, pathwise MC, 40 000 samples): σj = 0.457 (2×2), 0.425 (2×3), 0.425 (3×3), 0.388 (4×4) at ε₀ = 1e−3,
against the bounds 0.320, —, 0.220, 0.167. Off-diagonal entries of the MC mean are within its noise.

### 4. Near-isotropic Σ: positive, explicit constant (theorem)

**Theorem P.** Let Σ ≻ 0 with λ₋ = λ_min(Σ) = σ², Δ = Σ − σ²I, r = min(m, n), ε ≥ 0. Then for all A, M

  |⟨A, (J_Σ − J_{σ²I}) M⟩| ≤ (√6/2) (121/100) √r ‖Δ‖_F σ⁻³ ‖A‖‖M‖,

so λ_min(J_Σ) ≥ j(σ) − (√6/2)(121/100)√r ‖Δ‖_F/σ³, and every eigenvalue of J_Σ lies in the disc of that radius around
j(σ). With ε₀ = 0 this is positive whenever

  ‖Σ/λ_min(Σ) − I‖_F < (2·17/25) / (√6 · (121/100) · √r · √(mn+1)) =: τ_{m,n}

(τ = 0.145 for 2×2, 0.056 for 4×4, ~0.46 n^{−3/2} for n×n), with c = (17/25)/(σ√(mn+1)) − (√6/2)(1.21)√r‖Δ‖_F/σ³.

*Proof.* Σ_t = σ²I + tΔ. By (R2) ⟨A, J_t M⟩ = −∫ f_A ∂_M p_t with f_A = ⟨A, Φ⟩, p_t the N(0, Σ_t) density, and ∂_t p_t =
½ Δ : ∇²p_t (heat equation). Thus d/dt⟨A, J_t M⟩ = ½ E_t[f_A(G) · H₃(G)[M, Δ]], where H₃ is the third Hermite tensor of
N(0, Σ_t). Whitening (W = Σ_t^{−1/2}G), H₃[M, Δ] = He₃[m̃ ⊗ D̃](W) with m̃ = Σ_t^{−1/2}M, D̃ = Σ_t^{−1/2}ΔΣ_t^{−1/2}, and
E He₃[T]² = 3!‖Sym T‖² ≤ 6‖m̃‖²‖D̃‖_F². Cauchy–Schwarz with ‖f_A‖_{L²} ≤ ‖A‖ sup‖Φ‖_F ≤ ‖A‖ (121/100)√r and λ_min(Σ_t) ≥ σ²,
then integrate over t ∈ [0, 1]. ∎

This is a perturbative region only; it shrinks with the shape, and §5 shows that no condition-number-free statement exists.

### 5. Not positive in general: a degenerating-spectrum counterexample (certified)

**Family.** 2×2, Σ₀ = ½ vec(I) vec(I)ᵀ (G = g I/√2, g ~ N(0, 1), so ‖G‖_F = |g|), Σ_δ = Σ₀ + δ I₄ (condition number
(1+δ)/δ). ε = ε₀ (the noise has unit Frobenius rms at δ = 0).

**Exact tangent response at δ = 0.** Σ₀ is invariant under G ↦ UGUᵀ (U ∈ O(2)), so J commutes with conjugation; on the
traceless-symmetric plane (an absolutely irreducible 2-d block) J is a scalar λ_ts — a real eigenvalue of J, not only of
its symmetric part. Along M = diag(1, −1)/√2 the perturbed matrix stays diagonal, its Frobenius norm is √(g² + τ²) (zero
derivative at τ = 0), so by oddness of q

  ⟨M, DΦ(gI/√2) M⟩ = q'(x(g)) / (|g| + ε₀),  x(g) = |g| / (√2 (|g| + ε₀)),

and λ_ts(Σ₀) = L(ε₀) := E_g[q'(x(g))/(|g| + ε₀)]. Substituting u = |g| and integrating by parts (q(x(0)) = 0, W(∞) = 0):

  L(ε₀) = −∫₀^∞ q(x(u)) dW(u),  W(u) = 2√2 φ(u)(u + ε₀)/ε₀,

which needs only enclosures of q (exact ranges: p is monotone on [0, s₁], [s₁, s₂], [s₂, ∞) with s₁ = 0.5545, s₂ = 1.0502, so
the range of p^k on an interval is computed exactly by iterating endpoint/critical-value ranges) and the explicit monotone
pieces of W (W' ∝ φ(u)(1 − u² − ε₀u)).

**Certificate** (`experiments/muon_susceptibility.py cert`: 2.2 × 10⁶ pieces, outward padding 1e−14 per p-step, 2e−15 on x, 1e−13 relative on W; tail
u > 12 bounded by 1.21 W(12)):

| ε₀ | L(ε₀) enclosure | adaptive quadrature |
|---|---|---|
| 1e−3 | [0.80613, 0.80798] | 0.807056 |
| 1e−4 | [−2.62227, −2.62030] | −2.621283 |
| 1e−5 | [−6.07755, −6.06956] | −6.073548 |
| 1e−7 | [−13.3126, −12.6553] | −12.982784 |

Asymptotically L(ε₀) = 2φ(0) q'(1/√2) ln(1/ε₀) + O(1) → −∞ (slope per decade −3.455 = 0.798 × (−1.8804) × ln 10, matched
by the quadrature), because with ε₀ → 0 the noise ray's normalised spectrum sits at x = 1/√2, inside a decreasing branch of
q, and E 1/|g| diverges. The engine's default ε (1e−7 against filtered-gradient norms ≫ 1e−3) is deep in the negative
regime. Pathwise Monte Carlo at δ = 0 is *not* reliable here (heavy tail from |g| ~ ε₀: it gave −16.3 ± 0.6 against the
certified −13.0 at ε₀ = 1e−7); the certificate is the quadrature.

**Nondegenerate members.** With ε > 0 fixed, ‖DΦ‖ ≤ K/ε, DΦ is continuous off 0, and Σ_δ^{1/2}Z → Σ₀^{1/2}Z, so by dominated
convergence J_{Σ_δ} → J_{Σ₀}: for each ε₀ ≤ 1e−4 there is δ₀ > 0 with λ_ts(Σ_δ) < 0 for all δ < δ₀ (rigorous, δ₀ not
explicit). Quantitatively (ε₀ ≤ 1e−5, conditional-reduction MC below):

All entries use the conditional reduction (`muon_susceptibility.py kgrid`: G = tÎ + √δ W, Î = I/√2, t ~ N(0, 1+δ), W standard on the 3-d complement of I; by
Φ_{cε}(cG) = Φ_ε(G) the integrand is K(s, W) = DΦ_{ε/√δ}(sÎ + W) at s = t/√δ, integrated over s by trapezoid on 400 nodes in [0, 3000]
against the exact weight 2φ(s√δ')/√(1+δ), δ' = δ/(1+δ), with the tail s > 3000 closed by K = q'(1/√2)/s; K is the mean of the two
diagonal entries ⟨M, DΦ M⟩ of the traceless-symmetric plane, both unbiased for the scalar λ_ts). The first column is the ε → 0 limit
(`orthogonalise(·, eps=0)` exact, G = 0 has probability 0; 50 000 draws of W), the second is ε₀ = 10⁻⁵ (8 000 draws, ε/√δ per δ).
SE is over draws of W.

| δ | κ = (1+δ)/δ | λ_ts, ε₀ → 0 (N = 50 000) | λ_ts, ε₀ = 10⁻⁵ (N = 8 000) |
|---|---|---|---|
| 1e-1 | 11 | 0.5659 ± 0.0085 | 0.564 ± 0.022 |
| 1e-2 | 101 | 0.9889 ± 0.0092 | — |
| 3e-3 | 334 | 1.2128 ± 0.0094 | — |
| 1e-3 | 1.0e3 | 1.1006 ± 0.0097 | 1.104 ± 0.025 |
| 5e-4 | 2.0e3 | 0.8638 ± 0.0099 | — |
| 3e-4 | 3.3e3 | 0.6245 ± 0.0101 | 0.632 ± 0.026 |
| 2e-4 | 5.0e3 | 0.4044 ± 0.0102 | — |
| 1.5e-4 | 6.7e3 | 0.2354 ± 0.0102 | 0.245 ± 0.026 |
| 1e-4 | 1.0e4 | −0.0174 ± 0.0103 | −0.007 ± 0.027 |
| 7e-5 | 1.4e4 | −0.2510 ± 0.0103 | −0.239 ± 0.027 |
| 5e-5 | 2.0e4 | −0.4788 ± 0.0104 | — |
| 3e-5 | 3.3e4 | −0.8351 ± 0.0104 | — |
| 1e-5 | 1.0e5 | −1.6283 ± 0.0105 | −1.610 ± 0.027 |
| 3e-6 | 3.3e5 | −2.5184 ± 0.0105 | — |
| 1e-6 | 1.0e6 | −3.3382 ± 0.0105 | −3.301 ± 0.027 |

Checks. (i) Quadrature: doubling the s-grid (800 nodes, 20 000 draws, same W) moves λ_ts by +0.003 at δ = 1.5e-4, 1e-4, 1e-6 (≤ 0.3 SE).
(ii) Reduction: plain pathwise Monte Carlo of E DΦ at ε₀ = 10⁻⁵ (200 000 draws, no conditioning) gives 0.586 ± 0.029 at δ = 0.1 and
0.987 ± 0.052 at δ = 0.01, against 0.566 ± 0.009 and 0.989 ± 0.009 above. (iii) ε₀ = 10⁻⁵ differs from the ε₀ → 0 column by at most
0.04 (≤ 1.4 combined SE) for δ ≥ 10⁻⁶: no ε₀ dependence is resolved here (at δ → 0 with fixed ε₀ the limit is L(ε₀) of the table above).
The SE of different rows share the draws of W, so adjacent rows are positively correlated.

So in this family the sign change happens at condition number κ_c ≈ 9.7·10³ (≈ 10⁴): λ_ts is positive at κ = 6.7·10³ (+0.235 ± 0.010, 23 SE) and negative at κ = 1.4·10⁴ (−0.251 ± 0.010,
24 SE), so the sign change is resolved to this bracket at > 20 SE on both sides; linear interpolation in ln δ puts the zero at
δ_c ≈ 1.03·10⁻⁴ (statistical error ≈ 2% in κ_c, from SE/slope ≈ 0.010/0.64 per e-fold). At κ = 10⁴ itself λ_ts = −0.017 ± 0.010 is
not resolved from zero (1.7 SE). For 2×2 Theorem P covers
‖Σ/λ₋ − I‖_F < 0.145, i.e. κ − 1 ≲ 0.07: the true threshold is four orders of magnitude further out than the perturbative one,
but it is finite.

**Generalisation (same proof).** For any shape and a rank-one Σ = vec(A)vec(A)ᵀ, J on A^⊥ is
E[DP(x(g)Â)|_{A^⊥}/(|g|‖A‖ + ε)], which as ε₀ → 0 behaves like 2φ(0) ln(1/ε₀) · DP(Â)|_{A^⊥}. Hence a negative eigenvalue
appears for small ε₀ iff the spectral Hessian at the normalised spectrum â of A has a negative entry on A^⊥: some q'(â_i)
< 0 on a diagonal direction orthogonal to A, or some (q(â_i) − q(â_j))/(â_i − â_j) < 0. Examples: A = I_2 (â = 1/√2), A = I_4
(â = 1/2, q'(1/2) = −5.44). A rank-one *matrix* A = uvᵀ (â = (1, 0, …)) gives only q(1), q(1)/1 and q'(0) = a⁵ > 0: single
outer-product noise is safe; it is noise concentrated near a *higher-rank* matrix ray whose normalised spectrum sits on a
decreasing branch that breaks positivity.

### 6. Independent-entry and Kronecker Σ (evidence: positive)

For Σ diagonal in the E_ij basis (independent entries, variances V_ij; includes every Kronecker A⊗B after the (R3) rotation),
sign-flip invariance makes J diagonal with j_ij = E ∂Φ_ij/∂G_ij = E[Φ_ij G_ij]/V_ij, so λ_min(J) = min_ij j_ij.

Degenerate limit of the diagonal-only noise (2×2, V = [[1, δ], [δ, s²]], δ → 0, ε = 0), by quadrature:
j₁₂ → E[(x₁q(x₁) − x₂q(x₂))/((x₁² − x₂²)‖g‖)] = 0.8413 (s = 1), 1.1445 (0.5), 1.5700 (0.2), 1.9137 (0.1), 2.5453 (0.03),
3.1430 (0.01): positive. Random signs of g₁, g₂ average the two divided differences into the divided difference of
d ↦ √d q(√d) over spread-out pairs, which is positive here.

Independent-entry Σ, 2×2, 2×3, 3×3, 4×4 (`muon_susceptibility.py kron`, 200 000 pathwise draws per row, ε = 10⁻⁶ · rms; G = Σ^{1/2}z with rms = ‖Σ‖_tr^{1/2}
the Frobenius rms of G; entries reported as rms·j_ij, dimensionless; "A⊗B" rows are the diagonal V_ij = a_i b_j that a Kronecker Σ
rotates into). Row/column sign flips D₁GD₂ are (U, V) actions that preserve this law, so J is diagonal (a single-entry flip is not an
equivariance of Φ; the row/column flips suffice), and the table checks it: the largest off-diagonal mean is in the last-but-one
column. SE is that of the mean of the minimising entry; the minimiser is picked from the noisy estimates, so the reported minimum is
biased low. The last column is the share of the sample variance carried by the single largest draw (Gaussian-like ≈ 10⁻⁴; the
pathwise integrand has a heavy tail from q'(0) = a⁵ ≈ 482 on small singular values and from near-rank-one noise): where it is ≳ 0.2 the
SE is optimistic.

| shape | V (entry variances) | min_ij rms·j_ij ± SE | at | max_ij | max abs off-diagonal | top-sample variance share |
|---|---|---|---|---|---|---|
| 2x2 | (1,1)⊗(1,1) | 0.8350 ± 0.0397 | (0,0) | 0.994 | 0.056 | 0.06 |
| 2x2 | (1,1)⊗(1,0.1) | 0.5808 ± 0.0272 | (1,0) | 1.993 | 0.029 | 0.03 |
| 2x2 | (1,1)⊗(1,0.001) | 0.5941 ± 0.0148 | (1,0) | 16.692 | 0.144 | 0.44 |
| 2x2 | (1,0.1)⊗(1,1) | 0.6224 ± 0.0316 | (0,1) | 1.956 | 0.056 | 0.07 |
| 2x2 | (1,0.1)⊗(1,0.1) | 0.5109 ± 0.0248 | (0,0) | 4.931 | 0.017 | 0.13 |
| 2x2 | (1,0.1)⊗(1,0.001) | 0.5538 ± 0.0092 | (0,0) | 45.214 | 0.140 | 0.21 |
| 2x2 | (1,0.01)⊗(1,1) | 0.5734 ± 0.0246 | (0,0) | 5.567 | 0.074 | 0.24 |
| 2x2 | (1,0.01)⊗(1,0.1) | 0.5287 ± 0.0174 | (0,0) | 14.353 | 0.050 | 0.12 |
| 2x2 | (1,0.01)⊗(1,0.001) | 0.5550 ± 0.0075 | (0,0) | 144.543 | 0.185 | 0.04 |
| 2x2 | (1,0.001)⊗(1,1) | 0.5926 ± 0.0177 | (0,1) | 16.463 | 0.079 | 0.30 |
| 2x2 | (1,0.001)⊗(1,0.1) | 0.5337 ± 0.0095 | (0,0) | 44.551 | 0.255 | 0.10 |
| 2x2 | (1,0.001)⊗(1,0.001) | 0.5419 ± 0.0088 | (0,0) | 345.558 | 0.156 | 0.04 |
| 2x2 | diag 1, off-diag 0.1 | 0.8314 ± 0.0557 | (0,0) | 0.902 | 0.023 | 0.03 |
| 2x2 | diag 1, off-diag 0.01 | 0.9249 ± 0.0812 | (0,0) | 1.153 | 0.038 | 0.02 |
| 2x2 | diag 1, off-diag 0.0001 | 0.8418 ± 0.1100 | (1,1) | 1.217 | 0.019 | 0.06 |
| 3x3 | diag 1, off-diag 0.01 | 1.2321 ± 0.0639 | (2,2) | 1.612 | 0.034 | 0.01 |
| 3x3 | diag 1, off-diag 0.0001 | 1.1505 ± 0.0837 | (0,0) | 1.709 | 0.020 | 0.03 |
| 3x3 | (1,1,0.01)⊗(1,1,1) | 1.0277 ± 0.0114 | (0,1) | 7.128 | 0.045 | 0.03 |
| 3x3 | (1,1,0.0001)⊗(1,1,1) | 1.0252 ± 0.0074 | (0,1) | 62.626 | 0.310 | 0.07 |
| 2x3 | (1,1)⊗(1,1,1) | 1.0235 ± 0.0073 | (1,0) | 1.044 | 0.005 | 0.09 |
| 2x3 | (1,1)⊗(1,0.1,0.01) | 0.6641 ± 0.0072 | (1,0) | 3.311 | 0.015 | 0.07 |
| 2x3 | (1,0.01)⊗(1,1,1) | 0.6454 ± 0.0039 | (0,0) | 6.622 | 0.036 | 0.20 |
| 2x3 | (1,0.01)⊗(1,0.1,0.01) | 0.5387 ± 0.0048 | (0,0) | 27.023 | 0.047 | 0.34 |
| 4x4 | all ones | 1.5110 ± 0.0191 | (0,0) | 1.577 | 0.021 | 0.01 |

Every row has all entries positive; the smallest row minimum is 0.511 ± 0.025 ((1, 0.1)⊗(1, 0.1)) and the weakest significance is
7.7 SE (2×2, diag 1 / off-diag 10⁻⁴). The rows with heavy-tailed draws (share ≳ 0.2: four 2×2 Kronecker rows with a spread of 10³ in one
factor, two 2×3 rows) are positive by ≥ 23 reported SE with min j ≈ 0.54 to 0.65, so a heavy-tail SE error of a factor 2 to 3 would not
change the sign, but the SE there is not certified. Not tested: Σ with correlated entries (not simultaneously diagonalisable by the
(R3) rotation), where §5 shows negativity is possible.

### 7. The integrated covariance kernel Γ_Σ under the shipped Nesterov filter (theorem: finite and positive for every Σ ≻ 0)

Executed filter (`calculus.Orthogonal.execute`): m_t = μ m_{t−1} + g_t, Y_t = g_t + μ m_t = Σ_j w_j g_{t−j}, w₀ = 1 + μ,
w_j = μ^{j+1} (j ≥ 1); DC gain Σ w_j = 1/(1 − μ) (= 20 at μ = 0.95). With g_t iid N(0, Σ) (F = 0), Cov(Y_0, Y_k) = R_k Σ,

  R₀ = (1+μ)² + μ⁴/(1−μ²),  ρ_k = R_k/R₀ = c₁ μ^k (k ≥ 1),  c₁ = ((1+μ)μ + μ⁴/(1−μ²))/R₀;

μ = 0.95: R₀ = 12.156, c₁ = 0.83959, Σ_{k≥1} ρ_k = 15.952, 1 + 2Σρ_k = 32.904. All ρ_k ∈ (0, 1).

**Theorem Γ.** Γ_Σ := Σ_{k∈Z} Cov(Φ(Y_0), Φ(Y_k)) converges absolutely and, with f_A = ⟨A, Φ(Y_0)⟩,

  Var(f_A) ≤ ⟨A, Γ_Σ A⟩ ≤ (1 + 2Σ_{k≥1} ρ_k) Var(f_A) ≤ 32.904 · (121/100)² min(m, n) ‖A‖²  (μ = 0.95).

Γ_Σ ≻ 0 for every Σ ≻ 0 (no spectral condition). Its first-chaos part is R₀ J_Y Σ J_Yᵀ (J_Y the susceptibility at
Cov Y = R₀Σ), so Var(f_A) ≥ R₀‖Σ^{1/2}J_YᵀA‖², and in the isotropic case Var(f_A) ≥ ((17/25)/√(mn+1))²‖A‖² (ε₀ = 0).

*Proof.* Whitened, (U, V) = R₀^{−1/2}(Σ^{−1/2}Y_0, Σ^{−1/2}Y_k) are standard with E[UVᵀ] = ρ_k I; Mehler's formula gives
Cov(f(U), f(V)) = Σ_{n≥1} ρ_k^n ‖π_n f‖² for f ∈ L² (π_n the n-th Wiener chaos). f_A is odd (M1), so only odd n appear, every
term is ≥ 0 since ρ_k > 0, and ρ_k^n ≤ ρ_k. Sum over k. Positivity: f_A is real-analytic on R^{mn}∖{0} (connected for
mn ≥ 2), f_A(tA) = Σ_i â_i q(…) > 0 for t > 0 (descent), so f_A ≢ 0 on any open set; with E f_A = 0 this gives Var f_A > 0.
First chaos: E[f_A U] = R₀^{1/2} Σ^{1/2} J_Yᵀ A by (R2). ∎

Γ is degree-zero in the noise scale (co-scaled ε), as the √(B/D) rule needs. For a degenerate Σ (e.g. Σ₀ in §5) Γ can be
rank-deficient (there Φ(Y) ∈ span(I) a.s.).

### 8. What this means for the √(B/D) rule

The fixed-memory linear-response derivation needs E Φ(Y) = 0 at F = 0 (M1: always), a finite nondegenerate Γ (§7: always
for Σ ≻ 0) and a nondegenerate susceptibility J (drift = J_Y F/(1 − μ)) with a positive quadratic form for descent. The
last one is the only one that can fail, and it fails for strongly anisotropic noise concentrated near a matrix ray with a
"bad" normalised spectrum (§5). Proven positive: isotropic (Theorem I), near-isotropic (Theorem P). Numerically positive:
all independent-entry / Kronecker Σ tried (§6), including strongly degenerate ones.

