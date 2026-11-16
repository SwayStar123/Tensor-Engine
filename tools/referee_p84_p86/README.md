# Referee report: P84 (finite-width expansion of κ) and P86 (finite-V particle bias)

Scripts: `p84_taylor.py`, `p84_sgd.py`, `p84_sign.py`, `p86_model.py`, `p86_checks.py`; raw output in `logs/`.
Every check compares against a stated prediction and carries a control that must fire. Final logs: all scripts end
`0 FAIL`. One earlier failure was a floating-point cancellation in my own check of (97)-(98), not in the answer; it is
kept in `logs/p86_checks_run1.log`.

**Summary.** Neither answer has a WRONG step. P84 proves the conjectured O(1/m) expansion (R-A of p77b) and the exact
logit cancellation, and adds a correct O(m⁻²) term. It also shows correctly that the asked-for "smallest m in terms of
K and φ₁" cannot exist. P86's formulas are exact and verified at K = 2…512. Its engine lesson is quantitative: with
sampled readouts the particle bias of κ has coefficients that are **affine in K** (κ₁/κ = 2.75 + 1.23K in the test
model). At arm (d) (K = 50304, V = 64) that gives a relative bias of about 970, a two-width Richardson residual of
about 8.6κ, and a relative s.d. of about 6 per replica for the unbiased raw estimator. The fix is to integrate the
readout analytically, not to extrapolate.

## P84

Setup used: C_x = 1, α²σ_o² = 0.5, deterministic Q = 1 and a two-point Q ∈ {0.4, 2.5}. K = 2 uses exact 3-D
quadrature (10⁻¹² accurate) at m = 4…1024. K = 4, 8 use Monte Carlo (antithetic, target-averaged). K = 2–4 are also
checked symbolically.

| Claim | Label | Verdict | Evidence |
|---|---|---|---|
| §2.2 exact conditional reduction F_a = A + J/m, F_b = B + D₁/m + D₂/m² | proved | **CORRECT** | Against direct MC of the full model (x, W_o, R, y) at m = 1, 2, 3, 5, K = 2, 3: all \|z\| < 1.9. Control (drop the C₂/m² term): z = 218. |
| §2.3 target-averaged identities; §2.4 Taylor coefficients of A, B, J, T, C₁, C₂, D₁, D₂ | proved | **CORRECT** | Exact sympy series + Isserlis, K = 2, 3, 4, independent of the S_r/M_r route: every coefficient matches, odd ones vanish (`p84_taylor.log`). |
| §2.5 the O(1/m) logit terms of E b cancel exactly | proved | **CORRECT** | [v¹]B = 0 exactly for K = 2, 3, 4. The m-dependence starts in D₁ at m⁻². |
| §1.2 E a = a∞[1 + φ₁/(Km) + ρ_a], E b = b∞[1 + K/m + ρ_b] | proved | **CORRECT** | K = 2 quadrature: m²ρ_a → u₂, m²ρ_b → v₂ with drift ∝ 1/m (m³ε stable to 1% at m = 512, 1024), both laws. K = 4, 8: extrapolated m²ρ matches u₂, v₂ within 1σ. |
| C_a, C_b (q₃, q₄ suffice) | proved | **CORRECT, very loose** | Constants re-derived term by term. \|ρ\|m²/C ≈ 2·10⁻⁵ … 1·10⁻⁴. |
| §1.3 second order u₂ = φ₁ + (K−6)φ₂/(2K²), v₂ = 2(K−2)ψ₁/K + (2K−7)ψ₂/K²; D_a, D_b | proved | **CORRECT** | Quadrature (two laws): m³ε_a, m³ε_b converge (−3.35, −10.27 for Q = 1). A control that drops φ₁ from u₂ is rejected. P₁, P₂, P₃ re-derived. |
| §1.4 κ_m = κ∞[1 + (K − φ₁/K)/m + c₂/m² + …], C_κ; deterministic Q: c₂ = −4C/K + 3(K−2)C²/(2K²) | proved | **CORRECT** | m²ρ_κ → c₂ (−3.000, −4.550) with m³ε_κ stable. Closed form checked. |
| §3.1 E a ≥ a∞ at every m | proved | **CORRECT** | Pointwise identity re-derived; holds at every m tested. |
| §3.3–3.4 no accuracy threshold in (K, φ₁) alone; two-point counterexample | proved | **CORRECT** (refutes the prompt's target) | q₁ = q₂ = aM/(M+a−1) and the atom-weight bound checked. Milder law (φ₁ = 1, M = 400): κ_m/κ∞ = 0.53 at m = 64, against a first-order value of 1.023. |
| §2.6 \|p_i⁽ⁿ⁾(su)\| ≤ p_i n! 2ⁿ ‖u‖_∞ⁿ and the Leibniz table | proved | **CORRECT** | 4000 adversarial cases, n ≤ 6: max ratio 1.0 (n = 1, attained), then 0.5, 0.17, … |
| §4.1 sign descent depends on ‖y‖₁, not just on the q_p | proved | **CORRECT** | Re-derived (dense vs sparse y give κ ratio √m). |
| §4.2 zero-logit sign formulas, all K | proved | **CORRECT** | MC K = 3, 5: within 1σ; the control without the 1/m term is rejected (z > 700). |
| §4.3 exact conditional sign rule (nonzero logits) | proved | **CORRECT** | Against direct MC over R at fixed h, K = 3, m = 4, 6: \|z\| < 2. The control without Cov(Ts) is rejected (z > 230). |
| §5 K = 2 sign: exact gain; curvature to m⁻² with D_s | proved | **CORRECT** | Gain within 2σ at m = 4…32 for diffuse and concentrated x. m³ × residual is 0.4–2.5, against D_s = 100–6000. |
| §5.6 an m^{-1/2} term with all q_p = 1 | proved | **CORRECT** | Re-derived. |
| General-K nonzero-logit sign expansion | — | **GAP** | Asked for ("go further"), not delivered: only the conditional rule (§4.3) and K = 2. |

**Failing steps:** none. **Corrected statement for target 3:** no non-vacuous width depends on (K, φ₁) alone. The
certified threshold is m_cert = ⌊(\|c₁\| + √(c₁² + 4C_κ))/2⌋ + 1, which uses φ₂, ψ₁, ψ₂. C_κ is loose by about 10⁴,
so m_cert is far larger than the m at which the expansion is accurate in practice (≲ 16 for K ≤ 8 here).

## P86

Setup used: d₀ = 4, x_H = (1, .5, −.3, .8), x_T = (.6, 1, .2, −.5), ε = 0.1, η = 1. Population moments come from 2-D
Gauss–Hermite quadrature (200², converged to 10⁻¹²). Coefficients are the answer's operators, evaluated with sympy
derivatives.

| Claim | Label | Verdict | Evidence |
|---|---|---|---|
| §1.1 complete tangent (6) with P_H D P_T | proved | **CORRECT** | Finite differences of program (1): relative error 3·10⁻¹⁰. Needs w_i ⊥ ρ_i, as stated. |
| §1.2 the prompt's E[1/mean Z²] = V/(V−2) is misstated (needs Z ~ N(0,1)) | proved | **CORRECT** | A correct catch of a prompt error. |
| (9)–(11), (17), (20)–(21) exact ρ-integration; 11 statistics | proved | **CORRECT** | Traces against explicit matrices: 1.3·10⁻¹⁵. E_ρ[â\|w], E_ρ[b̂\|w] against 2·10⁶-draw MC: \|z\| < 1.4. Control without tr Q²: z = 147. |
| (23)–(24) limits; B = A²/(K−1) | proved | **CORRECT**, toy-specific | (24) holds because the limit tangent is parallel to r₀ (one example, fixed r₀). It fails for batches or a realised residual. |
| (29)–(34) α₁, α₂, β₁, β₂ | proved | **CORRECT** | Full program with sampled ρ, K = 2, 8, 64, 512 and V = 8, 32: E â, E b̂ match A + A₁/V + A₂/V² within 4σ, while E b̂/B = 1.09 … 88. ρ-integrated MC with control variates, V = 4…128: the extrapolated second coefficients match α₂, β₂ to < 1% (K = 512: 1213 ± 7 vs 1216), and V³ × remainder stays bounded. |
| §3.3 α_j are K-free; β_j are affine in K; dβ₁/dK = E c²/(q t) | proved | **CORRECT** | Exact to 10⁻¹⁰. Relative corrections: β₁/β₀ = 2.75 + 1.23K and β₂/β₀ = 1.74 + 0.98K. E b̂ is exactly affine in K at every V; there are no K² terms. |
| (36)–(43) explicit remainder constants | proved | **CORRECT as stated, vacuous** | Structure re-derived (moment bounds (45)–(47); derivative bound (44)). Constants not recomputed in full: L⁶ ≈ 10⁸ and ε^{−10}-type factors make them useless at ε = 0.1. |
| §4 collision-partition identity and convergent normaliser series (52) | proved | **CORRECT** | Re-derived; not tested numerically. |
| (54)–(59) A*, B*, κ* unbiased at V = 2, 3, 4; variances; covariance | proved | **CORRECT** | All means within 2σ; variances within 0.3%; Cov within 0.1%. Control: B* with empirical normalisers is biased by +68% at V = 4 (z = 684). |
| κ* = (g/K)·c̄ unbiased | proved | **CORRECT for this toy only (GAP for the engine)** | Rests on (24). No engine group satisfies it in general. |
| (62) B*/A* bias | proved | **CORRECT** | Pointwise identity to 10⁻¹²; the bias is detected. |
| (67)–(68) raw U-statistic variances | proved | **CORRECT** | K = 8, 64, 512, V = 16: within 1–3% (K = 512 within noise). Relative s.d. per replica is 0.90, 1.23, 2.68. At K = 50304, V = 64, (68) gives 6.2. |
| (72)–(75) three-level / nested Richardson weights | proved | **CORRECT** (constants vacuous) | Weight and remainder sums re-derived. |
| (76) delete-one jackknife leaves V⁻² bias | proved | **CORRECT** | MC −0.1502 vs −0.15 and −0.0332 vs −0.0333. |
| (77)–(84) ratio coefficients; Richardson residuals | proved | **CORRECT** | V²(2κ_{2V} − κ_V − κ) → −κ₂/2: −44.1 ± 0.4 vs −44.6 (K = 64), −354 ± 2 vs −357 (K = 512). V³ × three-width residual is bounded. |
| (85)–(88) criterion; "the answer cannot depend only on V/K" | proved | **CORRECT** | (85) predicted the observed ordering in 9/9 cases. The ratio \|κ_V−κ_{2V}\|/\|κ_{2V}−κ\| is 1.03–1.14: at leading order both equal κ₁/(2V), so the two-width difference is never a safe bound. |
| §7.4 counterexample, κ₁′ → 2, κ₂′ ≈ −4s | proved | **CORRECT, practically empty** | κ₂′/s = −2.76, −3.58, −3.85, −3.96 as s ↓ 3·10⁻⁴. Failure needs V > 5C_κ/(2\|κ₂\|), astronomically large with these constants. The real point is the leading-order tie above. |
| (95) Cantelli sign bound | proved | **CORRECT** | Exact Gamma law (skewed): max ratio 0.63. |
| (96)–(98) Gaussian sign and outer expansion | proved | **CORRECT** | Remainder ratio ≤ 0.96 (t = 0.5…8). |
| (101)–(102) Edgeworth sign expansion; (106)–(107) | proved | **CORRECT** (bound ~100× loose) | 2·10⁷ draws, V = 16…1024, t = 0, 0.7, 2: error/bound ≤ 0.012. √V·E sign → −0.2047: MC −0.205 ± 0.002 (V = 64), −0.206 ± 0.004 (V = 256). |
| V^{−1/2} Richardson residuals (√2−1, 5/3−√2); §8.5 order-one discrepancy | proved | **CORRECT** | Re-derived. |
| §9 general rule, (110), Bernoulli obstruction (111), U-statistic rule (112)–(113) | proved | **CORRECT** | Re-derived (standard Hoeffding). |
| Applicability to the engine's realised residual r(f), H(f) | — | **GAP** | The answer fixes r₀, H₀ (as the prompt did). With r(f) at random logits, ρ cannot be integrated in closed form; the logits must be conditioned on (P84 §2.2, P77b §1.1), and the remaining softmax expectation is nonpolynomial. |

**Failing steps:** none. **Corrected statement (engine assumption):** `KAPPA_PARTICLE_BIAS` says that with a sampled
readout Gram "the series is in K/N". The model shows instead a series in 1/N whose coefficients are affine in K
(exactly, at every N): κ_V = κ[1 + (a₁ + b₁K)/V + (a₂ + b₂K)/V² + …]. The K-linear part is exactly the readout Wishart
term. So K/N < ½ is neither necessary (after analytic integration, any K works) nor sufficient (at K/N = ½ the
relative bias is still about 0.6·E c²/μ² + O(1/V), and the residual after Richardson grows like K/V²).

## Engine changes

The branch heads are cl-kappa-exact-a (a165349) and claude/kappa-variance-reduction-qebpfi (f1388ee).

1. **Integrate the output readout analytically; do not sample it.** For an untied Gaussian readout used only at the
   output (`BP_LIKE_READOUT`), compute the readout expectation conditional on the hidden-particle tape in closed form:
   - **Fixed r₀, H₀:** use (10)–(11): traces of the V×V hidden kernel Q (normaliser projections included).
   - **Realised r(f):** condition on the logits (P84 §2.2 / P77b §1.1: G = (zzᵀ + W)/V with W Wishart(V−1) integrated
     exactly). Only the K-dim logit Gaussian z stays sampled.

   This removes the K-affine bias term and the (K−2)/V² variance term (68). It also removes the `_readout_ratio`
   refusal: K no longer enters the sampling. Arm (d) is otherwise unusable: relative κ bias ≈ 970 at V = 64,
   two-width residual ≈ 8.6κ, unbiased raw estimator s.d. ≈ 6 per replica.
2. **Compute the hidden LLN statistics (normalisers q∞, t∞) exactly** from the deterministic kernel recursion
   (cl-kappa-exact-a). Substitute the known zero means (E ρh = 0), then estimate the remaining polynomial in particle
   means by distinct-index U-statistics (112): unbiased at every V ≥ 2, with no V-extrapolation. Empirical normalisers
   inside a U-statistic are biased (+68% at V = 4 in the test).
3. **Where an empirical normaliser has to stay** (no exact recursion): keep the three-width estimate (V/2, V, 2V,
   eq. (84)/(74)) as the variance branch does. Its remainder is O(V⁻³), with K-free coefficients once (1) is done. The
   bound |r(2V)| ≤ |c₂|/(4V²) stays a stated, underived assumption (follow-up Q3).
4. **Delete from cl-kappa-exact-a the use of |κ_V − κ_{2V}| as the bias bound of κ_{2V}** (`abs(k_v - kappa)`,
   "exact for an O(1/V) bias"). The two are equal at leading order, so it bounds the bias only by the sign of κ₁κ₂
   ((86)–(88); the observed ratio is 1.03–1.14).
5. **Restate `KAPPA_PARTICLE_BIAS`:** the series is in 1/N, its coefficients affine in K, and the K-term is exactly
   tr(H)·tr(QQᵀ)/N², the readout Wishart term.
6. **Refuse:**
   - κ as E[B̂/Â] (it is E b/E a, as the engine already does);
   - κ* = A/(K−1)-type shortcuts outside the single-example fixed-r₀ case;
   - integer-power V-extrapolation of sign groups whose population margin is not certified ≫ σ/√V. There E sign has
     a V^{−1/2} term (coefficient −γφ(t)(1−t²)/3), Richardson does not raise its order, and at zero margin the
     curvature limit needs E[S²], not sign(0) (§8.5).
7. **Test fixtures (exact closed forms):**
   - P84 κ_V = κ∞[1 + (K − φ₁/K)/V + c₂/V²] for the matched-W_o model with V particles. Tests the particle path,
     including the exact K/V term.
   - P86 (20)–(21), α₁, β₁ for the tanh–RMSNorm toy.
   - P84 §4.2 zero-logit sign formulas.

## Lean candidates (each tied to an engine computation)

1. `gaussian_readout_contraction`: P86 (9)–(11) and P84 E[WJW] = m(m−1)J + (m−1)tr(J)I. Finite Isserlis identities;
   ties to the analytic readout integration (change 1).
2. `ustat_unbiased_deg2` + Hoeffding variance (60), (113) for d = 2. Ties to the U-statistic estimator (change 2).
3. `richardson_weights`: the (83), (84), (74) weight and remainder sums, and the (85)–(88) criterion as an inequality
   lemma. Ties to `_particle` in kappa.py and to the removal in change 4.
4. `target_average_outer` and `gain_floor`: P84 §3.1, (1/K)Σ_j(p−e_j)(p−e_j)ᵀ = (p−p₀)(p−p₀)ᵀ + P/K, hence
   E a ≥ a∞. Ties to the ratio's denominator certification.
5. `softmax_directional_deriv_bound`: P84 §2.6, |p_i⁽ⁿ⁾| ≤ p_i n!2ⁿUⁿ. Ties to `KAPPA_STEP_EXPANSION`'s reach
   constants.
6. `polynomial_expectation_obstruction`: P86 §9.2. Ties to the rule that normalisers must be exact for an unbiased
   path.
7. `cantelli_sign_bound` (95). Ties to the sign-margin refusal.

## Follow-up prompts for gpt-6-pro

Each is for a new chat. They are listed in dependency order (Q2 needs Q1); Q3–Q5 stand alone.

**Q1: exact readout integration with a realised residual.**
- **Setting.** Fix a V×V real matrix Q and vectors h_H, h_T ∈ ℝ^V; they are deterministic, standing for a hidden
  particle tape. R ∈ ℝ^{K×V} has i.i.d. N(0, 1/V²) entries. The logits are f_H = R h_H and f_T = R h_T. Let
  r(f) = softmax(f) − e_y and H(f) = diag(p) − ppᵀ. The tangent is ḟ = −λ V R Q Rᵀ r(f_T), with a = −r(f_H)ᵀḟ and
  b = ḟᵀ H(f_H) ḟ.
- **Prove** exact formulas for E[a] and E[b] as expectations over the 2K-dimensional Gaussian (f_H, f_T) alone, with
  every other Gaussian degree of freedom integrated in closed form. Use the conditioning R = (conditional mean given
  f_H, f_T) + R̃·Π, with Π the projector orthogonal to span(h_H, h_T).
- Give the closed-form coefficients as traces of Q, Π and their products. State the cost in V and K.
- Check the case h_H = h_T, Q = I/V, which must reduce to E[rᵀGr] = A(v) + J(v)/V and
  E[rᵀGHGr] = B + D₁/V + D₂/V² with G = (zzᵀ + W)/V, W ~ Wishart(V−1, I_K).
- Label each claim proved, heuristic or numerical.

**Q2: the finite-V bias after exact readout integration.**
- **Setting.** Particles w_i ~ N(0, I/d₀) are i.i.d., with h_i(x) = tanh(w_i·x) at two fixed inputs x_T, x_H. The
  normalisers q∞(x) = ε + E tanh²(w·x) are exact (not empirical). The hidden kernel is Q = diag(c_i)/V with
  c_i = (1 − h_i(x_H)²)(1 − h_i(x_T)²). The readout is Gaussian and integrated exactly as in this formula: write
  E_R[a | w] = 𝒜(w) and E_R[b | w] = ℬ(w), the expectations over the conditioned logits of the realised-residual
  quantities, with R ∈ ℝ^{K×V} i.i.d. N(0, 1/V²), f = R h/√q∞, a = −r(f_H)ᵀḟ, b = ḟᵀH(f_H)ḟ.
- **Prove** E 𝒜 = A + A₁/V + O(V⁻²) and E ℬ = B + B₁/V + O(V⁻²) with A₁, B₁ explicit. Prove that the remainder
  constants are bounded uniformly in K, or give a counterexample.
- Decide whether an estimator of B unbiased at every V exists. The softmax is nonpolynomial in the logit Gaussian
  (whose variance is (1/V)Σh_i²/q∞), so a U-statistic may not suffice. If none exists, give the smallest-bias
  construction from one draw of V particles.
- Label each claim proved, heuristic or numerical.

**Q3: a checkable bound on the three-width Richardson remainder.**
- **Setting.** T_V = F(Z̄_V), where Z̄_V is the mean of V i.i.d. bounded vectors in [−1, 1]^p, and F is analytic on a
  complex polydisc of radius r around θ = EZ with |F| ≤ M there.
- **Prove** explicit bounds |c_k| ≤ C(p, r, M)·ρ^k·g(k) for the coefficients of E T_V ~ Σ_k c_k V^{−k}, with g
  explicit (for example k!). Give the V beyond which the remainder of (T_{V/2}, T_V, T_{2V}) three-width
  extrapolation is at most the estimable term |c₂|/(4V²).
- Give a counterexample showing that the estimable term alone can underestimate the remainder at every V when the
  analyticity radius shrinks.
- Label each claim proved, heuristic or numerical.

**Q4: the bias of a sign-descent κ estimator near zero margin.**
- **Setting.** G_i ∈ ℝ^D (i = 1..V) are i.i.d. with mean g ∈ ℝ^D, and their coordinates have smooth densities. The step
  is u = sign(Ḡ_V). For fixed vectors and matrices, let a_V = E[ℓᵀu] and b_V = E[uᵀMu]. Suppose the population means
  g_j have a density φ_g near 0 across coordinates (a mean-field family, D → ∞).
- **Give** the leading finite-V terms of a_V and b_V: show whether they are of order V^{−1/2} with coefficients set
  by φ_g(0) and the coordinate variances, and whether they cancel in κ_V = b_V/a_V.
- Give the correct extrapolation rule in V, or prove that none in powers of V^{−1/2} exists.
- Label each claim proved, heuristic or numerical.

**Q5: the general-K sign-descent expansion in the matched-W_o model.**
- **Setting.** h = x + αW_o y and f = Rh, with ‖x‖²/m = C_x, W_o i.i.d. N(0, σ_o²/m) and R i.i.d. N(0, 1/m²). The
  target class is deterministic and the loss is cross-entropy. One sign-descent step on W_o with learning rate η/m.
  Declare the statistics S_y = ‖y‖₁/m and Q = ‖y‖²/m.
- **Using** the exact conditional rule E[a_s | h, f, y] and E[b_s | h, f, y] (the Gaussian projection given
  Zu = mf/‖h‖), give E a_s and E b_s to O(1/m), with explicit O(m⁻²) remainders, for general K and nonzero logits.
  Coefficients should be explicit in K, C_x, α²σ_o² and joint moments of (S_y, Q).
- Label each claim proved, heuristic or numerical.
