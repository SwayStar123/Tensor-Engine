# Referee report — P450 round 2, R2-G (`round2/G_misc.md`)

Referee scripts: `P450/scripts/round2/ref_g/` (`onset_check.py`, `onset_random.py`, `built_check.py`, `muon_check.py`,
`muon_config.py`, `lion_check.py`, `lion_theta_fast.py`; outputs `*.out`, `theta_*.npy`). Every number below marked
"referee" was computed by these scripts. The author's scripts were rerun (`built_share.py`, `muon_mp.py`; `onset_lp.py` and
`lion_dead_vector.py` were replaced by independent implementations that reproduce their numbers).

Overall: items 1 and 2 are sound and well supported; item 4's mathematics is correct and its numerics reproduce, but
the verdict overclaims class (iii). Three MUST-FIX items: item 3's "reads reduce to finitely many field moments"
(false beyond multilinear reads), item 4's "(iii)/(iv) realised" (only (iv) is), and item 6's hypothesis (T), discharged
by a round-1 theorem whose SGD-only hypothesis excludes this case and left out of the verdict table.

---

## Item 1 — T3 Conjecture 5.4, Theorem 1.1, Cor 1.2, Prop 1.3

**OK — refutation.** Both counterexamples check out exactly, independently of the author's integrator.
- (a) A = [[0,3],[1,2]], d = (1,10): α = (½,½) > 0, irreducible, min d/α = 2. Exact LP certificate (rational arithmetic):
  primal δ = d gives (A−I)d = (29, 11), so σ ≥ 11. Dual y = e₂ gives w = (1,1) and Σd_iw_i⁺ = 11, so σ* = 11 exactly.
  The ODE has the conserved quantity x₁² − x₂² (d/dt of both is 2x₁x₂³), which gives the exact closed form
  T = x₁(0)/(c²x₂(0)) − ½/(c²√(¼ − c²)), with c² = n⁻² − n⁻²⁰. Referee: T/n¹¹ = 0.999999998979 (n = 10), 1.000000000000
  (n = 10², 10³). The referee's own integrator (arc-length reparametrised DOP853 in log x) agrees. Prop 5.1 alone already
  refutes the conjecture (κ₁ = 11 > 2). The conjecture predicts n², the truth is n¹¹.
- (b) Zero-diagonal A = [[0,0,2],[1,0,2],[0,1,0]], d = (1,10,10): irreducible (cycle 1←3←2←1), α = (1,2,1). Exact
  certificate: δ = (1,10,19/3) gives (A−I)δ = (35/3, 11/3, 11/3); y = (0,⅓,⅔) gives w = (⅓,⅓,0) and dual value 11/3.
  So σ* = 11/3 exactly. Referee integrator: T/n^{11/3} = 3.20586, 3.21019, 3.21020, 3.21020 (n = 10…10⁴), slopes
  3.6673, 3.6667, 3.6667. The limit constant is the blow-up time of X₂′ = X₃², X₃′ = X₂ from (1, 0):
  ∫₀^∞(1 + ⅔x³)^{−½}dx = (3/2)^{1/3}Γ(⅓)Γ(⅙)/(3√π) = 3.210196. This matches the author's 3.2102 and confirms the
  mechanism stated in the answer.

**OK — Theorem 1.1 (c·n^{σ*} ≤ T ≤ C·n^{σ*} log n).** Every step checks.
- LP duality: correct.
- Lower-bound bootstrap: correct. C_B uses η < 1, and the case δ*_i = 0 is handled.
- Upper bound: u̇_i = c_i e^{((A−I)u)_i}. Jensen with y ∈ Δ, wᵀu ≥ Σw_i⁺u_i because u < 0, and dual optimality
  Σd_iw_i⁺ = σ*. All correct.
- Euler version: log(1 + βe^v) is convex (softplus), so the same argument works.
- Consistency bounds max(s, κ₁) ≤ σ* ≤ max d/α: correct.

Stress test (`onset_random.py`): 60 random A ∈ {0..3}^{N×N}, N ∈ {2,3}, d ∈ {1,2,3}^N, including reducible A and A with
α ≯ 0. In every case T/n^{σ*} stays bounded below and T/(n^{σ*} ln n) bounded above over n = 10²…10⁴. Many instances
attain the log, e.g. A = [[1,0],[2,2]], d = (1,1), σ* = 0: T/ln n = 0.849, 0.900, 0.925 at n = 10², 10³, 10⁴.

**OK — Cor 1.2.** αᵀw = 1, d_i ≥ sα_i, and equality iff w⁻ = 0 with supp w⁺ ⊆ I*. Also correct:
- the row-of-(A−I)⁻¹ reformulation;
- the 2×2 zero-diagonal case ((A−I)⁻¹ = [[1,a₁₂],[a₂₁,1]]/(a₁₂a₂₁−1));
- the single-cycle case ((I−A)(I+…+A^{m−1}) = (1−Π)I).

**OK — (c) attains the log.** Same conservation law, T = (asinh(c/x₂(0)) − asinh(c/X))/c. Referee: T/(n ln n) =
9.1462, 9.1001, 9.0752, 9.0602, 9.0502 (n = 10²…10⁶). This is 9 + ln 2/ln n + o(1), exactly the author's numbers.

**SHOULD-FIX — Prop 1.3 hypothesis list.**
1. "σ* = s" is *implied* by the other hypotheses. The closure hypothesis gives T ≤ Cn^s, Thm 1.1 gives T ≥ cn^{σ*}, so
   σ* ≤ s, and σ* ≥ s always. Drop it, or mark it redundant: the hypotheses must be necessary or for convenience.
2. α > 0 is used (the rescaling τ^α and Prop 5.2's min-argument) but not listed. State it.

The proof itself is correct:
- the rescaling y(u) = τ^αx(τu) maps the ODE to itself;
- Kamke comparison with the locally Lipschitz minorant ż = c₋z^A;
- positivity of z along the closure order;
- blow-up of z by Prop 5.2's min-argument.

**SHOULD-FIX — Ex 1.4(d) constants.**
- U* is 2.204879 = 2^{1/4}Γ(¼)²/(4√π) (the conserved y₁² − y₂⁴/2 = 1 gives U* = ∫₀^∞(1 + y⁴/2)^{−½}dy), not 2.20476.
  The author's solve_ivp stops at y₁ = 10⁸, which drops the tail √2/y₂ ≈ 1.2·10⁻⁴.
- With the correct U*, the referee's integrator gives T − U*n^{½} = −2.8375, −2.8294, −2.8285, −2.8284, −2.8284 at
  n = 10²…10⁶. The offset is a constant ≈ −2.8284 (numerically −2√2). The author's "−2.74 at 10⁶" is an artefact of the
  truncated U*.
- The conclusion (exponent ½, the excess slopes are an O(n^{−½}) offset effect) is unchanged. Referee slopes:
  0.5418, 0.5124, 0.5038, 0.5012, identical to the author's.

**SHOULD-FIX (wording) — Ex 1.4(a).** "T = n¹¹ exactly (= 1/(x₁(0)x₂(0)))" is the leading term. The exact closed form
is above (T = n¹¹(1 − n⁻¹⁸)⁻¹ − n²(1 + O(n⁻²))). Quote it.

**SHOULD-FIX (minor) — the model's c_i(t,x).** The model allows "measurable" c_i(t, x), but measurability in x does
not give existence of solutions. Say "for any absolutely continuous solution" or require c continuous in x. Every
proof uses only the bounds c₋ ≤ c_i ≤ c₊.

**OK — Prop 5.2 check.** The author's re-verification is correct, including the min-argument
d/dt x_i^{1/α_i} ≥ (c₋/α_i)m².

---

## Item 2 — W₀·Δx_built liveness

**OK — Theorem 2.1(a), exact decomposition.** ĝᵀW₀ and (I − ĝĝᵀ)W₀ are independent for Gaussian W₀ and ĝ independent
of W₀, and b depends only on (a, ζ). Referee check: ‖W₀b‖² − ⟨a,b⟩² − ‖W_⊥b‖² vanishes to ≤ 5·10⁻¹⁶ relative.

**OK — (b) limits.** ‖W₀b‖²/‖b‖² = β²‖a‖² + χ²_{n_out−1}/n_in → β² + 1/κ, and Bai–Yin gives
‖W₀‖_op → 1 + κ^{−½}. Rerun of `built_share.py` reproduces the author's table digit for digit. The referee's
`built_check.py` (n_out = 512, independent g) gives ρ_op = 0.6997/0.7071, 0.7472/0.7454, 0.8279/0.8246,
0.8905/0.8958 (SGD, κ = 1, 4, 16, 64) and 0.6317/0.6397 … 0.7149/0.7179 (sign). β_ψ values are correct: 1, √(2/π),
and ½·0.7979/√½ = 0.5642 (relu-gated).

**OK — (c) coupling.** Correct:
- the column split along x̂₀ (W₀(I − x̂₀x̂₀ᵀ) is independent of W₀x̂₀, hence of ĝ);
- the bound |r| ≤ ‖y₀‖/‖x₀‖;
- ‖W₀b‖ ≥ |⟨a,b⟩|.

Under a stronger coupling than the author's (g = tanh(3W₀x₀) + 0.3·noise), ρ_op deviates from the independent-case
formula by up to 0.08 at κ = 1 (0.7865 vs 0.7071). The lower bounds still hold (0.67 ≥ ½ for SGD). So "the coupled
runs stay within 0.05" holds only for the author's coupling. Under coupling only the lower bounds are claimed, and that
is right.

**SHOULD-FIX — the statistic.** The answer switches from the problem's §2.3 statistic to ρ_op without saying why.
- For S = W₀b, §2.3 gives ρ = rms(W₀b)/(n_in·rms(W₀)·rms(b)) = ‖W₀b‖/(√n_out‖b‖) ≈ ρ_op(1 + κ^{−½})/√n_out. This
  → 0 for *every* b when n_out → ∞ (referee: 0.062 → 0.035 at n_out = 512). It is T1c C3's vacuity and cannot detect
  liveness.
- The engine's quantity is the gain exponent: `rules.propagation_gain` reads the built part with the coherent gain
  ‖W‖_op·√(fi/fo), i.e. √κ in rms units. "Coherent gain attained up to a constant" is exactly
  gain/√κ = √(β² + 1/κ) ≍ 1, i.e. ρ_op bounded below. So ρ_op (equivalently gain/√κ) is the right statistic for the
  engine.

Add these two sentences.

**OK — engine claim.** `assumptions.Propagation` reads share 0 as "the whole change is built"; its docstring calls this
"the worst case". `rules.propagation_gain` returns max(CLT + |dx|, coherent + |built|), which for share 0 is the coherent
exponent (fan_in − fan_out/2 at entry scale 1). The theorem's gain √(κβ² + 1) ≍ √κ whenever β_ψ > 0, so the engine's
exponent is attained, not just an upper bound, in the stated scope (first upstream update, batch 1, one consumer).
"Exact in exponent" is correct as scoped.

**SHOULD-FIX — verdict-table wording.**
- "Bounded below uniformly in κ ≥ 1" holds in the independent case and for SGD under coupling.
- For sign under coupling, (c) gives it only for κ ≥ κ₀(rms y₀/rms x₀).
- The "m independent consumers ⇒ share ≍ m^{−½}" sentence is an unproved remark. It is elementary, but label it.

---

## Item 3 — Muon τ* = 0 from a dead vector

**OK — (i) exact reduction.** This is P448's polynomial identity applied to Ã. It needs no property of Ã.

**OK (math) / SHOULD-FIX (numbers) — (ii) descent cosine.**
- The cosine identity −Σσ_ip_K(σ_i)/‖p_K(σ)‖ and the uniform bound min(p_K/x)/max(p_K/x) are correct. Referee:
  0.203513 (K = 1), 0.00143632 (K = 5).
- But the "exact minima" c_{5,4} = 0.3436 and c_{5,8} = 0.2681 are **wrong**: Nelder–Mead missed the minimiser.
  Explicit spectra give smaller cosines (`muon_config.py`):
  - r = 4: one σ = 0.999975 and three σ = 0.004062 give cos = 0.32386;
  - r = 8: one σ = 0.999944 and seven σ = 0.004001 give 0.22435;
  - r = 16: 0.16323.
- c_{5,2} = 0.50476 (2·10⁶-point grid) and c_{5,3} = 0.38437 are confirmed.
- The author's own script also prints r = 16 → 0.3180 > r = 8 → 0.2681, which is impossible: c_{K,r} is nonincreasing
  in r, since a padded spectrum with tiny entries approximates any lower-rank one.
- Replace with "c_{5,4} ≤ 0.3239, c_{5,8} ≤ 0.2244 (attained by one large and r − 1 equal small singular values;
  global minimality not proved)". Drop "exact".
- The verdict (c_{K,r} > 0 uniformly) is unaffected.

**MUST-FIX — (iii) and the Decision overclaim.**
1. "The reads converge in law **iff** these converge jointly" is false in the "only if" direction. A continuous image
   can converge without its arguments converging. Only "if" is proved.
2. "Every read of ΔW (ΔW·x, its transpose, later Moments) is a continuous function of finitely many quantities" holds
   only for *multilinear* reads: Moments polynomial in ΔW contracted with program vectors.
   - ΔW·x = −λÃQ′Bᵀx/n is an O(1)-entry *vector* equal to the fluctuation field Ã times a finite coefficient vector.
   - Any later Nonlin read of it, e.g. φ(h + ΔW·x) or a kink at the next step, depends on the joint empirical law of
     the rows (Ã_α, program rows_α). That is an infinite-dimensional random object, not finitely many field moments.
   - For the T1a Ex 6.4 field ã_α = G_n(r_α) this empirical law converges to the *random* law of (R, G(R)) given G.
   - The author's own item 4 is a case where such a read has a random limit not determined by finitely many moments.
3. Hence "What stays open is only the joint law of those moments for trained fields" is wrong. What stays open is the
   vector-level CLT (the joint row law of the field with the program), exactly T1b's open statement.

Corrected verdict for (iii): PROVED for multilinear reads (moments of ΔW against program vectors), whose limits in law
follow from the joint law of G̃, ÃᵀV/n, C, G_B, BᵀV/n with τ̃ > 0. Nonlinear continuations of ΔW·x: OPEN (vector-level
CLT).

**OK — (iv) MP picture.**
- ‖NS_K(M̂) − a^KM̂‖_F ≤ C_Kσ_max² is correct.
- Referee recomputation from the closed-form quarter-circle CDF: Frobenius cos = 0.8465, 0.8263, 0.9600, 0.9995
  (n = 10³…10⁶), relative distance 0.9502, 0.8567, 0.4551, 0.06438; spectral cos → 0.8468. a^K = 484.876,
  a^{2K} = 2.35·10⁵.
- Note: B ∝ n is outside the fixed-batch scope. This is a remark, not part of the dead-vector question.

---

## Item 4 — T1a.6: Lion training realisation

**OK — the algebra (Thm 4.1(a)).** The exact formula √n·g²_α = −η_V s_αH_n(ρ_{n,α}) was checked against a dense
brute-force Lion run (n = 400): maximum error 1.2·10⁻¹⁵. The referee's low-rank implementation (V never stored; every
Lion argument is a sum of rank-one terms) matches the dense run to 10⁻¹⁶ at n = 400 and n = 1500. f¹ =
γ√(2/π)(η_v + η_V(1+λ)/√(2π)) = 0.39046 is confirmed in closed form (row MC 0.38942).

**OK — (b) limit in law.**
- Donsker by bracketing in the S-angle: fine.
- Given (x₁, x₂), H_n is *exactly* Gaussian in x₃. This would shorten the small-ball step; Berry–Esseen is not even
  needed.
- Leave-one/two-out: H^{(α)} is independent of R_α because row α's own column is removed. The flip-fraction bound and
  the pairwise decorrelation through Θ(h) = E_RF(R,h) are correct.
- Continuity of Θ at a.s. every H: correct.

**OK — (c) Var Θ(H) > 0.**
- The arcsin/Schur lower bound and the reduction q ≡ 0 ⇒ E[w̃|ρ] = 0 a.e. (both angle half-ranges) are correct.
- The ρ → +∞ asymptotics (two row types, densities 1/λ : 1, v₂² ∈ {0, 4η_v²}) are correct.
- **SHOULD-FIX:** "P₁ > ½ (positive conditional mean)" is a wrong reason: a positive mean does not give probability
  > ½. The claim is true for another reason. Given X₁ > 0, the argument is (a + bγ)X₁ + bc + b√(1−γ²)Z with a, b, c,
  γ > 0 and Z ~ N(0,1) independent and symmetric. It is > 0 whenever Z ≥ 0, so P₁ ≥ ½ + P(Z < 0, argument > 0) > ½.

**OK — (d) infinite rank.** The term E[sgn Y_ρ sgn Y_ρ′] = 1 − 2|ϑ − ϑ′|/π makes C of infinite rank. Referee: 1164
eigenvalues > 10⁻³ on a 3000-point grid; min Var H = 1.3339 (claim inf = 4/3).

**Numbers, independently recomputed.**
- Limit law (`lion_check.py limit`): mean 0.9530 (row MC, 4·10⁶ rows; closed form E v₂²(1+λ²)/2).
- Exact sd **0.1512** from the arcsin identity Var = ((1−λ²)/2)²(2/π)BᵀarcSin(Corr)B on a 3000-point angle grid, with
  no Monte Carlo over H. Author: 0.1497 (300 draws).
- First arcsin term alone: sd 0.0611 (author's bound 0.061).
- MC over H (4000 draws) gives a sharply bimodal core plus heavy tails:
  - two near-atoms in [0.90, 0.92) and [0.98, 1.00) (mass 0.40 and 0.36);
  - 8.7% of the mass outside [0.8, 1.1], spread over [0.19, 1.72];
  - quantiles 5/25/50/75/95% = 0.846, 0.911, 0.949, 0.995, 1.087.
  The core is essentially set by sgn H(±∞) = sgn(Z₀ ± Z₂), because most rows have |ρ| ≳ 3. The sd is dominated by
  the tails.
- Finite-n θ_n (`lion_check.py train` / `lion_theta_fast.py`). The tail fraction is the mass outside [0.8, 1.1]
  (limit 0.087).

  | n | seeds | sd | tail fraction | quantiles 5/25/50/75/95% |
  |---|---|---|---|---|
  | 1000 | 1000 | 0.170 | 0.124 | 0.800, 0.894, 0.948, 1.007, 1.148 |
  | 2000 | 300 | 0.149 | 0.077 | 0.824, 0.903, 0.950, 0.995, 1.092 |
  | 4000 | 400 | 0.168 | 0.083 | 0.834, 0.909, 0.952, 1.002, 1.094 |
  | 8000 | 120 | 0.143 | 0.067 | 0.851, 0.902, 0.976, 1.008, 1.049 |
  | 16000 | 200 | 0.122 | 0.060 | 0.865, 0.907, 0.940, 0.999, 1.038 |

  The finite-n law is the limit's two-mode core smeared by the O(n^{−½}) row-average noise (sd(v₂²)/√n ≈ 0.03 at
  n = 2000). Bimodality emerges at n = 8000. So "the θ_n sd does not shrink and matches 0.150" is correct.
- With heavy tails, a 24-seed sd is a poor statistic. At n = 16000, the referee's four batches gave sd 0.055 (12
  seeds), 0.101 (60), 0.062 (100) and 0.161 (100), depending on how many tail draws they caught. Report quantiles
  and the tail fraction. **SHOULD-FIX.**

**MUST-FIX — the verdict claims "classes (iii)/(iv)".**
- Thm 4.1 exhibits class (iv) only: a zero-limit vector read by a kink. Class (iii), a non-structural atom of a *live*
  vector (T1a Ex 6.5), is not exhibited.
- The table (row 4), the section title's scope paragraph ("Classes (iii)/(iv) are realised") and summary item 5 must say
  (iv).
- (iii) presumably follows by adding a live part on a row subset, as in Ex 6.5. That is not done: mark it OPEN, or
  prove it.

**SHOULD-FIX — scope statements.**
1. **Non-generic data.** The instance sits on the data subvariety ξ₃ ⊥ span(ξ₁, ξ₂). For ⟨ξ₁,ξ₃⟩ ≠ 0, V₁x₃ has the
   nonzero limit −η_V sign(χ⁰v₀)E[sgn X₁X₃], g² is live, and NA holds there. State it. It is natural for distinct
   tokens through a frozen Gaussian embedding, but it is a proper subvariety.
2. **Batch.** The program uses one *different* input per step (x₁, x₂, x₃). §2.1 speaks of k steps "on a fixed batch of
   B inputs". Say explicitly that this is minibatch 1 cycling through a fixed set of 3 inputs, which is a TP program of
   the same kind.
3. **What is random.**
   - The random limit is of a *read* (the gradient norm) that Lion's trajectory never uses. ψ′(g²) ∈ {λ, 1} does
     enter the step-2 V update, as the relative weight of ∇² against the momentum, but the referee's f³ = f(x₁) after
     three steps has sd 0.090, 0.062, 0.051, 0.036, 0.020 at n = 1000, 2000, 4000, 8000, 16000 (40/40/40/24/12 seeds).
     That is ≈ n^{−½}, so the trajectory scalar f³ is consistent with a deterministic limit.
   - "Under SGD with global-norm clipping, or any optimizer reading ‖∇‖ (Muon's τ), the random θ enters the trajectory
     at Θ(1)" is an unproved remark. It is plausible for clipping and for momentum-mixed Muon. Label it as such.
4. **"No finite regime variable exists".** This is not proved: (I) fails, but nothing excludes Θ(H) being a function of
   finitely many functionals of H. Given how closely Θ(H) is concentrated on sgn(Z₀ ± Z₂), either prove it or reword
   to "(I) fails; the fluctuation is infinite-rank".

**In scope?** Yes: Lion (no ε, so H_ε is vacuous), μP scalings (V lr η_V/n at zero init, readout lr Θ(1)), H-scale,
and even H_sym (v symmetric, f⁰ → 0). All scalar arguments have nonzero limits (χ⁰ → −y, χ¹ → f¹ − y = −0.6095,
χ² → −y). So this answers the problem's question "can NA fail with all scalar arguments nonzero?" for a training
program. That is the real content and it holds.

---

## Item 5 — Prop 2.4(b) realisation (OPEN)

**OK — Prop 5.1.** It is T1b Thm 2.1 with E_n = sign ξ_n, plus portmanteau for P(E_n = ±1), using 0-homogeneity for
F(u) = F(sign u). Correct but essentially a corollary; say so.

**SHOULD-FIX — the "Obstruction" paragraph.** The bullets are heuristic. The conclusion "'no program realises the bump'
is *equivalent* to AEC holding at ξ for the class" (repeated in summary item 6) is not proved:
- AEC ⇒ no bump is T1b Thm 2.3;
- the converse (an AEC failure yields a realising program) is not shown.

Reword to "AEC excludes it (T1b Thm 2.3); a realisation needs an AEC failure (heuristic)". The verdict OPEN stands.

**OK** — "Item 4 is vector-level and not a realisation of Prop 2.4(b)".

---

## Item 6 — attention total (Thm 6.1)

**OK — the core argument.**
1. Descent identity ⇒ {Φ = c} ⊆ {f_c = 0}, with f_c convex.
2. The convex zero-set dichotomy: the boundary of a convex set is null, else f_c ≡ 0 on an open set.
3. N is not affine on any open U ⊆ m + E′:
   - expectation of convex functions that is affine ⇒ a.e. term affine;
   - |zᵀξκ| is affine on U iff its form vanishes on E′ or has no zero in U;
   - the bad (z,κ) set is open and nonempty, via the rank-one span of ξ₀^⊥ ((e_i + e_j)(σ_je_i − σ_ie_j)ᵀ has
     ⟨ξ₀,·⟩ = 0) and dim E′ ≥ 2;
   - full support of (Z^x, κ) gives it positive mass.

   All correct. The RA-in-t clause (isolated zeros + Fubini) is correct.

**MUST-FIX — hypothesis (T) and its justification.**
- The verdict table lists the hypotheses as (D), (Z), Γ_K ≻ 0 and omits (T). Yet both conclusions need (T): the
  t → 0 statement, and the very definition of Ψ₁ as a σ(ξ^{<ℓ})-measurable first-order coefficient.
- "(T) holds for smooth φ by T3 Thm 1.1 applied at fixed ξ" misuses a round-1 result. T3 Thm 1.1 assumes (H-smooth)
  (iii), SGD-type updates, and states that this hypothesis is *necessary* ("sign / Adam at ε = 0 are discontinuous").
- After a sign-type step 1, the earlier layers' updates are outer sign kernels. These are t-independent directions, so
  S_t is the forward pass at θ₀ + tD. But the limit functions involve sign(Ẑ) factors whose joint covariance with the
  t-dependent Gaussians moves with t. That is outside T3's class 𝓕, which requires C^∞ H.

Corrected verdict: **PROVED conditional on (T)**, with (T) including "Ψ₁ is σ(ξ^{<ℓ})-measurable". That
measurability is currently asserted ("depends only on the earlier layers' update directions") but not proved: the
earlier layers' backward vectors pass through layer ℓ's score path at O(n^{−½}). (T) for sign-type step-1 programs is
OPEN. The first-order nonvanishing statement "P(Φ(ξ^ℓ) + c(ξ^{<ℓ}) = 0) = 0 for every measurable c" is unconditional
given (D), (Z): state it in that form.

**SHOULD-FIX.** "(D)'s rank condition cannot be dropped in general" is asserted without an example (common rules:
necessity needs an example). Give one: rank 1 with m = 0 and an atom of Ψ₁ at −Φ(e). Otherwise mark it "not shown".

---

## Item 7 — mixed Adam (Prop 7.1)

**OK.**
- (a) Q₀(x, 0) = (a₀/√b₀) sign x by 0-homogeneity (β₂ > 0), with a₀ = β₁/(1+β₁), b₀ = β₂/(1+β₂) under T1b's
  convention. It reduces to a step-1-type scalar germ, covered by T1b Thm 2.1/4.2 under their hypotheses.
- (b1) and (b2) are correctly OPEN.

The phrase "Item 4 shows such fields arise in training, so the limit can be random" is fine as motivation, but item 4
is Lion and a single kink, not Adam's two-sided Q₀. The verdict "no Adam instance (OPEN)" is right.

---

## Corrected verdicts

| # | Item | Author | Corrected |
|---|---|---|---|
| 1 | T3 Conj 5.4 | REFUTED; Thm 1.1, Cor 1.2, Prop 1.3 PROVED | **Agree.** Fix: Prop 1.3's σ* = s is redundant, α > 0 must be listed; U* = 2.204879 and offset −2.8284; exact closed form in (a) |
| 2 | W₀·Δx_built | PROVED live | **Agree** (independent g: exact limits; coupled: lower bounds, for sign only κ ≥ κ₀). Add why ρ_op, not §2.3's ρ, is the engine's statistic. Engine share 0 attained in exponent: confirmed against `assumptions.Propagation` / `rules.propagation_gain` |
| 3 | Muon dead vector | PROVED | (i), (ii), (iv) **PROVED** (fix c_{5,4} ≤ 0.3239, c_{5,8} ≤ 0.2244, not minima). (iii) **PROVED only for multilinear reads** ("if", not "iff"). Nonlinear continuations of ΔW·x need the vector-level row law of the field: **OPEN**, not "finitely many moments" |
| 4 | T1a.6 realisation | PROVED: (iii)/(iv) | **Class (iv) PROVED** (Lion, zero-init V, ξ₃ ⊥ ξ₁, ξ₂; random limit of the step-2 gradient-norm Moment, exact limit sd 0.1512). **Class (iii): not exhibited (OPEN).** f³ appears deterministic (sd ∝ n^{−½}) |
| 5 | Prop 2.4(b) | OPEN | **OPEN**; Prop 5.1 fine (corollary of T1b Thm 2.1); "equivalent to AEC" downgraded to heuristic |
| 6 | Attention total | PROVED (first order, t → 0) | **PROVED conditional on (T)** (incl. Ψ₁ σ(ξ^{<ℓ})-measurable); (T) for sign-type programs OPEN (T3 Thm 1.1 does not apply). "Φ + c ≠ 0 a.s. for every σ(ξ^{<ℓ})-measurable c" is unconditional under (D), (Z) |
| 7 | Mixed Adam | Reduced | **Agree** |
