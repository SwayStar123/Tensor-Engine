# Referee report: P450 round 2, A (`round2/A_MB.md`): removing (MB)

My scripts and outputs are in `P450/scripts/round2/ref_a/`:
- `ref_exact.py` → `exact_ref.txt`: an independent exact-law sampler. z is drawn through its support (a binomial count,
  then truncated normals). It runs four threshold modes: t = √log n, the Moment-feedback variant (vi), and fixed t = 1
  and t = 2.5.
- `ref_direct.py` → `direct_ref.txt`: the literal (vi) program with an n×n Gaussian W.
- `ref_asym.py` → `asym_ref.txt`: the leading term c^qμ_q. μ_k comes from the closed-form tail recursion, not from
  quadrature. Thresholds t² = log n and t² = ½log n.
- `ref_gc.py` → `gc_ref.txt`: a Monte Carlo check of Lemma GC on an adaptive two-sided program.
- `ref_gamma1.py` → `gamma1_ref.txt`: Prop R with γ = 1.

I reran all of the author's outputs in independent code. They agree, with one exception noted at S1.

**Overall.** No must-fix item. Every PROVED claim checks out: Prop R (both variants), Lemma GC, Prop T, Theorem M,
Cor M.1–M.3, Theorem C′, and the PL statement taken from the given §3.1(c). The task's main worry does not hold up,
and the reason is in item 1. The SHOULD-FIX items concern the scope of §7, one heuristic inequality, one numeric claim,
and citations.

---

## 1. Prop R: is Π_R a legitimate 𝒦-program?

**OK: (K2) holds in the base variant.**
- T1a Def 1.1 puts the n-dependence in the kernel family itself: Ψ(n, x, s, c) on 𝒩 = ℕ ∪ {∞}. The Adam kernel
  Q_{ε̃_n} with ε̃_n → 0 is built the same way. So t_n is not a scalar of the program, and no c̊ is involved.
- (K2) asks for continuity of Ψ at (∞, u), with ψ_∞ ≡ 0. Take (n_k, u_k) → (∞, u). If n_k is finite,
  relu(u_k − t_{n_k}) = 0 as soon as t_{n_k} > sup_k u_k. If n_k = ∞, the value is 0 anyway. So (K2) holds with D = ∅.
- (K1) holds with p = 1 (|ψ_n(u)| ≤ |u|).
- The problem's own form also holds: locally uniform convergence to the continuous limit 0, with no discontinuity set.
- The objection "t_n → ∞ is not a scalar converging to a finite c̊" does not apply: t_n is not a scalar. It would apply
  only if someone rewrote the kernel as relu(u − c) with a program scalar c_n = t_n, and the author does not do that.

**OK: the variant that matters, (vi), is legitimate.** I checked it hardest.
- The kernel is ψ(u; θ′) = relu(u − τ(θ′)), with τ(θ′) = (log⁺(1/|θ′|))^½ and ψ(u; 0) = 0.
- It does not depend on n.
- It is jointly continuous on ℝ². If (u_k, θ_k) → (u, 0) with θ_k ≠ 0, then τ(θ_k) → ∞ while u_k stays bounded, so
  ψ = 0 eventually. Away from θ′ = 0, τ is continuous; it equals 0 for |θ′| ≥ 1.
- It has linear growth: 0 ≤ ψ ≤ |u|.
- It is fed the scalar θ′_n = (1/n)Σu″, which converges to the finite c̊ = 0.
- So (NA_𝒦) holds with D = ∅. There is no Scalar instruction, and the hypotheses of Theorem M other than (SR) hold
  ((K1^loc) and local boundedness).
- (K2) asks only for continuity at c̊, with no modulus. The log-type singularity of τ at 0 turns the n^{−½} fluctuation
  of θ′ into a threshold t² = ½log n − log|N| (N ~ N(0, 1)), and that threshold goes to the tail.
- This is the precise sense in which "the scalar converges to a finite c̊" holds and still does not help.
- **Fixed thresholds without feedback do not fail.** At t = 1 and t = 2.5, with no feedback, every moment converges
  (table below). The author never claims otherwise: §5 correctly marks training-program (SR) failures as OPEN.

**Blow-up mechanism.** I checked every step of (iii)–(iv).
- *Decomposition.* g = c_n z + P^⊥Wx, with c_n = ⟨v, x⟩/|z|².
- *Conditional law.* Given z, the parts ẑᵀw_j and P^⊥w_j are independent, so ξ | (z, u′, v) ~ N(0, ‖x‖₂²P^⊥ per
  coordinate).
- *Law of v.* v | z ~ N(0, s_n² I).
- *Laplace and Chebyshev for μ_k.* The relative variance is ≍ t/(nφ(t)).
- *CE1.* c_n = m_{1+γ}s_n^{γ−1}(1 + o_P(1)).
- *CE2.* The identity sign(a+v) − sign(a) = 2 sign(v)1[F] holds, and P(F | v) = h(|v|) = Φ(|v|^{1/m}) − ½. The mean
  and variance of S₂ are as stated, with relative variance O(1/(ns_n^{1/m})). S₁/|z|² = O_P(1/(√n s_n)) = o(c_n).
- *Lower bound.* 2^{1−q}|c|^q‖z‖_q^q − ‖ξ‖_q^q ≍ φ^{1−q(1−β)/2}t^{3q(1−β)/2−q−1} → ∞ iff q(1−β) > 2.
  - CE2 with m = 3: q ≥ 4.
  - "Every q > 2 fails for some program": let γ → 0 (CE1) or m → ∞ (CE2).
- *(vi).* t² = ½log n + O_P(1), so nφ(t)/t³ ≍ n^{3/4}(log n)^{−3/2}|N|^{½} → ∞ in probability. The blow-up exponent
  becomes n^{(q(1−β)/2−1)/4}.
  - For CE2 at q = 4 this is only ~n^{1/12}/t. The proof is still valid; see S5.
- *Tier 1 survives.* ‖g‖₂² = c²s² + ‖ξ‖₂² → E(Z^g)². This is consistent with T1a Thm C, which is a necessary sanity
  check.

**Numerics.** All values are medians over 20 seeds, from my independent sampler.

| mode | n | CE2 m₄ | CE2 m₆ | CE1 m₆ |
|---|---|---|---|---|
| t = √log n | 10³ / 10⁵ / 10⁷ | 3.60 / 5.35 / 9.39 | 23.9 / 564 / 1.18·10⁴ | 295 / 2.85·10⁴ / 9.31·10⁵ |
| (vi) feedback | 10³ / 10⁵ / 10⁷ | 4.24 / 4.73 / 5.24 | 31.5 / 124 / 359 | 208 / 1934 / 1.05·10⁴ |
| t = 1 fixed | 10³ / 10⁵ / 10⁷ | 4.46 / 4.54 / 4.54 | 31.9 / 34.5 / 35.0 | 50.4 / 67.6 / 68.3 |
| t = 2.5 fixed | 10³ / 10⁵ / 10⁷ | 3.52 / 4.69 / 4.76 | 25.6 / 115 / 141 | 330 / 1858 / 2295 |

- The first row matches the author's `exact.txt` within seed noise.
- Leading term (`asym_ref.txt`). For the base threshold, c⁶μ₆ = 146, 1.59·10⁴ and 4.25·10¹⁰ at n = 10³, 10⁷ and 10²⁰.
  This reproduces `asym.txt` exactly, from a different μ_k routine.
- For (vi), CE2 c⁴μ₄ = 0.95, 1.98, 19.2 and 4.4·10³ at n = 10³, 10⁷, 10²⁰ and 10⁵⁰.
- c_n/(κs_n^{β−1}) = 0.982 at n = 10³ and 1.0000 from n = 10²⁰ on.
- Direct n×n run of (vi) (n ≤ 8000):
  - |cos(ξ, z)| ≤ 2·10⁻¹⁶, so ξ ⊥ z exactly.
  - (1/n)Σξ⁶ / (15‖x‖₂⁶) lies in 0.93–1.03, so ξ is Gaussian as claimed.
  - CE1 m₆ grows from 205 to 490.
  - CE2 is not yet distinguishable from the t = 1 control at these n, where t ≈ 2.
- γ = 1: m₂, m₄, m₆ → 0 (m₆ = 9.5·10⁻⁵, 1.4·10⁻⁵, 1.1·10⁻⁶ at n = 10³, 10⁵, 10⁷). So "(SR) is not necessary" is
  confirmed.

## 2. Lemma GC and Prop T

**OK: Lemma GC is correct and standard.**
- It is the adaptive Gaussian conditioning lemma used in AMP and Tensor Programs, in orthonormal form. From memory,
  unchecked: Bolthausen 2014; Bayati–Montanari 2011, Lemma 1; the rectangular case in Javanmard–Montanari 2013. The
  author cites only the repository. See S10.
- *Induction step.* WQQᵀx is a combination of earlier right answers and PPᵀWr of earlier left answers, so the only new
  information is B_{t−1}r. P^⊥Gq and P^⊥G(Q^⊥ − qqᵀ) are independent.
- *Other matrices.* Putting the other matrices into 𝒜 makes their answers 𝔉-measurable. That is enough.
- *Monte Carlo* (n = 64, 40 000 trials, adaptive x₂ = sign(Wᵀy₁)|u|^½ with y₁ = relu(Wu − 1) + u′):
  - E w² = 0.991 against 1, E w⁴ = 2.93 against 3.
  - Every correlation with 𝔉-measurable coordinates is within the 2σ band of 0.010.
  - ⟨p₁, ζ⟩ ≤ 6·10⁻¹⁶.
- The Lean names `resampleGen_law` (namespace `GenX`, `General/X/LawG.lean`) and `resGen_basis_event` exist.
  `RegressionForm` and `BasisEvent` are files. See S6 for `GSRegress.gsDir`.

**OK: Prop T is correct.**
- Expansion: x = Σ⟨q_s, x⟩q_s with |⟨q_s, x⟩| ≤ √n‖x‖₂.
- Scaling: √n‖p‖_q = S_q(ρ_p), |⟨Wᵀp, q_s⟩| ≤ ‖W‖_op, and ζ̂_s has conditionally Gaussian coordinates of variance ≤ σ².
  Hence E‖ζ̂_s‖_q^q ≤ m_qσ^q.
- The Λ_q bound follows from T² ≥ the number of (s, p) pairs.
- The one-orientation clause is right.
- (★) is right, using ⟨p, y⟩ = √n⟨p̂, y⟩_N.

## 3. Theorem M and Cor M.1–M.3

**OK.**
- Every non-MatMul step uses only (K1^loc) and Minkowski: ‖(1+|b|)^p‖_q ≤ (1 + ‖b‖_{pq})^p. The MatMul step uses Prop T.
- Continuity is never used, so "Borel kernels" is correct.
- (K1^loc) is a stated strengthening of T1a's (K1). It is not needed in C′, where θ_n → θ̊.
- **Cor M.1.** With no left queries, P = ∅. Unconditional relative to (SR).
- **Cor M.2.** On {‖ρ‖₂ ≥ c}, (★) bounds S_q by earlier (MB) quantities. (RS) controls {0 < ‖ρ‖₂ < c}, and
  S_q1[ρ ≠ 0] vanishes on {ρ = 0}.
- **Cor M.3.** The span of the earlier y_s equals span P, so ρ_t = λ_tρ̃_t, and S_q is scale-free. It even works for
  λ_t = 0.
- (SR) is not implied by (MB): Prop R's z has ‖z‖_q → 0 and S_q(z) → ∞. It is a genuine extra hypothesis, which is
  correctly shown to be sufficient, unnecessary and not removable.

## 4. Theorem C′ and the PL statement

**OK: Theorem C′.**
- *Gram convergence.* The induction I(a) gives convergence of the growth-2 Gram of the executed retained queries.
- *Positive residuals.* The pivots are the positive limit Schur complements, and the Schur complement is continuous at
  a nonsingular block. So the retained residual norms converge to positive limits, which gives (RS).
- *Non-retained queries.* They add no P-directions, because their executed residuals are exactly 0.
- *Remaining steps.* Cor M.2 and M.3 give (SR), Prop T gives (MB) of the MatMul output, and T1a's Tier-2 step (accepted
  as "correctly conditional on (MB)" by the round-1 referee) gives the rest.
- *Necessity.* Prop R satisfies every other hypothesis and violates only (SR), so "cannot be dropped" is proved.

**OK: "PL programs need nothing".**
- *The given.* §3.1(c) covers jointly PL kernels with Avg feedback, any reuse or transposes and no rank hypothesis.
  Lean: `momBdd_xO` (`Outer/MomBdd.lean`, `KernPL`), `master_xO`, and `ClipMom/FeedbackMoments.lean` ("jointly
  pseudo-Lipschitz feedback"), `profile_moment_tables`. |x|^q is a PL readout, so (MB) follows.
- *Localisation is sound.* Replace each Scalar map by a bounded Lipschitz map that agrees with it near θ̊, so that
  x·ℓ(θ) is jointly PL. The localised recursion reproduces the original θ̊, because each map agrees near the previous
  limits. On the event that every localised scalar lies in its neighbourhood, the two programs coincide exactly, and
  that event has probability → 1.

## 5. Item 9: the upgrades

**Confirmed: round 1 overstated the (MB) dependence.**
- *Which programs are PL.* SGD (± momentum, wd) and Muon (τ̊ > 0) programs with φ and φ′ PL qualify: GELU, SiLU, tanh
  and polynomial φ. Loss derivatives must be PL (MSE, cross-entropy), and 1/rms and 1/τ must be localised. Such
  programs are jointly PL NE⊗OR⊤ programs with Avg feedback.
  - Gates and GLU are products, which are PL.
  - SGD-trained gains g ⊙ x̂ are PL after localising 1/rms.
  - Muon's NS coefficients are polynomials in Moments and 1/τ.
- *Which givens apply.* The given §3.1(c) already delivered (MB) and convergence of every PL test for these programs.
  For SGD with relu, the given §3.1(b) (rank stability + KinksOK) already delivered moment convergence too.
- *What was overstated.* The following treated these programs as conditional on (MB) or Tier 2, which was stronger
  than needed:
  - T1a §3.3's Tier-2 list (for the SGD instances);
  - P450.md §1 (T1a.3 row);
  - the Theorem E row "vector gates / products", SGD and Muon columns;
  - §5 "State as assumptions: (MB) for gates / GLU / polynomial φ / SGD-trained gains".
- *Where (MB) was genuinely open.* Only for non-PL kernels: the ε̃ → 0 limits of Adam and sign, Lion, and relu′.
- Scope caveats are at S3 and S4.

---

## Items

**S1 (SHOULD-FIX). §1 Numerics: "ratio of measured moment to conditional prediction 1.000 ± 0.01 for n ≥ 10⁴".**
- This is false for CE2 in the author's own `exact.txt`:
  - m₆ ratio 0.943 at n = 10⁴ and 1.068 at n = 10⁵;
  - m₄ ratio 1.020 at n = 10⁵.
- Fix: "within 7% (CE2) and 0.2% (CE1) for n ≥ 10⁴; within 1% for n ≥ 10⁶".
- Also add that at n = 10³ the base threshold gives n·s_n² = 0.78 (about 4 nonzero z entries). The Laplace form of μ₆
  is still off by a factor of 3.4 at n = 10⁷. The tables show a real blow-up, but they are pre-asymptotic.

**S2 (SHOULD-FIX). §1 "Mechanism": "a consumer that is L-Lipschitz in v has |A_n| ≤ L|v|²/(|z|√n)".**
- This is wrong as written. ⟨v, x⟩ contains ⟨v, ψ(u′, 0)⟩ ~ N(0, n s_n²‖ψ(u′, 0)‖₂²), which is not bounded by L|v|².
- Correct bound: |A_n| ≤ L‖W‖²_op s_n + O_P(n^{−½}).
- The conclusion A_n = O(s_n) survives, because s_n² ≫ 1/n by nφ(t)/t³ → ∞.
- The paragraph is heuristic, so no verdict changes.

**S3 (SHOULD-FIX). §7 and the engine bullet: "Adam / sign / Lion with any φ: PROVED under (RS_lim)", and "state
(RS_lim) when the program has a non-PL kernel (relu′, sign / Adam / Lion maps)".**
- Adam and sign descent at a fixed relative ε̃ ∈ (0, ∞] are PL: Q_ε(γ) is bounded and Lipschitz with constant ∝ 1/ε̃,
  and ε̃Q_ε̃ is uniformly Lipschitz as ε̃ → ∞.
- So with ε̃_n → ε̃ ∈ (0, ∞] (pass ε̃_n as a convergent scalar) and PL φ, these programs fall under the given §3.1(c)
  and need no (RS_lim).
- Restrict the (RS_lim) clause to:
  - the ε̃_n → 0 regime of Adam / sign;
  - Lion and sign at ε = 0;
  - relu′ (any optimizer);
  - Adam with Lipschitz φ but a non-PL step.
- Adjust the engine rule the same way. The H_ε regime is per tensor (T1a S14), so the check is per tensor.

**S4 (SHOULD-FIX). §7 "SGD … smooth φ …, GLU, SGD-trained gains: PROVED with no (MB)".**
- State the scope: every nonlinearity in the program must be PL together with the derivative the backward pass uses.
- ReGLU (relu gate) or a relu anywhere puts relu′ into the backward pass. That leaves the PL class and needs (RS_lim)
  (or the given §3.1(b)).
- "SGD-trained gains" are free only inside such an all-PL program.
- Also say explicitly that this is a correction of round 1: the mark was never needed. The author says this, but the
  synthesis rows listed above must be edited too.

**S5 (SHOULD-FIX). Prop R(vi) proof: "run the proof of (i)–(iv) conditionally on θ′_n".**
- Add one sentence: the estimates in (iii) depend on (n, t) only through t → ∞ and nφ(t)/t³ → ∞, and θ′ is independent
  of (u, u′, W). So the conditional statements hold uniformly on {t² ≤ ½log n + K}, an event of probability
  ≥ 1 − ε(K).
- Also state the rate. In (vi) the q-th moment grows like n^{(q(1−β)/2−1)/4}·t^{3q(1−β)/2−q−1}, which for CE2 at q = 4
  is ~n^{1/12}/t. Numerically, m₄ moves only from 4.2 to 5.2 over n = 10³ … 10⁷. The leading term c⁴μ₄ is 0.95, 1.98
  and 19.2 at n = 10³, 10⁷ and 10²⁰.
- The refutation is asymptotic and correct, but no experiment at practical n would detect it for q = 4.

**S6 (SHOULD-FIX, cosmetic). §2 and §6 Lean names.**
- `GSRegress.gsDir` is not a declaration name. `gsDir` is `TensorEngine.Programs.gsDir` (`Proofs/Programs/GS.lean`),
  and `GSRegress.lean` is a file in namespace `TensorEngine.Programs.Measurable`.
- `GenX.resampleGen_law`, `resGen_basis_event`, `ClipMom.momBdd_of_clippable`, `momA_le_cols`, `momBdd_xO` and
  `profile_moment_tables` all exist.

**S7 (SHOULD-FIX). §4 table: "(K1) necessary — T1a Prop 1.4(a)".**
- P450.md §8 lists the (K1) conditional-law condition and the log(1/ε̃_n) growth as not re-refereed.
- I checked the core fact. 1/|γ_t| with a density positive at 0 has E = ∞, and an i.i.d. average grows like log n
  (1-stable domain). So the citation is sound, but it should be marked "(not re-refereed; elementary)".

**S8 (SHOULD-FIX, cosmetic). Prop T.** The letter q is both the moment exponent and the Gram–Schmidt vectors q_s ∈ Q.
Rename one of them.

**S9 (SHOULD-FIX). §7 "PROVED under (RS_lim)" for Theorem E cells.**
- Say that only the (MB) mark is replaced. The cells' other hypotheses stay: NA₀, NC, H_ε, live G₀ and the Tier-1
  conditions of T1c.
- The sequential (t_n ↓ 0) forms also need the jet-presentation (RS_lim), which the author already states.

**S10 (SHOULD-FIX). Lemma GC.** Call it the standard adaptive conditioning lemma. The literature attribution (Bolthausen;
Bayati–Montanari; Javanmard–Montanari) is the referee's recollection and is unchecked; flag it as such if added.

**OK items.**
- Verdicts 1 and 2: both CE variants, the q-range, Tier-1 sharpness, and θ₄ → ∞ against θ̊₄ = 3.
- Verdict 3: Prop T, Theorem M, Cor M.1–M.3, Theorem C′, and the PL statement.
- Verdict 4: (SR) is not necessary (PL programs, one orientation, γ = 1, confirmed numerically) and not removable.
- Verdict 5: the OPEN item and the conjecture are labelled as such.
- Verdict 6: L11 as stated is false.
- §4: the route (ii) and route (i) remarks.
- §5: the m = 1 claim (c_n → 2φ(0)).

## Corrected verdicts

| # | Author | Referee |
|---|---|---|
| 1 | (MB) for 𝒦-programs REFUTED | REFUTED (confirmed, including the n-independent (vi); fixed thresholds without feedback do not fail; blow-up asymptotic, ~n^{1/12} at q = 4 in (vi)) |
| 2 | Polynomial-growth MT without (MB) REFUTED | REFUTED (confirmed) |
| 3 | Prop T, Thm M, Cor M.1–M.3, Thm C′, PL free: PROVED | PROVED (Lemma GC standard; C′ rests on T1a Tier 2 as refereed) |
| 4 | (SR) not necessary, not removable | PROVED |
| 5 | unified criterion OPEN | OPEN (conjecture correctly labelled) |
| 6 | L11 false; L11a–e | agreed; fix the `gsDir` name (S6) |
| 7/9 | upgrades | SGD / Muon with all-PL nonlinearities: (MB) never needed, so round 1 overstated it (confirmed). **Add:** Adam / sign at ε̃ ∈ (0, ∞] with PL φ also need nothing (S3). (RS_lim) only for relu′, Lion, and sign / Adam at ε̃ → 0. Other cell hypotheses unchanged (S9). |
| 10 | (SR) violation in training programs OPEN | OPEN |
