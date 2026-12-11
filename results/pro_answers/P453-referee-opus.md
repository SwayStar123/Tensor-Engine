# P453 referee (Opus): `P453-astra.md` and `P453-sol.md`

Scope: tails and a.s. schedules for Borel VarDim programs (G9). This is a read-only referee report. Numerics were run in a
single process (script `p453_checks.py`, kept in the session scratchpad and not in the repo); numerics are evidence only.

## Verdicts

- **astra: ACCEPT WITH FIXES.** Every main claim survives. The fixes are about presentation and precision (the
  induction invariant has to be written as one statement), not mathematical errors. The two-scale tolerance bound (4)
  goes further than sol's.
- **sol: ACCEPT WITH FIXES.** Every main claim survives. It overstates one thing: sharpness for non-integer growth
  labels, which G2 does not supply. It adds one strong result astra lacks: a finite centre plus transposes still fails
  at polynomial rate.
- **The two answers do not disagree on G6.** Both prove that it fails on the whole (unbalanced) lattice. Both (sol
  explicitly in §4; astra in "one draw per profile caveat") show it cannot fail on balanced boxes or ratio schedules.
  See §2.

## 1. Result table

| # | Claim | astra | sol |
|---|---|---|---|
| 1 | 𝒫, moment-free, transposes, 𝓑_R: tail ≤ C exp(−c ν^β), β = min{1, q^{−⌊D/2⌋}, 2/(b q^{⌊(D−1)/2⌋})}. Discontinuities cost only constants. Sharp via the G2 witnesses | ACCEPT WITH FIXES (F-a1) | ACCEPT WITH FIXES (F-s1, F-s2) |
| 1f | Forward, every positive profile: min(1, 2/b) at D = 1, min(1, 1/q, 2/b) for D ≥ 2 | ACCEPT | ACCEPT |
| 1b | Bounded gates and bounded test: β = 1 at every depth | ACCEPT | ACCEPT (implicit, q = 1) |
| 1s | Square case (`netsor_measurable_master_rate` is 𝒫 with transposes; checked): same formula | ACCEPT | ACCEPT |
| 1ε | Dependence on the tolerance | (4): C exp(−c min(νt², (νt)^β)). ACCEPT WITH FIXES (outline; optimality OPEN, as stated) | C ε^{−L} exp(−c ε^L H(ν)), coarse. ACCEPT |
| 2 | No positive exponent uniform over unbounded degrees (one row of \|g\|^b) | ACCEPT | ACCEPT |
| 3 | Schedule iffs: S_β for labelled classes, ∀b S_b for full 𝒫 / Hyp(K), T_{2/h} and ∀γ>1 T_γ for controlled forward; per-occurrence product ⇔ every coupling ⇔ condition; one draw per distinct profile ⇒ no condition | ACCEPT (given 1) | ACCEPT (given 1) |
| 4a | Controlled forward: tail C exp(−c (log ν)^{2/h}), sharp, coefficient arbitrarily small | ACCEPT | ACCEPT |
| 4b | Controlled with transposes: no finite-centre theorem | ACCEPT (G^4, test e^{\|z\|}; divergence in probability via G1 on clips) | ACCEPT (G², test exp(\|u\|^{3/2})) |
| 4c | Even with a finite centre (ψ = exp(0.4\|u\|)), the deviation is ≥ c n^{−7/18}/√log n | not claimed | ACCEPT |
| 5 | G6: one fixed bounded Borel test with a Lipschitz gate fails a.s. under P72 shared innovations on the whole lattice | ACCEPT | ACCEPT |
| 5b | G6 cannot hold on balanced boxes or ratio schedules (one value per profile, polynomial lattice count, G1, BC1) | ACCEPT | ACCEPT |
| 6 | Hyp(K): same formula, with growth labels on the composed maps, locally at an admissible ratio. On the box, moving centre under the all-ratio hypotheses of P446b Thm 3.2 | ACCEPT WITH FIXES (F-h) | ACCEPT WITH FIXES (F-h) |
| 6b | Hyp(K): no common small-ε exponent constant (continuous Φ of the Gaussian mean) | ACCEPT | ACCEPT |
| 7 | Graph certificate (3) is a valid upper bound for each graph; per-graph optimality OPEN | ACCEPT | ACCEPT |

There are no REJECTs, so no counterexamples are needed. I searched for each of the following and found none:
- a discontinuous program beating the formula;
- an illegal witness;
- a false schedule example;
- a false regression constant.

## 2. G6: who is right, and on which width sets

Both are right and they agree.

- **Whole lattice: fails.** Both constructions are correct.
  - The P72 coupling, `sharedHistory` = `resampled` ∘ `restrictSeeds` (checked in `Shared.lean`), gives the fresh-step
    output rows exactly as S_N·η_i. Here S_N² = N⁻¹ Σ_{j≤N} f(ξ_j)², and ξ, η are different stage coordinates of the
    shared rows, so they are independent. `SharedStepWitness.lean` confirms the fresh-step form ξ₁/√2.
  - The marking argument is correct as written in both:
    - Points in distinct cells give independent candidates. A block fails with probability ≤ exp(−M p^k) ≤ exp(−k²).
    - BC1 on the product space with the marks, then Fubini, then Markov on E λ(A) ≤ Σ p_k.
    - astra handles the atom at S_N ≡ 1 (all |ξ_j| ≥ 1) through its q^{M_k} term. sol's tanh gate avoids that case.
  - 1_A is not a.e. continuous: A is dense, so ∂A ⊇ ℝ∖A, which has λ-mass ≥ 3/4. G4 is therefore untouched.
  - The schedule has min width k and max width exp(Θ(k log k)).
- **Balanced boxes, ratio schedules, and any coupling with one value per profile: holds** for every program in 𝒫 with
  transposes. On sub-lattices max n ≤ (min n)^D it holds for forward programs.
- **Referee corollary, from claim 1 and not in either answer.** For a fixed forward program with exponent β, a.s.
  convergence holds under shared innovations (in fact under any per-profile coupling) on the sub-lattice
  {max n ≤ exp(o(ν^β))}:
  - for each ε, the number of profiles at minimum width ν is exp(o(ν^β)), against a tail of C_ε exp(−c_ε ν^β);
  - the G6 program has β = 1, so failure needs an aspect ratio of exp(Ω(ν)), while the witness uses exp(Θ(ν log ν));
  - the gap between exp(Θ(ν)) and exp(Θ(ν log ν)) is OPEN.

## 3. Attack on the central step (concentration of a discontinuous gate or test with transposes)

**Conditioning.** I re-derived (2)/(4) from W = E + Π_U^⊥ W̃ Π_X^⊥ with E = Y X⁺ + (U⁺)ᵀ Vᵀ Π_X^⊥.
- E satisfies both constraints, using Π_X V = (X⁺)ᵀ Yᵀ U.
- This gives E x = Yc + U(UᵀU)⁻¹ Vᵀ r and noise s(I − P_U)z with s² = ‖r‖²/N_s, matching both answers.
- For adaptive x this is the cited G1/G2 machinery (P445b Lemma 2).

**Why discontinuities are free.** This is correct in both. Conditional on the past, the new coordinate of each row has
a Gaussian kernel with s(1 − P_ii)^{1/2} > 0, which handles any bounded Borel F_i(y) = F(v_i, y).
- The centre is a bounded Borel function K_* of the old row, tracked by the induction hypothesis on all bounded Borel
  prefix tests.
- The mean and scale error is a TV bound, ≤ C L (|Δm| + |Δs|)/s_*. No modulus of F enters.
- The exponent comes only from the unbounded seeds: Gram x_a x_b, cross g^t x_a, leverage, and the clipped tails of the
  test. That is the PL bookkeeping with growth degree q = p + 1, so the formula equals G2's.

**Dependence along the column (the projection).**
- astra uses greedy leverage blocks.
  - J ≤ 4D + 1 is correct: every block except the last has leverage sum > 1/4, and the total trace is ≤ D.
  - ‖P_BB‖ ≤ 1/2 and rank ≤ D give det(I − P_BB)^{−1/2} ≤ 2^{D/2}, and the precision difference is positive
    semidefinite. So the block law is ≤ 2^{D/2} times the independent law.
  - Numerically (l = 400, D = 3): 7 blocks, worst ratio 1.32 ≤ 2.83.
  - Because this is a change of measure on events, the centre needs no leverage correction. Correct.
- sol uses `gaussian_product_ineq_R_le_2I`. It exists in Lean (R ⪰ 0, R_ii = 1, R ⪯ 2I, h_i ∈ [c, C]).
  - Cov(D₀^{−1/2}(I − P)e) ⪯ D₀^{−1} ⪯ 2I when max P_ii ≤ 1/2, and the diagonal is unit. Correct.
  - The tilted variance gives 2exp(−m t²/(4M²)). Correct.
  - Its extra demand that the leverage τ be small is unnecessary. The centring error is
    Σ_i |E f(m_i + s√(1 − P_ii) G) − E f(m_i + sG)| ≤ C M Σ P_ii ≤ C M D, which is O(D/l) per average (F-s3).

**Union bounds over rows.** These occur only in:
- the leverage maximum: l·exp(−c l^{1/h_t}), with 1/h_t ≥ β;
- max_i H(Z_i)² > δl (astra tool 1).

Both are absorbed. Envelopes hold deterministically on the good event: |g_i| ≤ C(|Y_i| + |U_i|(1 + ‖v‖) + |z_i|),
with ‖v‖ ≤ 1 except with probability e^{−cl}. The innovation tuples Z_{o,i} are i.i.d. over i because each projected
column is built from a fresh standard column, so the clipping costs are genuine i.i.d. averages. This is used correctly:
- astra tool 1 is an unconditional i.i.d. bound;
- sol's (1) uses dominated X = W 1{W > M} ≤ Y = W.

**Exact zero pivots.**
- Restricted AC holds on the good event: old coordinates are AC, and the new coordinate has a conditional density
  because P_ii ≤ 1/4 and s > 0.
- The population reduced law is equivalent to Lebesgue.
- So an a.e. population relation holds on every finite row a.s. Correct in both.
- No perturbative small-variance argument is used.

**Degree recursion.** I checked by hand that t_k ≤ q^{⌊(k−1)/2⌋} and h_k ≤ q^{⌊k/2⌋}, with h₁ = 0. This gives:
- Gram/cross seeds ≤ 2q^{⌊D/2⌋}, hence β ≤ q^{−⌊D/2⌋};
- test ≤ b q^{⌊(D−1)/2⌋}.

**astra's Step 1 for (4).** Checked:
- symmetrisation with cosh(λ(a − b)) ≤ ½[cosh 2λa + cosh 2λb];
- multiplying factors conditionally before integrating the i.i.d. past;
- λ = c₀ min(t, x^{β−1}), which gives exp(−c min(lt², x^β)).

The J_δ = min(·, δ·) device is valid: E J = O(δ), and the exponential moment is at power β.

**Witness legality.** P445 §3 families A, B and C (P445b-referee §5) are legal programs of the class:
- single square class (inside 𝓑_R);
- constant initial vector;
- matched transposed pairs A_r Aᵀ_r;
- ReLU^{p+1}-type gates of growth degree q = p + 1, with free constants κ(T);
- moment-free in the polynomial-test variant;
- the zero pivots needed for (H2)(a'-red) hold identically.

The controlled witnesses exp(B|x|^h) (h < 2) and the transposed examples are legal.
- Numerics for z = B Bᵀ h with h = g^k (n = 3000, 6 reps): coefficient 0.988 and residual variance 2.84 at k = 2
  (predicted 1 and 3); coefficient 0.998 and residual variance 98 at k = 4 (predicted 1 and 105 = E G⁸; heavy-tail
  finite-n bias).
- sol 4c: ℓ ≈ 3.45 (finite). The computed n·p_n decays like n^{−0.42} over 10³–10¹², consistent with n^{−7/18}/√log n.
- Reflection: Var‖a‖² = 2/n, so P(‖a‖² < 0.9) ≤ 200/n.

## 4. Required fixes

- **F-a1 (astra) and F-s2 (sol): state the induction invariant as one statement.** Fix the reduced prefix k and the
  reference ratio r_*. The statement asserts:
  - (i) a good event E_k with complement ≤ C e^{−cν^β}, carrying the exact zero relations, bounded coefficients, row
    envelopes in the i.i.d. Z_{o,i}, max leverage ≤ 1/4, and restricted AC;
  - (ii) for every bounded Borel F there are C_F, c_F at the same β;
  - (iii) scalar tracking.

  Also:
  - Name D as the number of MatMuls. In sol, "G instructions" would count LinComb: harmless for the upper bound,
    wrong for the class label.
  - State which conventions for windows and ratio factors are used.
- **F-s1 (sol): sharpness for real labels.** G2's witnesses are for p, p_ψ ∈ ℕ₀ (P445b-referee §5). Either restrict
  the sharp statement to integer q and b, as astra does, or prove the ReLU^q / ReLU^b witnesses for real labels. They
  very likely carry over, but this is unrefereed.
- **F-s3 (sol): drop the small-τ leverage step.** Use the trace bound. This also removes the spurious ε-dependence of
  the leverage term in the coarse ε bound.
- **F-h (both): Hyp(K).** The upgrade is the same induction plus:
  - the (H1-comp) oscillation D_r, tracked as a bounded or enveloped Borel test;
  - Φ continuous at θ* (no rate loss);
  - c_k(θ) continuous for exact zero pivots.

  It rests entirely on the P446b Hyp(K) interface, which has no Lean counterpart (the Lean feedback rates assume PL).
  Keep the local (fixed ratio) and box (all-ratio hypotheses) statements separate, as both answers do. astra's claim
  of an exponent independent of tolerance under merely pointwise Hyp(K) is a sketch: count it as ACCEPT WITH FIXES,
  not PROVED.

## 5. Consolidated status (both answers)

**Established (paper level, pending F-fixes).**
- **𝒫 rate.** Moment-free 𝒫 with transposes on 𝓑_R, moving centre: C exp(−c ν^β), β = G2's formula with q = p + 1
  and b = p_out + 1.
  - Discontinuities affect constants only; bounded gates and test give β = 1 at any depth.
  - Sharp for integer labels, with arbitrarily small exponent constant.
  - Forward: min(1, 2/b) at D = 1, min(1, 1/q, 2/b) for D ≥ 2, on every positive profile.
  - The square case is identical.
- **Hyp(K).** The same formula with labels on the composed maps, locally at an admissible ratio, and on the box under
  P446b Thm 3.2's hypotheses. There is no uniform small-ε constant.
- **Tolerance dependence for 𝒫 (astra (4)).** P ≤ C exp(−c min(νt², (νt)^β)) for 0 < t ≤ 1.
- **No exponent across the whole class.** No β > 0 is uniform over 𝒫 or Hyp(K). Each fixed program has one.
- **Controlled forward.** C exp(−c (log ν)^{2/h}), sharp. The full class has no common log-power > 1.
- **Controlled with transposes.**
  - No finite-centre theorem (both examples).
  - With a finite centre, the deviation still has probability ≥ c n^{−7/18}/√log n, so the result holds in no
    every-order sense and a.s. fails at n = m (sol).
- **Schedules.**
  - Per-occurrence product ⇔ every coupling ⇔ S_β (labelled), ∀b S_b (full 𝒫 / Hyp(K)), T_{2/h} or ∀γ>1 T_γ
    (controlled forward).
  - One draw per distinct profile, or injective ratio schedules: always a.s. The iffs are non-vacuous only for heavily
    repeating schedules.
  - The boundary sequences in both answers are correct.
- **G6.** False on balanced and ratio sets; true on the whole lattice (one fixed Borel 1_A, a 1-Lipschitz gate, aspect
  exp(Θ(ν log ν))).

**Refuted.**
- G6 read on balanced or ratio schedules.
- A finite-centre theorem for TP1's controlled class with transposes, even with an integrable centre.
- A single positive exponent over 𝒫 or Hyp(K).
- A stretched (rather than log-stretched) rate for controlled forward programs.
- An individual program's exact exponent from degree and graph alone.

**Open.**
- The exact worst-case exponent for each reuse graph with heterogeneous degrees (inactive cross seeds, tied critical
  matrices).
- The optimal joint (ε, ν) law; (4) is an upper bound with regime checks only.
- Sharpness for non-integer growth labels.
- The sharp criterion for restricted integrable controlled-transpose subclasses.
- The G6 aspect threshold between exp(o(ν^β)) (holds, §2 corollary) and exp(Θ(ν log ν)) (fails).
- Hyp(K) moving centre without the all-ratio hypotheses.

## 6. Safe to formalise

1. **Now (elementary, fully checked).**
   - G6 whole-lattice counterexample: sol's tanh gate is simpler (no atom case); build on `sharedHistory`,
     `restrictSeeds`, `step_shared_as`.
   - Controlled-transpose counterexamples: astra's via G1 on clips, sol's n^{−7/18} with reflection and second BC.
   - Single-row power and exp-power lower bounds.
   - Schedule iff plumbing from abstract tail bounds, reusing `vardim_forward_stretched_iff`,
     `complete_of_ae_all_couplings`, `measure_limsup_eq_one`.
2. **Next (main theorem, after F-a1/F-s2).** Moment-free 𝒫, first forward (no projection), then transposes on 𝓑_R.
   - Ingredients:
     - the dominated i.i.d. sub-Weibull / log-Weibull lemma (sol (1); `iid_average_stretched_tail` covers the
       polynomial case);
     - for the projected column, either `gaussian_product_ineq_R_le_2I` (already in Lean) with the trace-bound
       centring, or astra's block density domination (new, about 400–900 lines);
     - the Gaussian-density L¹ (mean, scale) lemma;
     - a stretched analogue of `prefixInvariant_succ` / `prefixInvariant_all`.
   - All cited Lean names in both plans exist (grep-checked).
3. **Later.** astra's (4) two-scale bound.
4. **Not yet.** Hyp(K) (needs the Borel P446b interface first), and any per-graph optimality claim.
