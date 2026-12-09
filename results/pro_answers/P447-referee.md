# Referee report on P447-neon (corrected parameter-controlled NETSOR⊤⁺ master theorem, G5b)

Referee: Claude (read-only). Lean context checked: `NonSmooth/Reg.lean` (LocReg, comp_pl, step, comp_map, eval),
`NonSmooth/RegLLN.lean` (lln_param_reg), `NonSmooth/RowReg.lean`, `NonSmooth/Master.lean` (thetaHatPW_cvp, kink_lift),
`NonSmooth/ExactPW.lean`, `NonSmooth/RankPWThm.lean` (badPW_tendsto), `General/X/MDefs.lean` (ParG, newG, aRow,
gamRow, newRowStar with h* = 0, thetaStarG), `Degenerate/Defs.lean` (RankStableG, empPivot, DegMomentFree),
`Rate/{Defs,Ideal,Master,Fast,Fourth}.lean`, `ProgramsAS/Yang.lean`, `Measurable/Master.lean`, `NoRank/Defs.lean`.

## Overall verdict

**Mostly sound; the core T1 and T2 machinery is correct. One construction error (illegal GenX indexing) affects
Counterexample 3.2 and three T4 counterexamples. Each is fixable with a dummy use, and the mathematics survives. One
necessity claim (T4 row 1) is wrong. Several "[Proved]" labels are overclaims (Theorem 2.5(2) rank half, G1, G2, G3,
the summary's "iff").**

- T1 holds: the oscillation lemma, `LocReg.comp_cont`, the main theorem for 𝒜, the clamp reduction for 𝒜_loc, the
  test-side external parameters and the Kronecker counterexample. The gaps are minor and local.
- T2's off-B_n O(n⁻²) decomposition is correct. Its events are preimages of one Borel set of G-var arrays at fixed n,
  so the in-law resampling identity suffices. Theorem 2.5(1), a.s. on an arbitrary coupled space without
  summability, is correct.
- T3(b): the analytic content of Counterexample 3.2 checks out line by line: Mills bounds, sandwich, pivot bounds, exact
  sequential Gaussian conditioning, ℓ⁴ bomb, Use 3, and the limit Z¹ = Z² = 0 including the Ż term. **As written it is
  not a legal GenX program**, because φ₁ cannot read a moment of g⁰. The fix is one extra moment-free use.
- Theorem 3.3 (R1–R3) is correct; I find it the most valuable new result. It needs one stated identification lemma
  (G5a's `limLaw` against `zG(thetaStarG)` of the frozen program).
- Theorem 3.1 (DegMomentFree ⇒ RankStableI InvSqRate) is correct as a rate-ideal transcription of `badPW_tendsto`.

## Verdict table

| Result | Verdict |
|---|---|
| Def 1.1 (𝒜, 𝒜_loc) | ACCEPT |
| Lemma 1.1 (oscillation: joint Borel, domination, bound, vanishing) | ACCEPT |
| Lemma 1.2 `LocReg.comp_cont` (all clauses) | ACCEPT |
| Prop 1.3 (LocReg ⇔ joint a.e. continuity) | ACCEPT WITH FIXABLE GAP (minor, see F3) |
| Thm 1.4 (main theorem, class 𝒜, in probability, RankStableG) | ACCEPT WITH FIXABLE GAP (forward reference to T2 for moment-reading tests; see F4) |
| Cor 1.5 (TP III parameter control + frozen a.e. continuity ⇒ 𝒜_loc) | ACCEPT |
| Cor 1.6 (PExpr+NoKinkAtom ⊂ 𝒜; JointPL ⊂ 𝒜) | ACCEPT |
| Thm 1.7 (clamp reduction, any RateIdeal I 2) | ACCEPT WITH FIXABLE GAP (test radius δ_f vs δ_min; proof order with Thm 2.2) |
| Prop 1.8 (external Θ_n in the final test, any dependence) | ACCEPT WITH FIXABLE GAP (Lemma 1.1 used with only a local-in-Θ bound) |
| Prop 1.9 (external Θ_n in inputs) | (1) ACCEPT WITH FIXABLE GAP (rank stability of the Θ-driven program undefined); (2) ACCEPT; (3) ACCEPT (via R3) |
| Counterexample 1.10 (Kronecker, anticipative Θ_n) | ACCEPT |
| Lemma 2.1 (`lln_param_reg_rate`, constants 1539/405/1944) | ACCEPT |
| Thm 2.2 (rate-ideal master theorem for 𝒜_loc) | ACCEPT WITH FIXABLE GAP (split into 2.2a global 𝒜 / 2.2b via 1.7; circular as presented) |
| Thm 2.3 (off-B_n O(n⁻²), ϑ-uniform) | ACCEPT WITH FIXABLE GAP (spell out the single-preimage transport; F9) |
| Cor 2.4 (Yang bridge for 𝒜_loc) | ACCEPT WITH FIXABLE GAP (the `YangRankStableCond` aside is unproved) |
| Thm 2.5(1) (a.s. on a given space without summability) | ACCEPT |
| Thm 2.5(2) (complete convergence fails) | Θ half ACCEPT; rank half **HEURISTIC, not proved** (no explicit program) |
| Thm 3.1 (DegMomentFree ⇒ RankStableI InvSqRate) | ACCEPT WITH FIXABLE GAP (minor) |
| Counterexample 3.2 | **ACCEPT WITH FIXABLE GAP: as written it is not a legal GenX program (indexing); mathematics correct after the fix** |
| Thm 3.3 (R1) | ACCEPT WITH FIXABLE GAP (frozen-limit identification lemma) |
| Thm 3.3 (R2) | ACCEPT WITH FIXABLE GAP (same lemma; Pythagorean identity with zero pivots should be stated) |
| Thm 3.3 (R3), including anticipative Θ_n and sharpness | ACCEPT WITH FIXABLE GAP (same lemma; sharpness after the 3.2 fix) |
| T4 §4.1 (delta vs Lean) | ACCEPT WITH FIXABLE GAP (summary "iff Θ_n ⊥ W_n" and "all TP III maps" are overclaims) |
| T4 row 1 (Borel measurability necessary, Vitali) | **REJECT** |
| T4 row 2 (final-test continuity) | ACCEPT (u-part: P70 §1); m-part ACCEPT after the index fix |
| T4 row 3 (input continuity) | ACCEPT (u-part: P70 §2); m-part ACCEPT after the index fix |
| T4 row 4 (growth) | (a) ACCEPT after the index fix; (b) WEAK: shows only that the limit is infinite, and violates two hypotheses at once; (c) trivial |
| T4 row 5 (RankStableG) | ACCEPT after the 3.2 fix (use count changes) |
| T4 row 6 (summability) | Θ part ACCEPT; rank part heuristic (as Thm 2.5(2)) |
| T4 row 7 (independence) | ACCEPT (Counterexample 1.10) |
| T5 (LocRegCtrl, Young constant, Thm 5.1) | ACCEPT WITH FIXABLE GAP (uses P76 Thm B, outside the prompt's givens but present in Lean) |
| G1 (FastRate off B_n) | ACCEPT WITH FIXABLE GAP (FastRate is not a `RateIdeal _ 2`; sketch only) |
| G2 (variable width) | **Overclaim: HEURISTIC** |
| G3 (stratum-relative continuity) | **Overclaim: HEURISTIC** |
| G4 | correctly labelled heuristic |

## Detailed findings

### F1. Lemma 1.1 (oscillation): ACCEPT

- **(1) Openness of U_t.** The polynomial bound makes g(B(x₀,ρ₀)) bounded above, so sSup is a genuine supremum
  (Mathlib returns 0 for unbounded sets). This is used correctly. The η-argument is right. The split
  {S_g > t} = U_t ∪ ({ρ ≤ 0} if t < 0) is right, because S_g = sSup ∅ = 0 for ρ ≤ 0.
- **Joint measurability.** Joint Borel measurability in (x, ρ) follows, since Borel(ℝ^r × ℝ) is the product σ-algebra.
  The prompt's measurability worry is answered: e ↦ ω_g(F(θ₀,e), ρ_j(e)) composes the jointly Borel ω_g with the Borel
  map e ↦ (F(θ₀,e), ρ_j(e)).
- **(2)–(4)** are correct. Measurability of g is not needed for (1)–(4), as claimed.

### F2. Lemma 1.2 (`LocReg.comp_cont`): ACCEPT

I checked every clause of `LocReg` in `Reg.lean:24-30`. LocReg demands one pair (C, p) for both the growth bound and the
D_j bound; the answer's C' = 2^{p_g+1} C_g (1+C_a)^{p_g}, p' = P p_g serves both.

- **Growth clause (‖θ−θ₀‖ ≤ 1).** The bound C_g(1+C_a)^{p_g}(1+‖e‖)^{P p_g} ≤ C'(1+‖e‖)^{p'} holds.
- **D'_j bound.** 1 + ‖F(θ₀,e)‖ + ρ_j ≤ 2(1+C_a)(1+‖e‖)^P, so D'_j ≤ 2C_g(2(1+C_a))^{p_g}(1+‖e‖)^{P p_g} = C'(…).
- **Domination.** For ‖θ−θ₀‖ ≤ 1/(j+1), ‖F(θ,e) − F(θ₀,e)‖∞ ≤ Σ|D_{i,j}| < ρ_j. The inequality is strict because
  1/(j+1) > 0, which is exactly what the open-ball oscillation requires. The case r = 0 is handled.
- **a.e. convergence.** This is valid via `ae_all_iff`. The continuity set does not need to be measurable, because the
  ∀ᵐ filter is enough.

### F3. Prop 1.3: ACCEPT WITH FIXABLE GAP

The parameter slots are described correctly, and newRowStar does have h* = 0. The (⇒) construction is valid: perturb
only the diagonal L_cc and the slot-4 moments. B_c depends only on rows < c and on the off-diagonals of row c.

- **Gap.** Continuity of θ ↦ B_c(θ, e) at θ* must be part of the a.e. set. It depends on φ_{<c}, and through the dir
  terms on the perturbed moments. The answer includes it implicitly ("stG_a continuous at θ*"); it should be stated
  explicitly.
- **Scope.** The result concerns the LocReg route only. It is not a necessity statement for the theorem; the answer
  words this correctly.
- **Dangling reference.** "see T4 §4.4" points to a section that does not exist.

### F4. Thm 1.4: ACCEPT WITH FIXABLE GAP

The "four substitutions" are accurate. PExpr enters NonSmooth only through `measurable_pwFun*`, `KinkAt` /
`kink_lift` / `kinkAt_star`, `locReg_inpM` / `locReg_newDM` / `locReg_mom_zGM` (via `LocReg.eval`) and
`PExpr.measurable_eval` in Thm.lean. `ae_of_ae_map` does transfer a.e. continuity along `Fin.init` without
measurability of the continuity set.

- **Moment-reading tests f(m_{≤K}; g).** These are not directly a `netsorPW_*` shape. They need one extra LocReg
  argument m̂_K (slot-4-like). This is easy: append a dummy stage, or apply comp_cont with the stage-K moment as a
  parameter coordinate. It should be said.

### F5. Thm 1.7 (clamp): ACCEPT WITH FIXABLE GAP

- **Limits.** The limits are identical, because clamp(m*) = m* and induction on thetaStarG works.
- **Class membership.** The clamped maps are in 𝒜: Borel, with a global polynomial bound, and joint continuity
  preserved because clamp = id on the open box.
- **Pathwise agreement off E_u^bad.** This holds, and the PivotsOKI induction is non-circular in substance.
- **(a) Test radius.** The test step clamps f at radius δ_f. Off E_K^bad one only knows |m_b − m*_b| < δ_min for
  b < K. If δ_f < δ_min, then f̃ ≠ f is possible. Fix: cover by {∃ b ≤ K : |m̃_b − m*_b| ≥ min(δ_f, δ_min)}, which is in
  I by the same theorem.
- **(b) Proof order.** The proof invokes "Theorem 2.2 below", whose own proof starts "By Theorem 1.7". State and prove
  Thm 2.2 for the global class 𝒜 first (2.2a), then 1.7, then 2.2 for 𝒜_loc (2.2b).

### F6. Prop 1.8: ACCEPT WITH FIXABLE GAP

- **Route (2), cube-averaged envelope U_r.** Domination is correct: both points lie in B((u+w, Θ̊), 2r). The inclusion
  B((u+w,Θ̊),2r) ⊆ B((u,Θ̊),3r) gives the bound. The Lipschitz estimate K·M₀/r from the symmetric difference of cubes
  is correct. Dominated convergence at joint continuity points is correct. The ε/4 + ε/4 + ε/2 decomposition closes.
- **Gap.** Lemma 1.1 is stated under a global polynomial bound, but f is only bounded for ‖Θ−Θ̊‖ ≤ δ. Fix: first
  replace f by f(u; clamp_{Θ̊,δ}(Θ)), which is in the global class and agrees with f where it matters.
- **Route (1)** (P70 Lemma 1) is fine.

### F7. Prop 1.9 and Counterexample 1.10

**(1)** ACCEPT WITH FIXABLE GAP. Conditioning on Θ_n = ϑ preserves `matsLaw`, so Tonelli plus `resampleGen_law` work
at fixed ϑ. However, "rank stability holds for the Θ_n-driven program" must be defined. Suggested definition:
P(empPivot_u(W_n, Θ_n) ≠ 0) → 0 for every zero-limit-pivot used-later u, with limit pivots computed at Θ̊.

**(3)** follows from R3 (see F13).

**Counterexample 1.10: ACCEPT.** The steps I checked:
- **Class membership.** φ₁(Θ;u) = u + 1{Θ₂≠0}Θ₁cos(u/Θ₂) is jointly Borel, linear-growth, TP III-controlled with
  f = |Θ₁|, φ̄ ≡ 1, and jointly continuous at every (0,0;u).
- **Limit.** g⁰ = A𝟏 ~ N(0, I_n) has a density, so its coordinates are a.s. ℚ-independent. Continuous-time Kronecker
  (the Weyl integral is correct) then gives a nonempty open set of t > n with sgn(W_{1j})cos(t g⁰_j) > 1/2 for all j.
  That set contains a rational t, so q = 1/t ∈ (0, 1/n) ∩ ℚ and Θ_{2,n} is Borel. At Θ̊ the limit is NonDegenerate
  and E(Z¹)⁴ = 3.
- **Blow-up.** g¹₁ ≥ (Ag⁰)₁ + n^{-1/8}(2√n)^{-1}Σ|W_{1j}| ≳ 0.39 n^{3/8}. Hence (1/n)Σ(g¹)⁴ ≥ n^{1/2}/81 → ∞.
- **Use 2.** σ_n² = (1/n)Σ(g¹)⁴ and E[e^{-(g²)²} | W] = (1+2σ_n²)^{-1/2} → 0, while the limit is (1+6)^{-1/2}.
  e^{-u²} is 1-Lipschitz (sup|f'| = √2 e^{-1/2} < 1).

This is consistent with R3: the input has p ≤ 1 but the test u⁴ has p = 4, and Use 2's input has p = 2.

### F8. Lemma 2.1: ACCEPT

- **Fourth-moment Chebyshev.** `Rate.lln_pi_fourth` gives (E(ψ−μ)⁴ + 3Var²)/(δ⁴ n²). With δ = ε/3:
  - E(ψ−μ)⁴ ≤ 16Eψ⁴ and 3Var² ≤ 3Eψ⁴, giving 19·81 = 1539.
  - For ψ ≥ 0, E(ψ−μ)⁴ ≤ 2Eψ⁴, giving 5·81 = 405.
  - (1+x)^{4p} ≤ 2^{4p}(1+x^{4p}).
  - E‖ξ‖∞^{4p} ≤ K(4p−1)!!.
  - All correct.
- **Bad event.** The decomposition off R_n is right. E2 and E3 are bounded unconditionally, which is legitimate.
- **Lemma names.** `hI.ofReal_inv_sq`, `mono_eventually` and `zero` exist in `Rate/Ideal.lean`.

### F9. Thm 2.2 and Thm 2.3 (off-B_n decomposition): ACCEPT WITH FIXABLE GAP

**The key question: are the events law-determined at fixed n?** They are.
- The deviation event of a test or moment, and the rank-failure event B_n = {∃ u used later: L*_uu = 0, empPivot_u ≠ 0},
  are both functions of the executed G-var array `gvarsT n K W` (empPivot = cholRec(empGram(xM, gvarsT))).
- So {dev} \ B_n = gvarsT⁻¹(S_n) for one Borel set S_n. `resampleGen_law` gives
  P_orig(gvarsT⁻¹ S_n) = P_res(resGen⁻¹ S_n).
- On the resampled space, `rowInv_all` / `empGramM_eq` identify resGen⁻¹(S_n) pointwise with {dev of zG(θ̂, E_i)}
  \ B̃_n. This is the pattern already used in `rowPivot_measure_pw`.
- The induction itself lives entirely on the resampled space. Only the final event needs transport. The resampling
  identity, which holds only in law, therefore suffices.
- Gap: the answer says "transport B_{n,k} along resampleGen_law + rowInv_all" but should state explicitly that the
  *difference* is a single preimage.

**Stage induction.**
- initCol⁻¹(B̃_{n,k}) ⊆ B̃_{n,k+1} is correct (in fact an equality on uses < k).
- Zero-limit-pivot uses: off B̃ the empirical pivot is exactly 0. With 0⁻¹ = 0 in `cholRec` and in slot 3, every
  coefficient that divides by it is exactly 0 = its limit, so the deviation set minus B̃ is empty. Correct.
- Nonzero pivots: deterministic continuity at L*_uu, independent of ϑ and n. Correct.
- ĥ (limit 0), ĉ and the moments are LocReg averages at stage k+1. Correct.
- ϑ-uniformity: the LocReg constants of F((θ,ϑ), e) at (θ*, Θ̊) do not depend on ϑ, and the j chosen in Lemma 2.1
  depends only on (F, ε). Correct.

**Clamp extension.** The induction P(B̃^cl_{n,u} \ B_{n,u}) ≤ C'_u/n² is correct. Notation clash: B̃^cl here is an
original-space event, while B̃ elsewhere denotes resampled events.

**Constants.** The final C(f, ε) is not explicit, because j comes from a non-quantitative a.e. limit. This is inherent;
the answer is explicit where it can be (Lemma 2.1). The prompt asked for constants through the Cholesky/pivot stages.
The answer gives existence (C_k(ε)), not formulas, and should say so.

**Thm 2.2** is circular as presented (see F5(b)). Otherwise the transcription of `Rate/Master.lean` (LocPL→LocReg,
`lln_param_I`→`lln_param_reg_I`, `integral_init_mul_last`→`_meas`) is plausible.

### F10. Cor 2.4 and Thm 2.5

**Cor 2.4: ACCEPT WITH FIXABLE GAP.** `limit_rank_eq` / `pivot_zero_of_ranks` in `ProgramsAS/Yang.lean` use JointPL
only for L² membership and measurability, so PB at θ* plus Borel suffices. The trailing claim "the same holds for
YangRankStableCond via stage induction" is unproved; label it heuristic or prove it.

**Thm 2.5(1): ACCEPT.**
- A_n ⊆ B_n ∪ {‖Θ_n−Θ̊‖ ≥ δ} ∪ D_n with P(D_n) ≤ C/n².
- P(D_n) is law-determined. Under Θ_n ⊥ W_n it is ∫ P_W(A_n(ϑ) \ B_n(ϑ)) dLaw(Θ_n), and the ϑ-uniform bound applies.
- First Borel–Cantelli on D_n, plus P(limsup B_n) = 0, plus Θ_n → Θ̊ a.s., gives a.s. convergence on the given space
  under any coupling across n.
- Yang's condition at width n ⇒ W_n ∉ B_n is pathwise (`ae_eventually_pivot_zero` is pathwise), so P(limsup B_n) = 0
  follows from the eventual a.s. condition.

This answers T2's last question correctly: summability is not needed for a.s. convergence on the given space, only for
complete convergence.

**Thm 2.5(2).**
- The Θ half (P70 §4) is fine.
- The rank half needs a concrete 𝒜 program with Σ_n P_n(A_n ∩ B_n) = ∞. None is given; "modify Counterexample 3.2's
  threshold to √(4 log(e+1/m²))" and "a program whose pivot fails with probability ≍ 1/n" are not verified.
- The coupling argument ({U ≤ p_n}) is right, but complete convergence depends only on marginals, so the whole burden
  is the existence of such a program.
- "Even for smooth bounded maps" is unsupported for the rank half.
- Verdict: HEURISTIC.

### F11. Thm 3.1 (DegMomentFree ⇒ RankStableI InvSqRate): ACCEPT WITH FIXABLE GAP

The proof mirrors `badPW_tendsto` (A1–A4) with `Tendsto` replaced by `I`. I checked each piece against
RankPWThm.lean:171-337:
- **A1:** `le_map_apply` + `weightLaw_map_initCol`.
- **A2:** pivot deviation from the stage-(k+1) rate theorem, plus the oppMass event via the LLN for Q (LocReg via
  `finset_sum` / `mul`). Eventual domination is absorbed by `RateIdeal.mono_eventually`.
- **A3:** exact transport through `resampleGen_law`, bounded by ExactInI at k.
- **A4:** measure exactly 0 via `colRow_null` (only Borel measurability is used).
- **Steps 1 and 3** (`limit_span`, `limit_grel` via the quadratic test) need only PB at θ* and the master theorem at
  stage u.
- **The 𝒜_loc reduction is valid:** clamping leaves moment-free maps unchanged and preserves limit pivots.

Gaps:
- The PB-at-θ* lemma (`PB.comp_pb`) needs a proof; it is the growth part of Lemma 1.2.
- `nullPW_null`'s analogue needs `limit_grel` for 𝒜 (Step 3), which uses Thm 2.2 at stage u under PivotsOKI I up to
  u. The order is fine but should be stated.

### F12. Counterexample 3.2: ACCEPT WITH FIXABLE GAP, and the gap is real

**(a) Illegal indexing.** In GenX, m_b = (1/n)Σ_i ψ_b(m_{<b}; g_i^{<b}) (`momF`: ψ_b reads `Fin b`-prefix rows). So:
- m₀ = ψ₀() is a **constant**. It cannot be (1/n)Σ g⁰_i.
- φ₁ reads m_{<1} = (m₀) only, so φ₁ cannot read any moment of g⁰.
- The program "Use 1: φ₁(m₀; u₀) = ρ(u₀ − t(m₀))" with m₀ = mean(g⁰) is therefore not a GenX program.

**Fix (keeps a single matrix A for the core):**
- Insert a repeated moment-free use: Use 0 = A𝟏, Use 1 = A𝟏 again (φ₁ ≡ 1). Use 1 has an exactly zero empirical pivot,
  so RankStableG holds for it.
- Moment m₁ = (1/n)Σ g⁰_i (ψ₁(m₀; u₀) = u₀).
- Use 2 = A with φ₂(m_{<2}; u) = ρ(u₀ − t(m₁)).
- Use 3 = Aᵀ with φ₃ = sgn(u₂)|u₂|^{1/4}.
- Use 4 = B with φ₄ = u₃².

The class Gram then has a duplicated 𝟏. With 0⁻¹ = 0 nothing changes in the analysis. The answer's "3-use (and 4-use)"
counts and T4 row 5's "(A, A, Aᵀ)" must be updated to 4 and 5 uses.

**(b) Verified after the fix:**
- **Class membership and control.** φ₁ is C^∞ on ℝ² (identically 0 on (−δ,δ)×(u₀−1,u₀+1) once t(δ) > u₀+1), bounded,
  and TP III-controlled with f = 1/t(m), φ̄ = 1+|u|.
- **Limit.** X¹ = 0, so L*₁₀ = L*₁₁ = 0 and Z¹ ≡ 0. Use 1 (now Use 2) is a zero-limit-pivot use of a matrix used later
  (via Aᵀ; `RankStableG` keys on `mat`, not on the class), and its empirical pivot is > 0 w.h.p., so **RankStableG
  fails**.
  - Z² = 0 including Ż: slot-2 c_{2t} = E[aRow_t X²] − … = 0 because X² ≡ 0, and L*₂₂ = 0.
  - Remark: Lean's integral form of Ż gives 0. TP3's Stein form E[φ₂'(Z¹)] would be ill-defined here (φ₂'(0) = ∞,
    Z¹ degenerate). The prompt fixes thetaStarG as the limit, so this is fine, but the answer should say so.
- **Step 1.** t₋ ≤ t(m) ≤ t₊ on E_m. The Mills bounds give np₋ ≥ n^{1/2}e^{−2√(2 log n)} and np₊ ≤ n^{1/2} log n, both
  checked. The Chebyshev steps are fine.
- **Step 2.** L̂₁₀ ≤ 2n^{−1/2}log n. L̂₁₁² ∈ [¼n^{−1/2}e^{−2√(2log n)}, 2n^{−1/2}log n]. η → 0 and
  q₁ ≥ n^{1/4}/(2√(2 log n)) on S₊. All checked.
- **Step 3, exact conditioning.** q₁ is σ(g⁰)-measurable and x² is σ(g⁰,a₁)-measurable.
  - Given g⁰: A = g⁰q₀ᵀ/n + ÃP_{q₀⊥}. a₁ = Ãq₁ ~ N(0, I) is independent of g⁰, because its conditional law does not
    depend on g⁰.
  - Given (g⁰, a₁): ÃP_{q₀⊥} = a₁q₁ᵀ/n + ÂP_{{q₀,q₁}⊥}, with Â independent.
  - So the displayed formula for g² = Aᵀx² is exact, with z | (g⁰,a₁) ~ N(0, ‖x²‖²_n I) and ⟨q₁,z⟩_n ~
    N(0, ‖x²‖²_n/n).
  - The ¼-Hölder bound |φ₂(u)−φ₂(v)| ≤ 2|u−v|^{1/4} holds, and E|Z|^{5/4} ≥ (2/π)^{5/8} by Jensen.
  - The bomb lower bound: c⁴L̂₁₁n/(2^{14}(log n)²) · (N₋/n) gives c⁴/(2^{16}(log n)²) n^{1/4}e^{−3√(2log n)} → ∞. The
    other three terms are O_P(L̂₁₁^{1/4}) → 0.
- **Note on general p.** For p > 2 the exponent condition is actually γ < (p−2)/p; the answer's
  γ < (p−2)/(2p) is sufficient.
- **Step 4.** g³ | W₀ ~ N(0, σ_n²I), so the e^{−u²} average → 0 ≠ 1.

**(c)** "Globally bounded/sublinear" holds for Uses 0–3; Use 4's φ = u² is not sublinear. The headline should say so.

### F13. Thm 3.3 (R1–R3): ACCEPT WITH FIXABLE GAP

**Split lemma: correct.**
- Good rows use ω_h((m*, ḡ_i), r) with the ball radius r ≤ δ, so the local bound suffices.
- Bad rows: empirical Markov gives |B_r|/n → 0, then Cauchy–Schwarz with either MomBdd (R1) or pq ≤ 2 (R3).
- The induction step g^a − ḡ^a = M(x^a − x̄^a), with the *same* matrix and orientation and ‖W/√n‖_op = O_P(1), is
  valid with transposes and needs neither resampling nor rank. This is the crux, and it is right.
- Consistency checks: Counterexample 3.2 (ℓ² error → 0 while ℓ⁴ blows up) and Counterexample 1.10 (test p = 4).

**R2.** Under OneOrientation the resampled coordinate is g^a = Σ_s L̂_as E'_s, with E'_s = E_s, or 0 when the pivot is
zero (gamRow_s = λ_s L̂_ss e_s). The Pythagorean identity Σ L̂_as² = ‖x^a‖²_n then holds with the 0⁻¹ = 0 convention.
MomBdd is a law statement, so in-law transfer is enough.

**Gaps:**
- **(a) Limit identification.** G5a (`netsor_measurable_master_rate`) converges to `∫ ψ d(limLaw mat tr σ φ̄ 1 K)`,
  not to `zG(thetaStarG)` of the moment-reading program. A lemma is needed: for the frozen program, `limLaw` equals the
  push-forward of N(0,I) under `zG(thetaStarG)`, with slot 4 = m*. `Degenerate/Bridge.lean` has the slot-0–3 bridge;
  the moment slot needs adding.
- **(b) Local bound in m.** ω_h's Borel measurability needs Lemma 1.1 under a local-in-m bound. Clamp m first, as in F6.
- **(c) Sharpness.** "Sharp at exponent 2 by Counterexample 3.2" holds after the F12 fix. Input sharpness (p_a ≤ 1) is
  shown by the quadratic Use 4.

### F14. T4: necessity table and delta

- **Row 1: REJECT.** The Vitali indicator is not a counterexample to a convergence statement. It only makes the event
  non-measurable.
  - A Vitali-type 1_V cannot be continuous γ-a.e.: a.e.-continuous functions are Lebesgue measurable. So the example
    also violates the a.e.-continuity hypothesis and is not "all other hypotheses hold".
  - Conversely, if Borel is weakened to "a.e. continuous" alone, the map is Lebesgue measurable and the theorem holds
    on the completed space.
  - Joint Borel measurability is a technical (completion) hypothesis, not a necessary one. Replace the row by that
    statement.
- **Rows 2–4(a), m-parts.** These use "m₀ = ḡ⁰" read by use 1 or by a test of m₀, which is the same indexing error as
  F12. The fix is the same dummy repeated use. After the fix:
  - 1{m₁ ≠ 0} test: average 1, limit 0.
  - x² = (1+1{m₁≠0})g⁰ with test (Bx²)²: 4 vs 1.
  - Row 4(a): m₁⁻²ρ(u−t(m₁)) gives ≥ n^{1/2}e^{−2√}/(2(log n)²) → ∞.
  - All verified.
- **Row 4(b).** In Lean's c-slot: c₂₀ = E[ξ₀Z¹] = L₁₀ = e^{1/2}, c₂₁ = L₁₁, dir₁ = (e^{Z⁰} − e^{1/2})/L₁₁. So
  Z² = L₂₂ξ₂ + e^{Z⁰}, and E e^{|Z²|} = ∞. Two caveats:
  - It violates input and test growth simultaneously.
  - It only shows the limit is undefined, not that an empirical average misbehaves.
  - It does not show that the *test* must be polynomial: with polynomial inputs Z is Gaussian and e^{|u|} is
    integrable. Restate it as "inputs of super-polynomial growth with transposes produce non-integrable limits".
- **Summary overclaims.** In internal inputs, external Θ_n "works iff Θ_n ⊥ W_n (or encoded as moments)" is false as an
  iff: R3 / Prop 1.9(3) give anticipative Θ_n in the linear/quadratic regime. Also, 𝒜_loc "captures all TP III
  parameter-controlled maps" only with a.e. frozen continuity added; P70 §1's 1{x≠y} is parameter-controlled and not in
  𝒜.

### F15. T5: ACCEPT WITH FIXABLE GAP

- Under OneOrientation, zG is linear in e. newG has no dir terms, and gamRow_s = λ_s L_ss e_s, so φ never enters zG.
- The comp_cont_lin constants are correct.
- The Young inequality is correct: qB|z|^β ≤ z²/4 + C_*. E e^{Z²/4} = √2, giving the constant
  2^{K/2}exp(K C_*(4B, β)).
- Gap: Thm 5.1(b) uses **P76 Theorem B (`netsor_controlled_master_rate`)**, which is not among the prompt's givens. It
  exists in `Measurable/Master.lean:64`, so the dependency is real, but it should be declared.
- Gap: ExpMomBdd's bad-row bound uses e^{B max(x,y)^β} ≤ e^{Bx^β} + e^{By^β} and the in-law representation. This is
  fine, but should be written.

### F16. Generalisations

- **G1: ACCEPT WITH FIXABLE GAP.** `FastRate` (`Rate/Fast.lean`) is **not** a `RateIdeal _ 2`: inv_pow fails, since
  C/(n+1)² is not O(n⁻³). So "plug into Lemma 2.1 / Thm 2.3 / Thm 3.1" needs a FastRate-specific ideal interface (mono,
  add, finset_sum, below exist) and a 2s-moment LLN. Marcinkiewicz–Zygmund is standard, but the answer only sketches
  it. Label it a sketch.
- **G2: HEURISTIC.** No proof is given for Blocks/VardimPL objects (resampling, row-map identity, pivots per dimension
  class).
- **G3: HEURISTIC.** It is unproved that the limit point lies on 𝓜_a, that the rows lie on 𝓜_a pathwise off B_n, and
  that the restricted oscillation is measurable.
- **G4** is correctly labelled heuristic.

### F17. Givens and Lean definitions

- **Misstatements of Lean definitions:** none of substance. LocReg, RankStableG / RankStableI, PivotsOKI, ParG slots,
  h* = 0, momF, thetaStarG, OneOrientation, MomBdd and the RateIdeal lemma names all match the repo.
- **Givens used beyond the prompt's list:**
  - P76 Thm B (exists in Lean).
  - `Rate.lln_pi_fourth` and the `Rate/Master.lean` machinery (exist).
  - NoRank's `MomBdd` (exists).
  - Pathwise `pivot_zero_of_ranks` (exists).
- **The one substantive misuse is the GenX moment-indexing convention** (F12, F14).

## Objections a retry must address

1. **GenX indexing.** In GenX, m_b reads only g^{<b}, and φ_a reads m_{<a}; so m₀ is a constant and φ₁ cannot read a
   moment of g⁰. Rewrite Counterexample 3.2 with a repeated moment-free use: Use 0 = Use 1 = A𝟏,
   m₁ = mean(g⁰), Use 2 = A with ρ(u₀ − t(m₁)), Use 3 = Aᵀ with sgn|u|^{1/4}, Use 4 = B with u². Redo the use counts in
   the summary and T4 row 5. Apply the same fix to the m-parts of T4 rows 2, 3 and 4(a).
2. **T4 row 1 (Borel measurability) is wrong.** The Vitali indicator is not a.e.-continuous, so it violates another
   hypothesis. With a.e. continuity, Lebesgue measurability is automatic and the theorem holds on the completed space.
   Replace the row with "technical (completion) hypothesis, not necessary".
3. **Thm 2.5(2), rank half.** Exhibit and verify an 𝒜 program with Σ_n P_n(A_n(ε) ∩ B_n) = ∞ for some ε (rank failure
   ≍ 1/n that moves a test by ≥ ε), or relabel the rank half heuristic. Drop "even for smooth bounded maps" unless
   proved.
4. **Proof order of Thm 2.2 and Thm 1.7.** State and prove Thm 2.2 for the global class 𝒜 (2.2a) independently, then
   Thm 1.7, then Thm 2.2 for 𝒜_loc (2.2b). The current text is circular.
5. **Test radius in Thm 1.7(3).** Cover by {∃ b ≤ K : |m̃_b − m*_b| ≥ min(δ_f, δ_min)}. As written, off E_K^bad,
   clamp_{δ_f} may not be the identity when δ_f < δ_min.
6. **Local bounds before Lemma 1.1.** Lemma 1.1 is applied to maps bounded only locally (in Θ in Prop 1.8, in m in the
   R1–R3 split lemma). Clamp first, or prove a local version of Lemma 1.1(1) for radii ≤ δ.
7. **Frozen-limit identification for R1–R3.** Prove that G5a's limit `limLaw mat tr σ φ̄ 1 K` for the frozen program
   φ̄_a = φ_a(m*; ·) equals the push-forward of N(0,I) under zG(thetaStarG) of the moment-reading program. Extend
   `Degenerate/Bridge.lean` with the moment slot.
8. **Single-preimage transport in Thm 2.3.** State explicitly that the deviation event minus B_n equals gvarsT⁻¹(S_n)
   for a single Borel S_n (at fixed n and ϑ), and that its resampled counterpart is resGen⁻¹(S_n), identified pointwise
   via rowInv_all / empGramM_eq. Say that the constants C_k(ε) are existential, not explicit.
9. **Prop 1.9(1).** Define rank stability of the Θ_n-driven program precisely: limit pivots at Θ̊, empirical pivots at
   (W_n, Θ_n).
10. **Unproved Cor 2.4 aside.** Remove or prove the `YangRankStableCond` claim.
11. **Summary overclaims.** "Works iff Θ_n ⊥ W_n" contradicts Prop 1.9(3) and R3. "All TP III parameter-controlled maps"
    needs "whose frozen map is a.e. continuous".
12. **T4 row 4(b).** It violates two hypotheses and shows only an infinite limit. Restate it, or give a test-growth-only
    example where the empirical average fails to converge to a finite limit.
13. **G1.** FastRate is not a `RateIdeal _ 2`; provide the ideal interface and a 2s-moment LLN, or relabel it a sketch.
    **G2 and G3** must be labelled heuristic.
14. **Ż convention in 3.2.** State that the limit uses thetaStarG's integral form of the Ż coefficients (giving
    Z² = 0), since TP3's Stein form E[φ₂'(Z¹)] is ill-defined at the degenerate Z¹ ≡ 0.
15. **Dependency on P76 Thm B.** Declare it in T5 (it is outside the prompt's givens; it exists at
    `Measurable/Master.lean:64`).

## What is safe to formalise in Lean now

These statements are safe as stated:
- Lemma 1.1, as Module 1 `Osc.lean`, with the global PolyBdd hypothesis.
- Lemma 1.2 (`LocReg.comp_cont`) and `PB.comp_pb`.
- Corollary 1.6 (`PExpr.ae_continuousAt_of_noKinkAtom`, giving `LocReg.eval` as a corollary).
- Corollary 1.5 (`paramCtrl_imp_classALoc`).
- Lemma 2.1 (`lln_param_reg_rate`, `lln_param_reg_I`).
- Theorems 1.4 / 2.2a for the global class 𝒜 in any `RateIdeal I 2` under `RankStableI I` (row-only tests first;
  moment-reading tests via an appended stage).
- Theorem 2.3 without external parameters, i.e. the off-B_n O(n⁻²) decomposition (l = 0).
- Theorem 2.5(1) with l = 0, plus Cor 2.4 (Yang bridge for PB at θ*).
- Theorem 3.1 (DegMomentFree ⇒ RankStableI InvSqRate) on the global class, then via the clamp.
- Theorem 1.7 with objection 5 applied, and after objection 4's reordering.

These are safe once objections 6 and 7 are done: Prop 1.8, and Theorem 3.3 (R1, R2, R3). R3 is the highest-value new
statement.

Counterexample 3.2 is mathematically sound but should be formalised only in its corrected (objection 1) form. It, and
Counterexample 1.10 (Kronecker density), are heavy, and lower priority than the positive theorems.

Do not formalise yet: T4 row 1, Thm 2.5(2)'s rank half, G1–G3, and the Prop 1.9(1) / Θ-uniform parts until objection 9
is settled.
