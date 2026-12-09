# Referee report on P447b-neon (G5b retry: corrected parameter-controlled NETSOR⊤⁺ master theorem)

Referee: Claude (read-only). I read the whole answer. Lean objects checked against it:
- `General/X/MDefs.lean`: `newRowStar` slots 0-4, `thetaStarG`, `inpM`.
- `Degenerate/{Bridge,FrozenLimit,Defs}.lean`: `rel_thetaStarG`, `zG_rel`, `phiFrozen`, `thetaStar_frozen`, `zG_frozen`, `empPivot`, `RankStableG`.
- `Measurable/{IdentifyRow,IdentifyHat,IdentifyAdjoint,PLLimit}.lean`: `zRow`, `limLaw_eq_map_zRow`, `dotL_mem_oppSpan`, `adjoint`, `limLaw_eq_map_zG`.
- `NoRank/{Defs,Zdot}.lean`: `MomBdd`, `RankStableOpp`, `mom_gvar_le_zdot`, `zdotMom_of_dir`, `tight_mom_ansR`.
- `Rate/{Defs,Master,Fast}.lean`: `RateIdeal`, `PivotsOKI`, `thetaHatGM_cvI_deg`, `FastRate`.
- `ProgramsAS/{YangDefs,Yang}.lean`: `YangRankStableCond`, `rankStableI_summable_of_yangCond`.
- `Stability/OpNorm.lean`: `opNormBoundC_eight`.

Every cited lemma name exists.

## Overall verdict

**A substantial improvement. Every priority objection (4, 5, 6, 7, 1) is resolved, and the positive core is now sound and formalisable.** The core is Lemmas 1.1/1.2, Theorems 1.4/1.7/2.2a/2.2b/2.3/2.5, Theorem 3.1, the new Lemma 3.3a and R1/R2/R3 with S_bdd = ∅. The rank half of Thm 2.5(2) now has a complete, verified program.

Three things must change:
- **One false claim in the hardened R3.** The parenthetical "likewise for any S_bdd whose coordinates' inputs do not read anticipative Θ_n" fails. An explicit counterexample is in F7.
- **The T4 row 1 replacement reaches the right conclusion with a wrong argument** (F9).
- **Row 4(b) is still not a necessity witness** (F9).

Smaller overclaims:
- R3 says "no rank hypothesis" although its condition (ii) carries a pivot hypothesis.
- The "deep-learning consequence" paragraph and the matching lines in G4 / §4.1 are heuristic.

## Objection table

| # | Objection | Verdict | Reason |
|---|---|---|---|
| 1 | GenX indexing | **RESOLVED** | 3.2 is legal. Use 1 = A𝟏 duplicate (empPivot₁ ≡ 0, λ*₁ = 0, dir₁ = 0); m₁ = ψ₁(m₀; u₀) reads g^{<1}; φ₂ reads m_{<2}. Counts are now 4/5 uses. T4 rows 2, 3 and 4(a) use K = 1 with m_{≤K}, or a dummy use; all legal. |
| 2 | T4 row 1 | **PARTLY** | The row now says "technical, not necessary", as asked. The supporting argument is wrong. 𝒜 asks for continuity only at the points (m*_{<a}; Z^{<a}(ξ)). That set is typically Lebesgue-null in ℝ^{2a}: m is frozen at m*, and Z is degenerate. The executed law of (m_n, g_i) is singular too (m₀ is a constant; repeated G-vars). So "continuous γ_a-a.e. on ℝ^{2a} ⇒ Lebesgue measurable ⇒ agrees a.e. with a Borel map ⇒ holds on the completion" does not apply. (The previous report's phrasing of objection 2 was itself loose.) |
| 3 | Thm 2.5(2) rank half | **RESOLVED** | The explicit program with t(m) = √(3 log(e+1/m²)) is verified line by line (F6). "Even for smooth bounded maps" is now attached only to the Θ half. |
| 4 | Proof order 2.2/1.7 | **RESOLVED** | 1.4 proves GlobalStage(ProbRate). 1.7 proves GlobalStage(I) ⇒ 𝒜_loc. 2.2a is independent of 1.7, and 2.2b = 2.2a + 1.7. The order is acyclic. |
| 5 | Test radius | **RESOLVED** | E_K^test = {∃ b ≤ K : \|m̃_b − m*_b\| ≥ min(δ_f, δ_min)} contains E_K^bad. Off it both the program agreement and clamp_{δ_f} = id hold. The same fix is applied in Thm 2.3. |
| 6 | Local bounds before Lemma 1.1 | **RESOLVED** | Θ-clamp in Prop 1.8(2), (m, Θ)-clamp in the split lemma, osc_properties_ctrl in T5. Each clamped map is globally PolyBdd (or controlled) and equals the original on an open neighbourhood of the limit points. |
| 7 | Frozen-limit identification | **RESOLVED** | Lemma 3.3a is correct; checked against the Lean objects (F5). |
| 8 | Single-preimage transport | **RESOLVED** | S_n(ϑ) = S_n^dev \ S_n^rank. The transported event is gvarsT⁻¹(S_n), identified pointwise as resGen⁻¹(S_n). The constants are stated to be existential. |
| 9 | Prop 1.9(1) definition | **RESOLVED** | Limit pivots at Θ̊, empPivot_u(W_n, Θ_n) and B_n(Θ_n) are all defined; I-rate and eventual-a.s. versions are given. |
| 10 | YangRankStableCond aside | **RESOLVED** | Cor 2.4(3) gives a joint clamped/unclamped induction that mirrors Lean's `rankStableI_summable_of_yangCond`. The original program's Gram converges summably off E^bad_u; the a.s. premise follows by Borel–Cantelli 1, the summability conclusion by Borel–Cantelli 2. Correct. |
| 11 | Summary overclaims | **RESOLVED** | Both phrases are fixed. New overclaims appear elsewhere (F7(b), F7(c)). |
| 12 | Row 4(b) | **PARTLY** | Row 4(c) is a correct new test-growth-only counterexample with a finite limit (F9). Row 4(b) is still not a necessity witness (F9). |
| 13 | G1/G2/G3 | **RESOLVED** (G1 with a Lean gap) | G2/G3 are now labelled heuristic. G1 gives a correct 2s-moment LLN and the `PowRate s` ideal. Instantiating the stage machinery needs the order-2 plumbing (`RateIdeal I 2`, `lln_param_I`) generalised to order s. The text says "running Thm 2.2a/b, 2.3, 3.1 in PowRate s" without noting this. |
| 14 | Ż convention | **RESOLVED** | Stated at Use 3 of 3.2. |
| 15 | P76 Thm B dependency | **RESOLVED** | Declared in Thm 5.1(b); the ExpMomBdd bad-row bound is written out. |

## Result table

| Result | Verdict |
|---|---|
| Def 1.1 (𝒜, 𝒜_loc) | ACCEPT |
| Lemma 1.1 (oscillation) | ACCEPT (unchanged) |
| Lemma 1.2 (`LocReg.comp_cont`, `PB.comp_pb`) | ACCEPT |
| Prop 1.3 | ACCEPT (the F3 gap is fixed: continuity of B_c(·, e) is now in the a.e. set) |
| Thm 1.4 | ACCEPT (moment-reading tests via Θ⁺ = ParG K × ℝ) |
| Cor 1.5, Cor 1.6 | ACCEPT |
| Thm 1.7, Cor 1.7b | ACCEPT |
| Prop 1.8 (1), (2) | ACCEPT |
| Prop 1.9 (1)–(3) | ACCEPT |
| Counterexample 1.10 | ACCEPT (unchanged) |
| Lemma 2.1 | ACCEPT (unchanged) |
| Thm 2.2a, Thm 2.2b | ACCEPT |
| Thm 2.3 | ACCEPT |
| Cor 2.4 (1)–(3) | ACCEPT |
| Thm 2.5 (1) | ACCEPT |
| Thm 2.5 (2), both halves | ACCEPT |
| Thm 3.1 | ACCEPT |
| Counterexample 3.2 (legal form) | ACCEPT |
| Lemma 3.3a | ACCEPT (minor write-up points in F5) |
| Split lemma (mixed growth) | ACCEPT |
| Thm 3.3 R1 | ACCEPT |
| Thm 3.3 R2 | ACCEPT |
| Thm 3.3 R3, S_bdd = ∅ (including anticipative Θ_n) | ACCEPT |
| Thm 3.3 R3, general S_bdd | ACCEPT WITH FIXABLE GAP: delete the false anticipative-Θ parenthetical (counterexample in F7); reword "no rank hypothesis" |
| R3 "deep-learning consequence" | HEURISTIC (overclaim; F7(c)) |
| T4 §4.1 | ACCEPT WITH FIXABLE GAP (repeats the training-dynamics overclaim) |
| T4 row 1 | ACCEPT WITH FIXABLE GAP (conclusion fine, justification false) |
| T4 rows 2, 3, 4(a), 4(c), 5, 6, 7 | ACCEPT |
| T4 row 4(b) | REJECT as a necessity witness (keep only as a remark on integrability of the limit) |
| T5 (osc_ctrl, LocRegCtrl, Thm 5.1 (a), (b)) | ACCEPT |
| G1 | ACCEPT WITH FIXABLE GAP (Lean order generalisation) |
| G2, G3, G4 | correctly labelled heuristic (but G4's preamble repeats the training overclaim) |

## Details

### F1. Thm 1.7 / 2.2a / 2.2b (priority a)

**GlobalStage(I) and the induction.**
- GlobalStage(I) is stated for the *global* class at every stage u ≤ K under `PivotsOKI I … K u`. This matches `thetaHatGM_cvI_deg (hk0 : k0 ≤ K) (hOK : PivotsOKI I … K k0)`, whose induction is stagewise.
- In Thm 1.7 the induction step uses GlobalStage at stage u only for moments b < u. E_u^bad involves only b < u.
- `empPivot_u` reads x^u, which reads m_{<u}, so {empPivot~_u ≠ 0} ⊆ E_u^bad ∪ {empPivot_u ≠ 0}. This is non-circular.
- At u = K, m_K agrees as well, because δ_min ≤ δ'_K.

**Clamp radius.**
- E_K^test with δ_* = min(δ_f, δ_min) is correct.
- Off E_K^test the programs agree, and every \|m̃_b − m*_b\| < δ_f with b ≤ K (m_K included), so the clamp of f is the identity.

**Thm 2.2a.** The transcription of `Rate/Master.lean` (LocPL→LocReg, `lln_param_I`→`lln_param_reg_I`, `integral_init_mul_last_meas`, which exists) is plausible. Moment-reading tests go through Θ⁺ with the slot `m̂_K`.

### F2. Local bounds (priority b)

**Prop 1.8(2).**
- f^cl(u; Θ) = f(u; clamp_{Θ̊,δ}(Θ)) is globally PolyBdd in u and equals f on ℝ^K × B(Θ̊, δ).
- U_r has r ≤ δ/3. Domination holds because both points lie in B((u+w, Θ̊), 2r).
- The upper bound uses B(·, 2r) ⊆ B((u, Θ̊), 3r), on which \|f^cl\| ≤ C(1 + δ + ‖u‖)^p.
- The Lipschitz bound K·M₀/r and dominated convergence are correct.

**Split lemma.**
- h^cl (clamped in m) is globally PolyBdd, with exponent p₁ ∨ (p₂ + ⌈α⌉) ∨ 2/q.
- Good rows use ‖(m, g_i) − (m*, ḡ_i)‖ < r ≤ δ, where h = h^cl.
- The three-factor Hölder bound checks out: 1/(2s′) + 1/(2s′) + 1/s = 1, and q α s = 2.
- The pure-S^c term uses (1+x)² ≤ 4(1 + y² + z²).
- All correct.

### F3. Thm 2.3 and Cor 2.4(3)

- The single preimage S_n^dev \ S_n^rank is stated as required.
- Clamp extension: {empPivot~_u ≠ 0} \ B_{n,u+1} ⊆ E^bad_{n,u} \ B_{n,u}, so the induction on B^cl \ B is right.
- Cor 2.4(3): in `YangRankStableCond` the a.s. premise covers Gram entries a, b ≤ u at stage u. These follow from the clamped program's `empGram_cvI` analogue plus agreement off E^bad_u (b < u). Correct.

### F4. Thm 3.1

- The reduction through the clamp is valid. DegMomentFree survives the clamp because moment-free maps are unchanged.
- The order of step 3 (`limit_grel_A` from Thm 2.2a at stage k+1 ≤ u) is now stated.
- `PB.comp_pb` is now Lemma 1.2(2).

### F5. Lemma 3.3a (priority c): ACCEPT

I checked the identity against the Lean objects.

**(1) Pointwise identity of the row maps.**
- `phiFrozen mat tr σ φ ψ K = phiMF φ̄` definitionally (funext). φ̄_a := φ_a(momStar_{<a}; ·) for a < K and 0 otherwise, which is exactly `phiFrozen`'s `if a < K` branch.
- `thetaStar_frozen` / `zG_frozen` (k ≤ K, slot 4 = `momStar` via `pg_star4_eq`) give GenX.thetaStarG(phiFrozen, ψ) = GenX.thetaStarG(φ, ψ) and equal zG.
- `rel_thetaStarG` relates Programs.thetaStarG φ̄ to GenX.thetaStarG(phiMF φ̄, psi0) on slots 0–3. In `newRowStar` (MDefs:93-102), ψ appears only in slot 4, and `inp_eq_inpM` holds for any θ′ (phiMF ignores slot 4). So the proof goes through with psi0 replaced by any ψ, as claimed.
- `zG_rel` then gives the pointwise identity. Correct.

**(2) a.e. identity with `zRow`.**
- `limLaw … 1 k = (stdPi k).map (zRow … 1 k)` is `limLaw_eq_map_zRow` (IdentifyRow:57), which needs only measurability.
- Induction: Gram(θ*) = popGram(limLaw) by the IH and stage invariance (`popGram_stage`). Hence L* = cholStar and Ẑ* = `zHat` pointwise.
- Ż*_k = Σ_t α_{k,t} dir_t. The telescoping α_{k,t} = E[ξ_t X*_k] uses:
  - slot 2, c*_kt = E[ξ_t X_k] − Σ_u L_ku E[ξ_t dir_u] (aRow_t = ξ_t since h* = 0);
  - λ_s c*_st = E[ξ_t dir_s] for usedLater s (true, since s < k shares k's matrix);
  - E[ξ_t dir_s] = 0 for t > s (dir_s depends on ξ_{<s}), and dir_s ≡ 0 for zero pivots (λ = 0⁻¹ = 0).
- Both Ż's lie in the span of the opposite-class inputs and have equal inner products with its generators: the starred one by ⟨X_a, dir_t⟩ = L_at, the row one by `Measurable.adjoint` at θ ≡ 1. So they agree in L². This is the `gram_normal` pattern already in IdentifyAdjoint.

**Minor write-up points (not gaps).**
- (i) Say that the a.e. equality is lifted from γ_k to γ_{k+1} via `stdPi_map_init` / `ae_of_ae_map`.
- (ii) The law equality needs `Programs.zG` to be measurable, which holds for Borel φ̄.
- (iii) "φ̄ satisfies TestClass" should read "the frozen program admits a `TestClass` (polyClass: φ̄ PolyBounded)".

This lemma strictly generalises `PLLimit.limLaw_eq_map_zG`, which needs PL. It is the right first module of the rank-free work.

### F6. Counterexample 3.2 and the rank half of Thm 2.5(2) (priority d)

**3.2 (legal form) is verified again.**
- Limits: X¹ ≡ 1, L*₁₀ = 1, L*₁₁ = 0, λ*₁ = 0, dir₁ = 0, Z¹ = ξ₀. X² = φ₂(0, 0; ·) ≡ 0. For Use 3 (Aᵀ), X³ = φ₃(Z²) ≡ 0, so L*₃₃ = 0 and c*_{3t} = E[ξ_t · 0] − Σ L*_{3u}(…) = 0, giving Z³ ≡ 0. The Ż convention (integral form) is stated.
- RankStableG fails at Use 2. It is keyed on `mat`, and A is used later at Use 3.
- Step 1 thresholds: on E_m, 1/m₁² ∈ [n/(log n)², n(log n)²], so t² ∈ [log n − 2 log log n, log n + 2 log log n + log 2].
- Gram on the A-class with the duplicate 𝟏: L̂₂₁ = (Γ̂₂₁ − L̂₂₀L̂₁₀)·0 = 0. The residual of x² is taken against 𝟏 alone.
- Step 3 decomposition: Aᵀx³ = 𝟏⟨g⁰, x³⟩_n + q̃₂⟨a₂, x³⟩_n + P_{V⊥}Âᵀx³, where V = span{𝟏, q̃₂} is orthonormal in ⟨·,·⟩_n. This is exactly the displayed formula.
- The Hölder perturbation, the bomb lower bound c⁴/(2¹⁶ (log n)²) · n^{1/4} e^{−3√(2 log n)}, and Step 4 are all correct.

**Thm 2.5(2) rank half (new) is verified.**
- **p̃_n.** On E_0, t² ≥ 3 log(n/(2 log n)). The union bound with the deterministic lower threshold gives p̃_n ≤ 1/n + (2 log n)^{3/2} n^{−1/2} → 0.
- **Spike events F_i.**
  - On F_i, m₁ ∈ [1/(2√n), 2.5/√n] (t₁ + 2 ≤ √n/2), so e + 1/m₁² ∈ [n/9, 5n] and t ∈ [t₀, t₁]. Hence x² = e_i exactly.
  - The Gram matrix (1, 1, 1/n; 1, 1, 1/n; 1/n, 1/n, 1/n) gives L̂₂₀ = 1/n, L̂₂₁ = 0, L̂₂₂ = √(n−1)/n, and q̃_{2,i} = √(n−1).
  - The F_i are pairwise disjoint because t₁ + 1 > t₀.
  - P(G_{−i}) ≥ 1/5: Φ(2) − Φ(1/2) ≈ 0.286, the tail term is 27 n^{−1/2}, and the Chebyshev term is O(1/n).
  - P(Z ∈ [t₁+1, t₁+2]) ≥ φ(t₁+2) ≥ e^{−5}(2π)^{−1/2} n^{−3/2} e^{−4√log n}.
  - Σ_n n^{−1/2} e^{−4√log n} = ∞. The "≥ c₀ n^{−3/4}" step holds only for astronomically large n (log n ≥ 256) and is not needed.
- **Conditional shift.**
  - g² = g⁰/n + L̂₂₂a₂, with a₂ ⊥ g⁰ (exact conditioning, also on σ(g⁰)-events).
  - The η-perturbation term is O(n^{−1/8}).
  - The bomb is ≥ (c/8) n^{1/8} in ‖·‖_{4,n}, and the other three terms are ≤ 3, so (1/n)Σ(g³)⁴ ≳ n^{1/2}.
  - For Use 4, Markov on the bounded average gives the bound.
- **Yang a.s.** Off B̃_n, x² = x³ = x⁴ = 0, and every subfamily rank equals its limit rank, including the duplicate 𝟏 and the zero vectors.
- **Coupling.** The coupling by U ~ Unif has the exact marginals, and U > p̃_n eventually.

Correct.

### F7. R1, R2, R3 (priority c): hardening attempts

**What survives (and is the most valuable content).**
- The ℓ² propagation ‖g^a − ḡ^a‖_n ≤ ‖W/√n‖_op ‖x^a − x̄^a‖_n uses the same matrix and orientation on both sides. It is pathwise, independent of rank and of Θ, and valid with transposes. The op-norm bound exists in Lean (`opNormBoundC_eight`), and the propagation pattern is `Stab.gvars_msClose` / `frozen_close`.
- Quadratic tests then follow from uniform integrability of the frozen squares (G5a plus Lemma 3.3a).
- I tried to break S_bdd = ∅ with transposes amplifying a non-row-wise perturbation: Counterexample 3.2 at linear inputs (φ₃ = u). There ⟨a₂, x³⟩ ≈ L̂₂₂, so the bomb is L̂₂₂q̃₂ = x² − L̂₂₀𝟏, which is bounded, and every quadratic average converges.
- I also tried Counterexample 1.10 / anticipative Θ: the spike n^{3/8} at one coordinate is ℓ²-negligible (n^{−1/4}).
- Neither breaks R3 at S_bdd = ∅. The sharpness examples are consistent with it.

**R3 condition (ii) is sound.**
- `mom_gvar_le_zdot` splits g^k into Σ_s L̂_ks a_s (with L̂_ks² ≤ ⟨x^k, x^k⟩_n and answers of bounded moments, `tight_mom_ansR`) and the Ż terms ⟨a_t, x^k⟩_n q_t.
- The Ż terms involve only x^k and the empirical GS directions q_t of the opposite class. Earlier same-class uses with vanishing pivots therefore do no harm.
- Under (ii), every opposite-class v ≤ t < k has bounded-moment x^v (growth through S_bdd). Its pivot is either exactly 0 w.h.p. (q_v = 0) or → L*_vv ≠ 0. The Gram entries converge by the split lemma (x^{v₁}x^{v₂} is a pure-S polynomial), and Cholesky is continuous on the exact-zero-pivot event.
- So the q_t have bounded moments (`zdotMom_of_dir`).
- R2 follows: RankStableOpp gives (ii) for every c with S_bdd = all.

**(a) FALSE claim, R3 first sub-bullet: "(and likewise for any S_bdd whose coordinates' inputs do not read anticipative Θ_n)".**

The MomBdd step for c ∈ S_bdd uses exact resampling of the executed *prefix* up to c (`tight_mom_ansR` needs `GenX.Meas X`). That fails as soon as any *upstream* input reads Θ_n(W).

Counterexample. Independent C, B, Θ ∈ ℝ², Θ̊ = 0.
- **Uses.**
  - Use 0 = C𝟏.
  - Use 1 = C with x¹ = g⁰ + 1{Θ₂≠0} Θ₁ cos(g⁰/Θ₂). This is the class-𝒜, linear-growth, TP III-controlled map of 1.10.
  - Use 2 = B with x² = g¹. This input is linear and Θ-free, and B is never transposed, so 2 ∈ S_bdd by (i). Use 0 ∈ S_bdd by (i).
- **Choice of Θ_n.** Θ₁ = n^{−1/8}. Θ₂ ∈ (0, 1/n) ∩ ℚ is chosen Borel-measurably in (W_C, W_B), by the Kronecker argument of 1.10, so that sgn((BC)_{1j}) cos(g⁰_j/Θ₂) ≥ 1/2 for all j.
- **Spike.**
  - Write g² = BCg⁰ + n^{−1/8} BCδ with δ_j := cos(g⁰_j/Θ₂). Then g²₁ ≥ (BCg⁰)₁ + ½ n^{−1/8} Σ_j \|(BC)_{1j}\|.
  - Given B's first row, the (BC)_{1j} are iid N(0, ‖B₁‖²/n) with ‖B₁‖² → 1, so Σ_j \|(BC)_{1j}\| ≈ 0.8√n.
  - (BCg⁰)₁ = O_P(1) by its second moment.
  - Hence g²₁ ≳ 0.39 n^{3/8} and (1/n)Σ(g²_i)⁴ ≳ 0.02 n^{1/2} → ∞.
- **Limit.** E(Z²)⁴ = 3(E(X²)²)² < ∞.
- **Hypotheses.** Every hypothesis of the parenthetical holds:
  - φ₁ is (S, 2)-admissible as a pure-S linear map;
  - φ₂ = u₁ is pure-S^c linear;
  - the test u₂⁴ is pure-S;
  - all maps are jointly continuous at the limit;
  - Θ_n → 0 deterministically.

**Fix.** Allow anticipative Θ_n only when S_bdd = ∅, or when no input at any stage ≤ max S_bdd reads Θ_n (the executed prefix is then Θ-free and resampling applies).

**(b) Wording.** R3 says "converge … with no rank hypothesis", but condition (ii) contains "P_n(empPivot_t ≠ 0) → 0" for zero-limit-pivot t. Say instead "no rank hypothesis beyond (ii); none at all when S_bdd uses only (i), or S_bdd = ∅".

**(c) The deep-learning consequence is heuristic and partly wrong.**
- No GenX encoding of multi-step training is given. SignSGD / sgn applied to *matrix* updates is not NETSOR⊤.
- Steps and sgn need no-atom conditions at the limit for 𝒜.
- "Forward nonlinearities may have arbitrary polynomial degree" fails for the backward *inputs* φ′(h)·g_bwd when φ′ is unbounded. That is a mixed term with α = 1, which q = 2 admissibility forbids (α < 1 strictly). Only the backward *moments* (q = 1, α = 1 < 2) are covered.
- Label the paragraph heuristic and remove the claim from §4.1, G4 and the executive summary.

**R1:** (⇐) the split lemma with S = all; (⇒) the test ‖u‖^q; ZdotMom ⇒ MomBdd through `momBdd_of_zdotMom`, with the input mean squares supplied inductively by the split lemma. Correct.

### F8. Prop 1.9, Cor 1.5, Prop 1.3

All three are correct as revised. In Prop 1.9(2), the local bound follows from continuity of H at m*.

### F9. T4 (priority e)

**Row 1.**
- Keep the verdict "technical, not shown necessary". Replace the argument by the following.
  - Borel measurability is used for exact resampling (`resampleGen_law` needs `GenX.Meas`) and for the measurability of the events.
  - The pathwise oscillation arguments (Lemma 1.1, the split lemma) need no measurability of φ.
  - No counterexample in outer probability is known.
- Delete "γ_a ~ Leb … theorem holds on the completed space". The continuity hypothesis is on a typically null set of ℝ^{2a}, and the executed laws are singular.

**Row 2.**
- u-part: x² = (1 + m₁)𝟏 lies exactly in span{𝟏}, so the empirical pivots are 0. The test 1{u₀ ≠ u₂} is discontinuous on Z⁰ = Z².
- m-part: K = 1, test 1{m₁ ≠ 0}.
- Both are single violations. ACCEPT.

**Row 3.**
- u-part: x³ = 2𝟏, limit X³ = 1.
- m-part: Use 2 = B, x² = (1 + 1{m₁ ≠ 0})g⁰. The answer gives 4 against the prediction 1. Use 1 is not "used later" (A is not reused), so RankStableG is vacuous.
- ACCEPT.

**Row 4(a).**
- f is C^∞ and identically 0 near m₁ = 0; only the local uniform bound fails.
- The bound ≥ (n/(log n)²) · ½ p₋ ≥ n^{1/2} e^{−2√(2 log n)} / (2(log n)²) holds on E_good.
- ACCEPT.

**Row 4(b): REJECT as a necessity witness.**
- With x¹ = e^{(g⁰)²/5} and x² = g¹ on Aᵀ, Ż² = X¹, so E(Z²)⁴ = E e^{4Z²/5} = ∞.
- The claim "(1/n)Σ(g²)⁴ → +∞" is only sketched ("Ż conditioning + Fatou"). Even if true, it agrees with the infinite limit: no failure of convergence is exhibited.
- Polynomial input growth is not necessary in general: T5 proves controlled growth under OneOrientation.
- Restate as "with transposes, super-polynomial inputs can make the limit non-integrable", or find a bounded-test failure.

**Row 4(c): ACCEPT.**
- Inputs are bounded and continuous; OneOrientation holds; the zero empirical pivots are exact.
- The test e^{u²/2}/(1+u²) has E = √(π/2).
- α(m₁) ≥ (2 log n)^{−1/2} on {\|m₁\| ≥ 1/(√n log n)}.
- P(M_n < x_n) ≤ e^{−√log n / 4}, since φ(x_n) = log n / (n√(2π)).
- The exponent is ≥ log n − log log n + 1.06√log n, so the average ≥ e^{√log n} / (log n (1 + 16 log n)) → ∞.
- This is a correct and instructive test-growth-only failure.

**Rows 5–7: ACCEPT.**

### F10. T5, G1

**T5: ACCEPT.**
- Under OneOrientation, zG is linear in e.
- The comp_cont_lin constants and the Young constant are correct.
- The ExpMomBdd induction is correct: on {‖x^a‖² ≤ M}, Cauchy–Schwarz plus the iid answer rows, then M → ∞.

**G1.**
- The 2s-moment bound E(ΣX)^{2s} ≤ s^{2s+1} n^s E X^{2s} is correct: there are ≤ n^m m^{2s} tuples with m ≤ s distinct indices, and Hölder bounds each term.
- `PowRate s` is a `RateIdeal _ s`, and FastRate ↔ ∀ s, PowRate s.
- Gap: the existing stage machinery is stated for `RateIdeal I 2`. Running it "in PowRate s" needs an order-generic refactor of `lln_param_I` / `thetaHatGM_cvI_deg` (the order enters only through the LLN term). Say so.

## Safe to formalise now

These are sound as stated, or with the listed one-line corrections. The order follows the answer's T6 modules.

1. **Module 1–2:** Lemma 1.1; Lemma 1.2 (`LocReg.comp_cont`, `PB.comp_pb`); Cor 1.5; Cor 1.6.
2. **Module 3:** Lemma 2.1 (`lln_param_reg_rate`, `lln_param_reg_I`).
3. **Modules 4–6:** Thm 1.4 and Thm 2.2a for the global class 𝒜 in any `RateIdeal I 2` (moment-reading tests via Θ⁺). Thm 2.3 with l = 0 first, then ϑ-uniform. Thm 2.5(1).
4. **Module 7:** Thm 1.7 (abstract GlobalStage(I) form), Cor 1.7b, Thm 2.2b. Prop 1.8 (after the Θ-clamp). Prop 1.9(1)–(2) with the stated Θ_n-driven rank stability.
5. **Module 8 (highest value, unblocks the rest):** Lemma 3.3a (`rel_thetaStarG_gen`, `zG_eq_zRow_ae`, `limLaw_frozen_eq_map_zG`). Add the a.e.-lift and measurability notes of F5.
6. **Module 9:**
   - Thm 3.1, `rankStableI_invSq_of_degMomentFree_A`.
   - Cor 2.4(1)–(3).
   - The mixed-growth split lemma.
   - Thm 3.3 R1, R2, and R3 with these corrections: (a) delete the anticipative-Θ parenthetical, allowing anticipative Θ_n only for S_bdd = ∅ or for programs whose inputs up to max S_bdd are Θ-free; (b) reword "no rank hypothesis" to "no rank hypothesis beyond condition (ii)".
   - R3 with S_bdd = ∅ (linear inputs, quadratic moments/tests, arbitrary transposes, anticipative Θ_n), which is also Prop 1.9(3), is the top new statement; formalise it first. It reuses `opNormBoundC_eight` and the `gvars_msClose` pattern.
7. **Lower priority, sound:** T5 Thm 5.1 (a), (b). Counterexample 3.2 (legal form). Thm 2.5(2) (both halves). Counterexample 1.10. T4 rows 2, 3, 4(a), 4(c).
8. **After a refactor:** G1, once the rate machinery is order-generic.

**Do not formalise:**
- T4 row 1's completion argument;
- row 4(b) as a necessity claim;
- the R3 "deep-learning consequence" and its echoes in §4.1, G4 and the summary;
- G2–G4.
