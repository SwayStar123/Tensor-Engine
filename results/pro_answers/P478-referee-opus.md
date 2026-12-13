# P478 referee (native Opus, 2026-12-13): answer P478-opus.md

Givens: P449 §1, P446b-referee, P449b2-referee, P454-referee-opus (A1, A2, A7, A10, A11, A13, S11). Lean names were
checked with git grep in this worktree, and their statements were read. They exist and say what the answer uses:
`borel_feedback_master`, `borel_feedback_constant` (= Cor 1.1A, full-row H1 under `ConstantHyp`), `ConstantHyp`
(relation off one law-null set for all t near θ*), `HybridHyp`, `Program.exact`, `TestRate`, `ScalarRate`,
`badRate`, `frozenEmbed`, `Standing`, `code_decoding` (+ `code_independent`), `independentMoment`,
`CodeOscillation` (+ `code_oscillation`), `gaussianColumn_injective_ae`, `gaussianColumn_mean_ne_zero`,
`ProgramResampling.lean`, `resampleGen_joint` (Programs/General/X/LawG.lean), `vardim_feedback_local`,
`vardim_feedback_box`, `vardim_initial_scalars_balanced_rate_identity_holds`, `netsor_measurable_master_rate`.
`PRate`, `ExactConst`, `SupportHyp`, `Program.patch` do not exist; they are proposed names. No numerics were needed:
every step is a short exact argument and was re-derived by hand.

## Verdicts

| # | Verdict | Reason / fix |
|---|---|---|
| T1-E | ACCEPT | Lemma 0.1 is correct (conditional law E + P_U^⊥ Ã P_X^⊥; at most rank P_U ≤ k−1 rows have zero variance). (⇒): f_k is parameter-free, so it is (H1). L̂>0 gives avg f_k ≥ 1−k/n. When L̂=0, S_m ⊂ S_k reduces x_k to the positive span. The Gram/C–S display λ/2‖v‖² ≤ ‖v‖²(avg f_k)^{1/2}M^{1/2} forces v=0 below λ²/(16M), and invertibility of A gives x_k = c*·x_S. (⇐) is a correct envelope pull-back via ι*. Content sits in (⇒). Lean plan: add `Standing P K` to the statement. |
| T1-NG | ACCEPT WITH FIXES | Both programs are legal: φ = θ₁1{u∉S(θ₂)} is (H-cont) of degree 0 (\|φ\| ≤ \|θ₁\|), χ is (H-cont), θ* = (0, Eχ(Z)), g³ is a zero pivot with S₃ = ∅. Vector instructions are identical, scalar laws are equal (g¹ =ᵈ b¹), Q⁺ has exactly iid rows, Q⁻ has avg 1{u₃≠0} = 1. R± also checks. Fix: {(u,t): u ∈ S(t)} is a *countable* union of graphs (over N), not a finite one. Scope: the no-go is for criteria that see the frozen field and Law(θₙ) separately. That is the prompt's definition: anything that sees their coupling is execution-level. |
| T1-S | ACCEPT | The patch is Borel and (H1) (envelope Σ\|c*_a\|D^a_r), satisfies `ConstantHyp`, has the same population (θ* ∈ E_k) and the same `Standing`. Run agreement on ∩_k{θₙ ∈ E_k ∪ B̄ᶜ} holds by induction. Strictness is asserted without an example. One: x² = ϑ1{ϑ∈ℚ}g¹ after g¹ = A1, ϑ = m. Here E = ℚᶜ∪{0}, P(m∈ℚ) = 0, and Cor 1.1A fails at rational ϑ → 0. Lean: E_k must read only causal registers. |
| T1-D | ACCEPT WITH FIXES | D1 (Fubini dimension drop, rank conditions Borel) and Lemma AC (steps 1–3, product of past density and non-degenerate conditional Gaussian) check, and so do both directions. (Det-a) is correctly uniform over members, so it tolerates random (β, θₙ). Fixes: state (Det-a)'s exceptional tuples as contained in a Borel null set. In D2, restrict ϑ to a closed sub-ball of the analyticity domain so that S is ℝ_an-definable. n ≥ 2N₀ suffices. D2 is standard o-minimal dimension theory and checks modulo citation. |
| T1-G | ACCEPT WITH FIXES | "Nonempty from both sides" holds (Q⁺ ∈ gap succeeds, Q⁻ fails). **But N_field is vacuous:** ϑ = θ* is always a witness, because the frozen program P(θ*) is moment-free Borel, so Thm 2.1 makes it exact on every row at every rate. The answer therefore gives no informative general necessary condition. The honest statement: beyond conditions on Law(θₙ) (scalar rate) and on data at θ* (automatic), the strongest program-level necessary condition is "the data are realised by some succeeding coupling". Q⁺ shows nothing about E′_k is necessary outside (Det). |
| T2-U | ACCEPT | Q⁺: frozen pivot ϑ₁² > 0, the frozen draw is inexact a.s. for ϑ₁ ≠ 0, θₙ sits there a.s., yet everything converges. It stays valid with a transpose appended (C may be reused; x³ ≡ 0). |
| T2-D | ACCEPT WITH FIXES | **The per-k claim is false.** Take g¹ = A1, m = avg g¹, g² = A(1+mg¹), b¹ = B1, x⁴ = m·1{u₂ = u₁}, g⁴ = Bx⁴. All maps are (H-cont), and (Det) holds via D1, since 1{u₂=u₁}∘ι* ≡ 1. E′₄ = {0} and P(m=0) = 0, but u₂ ≠ u₁ on every row, so x⁴ = 0 and f₄ passes; it is f₂ that fails. True statement: at the **first** zero pivot k with P(θₙ ∉ E′_k) not fast, f_k fails. Proof: the prefix succeeds by T1-D(⇐). Then on G′_k, either L̂>0 (avg f_k ≥ 1−k/n), or L̂=0 with ĉ ≠ c*, and AC of \|S\|-tuples leaves at most \|S\|−1 rows with (ĉ−c*)·u_S = 0. In general, some f_m with m ≤ k fails. The rest (the C3 instance, sharpness) is fine. |
| T2-L | ACCEPT | Q⁺ has no scalar maps, and its moments are (H-cont). OPEN with continuous moments: correctly labelled. |
| T2-PP | ACCEPT | The twin's vector instructions are identical (b² reads ϑ_α). The scalar laws agree by A↔B symmetry. T has g³ = c(y+αₙz) with c ∈ σ(B). The vol(H_i) ≤ 2R·Leb(S_i)/c computation and the Markov step check. The unrefereed row-varying A10 is verified: A10's comparison law bounds each chosen row's hit probability by D₀\|H_i\| and multiplies over the rows, and the domination step never sees H. It only needs H_i independent of A (condition on B). Worth stating: the vector maps here are affine, so (Det) holds, and the (H2)(b) boundary still fails to be program-level. |
| T2-C | ACCEPT WITH FIXES | (i): L̂₃₃ ≥ \|αₙ\|/8 or L̂₃₃ → 1 at αₙ = 0, then A11 with A13's quantifier order. (ii) verified: v = Ag¹ exactly, U is fixed by the dyadic Part 3 constants, conditional Paley–Zygmund applies per the referee fix, and αₙ ∈ σ(g¹) lets the indicator factor out. Fixes: Φ_dec takes α as an argument and needs a branch at every n (Part 3). Handle ‖A‖ ≤ 3 conditionally on g¹ (Markov on e^{−cn}). Continuity at the limit holds because n → ∞ as m → 0. Window OPEN. |
| T3-NG | ACCEPT | P⁻ is a.s. A7 unmasked (mom₄(h) ≳ n^{1/4} with probability bounded below). P⁺ has w ≡ 0. Seeds have pivot exactly 1, the gate has \|w\| ≤ θ₁², and sgn·\|·\|^{1/8} has (H2)(b) envelope r^{1/8}. Scalar laws are equal. Cosmetic: the P⁺ limit is N(0,I₃)⊗δ₀⊗δ₀. |
| T3-S | ACCEPT | Correct but trivial: execution = P(θₙ)(W). The PL discharge is A1, which already gives MomBddFast, so the field form adds nothing there. The C3 FieldFloor formula L̂₃₃(ϑ) = \|1+ϑ₄\|\|ϑ_α\|s₂‖Pa₂‖ checks. "Not necessary" is a sketch. |
| T4 | ACCEPT WITH FIXES | T1-NG and T3-NG transfer exactly (one-class instances). The T1-E port is routine but unwritten. The T1-S/T1-D local and box versions are sketches: the patch at ratio ρ uses B̄(θ*(ρ), r₀), so one ρ-independent patch needs the union of balls and P446b Thm 3.3's constancy proved for the patched program. Downgrade "PROVED (local)" to sketch for T1-S/T1-D. |

## (1) What "general necessity with zero pivots and transposes" is settled as

- **Full-row (H1) class.** The execution-level iff is T1-E: success ⇔ fast constant-c* exactness at every zero
  pivot + (P-rate) + scalar rate. No program-level iff exists (T1-NG), even with (H-cont) degree-0 maps, identity scalar
  maps and (H-cont) moments. The mechanism is a Borel code moment plus non-determining frozen maps.
- **On (Det) classes** (finite-rank zero-null features, e.g. analytic dictionaries; jointly analytic maps):
  program-level iff success ⇔ ∀k P(θₙ ∉ E′_k) fast. Same in probability (T1-D).
- **In general,** the sharpest program-level sufficient condition is S\*. On the necessary side the answer gives
  nothing informative (N_field is vacuous).
- **(H2)(b) class (Regime II/III).** Not program-level even with affine maps (T2-PP). On the C3 family it is decided
  by Law(αₙ) up to a window between e^{−Cn} and τₙ.
- **MomBddFast.** Not program-level for Borel maps (T3-NG). It holds for locally jointly PL maps (A1).
- Transposes enter only through Lemma 0.1's leverage count and are not needed for the no-gos (T3-NG has one).

## (2) Safe to formalise now, in priority order

1. **T1-E.**
   `borel_feedback_exec_iff (h : Standing P K) : ((∀ F, Measurable F → H1 (P.pop K).law (P.pop K).θ F → TestRate P (fun _ => univ) F) ∧ ScalarRate (k := K) P (fun _ => univ)) ↔ (P.badRate K (fun n => {G | ¬ P.execExact G}) ∧ P.PRate K ∧ ScalarRate (k := K) P (fun _ => univ))`.
   - `execExact G`: ∀ k < K, `P.pivot k = 0` → the executed input k equals Σ_{a ∈ P.same k} `P.coef k a` • the
     executed input a.
   - `PRate`: `TestRate` for every measurable `PolyBounded g` of `pick (P.pos K)`.
   - Nothing to fix first. Lemma 0.1 comes from `ProgramResampling` / `resampleGen_joint`.
2. **T1-S.**
   - `SupportHyp P K E` = `ConstantHyp` with `∀ t ∈ E k` in `exact`, plus `MeasurableSet (E k)`, causal `E k`, and
     `P.badRate K (fun n => {G | P.evalScalars G ∉ E k})`.
   - `borel_feedback_support (h : SupportHyp P K E)` has `borel_feedback_constant`'s conclusion, via
     `ConstantHyp (P.patch E)` and run agreement.
   - Fix first: causality of `E k`, and θ* ∈ E k.
3. **T1-NG** (Q±, R±).
   - Statement: ∃ Q⁺ Q⁻, `Q⁺.mat = Q⁻.mat ∧ Q⁺.tr = Q⁻.tr ∧ Q⁺.φ = Q⁻.φ`, equal scalar laws for every n, `Standing`,
     (H-cont) integrands, the full conclusion for Q⁺, and ¬`TestRate` for the test 1{u₃ ≠ 0} in Q⁻.
   - Use `independentMoment`/`code_decoding` in place of S11's χ. The decoded-set graph is Borel as a countable union.
   - Q⁺: it agrees a.s. with the program with φ₃ ≡ 0, which satisfies `ConstantHyp`, so `borel_feedback_constant`
     plus a.s. transfer applies.
4. **T3-NG**, after A7's one-spike estimate. The gated pair is the same as above with transposes.
5. Next, not yet: T1-D via D1 + Lemma AC (Gaussian densities on row subsets, null zero sets of nonzero analytic
   functions). T2-D only in the first-pivot form. T2-C(i) after A11, T2-PP after A10, T4 after the box write-up. D2:
   no.

## (3) Unrefereed items checked here

- T2-PP row-varying A10: verified (see table).
- T2-C(ii) adaptation: verified with the listed fixes.
- D2: the argument checks modulo the o-minimal citation.
- Not verified, still sketches: the T3-S non-necessity sketch, the T4 box statements, and the coarea idea in §2.2.
