# R2 cold referee of RESULT.md (round 2). Read: RESULT.md, CLAUDE.md, assumptions.py / onset.py premise texts on origin/master. Nothing run.

## Verdicts

| Section | Verdict |
|---|---|
| §0 | MUST-FIX (3(c) "PROVED" for batch drops (W), (S); O1 "any B and k" drops L ≥ 2 / distinct tokens; "any Borel Φ" drops polynomial growth; "DONE" on 3(a); the release-model cell list omits trained readout / trained gains) |
| §1 | SHOULD-FIX (Ω, "removal function", D1/D2, Γ, Ω♯ undefined; P means positions, covariance matrix and program) |
| §2 | MUST-FIX (Thm Q ill-posed for complex c; Thm G proof covers only one alternative; Thm G needs polynomial growth of M, S; sublevel box constant; SP rule needs joint continuity; Thm D and the Gaussian weight) |
| §3 | MUST-FIX (J1 / J3 / Ex 4 refute analyticity only at a point or wall; the claim refuted is never stated) |
| §4 | MUST-FIX (rows "any φ" contradict Thm D for relu; no row for W_Q/W_K/W_V) |
| §5 | MUST-FIX ("all six are attainment premises"; "at c₀" halves vs "none discharged"; TRAINED_ALIGNMENT "contradicting") |
| §6 | MUST-FIX (thmQ ill-typed, theoremG and sublevel missing hypotheses, countableUnion and noCertificateAway undefined terms) |
| §7 | OK, plus one missing item (trained readout v with Adam / trained gains under SwiGLU) |
| §8–9 | SHOULD-FIX (label vocabulary; R2 "[pending]") |

## What I checked and found right

- **Thm G rescaling.** With b' = p₁b, ζ' = p₂ζ, M = S = 1: −λrb² − λbζ = −λr b'²/p₁² − λ b'ζ'/(p₁p₂). With p₁² = λr/(λ₀r₀) and p₁p₂ = λ/λ₀ this equals −λ₀r₀b'² − λ₀b'ζ'. So the claim "maps the form at c onto c₀" is correct. The direction is b' = p₁b (the variables of c₀), and M, S cancel, so p does not depend on a. P(c₀) = I, and P real positive on reals near c₀.
- **Lemma K.** Write z_l = x_l(1+δ_l), |δ| ≤ ε ≤ 1/8. Then Re(1+δ)² ≥ 1−2ε−ε² ≥ 0.73, so |den| ≥ 0.85·(Σbx²)^{1/2}. The numerator is ≤ (9/8)(Σa²/b)^{1/2}(Σbx²)^{1/2} by Cauchy–Schwarz. The true constant is about 1.32 ≤ (9/8)√2 ≈ 1.59, so the stated bound is valid (not sharp). Degree-0 homogeneity gives Q₀(tz) = sign(t)Q₀(z).
- **Cor A.** s + Λ′ε₁² ≤ 1/(16A²) + 1/(16A²) = 1/(8A²) = r, and 4rA² = ½. With 8 the sum is 1/(4A²), exactly the borderline. Arithmetic is right. But A, Λ′, R₁, q, K, C₀, C_H and Cor A's statement are not in the file, so the "infinite" claim is uncheckable by a reader.
- **Sublevel 5.3.** The extremal f = λx^m/m! gives measure 2(m!)^{1/m}(ε/λ)^{1/m} ≤ 2m(ε/λ)^{1/m}. The Chebyshev example gives 4(m!/2)^{1/m} ≤ 2m for m = 2..10 and 1.47m asymptotically. So 2m is plausible, and it is exact at m = 1. I did not prove it for general f.
- **Zero-free radius 5.4.** By Schwarz–Pick on a complex line through c₀, |g(z)| ≥ (|g₀| − |z|/R)/(1 − |g₀||z|/R) > 0 for |z| < R|g₀|. This holds for sup-norm polydiscs, and the Möbius extremal is real on reals, so "sharp" is right. The radius must be an OPEN polydisc.
- **J3.** Product of cosines gives ½[cos((Ω+ωθ)X) + cos((Ω−ωθ)X)]. At θ₀ = Ω/ω the second frequency vanishes at t = 0. E_a(1+s²λ²+2iλrsa)^{-1/2} has Taylor coefficient in s^{2m} equal to (−1)^m Γ(2m+½)/(√π 2^m m!)(2λr)^{2m}. Times m! this reproduces the stated g^{(m)}(0). The series diverges, so the function is C^∞ but not analytic at t = 0. J3 reduces correctly to the lone second term (the first is analytic at 2Ω).
- **E3 2d.** Both sides fail: sup B·A_B = ∞ (LIL) and inf = 0 (the walk returns to 0 or near 0). Say whether g_b are i.i.d. per sample; "g_b = ε_b g" with a shared g reads as a single common g.
- **Countable union.** Correct once Ω_i* is defined (below). **Separate analyticity.** True by induction on variables.
- **J1 shape.** The entire function of order 2 (type 1/4) is consistent with J2 asking for exponential type. The typography "e^{−Y2ⁿ}" is unreadable; write e^{−4ⁿ}.

## MUST-FIX

1. **Thm Q is meaningless for complex c as written** (§2 and §6). Ψ is defined on real u, so Ψ(c, y, P(c)g) with P(c)g ∈ ℂ^q is undefined. Replace the Conclusion with:
   "For real c, F(c,y) = ∫Ψ(c,y,u) φ_{P(c)}(u) du, where φ_P(u) = (2π)^{-q/2} det(P)^{-1} exp(−½ uᵀ(PPᵀ)^{-1}u) (transpose, not adjoint). This formula, with u real, defines F on Δ(c₀,R′) wherever Re (P(c)P(c)ᵀ)^{-1} ≻ 0; it is holomorphic there with |F| ≤ C′C(1+|y|)^k. Ψ is bounded as stated for all c ∈ Δ(c₀,R)."
   In §6, `P c *ᵥ g` is a ℂ-vector fed to a ℝ-argument, so it does not typecheck. Use `∫ u, Ψ c y u * gaussDensity (P c) u`, and take `hgrowth : ∀ c ∈ ball c₀ R, ∀ y u, …`.

2. **Thm G's proof covers only the alternative A ≡ 1, π ≡ 0.** When π(c₀) ≠ 0 and A ≢ 1, Φ(A(c)a + …) is not holomorphic in c for Borel Φ, so Thm Q's hypothesis on Ψ fails. A Gaussian-shift step is needed. Replace the Proof line with:
   "Proof: if A ≡ 1, π ≡ 0, rescale (b, ζ) by P = diag(p₁, p₂) (Thm Q). If π(c₀) ≠ 0, also rescale N_new to πN_new and absorb the translation (A(c)−A₀)a by Cor A′ (Gaussian shift). The removal functions are λ, r, A, π, λ_eff."
   Also add to the hypotheses "M, S Borel of polynomial growth": with M, S merely Borel, E|gTΦ(V)| can be infinite. Likewise change §0 "any Borel Φ" to "any Borel Φ of polynomial growth". Add "A, π, λ, r holomorphic in c" to Thm G.

3. **Define γ.** §0 and Thm 3 / G2 / G3 use "tilt γ", Thm G and J3 use r. State "γ = r (the b² coefficient)" or the relation. As written, "r₀ ≠ 0 is necessary (E-G3)" seems to clash with "γ ≡ 0 ⇒ (SC) ⇒ analytic (Thm 3)". They are compatible only if γ ≡ 0 means r ≡ 0 identically, since the cut sits at r = 0 for non-constant r. Add: "Thm G needs r(c₀) ≠ 0 or r ≡ 0 (then Thm 3)". "Any tilt γ" in §0 also should read "r(c₀) ≠ 0 or r ≡ 0".

4. **λ(c₀) ≠ 0 is labelled [N] with no counterexample cited** (E-G3 / Ex 1 give r₀, β₀; Ex 2 gives α₀). Cite one or relabel [P].

5. **What J1 / J3 / Ex 4 refute is never stated, and it is weaker than §0 suggests.** Each exhibits non-analyticity at one point or one hypersurface (κ = 0; θ = Ω/ω), not on an open set. A single such Φ leaves the a.e. dichotomy intact, with a wall at θ = θ₀. What is refuted is: for the class of strip-analytic or band-limited Φ, a good set Ω that is open and of full measure need not exist, because a Φ with a dense family of matched frequencies has a dense non-analytic set. And analyticity at the user's c₀ is not guaranteed. Replace the "REFUTED" rows' Shows column with:
   "joint reads: for a Φ with dense matched frequencies, the non-analytic set is dense, so the Theorem B hypothesis (open Ω, null complement) fails; a single Φ only gives a wall {θ = θ₀}".
   Then say in §0 that the a.e. dichotomy for single Φ (SiLU) remains open rather than refuted.

6. **§0 3(c) overclaims.** "B → ∞ PROVED for finite-support data with a non-centred population gradient" omits (W) (checked for M1 only), (S) (fails at symmetric p) and N ≢ 0. Replace with: "B → ∞: PROVED for M1 under (W), (S) and N(·,p′) ≢ 0 (finite support); REFUTED a.s. when the population gradient is centred".

7. **§0 O1 "any B and k" for homogeneous φ** omits the hypotheses L ≥ 2 and distinct tokens. Append "(L ≥ 2, distinct tokens)".

8. **§4 rows contradict Thm D.** "Adam on the top matrix with trained v: B ≥ 2 any φ … OPEN" and "B ≥ 2, non-homogeneous φ, shared row OPEN" hold only for non-semialgebraic φ. Thm D's Cor 1.1 lists two-layer relu nets with Adam on U, b, v. Replace "any φ" by "non-semialgebraic φ (semialgebraic φ: CONDITIONAL, Thm D)" in both rows. Add a row: "W_Q/W_K/W_V block 1 under Adam, causal masks | PLAUSIBLE only (H-stack unverified) | GS" (cell vi has no §4 row). Also add the release-relevant cells to §0 (vii) "trained readout v under Adam, B = 1 at k ≥ 3 or B ≥ 2 (b2, e2)" and (viii) "trained norm gains with SwiGLU at P ≥ 2". Release models train everything with AdamW, and these are not covered by (i)–(vi).

9. **§5 closing bullets: "All six premises are attainment premises"** contradicts the table. The upper halves of SUMMED_BACKWARD ("not adding coherently past a constant") and PRODUCT_CHANGE_MOMENTS ("no magnitude conspiracy") bound the size from above, and the verbatim text says so. Replace with: "The unproved halves (lower, nonzero) are attainment premises; the upper halves are boundedness premises, proved at c₀ only as Cauchy–Schwarz bounds under finite limit moments". Also reconcile "No premise is discharged at the user's constants" with "upper at c₀": write "No premise is fully discharged; two upper halves hold at c₀ unconditionally given finite fourth moments".

10. **§5 TRAINED_ALIGNMENT: "contradicting 'may grow with the width'".** The verbatim text says the step is "not derived: it may grow with the width". A.e. nonzero of the scalar at each fixed k excludes growth only for a.e. c and the proved class. Replace with: "so for a.e. c in the proved class the alignment is built by each fixed k ≤ the fixed point for large n; growth with the width is not excluded at the user's c₀".

11. **§2 SP rule (E2 SP1–SP3, FP): "F(c₀,·) continuous and nonzero somewhere"** is insufficient. F(c,x) = F(c₀,x)1{c = c₀} gives E F² = 0 off c₀. Replace with "F jointly continuous (or c ↦ F(c,·) continuous into L²_loc) and F(c₀,·) ≢ 0".

12. **§2 Sublevel 5.3 for a box.** C = 2mλ^{-1/m} is the one-dimensional constant. For a box, multiply by Vol(box)/ℓ_e (ℓ_e the box length along the direction e). Write: "Leb{|N| ≤ ε} ≤ 2m λ^{-1/m} (Vol(box)/ℓ_e) ε^{1/m}".

13. **Thm D vs the Gaussian.** CM11 constructible functions are generated by globally subanalytic functions and their logarithms. The Gaussian density e^{-|x|²/2} is not of that class, yet every limit scalar is a Gaussian integral. §2 and §7.7 do not say how D4 applies (homogeneity? a substitution?). §7.7 even says no theorem for exp-type maps was found. Either state the exact D4 used (a Gaussian-weighted statement) and cite where it comes from, or label Thm D "CONDITIONAL on D4 including the Gaussian weight" and keep §7.7 as the same gap, not a separate one. As written, "CONDITIONAL on CM11 as quoted" looks stronger than the cited statement supports.

14. **§6 further statements.**
   - `theoremG`: add `AnalyticAt ℝ λ c₀`, `r`, `A`, `π`, `T`'s coefficients; `hcase : (A = 1 ∧ π = 0) ∨ π c₀ ≠ 0`; `PolyGrowth M`, `PolyGrowth S`, `PolyGrowth g`; define `gateArg`.
   - `lemmaK`: add `0 ≤ ε`; the DifferentiableOn conclusion is only in a comment, so make it a conjunct.
   - `sublevel`: add `0 < λ`, `0 ≤ ε`, `1 ≤ m`, `ContDiffOn ℝ m f I`, `I` an interval, and use `iteratedDerivWithin m f I x`. With m = 0, (ε/λ)^{1/0} = 1 and the bound 0 is false.
   - `zeroFree`: use `Metric.ball c₀ (R*‖f c₀‖/M)` in `Fin p → ℂ` (open polydisc). A closed polydisc is false at the boundary.
   - `countableUnion`: define `Ωstar i = {c ∈ Ω i | f i c ≠ 0 ∨ ∀ c' ∈ connectedComponentIn (Ω i) c, f i c' = 0}` and `Dichotomy f Ω := AnalyticOnNhd ℝ f Ω ∧ ∀ c ∈ Ω, (∀ c' ∈ connectedComponentIn Ω c, f c' = 0) ∨ volume (connectedComponentIn Ω c ∩ f ⁻¹' {0}) = 0`, plus `Ω i ⊆ U`. Without a definition `Ωstar` is a free function and the statement is false.
   - `noCertificateAway`: `jet` is undefined; use `iteratedFDeriv ℝ j N s` for all j ≤ J.
   - `sepAnalytic`: restrict the analyticity hypothesis to `x ∈ box`; `box` is undefined.
   - `thmD`: `SAProgram`, `goodSet`, `scalars`, `components`, `D4Statement` are all undefined, so it records no verification. Say "statement shape only".

15. **§0 3(a) "DONE (soundness)" vs §2 "PROVED modulo Thm A / Cor A′ and Γ".** By the header's own definition, "PROVED modulo" is CONDITIONAL. Relabel Thm S CONDITIONAL, and replace "DONE" by "PROVED modulo Cor A′ and Γ; checker incomplete". The same holds for §4 rows whose status is "PROVED by Thm S": add "(rests on round-1 Thm A, Cor A′)". Define Γ.

16. **§9 R2 entry.** Replace "R2 (cold, RESULT.md only): [pending]" by "R2 (cold, RESULT.md only): `R2_cold.md`; must-fix items 1–16 applied below" once applied.

## SHOULD-FIX

- **Label vocabulary.** The header lists PROVED, CONDITIONAL, REFUTED and OPEN. The body also uses PARTIAL, DONE, ANSWERED, PLAUSIBLE, UNDETERMINED, REDUCTION. Either extend the header or relabel. Also say which PROVED items R1 actually checked: §9 lists only J1, J3, J2, Ex 4, NA-K and the rank-drop retraction, not Thm Q, G, T1, LD, GS or Lemma K. "Checked by R1" in the header overstates.
- **Thm 2.** It omits "Q(c₀) real symmetric with nonzero eigenvalues" (SC is undefined at 0) and uniformity of θ in y (needed to integrate over y). Thm 3 says "any batch", while G2/G3 shows multi-read failure at B ≥ 2: add "one read per integral".
- **Notation clashes and undefined symbols.**
  - P: positions, covariance matrix, program.
  - k: step, and the polynomial-growth exponent in Thm Q.
  - r: tilt, and the radius in Cor A / 5.4.
  - A: gate scale, Cor A's constant, and exponential type.
  - λ: coefficient, eigenvalue, and derivative bound.
  - Undefined: y, a, b, ζ, N_new, M, S, T, g, D1/D2, Ω, Ω♯, Ω_M1, T1c, (RS_lim), NA, (CS), (G-Γ), K_{ru}, Rule G, Rule J, (AC)(𝒢), Γ, W1, W7, CM11 items 1–5, "removal function".
  - Provide a 10-line symbol table in §1.
- **6.1a "Impossible from data away from c₀"** holds among all analytic N, without a priori (R, M). §0 3(b) should say "without a bound or structure on N". With a bound, (5.4) applies. Also state in 6.1b whether the radius is open or closed: zero-free on the open polydisc of radius r iff |a| ≥ Mr/R.
- **§0 3(b) "ANSWERED"** with "otherwise an enclosure at c₀" reads as a result. Say "answered negatively; the engine produces none".
- **D1/D2 qualifier.** "Nonzero a.e." in the MOMENTUM, SUMMED and PRODUCT rows holds only on a D2 component (≢ 0). Say so in each, since §7.9 says D1 is not decidable for non-polynomial primitives. The READOUT row says it.
- **§5 MOMENTUM row.** "The text claims every constant: a strict weakening" — the verbatim text states no genericity; say "the text asserts it unconditionally".
- **E-G3 / Ex 1 formula** uses unstated A₀, β, a. Give the form.
- **Cor A's "Lean `lemmaA` must carry 16"** refers to a statement absent from §6. Add it or drop the sentence.
- **E3 Prop 3** uses undefined k_d, k̄; state them (presumably tr Cov and ‖μ‖²).
- **Length.** RESULT.md is 337 lines; the limit is 350. Must-fix items add about 25 lines. Offset by trimming the §9 process notes, the §2 relaxation table duplication with §4, and the §3 formulas to one clause each.

## §5 paraphrases vs verbatim

- **READOUT_COHERENCE_GENERIC.** OK. The verbatim text: "only while the coherence coefficient … stays bounded away from zero", "assumed for generic base constants only". The paraphrase on "stays" and "generic undefined" is faithful. The non-generic READOUT_COHERENCE (every base constant, sign argument) is not in the table; say so.
- **MOMENTUM_NONCANCELLATION.** OK except the "text claims every constant" remark above.
- **SUMMED_BACKWARD_NONCANCELLATION.** The split into lower and upper matches "neither cancelling … nor adding coherently past a constant". The upper constant m is fixed-B only; the text's "at init and at training gradient scale" is not addressed (the rows say "training-scale reading" is still stated, which is right).
- **PRODUCT_CHANGE_MOMENTS.** K(c₀) = (E da⁴ E b⁴)^{1/2}/(E da² E b²) is correct by Cauchy–Schwarz. The verbatim text's first clause is the upper half and its second ("no change concentrated where the other factor is small, as a gate can do") is the lower half, matching.
- **NONCANCELLING_CHANGE_TERMS.** The verbatim claim is the pairwise nonnegative correlation. The paraphrase says honestly that it is not proved and offers a weaker statement. "Could replace the premise's use" is an engine claim, not proved; mark it "suggested".
- **TRAINED_ALIGNMENT.** See must-fix 10.
- None of the rows claims discharge at c₀.

## Summary of must-fix items
Thm Q must be stated through the complex Gaussian density (and `thmQ` retyped). Thm G's proof covers only A ≡ 1, π ≡ 0, and needs polynomial growth of M, S, defined γ and a cited counterexample for λ₀ ≠ 0. J1 / J3 / Ex 4 refute analyticity at a point, not the a.e. dichotomy, and say so. §0 3(c), the O1 homogeneous claim, 3(a) "DONE" and "any Borel Φ" overclaim. §4 "any φ" rows conflict with Thm D for relu, and W_Q/K/V and trained-readout cells are missing from the release list. §5 "all six are attainment premises" and TRAINED_ALIGNMENT "contradicting" are too strong. SP rule needs joint continuity; sublevel needs box normalisation; Thm D needs the Gaussian-weight D4 statement. The §6 Lean statements need the missing hypotheses and definitions.
