# P447: the corrected parameter-controlled NETSOR⊤⁺ master theorem (G5b), complete proof and Lean plan

I need the complete, correct replacement for Tensor Programs III's parameter-controlled ⁺ master theorem, with full
proofs written to be formalised in Lean 4 + Mathlib. Label every claim **proved**, **heuristic** or **numerical**,
with explicit hypotheses. Use named lemmas and explicit constants. Where a target is false, give an explicit
counterexample with complete verification and the strongest true replacement. Go as far as you can: after the
targets, generalise and harden, and say what the most valuable next result is.

## The paper statement and why it is false (settled; do not re-derive)

TP III `thm:PCNetsorT+MasterTheorem` [A:144-159]: under rank stability (`assm:asRankStab`: for every matrix W and every
collection 𝓗 of vectors h with Wh in the program, rank 𝓗 = rank{Z^h : h ∈ 𝓗} a.s. for large n) and every φ^u(−;−)
parameter-controlled at Θ̊^u, for any random Θ →a.s. Θ̊ and any ψ parameter-controlled at Θ̊,
(1/n) Σ_α ψ(g¹_α..g^k_α; Θ) →a.s. E ψ(Z^{g¹}..Z^{g^k}; Θ̊), and every scalar θ →a.s. θ̊. Parameter-controlled at Θ̊
(`defn:parameterControlled` [A:119]): φ(−; Θ̊) polynomially bounded, and there are a polynomially bounded φ̄ and
f : ℝ^l → [0, ∞] with f(Θ̊) = 0, f continuous at Θ̊ and |φ(x; Θ) − φ(x; Θ̊)| ≤ f(Θ) φ̄(x) for all x, Θ. TP I
[L:2464], [L:2650] and TP2 [F:270-294] part 1 make the same claim without transposes.

Earlier answer P70 (refereed, accepted) proved these statements, quoted as givens:

- **P70 §1 counterexample.** One matrix A = W/√n, h¹ = 𝟏, g¹ = A h¹, m = (1/n) Σ g¹_i, h² = (1 + m) 𝟏, g² = A h²,
  test 𝟏{x ≠ y}. Every map is parameter-controlled, rank stability holds at every n (every subfamily has rank 1),
  every zero-limit pivot has an exactly zero empirical pivot; yet g² = (1 + m) g¹ gives average 1 a.s. while
  E 𝟏{Z¹ ≠ Z²} = 0 (Z¹ = Z²). A deterministic θ = 1/n refutes the external-parameter form too. The flaw: rank
  stability keeps the dimension of a span but lets its linear relations depend on n.
- **P70 §2.** Making only the final test Lipschitz does not help: h³ = 1 + 𝟏{g¹ ≠ g²}, g³ = A h³ = 2 g¹, test |x|:
  average → 2√(2/π), predicted √(2/π). Internal maps need the hypothesis too.
- **P70 §4.** a.s. convergence of external Θ does not give complete convergence (Θ_n = 𝟏{U ≤ 1/n}).
- **P70 §5 Lemma 1 (transfer).** Pathwise, |(1/n)Σ ψ(Y_i; Θ) − (1/n)Σ ψ(Y_i; Θ̊)| ≤ f(Θ) (1/n)Σ φ̄(Y_i) for any rows Y
  and any Θ (no independence needed).
- **P70 §6 Theorem 2 (row oscillation LLN).** e_{n,i} iid ν, a_n arbitrary random parameters (any dependence on the
  rows), T_n = (1/n)Σ H(a_n, e_{n,i}) off a bad event R_n. If H° = H(a°, ·) has E|H°|⁴ < ∞ and there are radii
  r_j ↓ 0 and measurable D_j with |H(a, e) − H°(e)| ≤ D_j(e) whenever ‖a − a°‖ ≤ r_j, E D_j → 0, E D_j⁴ < ∞, then
  P(|T_n − E H°| > ε) ≤ P(R_n) + P(‖a_n − a°‖ > r_j) + 3888 ε⁻⁴ n⁻² (E|H°|⁴ + E D_j⁴) for j with E D_j ≤ ε/3; hence
  convergence in probability, complete, or a.s. as the hypotheses on a_n and R_n.
- **P70 §7.2.** For any φ : ℝ^k → ℝ (no measurability needed) S(x, r) = sup_{‖y−x‖<r} φ(y) is lower semicontinuous in
  (x, r); so for Borel polynomially bounded φ the oscillation ω_φ(x, r) = max(S − φ(x), φ(x) − I) is Borel, is at
  most 2C(1 + ‖x‖ + r)^p, and → 0 as r ↓ 0 at every continuity point.
- **P70 §11.** With external parameters allowed to depend on the whole matrix (anticipative), even full rank and a
  fixed kernel fail: c_n(y) ∈ (1, 1 + 1/n) Borel with c_n y_i ∈ B (a dense null G_δ) for all i; g = c_n A𝟏;
  (1/n)Σ 𝟏_B(g_i) = 1, E 𝟏_B(G) = 0.
- **P70 theorem (18)** (a sketch; this prompt asks for its complete form): under deterministic limits, rank
  stability, a causal exact row representation with coefficient maps continuous on the rank stratum, parameter
  control of every input, moment and test, and continuity of each frozen map x ↦ φ(x; Θ̊) at its limiting input a.s.,
  every moment and every test average converges a.s.; complete under complete external convergence and summable rank
  failures; in probability under in-probability hypotheses.

## The Lean setting (exact)

Program `GenX`: M independent n×n matrices W with iid N(0, 1) entries; uses a = 0, 1, …, K−1, each with a matrix
`mat a`, an orientation `tr a` (W or Wᵀ) and a constant σ_a. Use a computes the G-var g^a = n^{-1/2} W x^a (or Wᵀ x^a),
with input row x^a_i = σ_a φ_a(m_{<a}; g^0_i, …, g^{a−1}_i), and moments m_b = (1/n) Σ_i ψ_b(m_{<b}; g^0_i, …,
g^{b−1}_i). So φ_a, ψ_b : ℝ^a × ℝ^a → ℝ read the earlier moments and the row. The limit: θ* (`thetaStarG`) collects
the limit Gram entries per class (matrix, orientation), their Cholesky factors and pivots (0⁻¹ := 0), the Ż
(transpose-correction) coefficients and the limit moments m*_b; Z = `zG K θ* ξ`, ξ ~ N(0, I_K), is the limit row
map: within a class, the G-var of use u is the Cholesky combination of its fresh coordinate ξ_u and the earlier
coordinates of the class, plus Ż terms from the opposite class. Rank stability in Lean (`RankStableG`, in
probability): every use u of a matrix used again later whose limit pivot is 0 has a zero empirical pivot (its input
lies exactly in the span of the earlier inputs of its class) with probability → 1. `RankStableI SummableRate` is the
summable form (Σ_n P(nonzero empirical pivot) < ∞). Lean proves (bridge, given): Yang's `assm:asRankStab` implies
`RankStableG` under any coupling of widths and `RankStableI SummableRate` under the product coupling.

### Proved in Lean (givens; quote, do not re-derive)

1. **`netsor_piecewise_master_theorem`** (in probability). φ_a, ψ_b are piecewise expressions (`PExpr`): variables,
   pseudo-Lipschitz functions of finitely many expressions, and unit steps 1[κ > 0] of an expression κ, nested
   freely. Hypotheses: `RankStableG`; no atom at the kinks (for every step 1[κ > 0] in φ_a or ψ_b,
   P(κ(m*; Z^{<a}) = 0) = 0 under the limit). Conclusions: (1/n)Σ f(g_i) → E f(Z) in probability for every piecewise
   test f without kink atoms and every PL f; every moment m_b → E ψ_b(m*_{<b}; Z^{<b}) in probability. **Proof
   structure:** exact resampling (the executed program's G-var array has the law of the resampled array
   `resGen`, needing only measurability of φ, ψ); the row-map identity (resampled rows G_i = zG(θ̂_n, E_i) with
   E_i iid N(0, I) rows and θ̂_n the empirical parameters: Gram entries, Cholesky factors, pivots, Ż coefficients,
   moments, all functions of E); induction on the stages showing θ̂_n → θ* in probability (zero pivots handled by
   `RankStableG`: on the good event the zero-limit-pivot uses are exact in-span, so their coefficients are
   recovered from the nondegenerate block); and the **LLN with a random parameter for LocReg functions**:
   - `LocReg F θ₀` (F : Θ → ℝ^K → ℝ, relative to N(0, I_K)): F(θ₀, ·) measurable, and ∃ C ≥ 0, p, measurable D_j
     with |F(θ, e)| ≤ C(1 + ‖e‖)^p for ‖θ − θ₀‖ ≤ 1, |D_j(e)| ≤ C(1 + ‖e‖)^p, |F(θ, e) − F(θ₀, e)| ≤ D_j(e) when
     ‖θ − θ₀‖ ≤ 1/(j+1), and D_j(e) → 0 for a.e. e.
   - `lln_param_reg`: LocReg F θ₀ and θ̂_n(E) → θ₀ in probability imply (1/n)Σ_i F(θ̂_n(E), E_i) → E F(θ₀, ξ) in
     probability (any dependence of θ̂_n on E).
   - Closure: LocReg is closed under PL maps of finitely many LocReg functions (`LocReg.comp_pl`), under unit steps
     of a LocReg F with P(F(θ₀, ξ) = 0) = 0 (`LocReg.step`), sums, products, constants, parameter coordinates
     (`LocReg.param`); hence every row-map coordinate is LocReg at θ* (`locReg_stGM`) given the no-kink-atom
     conditions, and the inputs/moment integrands composed with the row map are LocReg (`locReg_inpM`).
   φ and ψ enter the proof only through: joint Borel measurability, a polynomial bound, and the LocReg closure of
   φ_a(m(θ); u(θ, e)) at θ* (via `LocReg.eval` and the kink condition).
2. **`netsor_piecewise_rank_stable`**: for piecewise programs with no kink atoms, if every zero-limit-pivot use and
   the earlier uses of its class have moment-free inputs (`DegMomentFree`), then `RankStableG` holds (the limit
   relation holds off a Gaussian-null set; each executed row is the limit row map at a Gaussian row whose law is
   absolutely continuous on an event of probability → 1).
3. **`netsor_piecewise_master_frozen`**: moment-reading piecewise programs, no pivot hypothesis, degree-1 PL tests
   only, under mean-square stability of the inputs along the frozen program.
4. **G5a (P76 Thm A), `netsor_measurable_master_rate`**: moment-free NETSOR⊤ (any transposes) with Borel polynomially
   bounded φ, ψ: tails O(n⁻ˢ) for every s, a.s. under every coupling, no rank hypothesis; limit TP3's Z.
5. **Rank-free PL ⁺** (`master_initial_ae`, `netsor_moment_master_rate`): jointly pseudo-Lipschitz φ, ψ in (m, x)
   (and external Θ read through extra scalar registers, with any dependence), every PL degree, no rank hypothesis,
   a.s. on the given space; with JointPL and no initial data, O(n⁻²) complete convergence.
6. **`netsor_moment_master_stable_as`**: no rank hypothesis, degree-1 tests, Lipschitz-stable inputs at the limit
   moments, P(bad) ≤ C/n².

## Targets, in priority order

**T1 (main).** State and prove the corrected parameter-controlled ⁺ master theorem in the GenX setting, in
probability under `RankStableG`, for the **semantic class** I propose below (or a better one: weaken it as far as
the proof allows and say why it cannot go further). Proposed class 𝒜 at stage a: φ_a jointly Borel on ℝ^a × ℝ^a;
polynomially bounded, |φ_a(m; u)| ≤ C(1 + ‖m‖ + ‖u‖)^p for all (m, u); and jointly continuous at (m*_{<a};
Z^{<a}(ξ)) for a.e. ξ under the limit law. Same for each ψ_b and for the test. Required:
- (a) the key lemma, `LocReg.comp_cont`: if F_1..F_r are LocReg at θ₀ and g : ℝ^r → ℝ is Borel, polynomially
  bounded and continuous at (F_1(θ₀, e), …, F_r(θ₀, e)) for a.e. e, then g(F_1, …, F_r) is LocReg at θ₀. Give
  explicit measurable envelopes D_j (via the oscillation of §7.2 at a measurable radius built from the D_j of the
  F_i and 1/(j+1)), their polynomial bound, and the a.e. convergence; check every LocReg clause, including the
  growth for ‖θ − θ₀‖ ≤ 1. Watch the measurability of e ↦ ω_g(F(θ₀, e), r(e)) (joint Borel measurability of ω_g in
  (x, r) is needed, not only in x).
- (b) the theorem: every moment and every average of a test in 𝒜 converges in probability to its limit, with the
  proof of item 1 above reused verbatim except where φ, ψ enter (say exactly which steps change).
- (c) corollaries: parameter control at m* + continuity of the frozen map x ↦ φ(m*; x) at Z-a.e. point implies
  joint continuity at those points (P70's eq. 19) — so P70 (18) with internal moments is a corollary; PExpr with no
  kink atoms is in 𝒜 (so the piecewise theorem is a corollary); JointPL is in 𝒜.
- (d) normalisations by a moment with positive limit (x / m, x · m^{-1/2}): they are not globally polynomially
  bounded in (m, u). Give the cleanest correct treatment: e.g. a local bound |φ(m; u)| ≤ C(1 + ‖u‖)^p for
  ‖m − m*‖ ≤ δ, with the LocReg growth radius generalised from 1 to δ, or a clamp φ(clamp_δ(m); u) that agrees with
  the executed program on an event of probability → 1. Prove the reduction you pick.
- (e) external parameters: tests reading external Θ_n → Θ̊ (any dependence on the matrices) by Lemma 1; inputs reading
  external Θ_n: state exactly when this works (independence of the matrices and conditioning, or encoding as
  moments) and what fails without it (P70 §11).

**T2 (modes).** Complete convergence, hence a.s. under every coupling of widths, under `RankStableI SummableRate`
and complete convergence of external parameters: a rate form of `lln_param_reg` (fourth-moment bound as in P70
Thm 2, with explicit constants from the LocReg polynomial bound and E‖ξ‖^{4p}) and the induction through the stages
with summable tails at each step (including the Cholesky/pivot/Ż coefficient maps). Then Yang's a.s. form under the
product coupling via the bridge. Say whether a.s. on the given space holds under Yang's eventual a.s. rank condition
and a.s. external Θ alone, without summability (prove or refute).

**T3 (the rank hypothesis).** (a) Semantic `netsor_piecewise_rank_stable`: for class 𝒜 programs, `DegMomentFree`
implies `RankStableG`. (b) The real question: is `RankStableG` needed at all for class 𝒜 with moment-reading
zero-pivot uses? P70 §1 fails continuity at the limit (Z¹ = Z², test discontinuous on the diagonal), so it does not
answer this. Note the obstacle to the row-map proof without rank stability: after a vanishing empirical pivot
p_n → 0, a later use of the same class has a projection coefficient on the normalised residual that is O(1) but need
not converge, so θ̂_n does not converge to θ* although the rows' law does. Either prove a rank-free theorem for 𝒜
(e.g. by a rotation of the fresh coordinates that restores row-wise convergence, or by comparing with the frozen
moment-free program covered by G5a) or give a counterexample: a class 𝒜 program, all maps continuous at the limit
a.e., with zero-limit-pivot moment-reading uses, where an average or moment fails to converge to the limit.

**T4 (relation to Lean).** Say precisely what T1–T3 add beyond the Lean results above: which programs and tests are
newly covered (examples: a step of a moment-scaled preactivation 1[m g > 0] with m* ≠ 0; a.e.-continuous non-PL
maps not built from PL and steps, such as 𝟏{g ∈ C} for a set C whose boundary has limit measure 0; x / max(m, δ)),
which modes are new, and which hypotheses of TP III are replaced by what. Give the necessity of each hypothesis of
the final theorem with the shortest counterexample (cite P70 where it applies).

**T5 (TP I, lower priority).** The forward-only version with TP I's controlled growth (|φ| ≤ exp(C‖x‖^{2−ε} + c))
in place of polynomial growth: what changes in LocReg and the LLN.

**T6 (Lean plan).** A decomposition into Lean lemmas with exact statements over the objects above (`LocReg`,
`lln_param_reg`, `zG`, `thetaStarG`, `RankStableG`), including the exact statement of the main theorem as it would
replace `PExpr` by the class 𝒜, and the order in which to prove them. Keep each lemma small.

---

# RETRY ROUND (P447b): address the referee's objections

You answered the prompt above in an earlier conversation; that answer is the file
`results/pro_answers/P447-neon.md` in your working directory (read it in full). A ruthless referee checked it; the
report is `results/pro_answers/P447-referee.md` (read it in full). Verdicts: Lemma 1.1, Lemma 1.2, Thm 2.3, the stage
induction and its constants, Thm 2.5(1), Counterexample 1.10 ACCEPTED; Thm 1.4, Thm 1.7, Prop 1.8, Thm 3.1,
Thm 3.3 (R1)-(R3), Counterexample 3.2, T5 accepted with gaps; T4 row 1 REJECTED; Thm 2.5(2)'s rank half, G1-G3
overclaimed. Do not change the accepted results except where an objection touches them.

Write a COMPLETE, standalone, corrected answer (it replaces the earlier one; a reader will not see the earlier file):
every result with its full statement and full proof, the accepted ones included (you may keep their proofs verbatim).
Address every objection below explicitly (a short "Objection k: resolved by ..." list at the end), and keep the
labels honest: **[Proved]** only for complete proofs, otherwise **[Heuristic]**. Do not edit any file; print the
answer only.

Objections (quoted from the referee):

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

Priorities for this round: (1) objections 4, 5, 6 and 7 (the positive theorems' proof order, the clamp radius, local
bounds before the oscillation lemma, and the frozen-limit identification that R1–R3 need: prove that G5a's limit for
the frozen program equals the push-forward of N(0, I) under zG(thetaStarG) of the moment-reading program, stating
the identity in terms of the Lean objects); (2) objection 1 (a legal GenX Counterexample 3.2 with complete
verification, and the same fix for T4 rows 2, 3, 4(a)); (3) the rest. Then, as before, go further: harden R3 (the
rank-free theorem) as far as it goes and say what the most valuable next result is.
