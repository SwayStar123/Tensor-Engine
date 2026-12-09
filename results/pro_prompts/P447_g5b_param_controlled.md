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
