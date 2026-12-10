# P452 T4 — independent referee (trained CLT and n^{-½} rate for AdamW / sign / Lion on hidden matrices)

Material: `origin/pro-answers` P452 prompt (T4), `P452.md`, `P452/T4a.md`, `T4b.md` (+ `_v1`, author referees), P450 §3.4.
Proofs re-derived by hand; nothing executed.

## 1. T4a

**Lemma R⁺ — CONFIRMED (minor GAP).** Lemma R's invariant only needs each query to be 𝔉-measurable; an Outer output
(and W_k − c_kW₀) is a measurable map of revealed vectors, so g =_d Yc + Ud + s(e − Uβ) holds verbatim and every row is
X(ω_i; P_n) with ω_i iid. At P, β̊ = 0 and s̊e is the new Gaussian. GAP: the direct identification of (O) at P with
Yang's OuterNonlin rule is "quoted from memory"; the MatMul's Ud̊ equals TP's Ż by Gaussian integration by parts, which
needs Outer outputs weakly differentiable in the Gaussian coordinates (true under PC^{1,1}). Independent closure: the
LLN (Thm A(i) / T4b Thm B) plus the given T1a Master Theorem give θ(P) = Θ̊ by uniqueness of limits, inside T1a's scope
(Tier 1, or (RS_lim) beyond). Lean: `GenX.resampleGen_law` covers answer-driven inputs only (T4b's wording is right).

**Lemma Q — CONFIRMED.** |∇N| ≤ √b*, sup N/(N+ε)² = 1/(4ε), sup N/(N+ε)³ = 4/(27ε²): ‖∇²Q_ε‖ ≤ L/ε² as stated.

**Theorem A — CONFIRMED.** (N), (M), (O) steps, Lemma V.1 (MZ + Hölder interpolation, needs r ∈ [2, q)), Lemma V.2(a)(b)
(degenerate-kernel variance ≤ 2n²Ek₂²; the j = l and j or l = 1 terms are O(n^{−1})) all check.
- *Variance formula right.* §3.2 is exactly the Gâteaux derivative of μ ↦ θ(μ) along δ_{ω′} − P: (O) gives
  ψ̊(ω, ω′) − Y̊(ω) + ∫∇₁ψ̊Ẋ(ω, ω′) + ∫∇₂ψ̊Ẋ(ω″, ω′)dP″ + ∫∇_θψ̊·IF_θ, as written. Engine note: the MatMul rows are (N)
  instructions whose scalar coefficients (c, d, β, s) carry IFs; β's IF, (EUUᵀ)^{−1}U(ω′)e(ω′), must be propagated
  (it is part of "transpose terms change the covariance only").
- *Centring at the TP limit justified* for n-independent constants: all diagonal (j = i) V-statistic terms are
  O_{L²}(n^{−1}), so no n^{−½} bias; Cor 3.4 (centring Θ̊(c_n)) CONFIRMED.
- Scope caveats: asymptotic at fixed ε̃ (constants ∝ 1/ε̃², no uniformity as ε̃ → 0; CE1 puts the crossover at
  ε̃ ≍ n^{−½}); fixed batch, fixed k; (RS) excludes damped zero-limit-gradient sources (rightly flagged). "Covers the
  release models" holds for the dense arm only: MoE top-k routing and the indexer top-k
  (`experiments/models/deepseek.py:86`, :246) are discontinuous selections outside (A1) and every T4 theorem.

**Theorem B (T4a) — CONFIRMED as a conditional theorem.** Cell arithmetic rechecked: (i) needs (η+κ)d < (½−η)(1−γ),
(ii) (½+κ)(1−γ) > ½, (iii) (η+κ)d < (½+κ)(1−γ); κ = 1/(8d), η = γ = 1/(16d) satisfy all three. Order 1⁻ in (OBL) is
what makes (ii) close. Claims B1, B2, (c) correct.
- *(OBL), (OD) are not checkable as stated* (a conditional crossing modulus and a.e. differentiability of a population
  map). They are checkable only through Prop B.2's (P1)–(P3), and only in the §6 class.
- *Verified in §6:* yes. χ̊ = (−1, ½) (f̊₀ = 0 by v's symmetry), |ρ|^{−1} ≤ 2cosh²h₁/|χ̊₁| ∈ 𝒲 (Gaussian h, uniform over the
  ϑ-ball), columns Gaussian with nonsingular C (P2), Φ(e) = √(2/π)(Ce)₁/(eᵀCe)^{½} C¹ on the sphere (P3), W₁x₁ a repeat
  query (RS).
- GAP (wording, minor): the "§6 class" must say *exactly one* entrywise sign/Q₀/Lion-trained matrix (or all others
  frozen / C^{1,1}-trained). A second sign-trained matrix below the top enters the step-2 forward read with a backward
  row carrying a Wᵀ innovation, which fails (P1) and (OBL) (B.2's own negative result). "Top hidden matrix" alone does
  not say this.

**Prop B.2 — CONFIRMED**, negative claims included: m(ω) ≳ |ρ(ω)|^{−(1−γ)} ∉ 𝒲 when ρ has a bounded density near 0
(SiLU / GELU / SwiGLU rows, lower matrices, transposed reads: E|σ|^{−q} = ∞ for q ≥ B); a finite-moment (OBL) is not
refuted. **Cor B.3, Example 5.1 — CONFIRMED** in scope (E min(1, εM/|⟨e,σ⟩|) ≲ εM log(1/ε); mean 4(Φ(|θ|) − ½)).

## 2. T4b

**Thm A — CONFIRMED** (= Lemma R⁺). **Thm B (rate, PL class) — CONFIRMED**; 𝓗(c) (weighted L²) is now carried, so
vector rms rates hold in this class; |∂_mQ| ≤ (a_m + A√b_m)/ε̃ correct, AdamW kernel PL of order 2.

**Lemma Z₁, Prop 3.2, Lemma 3.3 — CONFIRMED.** Ex 3.4 rechecked: m(θ) = 1 − 2Φ(−2θ) (θ > 0), −2P(0 < z < |θ|) (θ < 0),
so m = 2φ(0)(θ + θ⁺) + O(θ³); tight, non-Gaussian. **"Adam needs a premise" — CONFIRMED with scope:** at ε = 0 / H_ε.
CE1 is history length 1 (Adam = sign for every β), so it says nothing about β₂ > 0 continuity; for m ≥ 2 the evidence is
CE2 at the row-map level only ((a, w) ⊥ b assumed, no network instance). At fixed ε̃ > 0 no premise is needed (Thm B).

**Thm C — CONFIRMED for scalars.** The three-term split of y_i − ẙ_i, the E P_n⊗P_n bound (1 − 1/n)P⊗P[·] + (1/n)P[diag]
and the H_ε window (τ log²(1/τ) = o(n^{−½})) check; (K-a′) is symmetric, so transposed reads are covered.
**GAP (serious for the engine): vector contractions.** Thm C claims only scalars and weighted-L¹ vectors (𝓗(a), (b)).
The engine's ρ of a matrix–vector sum is an rms (prompt §2.3), i.e. it needs 𝓗(c). From Prop B.2's K′ ∝ |∂ρ|/|ρ̊|, a
zero-limit Outer output deviates by ≈ min(1, n^{−½}/|ρ̊_j|) at row j, so P_n|Δy|² ≈ E min(1, 1/(n|ρ̊|²)): n^{−1}log n
for a 2-d bounded density (exponent −½ kept, log lost), but n^{−½} when ρ̊ lives on a line (CE1). See CE1 below.
Fix: license Thm C for scalar sums only; for vector sums add a weighted L² premise (heuristically E[E^m/|ρ̊|²] < ∞,
i.e. B ≥ 3 with a bounded density), else state "CLT size assumed".

**Prop 4.2, Lemma 4.3 — CONFIRMED** (sech² ≥ e^{−2|x|}, σ(1−σ) ≥ e^{−|x|}/4; shell argument sound). GAP (minor):
SwiGLU down-projection columns SiLU(a)·b are not Lemma 4.3's form; at u = e_l, P(|SiLU(a)b| ≤ t) ≍ t log(1/t), so (Col)
fails by a log: they join the OPEN (Col′) bucket. RMSNorm-fed inputs (W_Q/K/V/up/gate) are its ψ = id case.

**CE1 — CONFIRMED by hand.** Given S the rows (R_i, h_{1i}, h_{2i}) are iid, sign G_ij = sign(R_i)sign(A_is_{1j} +
B_is_{2j}), Φ(θ) = √(2/π)sin θ, M_n = −η√(2/π)χ₂H_n. Log lemma: E[1/√(ψ′(h₁)² + τ²)] = 2p₀ log(1/τ) + O(1) with
p₀ = Σφ(g)/|ψ″(g)| (SiLU: φ(−1.2785)/0.2178 = 0.1762/0.2178 = 0.809); log(1/τ) = ½log n cancels the 2, giving
κ = (2η/π)E[ψ′²]p₀. Sandwich in (c₁, c₂) and the {|ζ| < 1/M} event are handled correctly; Φ_n − Φ costs
O_P(√(log n/n)) (includes the Φ_n(0) = O_P(n^{−½}) term), E₂ = O_P(n^{−½}). Rate √n/log n, Gaussian.
**New consequence (WRONG in §5.4 and in the synthesis flag):** the same computation (T4b step 6) gives, for the vector
y = ΔW₁s₂ (TP limit 0, a matrix–vector sum the engine reads),
  P_n[y²] = (2η²/π)P_n[B²/(A² + B²)] + o = 2η²p₀E|ψ′(Z)|·|ζ_n|·n^{−½}(1 + o_P(1))   (∫B²/(a² + B²)da = π|B|),
so ρ(ΔW₁s₂) = rms(y)/η ≍ |ζ_n|^{½}n^{−¼}. Rows with |ψ′(h_{1i})| ≲ n^{−½} (a fraction ≍ n^{−½}) move by O(1). The
scalar f₂⁽¹⁾ hides this only through R's sign averaging. So "the width exponent of an unaligned sum is unchanged (log
only)" holds for scalar sums; for vector sums in the χ̊_u = 0 pattern the exponent is −¼, not −½.
**CE1-relu — CONFIRMED by hand.** Rows h₁ < 0 < h₂ (probability ¼) get y_i = −η sign(R_iχ₂)P_n|s₂| → −σ sign(R_i)a,
a = η√(2/π); E[min(Z, a); Z > 0] = (φ(0) − φ(a)) + a(1 − Φ(a)) = 0.10875 + 0.16955 = 0.2783; (0.2783 + a/2)/(2√(2π)) =
0.6772·0.19947 = 0.1351. L(±1) = ∓0.1351; NA₀(ii) fails as stated. CE1-power correctly not claimed.
**CE2 — CONFIRMED as a row-map lemma:** d(x) = x∫r(s)φ(x/s)s^{−2}ds = 2q′(0)φ(0)x log(1/x) + O(x); q′(0) = a₁/√b₂ =
β₁√(1+β₂)/(1+β₁) = 0.6697 at (0.9, 0.999), slope 2q′(0)φ(0) = 0.5344; RMSProp 0 (q even); Lion linear, no log.

**Prop 7.1 — CONFIRMED.** Envelope sandwich P_nL_r ≤ y_i(u) ≤ P_nU_r uniform in i on {|ϑ_n − ϑ̊| ≤ r}; scope is narrow:
one Outer level read by a *single* Moment Pψ(y(u), ω), first-generation degenerate scalars of the row-wise pre-program.
**Cor 5.2 — (a) CONFIRMED; (b) CONFIRMED, elementary** (exact symmetry; needs P(b_n = 0) → 0 and a certified per-scalar
oddness); **(c) OPEN correctly. Prop 6.3 — CONFIRMED as scoped** (row-wise history rows; n^{−½}log n at row-map level).

## 3. Corrected statements

1. *T4b Thm C (engine form).* Under its hypotheses and (K-a′): every **scalar** is Θ̊ + O_P(n^{−½}). Vector rms rates
   after a discontinuous Outer level are not proved; in the χ̊_u = 0 non-factorising pattern they are n^{−¼} (CE1).
2. *T4b §5.4 / synthesis T4 flag.* "χ̊_u = 0 in a non-factorising pattern: × log n" becomes: scalar sums × log n;
   matrix–vector sums exponent −¼ (relative ρ ≍ n^{−¼}); NA₀(ii) failure: O(1).
3. *T4a Thm B verified scope:* exactly one sign / Q₀ / Lion-trained matrix (the top one), backward row ϑ-free factor ×
   tanh-type derivative, χ̊_u ≠ 0, (P2), (P3); others frozen or C^{1,1}-trained. *Thm A instances:* dense models only.

## 4. Engine consequences

**D0, corrected.** A step k ∉ K_S may be read at init coherence (CLT size, scalar **and** matrix–vector sums), stating
`TRAINED_CLT` with citation T4a Thm A (Gaussian law, Σ = Var IF) / T4b Thm B (rate), when the derivation satisfies:
- (C1) every matrix with growing fan-in and fan-out has iid N(0, σ²/n) or zero init, fixed ratios between growing dims;
  non-growing initial rows (embeddings U, readouts, biases) iid with all moments; positions, batch, vocab, experts fixed.
- (C2) every optimizer kernel is SGD ± mom ± wd, Muon (H-Mu), or bias-corrected Adam / AdamW (β₂ ∈ (0, 1), or β₁ = 0)
  whose ε has the same width exponent as the training-scale gradient entries it is added to, so ε̃ = ε_n/s_n is an
  n-independent constant > 0 (the engine's convention; a zero-limit gradient is fine, its χ → 0 enters as a scalar).
  No sign, Lion, ε = 0, or ε_n/s_n → 0 on any tensor.
- (C3) every forward and backward map is PC^{1,1} near the limit (SiLU, GELU, SwiGLU, tanh, RMSNorm / LayerNorm at
  positive energy, softmax over fixed positions, CE / MSE). Excluded: relu / leaky relu / abs, top-k routing or
  selection, any other kink (e.g. norm clipping at a limit exactly on its threshold).
- (C4) (RS) at every MatMul at every step ≤ K, decided on TP-limit Grams (retained Gram nonsingular, s̊² > 0); where a
  MatMul input moves only through damped zero-limit-gradient sources (W_Q/W_K under H_unif, gates under H_sym), (RS)
  fails and the reading stays stated.
- (C5) n-independent constants (else centre at Θ̊(c_n)), fixed K, fixed batch. Fresh batches only through T3's per-draw
  lift (centring Θ̊(D)), which no T4 part writes out (synthesis §9 item 21): state it.
Not licensed: steps under sign / Lion / H_ε. T4b Thm C licenses only **scalar** sums at k = 2 under (K-a′) (Prop 4.2:
all χ̊_u ≠ 0 with (I) at B ≥ 2 or (F) at B = 1; Gaussian or tanh / sigmoid columns). Matrix–vector sums there stay
aligned-upper or "CLT size assumed" (CE1: n^{−¼}). k ≥ 3 under these optimizers: OPEN (T4a Conj G, T4b (X*)).

**What the release model (AdamW, k ≥ 2) still lacks.**
1. An engine decision of (RS) on the trained program's limit Grams at every MatMul, and a theorem for the damped-source
   case (T4b Remark (iii) is a sketch; R2-B Remark 1.1 needs C², Q_ε is only C^{1,1}).
2. MoE arms: top-k expert routing and the indexer's top-k are outside (C3). No T4 theorem covers them; only the dense
   arm is in class.
3. The fresh-batch lift for T4 (above), and any uniformity in K (duration transfer) or in ε̃ → 0.
4. The identification of the engine's TP-limit computation with the measure program at P, which closes by T1a's
   uniqueness of limits (Tier 1 / RS_lim). Also the IF of each MatMul's Gram coefficients, if Σ is to be computed.
5. Lean: none of the chain is formalised. Lemma Q, V.1, V.2, Z₁ and Prop 3.2 are the clean first pieces; the Lemma R⁺
   law part covers answer-driven inputs only.

**`random backward independence` (init).** P452 adds nothing at θ₀: the init pass is in 𝒫 and the given Lemma R already
yields ‖W₀ᵀg‖²/n → ‖Yc̊ + Ud̊‖² + s̊² ≥ s̊² = σ²ms(g − Gc̊) (the e-part is orthogonal in the limit since β̊ = 0). That is a
width-limit, fixed-query statement; it does not touch the premise's finite-width Lean bound
(`TRANSPOSE_EVENT_PROGRAM`), its "any order" clause or `product scale coefficient` (the limit ratio is computable and
generally ≠ 1). Keep it stated.

**`trained random backward independence`.** Lemma R⁺ extends the same representation to AdamW-trained programs: in
class (C1)–(C5), with g the trained gradient, ‖W₀ᵀg‖²/(nσ²ms(g)) has a deterministic limit, finite, ≥ ms(g − Gc̊)/ms(g)
> 0 when g is a retained query (an exact repeat reads earlier answers, computed by the recursion), with O_P(n^{−½})
fluctuation. So at the **exponent level** the premise is a theorem in that class and may be discharged there (cite
T4a Lemma R⁺ + Thm A(i) / T4b Thm B), consistent with P60c's refutation, which needs a query budget growing with width
(fixed K excludes it). It stays stated: under sign / Lion / H_ε beyond the scalar k = 2 cells, after damped sources
breaking (RS), for non-PC^{1,1} maps (MoE top-k), for duration / batch transfer (growing Q), for fan ratios growing with
width, for the coefficient (never 1 in general) and at finite width. `summed backward noncancellation`: the TP limit of
a summed query is computable in the same class, but P452 gives no "keeps one use's coherent part" statement.
