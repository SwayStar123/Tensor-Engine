# P452 T3 (fresh batches): independent referee

Material: `origin/pro-answers:results/pro_answers/P452/T3.md` (revised), `T3_v1.md`, `referee/T3_referee.md`, P452.md §T3,
givens in `P450/T1c.md` and `P450/round2/C_jet2.md` §2 (MM, Prop M4), spec `results/specs/p450_followups.md` task 5.
Every check below is by hand. I ran no scripts. "FB" = a fresh batch each step; P_δ = the run conditioned on the data δ.

## 1. Conditioning (Lemma 1.1, Props 1.2–1.7, Ex 1.6)

- **Lemma 1.1: CONFIRMED.** D is n-independent and independent of ω_n, so Fubini gives the regular conditional law. P_δ is a
  program of P450's class on kB inputs. Results proved for "fixed-batch training" (T1c Thm 1, Lemma 1.1 of T1c, M4, MM)
  are **not** about such programs. The answer says so.
- **Prop 1.2: CONFIRMED.** |ρ| ≤ 1 for both types (the matrix type is ‖Ab‖/(‖A‖_F‖b‖)); (a) and (b) check both ways.
- **Prop 1.3: CONFIRMED.** Portmanteau: closed [−c, c] for the upper bound, open (−c, c) for the lower. δ ↦ μ_δ({0}) is
  Borel as a monotone limit of μ_δ(f_c).
- **Def 1.4, Prop 1.5: CONFIRMED.** "(LA) for a.e. δ ⇒ unconditional (LA)" holds even without conditional limits (reverse
  Fatou on h_c(δ) = limsup_n P(|ρ_n| < c | δ)); the converse needs the limits, as stated.
- **Prop 1.7: CONFIRMED.** g_t is Borel. 1[g_t > ε] → 0 pointwise. Dominated convergence and reverse Fatou give 2ε. The
  second claim gives P(|ρ_k| < c) ≤ 2ε (the answer says 3ε, which is also true). It is "(LA) up to ε", not (LA) at any
  fixed t. The answer labels it correctly.
- **Ex 1.6 (no data-uniform t₀): CONFIRMED.** I re-derived f₁(ξ₂) → −tσ̄₁A with A = 1 + √(2/π)(1 + ⟨ξ₁, ξ₂⟩/|ξ₁|), with
  no t² term, and the flip set {|ℓ| < tA(ξ, ξ)} at a fixed batch. So p₃(t) < 1 for every t > 0. Scope: this needs a label
  law with mass near 0. With |labels| ≥ y₀ > 0 and bounded inputs, a uniform t₀ is not excluded.

## 2. Small η (Thm 2.1, Lemma 2.2, Prop 2.5, E1, E2, FB-G)

- **Thm 2.1 (limit factor −η̂Σ_{m<k}Q₀(G₀^{(1)}, …, G₀^{(m)})): CONFIRMED.** At t = 0 the step-m history converges to
  per-batch init gradients; off-diagonal continuity is Lemma 2.2; tangent linearity gives T_Y[D^*]. Muon is covered (T1c
  line 148 plus Lemma 2.2's ‖M_m‖_F > 0). Scope note, not FB-specific: AdamW's decay −tη̂λW₀ is also O(t) and is not in
  D^*; the release optimizer needs D^* − λ(k−1)W₀.
- **"T1c Thm 1(b) REFUTED under FB": CONFIRMED, wording fix.** T1c Thm 1(b) is a fixed-batch theorem and stays true; its
  FB analogue fails. Write "does not extend to FB". E1 by hand: sign E[q s′] = (−√(2/π) + √(2/π))/√2 = 0 at k = 3 (1/√π
  at k = 2); Adam at β₁ = 0, β₂ ↑ 1: 𝒩 = √(2/π) − √π/2 (E[s₂²/r] = ½E r), which depends on β.
- **Lemma 2.2 / NA₀^FB: CONFIRMED.** Adam needs only per-batch NA₀(ii) (an all-zero live history is a per-batch NA
  failure). Lion's necessity example checks: with y₂ = −c the step-2 argument is
  v_ix_j[(β₁(1−β₂) + 1 − β₁)f₀ + (1−β₁)(f₁ − f₀)], and f₁ − f₀ → 2t/π > 0, so U₂ = −U₁ and W₂ = W₀ exactly.
- **Prop 2.5: CONFIRMED.** Adam's root exists iff a₂² > b₂ ⟺ β₂ > β₁(2 + β₁); h(1) = −2β₁/(1+β₁), so λ* ≥ 1 (= 1 iff
  β₁ = 0). Lion: (1−β₁)λ > β₁(1−β₂), i.e. β₁(2 − β₂) < 1 at λ = 1. Gaussian labels: ½(1 − (2/π)arctan c) = 0.4714
  (c = 0.09), 0.0320 (c = 9.9).
- **FB-G: CONFIRMED.** α₂ = −t(σ₁ + σ₂) exactly (⟨R₁, u⟩/n → 1 > 0). On E, c₂ is a function of (R₀, Uξ₁) only, so C6
  against the centred w gives ρ₃ → 0. rms(c₂)² = 4t²P(R₀ crosses 0) = 4t²(Φ(t) − ½). P(E) → ½.

## 3. Descent / Euler (Thm 3.1, CE 3.2, Prop 3.3, Thm 3.4, Rem 3.6)

- **Thm 3.1: CONFIRMED.** For sign, U_*^{(m)} = sign(χ̊_m)sign ∇f(ξ_m) at B = 1, which gives
  c_k = −Σ_m sign(χ̊_m)κ(ξ_k, ξ_m). Euler plus H_sym (f̄₀ = 0) gives ρ̄_k ∝ χ̄_k f̄_{k−1}. The statement is not sequential, as
  at a fixed batch.
- **CE 3.2: CONFIRMED.** Distinct tokens: y₁, y₂, R₀ independent, so f₁(ξ₂) → 0 at every t. Three equal tokens, labels
  (+, −): χ₂ = f₁ + 1 > 0, so U₂ = −U₁ and R₂ = R₀ exactly (sign); Lion the same when χ₂ > β₁(1−β₂)/(1−β₁). Scope:
  Model A trains only the readout on frozen embeddings. It refutes "generic in ν" but does not decide a one-hot LM with
  trained hidden layers, which is **undetermined**, not refuted.
- **Prop 3.3: CONFIRMED** with the pair condition. Each summand is E|R|·E[α1[α′ > 0]]·E[β1[β′ > 0]] ≥ 0. The antipodal
  necessity example checks.
- **Thm 3.4: CONFIRMED under (AN).** L² continuity plus dominated convergence give κ > 0 near the diagonal; every
  component of Ω is adjacent to it; Lemma 3.5 (sound Fubini induction) makes the zero set null. **GAP (moderate, for the
  engine):** (AN) is proved only for the frozen-first-layer two-layer class (Lemma G, Σ ≻ 0 off parallel pairs) and is an
  assumption for deep nets. So "2 ∈ K_S generically in ν" is PROVED only there; nothing covers one-hot release data.
- **Rem 3.6: CONFIRMED by hand.** With λ = 1 + t√(2/π): λ/√(b₁ + b₂λ²) = 1 + b₁(λ − 1) + O(t²), so U₁ + U₂ = b₁t√(2/π)·sign y.
  Then f₂ → −t²b₁(2/π) and ρ₃ → t²b₁(2/π) ≠ 0 while c₃ = 0. The "only if" is refuted.

## 4. Certificates (§4 table)

- **M4 REFUTED under FB: CONFIRMED (counterexample checked by hand).** Setting: MM with b = 0, relu, Lion, labels 1,
  x = relu(Uξ) ≥ 0.
  - Step 2's Lion argument is −v_i[β₁(1−β₂)|χ₁|1_{A1}x¹_j + (1−β₁)|χ₂|1_{A2}x²_j]. Both terms are ≥ 0, so
    ΔW₂ = (t/n)sign(v_i)1[(A1 ∧ x¹_j > 0) ∨ (A2 ∧ x²_j > 0)].
  - A1 = {H₁ > 0} and A2 = {H₂ + t sign(V)1_{A1}a₂ > 0}, with a₂ = E[1[X₁ > 0]X₂].
  - E[sign V·1_{A1}] = 0. Averaging V ↦ −V (V is independent of H) leaves the strip {H₁ > 0, |H₂| < ta₂}, where
    κ_{1,2} − κ_{1} = E[1[X₁ ≤ 0 < X₂]X*]. Hence m₂ = (t/2)P(H₁ > 0, |H₂| < ta₂)E[1[X₁ ≤ 0 < X₂]X*], exact.
  - Instance ξ₁ = e₁, ξ₂ = ξ* = e₂. Here a₂ = E[1[X₁ ≤ 0]]·E[relu] = 0.19947, Var H = ½, corr(H₁, H₂) = 1/π, p_{H₂}(0) = 1/√π.
    At t = 0.5: P(|H₂| < 0.0997) = 0.1121 and the half is 0.0561, so m₂ = 0.25·0.0561·0.19947 = 0.002797, matching.
  - With d ≥ 3 and ν ≪ Leb, (s₁, s₂, s₃) is nondegenerate, so the orthant term is > 0 a.s. Hence 3 ∈ K_S a.e., where M4
    certified ∅.
- **GAP (moderate) in the answer's survival claim:** "M4 survives only on the data event where all step features have the
  same support". This is wrong in both directions.
  - (i) **Same features are not enough: the label signs must agree.** Take ξ₁ = ξ₂, labels (+1, −1), and
    (1−β₁)|χ₂/χ₁| > β₁(1−β₂). On A1 ∩ A2 step 2 undoes step 1. On A1∖A2 = {V < 0, 0 < H ≤ ta} it doubles it. So
    m₂ = 2ta_*E[sign V·1{V < 0, 0 < H ≤ ta}] = −ta_*P(0 < H ≤ ta) ≈ −t²a_*a·p_H(0) ≠ 0.
    At a fixed batch χ never changes sign at small t ((y, v) ↦ (−y, −v) covers y < 0), so this failure is new to FB.
  - (ii) **The zero can also hold with different features.** For one-hot data with tok* = tok₁ ≠ tok₂,
    E[1[X₁ ≤ 0 < X₂]X₁] = 0, so m₂ = 0.
  - Correct statement: the M4 identity holds on {the relu unit's input sign pattern is the same at steps 1..k−1, and
    sign χ_l is constant}. It is a data-event zero, never K_S = ∅ unless that event has probability 1.
- **C1: CONFIRMED verbatim.** The invariance is per example, and Euler p = 0 is included.
- **C2: CONFIRMED verbatim**, with one implementation premise: each step's input is a distinct constant in the unrolled
  program (a fixed-batch unroll identifying x(ξ₁) with x(ξ₂) can produce spurious exact cancellations). Data symmetries
  add no generator (given δ the limit is deterministic; δ ↦ −δ only makes it odd). Per-token generators are data-region
  certificates only.
- **C3: CONFIRMED (changed premise).** ν charging no hyperplane: the premise is null for every k and B. One-hot:
  probability Σπ_j(1−π_j)^{(k−1)B} < 1. **It can never certify ∅ under FB.**
- **C6, tight coefficients, Lemma F: CONFIRMED verbatim** (row permutations fix δ). **C8: CONFIRMED (changed premise):**
  Ψ_e(sign Ā_e(δ)) = 0 must hold for a.e. δ.
- **MM (Prop 4.3): CONFIRMED by hand.** The three V-strata give ½P(H₁ > 0, H₂ > −tc₁₂) + (½ − 2Φ(−tb))P(H₁ > 0,
  H₂ > tc₁₂); the t² coefficient c_{2*}[c₁₂p(0)P(H₁ > 0 | H₂ = 0) + 2bφ(0)P(H₁ > 0, H₂ > 0)] reduces at a fixed batch to
  MM's c(cp(0)/2 + bφ(0)). Adam / Lion under FB: OPEN, agreed.
- **Program G (Prop 4.4): CONFIRMED.** f₁(ξ₂) → t(A₁₂ + √(2/π)) − t²s₁m₁₂, m₁₂ = ½E[U₂] by row independence. Fixed
  batch: A₁₁ + √(2/π) = 0.39894 + 0.79788 = 1.19683 and m₁₁ = ½·φ(0)/√2 = 0.14105.
- **Support pass: CONFIRMED (changed premise).** Under FB, "a constant moves to the side it starts on" also needs a
  bias-update sign that is the same for every label and data sequence.

## 5–6. Fresh input, growing B·T; CLT, in-law cells, ½-law

- **Prop 5.1: CONFIRMED.** Axis law (½)^N; one-hot Σπ_j(1−π_j)^N. Odd strictly increasing φ: E[sign(a)φ(b)] =
  E[sign(a)ψ(a)], ψ(a) = E[φ(ρa + σz)] odd and monotone, so zero iff ρ = 0. **GAP (minor):** the relu bullet treats one
  training input at a time; with B > 1 in one step the column quantity is a batch-sum sign and does not split per u.
  Restrict it to B = 1, or to sign-type histories that split per step.
- **Thm 5.2: CONFIRMED.** G = v(Um_P)ᵀ; f₀(ξ) = n^{−½}⟨ζ_n, ξ⟩; the √P vs P/√n crossover is at c = 1; the uniform LLN
  bracket checks.
- **Prop 5.3: CONFIRMED.** It is proved in the LRM (cos(χ_vξ_v, m_P), exactly P^{−½} for distinct tokens). The shared-row
  statement is correctly labelled CONDITIONAL.
- **Prop 6.1: CONFIRMED.** Centring is at Θ̊(D). A zero that holds only on a data event is not CLT-bounded.
- **Prop 6.2: CONFIRMED** under its stated R₀-free block.
- **Ex 6.3: CONFIRMED.** c_m = c_{m−1} + t sign R (χ < 0), so c₂ = 2t sign R, killed by C2 against u − ū; α₂ = 0 iff
  sign ζ₁ ≠ sign ζ₂, probability arccos(1/π)/π = 0.39688. The spec's IN_LAW_ALIGNMENT wording ("probability 1/2 on open
  base-lr sets under sign and Lion") is a fixed-batch statement; under FB the atom is arccos(r₁₂)/π at **every** small t.

## 7. Corrected certificate list under FB (spec task 5, item 2 and the ∅ parts of items 1 and 3)

| Certificate | Engine may use for K_S = ∅? | Premise under FB |
|---|---|---|
| C1 (incl. Euler p = 0) | **yes** | unchanged: per-example loss invariance |
| C2 (unrolled) | **yes** | generators from init tensors only; one distinct input constant per step (no cross-step identification); no data or C3 generators. Mean-type 2 ∉ K_S (item 3) stays via C2 |
| C6 | **yes** | unchanged; 𝒢 may contain the data |
| tight-coefficient rule, Lemma F | **yes** | coefficients tight unconditionally (they may depend on δ) |
| C8 | only if | the regime-sign identity holds for every δ (structural), not on a data region |
| support pass / exact zero (item 1) | only if | the disjointness holds on every data region, and the bias monotonicity holds for every label sequence |
| C3 | **no** | premise probability 0 (continuous ν) or < 1 (one-hot) |
| **M4** | **no: remove** | fails when the unit's input sign pattern changes across steps (Prop 4.2) or when sign χ_l changes (§4 (i)). The M4 plant flips: a Lion + relu + frozen-readout unit fed by batch data must be the **fault** case (∅ rejected) |

Positive memberships (k ∈ K_S) the engine must restate:
- Item 5 (T1c Thm 1): replace "K_S ⊇ {2, …}" by a per-k check that ρ̄_*^{(k)}(δ) ≠ 0 for ν-a.e. δ (history factor),
  concluding lim_{t→0}p_k(t) = 1 (needs NA_t) or Prop 1.7 (without). Add Lion's cross-batch NA₀^FB to INIT_NONATOMIC.
  One-hot: first-layer ΔW·x at an unseen token is zero with probability Σπ_j(1−π_j)^{(k−1)B}.
- Item 3 (MM, k = 3): sign only, via Prop 4.3, with data-event zeros. Adam / Lion are undetermined.
- Item 4 (Euler p = 1): undetermined under FB, except in the positivity class (pair condition) or with ν ≪ Leb under (AN).
  Neither covers one-hot LM data.

## 8. What the engine must not rely on under FB

1. Any "K_S ⊇ {2, 3, …}" at a fixed lr. Even small η gives only p_k(t) → 1, and there is no data-uniform t₀ (Ex 1.6).
2. ρ̄_* being free of k, β₁ and β₂, or the absence of momentum cancellation. Sign cancels on opposite gradient signs.
   Lion cancels on (1−β₁)λ > β₁(1−β₂), with positive probability for every β under unbounded atomless label ratios.
3. M4, C3, MM's Adam / Lion k = 3 formulas, and Program G's fixed t-intervals (0.766, 0.940, 7.55).
4. Euler p = 1 for one-hot data: CE 3.2 gives 2 ∉ K_S with probability 1 − Σπ_j² in a readout-only model. The LM case is
   unproved.
5. A ½-law atom only at k ≥ 3 on lr sets. Fresh first-generation scalars give an orthant-law atom arccos(r₁₂)/π at every
   small lr.
6. A CLT-size upper read of a sum whose zero holds only on a data event (Prop 6.1).
7. A first-order zero as an (LA) failure. Under Adam it can be Θ(t²) (Rem 3.6). Only exact identities (U₂ = −U₁, C1–C8)
   decide a failure.
