# Referee report — P452 T4b (CLT-size rate for AdamW on hidden matrices, T4 items 2–4)

Referee scripts: `results/pro_answers/P452/scripts/ref_t4b/` (seeds in the files; outputs `*.out`). Author's scripts
rerun: `kappa.py`, `power_const.py`, `adam_mixed.py`, `ce1_log.py` (all four n): every number in T4b §5 reproduced
exactly (e.g. CE1 slopes −0.401 / −0.858 / −1.346 / −1.880, κ = 0.195425, 2q′(0)φ(0) = 0.5344, Lion 0.0718).

**Overall.** No MUST-FIX. The core theorems (A, B, Lemma Z₁, Prop 3.2, Lemma 3.3, Ex 3.4, Thm C as stated, CE1,
CE1-relu, CE2, Prop 7.1, Cor 5.2(b)) are correct; I checked each key step and found no counterexample. The defects are
scope statements that run ahead of the theorems (Thm C "every hidden matrix at once", Prop 4.2's column condition for
SiLU / GELU hidden-to-hidden matrices, Prop 6.3(a) at step 2, the H_ε middle regime, Remark (iii)), plus universal
claims in §5.4 / §8 that rest on "shown, not claimed" material. Each has a fix below.

---

## 1. Theorem A (empirical-measure representation) — OK

- **Gaussian conditioning with Outer kernels that read W₀'s earlier answers: goes through.** W_k x =
  (1 − tη̂λ)^k W₀x + Σ_m(…)ΔW_m x, and ΔW_m x = −(tη̂/n)[Q((G_l)_{ij})]x is a function of already-revealed vectors
  (r^{(l)}, s^{(l)}, x, loss factors), never of the unrevealed part Π_U^⊥W₀Π_X^⊥. So the only W₀-query per use is W₀x
  (resp. W₀ᵀz), whose input is 𝔉-measurable; Lemma R's invariant (answers, unrevealed part) is untouched by an
  instruction that does not query W₀. The induction is unchanged. ✔
- Lean citation: `TensorEngine.Programs.GenX.resampleGen_law` exists
  (`formal/TensorEngine/Proofs/Programs/General/X/LawG.lean:461`); `GenX.InMap` (`X/Base.lean:17`) is an arbitrary
  map of the whole answer array (measurability via `Meas`), so Outer-type inputs are covered. ✔
- **SHOULD-FIX (minor).** §1 "the law part is formalised": the GenX input map depends only on the answer array, so
  programs with non-Gaussian iid initial vectors (readout R, inputs, biases) are not covered by that theorem (R2-B §1
  already lists initial vectors as missing). Say "formalised for programs whose inputs are functions of the answers".
- The identification Φ(P) = TP limit ("where both exist") is fine: under Thm B's hypotheses the Master Theorem of §3.4
  applies (§2.4: pseudo-Lipschitz programs need neither Tier 1 nor (RS_lim)), and Thm B itself proves Θ_n → Φ(P).

## 2. Theorem B (rate, pseudo-Lipschitz class) — OK

Checked step by step.
- **Coupling.** x̊_i := X(ω_i; P) on the same ω_i; the X̊(ω_i) are iid, so every centred term is a genuine iid
  average. ✔
- **V-statistic terms.** b_i = (P_n − P)k(ω_i, ·) includes j = i; the bound E[b_i² | ω_i] ≤ (2/n)E[k(ω_i, ω′)² | ω_i] +
  (2/n²)(k(ω_i, ω_i) − k̄(ω_i))² is right (n − 1 iid centred terms plus the diagonal), and E k(ω, ω′)², E k(ω, ω)² < ∞
  by the polynomial envelope. ✔
- **Transposed corrections Ż.** They are not a separate object in the mean-field system: they live in Lemma R's
  coefficient d = (UᵀU/n)⁻¹Vᵀ(x − Xc)/n, a Moment (order-2 pseudo-Lipschitz) of earlier rows, including Outer outputs,
  and −sUβ_n is O_P(n^{−½})·|U_i| with β̊ = 0. The induction controls both. ✔
- a_i bound, Nonlin / Moment / Scalar steps, envelope (b): ✔. AdamW kernel Lipschitz constant: |Σa_lg_l| ≤ AD,
  |b_mg_m| ≤ √b_m D, D/(D + ε̃)² ≤ 1/(4ε̃), so |∂_mQ| ≤ (a_m + A√b_m)/ε̃ ✔ (needs b_l > 0 wherever a_l ≠ 0, i.e. the
  stated β₂ > 0 unless β₁ = 0).
- **SHOULD-FIX (minor).** The L² conclusion P_n|x − x̊|² = O_P(1/n) is not carried by the stated induction: a
  Nonlin of order p needs the *weighted* P_n[E^m|Δx|²] = O_P(1/n). The same induction gives the weighted form (Outer:
  Cauchy–Schwarz on a_i with weights; b_i: E[E_i^m b_i²] = O(1/n)). State and carry the weighted L² hypothesis, or drop
  the L² claim (it is only used in §6, which is OPEN anyway).
- **SHOULD-FIX.** Remark (iii) ((RS) after damped steps) is a sketch: R2-B Remark 1.1 is proved for linear (SGD)
  updates and C² maps; the AdamW version via Q_ε̃(εg) = εg̃(ε, g) needs the whole gradient history to carry *one*
  common vanishing scalar factor, which fails for mixed histories and for several loss factors of which only some vanish.
  Mark it "sketch", and in the headline / §8 item 3 say that (RS) fails exactly when a tensor's update is damped
  (CLT-scale init gradient at fixed ε̃) and no undamped update upstream moves the later MatMul input, and that the repair
  is then not proved.

## 3. Lemma Z₁, Prop 3.2, Lemma 3.3, Ex 3.4 — OK

- **Lemma Z₁.** Correct: with deterministic r_n = Mn^{−½}, P_nH_{k,r_n} has mean PH_{k,r_n} ≤ CMn^{−½} (Markov); the
  PH term in the display is superfluous but harmless. Exponent 1 in L¹ suffices; no Donsker or (D). ✔
- **Prop 3.2.2 (nested kinks).** Correct: off U_r ∪ ⋃_l{0 < |κ̊_l| ≤ rE} no sign changes, so H_r ≤ CrE^p; on the union
  H_r ≤ 2E^p; the union has weighted mass O(r); and the crossing set of this kink is again of weighted mass O(r), which
  is the U_r of the next kink. So (BL₁) does compose through nested kinks. ✔
- **Lemma 3.3.** Checked: on |z| > Z₀ = 2|B/s̊| + 1, |B + s̊z| ≥ |s̊|(|z| + 1)/2, so the indicator is
  ≤ 2rE′(1 + |z|)^q/|s̊|; on |z| ≤ Z₀ an interval of length 2rE′(1 + Z₀)^q/|s̊|. B need not be smooth. ✔
- **Prop 3.2.4.** min(1, |g′ − g|/|g|) bound ✔ (Q₀ is C¹ off 0 with |∇Q₀| ≤ C/|g| because b_l > 0). The two-innovation
  bound E[1/|g̊′| | rest] ≤ 1 + 1/|s₁s₂| ✔ (triangular change of variables when the second entry also depends on the
  first innovation; weights E^m with Gaussian tails are harmless).
- **Ex 3.4.** m(θ) = 2φ(0)(θ + θ⁺) + O(θ³) ✔; the flip term has conditional variance O_P(n^{−3/2}) ✔;
  G ⊥ ζ ✔. Monte Carlo (`ref_ex34.py`): limit law mean 0.3192, var 2.493, third cumulant 1.380; n = 2000 (20 000 reps):
  mean 0.3126 (se 0.011), var 2.511, k₃ 1.347. Tight, non-Gaussian, as claimed. ✔
- **SHOULD-FIX (wording).** "(BL₁) is necessary in the sense of Prop 4.4" — it is "cannot be dropped" (examples
  where it fails and the rate fails), not necessary: RMSProp (§5.3) is itself an example failing (X2)/(BL₁)-type
  bounds pointwise while the rate holds by parity.

## 4. Theorem C and Prop 4.2

- **Thm C as stated — OK.** (ii): E P_n[E^mP_nH^K_r(ω_i, ·)] = (1 − 1/n)P⊗P[E^mH^K_r] + (1/n)P[E^mH^K_r(ω, ω)] ✔;
  (iii) needs only hypothesis 𝓗 of Thm B ✔.
- **SHOULD-FIX (scope ≠ statement).** "Step 1 of sign / Adam / Lion on every hidden matrix at once … followed by
  every statistic at θ₁": for a deeper matrix W², the forward read at θ₁ is ΔW²x¹ with kernel
  sign(G²(ω_i, ω_j))·x¹_j, where x¹ (the layer-1 output at θ₁) already contains a layer-1 Outer output. That kernel is
  neither of form (ii) (it reads a non-row-wise vector) nor of form (iii) (it is not pseudo-Lipschitz). Same for
  W₁ᵀdz in the backward pass. **Repair (checked):** allow in (ii) kernels S(ω, ω′; ϑ)·v(ω′) with S satisfying (K-a′),
  |S| ≤ E(ω)E(ω′)^q, and v a continuation vector satisfying 𝓗. Then y_i − ẙ_i = P_n[S_n(i, ·)Δv] +
  P_n[(S_n − S̊)(i, ·)v̊] + (P_n − P)[S̊(ω_i, ·)v̊]; the first is ≤ E_iP_n[E^q|Δv|], the second is (K-a′) with the
  weight |v̊| ≤ E, the third is Thm B 4(b). Ordering the instructions layer by layer closes the induction. With this
  sentence added the scope claim holds.
- **SHOULD-FIX (Prop 4.2's (Col) fails for non-monotone activations; the "Reading for networks" and §8 item 4
  overclaim).** (Col) asks sup over unit u of the column small-ball probability. For a hidden-to-hidden matrix with
  SiLU (or GELU) forward columns σ̊ = (silu(h′₁), silu(h′₂)), B = 2, and u = (1, −1)/√2, the zero set of ⟨u, σ̊⟩
  contains the critical point (g*, g*), and P(|⟨u, σ̊⟩| ≤ t)/t grows like log(1/t): Monte Carlo (`ref_col.py`, 10⁸
  pairs) gives P/t = 2.51, 4.32, 6.18, 7.97 at t = 10⁻¹…10⁻⁴, increments per ln 10 0.787 / 0.808 / 0.776 against the
  predicted 4p_δ(0)p_m(g*)√2/|silu″(g*)| = 0.806. So "Lemma 3.3 gives it when σ̊ has a nondegenerate Gaussian
  innovation" applies only to Gaussian columns (a matrix fed directly by the input layer), and the engine rule "all
  χ̊_u ≠ 0 ⇒ step-1 cells pass" is not proved for SiLU / GELU hidden-to-hidden matrices with B ≥ 2. The conclusion is
  probably still true: at the pair level the log sits on one direction and integrates out — `ref_pair.py`
  (χ̊ = (−1, −1), SiLU, all pre-activations iid) gives P⊗P(|⟨ρ̊, σ̊⟩| ≤ t)/t = 2.89, 3.51, 3.60, 3.61, bounded.
  **Fix:** replace (Col) by the direction-averaged condition actually used in the proof,
  P⊗P[E^mE′^m1{|⟨ρ̊(ω)/|ρ̊(ω)|, σ̊(ω′)⟩| ≤ tE(ω)E(ω′)^q/|ρ̊(ω)|}] ≤ Ct (or simply verify (K-a′)), and restrict the
  network reading / §8 item 4 to Gaussian columns or monotone activations (tanh, sigmoid: no critical point on the zero
  set) until the averaged condition is proved for SiLU / GELU.
- **SHOULD-FIX (minor).** "Relu rows with all χ̊_u ≠ 0 also pass": Prop 4.2 assumes ρ, σ pseudo-Lipschitz in ϑ; relu
  indicators can flip with ϑ at deeper layers and relu columns have exact zeros with positive probability. Add the
  upstream crossing set U_r (weighted mass O(r) by Lemma 3.3) to the bad set, as in Prop 3.2.2, and treat columns with
  σ̊_u = 0 as structural zeros.
- **SHOULD-FIX (H_ε middle regime).** Thm C is stated at ε = 0, Thm B at fixed ε̃ > 0. The headline "Under H_ε
  (ε̃ → 0), sign or Lion it is sound at the first step under Prop 4.2's premise" also covers τ_n := ε_n/s_n → 0 with
  √nτ_n → ∞, which neither theorem covers: there the kernel Q_{τ_n} differs from Q₀ by O(τ_n) ≫ n^{−½} on a pair set of
  mass O(τ_n), so the centring is Θ̊(τ_n), not Θ̊ (Prop 2.3 of R2-B), unless the scalar's limit is 0 for every τ.
  For √nτ_n → 0 the argument goes through (|K_{τ_n} − K₀| is supported on {|G̊| ≲ τ_n}, weighted mass o(n^{−½}) under
  the same crossing premise). State the headline for ε = 0 and the CLT-scale H_ε (√nε_n/s_n → 0) only.

## 5. Item 3: CE1, CE1-relu, CE1-power

- **CE1 — OK.** Exact reduction (rows iid given S; sign G_ij = sign R_i·sign(A_is_{1j} + B_is_{2j})) ✔. Column LLN
  (DKW with Massart's constant, flagged as quoted from memory; it holds for arbitrary F, so the atom at +∞ is fine) ✔
  (the negative part of the weights s₂ needs the same layer-cake split; trivial). Log lemma ✔. The monotone sandwich in
  (|c₁|, |c₂|) correctly handles the dependence of χ₂ on the same rows; the complement {|ζ_n| < 1/M or > M} has
  vanishing probability because ζ has no atom ✔. Remainder E₂ = O_P(n^{−½}) ✔.
  - **κ rederived independently** (`ref_kappa.py`, mpmath, 30 digits): g* = −1.2784645, ψ″(g*) = 0.21781171,
    E ψ′(Z)² = 0.37948235, **κ = 0.19542475**. Log lemma: slope of E[1/√(ψ′(Z)² + τ²)] per ln(1/τ) = 1.6178485 =
    2φ(g*)/|ψ″(g*)| to 8 digits (τ = 10⁻⁸). Population drift √n M_n/ζ decreases by exactly **0.19542 per unit ln n**
    for n = 10⁵ … 10¹²; (√n/log n)M_n/ζ = −0.1920 (10³) → −0.1946 (10¹²) → −κ. **Rate √n/log n confirmed.**
  - **Exact-law reduction validated** against an explicitly executed n×n network (`ref_ce1_full.py`: full W, full
    sign(G) matrix): slope of √nf₂⁽¹⁾ on ζ_n = −0.439 (se 0.029) at n = 1000 vs −0.401 (0.031) in exact law;
    −0.526 (0.031) at n = 2000 vs population −0.536. Author's ce1_log.py rerun reproduces the table exactly.
  - **NA₀ does not exclude CE1 — confirmed.** (ii): SiLU has no indicators, A = {1, 2} for every pair, and
    Σ_{u∈A}χ̊_uw_uσ_u = −R_iψ′(h_{1i})s_{1j} vanishes with probability 0; (iii) concerns *scalar-parameter* init
    gradients and normaliser energies — CE1 trains no scalar and has no normaliser, and χ₂ is a loss factor, not a
    parameter gradient; (i) no kink at θ₀ (sign's argument G₀ is atomless). (L) and H_sym also hold. So CE1 is a
    genuine counterexample inside the givens' hypotheses; the only "guard" it trips is a zero-limit loss factor, which
    no given hypothesis forbids.
  - **SHOULD-FIX (wording).** "Monte Carlo of the executed network to n = 10⁶" — it is the exact-law reduction, not an
    executed network; say so (the reduction is exact, and the full-network check above agrees).
  - **Note for the synthesis (not a defect of T4b).** CE1 is one discontinuous Outer level followed by a smooth
    continuation and its rate fails. R2-B §4.5 (OPEN section, so not a given) says that case "reduces to a Hoeffding
    projection … standard". CE1 shows the projection's remainder is not o(n^{−½}) without a crossing premise. T4b
    should say explicitly that it refutes that remark.
- **CE1-relu — OK.** L(σ) = −σ(E[min(Z, a); Z > 0] + a/2)/(2√(2π)), a = √(2/π): closed form −0.13509, Monte Carlo of
  the limit integrand (2·10⁷ draws, `ref_ce2.py`) −0.13502. NA₀(ii) fails (A = {2} rows, χ̊₂ = 0, probability ¼) ✔.
- **CE1-power (double zeros) — correctly not claimed.** τ^{1/m−1} scaling ✔; `power_const.py` reproduces a = 0.2659.
  **SHOULD-FIX:** §5.4 ("Exponents change only with a zero of order m ≥ 2 … rate n^{−1/(2m)}") and §8 item 4 ("CLT^{1/m}
  for a zero of order m", "log^k for products of k") state as facts what §5.2 marks "shown, not claimed", and "exponents
  change only with …" is a universal claim with no proof (the nested case is OPEN). Mark these as conjectural or
  restrict to "in the configurations analysed".

## 6. CE2 and the RMSProp / Lion comparison — OK, with scope wording

- Step-2 bias-corrected weights a = (β₁, 1)/(1 + β₁), b = (β₂, 1)/(1 + β₂) ✔; Q₀(εa, b) = sign(b)q(εa/b) ✔; d odd ✔;
  substitution s = x/b and ∫_x^∞φ(v)v^{−1}dv = φ(0)log(1/x) + O(1) ✔. **q′(0) = a₁/√b₂ = β₁√(1 + β₂)/(1 + β₁)
  = 0.669723** at (0.9, 0.999); **2q′(0)φ(0) = 0.534362**.
- Independent check (`ref_ce2.py`, one-dimensional representation d(x)/x = ∫r(s)φ(x/s)s^{−2}ds, different from the
  author's nested quadrature): increments of d(x)/x per ln(1/x) = 0.53262, 0.53433, 0.534361, 0.534362 (x = 10⁻² … 10⁻⁸);
  E[a·d(εa)]/ε = 2.6677 (10⁻²), 3.8979 (10⁻³), equal to the author's D values. ✔
- RMSProp: q even ⇒ r ≡ 0 ⇒ d ≡ 0 exactly ✔. Lion: sign(β₁(1 − β₂)εa + (1 − β₁)b) has a jump with bounded crossing
  density, D → 2φ(0)β₁(1 − β₂)/(1 − β₁)E[a²]: √n rate ✔. Sign at step 2 reads only g₂ ✔.
- **SHOULD-FIX (numerics label).** The Lion constant 0.0718 is at β = (0.9, **0.99**) (the script's `lion(0.9, 0.99)`);
  at the stated (0.9, 0.999) it is 0.00718. Say which β Lion uses.
- Minor: "d(x) = 2q′(0)φ(0)x log(1/|x|) + O(|x|)" is uniform only for |x| ≤ 1 (for large x, x log x ≫ x); the
  expectation over a is unaffected (moments of a), but say "for |x| ≤ 1".
- **SHOULD-FIX (scope).** CE2 is a row read of an abstract program in 𝒫 (Adam on a *vector* with history
  (n^{−½}ζ_na_i, b_i), (a, w) ⊥ b), not an AdamW hidden-matrix program and not an executed training trajectory: in a
  real run the step-1 Adam step on a CLT-scale gradient at ε = 0 is sign(g₁), an O(1) move that generally makes b depend
  on a, and the network instance in "Where it arises" was not computed. The lemma is PROVED; the conclusion "Adam with
  β₁ > 0 needs a stronger premise than sign / Lion" is proved at the level of row maps (the kernel class), which is what
  the premise is about. Say so in row 3‴ / row 2.

## 7. Item 4: Prop 7.1, Cor 5.2, Prop 6.3

- **Prop 7.1 — OK** in its stated scope (row-wise pre-program, one Outer level, downstream Moments): the u.s.c./l.s.c.
  envelope sandwich holds simultaneously in i on {τ ≤ r, |ϑ_n − ϑ̊| ≤ r}, and the V-statistic LLN for the envelopes is
  Thm B 4(b). Proof is terse but complete relative to R2-B's Lemma UP (a given).
- **Cor 5.2(b) — OK.** If τ is law-preserving and b_n∘τ = −b_n, then P(b_n > 0) = P(b_n∘τ > 0) = P(b_n < 0), so
  **P(b_n > 0) = ½(1 − P(b_n = 0)) exactly**, and P(b_n = 0) = P(v = 0) for b_n = (1/n)⟨R, v⟩ with v R-free and R
  Gaussian ✔. No CLT is used. Note (not a defect): oddness under R ↦ −R is a hypothesis per scalar, not automatic in
  training (with fixed nonzero targets ℓ(−f, y) ≠ ℓ(f, y)), so "every AdamW program" means every program where it holds.
  Cor 5.2(a) at one Outer level is R2-B Cor 5.2 itself (b_n is a pre-program scalar).
- **SHOULD-FIX (Prop 6.3(a) scope).** A mixed history needs a training-scale entry at a trained point θ₁, whose rows
  r^{(2)} = backward rows at θ₁ read ψ′(W₁x), and W₁x contains this matrix's own step-1 Outer output unless that update
  is row-wise. Under H_ε at the CLT scale the step-1 update of a hidden matrix is sign(G₁), non-factorising for B ≥ 2,
  so the step-2 kernel then reads non-row-wise rows — the nested OPEN case of §6, not Prop 7.1. The text says both
  "(a) … at one Outer level PROVED" and "At k ≥ 2 (histories of trained points): OPEN", which is contradictory as
  written (every mixed history is a history of a trained point). **Corrected verdict:** PROVED when every earlier update
  entering the history's rows is row-wise (factorising B = 1 / rank-one patterns, damped steps √nε_n/s_n → ∞, or
  matrices in 𝒫); OPEN otherwise.
- Prop 6.3(b): "n^{−½}log n exactly as in CE1 (step 1) and CE2" — CE1 is not a mixed history; cite CE2 (row-map level)
  only, and CE1 as the step-1 analogue.

## 8. Item 2 verdict wording

- **SHOULD-FIX.** Row 2 is marked PROVED and names "(BL₁) for row maps, (K-a′) at pair level" as *the* premise. What is
  proved: these are sufficient; some premise is necessary (CE1, for sign = Adam = Lion at step 1); (X2) cannot be dropped
  for β₁ > 0 at the row-map level (CE2) while RMSProp needs no such bound (parity). Whether (BL₁)/(K-a′) are the
  *weakest* premises is not shown (RMSProp already shows (X2) is not necessary). Split the verdict: "sufficient premise
  + necessity of a premise: PROVED; weakest premise: OPEN".

## 9. Other checks

- Mathlib names in §9 (`MeasureTheory.mul_meas_ge_le_integral_of_nonneg`, `ProbabilityTheory.meas_ge_le_variance_div_sq`,
  `IndepFun.variance_sum`) are used elsewhere in the repository's Lean sources ✔.
- No use of P450 OPEN / sketch material as proved: R2-B Thm 1/3, Lemma R, Lemma UP, Prop 2.3, Prop 4.2 (single kinks),
  Prop 4.4 are refereed givens; R2-B's nested (D) sketch is explicitly not used (T4b proves nested (BL₁) instead) ✔.
- §6 (nested discontinuities, (X*)) and §5.3 "ε regimes" are marked OPEN / sketch ✔.

---

## Corrected verdicts

| # | Author | Referee |
|---|---|---|
| A | PROVED | **PROVED** (Lean law part: for answer-driven inputs only) |
| B | PROVED | **PROVED** (weighted L² form to be stated; Remark (iii) is a sketch, so (RS) after damped steps is an assumption) |
| Z₁ / Prop 3.2 / Lemma 3.3 | PROVED | **PROVED** |
| D-gap (Ex 3.4) | PROVED | **PROVED** (MC agrees) |
| C | PROVED | **PROVED as stated**; the "every hidden matrix at once" scope needs the one-line kernel extension (§4 above); Prop 4.2 **PROVED** but its (Col) fails for SiLU / GELU hidden-to-hidden columns with B ≥ 2, so the network reading holds only for Gaussian columns / monotone activations until a direction-averaged (Col) is proved |
| 2 | PROVED | sufficient premises + necessity of a premise **PROVED**; Adam-vs-sign/Lion gap **PROVED at the row-map level**; weakest premise **OPEN** |
| 2-nested | OPEN | **OPEN** |
| 3 (CE1) | PROVED | **PROVED**; κ = 0.195425 and rate √n/log n confirmed; NA₀ does not exclude it |
| 3′ (relu) | PROVED | **PROVED** (L(±1) = ∓0.1351) |
| 3″ (double zero) | not claimed | not claimed; remove its use as fact in §5.4 / §8 |
| 3‴ (CE2) | PROVED | **PROVED** as a row-read lemma (abstract 𝒫 program, (a, w) ⊥ b assumed); q′(0) and 0.5344 confirmed; Lion constant is at β₂ = 0.99 |
| 4: Thm 2(i) | PROVED at one Outer level | **PROVED** (row-wise pre-program) |
| 4: Cor 5.2 | (a), (b) PROVED; (c) OPEN | **same** |
| 4: Prop 6.3 | (a) PROVED at one Outer level | **PROVED only when the history's rows are row-wise**; otherwise OPEN (nested) |
| Engine headline | sound under ε̃ > 0 and at step 1 under H_ε | ε̃ > 0: sound given (RS) (fails after damped-only upstream steps); H_ε: only ε = 0 or √nε_n/s_n → 0, Gaussian columns or monotone activations |

## Summary (10 lines)

1. No MUST-FIX: Thm A, Thm B, Lemma Z₁, Prop 3.2 (nested (BL₁)), Lemma 3.3, Ex 3.4, Thm C as stated, CE1, CE1-relu, CE2, Prop 7.1, Cor 5.2(b) are correct.
2. Thm A: Lemma R's conditioning goes through — Outer kernels read only revealed vectors, so each use queries W₀ once on an 𝔉-measurable input; `GenX.resampleGen_law` exists and takes an arbitrary answer-array map (no initial vectors).
3. Thm B: synchronous coupling correct, V-statistic diagonal and Ż (Lemma R's d, β moments) handled; L² claim needs the weighted form; Remark (iii) is a sketch.
4. Thm C: scope "every hidden matrix at once" needs kernels S(row-wise)·(continuation vector) — a 3-line extension, checked.
5. Prop 4.2's (Col) fails for SiLU hidden-to-hidden columns (B = 2): P/t grows 0.806 per ln 10 (MC), though the pair-level crossing stays bounded (≈ 3.6); replace by a direction-averaged condition.
6. CE1 confirmed: κ = 0.19542475 (mpmath), population drift falls by exactly κ per ln n to n = 10¹², full n×n network agrees with the exact-law reduction; NA₀ (i)–(iii) all hold, so NA₀ does not exclude it.
7. CE1-relu L(±1) = ∓0.13509 confirmed; double-zero case correctly not claimed, but §5.4 / §8 use it as fact.
8. CE2 confirmed independently: q′(0) = β₁√(1+β₂)/(1+β₁) = 0.6697, slope 0.534362; RMSProp 0 by parity, Lion O(1) (0.0718 is at β₂ = 0.99, not 0.999); CE2 is a row-map lemma, not a network run.
9. Prop 6.3(a) PROVED only when the history's rows are row-wise; the H_ε middle regime (√nε_n/s_n → ∞, ε_n/s_n → 0) is covered by neither Thm B nor C.
10. Item 2: sufficiency and necessity-of-a-premise PROVED; "weakest premise" OPEN; ½-law P(b_n > 0) = ½(1 − P(b_n = 0)) exact under the involution hypothesis.
