# Referee report — P452 T3 (fresh batches)

Answer refereed: `results/pro_answers/P452/T3.md`. Referee scripts and raw outputs: `results/pro_answers/P452/scripts/ref_t3/`
(`r_e1`, `r_prop25`, `r_fbg`, `r_gate`, `r_m4`, `r_m4_full`, `r_mm`, `r_euler`, `r_iff`, `r_lrm_growP`, each `.py` + `.out`;
seeds fixed). Every number below was computed by these scripts. Givens were checked against `P450/T1c.md` (Thm 1, Lemmas
1.1–1.5, §4.2 Lemma G), `P450/round2/C_jet2.md` (Lemma S), `P450/round2/F_rates.md` (Thm 4.1, Ex 4.3) and P450.md §8.

Overall: a strong answer. The main constructions (FB-G, E1, FB-gate, M4 under FB, MM under FB, the LRM growing-P theorem)
are correct and I reproduced every headline number independently, mostly by closed forms instead of Monte Carlo. There are
two verdict-level misstatements (MUST-FIX 1, 2), both in summary claims, not in the underlying propositions.

## MUST-FIX

**M1. "Lion cancels iff β₁(2 − β₂) < 1" is false for continuous labels** (§0 row 2, Summary line 3, §6 mechanism 1
"Lion with β₁(2 − β₂) < 1: open data sets").
Prop 2.5 itself is right: opposite-sign first-order cancellation for Lion ⟺ (1−β₁)λ > β₁(1−β₂). The condition
β₁(2−β₂) < 1 is that inequality at **λ = 1** only (equal magnitudes: a repeated token with ±1 labels, E2). For atomless
label ratios the cancellation event {opposite signs, λ > β₁(1−β₂)/(1−β₁)} has positive probability for **every** β when
the ratio has unbounded support. Gaussian labels, scalar-type gradient (λ = |y₂/y₁|, a standard Cauchy modulus):
P = ½(1 − (2/π)arctan(β₁(1−β₂)/(1−β₁))) = 0.4714 for (0.9, 0.99), **0.0320 for (0.99, 0.9)** (β₁(2−β₂) = 1.089 > 1),
0.0006 for (0.999, 0.5) (`r_prop25.out`). Fix: "sign: P(opposite label signs); Lion: P(opposite signs, λ > β₁(1−β₂)/(1−β₁)),
positive for every β under atomless label ratios with unbounded support; with equal magnitudes (λ = 1) iff
β₁(2 − β₂) < 1; Adam: only on λ = λ*(β)".

**M2. "for each k, lim p_k(t) = 1 iff ν(c_k = 0) = 0" (§3, k ≥ 3 verdict) — only "if" is proved; "only if" is false.**
A dead first-order coefficient c_k = 0 gives ρ̄_k(t) = o(t), not ρ̄_k(t) = 0: (LA) at fixed small t can still hold through
higher order. Counterexample (Model A of the answer, Adam β₁ = 0, β₂ = 0.999, three equal tokens, labels (+1, −1, +1),
one-hot ν with ±1 labels, so the event has positive data-probability): λ* = 1 at β₁ = 0 (Prop 2.5), so c₃ = 0; but at
t > 0, χ₂ = 1 + t√(2/π) + o(t) exceeds |χ₁| = 1, the step-2 Adam update overshoots the step-1 update by Θ(t), and
ρ₃ = Θ(t²) ≠ 0. Measured (n = 4·10⁶, 3 seeds): Adam ρ₃ = 0.0030, 0.0025, 0.0031 at t = 0.1 and 0.0113, 0.0109, 0.0114 at
t = 0.2 (prediction ≈ t²/π = 0.0032, 0.0127); sign descent on the same data: |ρ₃| ≤ 5·10⁻⁴ (CLT noise) since R₂ = R₀
exactly (`r_iff.out`). So ν(c₃ = 0) > 0 while (LA) holds at every small t on that event. Fix: replace "iff" by "if";
on {c_k = 0} decide (LA) by a higher-order coefficient or an exact identity (as the answer does for sign: R₂ = R₀). Also
in Counterexample 3.2 ("Adam only on λ = λ*(β)") and E2 ("Adam (0, 0.999) … limit 0") say explicitly that only the
first-order factor dies; Adam does **not** give the (LA) failure there.

## SHOULD-FIX

**S1. p₃(t) for the in-law FB-gate contradicts Definition 1.4** (Ex 6.3, last sentence). By Def 1.4 / Prop 1.3,
k ∈ K_S(t, δ) for an in-law cell iff μ_δ({0}) = 0. In the FB-gate μ_δ({0}) = arccos(r₁₂(δ))/π > 0 whenever r₁₂ < 1, so
p₃(t) = ν(r₁₂ = 1) (= 0 for continuous ν), not 1 − E_ν[arccos(r₁₂)/π]. The latter is 1 minus the atom at 0 of the
unconditional mixture limit. Both say (LA) fails; fix the notation (name the atom mass, e.g. a_k(t) := E_ν μ_δ({0})).

**S2. Prop 3.3's instance list overclaims "for every ν".** The proposition is correct as stated (its hypothesis requires
E[α_ξ1[α_{ξ′}>0]] > 0 and E[β_ξ1[β_{ξ′}>0]] > 0 for **all** pairs), but the listed instances do not meet it for antipodal
pairs. Readout of relu → RMSNorm with a frozen linear first layer x = Uξ, ν = uniform{e₁, −e₁}: for ξ₂ = −ξ₁,
E[y₂1[y₁ > 0]] = 0 and f₁(ξ₂) = ⟨R₀, y₂⟩/n exactly, so ρ₂ → 0 at every t with data-probability ½. Measured: ρ₂ =
7·10⁻⁴, −7·10⁻⁴, −9·10⁻⁴ (n = 10⁶) vs −0.083 for orthogonal inputs (`r_euler.out`). Same for the "last hidden matrix
of a relu net" instance (E[relu(a)1[−a > 0]] = 0). Fix: add "no antipodal pre-relu pair (corr(h_ξ, h_ξ′) > −1) ν⊗ν-a.s."
to the instances. Also Model B is not an instance as stated: W's column factor is the Gaussian embedding column (not ≥ 0);
the check works only because W's cross term vanishes for distinct tokens. Say so.

**S3. Prop 2.5: "λ*(β) is the unique root > 1"** — the root is ≥ 1, with equality iff β₁ = 0 (the quadratic at λ = 1 is
(a₂ − a₁)² − 1 = −4β₁/(1+β₁)², zero at β₁ = 0; sympy, `r_prop25.out`). The answer uses λ* = 1 at β₁ = 0 two lines later,
so the statement is internally inconsistent. Everything else in Prop 2.5 I re-derived independently and confirmed:
same-sign values positive; Lion threshold; Adam cancellation ⟺ a₂λ − a₁ = √(b₁ + b₂λ²); h(λ) := a₂λ − a₁ − √(b₁+b₂λ²) is
concave, h < 0 everywhere when a₂² ≤ b₂, strictly increasing to +∞ when a₂² > b₂, so a root exists iff a₂² > b₂ ⟺
β₂ > β₁(2 + β₁) and is unique; value at λ = 1 is 2β₁/(1+β₁). Grid scan over 3000 random (β₁, β₂): 0 mismatches with the
existence criterion, no root below 1. Also state the assumption behind "λ = |χ̊₂/χ̊₁| → |y₂/y₁|": the gradient is χ̊_m
times a data-independent factor (true for FB-G's α; false in general, where λ = |χ̊₂a(ξ₂)/(χ̊₁a(ξ₁))|).

**S4. Lion's NA₀^FB needs a necessity example** (Lemma 2.2). Easy: one-hot repeated token, a discrete label law with
atoms y₁ = 1, y₂ = −β₁(1−β₂)/(1−β₁): per-batch NA₀(ii) holds, L₂ = 0 at t = 0 with positive data-probability. Also the
requirement "P(L_m = 0, not all A^{(l)} = ∅) = 0" is stricter than needed when A^{(m)} = ∅ and β₁ = 0 (exact zero); harmless.

**S5. Prop 5.1, third bullet ("columns with nonzero mean … never zero") overclaims.** Relu columns at an antipodal pair:
E[1[a>0]relu(−a)] = 0. A biased φ with median 0: E[sign φ(a)φ(b)] = E[sign φ(a)]E[φ(b)] = 0 for orthogonal inputs.
Restrict to relu, B = 1, non-antipodal pairs (or ν with no antipodal atoms). §0 row 5 says "½ for the axis law"; the body
correctly gives (½)^N. Make them agree.

**S6. Prop 5.3's general (shared-row) statement is not proved.** It rests on Hilbert-space SLLN / CLT quoted from memory
(correctly flagged) and its "iff" is incomplete: a_v ≍ P^{−½} needs the cross term o(√P) **and** |Σ_uχ_uΦ(ξ_u)| ≍ √P (the
denominator can grow faster). Label it conditional / sketch and keep PROVED for the LRM only. Also the LRM bullets give
the fixed-P (n → ∞, then P → ∞) limits; at P = n^c the incoherent limit direction is Thm 5.2's W (with the c = 1 crossover),
which leaves the conclusion "Θ(1), no decay" intact.

**S7. Prop 6.2 needs its hypotheses stated.** The proof covers exactly (1/n)YᵀR₀ with Y R₀-free (frozen R and frozen v, as in
the FB-gate). If v(ξ^{(m)}) at θ_{m−1} depends on R₀ or on earlier regime signs, the block is not a fixed Gaussian vector.
At fixed t the covariance uses χ̄_m(t) (only through sign χ̄_lχ̄_m), not χ̊_m.

**S8. Theorem 2.1's proof is by modification of T1c Thm 1.** I checked T1c Lemmas 1.2–1.4. The answer's claim that the
fixed batch enters only in Lemma 1.3 (optimizer kernels at the diagonal) and Lemma 1.4 (U^{(l)} → sign G₀) is correct;
plain copies of batch-m variables equal their init values at t = 0 by the same induction. But T1c's case analysis
(α)/(β) is phrased at a diagonal point. Under FB the limit point is an off-diagonal history with per-batch exact-zero
entries (A^{(l)} = ∅) mixed with live ones. Write that case analysis out (three lines: exact-zero entries are ≡ 0
nearby; Q₀ is continuous at the resulting history off Lemma 2.2's set). PROVED stands after that.

**S9. M4-under-FB numerics: the quoted error bars are too small; there is no finite-n bias.** The per-pair sd at n = 2500,
t = 0.5 is 0.00025–0.00027 (exact sampler and a 40-pair rerun), so 12 pairs give SE ≈ 0.00008 (not 0.00004) and 8 pairs
≈ 0.00009. The two n = 2500 results (0.00260, 0.00256) are 2.4σ and 2.8σ fluctuations. Independent checks (`r_m4.out`,
`r_m4_full.out`):
- closed-form limit (bivariate normal CDF): m₂ = 0.000701 (t = 0.25), **0.002797** (t = 0.5) (author: MC 0.00071, 0.00281);
- exact O(n) finite-n sampler (H exactly Gaussian given U), E[m₂] at t = 0.5: 0.002792 ± 0.000006 (n = 1250),
  0.002794 ± 0.000004 (2500), 0.002796 ± 0.000003 (5000), 0.002799 ± 0.000003 (2·10⁴), 0.002793 ± 0.000002 (10⁵);
- the author's own full n×n code, 40 fresh antithetic pairs: 0.002826 ± 0.000042 (n = 2500), 0.002863 ± 0.000061 (1250).
Also note that m₂ = (t/2)P(H₁ > 0, |H₂| < ta₂)E[1[X₁ ≤ 0 < X₂]X*] holds exactly at every t with χ₁, χ₂ < 0, not only at
first order, so 3 ∈ K_S on that whole t-set (stronger than "t < t₀(δ)").

**S10. MM under FB (Prop 4.3): compare with the exact fixed-t limit, not only the leading order.** My derivation for sign
descent: m₂(t) = tK₂*[½P(H₁>0, H₂ > −tc₁₂) + (½ − 2Φ(−tb))P(H₁>0, H₂ > tc₁₂)], whose t² coefficient is the answer's
formula. Exact m₂/t² for b = 1: 0.11648 (t = 0.1), 0.11421 (t = 0.2) (leading order 0.11844). Exact sampler: 0.11630 ±
0.00024 and 0.11436 ± 0.00017 (n = 2500); 0.11671 ± 0.00016 and 0.11433 ± 0.00011 (n = 10⁵). b = 0: 0.02245 and 0.02244
(`r_mm.out`). The author's runs (0.1107 ± 0.0032, 0.1123 ± 0.0043; 0.0198 ± 0.0017, 0.0215 ± 0.0013) agree within 1.7σ.
Their SEs are again small-sample: the true per-pair sd at n = 2500 is 0.0133·t² for b = 1, t = 0.1.

**S11. Minor numbers and wording.**
- E1 Lion: the closed form is ρ̄_* = √(2/π)|1 + (c−1)/√(1+c²)|/(√2·√(2 + (4/π)arcsin(c/√(1+c²)))), c = β₁(1−β₂)/(1−β₁) = 0.09,
  giving **0.03634**. The answer's 0.0365 is Monte Carlo, and the "0.037" in §0 and the Summary should read 0.036.
- Prop 4.4: "The failure t-set {t < t₊(δ)} ∪ …" is not a statement. Give the set as the roots in t of χ̄₂(t, ±1; δ) = 0.
- Thm 3.4 at B > 1 ("same theorems with the same proofs"): at the diagonal point the kernel is sign(Σ_uχ̊_u)E|∇f|, so the
  adjacency argument needs Σ_uχ̊_u ≠ 0. That fails with positive probability for ±1 labels and even B. State it.
- Thm 5.2's incoherent case needs E[y²|ξ|²] < ∞ (implicit in Σ_y ≻ 0). List it with the hypotheses.

**S12. Suggested strengthening of item 1 (optional).** T1c Thm 1(d) lifts unconditionally with no NA_t. For fixed t,
g_t(δ) := limsup_n P(|ρ_k(t) − ρ̄_*^{(k)}(D)| > ε | D = δ) is Borel, and 1[g_t > ε] → 0 pointwise as t → 0, so dominated
convergence gives: ∀ε ∃t₀ ∀t < t₀, limsup_n P(|ρ_k(t) − ρ̄_*^{(k)}(D)| > ε) ≤ 2ε. Together with ν(ρ̄_* = 0) = 0 this is an
unconditional, existence-free "(LA) up to ε at small t". It is closer to what the engine needs than lim p_k(t) = 1, which
needs Thm 2.1(e) and hence NA_t(δ).

## OK (checked, no change needed)

- **Lemma 1.1, Props 1.2, 1.3, 1.5 and Def 1.4.** Proofs checked step by step: the Borel limit, dominated convergence,
  both directions of (a) and the portmanteau argument. The certification notion lim_{t→0} p_k(t) = 1 is the correct
  FB analogue of T1c Thm 1(e)'s "(0, t₀(k))". The answer correctly says it is not a fixed-t guarantee.
- **Ex 1.6 does not contradict T1c Thm 1(e)** (given). At fixed batch, FB-G meets Thm 1's hypotheses (α's gradient limit is
  χ̊·1 ≠ 0, NA₀(iii)), ρ̄_* = −2σ̄₁/‖·‖ ≠ 0, and the flip set |y| < tA gives t₀(δ) = |y|/A(ξ, ξ). Thm 1(e)'s t₀(k) may
  depend on the data constants. Ex 1.6 refutes only a data-uniform t₀. Quadrature: P(|y| < tA) = 0.1220 (t = 0.05),
  0.4586 (t = 0.2), and P/t → 2φ(0)E[A₁₁] = 2.4504, so p₃(t) = 1 − 2.45t + o(t) (`r_fbg.out`).
- **Program FB-G (§2.6).** Re-derived every limit: χ₁ → −ℓ₁; f₁(ξ₂) → −tσ̄₁A with
  A = 1 + √(2/π)(1 + ⟨ξ₁, ξ₂⟩/|ξ₁|); the flip set E; α₂ = 0 exactly on E; c₂ a function of (R₀, Uξ₁) only, so
  ⟨c₂, w − w̄⟩/n → 0; rms(c₂)² → 4t²(Φ(t) − ½); off E the limit is −2tσ̄₁. P_ν(E) → ½. Quadrature: FB P(E) = 0.5358
  (t = 0.05), 0.6387 (t = 0.2) (author 0.5356, 0.6384). Own simulation (60 fresh data draws, n = 10⁵, t = 0.2): the
  predicted flip matched in 60/60 draws; on E α₂ = 0 exactly and max|ρ₃| = 0.0088; rms(c₂)² = 0.01267 vs 0.01268;
  off E min|ρ₃| = 0.467.
- **E1 (refutes T1c Thm 1(b) under FB).** The exact rank-one factorisation W_m = W₀ − (t/n)sign(v)q_mᵀ holds (odd,
  0-homogeneous Q). Sign gives 0 exactly. Recomputed by angular quadrature, no Monte Carlo: Adam (0.9, 0.999)
  𝒩 = +0.75135, ρ̄_* = **0.34625**; Adam (0, 0.999) −0.08823, **0.04412**; Adam (0.5, 0.5) +0.57392, **0.27508**; closed form at
  β₁ = 0, β₂ ↑ 1: √(2/π) − √π/2 = −0.08834; k = 2: 1/√π. A full n×n simulation (explicit W and Adam/Lion state,
  n = 3000, t = 10⁻³) is consistent within CLT noise (`r_e1.out`). Thm 2.1's limit factor Σ_{m<k}Q₀(G₀^{(1..m)}) is
  confirmed by these values.
- **Lemma 2.2 / NA₀^FB.** Adam (β₂ > 0) and sign: per-batch NA₀(ii) suffices (proof correct). Lion needs the cross-batch
  combination L_m (correct). The sufficient Gram condition is correct for Gaussian (or relu-on-active-set) columns.
- **Prop 2.3, E2.** The E2 values agree with Prop 2.5: λ = 1, Lion (0.9, 0.99) cancels, (0.99, 0.9) does not, and Adam
  gives 2β₁/(1+β₁) = 0.94737.
- **Thm 3.1, Counterexample 3.2 (sign / Lion parts), Thm 3.4, Lemma 3.5.**
  - c_k = −Σ_m sign(χ̊_m)κ(ξ^{(k)}, ξ^{(m)}) re-derived.
  - Model A: f₁(ξ₂) → 0 for distinct tokens at every t. The same-token value −t√(2/π)/√(1+t²) = −0.2293 at t = 0.3 matches.
  - Thm 3.4: the continuity at the diagonal (L² continuity plus Vitali) and the component adjacency hold. Ω's components
    are correct (two for d = 2, one for d ≥ 3).
  - Lemma G is PROVED in T1c §4.2. Its use is legitimate for the frozen-first-layer two-layer class: at init the backward
    row R·ψ′(h)/rms has no Ż term.
  - The Lemma 3.5 proof is complete.
- **Item 4 table.**
  - C1, C2, C6 verbatim, and C3's spanning argument (iid draws from a ν charging no hyperplane span ℝ^d once (k−1)B ≥ d)
    and its one-hot probability are correct.
  - Prop 4.1 is correct.
  - Prop 4.2: the Lion sign pattern, the V ↦ −V symmetrisation and the expansion were all re-derived. The coefficient is
    a₂p_{H₂}(0)P(H₁>0|H₂=0)E[1[X₁≤0<X₂]X*] = 0.19947·0.5642·½·0.19947 = 0.011225.
  - Prop 4.4: f₁(ξ₂) → t(A₁₂ + √(2/π)) − t²s₁m₁₂ was re-derived. At fixed batch A₁₁ + √(2/π) = 1.19683 and m₁₁ = 0.14105,
    matching P450.
- **Prop 5.1 (first two bullets).** (½)^N for the axis law and Σ_jπ_j(1−π_j)^N for one-hot are correct. For odd φ,
  "C = 0 ⟺ ⟨ξ_u, ξ⟩ = 0 ∀u" holds through the odd Hermite expansion.
- **Thm 5.2.** The uniform LLN bracket |sign(U·w) − sign(U·w₀)| ≤ 2·1[|U·w₀| ≤ δ|U|] is correct, as is the exact
  decomposition of m_P (f₀(ξ) = n^{−½}⟨ζ_n, ξ⟩, ζ_n exactly N(0, (|g|²/n)I) given g). Own simulation with explicit W₀ and
  an explicit n×n sign update (n = 2000, d = 3):
  - incoherent labels y = sξ₁, read e₁: |ρ₂ − √(2/π)|cos(m_P, ξ′)|| ≤ 0.056 at P = 20, 2000, 2·10⁵;
  - mean ρ₂ = 0.508, 0.487, 0.384 vs the law with κ = √(P/n): 0.505, 0.468, 0.401, between the c < 1 law (0.506) and the
    c > 1 law (0.399), which shows the crossover;
  - coherent case: 0.571 and 0.567 vs 0.5642 (`r_lrm_growP.out`).
  The (B·T)^{−½} decay is REFUTED in general (d fixed: Θ(1)) and is exact for distinct one-hot tokens. The "4-dim
  isotropic" value E|cos| = Γ(2)/(√πΓ(5/2)) = 0.42441 matches decay.out's 0.424.
- **Prop 6.1, the orthant law and the FB-gate atom.**
  - Sheppard checked: MC 0.3966 vs arccos(1/π)/π = 0.3969; 0.3333 at r = ½; 0.5970 at r = −0.3.
  - r₁₂ = (1/(2π))/(½) = 1/π for orthogonal inputs.
  - Own FB-gate runs (1000 fresh seeds, n = 10⁴, other read input) for three input pairs: P(α₂ = 0) = 0.3870 ± 0.0154
    (pred 0.3969), 0.2630 ± 0.0139 (0.2630), 0.4660 ± 0.0158 (0.4914), with |ρ₃| ≤ 0.032 on the event and ≥ 0.393 off it
    (`r_gate.out`).
- **"Data creates atoms" (three mechanisms) and "no data-atom under (AN)".** Both correct (mechanism 1's Lion clause:
  see M1).
- **Givens.** No OPEN or sketch result is used as proved. The answer leans on P450.md §8's not-re-refereed "Euler p = 1
  argument" (R2-C) and "M4 as a finite-n identity" only as §3 givens. Thm 3.1 writes its own proof via Lemma 1.5(ii), and
  M4 is only the object refuted. Lemma S (R2-C §2.1), R2-F Thm 4.1 and Ex 4.3, and T1c Lemma G exist as cited.
- **Citations and Lean names.**
  - `MeasureTheory.integral_prod` and `MeasureTheory.tendsto_integral_of_dominated_convergence` exist in the pinned
    Mathlib (v4.34.1). Both are used in compiled repository proofs: `formal/TensorEngine/Proofs/TP4bLimits/Clip/BarEnergy.lean`
    and `formal/TensorEngine/Proofs/StableDegree/Upgrade.lean`.
  - `AnalyticOnNhd` and the identity theorem on preconnected sets do not occur in the repository: still unchecked, as the
    answer flags. Lemma 3.5 (zero sets of non-trivial real-analytic functions are null) may need to be proved; I did not
    find it in the repository.
  - Mourier's SLLN and the Hilbert-space CLT are correctly flagged as quoted from memory.

## Corrected verdicts

| Item | Verdict after refereeing |
|---|---|
| 1. Conditioning | **PROVED** (Lemma 1.1, Props 1.2, 1.3, 1.5). Certify lim_{t→0}p_k(t) = 1. A data-uniform t₀ is **REFUTED** (Ex 1.6, consistent with T1c Thm 1(e)). For in-law cells p_k follows Def 1.4 (S1). Optional unconditional δ-uniform lift (S12). |
| 2. Small η | Thm 2.1 **PROVED** (write out the off-diagonal Lemma 1.3 case, S8). T1c Thm 1(b) does not extend: **REFUTED** under FB (sign 0; Adam 0.34625 / 0.04412 / 0.27508; Lion 0.03634). Prop 2.5 **PROVED** (λ* ≥ 1, = 1 iff β₁ = 0). Data-probability of cancellation: sign P(opposite signs); **Lion positive for every β under atomless unbounded label ratios, iff β₁(2−β₂) < 1 only at λ = 1 (M1)**; Adam only at λ*. FB-G **PROVED** (→ ½). NA₀^FB **PROVED** (add a Lion necessity example, S4). |
| 3. Euler p = 1 | Thm 3.1 **PROVED**. "2 ∈ K_S generically" **REFUTED** for one-hot (Counterexample 3.2) and for atomless ν charging hyperplanes. Positivity class **PROVED** as stated; instances need no antipodal pairs (S2). ν ≪ Leb under (AN) **PROVED** (frozen-first-layer two-layer class). k ≥ 3: ν(c_k = 0) = 0 ⇒ lim p_k = 1 **PROVED**; **the converse is REFUTED** (M2). Adam's λ* event kills only the first-order factor. |
| 4. Certificates | Table **correct**. M4 **fails** under FB (Prop 4.2 PROVED; exact at every t with χ < 0; limit 0.002797 at t = 0.5, no finite-n bias, S9). MM sign **PROVED** (S10). Adam / Lion MM **OPEN**. Program G **changed formula** (PROVED; state the t-set, S11). |
| 5. Fresh input, growing B·T | P(C_{·ξ} = 0) formulas **PROVED**; the "never zero" bullet is overclaimed (S5). Thm 5.2 **PROVED**. (B·T)^{−½} decay **REFUTED** in general and exact for distinct one-hot tokens. The shared-row general statement is **conditional** on unchecked literature, with an incomplete "iff" (S6). |
| 6. CLT, in-law, ½-law | Prop 6.1 **PROVED**. Prop 6.2 **PROVED** under the stated structure (Y R₀-free, S7). FB-gate atom arccos(r₁₂)/π **PROVED** (confirmed numerically). Data-created atoms and the no-atom result under (AN) **PROVED**. |

## Summary (10 lines)

1. Item 1 is sound. lim_{t→0}p_k(t) = 1 is the right certificate. Ex 1.6 refutes only a data-uniform t₀ (t₀ = |y|/A), not T1c Thm 1(e).
2. E1 is confirmed by closed forms: sign 0, Adam 0.34625 / 0.04412 / 0.27508, Lion 0.03634 (the answer's "0.037" should be 0.036). T1c 1(b) fails under FB.
3. Prop 2.5 was re-derived independently. Adam λ* exists iff β₂ > β₁(2+β₁) and is unique, but it is ≥ 1, not > 1 (= 1 at β₁ = 0).
4. MUST-FIX M1: "Lion cancels iff β₁(2−β₂) < 1" holds only at λ = 1. With Gaussian labels Lion (0.99, 0.9) cancels with probability 0.032.
5. FB-G is fully re-derived: P(E) = 0.5358 / 0.6387 (FB) and 0.1220 / 0.4586 (fixed), so p₃ = 1 − 2.45t + o(t) at fixed batch; the FB limit is ½.
6. MUST-FIX M2: "lim p_k = 1 iff ν(c_k = 0) = 0" is false. Adam β₁ = 0 has c₃ = 0 but ρ₃ ≈ t²/π ≠ 0 (measured 0.011 at t = 0.2).
7. The Euler one-hot refutation and Thm 3.4 (AN / Lemma G) are correct. Prop 3.3's instances need no antipodal pairs (counterexample ρ₂ ≈ 0 at ξ₂ = −ξ₁).
8. M4 fails under FB: the closed-form limit is 0.002797 (t = 0.5). The n = 2500 discrepancy is statistical (SEs underestimated about 2×); an exact sampler shows no finite-n bias.
9. P(C = 0) = (½)^N for the axis law and Σπ_j(1−π_j)^N for one-hot. Growing B·T: √(2/π)|cos(μ, ξ′)| and the c = 1 crossover are confirmed. The general P^{−½} refutation is valid. The "never zero" bullet is overclaimed.
10. The orthant atom arccos(r₁₂)/π is confirmed for three input pairs, but p₃ is mis-named for in-law cells (S1). Two Mathlib names are confirmed in the repository and `AnalyticOnNhd` is unchecked.
