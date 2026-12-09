# P445b referee report: G9 sharp transpose exponent, retry

Answer: `results/pro_answers/P445b-neon.md` (623 lines, one draft). Prompt: `results/pro_prompts/P445b_g9_transpose_exponent_retry.md`.
Previous report: `results/pro_answers/P445-referee.md`. Repo normalisation checked against `tensor_engine/claims/vardim.py`
(`CDC_PLUS_ZDOT_IDENTIFICATION`, `CDC_PLUS_ZDOT_DERIVATIVE`, `CDC_GAUSSIAN_KERNEL`) and, on `origin/claude/stoic-mccarthy-g877iz`,
`VardimReal/RealRecursion.lean` (`Spec.aspect`, `Spec.hatScale`, `Stage.coefVec`, `Stage.step`), `BPLikePlus/Yang.lean`
(`feedbackInput`, `feedbackDot`), `BPLikePlus/YangDerivative.lean` (`hatPartial`), `BPLikePlus/ClassZdot.lean`
(`class_zdot_identification`). No numerical runs were needed.

## 0. Bottom line

- **Main theorem (T2 both directions, Cor T1, T3): C.** All five must-fix items are fixed (1–4 in the main proof, 5 in T4).
  It is ready to formalize. Only cosmetic or one-line items remain (§2).
- **One clean draft.** There are no "wait" repairs, no truncated text, and no references to absent objects.
- **T4 is now substantial but only partly established.**
  - Corrected invariant: C.
  - Unconditional per-program bound β_uncond (T4a): CG.
  - Equality with β_graph under the syntactic (MDT): C given T4a.
  - β_graph under (LND), a non-degeneracy hypothesis on the limit Gram (T4b): CG, plausible, sketched.
  - Per-program witnesses on matrix-disjoint critical paths (T4c(2)): CG.
  - The per-program exact exponent without (MDT)/(LND), and for repeated-matrix critical paths, is honestly marked open.
- **MLP forward+backward theorem (Thm 5).**
  - Parts 1–2 (depth-independent exponents min(1, 2/(p_out+1)) for p = 0, and
    min(1/(p_loss+1), 1/(2p+1), 2/((p_out+1)(p+1))) for p ≥ 1): CG. The key mechanism is correct: forward MatMuls have
    R ≡ 0 and Δu = φ′(g̃)·R is exactly linear.
  - Part 3 witness: CG, with fixable slips.
  - Overclaims: the "LayerNorm/RMSNorm feedback" and "true backprop" clauses; the ResNet corollary is U.

## 1. The five objections

| # | Objection | Verdict | Check |
|---|---|---|---|
| 1 | Lemma 2 Step 1 (adaptive conditioning) | **FIXED** | See 1a below. |
| 2 | Lemma 6 Ż identification + repo normalisation | **FIXED** | See 1b below. |
| 3 | Lemma 4(2) envelope degree | **FIXED** | See 1c below. |
| 4 | Lemma 5: "Wait:" repair, in(t−1) sums, p ∈ ℕ₀ | **FIXED** | See 1d below. |
| 5 | T4b(3) false | **FIXED** (the invariant) | See 1e below. |

### 1a. Lemma 2, Step 1 (adaptive conditioning)

- **The induction.** It is an induction on the joint law of the observations and the unobserved parts of the matrices:
  (𝒪_t, (𝒬_t(A_m))_m) =ᵈ (𝒪_t, (𝒬_t(Ã_m))_m), where 𝒬_t(X) = P_{V≤t}^⊥ X P_{U≤t}^⊥ and Ã is an independent copy.
- **𝒫_{t−1}(A_m) is a Borel function of 𝒪_{t−1}.** This follows from the Gram–Schmidt coefficients, in both
  orientations. The same representation gives ℱ_{t−1} ⊆ 𝒢_{t−1}.
- **One step of the recursion.**
  - In both orientations, g^t = F(𝒪_{t−1})h + ‖h^⊥‖𝒬_{t−1}(A)^{(σ)}û_t.
  - The projection updates as 𝒬_t = 𝒬_{t−1}P_û^⊥ (for +) or P_û^⊥𝒬_{t−1} (for −).
  - The two Frobenius-orthogonality computations are correct, so the new observation is independent of 𝒬_t(Ã).
  - The Fubini step with a third copy Â closes the induction correctly.
- **The law of G_t.**
  - G_t is a function of (𝒪_{t−1}, ξ_t, 𝒬_{t−1}(A)), so it has the law of G̃_t.
  - √n_source·M̃û ~ N(0, σ²I) in both orientations, because both orientations share the entry variance σ²/n_source.
  - P_V^⊥(·) + P_Vξ has law N(0, σ²I) independently of 𝒢_{t−1}.
- Adaptive inputs, reuse in both orientations, rank deficiency (û = 0 ⇒ G_t = ξ_t) and several rectangular matrices are
  all covered.
- This is a self-contained proof of the Bayati–Montanari Lemma 11 statement in the form used.

### 1b. Lemma 6a, Ż identification and repo normalisation

**6a(1): the projection form.**
- (2.14) makes ℐ_t a well-defined scaled isometry.
- Φ^h_{t−1} depends on (G_s)_{s∈S_t^⊥} only through ℋ_t. Hence G^⊥ ∈ span{G_s} ∩ ℋ_t^⊥ is independent of Φ^h_{t−1}, so
  E[G_sΦ] = E[G_s Π_ℋΦ].
- Comparing with (2.15), Σγ*Z^lin − σ²(ρ_in/ρ_m)Π_ℋΦ ∈ span{G_s} is orthogonal to every G_s, so it vanishes.

**6a(2): the normal equations.**
- E[Φ_{r′}Ż] = (ρ_in/ρ_out)E[Z^lin_{r′}Φ_{t−1}] follows by polarizing the isometry.
- The solution is unique in 𝒦_t, and the Moore–Penrose form holds even for singular C.

**6a(3): the expected-partial form.**
- Multivariate Stein gives Σ_{r′k} = 0 off S_t^⊥, which yields (2.17) for differentiable maps.
- For PL maps that are not differentiable:
  - mollify;
  - take dominated convergence on the left-hand side;
  - every subsequential limit satisfies (2.16), so the limit is unique;
  - compactness in the finite-dimensional 𝒦_t then gives convergence of the full family.
- This is correct and needs no non-degeneracy assumption.

**6a(4): repo match (I checked it independently).**

| Repo object | Repo definition | Answer's counterpart | Match |
|---|---|---|---|
| aspect | ρ_out/ρ_in | (ρ_in/ρ_out)⁻¹ | yes |
| hatScale | ρ_in/ρ_source(mat) | for r ∈ S_t^⊥, ρ_out(t)/ρ_m, so (2.14) is `hatCov = hatScale·E[X X]` with X = σΦ | yes |
| `coefVec` | aspect⁻¹·G⁺·b, with G = E[XX] = σ²C and b = E[ĥX] = σ·E[Z^linΦ] | aspect⁻¹C⁺b on the Φ basis (the coefficients on the X basis differ by 1/σ) | yes |
| `feedbackDot` normal equations | E[X_i D_k] = aspect⁻¹E[h_i X_k] | (2.16)·σ | yes |
| `cdc_plus_zdot_derivative` | hatScale(k)·hatPartial(k)_j·X_j, where `hatPartial` = ∫ fderiv | (2.17) | yes |

- The source-fan-in factor 1/√n_source in both orientations matches `VardimReal/Profile.lean` (`factor`).
- Nit: `class_zdot_identification` concerns Gaussian initial vectors (seeds). Only its normal-equation conjunct is the
  relevant match. That is fine, but the answer's "term-for-term" wording is slightly loose.

### 1c. Lemma 4(2), envelope degree

- The second envelope now has the uniform degree r₂ = (p_out+1)(p+1)^{⌊(D−1)/2⌋}.
- Every s ∈ in(ψ) or in(f_j) has d_g(s) ≤ (p+1)^{⌊(D−1)/2⌋}.
- I rechecked all downstream uses:
  - the Gram products (≤ r₁);
  - the moments not reading g^D (≤ (p+1)^{⌊D/2⌋});
  - the terminal moments and ψ (≤ r₂);
  - the Θ-Lipschitz nets;
  - Step C item 2 (degree 2 + 2p·d_g ≤ 2(p+1)^{⌊t/2⌋});
  - Step D (β ≤ 2/((q+1)ρ_s)).
- Even D with a terminal moment reading g^{D−1} is covered by r₁.

### 1d. Lemma 5

- It is rewritten cleanly with ρ_t = (p+1)^{⌊(t−1)/2⌋}. The old −p slack is no longer needed.
- I checked each step:
  - (2.7)–(2.8): ρ_s + p·d_g(s′) ≤ (p+1)^{⌊t/2⌋};
  - (2.9);
  - the moment Hölder step (2.10), with βρ_s ≤ 1/(p+1);
  - Step B: the Stein substitution Σ_sγ⟨û_s, h^{r−1}⟩û_s = h^{r−1}, since h^{r−1} ∈ V_t;
  - Step C: the cross term, where Y^{1+pρ_k} ≤ ν because (p+1)ρ_k ≤ (p+1)^{⌊t/2⌋}; and the Onsager term;
  - Step D.
- The sums run over in(t−1). Moment differences vanish because the realized μ sit in Θ.
- The radii are built before Lemma 4 is invoked, so there is no circularity.
- p ∈ ℕ₀ is stated and both branches (p = 0 and p ≥ 1) are treated.

### 1e. T4b(3), the corrected invariant

- (4.1)–(4.2) define the support from row-wise data ancestry: an edge is active only if r ∈ supp_h(t−1).
- γ_{t,r} = 0 exactly on inactive edges, since ∂U/∂u_r ≡ 0.
- The referee's counterexample gives S̃_3^⊥ = ∅.
- T4a(1), T4a(2) and T4b are now actual proofs, not claims (verdicts in §3).

## 2. Main theorem: final verdict **C**

- **T2(1).** The upper bound P(|dev| ≥ ε) ≤ C exp(−cν^{β*}) holds with
  β* = min(1, (p+1)^{−⌊D/2⌋}, 2/((p_out+1)(p+1)^{⌊(D−1)/2⌋})), for p, p_ψ ∈ ℕ₀, every D ≥ 1, transposes, arbitrary
  reuse, multiple classes, PL moment feedback, on 𝓑_R: **C**.
- **T2(2).** The witnesses A/B/C are unchanged from P445, already C; the case table is correct.
- **Cor T1** (D = 3): **C**.
- **T3** (iff): **C**.

Remaining items. None is a mathematical risk, and none blocks formalization.

1. **Lemma 6b's sentence "by induction using Lemma 6a(2) the joint law coincides with Yang's limit".** It deserves a
   short written lemma. Content:
   - the hats are Gaussian with covariance given by the exact (2.18), independent across (m, σ);
   - Ż is the unique element of 𝒦_t solving (2.16), and that equals the repo's `Spec.stage` recursion;
   - a.s.-equal inputs give a.s.-equal outputs.
   It is routine, but it is the bridge to `ℓ_c`. Note also that (2.18) at t′ = max S_t^⊥ supplies (2.14) on S_t^⊥,
   because S_{t′}^= ∪ {t′} = S_t^⊥.
2. **Lemma 3 selects γ by a subsequential limit for each Θ.** No measurability is needed, because Lemma 4 uses sups over
   B_K. Formalizers should state it as "∃γ" inside the deterministic good-event argument, as the text does.
3. **Witness A** (and any test that reads one class) uses a single square class. The multi-class witnesses in T4c/Thm 5
   have a ρ-dependence issue (§3); the T2 witnesses do not.

## 3. T4 and "going further": claim-by-claim

| Claim | Verdict | Notes |
|---|---|---|
| 4.1 live reduction, supp_h/supp_g, S̃^⊥, d_g/d_h (4.3), β_graph (4.4) | **C** (definitions) | γ_{t,r} = 0 on inactive edges is correct. The nested B⊤B example and the same-orientation example are right. |
| T4a(1): β(𝒫) ≥ β_uncond, unconditional, heterogeneous degrees | **CG** | Delta-proof over Lemmas 4–5; each modified step checked (see below). Gap: a sketch, not a rewritten proof. |
| T4a(2): (MDT) ⇒ d̃ = d, hence β ≥ β_graph unconditionally | **C** given T4a(1) | The induction is immediate. Forward programs satisfy (MDT); MLP backward steps do too (d_g(b^ℓ) = d_g(b^{ℓ−1}) = p+1). |
| T4b: β ≥ β_graph under (LND) | **CG** (plausible) | See below. |
| Lemma 4.1 (reflection through distinct-matrix support trees) | **C** | See below. |
| Lemma 4.2 (transpose readout of the spike-generating matrix) | **C** | See below. |
| T4c(1) (β_graph = 1 attained for every live topology) | **C** | Constant Nonlins plus a tanh tilt test. |
| T4c(2) (attainment on matrix-disjoint critical paths) | **CG** | See below. |
| Open statements (T4 without (MDT)/(LND); repeated-matrix critical paths) | — | Correctly flagged as open. |
| §4.5 (p_ψ only in the last term; intermediate feedback never active in the class exponent; the D = 2 feedback example) | **C** | 2/((p+1)d_g) ≥ 2/(p+1)^{⌊D/2⌋} > (p+1)^{−⌊D/2⌋}. |
| Thm 5(1) (p = 0, bounded Lipschitz φ′, β = min(1, 2/(p_out+1)) at every depth) | **CG** | See "Thm 5 key mechanism" below. |
| Thm 5(2) (p ≥ 1, φ′ ∈ PL(p−1): β ≥ min(1/(p_loss+1), 1/(2p+1), 2/((p_out+1)(p+1))) for L ≥ 3; 1/(p+1) in place of 1/(2p+1) at L = 2) | **CG** | Same mechanism. Spike accounting agrees (below). |
| Thm 5(3) (sharpness for p_loss = 0) | **CG** | See below. |
| Thm 5 "forward PL moment feedback such as LayerNorm/RMSNorm" | **W as stated** | See below. |
| Thm 5(2) conservativeness for gradient-norm tests | note | See below. |
| Cor 5.1(1) (ResNets, same exponents) | **U** | See below. |
| Cor 5.1(2) (engine certification, O(D²)) | remark | See below. |

**T4a(1): the modified steps I checked.**
- The envelopes have degree 2d̃_h, (q+1)d̃_g and (p_ψ+1)d̃_g.
- Corollary 1b needs Y ≤ ν^{1/d_h}.
- Step A: ‖Δh‖ ≤ Y^{d̃_h/2}.
- Step C: the cross term uses d̃_g(k) ≤ d̃_g(t), which is exactly why the third branch of (4.5) exists. The ℓ∞–ℓ₁ term
  uses (p+1)d̃_g(k) ≤ d̃_h(t−1).
- Moments and the test: β_uncond ≤ 1/d̃_g(s) by induction.

**T4b: the idea is sound; what remains to write.**
- Under (LND), A_coeff on S_t^⊥ is invertible with a bounded inverse. Then the fluctuation and projection scalars expand
  exactly into the h^{r−1}, so R^t ≡ 0.
- On inactive edges the coefficients are O(√(Y/ν)). They are absorbed as η·√(Y/ν), and on the ball ‖z‖ ≤ M√Y the
  truncated-degree inequality (4.7) caps their degree at 1.
- The radii and c₀ are ordered without circularity (η bounded independently of c₀).
- Still to write:
  - Lemmas 3, 4 and 6b for the n-dependent family Ψ(·; n, Y), including Corollaries 1a/1b for truncated non-Gaussian
    rows;
  - the "prefix compactness ⇒ empirical Gram ⪰ ½λ₀²" step;
  - the Cholesky diagonal bound λ_r ≥ λ₀/√(2R), which is correct.
- (LND) is a property of the limit, not a syntactic one.

**Lemma 4.1 (C).**
- The trace mean and variance of the quadratic form are right.
- Normalized traces of products stay bounded below through the induction (free-probability style); Chebyshev gives
  1 − O(1/ν).
- The v ↦ −v reflection bound is 1/8.

**Lemma 4.2 (C).**
- Pairing U_r = (Z_{2r−1} − Z_{2r})/√2 removes the common Z̄.
- Anderson's inequality is used correctly.
- Numbers: E min(|14Z|, 1) ≈ 0.97 and E clip₁(14Z)² ≈ 0.96, both above 0.94. Hoeffding with m ≥ 500 gives ≥ 0.59.

**T4c(2) (CG).** The chain and reflection argument and the Ż→0 Cauchy–Schwarz bound in the M_{t*} = M_{s₀}ᵀ case are
correct. Gaps:
- (i) The test's scale σ₀² = σ²ρ_in/ρ_m depends on ρ = n/ν, so ψ is not one fixed function on 𝓑_R. The same holds for
  κ(T) normalised at one ρ.
  - Fix: use σ₀ := its maximum over K_R and a normalisation constant bounded on K_R. The margins survive.
- (ii) "Propagate along Γ via clip₁ and Hoeffding" is a sketch. It mirrors Witness B for D = 2k+1, with a strictly
  increasing τ ↦ E clip₁(τZ)².
- (iii) If a chain matrix also has a use with a constant initial-vector input, that use is harmless to the lower bound,
  but this is not said.
- (iv) The condition is sufficient, not characterizing.

**Thm 5 key mechanism (Parts 1–2).**
- The forward MatMuls are first uses, so R ≡ 0 exactly.
- Δu^ℓ = φ′(g̃^ℓ)R^{b^ℓ}, which is linear, so the cross term is ≤ C‖R‖ by Cauchy–Schwarz.
- Backward Onsager terms re-inject only h^{ℓ−1} (degree p+1). So the degree of u is d′+p+1 (anisotropic), not (p+1)².
- In Part 1, the net uses the coordinate-max event because φ′(x)y is PL(1).

**Thm 5(2): spike accounting.** My independent spike calculus agrees:
- g^ℓ₁ = M → h^ℓ₁ ~ M^{p+1} → refocus in b^ℓ → u^ℓ₁ ~ M^{2p+1};
- readout through W_ℓᵀ (Lemma 4.2), with cost n^{1/(2p+1)};
- the coherent channel costs n^{1/(p+1)}, which is not dominant.

**Thm 5(3) (CG).** It is correct up to:
- (i) the same ρ-dependent σ₀ / κ issue as T4c;
- (ii) the κ(T)⁴ formula, which drops a factor ρ_L/ρ_{L−1} on the hat term: Var Ẑ_b = (ρ_L/ρ_{L−1})κ²E ReLU^{2p+2}.
  This is harmless because κ → ∞ either way;
- (iii) the "genuine C¹ activations" are φ_ℓ ≡ 1 for ℓ ≤ L−2, which is valid but degenerate;
- (iv) the L ≥ 4 first-layer gradient-energy variant (Paley–Zygmund), which is a parenthetical sketch: **U**.

**Thm 5 "forward PL moment feedback such as LayerNorm/RMSNorm" (W as stated).**
- x/√μ is not jointly PL near μ = 0.
- With forward moment feedback, u^{ℓ−1} = φ′(g)⊙b omits the backward terms through μ, so the program is no longer true
  backprop.
- The theorem holds for moment-free MLPs (or feedback that is not differentiated).

**Thm 5(2): conservative for gradient-norm tests.**
- At L = 2 the exponent "improves to 1/(p+1)".
- But a test on ‖∇W₁‖² = Ave(φ′(g¹)²(b¹)²) is a moment of degree q = 2p+1 reading b¹. Through p_out this gets
  1/(p+1)², not the true 1/(2p+1).
- So that clause is valid as a lower bound but not sharp.

**Cor 5.1(1) (U).**
- For a plain ResNet it is plausible: the forward R ≡ 0 and Δb is linear in the R's.
- It is unproved, and "pre-norm" adds normalisation moments, which runs into the same problem as above.

**Cor 5.1(2) (remark).**
- The algorithm is well-defined.
- "Certifies β_graph under (LND)" is not syntactic, because (LND) is a limit property.
- "Matching the verified-core design" is puffery.

## 4. Overclaims, contradictions, hygiene

- One draft. No "wait" repairs. No contradictions with the body. There are about 65 exclamation marks (style only).
- **Overclaims.**
  - Title: "Final Clean Proof". It is accurate for §§1–3 only.
  - Theorem 5 is titled "unconditional, sharp". Sharpness is shown only for p_loss = 0 and specific tests. Feedback via
    LayerNorm/RMSNorm is W (§3).
  - "Matches term-for-term `class_zdot_identification`": only the normal-equation conjunct matches.
- **No contradiction** between T4c and Thm 5.
  - With generic PL(p) maps on the MLP topology, β_graph = (p+1)^{−2} is attainable: the u-Nonlin is chosen freely,
    e.g. ReLU(b)^{p+1}.
  - With the backprop map φ′(x)y, the exponent is 1/(2p+1).
  - So the exponent depends on the maps, not only on the topology. This is consistent with T4c ("there exist PL maps").

## 5. What is established, open, wrong

**Established (C).** For p, p_ψ ∈ ℕ₀, D ≥ 1, any VarDim NETSOR⊤ program with constant initial vectors, arbitrary matrix
reuse in both orientations, any number of classes, jointly PL(p) Nonlins and moments (feedback allowed) and a PL(p_ψ)
test, on 𝓑_R:

- **Upper bound.** For every ε ∈ (0, 1], P(|dev(n)| ≥ ε) ≤ C exp(−cν^{β*}), with
  β* = min(1, (p+1)^{−⌊D/2⌋}, 2/((p_out+1)(p+1)^{⌊(D−1)/2⌋})).
- **Matching witnesses.** They exist with arbitrarily small exponent constant, so β* is the exact class exponent.
- **D = 3.** β* = min(1/(p+1), 2/((p_out+1)(p+1))).
- **Schedules.** A.s. convergence on a ratio schedule under every coupling ⇔ Σ_m exp(−c w_m^{β*}) < ∞ for every c > 0.
- **Proof structure** (each piece C, and ready for Lean):
  - adaptive Gaussian conditioning (Lemma 2);
  - the inverse-free identity;
  - Lemmas 1, 3, 4, 5;
  - the Ż identification matched to the repo's `Spec.stage` / `cdc_plus_zdot_*` normalisation (Lemma 6a).

**Established with fixable gaps (CG).**
- Per-program exponent β(𝒫, ψ) ≥ β_uncond, and ≥ β_graph under (MDT) or (LND).
- Per-program witnesses on matrix-disjoint critical paths.
- MLP forward+backward:
  - for p = 0 with bounded Lipschitz φ′: min(1, 2/(p_out+1)) at every depth;
  - for p ≥ 1 (L ≥ 3): min(1/(p_loss+1), 1/(2p+1), 2/((p_out+1)(p+1))), attained for p_loss = 0.
  - This holds for moment-free MLPs only.

**Open.**
- The per-program exact exponent when (MDT) and (LND) both fail.
- Attainment when every critical path reuses a matrix.
- ResNets / pre-norm.
- Sharp per-program degrees for non-isotropic Nonlins in general: Thm 5's anisotropic degree is a special case, and β_graph
  uses isotropic degrees.

**Wrong.** Only the LayerNorm/RMSNorm-feedback clause of Theorem 5, as stated.

**Formalization next (ranked).**
1. Lemma 2 Step 1 (the conditioning induction (⋆_t)). It is now fully written.
2. Lemma 6a(1)–(2) against the repo's normal-equation definitions. This is pure L² algebra plus Gaussian independence.
3. The degree recursions (4.1)–(4.5) and (MDT) as executable checks.
4. Lemmas 4.1(2) and 4.2 for the witnesses.
