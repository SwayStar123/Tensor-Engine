# P445 referee report: sharp transpose exponent for VarDim NETSOR⊤ PL programs (G9)

Answer: `results/pro_answers/P445-neon.md`. Prompt: `results/pro_prompts/P445_g9_transpose_exponent.md`.
Numerical check: Lemma 2's identity (2.1) was checked in numpy (n = 40, one matrix used 7 times in the orientations
+,−,+,−,+,+,−, with an exactly singular Gram matrix forced at step 4). The maximum error was 1e-14 at every step.

## 0. Bottom line

- **The file is two concatenated drafts.**
  - Lines 1–31 are a truncated first draft. Line 31 breaks off mid-formula. That draft cites objects that appear nowhere
    in the file: Theorems 1/2A/2B, Lemma 0.6, an "Exact-Span Stability" hypothesis, an open D ≥ 4 feedback subcase,
    a D = 4, p = 2, β = 2/9 counterexample, and Corollary 4B (MLP depth-independence).
  - Lines 32–444 are a second, self-contained draft. Only this draft is proved, and it claims everything unconditionally.
  - Its proof route avoids Gram inversion entirely. That is exactly what removes the first draft's non-degeneracy
    hypothesis, so the unconditional claim is not an oversight: the second draft supersedes the first.
- **The main result is established, with fixable gaps (CG).** For p ≥ 1 (and p = 0), every D ≥ 1, with transposes,
  arbitrary reuse, multiple classes and PL moment feedback, on balanced boxes:
  - the concentration bound P(|dev(n)| ≥ ε) ≤ C exp(−c ν^{β*}) holds with
    β* = min(1, (p+1)^{−⌊D/2⌋}, 2/((p_out+1)(p+1)^{⌊(D−1)/2⌋}));
  - matching witnesses exist, with arbitrarily small exponent constants.
  - So the conjecture is true, and the loss was in the proof of (L).
- **Why the proof works.** The inverse-free conditioning identity (Lemma 2) turns every G-var into:
  - a row-wise polynomial-growth function Φ^g_t(𝐆_α; Θ) of **exactly i.i.d.** Gaussian rows,
  - plus an ℓ₂-small remainder R^t.
  All data dependence goes into a bounded, finite-dimensional parameter Θ, and the empirical bounds hold uniformly over Θ
  on a compact ball. This settles the i.i.d. objection, the random-scalar objection and the feedback objection at once.
  Anchoring is a deterministic compactness argument at the moving centre ℓ_c(n/ν), so (G1) is not needed.
- **T3 (the iff) is correct, given T2.**
- **T4 is mostly sketch.**
  - The per-program lower bound under limit non-degeneracy is plausible but unproved (U).
  - "Topological sharpness for every live topology" is **false** as stated (counterexample in §3).
  - The D = 4 / 2/9 example and Corollary 4B are absent from the body (U).

## 1. Verdicts

| Item | Verdict | Notes |
|---|---|---|
| Lemma 1 (truncated-Chernoff Nagaev, sub-Weibull, α ≤ 1) | **C** | Every step re-derived: truncation; λ ≤ (c/2)M^{α−1} gives λu ≤ (c/2)u^α on [0, M]; the integration-by-parts constants B and C₁; Chernoff with BNλ ≤ t/4. The hypothesis t ≥ 4 is unused. It needs independent mean-zero summands, and it gets them (see Lemma 4). |
| Cor 1a (i.i.d. Gaussian polynomial averages, exponent min(1, 2/r)) | **C** | |
| Cor 1b (√N fluctuations at level √Y for 4 log N + C₂ ≤ Y ≤ N^{1/(r−1)}) | **C** | Arithmetic checked: c(t/4)^{2/r} ≥ Y ⇔ Y^{r−1} ≤ N, once C₀ ≥ 4c^{−r/2}. |
| Lemma 2 (inverse-free Bolthausen identity (2.1) and independence of the G_t) | **C** for the identity, **CG** for independence | (a) Details below. |
| Spike degrees (2.2): d_g(t) ≤ (p+1)^{⌊(t−1)/2⌋}, d_h(t−1) ≤ (p+1)^{⌊t/2⌋} | **C** | d_g(2) = 1 because h⁰ is constant, so one amplification costs two MatMuls. |
| Lemma 3 (mollified Stein: existence of bounded Onsager scalars γ) | **C** | (G_s) enters only through Z^lin_r. The chain rule is applied through a symbolic representation. The mollified PL and gradient bounds are uniform in ε. The subsequence plus dominated-convergence step is fine. No non-degeneracy is needed, since only existence of γ is claimed. |
| Lemma 4 (uniform empirical, Stein-fluctuation and coordinate-max bounds) | **CG** | Gap: the envelope in 4(2) is stated with d_g(D). A test or terminal moment may read g^s with d_g(s) > d_g(D) (e.g. when g^D is a fresh forward MatMul). Fix: use max_{s ∈ in(ψ)} d_g(s), or the uniform bound (p+1)^{⌊(D−1)/2⌋}. Nets: 4(3) uses a net of size independent of n; 4(4) uses size (C√ν)^K, so the union bound costs O(log ν) ≪ Y. Legitimate. |
| Lemma 5 (g^t = g̃^t + R^t, ‖R^t‖₂ ≤ C Y^{ρ_t/2}, ρ_t = (p+1)^{⌊(t−1)/2⌋} − p) | **CG** | (b) The bookkeeping is right. Defects: a mid-proof "Wait:" repair at line 233 (its conclusion Δμ = 0 is correct, since Θ stores the realized moments); sums over s < t should be over in(t−1) (harmless); p ∈ (0, 1) is claimed in §1 but not treated (moment Hölder needs the q < 1 branch; a one-line fix). |
| Lemma 6 (compactness anchoring to Yang's limit at ρ = n/ν) | **CG** | (d) The anchoring is at the moving centre and holds uniformly on K_R. It is deterministic, so there is no bias term and no (G1). Gap: it states, without proof, that the Gaussian-projection form Ż = σ²(ρ_in/ρ_m) 𝓘_t(Π_{𝓗_t} Φ^h) is "precisely Yang's" Ż. This needs a short lemma: Stein's identity shows the projection form equals Yang's Σ_y Z^y E[∂Z^x/∂Ẑ^{Wy}], and the VarDim ratio factor must be matched to the repo's limit definition. |
| T2 "≤" (concentration at β*) | **CG** | Follows from Lemmas 4–6 once the gaps above are fixed. |
| Cor T1 (D = 3: β* = min(1/(p+1), 2/((p_out+1)(p+1)))) | **CG** | Inherits from T2. The case split p_out ≤ 1 vs > 1 is right, and 2/(p+1)² < 1/(p+1) ⇔ p > 1. |
| (f) β_fwd is redundant for D ≥ 2 | **C** | (p+1)^{−⌊D/2⌋} ≤ 1/(p+1), and the second term is ≤ 2/(p_out+1) ≤ 2/(p_ψ+1). |
| Witness A (β = 1; tanh test, Gaussian tilt, constant η²R) | **C** | The likelihood ratio exp(−ηΣ(x−η) − Nη²/2) is correct. ε_η → 0 as η → 0, which T2's quantifiers allow. |
| Witness B, D = 2k ((p+1)^{−k}, κ(T)·ReLU(·−T)^{p+1}, readout B, min(\|x\|,1)) | **C** | (g) Reflection lemma (3.1) is correct for N ≥ 2. ℓ = E min(\|Z\|,1) ≈ 0.631 does not depend on T. E min(\|20Z\|,1) ≈ 0.96. C(T) → 0 makes the constant arbitrarily small. |
| Witness B, D = 2k+1 (adds clip₁ and a fresh C) | **C** | E clip₁(Z)² ≈ 0.516 and E clip₁(20Z)² ≈ 0.96, so the margin holds. Range: p_out ≤ 1. |
| Witness C (2/((p_out+1)(p+1)^k), k = ⌊(D−1)/2⌋, φ_T test or terminal moment) | **C** | φ_T ≥ 0, so Ave ≥ φ_T(g₁)/N ≥ 2 = ℓ + 1 for every ε ≤ 1. For even D it duplicates the last MatMul (g^D ≡ g^{2k+1}). That is legitimate padding. |
| Case split (summary table) | **C** | D even: B is active iff p_out ≤ 2p+1, otherwise C. D odd: B iff p_out ≤ 1, otherwise C. D = 1 / p = 0: A or C. |
| T2 "≥" converse (every c₀ has a member with lower bound c₁ exp(−c₀ν^{β*})) | **C** | |
| T3 (iff schedule) | **C** given T2 | (⇐) first Borel–Cantelli (S). (⇒) bounded-subsequence case via a repeated finite profile, otherwise the witness with C_wit(2ρ)^{β*} ≤ c₀ plus second Borel–Cantelli under the product coupling. |
| Feedback example in §4.3 (D = 2, μ₁ = Ave\|g¹\|^{p+1}, h¹ = μ₁1, exponent 2/(p+1)) | **C** (sketch-level, true) | It shows that intermediate moments enter the per-program exponent but not the class exponent. |
| T4b(1) (per-program β ≥ β_graph under limit non-degeneracy) | **U** (plausible) | "R^t ≡ 0" needs the scalar·û_s terms absorbed into Θ as coefficients of size √(Y/n) on bounded-inverse-Gram expansions of √n û_s. None of this is written out. |
| T4b(2) (forward and monotone-degree programs, unconditional) | **U** | Forward: follows from (F). Monotone-degree: no proof. |
| T4b(3) ("sharp on every live topology") | **W** | Counterexample in §3. |
| T4a (β_uncond for singular heterogeneous graphs) | **U** | The ρ_t recursion is ad hoc and has no proof. |
| First-draft claims: Thm 2B / Exact-Span Stability / open D ≥ 4 subcase | Superseded | The body's route needs no span stability. The "open subcase" is closed by the body, provided the CG items are fixed. |
| D = 4, p = 2, β = 2/9 per-program counterexample | **U** (absent) | Not in the body. 2/9 > 1/9 = class β*, so it could not contradict the class result anyway. |
| Corollary 4B (MLP forward+backward, depth-independent min((p+1)^{−2}, …)) | **U** (absent) | Not in the body. The heuristic is plausible: backward Onsager terms re-inject only forward H-vars, whose degree stays p+1. |

## 2. Key steps checked (the questions asked)

- **(a) Lemma 2.**
  - Step 2 is pure linear algebra and holds for **any** vectors h^{t−1} and any ξ. Checked line by line:
    - V_r ⊆ V_t;
    - S_s^⊥ = {r ∈ S_t^=, r < s};
    - û_s ⊥ V_r for r ∈ S_s^⊥;
    - the cancellation of the r < s terms.
    The numpy check agrees, including with a singular Gram matrix.
  - Gram singularity costs nothing: û = 0 and λ = 0, with ξ filling the gap, and no inverse appears anywhere.
  - Independence (Step 1) is the standard adaptive Bolthausen / Bayati–Montanari conditioning. As written ("rotating
    bases") it is terse. Fix:
    - condition on the larger σ-algebra 𝒢_{t−1} = σ(all observed A_m h, A_mᵀ h up to t−1; ξ_{<t});
    - show that P_V^⊥ A P_U^⊥ given 𝒢_{t−1} is distributed as P_V^⊥ Ã P_U^⊥ with Ã independent (cite Bayati–Montanari
      2011, Lemma 11);
    - note that F_{t−1} ⊆ 𝒢_{t−1}, since each G_r is a function of M_r û_r and ξ_r.
  - Reuse in both orientations is handled by S^= and S^⊥.
- **(b) Remainder and Onsager bookkeeping.**
  - The refocused spike is in the **main** term: Ż^t = Σ γ_{t,r} Φ^h_{r−1}. That is where d_g reaches (p+1)^{⌊(t−1)/2⌋}.
  - The three candidate leaks are all controlled:
    - **Memory coefficients:** γ is data-dependent but bounded by C^Stein.
    - **Coherent mean channel:** (1/√n)⟨G_s, h̃⟩, of order M^{p+2}/√n, is controlled at √Y by Cor 1b. It requires
      Y ≤ ν^{1/d_h}, which holds.
    - **Spike × random scalar:** the scalars lie in B_K on the good event, and the good event fails with probability
      ≤ e^{−cY}.
  - Scalar·û_s terms with a possibly localized û_s go into R^t with ℓ₂ norm ≤ √Y, which is the worst case of one fresh
    spike.
  - The ρ_t = d − p slack is checked: (p+1)ρ_s ≤ ρ_s + p(p+1)^{⌊(s−1)/2⌋} and 1 + pρ_k ≤ (p+1)^{⌊t/2⌋}. Together
    these give (2.9), Step C item 2, and Step D.
  - No term is dropped.
  - The P444 referee's "beyond √n" regime never occurs on the good event: Y^{ρ_t/2} ≪ √ν.
- **(c) The i.i.d. issue.** Lemma 1 is applied only to rows of the G_t, which are **exactly** i.i.d. N(0, σ²I) and
  independent across t. Data dependence enters only through Θ ∈ B_K, handled by sup-over-net bounds:
  - net size O(1) for averages;
  - net size (C√ν)^{dim Θ} for the √n-scaled Stein sums.
  The union bound costs log ν. Legitimate.
- **(d) Anchoring.** Lemma 6 anchors at ℓ_c(n/ν; ψ) directly, uniformly over the compact K_R × B_{K_D}. It needs
  continuity of ℓ_c (a given) and the Ż identification (CG).
- **(e) Feedback.** The realized moments are coordinates of Θ, so Δμ ≡ 0 inside the remainder. The approximate fixed
  point (2.5) comes from uniform averages, and the deterministic radii K_t are built in order, so there is no
  circularity. Feedback does not change the class exponent, because intermediate moment integrands have exponent
  ≥ 2/(p+1)^{⌊D/2⌋}.
- **(f) β_fwd redundant:** C.
- **(g) Witnesses.** Each lower bound is c₁ exp(−C(T) N^{β*}) with C(T) → 0 (or η²R → 0), at a fixed ε₀ independent of T.
  That is exactly what the second Borel–Cantelli step in T3 needs. No bulk control is needed, thanks to the reflection
  trick, Hoeffding given the spike, and φ_T ≥ 0.

## 3. Defects, overclaims, contradictions

1. **File hygiene.** There are two drafts, the first truncated mid-formula. Its §-summary claims (2A/2B, Lemma 0.6,
   4B, 2/9, the open subcase) contradict the body or are absent from it. Treat lines 1–31 as void.
2. **Mid-proof repair:** "Wait:" at line 233. The conclusion is correct, but the text needs a rewrite.
3. **Envelope degree slip** in Lemma 4(2) (see the table).
4. **p ∈ (0, 1)** is claimed in §1 ("p ≥ 0") but is not covered by Lemma 5's Hölder branch for moments. It is a
   one-line fix.
5. **The Ż identification** in Lemma 6 is asserted, not proved.
6. **T4b(3) is false.** The degree d_g(t) = max_{r ∈ S_t^⊥} d_h(r−1) ignores whether h^{t−1} depends on g^r. If it does
   not, γ_{t,r} = E ∂Φ^h_{t−1}/∂Z^lin_r = 0 for **every** choice of nonlinearities, and nothing is refocused.
   - Topology: g¹ = A₀1, h¹ = φ(g¹), g² = A h¹, h² = 1 (constant, so in(2) = ∅), g³ = Aᵀ1, and ψ reads (g², g³).
   - The graph assigns d_g(3) = p+1, so β_graph ≤ 2/((p_ψ+1)(p+1)).
   - But g³ = Aᵀ1 is exactly i.i.d. N(0, 1): the column sums of A are i.i.d. So the ψ-part through g³ has exponent
     2/(p_ψ+1). For large p_ψ the true exponent exceeds β_graph under every PL choice.
   - Fix: take the max only over r ∈ S_t^⊥ such that g^r is a data-ancestor of h^{t−1}. Then β_graph is still a valid
     **lower** bound (it is conservative), but sharpness needs a proof.
7. **"Every standard layered network"** (T4b(2)) and the MLP corollary are unproved.

## 4. What is established

**Theorem (established, CG).**
- Hypotheses: p ≥ 1 or p = 0; D ≥ 1; R ≥ 1; any VarDim NETSOR⊤ program with constant initial vectors and D MatMuls;
  arbitrary matrix reuse in both orientations; any number of classes; jointly PL(p) Nonlins and moments (moment
  feedback allowed); a PL(p_ψ) test reading G-vars and moments; p_out as in the prompt.
- Conclusion: for every ε ∈ (0, 1] there are C, c, N₀ such that, on 𝓑_R with ν ≥ N₀,
  P(|Ave_c(n; ψ) − ℓ_c(n/ν; ψ)| ≥ ε) ≤ C exp(−c ν^{β*}), with β* = min(1, (p+1)^{−⌊D/2⌋}, 2/((p_out+1)(p+1)^{⌊(D−1)/2⌋})).
- Witnesses: for every c₀ > 0 a member of the class (Families A/B/C) has P(|dev| ≥ ε₀) ≥ c₁ exp(−c₀ ν^{β*}).
- Consequences: β* is the exact class exponent and is attained; Corollary T1 (D = 3) and T3 (iff ⇔
  Σ_m exp(−c w_m^{β*}) < ∞ for all c > 0) follow.
- Remaining work before calling it C: the Lemma 2 Step 1 citation, the Lemma 6 Ż lemma, the Lemma 4 envelope degree
  and the p ∈ (0, 1) branch. None of these is a mathematical risk.

**Open:**
- T4: the per-program exact exponent (both bounds, and the right graph invariant);
- T4a;
- the MLP corollary;
- non-integer p ∈ (0, 1) (routine).

**Wrong:** T4b(3) as stated.

## 5. Formalization candidates (ranked)

1. **Lemma 2 Step 2: the deterministic identity (2.1).**
   - Statement: for one matrix A ∈ ℝ^{n_out×n_in}, orientations σ_1..σ_D, **arbitrary** vectors h⁰..h^{D−1} of the
     right sizes, and arbitrary ξ_t, define û_t, α_{t,r}, λ_t and G_t by the Gram–Schmidt and projection formulas of
     Lemma 2. Then A^{σ_t} h^{t−1} equals the right-hand side of (2.1), for every t.
   - It is pure finite-dimensional linear algebra with no probability and no inverses. It is numerically confirmed,
     including singular cases, and it is the backbone of the proof.
2. **Lemma 1 (sub-Weibull truncated Chernoff)**, exactly as stated, with α ∈ (0, 1], K ≥ 1 and the hypothesis
   C₁N e^{−(c/2)(t/4)^α} ≤ t/4. It is self-contained and clearly true; the probability side needs only MGFs and
   independence.
3. **Degree and exponent arithmetic.** (i) For the recursion (4.1) with uniform p on any program DAG,
   d_g(t) ≤ (p+1)^{⌊(t−1)/2⌋} and d_h(t−1) ≤ (p+1)^{⌊t/2⌋}. (ii) The slack inequalities of Lemma 5. (iii) The case
   split of β* (which term is active; β_fwd redundant for D ≥ 2). This ties directly to the engine if the engine reports
   the concentration exponent or schedule condition, and it is cheap.
4. **Reflection lemma (3.1).** Statement: for v with a sign-symmetric law independent of w,
   P(⟨v, w⟩ ≥ 0 ∧ ‖v‖² ≥ a) ≥ ½ P(‖v‖² ≥ a); and P(χ²_N/N ≥ ½) ≥ ½ for N ≥ 2. Together these give (3.1). Small and
   clearly true.
5. **Witness C's κ(T) scaling** (arbitrarily small constants). Medium effort; it needs Gaussian tail lower bounds.
6. **Lemma 3** (Stein with mollification), then **Lemma 6** (compactness anchoring), then full T2. Large; do them only
   after items 1–4 and after the Ż lemma is written down.
