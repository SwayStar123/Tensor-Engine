# Referee report: P452 T4a (trained CLT for entrywise updates of hidden matrices)

Answer refereed: `results/pro_answers/P452/T4a.md`. Givens checked against `P450/round2/B_CLT.md` and `P450.md` §8.
Referee scripts: `scripts/ref_t4a/`, seeds fixed in each file, outputs in `*.out`:
- `lemma_q.py`: Lemma Q constants on 2·10⁴ random histories.
- `if_quad.py`: an independent influence function for §6, computed by deterministic quadrature, plus a Gâteaux check of
  the recursion. It ran for 8.3 min, longer than the 5-min budget.
- `exec_cov.py`, `exec_row.py`, `row_cov.py`: executed networks with fresh seeds and seven new test statistics.
- `misc_checks.py`: Example 5.1, the ε-shift for Cor B.3, and the inverse moments of SiLU backward rows.
- `rerun_clt_cov.out`: a rerun of the author's `clt_cov.py`. Its theory numbers reproduce exactly.

## Verdicts at a glance

| Item | Author | Referee |
|---|---|---|
| Lemma R⁺ | PROVED | **OK** (PROVED). The conditioning goes through. Scope wording is S1; ordering and identification are S2 |
| Lemma Q | PROVED | **OK** (PROVED). One typo (S8) |
| Theorem A (smooth CLT, any depth, any k, AdamW at fixed ε̃ > 0) | PROVED | **OK** (PROVED) for Outer instructions with one summed index. Release-model coverage needs (RS) checked; it can fail at damped steps (S3) |
| Cor 3.4 | PROVED | OK |
| Theorem B (as a conditional theorem under (OBL), (OD)) | PROVED | **OK** as a conditional theorem |
| Theorem B coverage claims (table, one-line answer, §4.3 "Coverage", §7) | "every statistic at step 2, any depth" | **MUST-FIX (M1)**. (OBL) is provably false for SiLU / GELU / SwiGLU, for Gaussian-innovation backward rows, and for transposed reads with Gaussian columns |
| Prop B.2 | PROVED | OK. It applies to tanh-type top-layer forward reads only |
| Cor B.3 | PROVED | **MUST-FIX (M2)**. Hypothesis (P3) is missing. With (P3) added: PROVED. The rate condition is for convenience (S6) |
| Example 5.1 | PROVED | OK, with a factor-2 typo (S9) |
| G (general case) | OPEN | OPEN. "One lemma missing" understates what is missing (S10) |
| Adam β₂ > 0 codimension paragraph (§5.3) | asserted | **SHOULD-FIX (S5)**. It is a genericity claim and is unproved; "bookkeeping" understates the work |
| Numerics (§6) | confirmation | **Confirmed** independently, including the two-point term k₁. The n = 150 bias explanation is not reproduced (S7) |

---

## MUST-FIX

### M1. Theorem B's coverage is overstated, and §7 licenses the engine where the hypotheses are provably false

**Where.** Several places carry the same overstatement:
- Table row B: "Covers every statistic read at step 2 … of any-depth programs".
- The one-line answer: "Under H_ε (Q₀), sign and Lion it holds for every statistic up to step 2".
- §4.3 "Coverage of Theorem B": "forward, backward and the k = 2 sums S … any depth and any B".
- §7 "Computes": "licensed … at k = 2 under H_ε / sign / Lion with smooth activations and vector rules (Theorem B)".
- §7 "Must state": "(P1)'s |ρ|^{−1} ∈ 𝒲 is a modelling assumption for SiLU / GELU backward rows".

**Why it is wrong.** (OBL) asks for m ∈ 𝒲, that is, all moments. The flip probability for a fixed free row ω is about
min(1, Cδ/|ρ(ω)|). Take δ = |ρ(ω)|. Then the left side of (OBL) is of order 1, so (OBL) forces
m(ω) ≳ |ρ(ω)|^{−(1−γ)}. This needs only ∂_ϑρ ≠ 0 near {ρ = 0}, which is the generic case. Hence m ∈ L^q only if
|ρ|^{−(1−γ)} ∈ L^q. Whenever the backward row ρ ∈ ℝ^B has a bounded density at 0, P(|ρ| < s) ≍ s^B. Then m has moments
only of order q < B/(1−γ), and **(OBL) fails**. Note that (OBL) itself fails, not only its sufficient condition (P1).

This happens in three cases:
- **SiLU / GELU / SwiGLU backward rows.** φ′ has a simple zero where h has positive density. `misc_checks.out (c)`
  gives P(|ρ| < s) = 1.6·10⁻², 1.6·10⁻³ at s = 10⁻², 10⁻³ for B = 1 (∝ s), and 7.9·10⁻⁴, 1.4·10⁻⁵ for B = 2 (∝ s²).
- **Every hidden matrix below the top.** Its backward row φ′(h)(Wᵀdz)_i carries the fresh Gaussian innovation of its
  Wᵀ MatMul.
- **The transposed orientation.** For backward reads Σ_i sign(κ_ij)dz_i, the roles of ρ and σ swap, as §4.3 itself
  says. So |σ|^{−1} ∈ 𝒲 is needed, and that fails for Gaussian forward columns (§6's x, init Uξ) at every B.

The answer itself says, in §4.3, that (P1) "fails as stated" for SiLU / GELU and for innovation-carrying rows. The
table, the one-line answer and §7 contradict that sentence. And (P1) cannot be "stated as a modelling assumption" for
SiLU: it is false.

**Fix.** Restrict the coverage statements to what is verified:
- forward reads at step 2 through the top hidden matrix;
- a backward row of the form (ϑ-free factor) × (derivative bounded below with all inverse moments, e.g. tanh);
- anti-concentrated columns, with (P3).

This is the §6 class: any B, frozen or C^{1,1}-trained vectors. Then:
- Say that the release model (SiLU / SwiGLU, deep, trained input layer) at k = 2 under H_ε / sign / Lion is **OPEN**.
  It needs the unwritten finite-moment versions of Theorems A and B, which can cover at most B·(steps) above a
  program-dependent moment order, never B = 1. Row-level kinks (Theorem B⁺) are also needed.
- Remove "(P1) is a modelling assumption" from §7.
- In §7, license the k = 2 CLT-size reading under H_ε only for the verified class. Elsewhere the reading should carry
  the "conjectural" label, as the answer already does for k ≥ 3.

### M2. Cor B.3 omits (P3), and it does not cover §6's model

**Where.** §4.4: "under (P1), (P2) with λ ≡ λ′ ≡ 1. Then the conclusion of Theorem B holds".

**Why.** Theorem B's conclusion needs (OD), and Prop B.2 derives (OD) only from (P3). (P1) and (P2) hold for any bounded
column density. They allow an angular law whose Φ(e) has a kink at ê. Then K(ω; ·) is not differentiable at ϑ̊, and
√nK(ω₁; ϑ_n) has a non-Gaussian, |ξ|-type limit, by the mechanism of Prop 4.4. So the statement as written does not
follow.

In addition, λ ≡ 1 excludes the §6 model (λ = v_i). The answer's numerics are therefore not an instance of Cor B.3.

**Fix.** Add (P3), or say "under the hypotheses of Prop B.2 (P1)–(P3) with λ ≡ λ′ ≡ 1". With that change the proof
stands: the min(1, ε/|κ|) bracket in the cell decomposition is routine. Corrected verdict: **PROVED with (P3)**.

---

## SHOULD-FIX

### S1. "NE⊗OR⊤ programs" in Lemma R⁺ and Theorem A covers only one summed index

The measure-program instruction (O) and Lemma V.2 handle y_i = n^{−1}Σ_jψ(x_i, x_j). The problem's OuterNonlin has
r ≥ 1 summed indices, n^{−r}Σ_{j₁…j_r}. For r ≥ 2, (O) needs μ^{⊗r}, and Steps (M) and (O) need V-statistics of order
r + 1.

Entrywise optimizers need only r = 1, so the release-model claim is unaffected. State the class as "Outer instructions
with one summed index", or extend Lemma V.2.

### S2. Lemma R⁺: the order of the induction, and the identification with the TP limit

- **P(E_n) → 1 uses Gram convergence**, which Theorem A(i) proves through the representation. There is no real
  circularity: the localised measure program is defined for every sample, (V1) gives its LLN, and its rank event then
  equals the actual program's. Write this as one joint induction over instructions.
- **θ(P) = Θ̊ is argued "by uniqueness of limits" through the NE⊗OR⊤ Master Theorem.** For polynomial-growth kernels
  that theorem needs Tier 1 or (RS_lim) (§3.4), and Theorem A then says "no Tier restriction". The clean route is
  direct. The population measure program *is* the TP recursion: the given Lemma R's "the population version is the TP
  limit", with β̊ = 0, s̊e as Ẑ, Ud̊ as Ż, and (O) at P as E_{Z′}ψ(Z, Z′). Use that route and drop the appeal to the
  Master Theorem.

I checked the core of Lemma R⁺ (scrutiny point 1). The Outer part K of W_k = c_kW₀ − K is a measurable function of
vectors computed before the MatMul, so it is 𝔉-measurable. Knowing W_kx′ and K is the same as knowing W₀x′. The
invariant of the given Lemma R's proof ("given the answers, Π_U^⊥W₀Π_X^⊥ is an independent copy") uses only
𝔉-measurability of queries and determinism of instructions, so it holds verbatim.

Every vector is X(ω_i; P_n) for a fixed functional. The Outer output at row i is ∫ψ(X(ω_i; P_n), X(ω′; P_n))P_n(dω′),
and the MatMul coefficients are (M) / (S) scalars. The Lean citation is accurate:
`TensorEngine.Programs.GenX.resampleGen_law` (`formal/TensorEngine/Proofs/Programs/General/X/LawG.lean`) takes
`X : InMap`, a measurable map of the whole answer array, so it covers Outer queries. Verdict: **OK**.

### S3. Release-model coverage of Theorem A depends on (RS), which can fail at damped steps

Take a parameter with a zero-limit init gradient: a scalar gate under H_sym, or W_Q / W_K under H_unif when nothing else
moves a downstream MatMul input. At fixed relative ε̃ its step is Q_ε̃(n^{−½}uM) ≈ n^{−½}uM/ε̃. A later MatMul input is
then x + O_P(n^{−½}), so s̊² = 0 and (RS) fails. This is exactly P450 Remark 1.1's situation.

Remark 1.1's rewrite does not rescue the case:
- It needs C² maps, and Q_ε is C^{1,1} but not C². `lemma_q.out` gives Q″(±10⁻³) = ∓7.95 against the jump ∓2/ε² = ∓8
  at ε = ½.
- Remark 1.1 is itself not re-refereed (P450 §8).

The rewritten query ∫₀¹∇Q_ε(sgM)ds·M has a kink in g at g̊ = 0, so (A1)'s C¹ dependence on the scalar fails.

**Fix.** Write "covers the release models whenever (RS) holds at every MatMul (checkable from limit Grams)". Add that
the vanishing-source case is not covered.

### S4. (iii) is a bound for the localised measure program, not a quantitative Master Theorem

For the actual program, (iii) gives O_P(n^{−½}) only, because L^q bounds hold on the localisation event. The problem
also puts quantitative Master Theorems out of scope (§5). Reword (iii).

### S5. The paragraph on Adam with β₂ > 0 (§5.3) asserts unproved facts

There are two problems.
- **"Free-side singular set of codimension mB", "no codimension-1 pair-level flips".** These are genericity statements.
  They fail when every step's backward row shares a multiplicative factor whose zero set moves with ϑ_n. An example is
  a frozen gate SiLU(a_i) whose pre-activation is a second query of its frozen matrix,
  a_i = c(ϑ_n)h_i + s(ϑ_n)e_i. Then the free-side singular set is that factor's zero set: codimension 1, moving with
  ϑ_n. That is a row-level kink, the case the answer itself calls OPEN. When the common factor is ϑ-free (a frozen
  readout v_i), 0-homogeneity pulls it out and it is harmless.
- **"What remains is bookkeeping".** This understates the work. At m = 2 the pair-level set {g = 0} has codimension 2,
  so E|g|^{−2} diverges logarithmically. The bound |∇²Q₀||d|² ≤ C|d|²/|g|² then has no finite second moment. A
  truncated bound, min(1, |d|²/|g|²), is needed, and its row-wise L² control is not done.

**Fix.** State the non-factorisation hypothesis explicitly. Label the paragraph's conclusion ("in the release model
under H_ε the obstruction is not Adam on matrices") as conjectural.

### S6. Cor B.3's rate condition is for convenience

The answer's remark says that oddness cancels the log singularity. I checked this in §6's model:
f̊₁(ε) − f̊₁(0) = −4.18·10⁻², −6.19·10⁻³, −6.98·10⁻⁴ at ε = 10⁻¹, 10⁻², 10⁻³. The ratio to ε is −0.42, −0.62, −0.70,
converging (`misc_checks.out (b)`). So the centring shift is O(ε), and √nε_n → 0 is expected to suffice at any rate.

Label ε_n = O(n^{−½−γ₀}) "for convenience". Note that the sub-polynomial case (e.g. ε_n = n^{−½}/log n) is not proved.

### S7. Numerics: the small-n mean explanation, and the theory error bars

- **The small-n bias.** The answer explains the n = 150 mean (+0.016, 2.6 se) as an O(1/n) bias with c ≈ +0.2. This is
  not reproduced. With fresh seeds, and with the deterministic f̊₁ (0.18605 for ε = ½, 0.30088 for ε = 0), the means are:

  | n | reps | ε = ½ | ε = 0 |
  |---|---|---|---|
  | 100 | 40000 | −0.0089 (se 0.0029) | −0.0089 (se 0.0029) |
  | 200 | 40000 | −0.0031 (se 0.0029) | −0.0034 (se 0.0029) |
  | 400 | 25000 | −0.0041 (se 0.0036) | −0.0048 (se 0.0037) |
  | 512 | 12000 | −0.0018 (se 0.0052) | −0.0020 (se 0.0052) |

  If anything this points to c ≈ −0.09. Drop the post-hoc explanation.
- **The theory error bars.** The author's two theory estimates of Var IF for sign differ: 0.3337 (`theory2.out`) and
  0.3315 (`cov.out`). The gap is 3.7 times the quoted se of 0.0006. Grid and inner Monte Carlo error in k₁ dominate,
  so quote a systematic error of about 0.003.

### S8. Lemma Q, proof of item 2: a typo in the bound at 0

|⟨a, d⟩|N(d)/(ε(N + ε)) is at most |a|√b*|d|²/ε², or C_Q b*|d|²/ε². It is not C_Q√b*|d|²/ε², since N ≤ √b*|d|.

### S9. Example 5.1: details and wording

- Given θ_n, E D′_i = 2Φ(θ_nc_i) − 1, not 2(2Φ − 1). In `misc_checks.out (a)` the regression slope is 1.01, where the
  answer's formula implies 2.
- The uniform-in-i fluctuation is O_P(n^{−½}) by DKW, not O_P(n^{−3/4}). This does not affect P_n|D′|² = O_P(n^{−1}).
- The main claim checks: E√nP_n|D|² = 1.26 ± 0.04 at n = 10⁴ against 4φ(0)√(2/π) = 1.273.
- Wording: the example proves that the method's (V1) fails after a row-level kink. It does not prove that the CLT
  fails. "Obstruction proved precise" should read "the strong-induction obstruction is proved".

### S10. G and §9: "what is missing is one lemma (FL)" understates the gap

§5.2 item 1 also needs sup-norm control, or control of the trace on {κ̊ = 0}, of the level-1 remainders. Item 3's
"When g is Lipschitz … the bound follows from κ̊'s density" is asserted without proof. §9's "Conjecture G follows by
the strong-plus-branch induction" also uses Theorem B⁺, which is only a sketch. List all three.

---

## OK (checked)

- **Lemma Q.** I re-derived the four Hessian terms. The facts ‖∇²N‖ ≤ b*/N (from B − Bggᵀ B/N² ⪰ 0) and
  max_N N/(N + ε)³ = 4/(27ε²) both check. Bias correction enters only through a and b, which do not depend on g. The
  zero history is handled by the continuous extension a/ε. `lemma_q.out` gives worst ratios to the bounds of 0.995
  (|Q| ≤ C_Q), 0.80 (gradient) and 0.61 (Hessian), over m ≤ 6, β₁ ∈ [0, 0.99), β₂ ∈ (0.01, 0.999) and
  ε ∈ [10⁻³, 10]. Note β₂ > 0 is needed for b_l > 0. **PROVED**.
- **Theorem A, §3.3** (scrutiny point 2).
  - Lemma V.1: Marcinkiewicz–Zygmund given ω₁, then Hölder interpolation. Correct.
  - Lemma V.2(a): the degenerate part has variance ≤ 2n²Ek₂², and the constant 4 checks. Correct.
  - Lemma V.2(b): split by coincidences of (1, j, l). Correct.
  - Step (O): T0–T3 reproduce exactly the four terms of Ẏ. The remainder of T2 needs only the triangle inequality,
    ‖∇₂ψ₁₂Δ₂‖₂ ≤ ‖∇₂ψ‖₄‖Δ‖₄ = o(n^{−½}), with no cancellation. The PC^{1,1} remainder is O(n^{−1}) in L² given (V1) in
    all moments.
  - Step 0's localisation supplies those moments.
  - The nested-Outer case is covered because Ẋ is genuinely two-point and Lemma V.2(b) needs only centring in ω′.
  - I found no gap. The second-order remainder is o_{L²}(n^{−½}) per row, uniformly in the sense that matters
    (exchangeability). The moment bounds for nested V-statistics are proved, not asserted.
- **Theorem B, §4.2.**
  - Decomposition (a)–(c): correct.
  - Claim B1 (differentiability, with the countable sup made legitimate by the continuity that (OBL) gives): correct.
  - Claim B2, the cell argument: exponents checked. (η + κ)d = 3/16 < (½ − η)(1 − γ). Also γ = 1/(16d) < 1/(4d + 1),
    so (½ + κ)(1 − γ) > ½. The union bound over N_n = O(n^{3/16}) cells costs n^{3/(16q)}.
  - Cross term (c): correct.
  - As a conditional theorem under (OBL), (OD): **PROVED**. Scope is M1.
- **Prop B.2.**
  - The MVT bound: a flip needs |⟨e′, σ⟩| ≤ 2δM(ω)²M(ω′).
  - The Hölder / Markov truncation: with T = δ^{−γ/2}, a = (1 − γ/2)/(1 − γ) and q ≥ 2/γ, it gives Cδ^{1−γ}(1 + M²).
  - (OD) via Φ(e(ω; ϑ), ϑ): correct.
  - The Gaussian formula Φ(e) = √(2/π)(Ce)₁/(eᵀCe)^{½}: correct.
  - The §6 instance: |ρ̃|^{−1} ≤ cosh²h₁/|χ₁| with χ̊ = (−1, ½) ≠ 0. All moments.
- **The influence recursion and the k₁ two-point term** (scrutiny point 4). Checked three independent ways.
  - **Gâteaux check** (`if_quad.out`). I differentiated d/dt f₁((1 − t)P + tδ_{ω′}) directly for the measure program
    at 8 random ω′ (4 per ε). It equals H − f̊₁ + J·IF_ϑ + k₁ to 5 digits at every point. Examples:
    - ε = ½: +0.51378 / +0.51378 and −0.50357 / −0.50357;
    - ε = 0: +1.83236 / +1.83236.
  - **Deterministic quadrature** (Gauss–Hermite and half-line Gauss–Legendre, no Monte Carlo):

    | | f̊₁ | Var IF | Var IF without k₁ | Cov(IF, x₁²) | same without k₁ |
    |---|---|---|---|---|---|
    | ε = ½ | 0.18605 | 0.3294 | 0.3290 | 0.1116 | −0.1387 |
    | ε = 0 | 0.30088 | 0.3336 | 0.3394 | 0.1082 | −0.2020 |

    Author: 0.18576, 0.3287, 0.1095, −0.1393 for ε = ½, and 0.30064, 0.3337, 0.1067, −0.2008 for ε = 0. They agree
    within about 0.002.
  - **Executed networks with fresh seeds** (`exec_cov_200.out`, `exec_cov_512.out`, `exec_row.out`). Seven test
    statistics: x₁², |x₁|, x₁²x₂², sign(x₁)x₂, v tanh h₁, v², |Wx₁|²/n.
    - n = 200 (40000 reps), Cov with the k₁-theory:

      | test statistic | ε = ½ | ε = 0 |
      |---|---|---|
      | x₁² | 0.1113 ± 0.0041 (theory 0.1116) | 0.1071 ± 0.0041 (theory 0.1082) |
      | \|x₁\| | 0.0525 ± 0.0017 (theory 0.0512) | 0.0577 ± 0.0017 (theory 0.0554) |

    - Dropping k₁ is rejected at 26–79 se, depending on the statistic and ε.
    - n = 400 (25000 reps): Var 0.3289 (theory 0.3294) and 0.3337 (theory 0.3336). Every row covariance is within
      0.7 se.
    - n = 100: deviations of up to 3 se, shrinking with n, consistent with O(1/n).
    - One run (n = 256, 6000 reps) sat at about +2 se on all four x-tests at once. The tests are correlated, and the
      40000-rep rerun does not reproduce it.
  - **The author's `clt_cov.py`** reproduces its theory numbers exactly (`rerun_clt_cov.out`).
- **Cor 3.4.** Uniform constants, plus convergence of IF(c_n) in L², plus a triangular-array CLT. OK.
- **Hypothesis-necessity table of Theorem A.** OK. Prop 2.3, used for "n-independent constants necessary", is refereed
  in P450 R2-B. No not-re-refereed P450 material (§8) is used as proved. Remark 1.1 is not used.
- **Literature and Lean.**
  - Marcinkiewicz–Zygmund, Hölder and Lindeberg–Lévy are standard.
  - van der Vaart–Wellner is flagged "unchecked", correctly.
  - `Convex.norm_image_sub_le_of_norm_fderiv_le` is used in the repository (e.g. `Proofs/Programs/Univ/Layered/Master.lean`).
  - `resampleGen_law` is as cited.
- **The §5.3 sketches** are labelled OPEN and not claimed. Correct.

## Corrected verdicts

1. **Lemma R⁺**: PROVED, for Outer instructions with one summed index (S1). Clarify the ordering and the direct
   identification with the TP limit (S2).
2. **Lemma Q**: PROVED (typo S8).
3. **Theorem A**: PROVED as stated for one summed index. Instances: AdamW at fixed relative ε̃ > 0 at any depth and any
   k, **provided (RS) holds**. Damped zero-limit-gradient steps can violate it, and Remark 1.1's C² rewrite is
   unavailable (S3). (iii) holds for the localised program only (S4).
4. **Cor 3.4**: PROVED.
5. **Theorem B**: PROVED as a conditional theorem under (OBL), (OD). **Its verified scope** is forward step-2 reads
   through the top hidden matrix, with tanh-type backward rows times a ϑ-free factor and anti-concentrated columns
   satisfying (P3). This is the §6 class. **Not covered**, because (OBL) provably fails: SiLU / GELU / SwiGLU, deeper
   hidden matrices, and transposed reads with Gaussian columns. The release model at k = 2 under H_ε / sign / Lion is
   **OPEN** (M1).
6. **Prop B.2**: PROVED.
7. **Cor B.3**: PROVED **after adding (P3)** (M2). The rate condition is for convenience (S6). It does not apply to §6's
   λ = v_i.
8. **Example 5.1**: PROVED (typo S9). It shows the method's obstruction, not a CLT failure.
9. **G / Conjecture G**: OPEN. The missing pieces are (FL), sup-norm / surface control and Theorem B⁺ (S10).
10. **The Adam β₂ > 0 codimension claim**: unproved; it needs a non-factorisation hypothesis (S5).
11. **Numerics**: confirmed, including the k₁ two-point term, at 26–79 se. The small-n bias explanation is withdrawn
    (S7).
