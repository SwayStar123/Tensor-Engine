# Referee report: P450 T1(a) (`T1a.md`)

Overall: the core (Def 1.1, Thm A, Thm C Tier 1, Thm 4.1 / Ex 4.2, the Gaussian bilinear criterion, Ex 6.4/6.5) is
correct. One checkable-NA criterion is wrong as stated (MUST-FIX 1). The rest are over-claims and imprecisions that do
not change the main verdicts. I reproduced all reported numbers exactly (`t1a/num.py`, `t1a/num2.py`). My own checks are
in `ref/var.py` and `ref/mc.py`.

## MUST-FIX

**M1. §5, Lemma 5.2 relu application: "NA ⇔ P_{V_B} diag(χ̊) P_{U_A} ≠ 0 for every pair of non-structural faces of
positive mass", where the only structural faces named are the all-dead ones (V_B = {0} or U_A = {0}).**
As worded, this is false in the ⇒ direction, and it fails on generic relu networks.
- Counterexample: B = 2, R = (1[H₁>0]X₁, 1[H₂>0]X₂), S = (relu(H′₁), relu(H′₂)), with independent N(0,1) entries.
- The face pair A = {1} (R alive only on u = 1), A′ = {2} (S alive only on u = 2) has mass 1/16. V_B = span e₁ and
  U_A = span e₂, so P_V diag(χ̊) P_U = 0 and the stated criterion reports an NA failure.
- In fact the executed γ = χ₁r₁·0 + χ₂·0·s₂ is exactly 0 on a neighbourhood for every n and c. The pair lies in S and is
  harmless.
- Every relu layer at B ≥ 2 has such pairs with positive mass, so the criterion as stated would declare NA failure for
  essentially every relu network at batch > 1.

Fix: on the face pair (A, A′), γ_n = Σ_{u∈A∩A′} χ_{n,u} r_u s_u exactly. The pair is structural iff A ∩ A′ (restricted
to u whose χ_u is not structurally 0) is empty. Corrected statement: NA ⇔ for every face pair of positive mass with
A ∩ A′ ≠ ∅, P_{V_B} diag(χ̊) P_{U_A} ≠ 0. The general form "non-structural := not in S" is correct, but it is not
checkable until S is characterised this way. The same correction applies to the Adam-history and Lion bullets, which
inherit the face analysis.

## SHOULD-FIX

**S1. Prop 1.4(a), "(K1) is necessary: E|Q₀(γ̊)| = ∞ whenever γ̊_t has a density positive at 0".**
This is false as stated.
- If the history is collinear (γ_l = γ_t for all l, e.g. frozen features with a constant loss factor, or t = 1 with
  g₀ = g₁), then Q₀ = (Σa_l) sign(γ_t)/√b_t is bounded, although γ̊_t has a positive density at 0.
- Fix: require that the conditional law of Σ_{l<t} a_l γ̊_l given γ̊_t ∈ (−δ, δ) is not concentrated at 0. For example,
  (γ̊_{t−1}, γ̊_t) has a joint density positive near (c, 0) with c ≠ 0.
- Also, what fails is the theorem, not only (K1). At finite n the executed average of Q_{ε̃_n} grows like log(1/ε̃_n).
  Say this.

**S2. §3.3 table, "(G1) / (MB): for convenience".**
"For convenience" asserts that the theorem holds without the hypothesis. That is not shown: (MB) is OPEN by the
author's own §3.3. Relabel it as "not known to be necessary; removal OPEN".

**S3. Verdict row 3 and §3.3 Tier-1 coverage ("covers every optimizer kernel and every ρ_k(S)"; "RMSNorm/LayerNorm" in
Tier 1).**
- The statement is true only for Tier-1 programs.
- Norm gains are vector parameters, so y = g ⊙ x̂ is a product:
  - Under Adam / sign / Lion, g = 1 − ηΣQ(·) is bounded. Inlined as a bounded order-0 kernel, it keeps growth 1, so these
    gains are Tier 1. Say so.
  - Under SGD the gain update is χ·dy·x̂, so g ⊙ x̂ has growth ≥ 2 and lands in Tier 2.
- Gates / GLU and polynomial φ are Tier 2.
- So the end-goal primitive list ("products / gates") is covered only conditionally on (MB). Qualify the verdict row.

**S4. §6 and §3.3 survival, "the two-step example (χ̊₂ = 0)".**
This misdescribes the Lean example (`TP4bLimits/Mu/EpsZeroFrontier.lean`).
- There, errorAt(z) = z²(z − m) has a double zero at the init logit 0 and a simple zero at the first trained centre m.
- So χ₀ ≈ −m·f₀² ~ n⁻¹ (with a deterministic sign) and χ₁ ~ n^{−½}·Gaussian. Both history factors vanish, and
  `relative_first_error` shows χ₀/χ₁ → 0.
- With β₂ = ½ > 0 a single vanishing factor would leave v > 0 and Q₀ continuous. Prop 1.4(a)'s E = {γ_l = 0 ∀ l ∈ supp b}
  is consistent with the example; only the description is wrong.
- Two lessons for the write-up:
  - (a) At step 0 the example fails (K2), yet the first logit converges a.s. (see S5).
  - (b) The step-2 law depends on the *relative rate* of two vanishing history scalars (n⁻¹ vs n^{−½}). T1(b)'s
    "minimal extra data" must therefore include rates and directions of vanishing history vectors, not only one joint
    √n fluctuation.

**S5. Thm 6.1 ("NA fails iff … ā_A = 0 while a_A ≢ 0 near (∞, c̊)") and the claim "every NA failure is a derived
coefficient with zero limit".**
- (a) The ⇐ direction fails for one-sided maps. Take heav(κ) with κ_n = −a(n)m, a(n) > 0, m > 0 on the cell. Then
  heav(κ_n) ≡ 0 = heav(0) near the point, so the point is in S. Restrict the theorem to two-sided maps (sign, Q₀, Lion),
  or state it as "a_A ≢ 0 and Φ∘κ not eventually locally constant".
- (b) NA failure is not the same as a random limit. A vanishing coefficient with an eventually deterministic sign
  (a(n) > 0, or step 0 of the Lean two-step example) fails (K2), yet the limit is deterministic, by 0-homogeneity.
- The engine-relevant classification is of *harmful* failures, i.e. a sign that is not eventually deterministic. Add
  this refinement.

**S6. §6, "Complete classification": "Otherwise it happens through a base vector (an outer output) whose limit function
vanishes on a positive-mass non-structural set"; "its fluctuation is in general an infinite-rank Gaussian process
(finite rank iff …)".**
- The first sentence is not proved, and it is imprecise. Without (I), the vanishing object can be a nonzero *combination*
  of base vectors, for example y − r with F(r) = r on {|r| ≤ 1}, rather than a single base vector.
- The Gaussian-process and finite-rank-iff claims are heuristics: the trained-program CLT is open (§3.1(f)). Mark them
  as such.

**S7. Ex 6.4 "training instance".**
- The justification "Z^{x(ξ)} is independent of the training columns and centred" is wrong once the input layer is
  trained by a sign-type optimizer. ΔW_in·ξ ≠ 0 and depends on the backward rows dh_u (the N2 mechanism, §3.4).
- At step 1, F ≡ 0 can be rescued by a joint flip symmetry (h(ξ), Ĝ) ↦ −(·), which needs odd φ. Later steps are
  unshown.
- More importantly, no training program is exhibited in which a discontinuous map takes "that vector alone" as its
  argument.
- The REFUTED verdict stands for NE⊗OR⊤ programs; Ex 6.4 and 6.5 are genuine program instances. Scope the verdict to
  those programs, or construct a training instance. A candidate: a zero-init hidden matrix and a training input
  orthogonal to the others, read through relu′ at the next step. State the hypotheses, including odd φ.

**S8. Ex 6.4 / 6.5: "no limit in probability" is supported only by numerics.**
The proof is short and should be given:
- The class {s ↦ sign(r + s₁)s₂ : r ∈ ℝ} is VC, so √n·y(·) ⇒ G in ℓ^∞.
- Conditional on (s₁, s₂), the α-average is an iid average over r_α.
- The functional ∫sign(G(r))r φ(r)dr is continuous at paths with Leb{G = 0} = 0.
- The limit variance is ∫∫ r r′ (2/π) arcsin(1 − 2|Φ(r) − Φ(r′)|) φ(r)φ(r′).

I evaluated this: limit sd 0.5237 for Ex 6.4 and 0.3853 for Ex 6.5. Monte Carlo (my runs, `ref/mc.py`):

| n | seeds | Ex 6.4 sd | Ex 6.5 sd |
|---|---|---|---|
| 1000 | 200 | 0.51 | 0.39 |
| 4000 | 100 | 0.50 | 0.40 |
| 16000 | 30 | 0.46 | 0.43 |

These match the predicted limit sds, so the random limits are real, not slow convergence. Lemma 3.9 gives mean 0.

**S9. §3.3 table, "null D under the product law: necessary — Ex 6.5".**
The failing map in Ex 6.5 is sign(y′), of order 0, so the example shows only that D must be null. It does not show that
the *product* law is the right one. Use an order-≥1 kernel whose D is null under a non-product coupling but not under
μ^{⊗2}, or drop the word "product".

**S10. §5, Lion bullet ("Apply the Lemma to the stacked rows … fails exactly when λ cancels") and Adam history at
t ≥ 1.**
- Lemma 5.2 needs row laws that are finite mixtures of absolutely continuous laws on linear subspaces.
- After step 0 the rows contain outer outputs F(·), whose laws are not shown to have this form.
- Downgrade "exactly when" to a sufficient condition at step 0 (and later steps through Lemma 5.3, where its hypotheses
  hold).

**S11. §5, Lemma 5.2, Gaussian case and scope.**
- It is correct for centred Gaussians and independent copies.
- With smooth nonlinear φ on a rank-deficient batch (e.g. h₂ = 2h₁), s = φ(h) lives on a curve, not a subspace, so
  Lemma 5.2 does not apply; Lemma 5.3 is needed. State this scope.
- The "Gaussian case" examples are narrow. Hidden forward columns φ(h) are non-Gaussian unless φ is linear.

**S12. Lemma 5.3, "finitely many open intervals covering ℝ up to finitely many points".**
Cell boundaries are zero sets of analytic functions, which can be countably infinite. Use "a locally finite (countable)
family of intervals". The proof is unchanged.

**S13. §7 (Lean): "Tier 1 then follows: netsorPW_master_frozen's hypotheses come from L4 and L5, and the frozen LLN from
L6".**
This understates the work.
- `netsorPW_master_frozen` (NonSmooth/FrozenPW.lean) is stated for NETSOR⊤⁺ programs whose nonlinearities are
  `pwFun` piecewise expressions. It has no Outer instruction, and its frozen LLN is `lln_frozen_expr`, not the Borel
  theorem.
- `netsor_measurable_master_rate` (Measurable/Master.lean) is a G-var program theorem. Its hypotheses are only
  `Measurable` + `PolyBounded`, which I confirmed. It must be bridged.
- Closing Tier 1 needs a new frozen master theorem over a program type with Outer instructions and general Borel
  kernels, generalising `frozen_close`. List that as its own lemma.

**S14. Prop 1.4(a), ε̃_n := nε_n.**
This assumes the n⁻¹ entry scale of hidden-matrix gradients. Vector parameters, input/output layers and scalar
parameters have other scales. Define ε̃ per tensor as ε_n divided by that tensor's gradient-entry scale.

**S15. Cor A′, "(equivalently, averages of all PL tests of degree < q converge)".**
W_q convergence also needs the q-th moment, so this should read "degree ≤ q". For Tier 1, use the W₂ metric in (T3),
not "W_q for all q".

## OK (checked)

- **Def 1.1 / Remark 1.2 / Lemma 1.3.** Continuous convergence in 𝒩 × ℝ^… is the right notion. The structural set S
  correctly encodes NA's "same structural zeros, read identically" (Q_ε(0) = 0 = Q₀(0), sign(0) = 0).
- **Prop 1.4(a), Adam.**
  - Q_{ε′}(γ′) → Q₀(γ) off E = {v = 0} for any ε̃_n → 0.
  - The Cauchy–Schwarz bound (Σ_{supp a} a_l²/b_l)^{½} holds.
  - supp a ⊆ supp b fails exactly when β₂ = 0 < β₁ (b_l > 0 for all l if β₂ > 0; supp a = {t} if β₁ = 0).
  - Bias correction only rescales a and b.
  - The CLT-scale clause of H_ε is irrelevant under NA (only γ̊ ∉ E enters (K2); damped entries have vanishing
    fraction).
- **Prop 1.4(b)–(d).** Sign is (a) with t = 0. Lion's λ (λ_t = 1 − β₁, λ_l = β₁(1 − β₂)β₂^{t−1−l}) matches m₀ = 0.
  relu′ composites with dead cells are in S.
- **Prop 1.4(e), Muon.** ΔW v = −ηAQ′(Bᵀv/n) is an order-0 linear kernel with Moment coefficients. The only
  discontinuity is 1/τ. τ̊ > 0 is necessary by the Lean degenerate example.
- **Thm A (a.e. outer LLN).**
  - It is correct, and it is applied to the right objects. A V-statistic is exactly ∫ψ dμ_n^{⊗r}, with diagonal terms
    included, so only the convergence of the row empirical measure is used, never independence of rows.
  - c_n enters pathwise along the a.s. sub-subsequence.
  - UI holds via the W_q moments (growth p ≤ q) and (T2) for products.
  - (ii)–(iv) are standard extended-CMT/Skorokhod/Vitali steps.
  - Numerics: the B = 2 limit ½ is correct (E[R₁·√(2/π)R₁/|R|] = ½); reproduced 0.5086 / 0.5027 / 0.4985.
- **Thm C Tier 1.**
  - Frozen ideal program: n-independent Borel, polynomially bounded nonlinearities, no feedback, so the given §3.1(a)
    applies. Its limit recursion coincides with (μ_a, θ̊).
  - Lemma B is correct: W₂(π_n, (id, id)_#μ̃_n) ≤ e_n^{½}, and W₂((id, id)_#μ̃_n, Δ_μ) = √2 W₂(μ̃_n, μ).
  - MatMul transfers by operator norm, which is valid despite the dependence on W.
  - Nonlin, Outer and Moment steps by Thm A(iv), with exponents 2, 2 and 1 respectively.
  - ND and rank stability are genuinely not used. The executed-test restriction to μ-a.e.-continuous φ is the correct
    one.
  - Tier 2 is correctly conditional on (MB). (MB) is genuinely nontrivial: ‖We‖_q is not controlled by ‖e‖₂.
- **Cor C.1.** ρ_k(S), including Adam's rms(A) as an Outer-then-Moment V-statistic, converges under NA when the
  denominator's limit is > 0.
- **Thm 4.1 and Ex 4.2.**
  - Fubini condition: μ(N) = 0 ⇔ μ^{⊗(1+r)}(D) = 0.
  - D in Ex 4.2 is closed (limits of segments with k_j → ∞ fall on ℝ × {0}) and null.
  - F = 1 at no point but F(q_k) = μ[0, 2^{−k}] > 0, F = 0 off ℚ, so disc F = ℚ: dense and null.
  - The closed-set form is correctly refuted; the Borel form is correctly proved. Composition with later kernels holds.
- **Lemma 5.1, Lemma 5.2 and the Gaussian bilinear criterion.**
  - P(Σ_u χ̊_u R_u S_u = 0) ∈ {0, 1}, and it is 0 iff Σ_R^{½} diag(χ̊) Σ_S^{½} ≠ 0, for independent centred Gaussian
    copies, singular covariances included (range Σ^{½} = range Σ).
  - Product-law independence of R and S holds even when they are correlated within a row.
  - Tied inputs give χ̊₁ + χ̊₂ ≠ 0.
- **Prop 6.3.** Dead-relu atoms lie in S. Limits 1/π and ½√(2/π) reproduced.
- **Ex 6.4 / 6.5.** These are genuine NE⊗OR⊤ programs with genuinely random limits (S8 numbers). The refutation of
  "every NA failure is a zero-limit scalar" stands within NE⊗OR⊤. Thm 6.1 is correct under (I) for two-sided maps (S5).
- **§3.4 survival.**
  - Ex 2.4, the two-step example (after S4's correction) and the degenerate ε = 0 / Muon τ̊ = 0 examples all violate
    (K2).
  - Adam Ex 6.2 is a zero numerator at v > 0, inside 𝒦, with limit 0.
  - Lion Ex 6.2 violates (K2) by a class (ii) cancellation.
  - No conflict with any given.
- **Cited Lean identifiers.** All exist (`Fform_pl`, `outerLim_pl`, `jointPL_idealPhi`, `adam_lipT`, `OuterLipT`,
  `adS_plip`, `momBdd_xO`, `unif_lln`, `stabAlong_heav_expr`, `netsorPW_master_frozen`, `netsor_measurable_master_rate`,
  `stdPi_null_of_sections`, `stdPi_zero_null_of_affine`).

## Corrected verdicts

| # | Author's verdict | Referee's verdict |
|---|---|---|
| 1 | Kernel class | PROVED (fix the S1 example) |
| 2 | a.e. outer LLN | PROVED |
| 3 | Master Theorem | PROVED for Tier 1 (growth 1 vectors / 2 moments; Adam-family gains included, SGD-trained gains / gates / polynomial φ excluded); OPEN beyond, pending (MB) |
| 4 | Closure | PROVED (Borel form) / REFUTED (closed form) |
| 5 | Checkable NA | PROVED after the M1 correction of structural face pairs; Lion / later-step bullets downgraded to sufficient conditions |
| 6 | NA classification | REFUTED for NE⊗OR⊤ programs, with no training-program instance yet. Thm 6.1 PROVED under (I) for two-sided maps. The "complete classification" and fluctuation-rank claims are heuristic |
| 7 | Lean | Add the frozen master theorem with Outer instructions as its own lemma |
