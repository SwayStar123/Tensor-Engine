# Referee report: P452 T5 (ε against the init gradient or the trained gradient)

Answer: `results/pro_answers/P452/T5.md`. My scripts: `results/pro_answers/P452/scripts/ref_t5/`, all independent of
the author's code (my own training loop and Adam weights). Outputs are in `*.out`, seeds are fixed.
- `ref_constants.py`: exact constants (mpmath / sympy).
- `ref_models.py`: Models T and F, checked per seed against the limit formulas.
- `ref_e3_ce4.py`: E3, CE-4a, a full run of CE-4b, and Thm 6 on 2·10⁵ histories.
- `ref_exz.py`: Ex Z.

I also reran the author's `*.out` numbers against the text. Every number quoted in T5.md matches its output file.

## MUST-FIX

**M1. §4 "Downstream '3, D'" and verdict 1c: the "strongest true replacement" is wrong in regimes (a)–(b).**
- *Location.* The text says "'3, D' therefore holds exactly when … ε ≲ s (regimes (a)–(d); …)". The verdict says
  "'3, D' holds exactly under (T-live), ε ≲ s and a training-scale competitor".
- *Why it is wrong.* The answer's own Thm 2 contradicts it:
  - In (a) and (b), 2 ∈ K_S in law (ρ₂ → ±0.25, resp. the continuous law of X).
  - In (a) and (b), k = 3 is **L**, not D (ᾱ₂ = t(sign ξ + κ₂), resp. t(X + κ₂)).
  - In (a) under sign, k = 3 even fails with probability ½.
  So "3, D" is false in (a)–(b), both as "first aligned step 3" and as "deterministic".
- *Fix.* "3, D" holds exactly for σ ≪ ε ≲ s (regimes (c)–(d)), with a type-T window, a training-scale unaligned
  competitor, and a nonzero step-2 limit (κ₂ sign γ₁ in (c), a₂γ₁/(√b₂|γ₁| + ē) in (d)). Regimes (a)–(b) read "2, L;
  3 per regime law". Regime (e) and type F fail. The proposal concerns sources damped at step 1, i.e. regimes (c)–(e),
  so the replacement should be stated on (c)–(e) only.

**M2. Prop 5 item 2: "The sign law is the Gaussian orthant law; it is ½ only for d = 1" is false.**
- *Odd d.* For every odd d, the centred Gaussian vector (ζ^{(j)}) has the same law as −ζ, and Π_j(−ζ^{(j)}) = −Πζ^{(j)}.
  So P(Πζ > 0) = ½ exactly, for any covariance. Computed: d = 3 with correlations (.6, .5, .7) gives 0.49965 on 4·10⁶
  draws.
- *Even d.* For even d the law is ½ whenever, for example, one factor is independent of the others. For d = 2 it is
  ½ + arcsin ρ/π, which is ½ iff ρ = 0. Computed: d = 2 with independent factors gives 0.50018.
- *Fix.* Replace the sentence with: "P(Πζ > 0) = ½ for odd d; for even d it is the orthant law (d = 2:
  ½ + arcsin ρ/π), ≠ ½ in general." The rest of item 2 and Ex Z are correct (see OK-4).

**M3. A conflict with a §3.5 given is not flagged.**
- *The given.* T1c Prop 3.1(ii), as given in §3.5, says: "Under SGD the same α has Δα₁ → 0 and 3 ∈ K_S." In P450 the
  clause covers "every sum whose trained factor contains Δα·u".
- *What the answer itself proves against it.*
  - (i) SGD is regime (d) (§4, last bullet). In Model F (frozen readout, H_sym), regime (d) gives K_S ∩ [2, K] = ∅
    (Thm 2′(d)). So under SGD, 3 ∉ K_S for an α that meets the clause's hypotheses: gradient χ(1/n)⟨R, u⟩, u R-free,
    H_sym. Directly: Δα_m = −tη̂χ_{m−1}n^{−½}ξ at every step, so S_k is at CLT size.
  - (ii) With no competitor, the answer says "2 ∈ K_S in every regime, including SGD", which is not "3".
- *Status.* These are correct (P450's own Program-G "why the bias" remark already noted (ii)). But they refute the
  given's SGD clause as a general statement, and the engine's "SGD row" rests on that clause.
- *Fix.* Say explicitly that the §3.5 SGD clause is corrected. Under SGD, "3, D" holds exactly for type T with a
  training-scale competitor and a nonzero step-2 limit. Type F gives K_S ∩ [2, K] = ∅ at CLT size. With no competitor,
  2 ∈ K_S. The super-CLT claim itself conflicts with no given; see S5.

## SHOULD-FIX

**S1. Verdict 1c(iii) has an extra factor.** "S₂ ≍ √n·(s/ε)·(CLT size)" should read S₂ ≍ (s/ε)·(CLT size) =
√n·(s/ε)·rms·rms. This matches the table (S₂ ≍ √n/e_n) and Lemma 3(i) (|S| ≍ n d_n, d_n = n^{−½}/e_n).

**S2. Verdict 1c(i) overstates.** It says "K_S = ∅ in regimes (c)–(e)", but Thm 2′ proves only K_S ∩ [2, K] = ∅,
with K the descent horizon (K − 1)t√(2/π) < 1. Beyond K, χ changes sign. Then c can return to 0 (c₂ = 0 when
χ̄₁ > 0), which leaves Δy = αu with no competitor, so k ∈ K_S. Write "K_S ∩ [2, K] = ∅".

**S3. The §8 table and Cor 1.2 overgeneralise type T at m ≥ 2 in regimes (a)–(b).**
- "λ, D, κ_m" assumes that sign γ_{m−1} does not depend on the regime variable.
- Program G (§3.3) is type T with s₂ = sign χ̄₁(t, s₁). There the step-2 update is two-point, and in (b) it depends on
  X. T1b Prop 5.2 itself says the update is "random only through θ₁(ξ)".
- Model T is the special case where it is deterministic.
- The k ≥ 4 columns go beyond what is proved: Thm 2 covers k ≤ 3, and Thm 2′ covers k ≤ K.
- *Fix.* Mark these cells "a function of the regime variable (D in Model T)", and mark k ≥ 4 as conditional.

**S4. Regime (b) and Program-G atoms: the attribution and Lion.**
- Prop 4.2's example (χ̄₀ = −1, χ̄₁ = c > 0) is a **type-F** history. Program G is **type T**: R is trained, g₁ is live,
  and s₂ = sign χ̄₁(t, s₁). So "the mechanism of Program G's interval (0.766, 0.940)" is an analogy, not the same model.
- The claim "(b) removes Program-G atoms" needs a one-line argument for Program G itself. For sign, Δα₂/t →
  −(X + s₂(X)) with |X| < 1, so it is never 0. For Adam, it is zero only at X = ±κ₂ (a null set), provided χ̄₁(t, X),
  affine in X, vanishes at isolated X only.
- **Lion has no ε**, so it stays in regime (a). Program G's Lion atoms (½, and w.p. 1 on (0.766, 0.940)) are **not**
  removed.
- *Fix.* Restrict the verdict-2 "removes" claim (and Thm 4's last bullet) to sign and Adam.

**S5. Explain why the super-CLT does not contradict §3.4 Theorem 1.**
- Theorem 1 (the trained CLT, PROVED) gives S/n = TP limit + O_P(n^{−½}) for programs in 𝒫 with C¹ maps and
  **n-independent constants**.
- The scalar gate under Adam is in 𝒫. Regime (c) escapes Theorem 1 only because e_n = ε_n/s_n → 0. Q_{e_n} is not
  uniformly C¹: its slope at 0 is 1/e_n. That slope is exactly the factor s/ε by which S₂ exceeds the CLT size.
- Regime (d) (ē fixed) is inside Theorem 1 and gives CLT, which is consistent.
- Also say that T1c Prop 3.1(ii), Theorem E item 4 and the L1 "in law" cells presuppose regime (a).
- I found no other conflict: §2.2's damped regime, C6 (S/n → 0), the P448 bound and the LLN all agree.

**S6. State Rule R and the §4 trichotomy as what they are.**
- Rule R's "ord S = max_j(…)" is an **upper bound**. It needs T4 tightness for every unaligned contribution.
- It is an equality only when the leading contribution is unique, or when tied leading coefficients have a limit with no
  atom at 0.
- The §4 "iff" (d_k = 0 / −½ < d_k < 0 / d_k ≤ −½) is stated in exponents. It drops slowly varying factors: for
  d_n = n^{−½}log n, √n d_n → ∞, so the sum is super-CLT, yet d = −½. State it with Lemma 3's conditions on d_n, not
  with exponents.

**S7. Prop 5 items 3–4 are labelled "PROVED where stated", but parts are unproved.**
- Item 3 proves only a = Z³. The general claim ("density ∼ C|a|^{−κ} ⇒ scale n^{−(1−κ)/2}") needs P(a > 0) = P(a < 0)
  (zero limit) and two-sided regular variation of the CDF at 0. Either add the two-line proof under those hypotheses
  or mark it unproved.
- Item 4 says "second generation: the scale is n^{−½}". That is known only in R2-B's counterexample. In general it is
  OPEN, consistent with the item-3 verdict.

**S8. CE-4b is underspecified.**
- The loss and target are not given, so the sign of χ₀ (used in "χ₁(B′_n + t·mean sign …)") is not fixed. State
  ½(f − 1)².
- The author's script checks only the n^{−1/6} size of mean sign(Z³ + B_n), not p's step. I ran the whole program
  (target 1, w by sign, p by sign with ε_p = n^{−1/3}, 12 seeds):

  | n | median \|Δp₁\|/t (damped) | median \|Δp₂\|/t (undamped) |
  |---|---|---|
  | 10⁴ | 0.128 | 0.342 |
  | 10⁵ | 0.079 | 0.444 |
  | 10⁶ | 0.081 | 0.512 |

  \|Δp₂\|/t rises towards 1, at the predicted slow rate ε_p/|g| ∝ n^{−1/6}. This is consistent with CE-4b.

**S9. The decoupled weight-decay remark (§8) is unproved and wrong for sources with nonzero init.**
- AdamW decays W, not the displacement: W_k − W₀ = (1 − c)(W_{k−1} − W₀) − cW₀ − tη̂Q.
- For W_Q, W_K (the target's own example), −cW₀ is a deterministic contribution at training scale. It is generally
  aligned differently, so "orders and laws are unchanged" does not follow.
- *Fix.* Restrict the remark to zero-init sources (scalar gates), or analyse the extra term.

**S10. Lean citations.**
- `TensorEngine.adam_direction_bound_identity` exists, but it is the generated `Prop` (a `def`,
  `formal/TensorEngine/Generated/UpdateActions.lean`). The theorem is `TensorEngine.adam_direction_bound_identity_holds`
  (`Proofs/UpdateActions.lean`). Part (b) requires 0 < b2 and 1 ≤ t, so it does not cover β₁ = β₂ = 0, where C = 1 is
  trivial.
- `TensorEngine.Rules.Actions.adamCS` and `adamDir` exist.
- `Polynomial.eq_zero_of_infinite_isRoot` is **verified**: Mathlib v4.34.1 (the manifest's inputRev),
  `Mathlib/Algebra/Polynomial/Roots.lean` l.157, `(p : R[X]) (h : Set.Infinite {x | IsRoot p x}) : p = 0` under
  `[CommRing R] [IsDomain R]`. formal/.lake is absent here, so I checked the GitHub source at that tag. Drop "unchecked".
- Prop 4.2 also needs the grouped-coefficient extraction. Multiply by Π(rR + ε̃) and evaluate at r = −ε̃/R. That is
  elementary.

**S11. Prop 3 (row cells): three technical points.**
- (i) In (c)–(e), "(√n e_n)⁻¹P[…](1 + o_P(1))" fails when the leading moment P[ψ1_{R₀}Σa∇G·ζ] = 0 (e.g. ψ odd).
  Write "+ o_P((√n e_n)⁻¹)".
- (ii) R₀ = {G(·; ϑ̊) = 0} includes exact structural zeros (in the natural instance, the rows dead for both samples).
  There ∇G ≡ 0, so the NA of Prop 6.3 fails on a set of probability ¼. Define R₀ without the finite-n structural zeros,
  as the ¼ in the instance implicitly does. This is inherited from R2-B Prop 6.3.
- (iii) R2-B Thm 2 indexes n-dependent rows by T = {0} ∪ {1/m}. Here the family is indexed by τ_n = (√n e_n)⁻¹. Say
  that T is replaced by {τ_n} ∪ {0}; the proof is unchanged.

**S12. Thm 6 for β₁ = β₂ = 0.** C_m = (Σ a_l²/b_l)^{½} contains 0/0 terms. Sum over {l : a_l > 0}.

## OK (checked)

**OK-1. Thm 1, Cor 1.1, Cor 1.2.**
- Positive homogeneity and joint continuity of (x, e) ↦ Q_e(x) on ℝ^m × (0, ∞) ∪ {Σbx² > 0} × [0, ∞) are correct. So
  is the δ = M/ε rescaling in (iii). (In fact Q = (Σah/ε)(1 + o_P(1)) holds unconditionally in (iii).)
- (NZ) is necessary (Ex Z). The atom criterion is correct.
- Cor 1.1: a₁ = b₁ = 1; the density of X is right; the KS check is right.
- Cor 1.2 constants (mpmath): κ₂ = 0.744137 and κ₃ = 0.858463, both by the closed form and by the direct weight sums.
  The forgetting-with-bias-correction formula is correct.
- Not re-refereed P450 material is avoided: Cor 4.3 skips T1b Thm 3.4's small-ball step, and Prop 5.2 case (b) is not
  used.

**OK-2. Ex E3 (exact limits re-derived).**
- At t = 0.7: χ̄₁ = 0.258519, γ₁ = 0.0904817, χ̄₂ = 2t(φ(0) − φ(t)) − 1 = −0.878636 (E[R1(−t<R<0)] checked by
  quadrature). The step-3 Adam limit at m = 3 is −a₂/√b₂ = −0.575220.
- My run with e_n = n^{−3/8}, which converges faster:

  | n | Adam Δα₃/t (limit −0.5752) | √n g₂/ξ (limit −0.8786) | sign √n e_nΔα₃/(tξ) (limit 0.8786) |
  |---|---|---|---|
  | 10⁵ | −0.462 | −0.8796 | 0.812 |
  | 10⁶ | −0.519 | −0.8787 | 0.848 |
  | 4·10⁶ | −0.540 | −0.8787 | 0.856 |

  The R₂ = R₀ identity and the event argument (|α₁| < 1 − t) are correct.

**OK-3. Lemma 3, Thm 2 (Model T), Thm 2′ (Model F).** Algebra checked line by line: E c₂ = t(2Φ(t) − 1), E c₂² =
t²(2 + 4Φ(−t)) (quadrature agrees to 30 digits), Cov(ξ, η) = √(2/π)v_u, and the descent bound (exact threshold
t* = 0.4896 > 0.44). Per-seed checks:
- *(a)* Limits 0.2262 / −0.0395 (Adam) and 0.25 / 0 (sign) recomputed. 200 seeds at n = 2·10⁵: sign with ξ < 0 gives
  ρ₃ ∈ [−0.005, 0.040] (an atom; the larger values are small-|ξ| seeds), and ξ > 0 gives values up to 0.255.
- *(b)* 100 seeds at n = 10⁶: |ρ₃ − ρ̄₃(t(X(ξ_n) + κ₂))| ≤ 0.0052 (sign) and ≤ 0.0068 (Adam). min|ρ₃| = 0.052 (sign), so
  there is no atom.
- *(c)* √n e_nρ₂ − ξ√v_u has mean −0.0065, −0.0035, +0.0070 and sd 0.091, 0.052, 0.026 (→ 0).
- *(d)* ρ₃ = 0.0188 ± 0.0008 (limit 0.01857) for sign, and 0.0103 (limit 0.0102) for Adam.
- *(e)* Median |ρ₃| = 0.0006 at 10⁶. S₃e_n/n is consistent with t a₂|γ₁⁰|v_u within 0.5 se.
- *Model F (c), 150 seeds.* Regressing √n e_nρ_k on (ξ, e_nη) gives an η-coefficient of 3.46–3.48 against 1/√v_u =
  3.464. The ξ-coefficients at 10⁶ against B_k√v_u/(k − 1):

  | optimizer | k = 2 | k = 3 | k = 4 |
  |---|---|---|---|
  | sign | 0.2812 (0.2887) | 0.2482 (0.2541) | 0.2149 (0.2196) |
  | Adam | 0.2812 (0.2887) | 0.2638 (0.2705) | 0.2460 (0.2519) |

  The gap halves from 10⁵ to 10⁶, as an O(e_n) correction should. The author's per-seed medians sit above the
  prediction because of the ξ-correlated η term. The regression separates the two terms and confirms the theorem.

**OK-4. Ex Z (exact limit derived independently).**
- g = n⁻¹ξ_xξ_u with Corr = E[R²xu] = ρ. P(g > 0) → 2P(X > 0, Y > 0) = ½ + arcsin ρ/π = 0.704833 (quadrature agrees to
  30 digits). E[ng] = ρ at every n, and sd → √(1 + ρ²) = 1.16619.
- The refutation of 1a also works in the other direction. With ε_n = n^{−3/4} (√nε → 0, so the proposal predicts an
  undamped in-law step, but nε → ∞): median |Q| is 0.051, 0.030, 0.018 at n = 2·10³, 2·10⁴, 2·10⁵ (damped), and
  P(Q > 0) is 0.717, 0.720, 0.712 (the orthant law, not ½).
- No conflict with R2-B Cor 5.2, since Ex Z has v = 0.

**OK-5. Thm 4, Prop 4.2, Cor 4.3.**
- Thm 4 is a correct conditional, using T1b Thm 2.2 with a continuous kernel.
- Prop 4.2: the partial-fraction argument is correct. Sympy gives D₃ = −ε̃tz(c − 1)/((z + ε̃)(cz + ε̃)), matching the
  text.
- Cor 4.3: the continuous kernel Q_{1/δ}(w)/δ on [0, δ₀] and the envelope tails are correct, and the descent identity
  gives Φ ≠ 0 a.s. It uses only the refereed steps of Thm 3.4.

**OK-6. Thm 6 (item 4), including C_m.**
- Σa_l = 1, so |Σa_lh_l| ≤ max|h_l|, and the denominator is ≥ ε. Cauchy–Schwarz gives C_m; Minkowski gives the tensor
  version.
- C_m² = (1−β₁)²(1−β₂^m)/((1−β₁^m)²(1−β₂))·Σ_{j<m}(β₁²/β₂)^j agrees with Σa²/b and is attained by h = a/b at ε = 0.
  Checked for (0.9, 0.999), (0.9, 0.5), (0, 0.99), (0.5, 0.2) and m = 1, 2, 3, 7. It matches Lean's
  `adam_clock_bound_identity` closed form.
- Over 2·10⁵ random and adversarial histories (ε ∈ [10⁻⁸, 10²], β₂ = 0 or random), max |Q|/min(C_m, max|h|/ε) =
  1.000000. The bound is sharp and never violated.
- "Conditionally PROVED / REFUTED when CLT-fed" is the right verdict.
- CE-4a re-derived (−t²χ̄₁v_u = 0.068457). My run implements the q-term in f and the gradients through q, 60 seeds:
  the medians are 0.0634, 0.0650, 0.0649, and the fraction of seeds within 25% of the limit is 0.90, 0.93, 1.00
  (convergence in probability; outliers are small-|ξ| seeds). CE-4c (E3) is correct.

**OK-7. Numerics.** Every quoted number matches the author's `.out` files.

## Corrected verdicts

| Item | Verdict |
|---|---|
| 1a | PROVED for first-generation sources with v > 0. REFUTED for v = 0 (Ex Z, which fails in both directions). Stands. |
| 1b | PROVED for sign with ε (given the exact scale of g_{k−1}). REFUTED for Adam with β₂ > 0 (E3, and root damping for β₁ = 0). Stands. |
| 1c | REFUTED. Stands, with the replacement corrected (M1). "3, D" holds exactly in (c)–(d) for type T with a training-scale competitor and a nonzero step-2 limit. (a)–(b) read "2, L; 3 per regime law". (e) fails. Type F gives K_S ∩ [2, K] = ∅ (S2), super-CLT in (c). The §3.5 SGD clause is corrected accordingly (M3). |
| 1d | PROVED for vector parameters, row-wise class, after the S11 repairs. Matrices OPEN. |
| 2 | PROVED (no atom, continuous law X, sign ½/½). Atom removal holds for sign and Adam only, not Lion (S4). Type-F atoms survive only under exact partial-fraction cancellation (PROVED). |
| 3 | PROVED for products (with M2's corrected sign law) and for Z³ kinks. The general κ-kink and the second-generation scale are unproved (S7). Non-product zero variance is OPEN. |
| 4 | PROVED conditionally (Thm 6, deterministic, C_m exact). REFUTED when fed CLT sizes (CE-4a, CE-4b, CE-4c). Stands. |
