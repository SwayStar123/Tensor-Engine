# Referee report: T1(b), limits in law when NA fails (`T1b.md`)

Scope: §1–§6 of T1b.md, checked against P450 §2–§3, the §3.4 counterexamples and T1a.md (the (BB) black box). I recomputed the numbers and give my own results where they differ. Scripts are in `scripts/ref/`.

## MUST-FIX

**M1. Item 2 verdict and Prop 2.4(b): the verdict is stronger than the proof.**
- The table says the problem's statement "is not proved, and the suggested route fails", and that stable convergence is "neither necessary nor sufficient for LLN-scale later scalars (PROVED)".
- The only evidence for "not sufficient" is the abstract family Θ_n(u) = 1[|u − ξ_n| < 1/n]. This is not a program. The text itself says (Prop 2.4(b), last sentence) that whether a program in T1(a)'s class can realise it is OPEN.
- So the counterexample is valid only for a narrower claim: pointwise-in-u convergence (BB), plus a stable ξ_n, is not enough to determine the limit. That rules out a *proof scheme*. It does not refute the target statement for programs.
- "Not necessary" is fine: Thm 2.1 and Thm 2.3 are proved without stability.
- **Corrected verdict:**
  - Item 2 as phrased (stable joint √n-limit plus no atom on the discontinuity set implies F(ξ) for programs): **OPEN**.
  - Obstruction: pointwise (BB) gives no uniformity in u. Prop 2.4(b) shows that stability cannot replace that uniformity.
  - The replacements are PROVED: Thm 2.1 (finite regimes), Thm 2.2 (Gaussian split) and Thm 2.3 (under AEC).
- Fix the table row and the Prop 2.4 heading: "not sufficient" becomes "not sufficient as a proof device (abstract example); in-class: OPEN".

## SHOULD-FIX

**S1. Thm 2.2, the hypothesis-status bookkeeping is wrong in two places.**
- **(a) The diagonal example does not show that (S3) is necessary.** With y₂ = y₁, a_n − a′_n = 0 exactly at every n. The read sign(a_n − a′_n) = sign(0) = 0 is then a structural zero, read identically. After deduplicating Y as (S2) prescribes, the blown-up read is the constant 0 and F(u(z)) matches the executed program. So in this example the conclusion *holds*.
  - Valid replacement: y₂ = y₁ + n^{-1/4}w with w R-free and live.
  - Then a_n − a′_n = −n^{-1/4}(1/n)⟨R, w⟩ ≠ 0 a.s., and sign(a_n − a′_n) = ±1, each with probability ½.
  - Meanwhile ξ − ξ′ = 0 a.s., so F(u(z)) reads sign(0) = 0 and the conclusion fails.
- **(b) "Nonsingularity of K is for convenience" is not justified** by the given argument for asymptotically dependent y's ("residual rms → 0 gives a fluctuation converging in L² to the linear combination").
  - The proof's scalar c_n = −(YᵀY/n)^{-1}(YᵀR″/n) + … is a Scalar instruction that is discontinuous at a singular limit K. So (BB) (T1(a), (K2) for scalar maps) does not cover it.
  - The example in (a) is exactly a singular-K case in which the conclusion fails.
  - Correct statement: dropping *exactly* dependent y's is for convenience. Asymptotic singularity (lim YᵀY/n singular but YᵀY/n nonsingular) is outside the theorem. Mark nonsingular K as *necessary* for this proof, with example (a).
- The theorem as stated, with K nonsingular, is correct (see O3).

**S2. The remark on Rényi stability (after Thm 2.2) is wrong as stated.**
- The answer says Rényi stability with respect to the full data σ-field would require E[h(ξ_n)h(ξ_n)] → E h(ξ)².
- But stable convergence tests against *fixed* bounded 𝒢-measurable Y, not against the n-dependent Y = h(ξ_n). Rényi's theorem gives mixing convergence of CLT sums with respect to σ(all data), even though each S_n is measurable.
- Embed the init as an infinite array, for example W_n = W_∞[:n, :n]/√n and R_n = R_∞[:n]. Then the ξ_n of Prop 3.1 is mixing-stable with respect to that whole σ-field (by the split itself, since any fixed event depends asymptotically on a negligible part of R).
- The correct point: stability with respect to a fixed σ-field says nothing about the *n-dependent* later scalars. The split's exact conditional Gaussian structure is what is used.
- Replace both bullets "Two things cannot work" with this.

**S3. (BB) is stated more strongly than T1(a) proves.**
- T1b's (BB) says "every PL test and moment converges" for any program in T1(a)'s class under NA.
- T1(a)'s Thm C proves this in Tier 1 only: vector kernels of linear growth and moment kernels of quadratic growth (G1). Polynomial growth needs (MB), which is OPEN (T1a §3.3; gates/GLU and polynomial φ of degree ≥ 2).
- Every PROVED verdict in T1b (Thms 2.1, 2.2, 2.3, 3.4, 4.2, 5.1, 5.3) inherits this restriction. State it once in the (BB) paragraph.

**S4. Thm 3.4 step 2 (executed ε) has a gap in the scaling.**
- The relative ε of entry (i, j) is ε_n/(c_n|a_i||⟨v_i, x_j⟩|), with a_i = ξ̃_nκ_i. Uniformity over (v, δ) ∈ S×[0, 1] therefore controls only the rows with |a_i| ≥ τ.
- The rows with |a_i| < τ need a separate bound: (1/n)Σ_i|κ_i|1[|ξ̃_nκ_i| < τ] → small, uniformly.
- This holds: take B = ξ̃/‖ξ̃‖ on the unit sphere. Some row b of B has |b| ≥ P^{-½}, so P(|Bκ| < τ′) ≤ P(|⟨b, κ⟩| < τ′) ≤ Cτ′, uniformly in B, given Γ_K ≻ 0. Then apply Lemma UP to the l.s.c./u.s.c. envelope of 1[|Bκ| < τ′]|κ|, and use ‖ξ̃_n‖ bounded below in probability, from P(ξ = 0) = 0.
- Add these lines. Must-fix 7 is then closed (see O5).

**S5. The AEC "PROVED for first-order continuations" claim is too loose.**
- The definition ("finite nesting of averages … of kernels jointly continuous in (rows, u)") is not precise enough for a PROVED verdict.
- The proof (the pattern of Thm 3.4 steps 3–4) works when inner averages enter the outer kernel Lipschitz-ly. In step 3 they enter linearly: κ·H_n.
- If an outer kernel is discontinuous in an inner average, e.g. sign(H_n(Bκ_i)_t), then sup|H_n − H| → 0 does not control the rows near the discontinuity. That needs the "small fraction near D uniformly" argument, which §2.3 lists as the OPEN part (i).
- Restrict the PROVED class to: u-dependent averages of kernels of (pre-read rows, u), composed with outer kernels Lipschitz in the inner averages.

**S6. Prop 4.4: the follow-on claim overreaches.**
- The dichotomy itself is correct (an analytic g ≢ 0 on a connected open set has a closed null zero set).
- But two statements go further than it does:
  - "(a structural degeneracy)" for g ≡ 0 is T2's symmetry-or-generic conjecture, not a consequence.
  - "Off that null set, (N1) is never needed for degeneracies first appearing at trained steps" ignores g ≡ 0 at a trained step. Example: a structural or symmetric degeneracy at θ₁ that is an exact structural zero at θ₀, such as the width mean of W·x with x zero-initialised, which is live at θ₁ and has limit 0 there by L3.10 / Thm 3.11. When two or more such scalars are read jointly, Prop 4.3 gives only sign-flip invariance, and the joint trained CLT (N1) is still needed on the whole component.
- Fix: "for degeneracies with g ≢ 0 on 𝒞, (N1) is needed only on a closed null set. For g ≡ 0 at a trained step, (N1) is needed unless Thm 2.1 + Prop 4.3 apply (finite regimes with a symmetry)."
- Also, the verdict table drops Prop 4.4's restriction "the degeneracy condition is an analytic equation g(c) = 0". T1(a)'s vector-level failures (classes iii/iv) are not of this form. Restore it.

**S7. Thm 5.3 (Muon, τ* = 0) needs its scope made precise.**
- PROVED:
  - the exact reduction ΔW = −λA Q′_K(Ξ_n; G_A, G_B)Bᵀ/n, with Q′ 0-homogeneous and continuous on {Ξ ≠ 0} when G_A, G_B ≻ 0;
  - the step-1 attention score limit ΔS^Q ⇒ −λ(Γ_K Q′_K(ξᵀ)Γ)ᵀ (continuous mapping theorem plus Slutsky; no LLN, so must-fix 7 does not arise).
- For later scalars, "Thm 2.1, 2.2 or 2.3 apply" holds only under their hypotheses: r = 1 (finite regime), (S1) with (S3), or AEC.
- With r ≥ 2 and Ξ_n not Gaussian-linear, AEC for the continuation is the OPEN part of §2.3. State that.

**S8. Lion case (b) and Thm 4.2: the joint law is not a nondegenerate Gaussian in general.**
- Under Thm 4.2, ξ^{(j)} = m_j(ξ^{(<j)}) + Σ_j^{½}N_j, with m_j and Σ_j random through the earlier ξ's.
- Σ_j = 0 whenever Y_j ⊂ span Y_{<j}. That is the case in Thm 4.2's own leading example, attention-only training with frozen W_V, W_O and readout: the contraction vectors W_OV_s are the same at every step, so ξ^{(2)} is a deterministic function of ξ^{(1)}.
- Then the "hyperplane null for a nondegenerate joint Gaussian" argument for β₁(1−β₂)ξ⁰ + (1−β₁)ξ¹ does not apply. P(β₁(1−β₂)ξ⁰ + (1−β₁)ξ¹(ξ⁰) = 0 on a non-null row set) = 0 must be checked as a hypothesis.
- Also in Thm 4.2:
  - m_j needs a nonsingular lim Y_{<j}ᵀY_{<j}/n (same issue as S1b). Use the pseudo-inverse after dropping exactly dependent y's.
  - "Equivalently ξ^{(j)} = σ𝒲(Z^{y_j}) for an isonormal 𝒲" is not well defined when Z^{y_j} depends on 𝒲. Keep the sequential definition and drop the "equivalently" sentence, or state it conditionally on ξ^{(<j)}.

**S9. Prop 1.4(b): the target depends on n.**
- y_n = n^{-½}y₀ shows that the √n-centring is extra data, but only among programs whose constants depend on n.
- For fixed constants, the centring is determined by the program: 0 at init for Gaussian-linear reads, and the mean of the trained CLT at θ_k.
- So "the TP limit does not contain it" is right, but the data is a property of the finite-n program, not a free input. Say so. The engine reading §6(1) should also note that p can be shifted by the centring.

**S10. Item 1 scope.** "The extra data is the regime law" holds only for degeneracies through finitely many CLT-scale scalar coefficients (classes (i)/(ii) of T1a Thm 6.1), with every degenerate scalar exactly √n-scale and with nonsingular joint covariance (S1).
- Vector-level failures (T1a Ex 6.4/6.5, classes iii/iv) need an infinite-rank Gaussian-process fluctuation. No finite regime variable exists there.
- State this in the verdict row. The problem's phrasing ("scalar argument") already restricts to this case, but the table reads as general.
- Also "odd or 0-homogeneous map" should read "positively 0-homogeneous map (sign-type)". An odd continuous map of a vanishing scalar needs no p₊.

**S11. Prop 5.2: say which bias-correction convention is used.**
- Read literally, P450 §2.2's a_l = (1−β₁)β₁^{t−l}/(1−β₁^t) gives a₁ = b₁ = 1 at t = 1, so the weights do not sum to 1 (typo in the problem). The constant would then be 1.
- The stated constant √(1+β₂)/(1+β₁) uses the standard two-gradient correction 1 − β^{t+1}, which is what torch does at step 2: a₁ = 1/(1+β₁), b₁ = 1/(1+β₂). I verified it is correct under that convention: 0.744142 at (0.9, 0.999) and 0.816497 at (½, ½). The bound (a₀/√b₁ + a₁√b₀/b₁)ε|y|/|z| is also correct (checked line by line).
- Add one line stating the convention.

**S12. Numerical evidence for Prop 1.4(c).**
- The quoted KS p-values compare F(ζ_n) with F(ζ). That is trivial: ζ_n is exactly N(0, XᵀX/n) given X, so it does not test the theorem.
- I tested T_n against F(ζ) instead (ρ = 0.9, 1500 reps, seed 1). The KS p-values are 0.000, 0.000 and 0.234 at n = 1000, 4000 and 16000.
- The rejections at small n come from the edge of the law: |F| ≤ √(2/π), and the noise in T_n smooths the density spike there. There is no bias: mean(T_n − F(ζ_n)) = −1.0e-4, −4e-5 and 2.2e-4.
- mean|T_n − F(ζ_n)| = 0.0161, 0.0082 and 0.0040 (reproduces the file's 0.0166, 0.0082, 0.0041). That is the real evidence, and it agrees with the theorem.
- `t1b/check2.py` as saved does not run (IndentationError from its `exec` split), so the quoted numbers cannot be reproduced from it.
- Report T_n against F(ζ), or drop the KS line.

**S13. Minor.**
- Prop 1.3: ζ_n ⇒ N(0, E[Z^{h₂}²]), not N(0, 1). This is harmless because only the sign enters.
- Prop 3.1's "Gaussian matrix used once": the split works for any number of uses of W, including Wᵀ in the backward, provided E is W-free (W″ is a fresh Gaussian matrix in the rewritten program). "Used once" is an unnecessary restriction that excludes the training case.
- Thm 5.1 relu-variant: marked as a sketch. Keep it out of the PROVED row.

## OK (checked, correct)

- **O1. Germs and regimes (Def 1.1, Prop 1.2).**
  - The positive-homogeneity rescaling is exact.
  - The loss-factor germ g(ζ) = d₊ζ for ζ ≥ 0 and g(ζ) = d₋ζ for ζ < 0 is correct.
  - All three ε-regimes are correct: Q_{ε_n}(n^{-½}g) = Q_{√nε_n}(g). √nε_n → ∞ gives degree-1 damping to 0, which is the Lean "limit 0 at fixed relative ε".
- **O2. Prop 1.3 (Lean id / |·| / −|·|) is correct.**
  - f₁ = f₀ − λs_K·sign(ℓ′(f₀))√(VH) is `muon_eps0_one_step` (`Programs/Muon/Eps0.lean:91`).
  - P(f₀ = 0) = 0 is `netLawD_out0_null`.
  - The constant-regime case is `muOut1_limit` (`Muon/Eps0Limit.lean:218`).
  - The sign germs (+,−), (+,+), (−,−) give, respectively, a ½/½ mixture (no limit in probability), −λs_K and +λs_K. This matches §3.4.
  - Prop 1.4(a) and (c) are valid. I recomputed with 400k draws: E T² = 0.3188, 0.3979, 0.5760, 0.6366 and P(|T| < ½) = 0.430, 0.242, 0.029, 0.000 at ρ = 0, 0.5, 0.9, 1. The exact values 1/π and 2/π hold at the endpoints.
- **O3. Thm 2.2 (the split) is correct, including transposes.**
  - The identity (D, R̂) =_d (D, R) is exact and distributional. It needs only Y to be D-measurable, and is independent of how Y and R meet W and Wᵀ later.
  - All transpose (Ż) effects, such as WᵀY·c_n with Y = W(…), appear in the *rewritten* program, which runs on fresh R″ with scalars c_n → 0. The TP/(BB) theorem handles them there. They are O(n^{-½}) per coordinate off the designated reads.
  - (1/n)YᵀR̂ = n^{-½}σ(YᵀY/n)^{½}N exactly.
  - Conditioning on N = z, then Fubini and dominated convergence, is correct.
  - The no-atom condition enters correctly as (S3) at a.e. z, for every later read.
- **O4. Thm 2.1 is correct.** The executed program coincides pathwise with the regime programs, and the finite sum is fine. "Convergence in law ⇔ convergence of the regime law" holds when the F(e) are distinct, as stated. It also reproduces Ex 2.4 and the two-step and degenerate-ε counterexamples (the regime probabilities there come from Lean or from symmetry, not from T1b).
- **O5. Lemma UP is correct**, step by step:
  - sups of a jointly u.s.c. envelope over compact balls are u.s.c.;
  - f continuous at (λ₀, x) gives u_r − l_r → 0;
  - the semicontinuous portmanteau, using ∫e dμ_n → ∫e dμ, is correct;
  - so is the finite cover.
  Lemma GC is also correct: the class {A ∩ H} has VC dimension ≤ P; the L¹ simple-function approximation gives the uniform LLN under E|f| < ∞; the n^{-½} rate follows under E f² < ∞ (uniform entropy).
- **O6. Thm 3.4 (must-fix 7) is correct, modulo S4.**
  - Both sups (over v ∈ S^{P−1} for the column average, over B in the unit sphere of P×P matrices for the row average) are deterministic functionals of empirical measures. So they absorb any dependence of ξ̃_n and a_i on all rows and columns.
  - The index being a random matrix is harmless.
  - G_ij = ⟨ξ̃κ_i, x_j⟩ is exact.
  - The cross term tends to 0, because H is odd and κ is symmetric.
  - Only marginal convergence ξ̃_n ⇒ ξ is used.
  - Moment needs: the first moments of x and κ (envelopes |x| and C|κ|).
  - I reran `t1b/a1check.py`: mean max-error 0.0436, 0.0306, 0.0221, 0.0154 at n = 500 to 4000. This reproduces the file and agrees with the theorem.
- **O7. Thm 2.3 is correct given AEC**: continuity of F on G, uniform convergence on compacts, and the portmanteau step with int K^δ.
- **O8. Thm 5.1: the descent identity holds for any input law.** ⟨ξ, Φ⟩ = −η(E|⟨ξκ, Z^x⟩| + E|⟨ξᵀq, Z^x⟩|). It is strictly negative iff Γ_x^{½}ξΓ_K^{½} ≠ 0 or Γ_x^{½}ξᵀΓ_Q^{½} ≠ 0, with Γ_x the second-moment matrix. (HN) implies Γ_x ≻ 0, which is what Lemma UP's outer step needs. The total-score nonvanishing is honestly left OPEN.
- **O9. Prop 4.3 is correct** (law equality under T). The caveat on correlated signs is right.
- **O10. Muon algebra is correct.**
  - b² − 4ac = −5.18938 < 0, with a, c > 0. So p(x)/x = a + bx² + cx⁴ ≥ a − b²/4c = 0.63861 > 0 for every x. Hence p maps (0, ∞) to (0, ∞), and Σσ_ip_K(σ_i) > 0 for every K and every σ ≠ 0, not only for σ ∈ (0, 1].
  - Iterating numerically: p_K maps (0, 1] into (0, 1.2024] for K ≤ 10.
  - √n‖G‖_F = ‖G_K^{½}ξᵀG_X^{½}‖_F and ⟨ξ, ΔS^Q⟩ = √n⟨ΔW, G⟩_F are both correct, so ⟨ξ, Φ^Q_Muon⟩ < 0 for ξ ≠ 0.
- **O11. §3.4 survival.** Ex 2.4, the two-step example, degenerate ε = 0 and Ex 6.2 (Lion at η*, on a null set of η under RA) are all consistent. Nothing in T1b contradicts CE1, N2 or Ex 3.6/3.7/4.6.

## Summary

1. The only MUST-FIX is M1. Item 2's "suggested route fails / stability not sufficient (PROVED)" rests on an abstract non-program. As phrased the item is OPEN; the three replacement theorems stand.
2. Thm 2.1, Thm 2.2 (Gaussian split, transposes included) and Thm 2.3 (under AEC) are correct. (BB) is limited to T1(a)'s Tier 1 or (MB) (S3).
3. In Thm 2.2, the diagonal example does not show (S3) is necessary (the conclusion holds there). Use y₂ = y₁ + n^{-1/4}w instead, which also shows that a nonsingular K is necessary, not a convenience (S1).
4. The Rényi-stability remark is wrong: stability tests against fixed Y. The real issue is that later scalars depend on n (S2).
5. The germ formalism and the Lean id / |·| / −|·| explanation are correct and match the Lean declarations. Item 1 needs its scope stated: scalar-coefficient degeneracies only, √n-scale, and n-dependent constants in Prop 1.4(b) (S9, S10).
6. Lemma UP and Lemma GC are correct. Thm 3.4 closes must-fix 7, once the |a_i| → 0 rows in the ε step are bounded (S4). The Monte Carlo reproduces.
7. AEC is "PROVED for first-order continuations" only when inner averages enter Lipschitz-ly (S5).
8. Thm 4.2 and Prop 4.3 are fine. Prop 4.4's "(N1) never needed off a null set" ignores g ≡ 0 at trained steps (S6). Lion case (b) wrongly assumes a nondegenerate joint Gaussian, which Thm 4.2's own example breaks (S8).
9. The Thm 5.1 descent identity holds for any law. Prop 5.2's constant √(1+β₂)/(1+β₁) is right under the standard 1 − β^{t+1} correction (the literal §2.2 formula gives 1) (S11).
10. Muon: the discriminant −5.189 and Σσp_K(σ) > 0 are correct, in fact for every σ > 0 and every K. The Thm 5.3 reduction is proved, but later scalars hold only under the Thm 2.1–2.3 hypotheses (S7).
