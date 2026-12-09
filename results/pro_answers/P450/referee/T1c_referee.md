# Referee report: P450 T1(c) (`T1c.md`)

My scripts are in `scripts/ref_t1c/` (`thm41.py`, `gate.py`, `gate2.py`, `descent.py`). Every number quoted below is from those runs.

## MUST-FIX

**M1. The Tier-1 scope of (A) is missing everywhere (§1, Thm 1, Lemma 1.3, C4, C5(a), Prop 3.2, Thm E).**
- What T1a proves: Thm C covers Tier 1 only. Vector and outer kernels must have linear growth (G1). Polynomial growth needs (MB), which is OPEN (T1a §3.3). T1a itself lists "products of two vectors (gates, GLU) and polynomial φ of degree ≥ 2 need Tier 2".
- What T1c uses beyond Tier 1:
  - The quotient δ(x⊙y) = δx⊙y_t + x₀⊙δy is a product of base coordinates (quadratic growth).
  - Lemma 1.3's bound |φ^Δ_t| ≤ L(|x|+|δ|)|δ| is quadratic, unless φ is globally Lipschitz.
  - C5(a) vector gates, and the descent identity for gated nets.
- §1 states (A) without its scope, and T1c has no scope paragraph (T1b has one).
- Fix:
  - Add T1b's scope paragraph.
  - Theorem 1, and the C4/C6/C7/C8 rows, are PROVED for globally Lipschitz φ (relu, GELU, SiLU, tanh), RMSNorm/LayerNorm, attention over fixed positions, residuals and means.
  - Products/gates (C5(a)), polynomial φ, and the "products" clause of Thm 1's factor class are conditional on (MB), which is OPEN.

**M2. (B) is used "as stated in the task", but T1b shows that form is OPEN.**
- T1b's verdict 2: the stable-√n + no-atom ⇒ F(ξ) statement is OPEN. Only Thm 2.1 (finite regimes), Thm 2.2 (Gaussian split) and Thm 2.3 (under AEC, OPEN in general) are proved, all within the Tier-1 scope.
- Per use, the fix is:
  - Prop 3.1(i)–(iii): cite Thm 2.2 for the step-1 sign gate (Prop 3.1(i) is exactly (S1) with Y = v). Cite Thm 2.1 for k = 2, 3, 4 (regimes s₁ = ±1, each regime program deterministic). Under these citations the k = 3 analysis is rigorous.
  - C9 at k = 2: cite T1b Thm 3.4 (must-fix 7 is **closed** there, not "belongs to T1(b)") with Thm 2.2. Cite Thm 5.1 for other layers (own update only), 5.2 for Adam β₁, 5.3 for Muon.
  - C9 at k ≥ 3: the expansion F_k(ξ) = t[Φ̃(ξ) + Ψ̃_k] + o(t), the Adam weight Σa_l(l−1)/√Σb_l(l−1)², and the "(LA) iff no atom of Φ̃ at −Ψ̃_k" claim are unproved. Mark them as a sketch (OPEN). Existence of the in-law limit at k ≥ 3 needs at least T1b Thm 4.2 or 2.3, and the o(t) term can create atoms the "iff" ignores.
  - Thm E item 1 ("in law F(ξ) by (B) when an init gradient vanishes") overclaims. Restrict it to the Thm 2.1/2.2 cases (finitely many CLT scalars, T1a classes i/ii). Vector-level failures (T1a classes iii/iv) are not covered.

**M3. Prop 3.1(iii): the refutation is wrong as stated for Adam, and for sign with executed ε_n > 0. The mechanism is right; the statistic must be repaired.**
- The mechanism checks out:
  - α₂ − α₀ = −t(s₁ − c₂).
  - c₂ = 1 for sign and Lion.
  - c₂ = a₂/√b₂ = √(1+β₂)/(1+β₁) for bias-corrected Adam.
  - Lion's step 2 is sign(β₁m₁ + (1−β₁)g₂) with m₁ = O_P(n^{−½}).
  - `gate.py` samples u = relu(Wx) exactly in law. Over 12 seeds at n = 3000, 10⁵ and 10⁶, sign and Lion give Δα₂/t ∈ {0, 2} exactly.
- But ρ is invariant under scaling a factor. For S with trained factor Δα·u, ρ₃ = sign(Δα₂)·ρ(u, b) whenever Δα₂ ≠ 0. The only failure is Δα₂ = 0 exactly, i.e. 0/0: a liveness failure, not small |ρ|.
- Adam on the curve β₂ = β₁(2+β₁): Δα₂ is never exactly 0, because g₁ ≠ 0 enters m̂ and v̂. At (0.1, 0.21) and n = 2·10⁵, the zero branch gives Δα₂/t = −0.006…0 and **ρ₃ = −1.000** on every such seed. So "P(|ρ₃| ≥ c) → ½ under Adam on the curve" is false for the stated S.
- Sign descent run with an executed ε_n > 0 (`gate.py`, ε_n = 10⁻³/n): Δα₂/t ≈ 10⁻⁴–10⁻⁵, not 0. "Exactly" holds only for ε = 0 sign and for Lion.
- **Repair (verified, `gate2.py`).** Add a zero-init trained bias c ∈ ℝⁿ: y = x + αu + c. Take S = ⟨Δy, u − ū⟩, so that ⟨Δc, u − ū⟩/n → Cov(Δc, u) = 0.
  - On the zero event: ρ₃ = 2·10⁻⁴ and −2.1·10⁻³ (Lion, n = 5·10⁵); 2·10⁻⁴ and −3.1·10⁻³ (Adam (0.1, 0.21)).
  - Elsewhere: ρ₃ ≈ 0.37 (Lion) and 0.39 (Adam (0.1, 0.21)).
  - Adam (0.9, 0.999) stays away from 0 on both branches (ρ₃ ≈ 0.35 and −0.06), as predicted.
  - This makes (LA) fail at k = 3 with probability ½ for sign, Lion, and Adam on the curve. The bias leaves step 2's sign mechanism unchanged; χ₁ stays < 0.
- **Wrong prediction.** For Adam (0.9, 0.999) the limit values are c₂ − s₁ ∈ {1.744, −0.256}, not "1 ± 0.744" = {1.744, 0.256}. The reported n = 3000 values (−0.28…−0.94) are finite-n effects that the text does not acknowledge. The CLT term (1/n)⟨R₀, u⟩ is anti-correlated between g₁ and g₂. At n = 10⁶ I get −0.261…−0.272 and 1.744…1.765. Replace the prediction and the evidence.
- **Strengthen.** For sign and Lion the failure holds for every t in an open interval (any t with χ₁ < 0, about t < 1). It holds on an open set of constants, not at tuned constants. For Adam it holds on a curve (a null set).

**M4. The scalar-gate row of the §6.2 table contradicts Prop 3.1.** The "Adam / sign" column says (LA) holds at k = 3 "for generic β's". Sign descent is β₁ = β₂ = 0 with c₂ = 1, so it fails with probability ½ for every t. Move sign into the failure statement with Lion. Also cite the repaired S of M3.

**M5. Thm 3.3 is called "unconditional", but §3.4's Ex 2.4 contradicts it.**
- Ex 2.4 (a zero-init scalar shift trained by sign descent at B = 1, ḡ ≡ 0 for all constants) is a PA member, since T1c lists sign descent at B = 1 and depth softmax.
- NA fails on all of U₀. "Remove {χ̊ = 0}" would remove the whole domain, so U₀∖Ω is not null.
- The same happens for every H_sym scalar gate or depth logit, and for attention under H_unif.
- The step rule also *requires* that "constant part ≡ 0 ⇒ exact structural zero read identically". That is a hypothesis, not a step of the proof.
- Fix:
  - Add the hypothesis (generic NA): every sign or step argument whose limit vanishes identically on a component of U₀ is an exact structural zero, read identically at finite n.
  - The identification step cites given (b), which needs rank stability. Either add rank stability or cite T1a Thm C, which needs no rank hypothesis, in Tier 1 (relu nets qualify).
  - The weak form of the T1a conjecture (§4.5) and "Thm 1(e) is unconditional in PA" (§2.3) inherit the hypothesis.
  - PA covers sign/Adam/Lion only at B = 1 (and Adam/Lion only at k = 2), so (e) is unconditional only there.

**M6. W₀·Δx_built (C3, verdict 2, Thm E row): true but vacuous, and misattributed.**
- With square W₀, ρ ≤ ‖W₀‖_op/‖W₀‖_F = O(n^{−½}) holds for *every* vector b. It says nothing about the cell.
- "This is the engine's own CLT reading" is false. The engine reads the part of Δx built through W₀ᵀ with the *coherent* (operator-norm) gain. See `Propagation` in `/home/user/Tensor-Engine/tensor_engine/assumptions.py`: "W acts on the rest with the CLT gain and on the built part with the coherent gain… only uses with fan_in > fan_out are sensitive".
- With square W₀ the two gains have the same order, so the cell is moot. Where it matters (fan_out ≪ fan_in, e.g. fixed fan_out), ‖W₀‖_op/‖W₀‖_F ≈ 1/√fan_out does not → 0, and the bound gives nothing.
- The real question is whether the built share is live: whether the population-regression (Ż) part of W₀Δx has a nonzero limit. T1c only sketches this ("an interpretation").
- Fix: replace the verdict and the table row with "square case: no content (both gains coincide in order); built-share liveness for fan_in > fan_out: OPEN, sketch only". Do not feed k_S = ∞ to the engine.

**M7. Adam with β₂ = 0 < β₁ falls inside Thm 1's stated range ("β₁, β₂ ∈ [0,1)").**
- T1a Prop 1.4(a) shows (K1) fails without supp a ⊆ supp b, and that (K1) is necessary.
- In T1c's own dead-row discussion, a dying row with history (g, 0) gives a₁g/ε_n, which is unbounded. Lemma 1.1's bound Σa_l/√b_l is infinite there.
- Fix: require β₂ > 0 unless β₁ = 0.

**M8. Verdict 3, "global dichotomy REFUTED" by CE-3a, answers a question nobody posed.**
- T1(c) asks for the dichotomy *per component* of an open full-measure set. CE-3a has ρ̄ ≡ 0 for t > β₀/(k−1) and ρ̄ ≠ 0 below. Removing the threshold point leaves two components, on each of which the dichotomy holds.
- The zero is also an exact structural zero of the sum (S = 0 at every n), which T2's setting excludes. CE-3a refutes neither the posed dichotomy nor the conjecture.
- What CE-3a does refute is more useful, and T1c under-states it: "(LA) at every k ≥ k_S with k_S from §2.3". There j₀ is computed on the *factors*, which are live, so k_S = 2. Yet at every fixed t, (LA) fails for all k > 1 + β₀/t, under every optimizer including SGD.
- Fix: relabel the verdict. The structural-zero pass must run on the sum's support, per step and per constant region.

## SHOULD-FIX

- **S1 (Thm 1 scope, Thm E).** NA₀(iii) excludes every scalar parameter with ḡ = 0 anywhere upstream of S. Under H_sym that is every scalar gate or depth/router logit, so the "D" rows of Thm E do not apply to such models. State this. A natural extension: by T1b Thm 2.1 the small-t limit is then a finite mixture of Theorem-1 limits, one per regime (sign pattern of the vanishing scalars).
- **S2 (dead rows).** "They contribute O(t) to ρ̄_k(t)" is unproved. It needs a bounded density of Z^{h₀} near 0 and a conditional moment bound on δh. Flipping rows are {|h₀| ≲ t|δh|}, not {|h₀| ≤ Ct}. Mark it heuristic. The t → 0 vanishing itself is rigorous: T1a Thm A(iv) with D = {h₀ = 0}, and bounded kernels once M7 is applied.
- **S3 (level-1 certificate, C7).** The sequential form fails at level 1: ρ_k(t_n)/t_n contains f₀/t_n, which diverges for t_n ≪ n^{−½}. Say explicitly that level 1 is a statement about ρ̄_k(t) (n → ∞ first) and needs NA_t for existence. As written with ρ̄ it is correct, but the contrast with Thm 1(a) should be stated.
- **S4 (CE-3b).**
  - The refuted statement ("nondegenerate step arguments ⇒ analytic") is not in the prompt. Say whose conjecture it is.
  - θ(c) is analytic for c ≠ 0 (complex extension with Re c² > 0), so it is consistent with the per-component dichotomy.
  - It is realisable in scope: independent first-layer branches Z₁ and Z₂, φ = square on one branch with constant multiplier −c, then a residual add, relu and a width mean. E[(Z₁ − cZ₂²)⁺] has the same divergent series.
  - Its value is to show that Thm 3.3's degree-≤1 rule is needed for pointwise analyticity. Say so.
- **S5 (replacement in Prop 3.1).** "(LA) iff Σc_m s_m has no atom" is specific to this program: it needs s_m deterministic for m ≥ 2. The general true replacement: at in-law cells, (LA) must be checked at each k from T1b Thm 2.1's regime law. The set of good k is not upward-closed, so §2.3's k_S must become a set of steps (CE-3a shows the same for deterministic cells).
- **S6 (mean-type, sim4).** The local exponents of mean_3 are 1.77 (t = 0.25→0.5) and 1.54 (t = 0.5→1), from 3 seeds at n = 3000. "Consistent with Θ(t²)" is weak, and t^{3/2}-type terms (Ex 4.6) are not excluded. Keep it OPEN with softer wording.
- **S7 (Thm 4.1 correction wording).** The missing factor is P(Z^{x_u} ≠ 0)^{−½} > 0. It changes the constant only, never a zero/nonzero verdict. Say so.
- **S8 (bias-correction slip).** T1b reads the literal §2.2 formula differently (T1b verdict 5(ii)). Both then use the standard 1 − β^m. Align the wording.

## OK (checked)

**Lemma 1.1.**
- Bias-corrected Adam on a constant history gives exactly sign g.
- Lion's argument is (1 − β₁β₂^{m−1})g, with m_{m−1} = (1 − β₂^{m−1})g. Its sum agrees with T1a's λ-weights.
- The uncorrected constant (1−β₁^m)/√(1−β₂^m) is right.
- No momentum cancellation at small t; consistent with Ex 6.2 at η* bounded away from 0.

**Parametric (A).** T1a Def 1.1 (K2) is joint continuity at (∞, x, s, c̊). Thm C allows Scalar instructions with s_n → s_∞, so a deterministic t_n → 0 is admissible.
- T1a **does** deliver sequential convergence at c̊ = (t = 0), within Tier 1 and given NA at the t = 0 limit law.
- T1c verifies that NA correctly: diagonal copies, cases (α)/(β), dead rows as eventually-locally-constant points (T1a Remark 1.2 / Prop 6.3), and no ND, consistent with T1a §3.3.
- T1a does **not** deliver continuity of t ↦ ρ̄(t) at 0 without existence at t > 0. T1c correctly makes (c) and (e) conditional on that, via Lemma 1.5(ii).

**Lemma 1.5.** The diagonal argument is correct, including (ii).

**Thm 4.1 correction.** Correct under §2.3's ρ (rms over all entries, zeros included).
- Exact integral: E[1[X>0]Y⁺] = 0.2593125 = (1+c)/(2√(2π)) at c = 0.3.
- Prediction 0.5186; the given formula gives 0.3667.
- My own runs (`thm41.py`, 3 seeds, t = 0.02):

| n | sign, k = 2 | Adam, k = 3 |
|---|---|---|
| 1000 | 0.506 / 0.507 / 0.517 | identical |
| 4000 | 0.509 / 0.509 / 0.531 | identical |

- Both optimizers sit at the corrected value, not 0.367.

**Descent identity (Prop 3.2) and the final-norm identity S/n = χf.**
- The final-norm identity is exact.
- The descent identity's proof (quotient limit = tangent recursion = forward-mode AD = ⟨∇L, D⟩) is sound within Tier 1.
- My check (`descent.py`, sign, B = 1, n = 3000, t = 0.01):

| k | prediction | measured (3 seeds) |
|---|---|---|
| 2 | 0.441 | 0.420, 0.454, 0.425 |
| 3 | 0.882 | 0.840, 0.909, 0.849 |

**Prop 3.3.** The first-order zero of mean-type sums holds by parity: Ẑ is centred, and Ż, Ψ_W and the bias/gain tangents are odd in R.

**C1, C2 and the NA₀(ii) example.** C1's B > 1 checkability argument is consistent with T1a Lemma 5.2. The NA₀(ii) necessity example is T1a class (ii). C2's parity argument is correct.

**Lemma G, and Lemma P with its proof.**
- Lemma G is correct (complexified precision, domination).
- Lemma P's proof steps are complete: homogenisation with e, constant face lattice from constant minor signs, analytic barycentric triangulation, domination on each simplicial piece.
- The shear corollary is a sketch with a plausible bound (δ small against the Gaussian tail of Y). It is used only as stated.

**CE-3a and CE-3b computations.** CE-3a's series (2√2/(3√π))β³ − (√2/(15√π))β⁵ is verified by hand: C², not C³. CE-3b's coefficients −(−1)^k(4k+1)!!/(√(2π)k!(2k+1)2^k) are verified, and the ratios grow like 8k.

**Givens and §3.4.**
- Ex 2.4, the Lean two-step and degenerate ε = 0 examples, Ex 4.6 and Model D are all survived by Thm 1 (through (L) and small t). Thm 3.3 does not survive Ex 2.4 (M5).
- Prop 3.1 does not conflict with A1, which concerns step 1 only.

## Summary

1. Thm 3.5 for sign/Adam/Lion: the proof is sound conditional on T1a, and the small-t constants (Adam 1, Lion 1−β₁β₂^{m−1}) are right. T1a delivers sequential convergence at t = 0 but not continuity without NA_t, and T1c states this correctly. Its Tier-1 scope is missing: products/gates and polynomial φ need (MB), which is OPEN (M1). β₂ = 0 < β₁ must be excluded (M7).
2. The Thm 4.1 correction (missing factor P(Z^{x_u}≠0)^{−½}) is right: the exact value is 0.5186 and simulation gives 0.51–0.53, against 0.367 from the given formula. It changes only the constant.
3. (B) is cited "as stated", but T1b proves only Thms 2.1/2.2 (and 2.3 under AEC). Cite those; C9 at k ≥ 3 and Thm E item 1 must be downgraded (M2).
4. The scalar-gate refutation has the right mechanism but the wrong statistic. With a trained factor Δα·u, Adam on the curve keeps |ρ₃| = 1 and exact sign gives 0/0. Repaired: add a trained bias, S = ⟨Δy, u−ū⟩. Then ρ₃ → 0 with probability ½ for sign/Lion on an open set of t, and for Adam on the curve (verified). The Adam prediction "1 ± 0.744" is wrong; the limits are {1.744, −0.256} (M3).
5. The §6.2 scalar-gate row wrongly says (LA) holds for sign at k = 3 (M4).
6. Thm 3.3 is not unconditional: Ex 2.4 is a PA member with NA failing on the whole domain. It needs a generic-NA hypothesis, and rank stability or T1a Thm C (M5). §4.5 and Thm 1(e) inherit this.
7. W₀·Δx "k_S = ∞" is vacuous for square matrices and misreads the engine's built-share cell, which uses the coherent gain and matters only for fan_in > fan_out. That cell is OPEN (M6).
8. CE-3a does not refute the per-component dichotomy that was asked. It does refute "(LA) at every k ≥ k_S" for every optimizer; relabel it (M8). CE-3b is valid and realisable in scope, but it is non-analytic only at c = 0.
9. Checked and OK: Lemma 1.5, the descent identity (simulation matches), the final-norm identity, the mean-type first-order zero, Lemmas G and P, and the CE-3a/3b computations.
10. Net: items 1, 2 and 4 hold once M1–M8 are applied, and item 3's PA-class dichotomy holds under a generic-NA hypothesis. The table needs the scalar-gate, W₀·Δx, gates (MB) and CE-3a rows corrected.
