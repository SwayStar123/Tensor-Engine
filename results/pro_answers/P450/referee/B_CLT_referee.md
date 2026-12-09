# Referee report: P450 round 2 / B (`round2/B_CLT.md`)

Referee scripts: `P450/scripts/round2/ref_b/` (outputs `*.out` beside each script). The row systems and executed
networks there are my own vectorised implementations, written from the Lemma R formulas and not from the author's
`models.py`. The author's scripts were read and their outputs compared. I did not rerun the author's long runs (they
fill the 5-minute budget); every reported number was instead recomputed independently, with more reps.

Lean citation checked by grep. `TensorEngine.Programs.resampleGen_law` (`Proofs/Programs/General/LawG.lean:463`) and
`fibreG` (`:348`) exist with the stated content: any forward and transposed uses, no nondegeneracy hypothesis, and
row-wise input maps `φ k : (Fin k → ℝ) → ℝ`. See S1 for what the answer misses.

---

## What I checked and what holds

**Lemma R (exact iid-row law): OK.** The Gaussian conditioning is right at finite n.
- The constraint set {M : MX = 0, UᵀM = 0} is the orthogonal complement of span{AXᵀ + UBᵀ}. So, given WX = Y and
  WᵀU = V, W is E + Π_U^⊥W̃Π_X^⊥.
- E = YX⁺ + U(UᵀU)⁻¹VᵀΠ_X^⊥ lies in the span and satisfies both constraints. UᵀE = Vᵀ uses UᵀY = VᵀX.
- Wx = Yc + Ud + sΠ_U^⊥e, with c, d, s², β exactly as stated (β = (UᵀU/n)⁻¹Uᵀe/n).
- The cross-row coupling is only through c, d, s, β. These are moments of earlier rows and of the current innovation,
  so writing every vector as X(ω_i; ϑ_n) on iid ω_i is legitimate.
- Adaptivity (feedback) only needs the query to be 𝔉-measurable. That is the standard rank-one step, and it is what
  `fibreG` formalises.

Independent numerical check (`lemmaR_check.py`, `lemmaR_rerun30.py`; 2·10⁵ reps per side at n = 3, 6):
- Model A, f₁: KS p = 0.875 (n = 3), 0.530 (n = 6).
- Model B, f₁: KS p = 0.572 (n = 3), 0.991 (n = 6).
- Sign-trained Model A (`sign_ref.py`): KS p = 0.431 (n = 4), 0.710 (n = 8).

**Are the n = 30 KS checks meaningful? Yes, but they are weak against small errors.** I tested two deliberately wrong
row systems:
- Projection terms β dropped: rejected at n = 3 with p = 1.6e-73. At the author's operating point (n = 30, 20 000 reps)
  p = 0.0068 only.
- Transposed (Ż) coefficient s₃²/D replaced by its limit 1: p ≈ 0 at n = 3; p = 3e-5 at n = 30, 20 000 reps.

So n = 30 has some power, and very small n is the sharp test. The identity passes it.

**Lemma Z (smooth sequential plug-in CLT): OK.**
- The consistency step is fine.
- The middle term follows from dominated differentiation.
- The remainder bound (P_n m_δ + P m_δ)|ϑ_n − ϑ̊| is correct: √n|ϑ_n − ϑ̊| = O_P(1), then δ ↓ 0.
- Rows are iid only conditionally, through ϑ_n. This is exactly what the plug-in handles; no gap.
- One caveat: "a.s." holds on the row coupling only (S7).

**Thm 1 (centring at Θ̊, covariance Var IF): OK under (S), (RS) and Gaussian matrices.** The conclusion is
centring *in law*, which is what Lemma Z gives. Numbers (`clt_rows.py`, `naiveB.py`; row system at n = 20 000,
3·10⁴ reps):

| | Var √n f₀ | Var √n(f₁ − f̊₁) | Cov | naive Var f₁ |
|---|---|---|---|---|
| A, referee | 0.3904 | 0.3638 (se 0.003) | 0.2112 | 0.3616 |
| A, author's theory | 0.3943 | 0.3642 | 0.2136 | 0.3612 |
| B, referee | 0.2404 | 0.2555 (se 0.002) | 0.1499 | 0.2241 |
| B, author's theory | 0.2364 | 0.2562 | 0.1487 | 0.2219 |

- Exact values: Var √n f₀ is 0.39429 for A and 0.23645 for B (quadrature).
- In B, the transpose / projection fluctuations contribute 0.031 (12–13%). Confirmed.
- In A their contribution (0.002–0.003) is within MC error, so A does not test it.
- f̊₁(A) = 0.6318724 by my own quadrature. f̊₁(B) = 0.44562 ± 0.00009 by a row system at n = 2·10⁶, which agrees with
  the author's 0.445555.

**Centring and bias (the n = 250 mean −0.0129 ± 0.0067).** Row system for Model A, 4·10⁵ / 4·10⁵ / 2·10⁵ / 10⁵ reps:

| n | 60 | 250 | 1000 | 4000 |
|---|---|---|---|---|
| mean √n(f₁ − f̊₁) | −0.0335 (0.0010) | −0.0155 (0.0010) | −0.0071 (0.0013) | −0.0059 (0.0019) |
| n·mean(f₁ − f̊₁) | −0.259 | −0.244 | −0.224 | −0.37 (se 0.12) |

- The bias is O(1/n) with constant ≈ −0.25. There is no n^{−½} term: that would make the first row constant.
- The author's −0.0129 at n = 250 is this bias (−0.0155).
- Model A is tanh, not polynomial, so this supports Thm 1's centring numerically. It does not test Prop 2.2.

**Thm 3 (flip-surface Jacobian): OK.** Sign-trained Model A, row system after the n = 4 / 8 law check:
- Var √n(f₁ − f̊₁) = 0.3712 (se 0.0008, n = 10³, 4·10⁵ reps), 0.3738 (0.0012, n = 5000), 0.3720 (0.0024) and
  0.3646 (0.003) at n = 2·10⁴.
- The author's theory gives 0.3704 with the flip-surface terms and 0.3563 without.
- The data agree with the flip-surface value to about 1–2 se and reject the pathwise value by more than 10 se.
- Closed-form limit (`sign_limit.py`): f̊₁ = 0.6199571. It comes from χ̊ = −1, a = √κ₂e₂,
  Wsa = −(√(2/π)/√κ₂)dh + e₃ and g = e₁ + ηK vφ′(e₁) − ηe₃, with K = 1 + √(2/π)/√κ₂ = 2.170827.
- The author centred at the 4·10⁶-row sample mean 0.6202, which is 3 sample se off. After recentring, the means are
  consistent with an O(1/n) bias: −0.0072 (n = 250), −0.004 (10³), −0.0013 (5·10³), −0.0014 (2·10⁴).

**Lemma Z′, Prop 4.3 and Prop 4.4: OK.** Bracketing → Donsker (vdV Thm 19.5) and vdV Lemma 19.24 are correctly
invoked; I checked both from memory, and they are standard. The flip-surface formula has the right sign. The numbers:
- O(n^{−¾}) boundary randomness: correct.
- K₀ expansion and the √n/log n rate: correct.
- The author's slope 0.351 at n = 10⁶ matches the second-order prediction ≈ 0.353, which includes E[ξ² log|ξ|].
- Z³: P(0 < Z³ < ε) = P(0 < Z < ε^{1/3}), so the rate is n^{1/6} with a non-Gaussian limit.

**Lion window, Prop 6.4: OK** (`lion_ref.py`, fresh seeds).

| n (reps) | P(c > 0), λ = 0 | P(c > 0), λ = 1 |
|---|---|---|
| 10³ (2·10⁴) | 0.4965 | 0.7294 |
| 10⁴ (8000) | 0.5031 | 0.7334 |
| 10⁵ (3000) | 0.4967 | 0.7343 |

- Theory: ½ and Φ(0.6232) = 0.7334; sd √n c = 0.089 against s = 0.0892.
- The author's n = 10⁵ values (0.525, 0.762) were a shared ≈ 2.3 se fluctuation. They use the same seeds for both λ.
- The algebra checks: c_n = (1−β₁β₂)χ₀ + (1−β₁)ηm_n, η* = 1.96051, and Cov(Rx, |x|) = 0.

**Attention, Prop 6.2: the mechanism is OK** (`attn_ref.py`, exact-law factored execution). P(ΔS ≡ 0) is:

| Optimizer | n = 10³ (1000 seeds) | n = 4·10³ (1000 seeds) | n = 1.6·10⁴ (400 seeds) |
|---|---|---|---|
| sign | 0.482 | 0.497 | 0.472 |
| Lion | 0.501 | 0.517 | 0.495 |

- In 100% of seeds, ΔS ≡ 0 occurs exactly when σ₀ = +1, and σ₁ = −1 always.
- Adam: the median |ΔS| ratio between the branches is 0.240 / 0.184 / 0.162, converging to (1 − c₂)/(1 + c₂) = 0.147.
- The author's 0.400 / 0.625 rest on 40 seeds (se 0.08) and say nothing about the rate. The ½ itself is exact by
  H_sym.
- The algebra checks: an exact rank-one W_Q gradient (W_K frozen, P = 2 softmax), Lion's combination, Adam's
  limit −c₂, the curve c₂ = 1 ⇔ β₂ = β₁(2+β₁), and the bound t < 0.991.
- See M3 for what the example actually refutes.

---

## MUST-FIX

**M1. Thm 2(ii), second-generation degeneracies, is false as stated.** The Setup explicitly allows n-dependent row
functions h_n(ω; ϑ, u): the blown-up germs, e.g. Q₀(√n G(ω; ϑ̊ + u/√n)) in Prop 6.3. (ii) centres at F(u), the
recursion of the limit h, and claims √n(Θ_n(u) − F(u)) = 𝔾_n IF(·; u) + o_P(1). That drops the deterministic term
√n(F_n(u) − F(u)), with F_n the population recursion of h_n. For blown-up rows this term is O(1) in general: rows
within O(n^{−½}) of the germ's discontinuity flip, which is exactly Prop 4.3's mechanism.

*Counterexample* (`secondgen.py`):
- Take b_n = mean(v), so ζ_n ⇒ N(0, 1). The continuation is sign(b_n m_i + b_n²), with m iid N(0, 1). Then
  h_n(ω; u) = sign(um + u²/√n) and h = sign(um).
- b′_n := mean_i sign(b_n m_i + b_n²) has F_{b′} ≡ 0 (U₀ = ℝ). (BL) holds uniformly on compacts avoiding 0, (D)
  holds with F ≡ 0, and u ↦ IF(·; u) = sign(u)sign(m) is L²-continuous off 0.
- (ii) predicts √n b′_n ⇒ sign(ζ)·N(0, 1), so P(b′_n > 0) → ½.
- In fact √n b′_n = sign(ζ_n)𝔾_n sign(m) + 2p(0)|ζ_n| + o_P(1), so P(b′_n > 0) → ½ + arctan(2p(0))/π = 0.7144.
- Measured: 0.7097 (n = 10⁴, 4000 reps) and 0.7170 (n = 10⁵), with mean √n b′_n = 0.625 / 0.628 against 0.6366.
- The conditional mean given ζ is 2p(0)|ζ|. That is not linear in ζ, contrary to "mean linear in ζ".

The proof is also only a sketch for n-independent rows ("Lemma Z′'s proof goes through verbatim"). The Donsker property
of {IF(·; u)} in C(K) is asserted, not shown.

*Fix:*
- Centre at F_n(u).
- Assume √n(F_n − F) → δ(u) locally uniformly, with δ continuous.
- Then the limit given ζ is Gaussian with mean (linear in ζ) + δ(ζ).
- Write out the uniform Lemma Z′, or mark (ii) as a sketch.

*Corrected verdict:* (ii) is a sketch for n-independent continuation rows, and REFUTED as stated for blown-up rows.
The corrected statement with the drift δ is OPEN until written out. This also affects:
- 6(a): "second-generation degeneracies are Thm 2(ii)" must be withdrawn.
- Cor 5.2: it cannot be applied to second-generation degenerate scalars. Its own (D) hypothesis already excludes the
  example, since Θ(ϑ) ≈ 2p(0)|ϑ| there, so Cor 5.2 as stated survives. Say so.

**M2. Item 3′ and the "Answer to goal 3" overclaim necessity of (D).** "(D) fails ⇒ the √n CLT fails" (table row 3′)
and "the √n-Gaussian conclusion fails exactly when (D) fails" (§4) are stated as proved. Prop 4.4 proves three
examples, not an implication. The implication is false in general. For example, take a kinked population map
Θ(ϑ) = E sign(Z₁Z₂ + ϑ) read at a scalar with zero CLT variance (ϑ_n ≡ 0). The read is √n-Gaussian although (D)
fails.

*Fix:* "(D) cannot be dropped: in three program examples (log-singular, power-singular, atom) where it fails, the
centred √n-Gaussian conclusion fails." Keep Prop 4.4 PROVED as examples.

**M3. Prop 6.2 refutes a dead-factor event, not (LA) for the normalised statistic, and contradicts T1c Prop 3.1's
refereed analysis.**
- In the example, S = ⟨κ, Δq⟩/n with Δq = q₂ − q₀ = −η(σ₀+σ₁)sign(κ₁−κ₂)P_n|x_{t₀}|.
- ρ₃(S) = S/(n·rms κ·rms Δq) is invariant under scaling of Δq. It equals ±E[κ sign(κ₁−κ₂)]/(rms κ) ≠ 0 whenever
  Δq ≠ 0.
- On the cancel event it is 0/0: the trained factor itself vanishes.
- T1c Prop 3.1(iii) faced exactly this case ("the only failure is the 0/0 event … Adam on its curve and sign with
  executed ε_n > 0 make Δα₂ small but not zero, so that statistic does not fail"). It repaired the program with a
  bias c, so that the factor stays live and uncorrelated on the zero event.
- By the same reasoning, B's Adam statement ("(LA) fails on β₂ = β₁(2+β₁) with probability ½") is wrong for ρ₃. On
  the curve ΔS → 0, but ρ₃ = ±ρ̄ ≠ 0 at every finite n.

What is proved: the score change has an atom of mass ½ at 0 for sign / Lion, P(ΔS₃ = 0) → ½, because the step-1 and
step-2 W_Q updates cancel exactly. This is a liveness failure of the trained factor, which is useful to the engine (it
should report the atom mass, as the synthesis says).

*Fix:* either
- restate 2(b): "the unnormalised score change ΔS₃ is 0 w.p. → ½ (dead trained factor); (LA) for ρ₃ fails only under
  the convention ρ := 0 on Δq = 0, and with any executed ε_n > 0 it holds"; or
- repair the program à la Program G, with a trained component that keeps Δq live and uncorrelated with κ on the
  cancel event, and prove ρ₃ → 0 there.

*Corrected verdict:* "(LA) at every k ≥ 2 REFUTED" becomes "ΔS₃ has an atom ½ at 0 (PROVED); the (LA) refutation for
ρ₃ is OPEN". Adam: "ΔS₃ → 0 w.p. ½ on the curve; ρ₃ ≠ 0". The attention cell's "k ≥ 3: OPEN" for ρ stands.

---

## SHOULD-FIX

**S1. Lean citation is out of date (understated).** The feedback version of Lemma R's law part already exists:
- `TensorEngine.Programs.GenX.resampleGen_law` (`Proofs/Programs/General/X/LawG.lean:461`) takes an abstract
  measurable input map `InMap := (a : ℕ) → (Fin n → Fin a → ℝ) → Fin n → ℝ`, a map of the whole answer array.
- `X/MDefs.lean` instantiates it for NETSOR⊤⁺ moments (`xM`: "so exact resampling is `resampleGen_law`").

So "needs `Fprog` generalised" (§1 and §7) is wrong. What remains for Lean:
- the algebraic identification of the Cholesky / Gram–Schmidt resampled form with the c, d, β regression form;
- initial vectors.

**S2. Hypothesis status in Thm 1, "Gaussian init: for convenience".** Gaussian *matrices* are essential: Lemma R's
exact identity fails otherwise. Only the Gaussianity of the initial vectors is for convenience. Prop 2.2's fix (S3)
uses it too.

**S3. Prop 2.2 has a gap in uniform integrability.** "It converges (Master Theorem with UI of polynomials of
Gaussians), so no positive powers" assumes E Θ_n → Θ̊; convergence in probability does not give it.

*Fix* (Gaussian initial vectors, as in problem §2.1):
- Θ_n − Θ̊ is a polynomial of degree ≤ d (fixed by the program) in Gaussians.
- Hypercontractivity gives ‖X‖₄ ≤ 3^{d/2}‖X‖₂.
- Paley–Zygmund then gives P(|X| ≥ ½‖X‖₂) ≥ (9/16)3^{−2d}.
- So ‖Θ_n − Θ̊‖₂ is bounded (otherwise Θ_n does not → Θ̊ in probability), hence ‖·‖₄ is bounded, hence UI.

With this inserted, the verdict stays PROVED for Gaussian initial vectors. For general ν₀ it is unproved.

**S4. (RS) scope.** (RS) fails whenever an SGD-trained step has a vanishing loss factor, e.g. target = limit output,
such as target 0 under H_sym (the Lean degenerate example's setting). The next forward input is then an O(n^{−½})
perturbation of the previous one, so s̊² = 0 and the input is neither retained nor an exact combination.
- Thm 1, Cor 5.3 and 6(a) therefore do not cover T1b-type degeneracies that sit under SGD-trained matrices.
- Heuristically the s·e term contributes O(1/n) there, so (RS) may be unnecessary. That is consistent with "necessity
  OPEN".
- State the exclusion explicitly.

**S5. Thm 3's coverage list.** "sign / Adam / Lion … with any history" holds only under Prop 4.2's conditions:
- Adam with k ≥ 1 needs two independent innovations, or the sign reduction.
- The multi-kink case ("one kink at a time") is a sketch: B is not C¹ once it contains an upstream kink, and the
  argument needs Gaussian smoothing over the downstream innovation first.

Single-kink programs (Model A sign, relu at one layer) are fully covered. Reword the list to match.

**S6. Prop 4.3's hypothesis excludes its own test (i).** For b = 1 + a², p_{a|b} does not exist. Use instead: p_a
bounded and continuous at 0, E[b | a = t] continuous at 0, with shift 2p_a(0)E[b | a = 0] = 2E[bδ(a)].

**S7. "a.s."** In Lemma Z, Lemma Z′ and Cor 5.3, convergence is a.s. on the row coupling. For the executed program it
is only in probability (equality in law at each n). Reword.

**S8. "AEC holds automatically" (table row 2, §5) is imprecise.** T1b's AEC concerns the family Θ_n(u) on the
executed coupling, with the same W for all u. Thm 2 proves uniform convergence of the *row-system* family, whose
coupling across u differs (the same innovation e is used for every u). That suffices for the in-law conclusion,
because Lemma R applies to the whole program with ζ_n fed back. It does not establish AEC itself.
*Fix:* "AEC is not needed in the row-wise class".

**S9. Lemma UP measurability.** "measurable (sup over a countable dense set suffices, by semicontinuity)": h_m is only
Borel. Use the u.s.c. / l.s.c. envelopes, as in T1b's Lemma UP, or outer integrals.

**S10. Numerical details.**
- Lion constants: E|x| = 0.555979, E x² = 0.394294, η* = 1.96051 (adaptive quadrature). The answer quotes MC values
  0.55587 / 0.39416 / 1.9609.
- The sign-model centring should be the closed form 0.6199571, not the sample 0.6202.
- The attention table needs more than 40 seeds per cell; 1000-seed values are above.
- "Pooled 41/80" is fine but adds nothing beyond the exact symmetry.

---

## OK (no change needed)

- Thm 1′ (Models A, B): instances of Thm 1; covariances reproduced (table above).
- Prop 2.3 (n-dependent constants): correct; uniformity in c is routine.
- Cor 5.2 (½-law): correct as stated. Its (D) requirement excludes M1's example, and σ² > 0 is needed (the Lean
  two-step χ₀ ~ n⁻¹ case).
- Thm 2(i) (first-generation in-law theorem): correct. Lemma R applied to the whole program with ζ_n as fed-back
  scalar reduces the uniformity to a ULLN on iid rows (Lemma UP). NA at the graph implicitly includes nonsingular
  continuation Grams at F(u); state that.
- Prop 6.3 (mixed Adam): correct in law (first generation). Its natural instance is fine.
- Cor 5.3 (Master Theorem without (MB), row-wise, under (RS)): correct, in probability (S7). Gaussian innovations give
  the polynomial envelopes that (MB) supplied.
- §4.5 (Outer OPEN): correctly scoped.

---

## Corrected verdicts

| # | Author | Corrected |
|---|---|---|
| R | PROVED | **PROVED** (Lean: `GenX.resampleGen_law` already covers feedback; S1) |
| Z | PROVED | **PROVED** (a.s. on the row coupling; S7) |
| 1 | PROVED under (S), (RS) | **PROVED** under (S), (RS), Gaussian matrices. Centring Θ̊ in law confirmed numerically (O(1/n) bias, constant −0.25 in A). (RS) excludes SGD steps with χ̊ = 0 (S4) |
| 2.2 | PROVED | **PROVED for Gaussian initial vectors** after the UI fix (S3) |
| 2.3 | PROVED | PROVED |
| 1′ | PROVED | PROVED; numbers reproduced |
| 3 | PROVED under (BL)+(D) | **PROVED** under (BL)+(D). Coverage claims limited to Prop 4.2's conditions; multi-kink case a sketch (S5). Flip-surface variance confirmed (≈ 0.372 vs 0.3704; pathwise 0.3563 rejected) |
| 3′ | PROVED incl. "(D) fails ⇒ CLT fails" | Prop 4.3 / 4.4 **PROVED** as examples; "(D) fails ⇒ √n CLT fails / exactly when" **withdrawn** (M2) |
| 3″ | OPEN | OPEN |
| 2 | PROVED (AEC automatic) | (i) **PROVED** (AEC not needed in the row-wise class, S8). (ii) **sketch for n-independent rows; REFUTED as stated for blown-up rows** (M1) |
| ½ | PROVED | PROVED (first-generation degenerate scalars only; M1) |
| 2(a) | PROVED (row-wise) | **PROVED for first-generation degeneracies** under (RS) (excludes SGD with χ̊ = 0, S4); second-generation OPEN (M1) |
| 2(b) | "(LA) at every k ≥ 2" REFUTED for sign/Lion; Adam fails on curve | **ΔS₃ atom ½ at 0 (dead trained factor) PROVED; (LA) for ρ₃ not refuted (0/0 event; T1c Prop 3.1)**; Adam: ρ₃ ≠ 0 even on the curve (M3). W_Q and W_K both trained: OPEN |
| 2(c) | PROVED | PROVED (first generation) |
| 2(c′) | PROVED | PROVED; numbers reproduced (0.4967 / 0.7343 at n = 10⁵) |
| MB | PROVED under (RS) | PROVED under (RS), in probability (S7) |

## Summary

1. Lemma R is correct at finite n, including transposes and feedback; checked at n = 3–8 with 2·10⁵ reps. The n = 30
   KS test rejects wrong row systems, but only weakly (p = 0.007 for dropped projections).
2. Lemma Z and Thm 1 are correct. The covariances reproduce (A 0.3638 vs 0.3642; B 0.2555 vs 0.2562; B naive 0.2241).
   The centring is Θ̊ with an O(1/n) bias: n·bias ≈ −0.25 at n = 60–4000. The n = 250 mean is that bias.
3. Prop 2.2 needs a uniform-integrability step. Hypercontractivity plus Paley–Zygmund fixes it for Gaussian init.
4. Thm 3's flip-surface covariance is confirmed: 0.372 measured, 0.3704 theory, 0.3563 pathwise rejected.
5. MUST-FIX M1: Thm 2(ii) is false for blown-up (n-dependent) rows. Counterexample: P(b′ > 0) → 0.714, not ½. Second
   generation becomes OPEN, and 6(a) is limited to first generation.
6. MUST-FIX M2: "(D) fails ⇒ CLT fails / exactly when" is unproved. Only the three examples are proved.
7. MUST-FIX M3: the attention k = 3 example gives ΔS₃ ≡ 0 w.p. ½ through a dead trained factor (0/0), which T1c
   Prop 3.1 ruled out as an (LA) failure. Restate, or repair à la Program G. The Adam on-curve claim is wrong for ρ₃.
8. Thm 2(i) (first-generation in-law theorem, row-wise) holds. "AEC automatic" should read "AEC not needed".
9. The Lion window is confirmed: P(c > 0) = 0.497 / 0.734 at n = 10⁵. The author's 0.525 / 0.762 were noise.
10. Lean: `GenX.resampleGen_law` already covers feedback (S1). Other fixes: Gaussian matrices are necessary, (RS)
    excludes SGD with χ̊ = 0, and a.s. becomes in probability.
