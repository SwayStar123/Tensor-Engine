# Referee report: P452 T2b (T2 items 2–4: signed terms, gated terms, unit Euler steps, gain-1 rows)

Referee scripts: `P452/scripts/ref_t2b/`, each with its output `out_*.txt`. Seeds are 4521 and 4522; everything else is
deterministic.
- `ref_ceA.py`: CE-A symbolic asymptotics, quadrature, and Euler.
- `ref_certs.py`: every certificate re-derived in `Fraction`, independently of `certs.py`, plus a minimax-vs-formula
  assert for γ_D.
- `ref_thm22.py`: random certified sum systems under adversarial U coefficients. `ref_thm22_case14.py` follows up its
  one flag.
- `ref_gain1.py`: Thm 4.2(i) against quadrature, Thm 4.2(v), Thm 4.1 boundaries, Thm 4.4(b).
- `ref_kappa2.py`: c = −2 inside a system.
- `ref_S_F.py`: the (S) counterexample and the F-sign crossing.
- `ref_sqrtlog.py`: an onset strictly inside the window with no sublinear term.

I reran all six author scripts on a scratch copy. Every number quoted in T2b reproduces to the printed digits:
`certs.py` all OK; `cancel_examples.py`; `gain1_superlinear.py`; `gating.py`; `slaving.py`, including 0.684 / 0.646 /
0.620 and 3.956 / 3.986 / 3.996; `sublinear.py`.

## Summary of findings

| # | Location | Tag |
|---|---|---|
| 1 | Thm 2.2, last sentence ("In (S) the same proof bounds …"): false as stated | MUST-FIX |
| 2 | Thm 2.6.1, F-terms counted as "certified growing": Thm 2.2's proof does not apply | MUST-FIX (gap) |
| 3 | T redefined as min_i T_i; per-quantity signed results only lower bounds | SHOULD-FIX |
| 4 | "Window unchanged, including the log factor": Thm 2.2 gives only [n^σ, n^σ log n]; transfer of Θ vs Θ·log not stated | SHOULD-FIX |
| 5 | Thm 4.1 / Summary 8 / §5: "ODE and Euler agree iff c > 0 or −2 ≤ c ≤ 0" is scalar-only; c = −2 inside a system disagrees in exponent | SHOULD-FIX |
| 6 | Summary 8 "log iff the gain-1 pair alone binds" is overgeneralised; Prop 4.7(c) "Only sublinear self-terms do this" is false | SHOULD-FIX |
| 7 | Thm 4.4(c) / Summary 9 / §5: "iff" overclaim, drift hypothesis vs Lemma E, missing ε ≤ ε₁ caveat | SHOULD-FIX |
| 8 | Thm 4.5 gloss "within one step of its forcing reaching Θ(1)"; Corollary (elimination) is a sketch | SHOULD-FIX |
| 9 | Prop 3.3 "signed states" remark and Thm 3.1 "per-pair sets" remark: unproved | SHOULD-FIX |
| 10 | Example 2.3 is also (G1)-certified; the "certificates are alternatives" sentence is wrong for it | SHOULD-FIX |
| 11 | Minor constants, notation, a window detail, Lean names, size of n₀ | SHOULD-FIX (minor) |
| 12 | Lemma 0.1, Thm 2.1, Lemma 0.3, Thm 2.2 main statement, Prop 2.4, CE-A/B/C/D, Prop 2.5, Thm 3.1, Props 3.2–3.4, Thms 4.1–4.5, Props 4.6–4.7 | OK |
| 13 | The T2a gaps (c ≥ 0 off the dual support; Euler no-log upper bound) are **not** inherited | OK |

## MUST-FIX

**1. Thm 2.2, "In (S) the same proof bounds the first time some i with y_i > 0 reaches ε₀."**

The (S) of §0 caps a saturated x_j only from above (|x_j| ≤ K). Step 4 needs x ≥ ŷ with ŷ nondecreasing. Lemma 0.3 needs
u_j ≥ ln a′ − d_j ln n for w_j > 0. Both fail once a saturated coordinate drops.

The theorem allows any dual-feasible y, so the sentence is false. Counterexample (`ref_S_F.py` (a), exact):
- The system is ẋ₁ = x₂, ẋ₂ = 1. Both pairs are P, there are no U-terms, d = (1, 1) and x(0) = (1/n, 1/n).
- y = e₁ is P-dual-feasible, with w = (−1, 1) and value σ̂ = 1. (2, (0, 0)) is an envelope.
- x₂ saturates at t₂ = ε₀ − 1/n. At that time x₁(t₂) = 1/n + t₂/n + t₂²/2 → 1/8 < ε₀; the computed values are 0.135 and
  0.126 at n = 10², 10³.
- In (S), x₂ := 0 afterwards is admissible. Then x₁ is constant and T₁ = ∞. The sentence promises T₁ ≤ C n ln n.

This is the same defect the T2a referee found in its item 7(b).

**Fix.** Either delete the sentence, or add the lower half of (S): after T_j, x_j ≥ κ₀ > 0 with constant sign. Then
replace ŷ_j by min(ŷ_j, κ₀) for saturated j, and the proof goes through. Say that this half is *necessary* (the example
above). Verdict of the main statement (first onset T): unaffected, PROVED.

**2. Thm 2.6.1: "a Theorem 2.2 certificate against the pairs certified growing (P, or F-terms certified by Prop 2.5) … σ_hi = σ_lo".**

The proof is "Theorem 2.2 with P replaced by the certified set". Theorem 2.2's proof uses three things that an F-term
of sign opposite to x_i(0) breaks:
- x_i > 0 throughout, for coherence and for Lemma 0.3's ln x_i;
- the lower bound x_i ≥ (1 − 4η)x_i(0) > (a/2)n^{−d_i}, which every (D) certificate with (Ā − A′)_i > 0 and Lemma 0.3's
  w_i > 0 need;
- monotonicity of ŷ_i.

With s = −1, x_i decreases, crosses 0, and only then grows in |x_i|. Example (`ref_S_F.py` (b), exact):
- The system is ẋ₁ = s n^{−2} (an F-term) and ẋ₂ = |x₁|x₂ (P), with d = (1, 1).
- For s = −1, x₁ crosses 0 at t = n, and (a/2)n^{−1} ≤ x₁ fails on a window of length ≍ n.
- The conclusion still holds there: T₂(s = −1)/T₂(s = +1) = 1.64, 1.48, 1.39, 1.34 at n = 10³, 10⁵, 10⁷, 10⁹, both of
  order n√(2 ln n).

I believe the claim is true. The crossing window has length ≍ n^{e_F − d_i}(…). It is either ≫ the onset time, in which
case x_i never crosses, or it is O(n^{σ̂} polylog). In the second case the (D)-terms that lose their dominator during the
window move the other rows by a relative O(n^{−γ} polylog). But this argument is not written.

**Fix.** Restrict 2.6.1 to P (and F-terms whose sign is known to agree with the seed, which are P), and mark the
wrong-sign F extension OPEN. Or write the crossing argument: restart at the first time after the crossing at which
|x_i| ≥ (a/2)n^{−d_i}, bound the window, and bound the (D)-terms on it as G-type terms. Verdict of 2(b): PROVED for
P-certified sets; the F-extension is a sketch.

## SHOULD-FIX

**3. Notation and per-quantity scope (§0 "T := min_i T_i").**

The problem defines T = max_i T_i and asks for each T_i. T2b silently redefines T as the first onset. Every item-2 upper
bound is therefore for the first onset only.

The per-quantity signed results are:
- lower bounds in (S): Thm 2.1, Lemma 0.1, Thm 4.3;
- the (false) sentence of item 1.

Rename T (e.g. T_first), and state that per-quantity upper bounds with signed or gated terms are OPEN. For positive
systems they are T2a's Thm B, which needs the lower half of (S).

**4. "Is the onset window really unchanged, including the log factor?" (Thm 2.2).**

What is proved: the exponent is unchanged, and c n^{σ*} ≤ T ≤ C n^{σ*} ln n. Whether a system of Θ(n^{σ*}) type stays
log-free, and a log-type system keeps its log, is not stated. Both transfer, by a short comparison that should be added
as a corollary.
- *No log.* x ≥ ŷ, and dŷ ≥ (c₋/4)Σ_Pτ(ŷ) is a cooperative inequality. By a Gronwall comparison (exponents in
  {0} ∪ [1, ∞)), ŷ dominates the P-system with coefficient c₋/4 started from ŷ(0) ≥ (a/2)n^{−d}. So T ≤ T_P. If the
  P-system meets the no-log criterion (T2a Prop A.2 / Prop 1.3), T = Θ(n^{σ*}).
- *Log.* ẋ_i ≤ (3c₊/2)Σ_Pτ(x) + |g_i|x_i + |f_i|. Hence x ≤ z̄, where z̄ solves the P-system with coefficient
  ≤ 2c₊e^{pη} and seed (1 + 2η)x(0). A Thm 4.3 certificate for the P-system then bounds T from below.

Thm 4.3 cannot be applied to the full system directly. A G0-certified forcing term in row i violates (2), because
A′_ii = 0.

My independent check supports the exponent statement (`ref_thm22.py`, 25 random certified 2-quantity systems):
- U coefficients are −c₊, +c₊ and c₊ sin(5 ln(1 + t)), the coherent ones random in [½, 2], and n = 10³ and 10⁷.
- σ*_P = σ*_all in 25/25 cases.
- In 24/25 every two-point slope lies in [σ* − 0.08, σ* + 0.2], and min_t x_i/x_i(0) ≥ 0.98.
- The flag (case 14) has a G0 margin γ ≤ 1/8. With the adversarial sign, x₁ collapses at n = 10³ and 10⁷ but survives
  at n = 10¹⁰ (min ratio 0.67) and 10¹⁵ (0.93). The local slope there is 1.366 against σ* = 11/8
  (`ref_thm22_case14.py`).

So it is a finite-n effect, but n₀ grows like exp(C/γ). The engine should report the margin γ with the certificate.

**5. Thm 4.1, Summary 8, §5: ODE/Euler agreement at the boundary c = −2.**

For the isolated scalar row, Thm 4.1 is correct:
- c = −2 gives |x_k| = |x₀| and T = ∞, as the ODE does.
- c ∈ (−2, −1) gives sign oscillation with |m| < 1 and T = ∞, as the ODE does. `ref_gain1.py`: max|x| = 1.0e−3, 5e−4,
  9e−4 for c = −2, −1.5, −1.9 from x₀ = 10⁻³.
- c > 0: both are finite, but the constants differ by c/ln(1 + c). Say "agree on finite vs infinite onset".

Inside a system, c = −2 with a constant multiplier already disagrees in exponent. Take slaving.py's system at κ = 2
exactly, x(0) = (n^{−g}, n^{−1}) (`ref_kappa2.py`):

| g | Euler slope | ODE slope |
|---|---|---|
| 2 | 0.999 (T/n → 2) | 1.000 (T/n → 4) |
| ½ | 0.496 | 1.002 |
| ¼ | 0.272 | 0.529 |

The mechanism is a parametric resonance. At |m| = 1 the alternating component E_k is not forgotten and grows at relative
rate F/2. So the seed of x₁ is never slaved away.

Prop 4.6 already lists κ* = 2 as undetermined, which is consistent. But "−2 ≤ c ≤ 0" in the Summary 8 headline, and
"otherwise ODE and Euler agree in exponent" in §5, read as engine rules that include |m| = 1. **Fix:**
- restrict Summary 8 to the isolated scalar row;
- in §5 write "|m| = 1: undetermined (Prop 4.6)" before "otherwise";
- add this example to Prop 4.6. It needs no n-dependent multiplier and no tailored forcing.

c ∈ (−2, −1) inside a system is fine: Thm 4.5 makes Euler slave sign-free, and the ODE slaves when its forcing is
coherent.

**6. "Log present iff the gain-1 pair alone binds" (Summary 8) and Prop 4.7(c).**
- Thm 4.2's "log iff e < e₂ + (p − 1)d" is correct for the one-row model ax + bx^p. Closed form vs quadrature agrees to
  3e−17 over 30 random draws (`ref_gain1.py`); cases (ii)–(iv) reproduce.
- As a general statement it is false in the "only if" direction. R2-G Ex (c) (A = [[0,2],[1,1]]) has T/(n ln n) → 9 and
  no gain-1 term (A^{(m)} ≠ e_i).
- The general picture is: Thm 4.3 (sufficient for a log) and Prop 1.3 (sufficient for no log), with a gap between them.
  Scope the summary line to Thm 4.2.
- Prop 4.7(c), "Only sublinear self-terms (A_ii < 1, e = 0) do this", is unproved and false in its natural reading.
  - Counterexample: x₁ += n⁻², x₂ += x₁x₂, x(0) = (1/n, 1/n), with exponents in {0, 1}, σ* = 1 (`ref_sqrtlog.py`).
  - Euler gives T_E/(n√(2 ln n)) = 0.718, 0.757, 0.783, 0.803 at n = 10³…10⁶. Exactly,
    T = n(√(1 + 2 ln(ε₀n)) − 1)(1 + o(1)), which is strictly inside [n, n ln n]; the ODE does the same.
  - Delete the sentence. The window's interior is reachable without sublinear terms, which also bears on item 1's
    "polylog window" question.

**7. Thm 4.4(c), Summary 9, §5 (½ ln n/ln r).**

The theorem is correct. I checked the proof: ρ₀ = (3r + 1)/4 − a_n, Σ|F_l|/|x_l| → 0, and Σb|x_l|^q = O(1). Three
wording or hypothesis issues remain.
- (a) "(c) is R2-F Thm 2.1 (Lemma E) with forcing added". Lemma E's drift is b·Σ_{s≤t}|x_s| (cumulative; it carries the
  NTK drift κ_n(θ_t) − κ_n(θ₀)), not b|x_k|^q. The proof works for the cumulative form too, because geometric growth
  gives Σ_{s≤k}|x_s| ≤ C|x_k|. Add that form, or drop the "is R2-F" claim.
- (b) Summary 9's "iff" is an overclaim. The proof is sufficiency plus examples showing that each hypothesis cannot
  simply be dropped. Forcing above the seed whose effective seed S_∞ cancels down to ≍ n^{−½} also gives ½ ln n/ln r.
  "The ODE decays" as a necessity argument holds only for m < −1. For c > 0 the ODE gives ½ ln n/c.
- (c) §5's "T_i = ln(1/|S_∞|)/ln r + O(1)" drops the threshold restriction ε ≤ ε₁. That restriction is needed whenever m
  depends on the state, and P450's catapult data (26/30 runs never reach ε = 0.3) shows it is real. Thm 4.4(b) has
  m_k ≡ m.

Consistency with the given "Gain-1 components": OK. The ½ ln n/ln r law for networks is used only through the model
assumption stated in §5, and "κ* < 2: no onset" (no forcing) agrees with Thm 4.5.

**8. Thm 4.5.**
- (a), (b) and (a′), (b′) are correct.
- The gloss "row i reaches onset within one step of its forcing reaching Θ(1)" overclaims. Counterexample: F_k ≡ ε₀
  (a saturated partner) and m = −½ give x_k → ε₀/1.5 < ε₀, so T_i = ∞ while the forcing is Θ(1). Keep the precise pair
  of bounds: thresholds (1 − q)ε₀ and (1 + q)ε₀.
- The Corollary (elimination) is a sketch. The reduced system contains max_{l<k}|F_l| and an alternate-step lower bound,
  so it is not of §0 form. Thm 3.1(b) needs c ≥ 0 and monotone x in every reading row.
- "The exponent (1) is proved by the corollary" holds for the slaving.py example: Δx₂ = x₁² ≥ 0 and x₂ is monotone.
  Label the general corollary a sketch.

**9. Unproved remarks in §3.**
- Prop 3.3 "Signed states … density ½, Thm 3.1(b)": Thm 3.1(b) assumes c ∈ [0, c₊] and nondecreasing positive x, and a
  sign-flipping Euler row has neither.
- Thm 3.1 hypothesis status, "per-pair sets give T between the two cases": with different zero-density sets per pair,
  (b) does not apply and nothing is proved.

Mark both as remarks or conjectures.

**10. Example 2.3 and "Certificates are alternatives … Example 2.3 needs (D) with w ≠ 0".**

With the same envelope (2, (0, −5)), A′ − e₁ = (0, 2) and γ_G1 = 0 − 2 + 10 = 8 > 0 (`ref_certs.py`). So (G1) certifies
Example 2.3 too. It needs w ≠ 0, not (D). The statement "(D) holds only for w ≠ 0" (Prop 2.4(iii)) is correct.

**11. Minor.**
- Step 3 of Thm 2.2: e^{−2η}(1 − 3η) ≥ 1 − 4η is false; (1 − 2η)(1 − 3η) = 1 − 5η + 6η². Use (1 − 6η). It changes
  nothing.
- Thm 3.1(e) uses disjoint windows, while (b) needs every sliding window. Use windows of 2L with θ = p/4.
- Thm 4.2(v), "(ii)–(iv) hold verbatim": only to leading order. The O(n^e) remainder in (ii) is not transferred by
  T_E/T_ODE → 1.
- Thm 4.3, "with the item-1 upper bound: T = Θ(n^{σ*} log n)": this needs item 1's hypothesis 0 ≤ c ≤ c₊ for all pairs
  (T2a MUST-FIX 1), or Thm 2.2.
- Thm 3.1(c) for σ* = 0: (c n^{σ*}/c₂)^{1/β} may fall outside t ≥ 1, where the bound on N is assumed.
- Thm 4.4 and Thm 4.5 numerics write the slaving.py system as "x₁′ = (1−κ)x₁ + x₂, x₂′ = x₂ + x₁²" with ′ meaning the
  next iterate. In the model's notation (x_{k+1} = x_k + RHS) it is Δx₁ = −κx₁ + x₂, Δx₂ = x₁². As written, x₂ would
  double every step.
- Lean: `Real.geom_mean_le_arith_mean_weighted` (in `Proofs/Programs/OuterRate/Sampling.lean`) and
  `convexOn_exp.map_sum_le` (in `Proofs/Compression.lean`) are confirmed in the repository. `convexOn_of_deriv2_nonneg`
  and `Mathlib/Analysis/ODE/Gronwall.lean` could not be checked: Mathlib is not checked out here. Flag them as unchecked.

## OK (checked)

**12. Correct as stated.**
- **Lemma 0.1 (envelope), ODE and Euler, any signs.** The product estimate with |x|^A (this settles T2a item 10's
  convention), the strict bounds and first exit, and the Euler induction are right.
- **Thm 2.1.** w = −δ, s = σ from an all-pairs primal gives an envelope with Z = ∅, so T ≥ c n^{σ*_all} for every sign
  pattern, ODE and Euler. It is sharp up to log through the all-coherent selection, which is admissible when signs are
  unknown.
- **Lemma 0.3.**
  - The weights y_im (summing to 1) and y_i ≥ y_im are right.
  - Jensen for exp (ODE) and for v ↦ ln(1 + e^v) (Euler) is right.
  - The bound wᵀu ≥ Σw⁺ ln a′ − Σd_jw_j⁺ ln n uses u_j < 0 for w_j < 0 and monotonicity for w_j > 0.
  - The step count is right.
- **Thm 2.2 main statement.** Checked:
  - (D) is exactly the bound on Q(w); the exponents are right, and `ref_certs.py` asserts formula = minimax at every grid
    λ.
  - The (G1) and (G0) integrals over H = c n^{s̄} are right.
  - Variation of constants, ODE and Euler (Π(1 + g) ∈ [e^{−2η}, e^η]), is right.
  - ŷ is nondecreasing with dŷ ≥ (c₋/4)Σ_Pτ(ŷ); Lemma 0.3 then gives T ≤ C n^{σ̂} ln n < H.
  - σ*_P = σ*_all holds by the selection-plus-bootstrap argument, and by the LP-only argument when (D) holds on the box.
  - Positivity: x ≥ ŷ > 0.
  - The hypothesis-status examples (P_i ≠ ∅, γ = 0, merged same-monomial terms) are right.
- **Prop 2.4.**
  - (i): the bilinear minimax on simplex × box is right, and min_v gives exactly γ_D.
  - (ii): the 1-D barrier construction is right: c_U = −c₊χ(x), RHS > 0 on (0, x̄/2], RHS < 0 on [x̄, 2x̄], and the sup
    argument holds. The Euler caveat is correctly not claimed.
  - (iii): CE-B fails (D) at the lower corner (−5/2 > −3) for every w. For s̄ > ½ every envelope has w₁ = 0, and
    γ_G1 = 3/2 − s̄ > 0 (`ref_certs.py`). T ≍ n^{½} for every admissible u.
  - In 1-D, (G1)/(G0) can never hold when (D) fails on the box. For a single P term I checked that e′ > s̄ > σ*_P
    excludes the U-term winning at v = −d, so (ii) and Thm 2.2 do not conflict.
- **CE-A (derived independently).**
  - ζ = 1: T = n^{3/2}[atan(ε₀n^{3/2}) − atan(n^{½})]. Sympy gives T = n − 1/ε₀ − 1/3 + 1/(5n) + O(n⁻²). Quadrature
    matches the closed form to 15 digits at ε₀ = ½ and 0.3 (`ref_ceA.py`).
  - ζ = 0: T = (ε₀ − 1/n)n³ exactly.
  - ζ = −1: x = n^{−3/2}coth(n^{−3/2}t + arcoth n^{½}) ↓ n^{−3/2}, so T = ∞.
  - Euler, ζ = 1: 1/x_{k+1} = 1/x_k − 1 + x_k/(1 + x_k), so T_E = n + ln n + O(1). The lag is T_E − T_ODE − ln n =
    −0.27, −0.57, −0.88, −0.18, −0.48 for n = 10²…10⁶ (integer effects); "O(log n) lag" is right and the sharp form is
    ln n + O(1).
  - Euler, ζ = 0: ⌈(ε₀ − 1/n)n³⌉ exactly, checked in Fraction at n = 10, 20, 30.
  - Euler, ζ = −1: g is increasing on [0, ½] with fixed point n^{−3/2}, and x·n^{3/2} = 1.00000000 after 2·10⁶ steps.
  - Exponents 1, 3, ∞: confirmed.
- **CE-C, CE-D.** Both closed forms are right. CE-C's T₁ is a per-quantity statement in (S) with x₂ constant, as
  labelled. In CE-D, S_∞ = 0 is the only way to stop.
- **Prop 2.5.** The one-line integration is right. The checkable 𝒳 correctly needs no lower bound on x_i, but it does
  need lower bounds on the other x_j (implicit in "while x ∈ 𝒳").
- **Thm 3.1.**
  - (a), (b): L cancels for σ* > 0, and T ≤ C L ln n for σ* = 0.
  - (c): the time change is exact. The pushforward of 1_K dt under N is Lebesgue (N′ = 1_K a.e.), and ĉ is the
    disintegrated average of c̃ ∈ [c₋, c₊]. The exponent is σ*/β with window factor (ln n)^{1/β}.
  - (d), (e): Hoeffding exponent p²L/2 and the union bound are right (fix the window detail in item 11).
  - `gating.py` reproduces.
- **Prop 3.2.** (i) holds given Thm 2.2's steps. (ii): the x^{1−p} identity and positivity (p > 1) are right. (iii) is
  correctly OPEN.
- **Prop 3.3** (i)–(iii) and both exact examples: the gate stays open via (x₁ − x₂)′ ≥ c₀n⁻² − n⁻⁵, and the gate
  closed forever gives T = T₂ = (ε₀ − n⁻²)n⁵.
- **Prop 3.4** (i)–(iii).
- **Thm 4.2.**
  - (i): d/dx of the bracket is 1/(ax + bx^p).
  - (ii)–(iv): expansions re-derived, giving (n^e/(cq))ln(1 + c/c₂) at κ = d.
  - (v): f(λx) ≤ λ^pf(x), and one step covers ODE time ≥ (1 + r_k)^{−p}. T_E/T_ODE = 1.0010→1.0000, 1.025→1.0003 and
    1.098→1.0023 on three settings (`ref_gain1.py`).
  - (vi): Σbx_k^q = O(1).
- **Thm 4.3.**
  - The bound |RHS_i| ≤ (C_i + o(1))n^{−σ}|x_i| uses |x_i| ≤ n^{−κ} and A_ii ≥ 1. The other rows bootstrap with w_i = −κ.
  - Ex (c): conditions (1) and (2) hold at s̄ = 1 + t with κ = (1 + s̄)/2. The coefficient is d₂ − κ = 179/20, 1799/200,
    17999/2000 → 9, R2-G's exact limit (`ref_certs.py`).
- **Thm 4.4 (a)–(c).** (a) and (b) are exact algebra. Effective seed: F_k = n^{−0.3}cos k, m = −1.5 gives T = 9 and 15
  against ln(ε₀/|S_∞|)/ln r = 8.0 and 14.2 (`ref_gain1.py`).
- **Prop 4.6** (i)–(iv): the closed forms are verified.
- **Prop 4.7.**
  - (a): the monotone Euler map gives T_ODE ≤ T_E.
  - (b): it **includes** the discrete blow-up phase. The L_{k+1} ≥ L_k(1 + hc₋L_k)^{1/ᾱ} argument is right:
    (Aα)_i = α_i + 1 for every row, (1 + x)^{1/ᾱ} ≥ 1 + x/(2ᾱ′) on [0, 1], and 1/(1 + u) ≤ 1 − u/2.
  - (c): log₂ ln n + O(1) is right; `sublinear.py` reproduces.

**13. T2a gaps are not inherited.**
- Every pair in Lemma 0.3's applications has c ≥ 0:
  - Thm 2.2: P pairs are coherent, and every U pair is certified.
  - Thm 3.1: c ∈ [0, c₊].
  - Prop 3.4(i): all-coherent patterns.
  - Prop 4.7: c ≥ c₋ for every row.

  So T2a MUST-FIX 1 does not arise. The one place that leans on item 1's bound with unstated sign hypotheses is Thm 4.3's
  closing sentence (item 11).
- The unit-Euler no-log upper bound (T2a MUST-FIX 2) is proved here with exactly the missing discrete blow-up lemma
  (Prop 4.7(b), step 5).
- The |x|^A convention settles T2a item 10.

## Corrected verdicts

| Claim | Verdict |
|---|---|
| Thm 2.1: T ≥ c n^{σ*_all}, every sign pattern, ODE and unit Euler; (S) per-quantity lower bound | **PROVED** |
| Thm 2.2 (D)/(G1)/(G0) ⇒ σ*_P = σ*_all, c n^{σ*} ≤ T_first ≤ C n^{σ*} ln n, ODE and Euler | **PROVED** (first onset). The "(S)" sentence is **REFUTED** as stated (MUST-FIX 1); true with the lower half of (S) |
| Log / no-log type unchanged under the certificates | not stated; true by comparison (SHOULD-FIX 4, proof supplied) |
| Prop 2.4 (i) minimax, (ii) 1-D necessity (ODE) | **PROVED** |
| Prop 2.4 (iii) exact multi-D condition | **OPEN** (as stated) |
| Prop 2.5 | **PROVED** (conditional on 𝒳) |
| Thm 2.6: σ_lo exact; σ_hi = ∞ admissible without certificates; sign-free mechanisms | **PROVED**, except 2.6.1 with wrong-sign F-terms: **sketch** (MUST-FIX 2; believed true) |
| CE-A (ζ = 1: n − (1/ε₀ + 1/3) + O(1/n); ζ = 0: (ε₀ − 1/n)n³; ζ = −1: ∞; Euler analogues; Euler lag = ln n + O(1)) | **PROVED** |
| CE-B, CE-C, CE-D, Example 2.3 | **PROVED** (Example 2.3 is also (G1)-certified) |
| Thm 3.1 (a)–(e): uniform density, common gate N ≍ t^β ⇒ σ*/β, finite K, iid atoms | **PROVED** (window detail in (e)) |
| Props 3.2 (i)(ii), 3.3 (i)–(iii), 3.4 | **PROVED**; 3.2(iii) **OPEN**; the "signed states" and "per-pair sets" remarks are unproved |
| Thm 4.1 (scalar): ODE/Euler agree on finite vs infinite onset iff c > 0 or −2 ≤ c ≤ 0 | **PROVED** for the isolated row; **false inside a system at c = −2** (exponents ½ vs 1, `ref_kappa2.py`) |
| Thm 4.2 (log iff e < e₂ + (p−1)d, exact coefficients; Euler e > 0 ratio → 1; e = 0) | **PROVED** (one-row model). The general "log iff gain-1 alone binds" is **REFUTED** (Ex (c)) |
| Thm 4.3 (rational log certificate; Ex (c) constant 9) | **PROVED** |
| Thm 4.4 (a)(b)(c), ½ ln n/ln r with effective seed | **PROVED** (sufficiency; "iff" overclaimed; add the ε ≤ ε₁ caveat to §5) |
| Thm 4.5 (a)(b)(a′)(b′): κ* < 2 slaves the row | **PROVED**; "onset within one step of forcing Θ(1)" overclaimed; the elimination Corollary is a **sketch** |
| Prop 4.6: κ* = 2 undetermined | **PROVED** (strengthen with the constant-m example) |
| Prop 4.7 (a), (b) Euler no-log, (c) log log n | **PROVED**; "Only sublinear self-terms do this" **REFUTED** (`ref_sqrtlog.py`: T ≍ n√(ln n), exponents in {0, 1}) |

## 10-line summary
1. All author numerics reproduce. CE-A is re-derived symbolically: T = n − 1/ε₀ − 1/3 + 1/(5n) + …, and the Euler lag is ln n + O(1).
2. Thm 2.1 (σ_lo for every sign pattern, ODE and Euler) and Lemma 0.1 are correct.
3. Thm 2.2's main statement is correct: σ*_P = σ*_all and the window holds for first onset. 25 random certified systems with adversarial U: 24 clean, 1 finite-n (γ = 1/8, clean by n = 10¹⁰).
4. MUST-FIX: Thm 2.2's "(S)" sentence is false (exact counterexample: de-saturation freezes the support). It needs the lower half of (S).
5. MUST-FIX: Thm 2.6.1 with wrong-sign F-terms uses Thm 2.2's proof where x_i crosses 0. Believed true, but the argument is missing.
6. Prop 2.4 (minimax; 1-D necessity) and CE-B ((G1), no (D)) are correct. Example 2.3 is also (G1)-certified.
7. The item 3 gating results are correct: uniform density, exact time change σ*/β, iid atoms, static atoms, cones. Two remarks are unproved.
8. Thm 4.1 is right for the scalar row. At c = −2 inside a system, Euler and ODE exponents differ (½ vs 1), so the summary's "−2 ≤ c ≤ 0" must be scoped.
9. Thm 4.2's log criterion is one-row only. "Log iff gain-1 binds" fails in general (Ex (c)), and "only sublinear terms land inside the window" fails (n√ln n).
10. Thm 4.4 (½ ln n/ln r; "iff" overclaimed), Thm 4.5 (gloss overclaimed) and Prop 4.6 hold. The T2a gaps (c ≥ 0 everywhere; Euler blow-up) are not inherited.
