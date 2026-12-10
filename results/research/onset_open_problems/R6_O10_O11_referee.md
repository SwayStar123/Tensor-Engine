# R6: referee of W10 (O10 falling-step bound and exact leader orders; O11 FB atoms)

Read: CLAUDE.md; W10; spec v2 §0/Task 3/§C; P452 T5 (Thm 1, Cor 1.1/1.2, Lemma 3, Rule R), T5 referee, T3 (Prop 6.2, Ex 6.3) and its referee §6/§8,
T4b (CE1, 3″); engine `cl-p448-interval-upper` (`onset._step_order`, `_eps_at`, `calculus.Kronecker/FALLING_STEP/falling_step_cap`, `solve.eps_readings`),
70e2c84. Nothing executed. Every number below is a hand computation.

## 1. Verdict table

| Item | W10 label | Referee | Note |
|---|---|---|---|
| Thm F(i) \|Q\| ≤ M ε^{−q} | PROVED | **CONFIRMED** | trivial |
| Thm F(ii) vector, matched memory | PROVED | **CONFIRMED** | proof re-done (§3.1); bound not sharp: sharp constant C·K(d,p) (§3.1); wording gaps M1 |
| Thm F(ii) Kronecker/Heinz, e_l+e_r ≥ ½ | PROVED | **CONFIRMED** | MMᵀ ≤ C²L, three lines, peel: all re-done (§3.2) |
| CE-F1 | exact | **CONFIRMED** | n^{½}/2 vs n^{¼}, §3.3 |
| CE-F2 | exact | **CONFIRMED** | 25.25, n/4 vs n^{½}, §3.3; scope: executed default `every = 10` |
| Match with `_step_order` `mu + (eps_at − sized_by)*degree` | "exactly" | **CONFIRMED in orders; NOT in constants** | M1: `falling_step_cap` is the m = 1 constant, false for a ≠ b |
| Thm S (step 2) | PROVED | **CONFIRMED as exponent power; REFUTED as "exact order composes from exponents" at ties** | M2 |
| CE-S | PROVED, exact | **CONFIRMED in structure; model mis-quoted; scope omitted** | S3, S4: needs an atom in the source's law |
| Thm Z | PROVED | **CONFIRMED** | proof re-done; E3 refusal too narrow (S5) |
| CE-Z | OPEN obstruction | **CONFIRMED as "first-order limit data cannot decide"; OVERSTATED as "engine's calculus cannot tell A from B"** | S2 |
| Prop R | PROVED | **CONFIRMED with a correction** | window set for sign / β₁ = 0 is {m}, not "J ≠ ∅" (S6) |
| Prop M1 | PROVED | **CONFIRMED** | |
| Prop M2 (m ≥ 2 no exact order) | status: no exact order derivable | **CONFIRMED** | scalings re-derived §3.6 |
| Spec's "n^{−¼} (CE1)" is a misattribution | | **CONFIRMED** | §3.6 |
| Prop B0 (k = 2) | PROVED | **CONFIRMED** | needs χ̄₀ ≠ 0 stated (S7) |
| Thm B (k = 3 sign, Adam β₂ < 1, (INN)) | PROVED | **CONFIRMED** | for Model F only |
| Prop B3 rank-one exception β₁ = 0, λ = −1 | PROVED | **CONFIRMED**; "descent horizon ⇒ no atom incl. rank-one" **REFUTED as worded** | M4 |
| Prop B4 (type T, FB) | PROVED | **CONDITIONAL**, not PROVED | M3 |
| Adam β₂ > 0 no atom even in (a) | PROVED | **CONFIRMED under (INN) only**; rank-one atoms exist when κ₂ > 1 | S8 |
| Prop B5 Lion arccos(ρ_L)/π, 0.4714 | PROVED | **CONFIRMED formula/number; "positive iff r̂ < 1" REFUTED at r̂ = −1** | S9 |
| Prop B6 | PROVED | **CONFIRMED**; "within O(ε̃)" is "within C·ε̃ for a tight C" | S10 |
| E1–E7 | | E1(ii), E2, E3, E7 need the changes below; E4–E6 sound | §5 |
| Proposed `FALLING_STEP` wording | | **UNSOUND as written** (asserts a check the code lacks; omits C) | M1 |

## 2. MUST-FIX

**M1. The `FALLING_STEP` replacement and the code disagree; the constant is also wrong with momentum.**
(a) The proposed wording says the cap bounds the update "when each momentum entry is also in the damped statistic" and that otherwise only
max_l|h_l|ε^{−q} does. `_step_order` (onset.py ~908) tests neither: it returns `mu + (eps_at − sized_by)*degree` for every falling step.
`Kronecker.every` defaults to 10 and the root is refreshed every `every` steps (calculus.py Kronecker), so (W) fails by default for every
Kronecker step with e_l+e_r > ½. The wording is true only once the engine refuses or reads Thm F(i) for `every` > 1 (W10 E1(i) proposes the check,
nothing implements it). Required: land the check with the wording; until then the wording must say "read at its cap; sound only for every = 1".
(b) The stated cap constant `falling_step_cap(d, p, k)` is the m = 1 supremum. With history, sup over h of N(W+ε)^{−q} is exactly C·(m = 1 supremum),
C² = Σ a_l²/b_l ≥ 1 (Cauchy–Schwarz; = 1 iff a = b). Attained at h_l ∝ a_l/b_l (equality case of Cauchy–Schwarz): N = C²s′, W = C²s′², so Q = C·s(s²+ε)^{−q}, s = C s′.
Executed Shampoo with β₁ ≠ β₂-aligned weights has C > 1 (β₁ = 0.9, β₂ = 0.95, long run: C² = (0.01/0.05)/(1 − 0.81/0.95) = 1.357, C = 1.165). So "the largest step
over the training-scale one is the constant `falling_step_cap`" is false by the factor C_m for any m ≥ 2 with a ≠ b. Orders are unaffected; the constant is.
Corrected statement: sup over histories of |Q_ε| = C_m·K(d,p)·ε^{d/p} with K(d,p) = (−d)^{−d/p}(1−d)^{−(1−d)/p} (K = ½ at d = −1, p = 2), equal to
`falling_step_cap`'s peak constant at C = 1.
(c) Hypothesis missing from Thm F: ε is a constant of the executed transform (not adapted to the window). FALLING_STEP's text "eps = c‖G‖_F² on a flat rank-r gradient"
must be read as a constant fixed at the training scale; state it. If ε_t tracks the current statistic the transform is homogeneous and d is not the stated degree.

**M2. Thm S / E2: exact order at an exponent tie.** T5's own Rule R says conditions are "on the sequence d_n, not its exponent" (d_n = n^{−½}log n has exponent −½ and is super-CLT).
Thm S case (ii) needs lim √n d_n ∈ (0,∞); an exponent tie ord d_n = −½ does not give it (log-inflated d_n, e.g. the CE1 m = 1 source, is case (i): leader n^{−½}log n,
a CLT-sized ε is then in regime (a)). So E2's "exact order = max(ord d_n, −½)" is derivable as a power only when ord d_n ≠ −½; at a tie the leader's exponent is −½ but its
sequence-level size and hence the regime label (b) vs (a) are not derived. Corrected: "exact power max(ord d_n, −½); at ord d_n = −½ the regime label is undetermined unless
√n d_n has a derived limit in (0,∞)". Also E2 must list ‖w‖ > 0, ρ_w ≠ 0 (aligned coefficient; at θ₀ under H_sym this is a first-order fact, not automatic) among the premises.

**M3. O11 scope labels.** The table row "O11 sign/Adam (b) under FB, k = 2, 3: PROVED" is a theorem for Model F (frozen readout, R-free fresh features, W10 §4) at k = 3 under (INN),
plus k = 2 in general. Prop B4 (type T, "FB or fixed") rests on Program G's γ₁ ≠ 0 a.e. in X₁ (T5 Prop 4.4 is itself "CONFIRMED as a conditional on P450's constants",
T5 referee; T3 referee §8.3: never reuse Program G constants under FB). The FB extension is CONDITIONAL on γ₁(X₁, δ) ≠ 0 for a.e. (X₁, δ). (The zero-set step is sound: the equation
X₁ = −κ₂ s₂(X₁) with s₂ = ±1 has at most the two solutions ±κ₂.) E7's acceptance rule ("or type T") inherits this: relabel.

**M4. Prop B3 "descent horizon ⇒ no atom at all, rank-one included" is false as worded.** The rank-one exception needs ĝ₂ = −ĝ₁ (β₁ = 0, equal scale), i.e. r̂₁₂ = −1.
In Model F r̂ = sign(χ̄₀χ̄₁)·r₁₂, so same-sign χ̄ gives r̂ = r₁₂, and r₁₂ = −1 occurs for an odd feature kernel (v(−ξ) = −v(ξ), ξ² = −ξ¹; relu features have K ≥ 0, which is why W10's
example is safe). Counterexample: v odd, ξ² = −ξ¹, χ̄₀ = χ̄₁ < 0, β₁ = 0 (sign or RMSProp), equal scales: ĝ₂ = −ĝ₁ exactly, Q₂ = −Q₁, atom mass 1 at k = 3.
Corrected: "No atom at k = 3 iff not (β₁ = 0 and ĝ₂ = −ĝ₁ a.s.). In Model F with a kernel K_v ≥ 0 (r₁₂ ≥ 0) and one-sign χ̄ there is none, rank-one included."

## 3. Hand re-derivations (what was checked and how)

### 3.1 Thm F(ii), vector
Hölder: |N| = |Σ (a_l b_l^{−1/p})(b_l^{1/p}h_l)| ≤ (Σ a_l^{p′}b_l^{−p′/p})^{1/p′} W^{1/p} = C W^{1/p}. q = (1−d)/p = 1/p − d/p, so (W+ε)^q = (W+ε)^{1/p}(W+ε)^{−d/p} ≥ W^{1/p}ε^{−d/p}
(first factor W+ε ≥ W, second: −d ≥ 0 and W+ε ≥ ε). Hence |Q| ≤ Cε^{d/p}. OK. p = 1 needs p′ = ∞, C = max a_l/b_l (W10 gives only p′ = p/(p−1)): add.
Sharp constant: maximise s(s^p+ε)^{−q}: stationary at s^p = ε/(pq−1) = ε/(−d) (W10 writes ε/(2q−1), true only at p = 2; correct is ε/(−d)). Value ε^{d/p}(−d)^{−1/p}((−d)/(1−d))^q = ε^{d/p}(−d)^{−d/p}(1−d)^{−(1−d)/p}
(q − 1/p = −d/p). At d = −1, p = 2: ½ ✓ (matches CE-F1's n^{½}/2 for ε = n^{−1}).

### 3.2 Matrices
M = Σ a_l G_l; ‖Mᵀu‖ ≤ Σ (a_l/√b_l)‖√b_l G_lᵀu‖ ≤ C(uᵀLu)^{½} ⇒ MMᵀ ≤ C²L ⇒ ‖(L+ε)^{−½}M‖ ≤ C; same for the right with R = Σ b_l G_lᵀG_l (‖Mv‖ ≤ C(vᵀRv)^{½}).
f(z) = A^z X B^{1−z} entire in finite dimension; Re z = 0: ‖A^{it}XB^{1−it}‖ = ‖XB‖ ≤ C (A^{it}, B^{−it} unitary); Re z = 1: ‖A^{1+it}XB^{−it}‖ = ‖AX‖ ≤ C. Three lines: ‖A^θXB^{1−θ}‖ ≤ C.
Need θ/2 ≤ e_l, (1−θ)/2 ≤ e_r, θ ∈ [0,1] ⇔ max(0, 1−2e_r) ≤ min(1, 2e_l) ⇔ e_l + e_r ≥ ½ (e's ≥ 0). Peeling leaves ε^{−(e_l+e_r−½)} = ε^{½−q} = ε^{d/2} ✓ (d = 1 − 2(e_l+e_r)).
Frobenius: ‖Q‖_F ≤ √(rank M)‖Q‖_op needs rank M ≤ m·r exact; "declared flat rank r" with a nonzero tail breaks it. Sound alternative: Σ_{i>r}σ_i(Q)² ≤ ε^{−2q}Σ_{i>r}σ_i(M)² (S11).
The default Shampoo (e_l = e_r = ¼) has d = 0: C·ε⁰, not falling; the falling branch needs e_l + e_r > ½ (non-default).

### 3.3 Counterexamples
CE-F1: m = 1, p = 2, d = −1 ⇒ q = 1, Q = x/(x²+ε), ε = n^{−1}. x = n^{−½}: n^{−½}/(2n^{−1}) = n^{½}/2 = sup (peak x = √ε: 1/(2√ε)) ✓. x̄ = n^{−¼}: n^{−¼}/(n^{−½}+n^{−1}) ~ n^{¼} < n^{½} ✓ (an upper reading is a lower bound).
CE-F2: a = (½,½), b = (1,0), ε = 1, h = (1,M): N = (1+M)/2, W = 1, Q = (1+M)/4; M = 100: 101/4 = 25.25 ✓. Matched b = (½,½): |N| ≤ s (QM–AM), Q ≤ s/(s²+1) ≤ ½; C² = (¼)/(½)·2 = 1, cap 1 ✓. Orders: ε = n^{−1}, h = (n^{−½},1): W = n^{−1}, W+ε = 2n^{−1}, N ≈ ½, Q ≈ n/4 vs cap C ε^{−½} = n^{½} ✓ (exceeded by n^{½}).
Engine caveat on CE-F2's orders: for a falling step `eps_readings` sizes ε at the sizing (training) gradient and returns None unless every reading ≥ it, so ε = n^{−1} with CLT readings is not what the engine runs; the engine-relevant failure is ε at training scale and a later gradient above it (M ≫ 1), where Q = (1+M)/4 ≫ cap still holds ✓. State this: W10's "unless a transient peak exceeds training" is the right engine scope.
With ε sized at the sizing gradient, eps_at = sized_by and the cap is exactly μ (times C_m K): consistent with `falling_step_cap`.

### 3.4 Thm Z, CE-Z
Taylor with ζ_n := √n(a_n − å) tight: remainder O_P(n^{−(j+1)/2}), no O_P(n^{−1}) expansion needed (W10's extra assumption is harmless). q ≢ 0 polynomial, ζ with density on S ⇒ no atom ✓.
CE-Z: s^{(B)} = a_n − (1/n)⟨R, x + c n^{−½}𝟙⟩ with a_n = (1/n)⟨R,x⟩: = −c n^{−½}·(1/n)ΣR_i = −c n^{−1}ζ_R ✓ degree 1. The graph of B contains a constant vector with width exponent −½; the engine's exponent calculus does read that (bias rms n^{−½} times CLT n^{−½} = −1), whereas A is a copy cancellation (`copy_common`). So the engine can tell A from B; only "limits + CLT covariances" cannot (S2).

### 3.5 O11 algebra
Sign k = 3: h(x) = x/(|x|+ε̃) odd, strictly increasing ⇒ h(ĝ₁)+h(ĝ₂) = 0 ⇔ ĝ₁ = −ĝ₂; Var(ĝ₁+ĝ₂) = a²+b²+2ab r̂ = (a−b)² + 2ab(1+r̂) > 0 unless a = b, r̂ = −1 ✓. 0.39688: arccos(0.31831): cos 1.25 = 0.31532, slope −sin 1.25 = −0.949, Δ = −0.00315 ⇒ 1.24685, /π = 0.39688 ✓.
Thm B proof: Q^{(k−1)} = (A+ay)/(√(B+by²)+ε̃), a = (1−β₁)/(1−β₁^{k−1}) > 0, b > 0 for β₂ < 1; limits ±a/√b; analytic when B > 0 (β₂ > 0, past ≠ 0); non-constant analytic ⇒ isolated zeros of Φ(y) = C + Q; (INN) gives a density; Fubini ✓. For β₂ = 0 < β₁ (B = 0) the function is rational on each half-line, ≤ 1 zero each ✓ (W10's class excludes it; the proof covers it).
Rank-one k = 3: Φ = 0 ⇔ 1/(x+ε̃) + N₂/(R₂x+ε̃) = 0 (x = |ĝ₁|, N₂ = a₁+a₂λ, R₂ = √(b₁+b₂λ²)) ⇔ x(R₂+N₂) = −ε̃(1+N₂): one root unless R₂ = 1 and N₂ = −1 ⇒ b₂(λ²−1) = 0 ⇒ λ = −1 ⇒ a₁ = 0 ⇒ β₁ = 0 ✓ (also valid for β₂ = 0).
Adam in (a), fibre: Φ^∞(y) = 1 + (a₁ĝ₁+a₂y)/√(b₁ĝ₁²+b₂y²), b₁ = β₂/(1+β₂) > 0, limits 1 ± κ₂, κ₂ = a₂/√b₂ = √(1+β₂)/(1+β₁) ✓ (0.7441 at (0.9, 0.999)) ⇒ no atom under (INN) ✓.
Lion: c₁′ = β₁(1−β₂) = 0.009, c₂′ = 0.1; ρ_L = 0.009/√(0.009²+0.1²) = 0.009/0.100405 = 0.08964; arccos = π/2 − arcsin(0.0896) = 1.5708 − 0.0897 = 1.4811; /π = 0.4714 ✓.
B6: |x/(x+ε̃) − y/(y+ε̃)| = ε̃|x−y|/((x+ε̃)(y+ε̃)) ≤ ε̃|1/y − 1/x| ✓.

### 3.6 Prop M2 and the n^{−¼} attribution
ψ′ ≈ c x^m: ∫(c²x^{2m}+τ²)^{−½}dx = τ^{1/m−1}c^{−1/m}∫(u^{2m}+1)^{−½}du; converges iff m ≥ 2, log-divergent at m = 1 ✓. E[min(1,τ²/ψ′²)] ≍ τ^{1/m} + τ²·τ^{(1−2m)/m} = τ^{1/m} ✓ (same order: no exact order). τ = n^{−½}: n^{−1/(2m)} ✓.
T4b: CE1 (simple zeros, SiLU) = rate √n/log n, κ = 0.195425, PROVED; the table's row 3″ (ψ = x − sin x, double zeros) is the n^{−¼} case, "upper bound and limit form shown; C ≠ 0 numerical only — not claimed as PROVED" (T4b lines 19, 371–376; T4b 426: "Conjectural: n^{−1/(2m)}"). So "n^{−¼} (CE1)" is a misattribution: the spec merges CE1 (n^{−½}log n) with CE1-power. W10's replacement is right. Note its replacement says "upper bound" for m ≥ 2; T4b shows the upper bound only for that example family, and the engine cannot know m: leave as "possible, not derived".

## 4. SHOULD-FIX

S1. Thm F: state ε constant, bias-corrected weights (Σ b = 1; uncorrected changes C by a factor ≥ 1 in 1 − β₂^m, order-neutral), C_m growth when β₁² ≥ β₂ (p = 2) — long-D axis: C_m is not O(1) as m → ∞ then; the cap holds per step but the constant grows geometrically.
S2. CE-Z wording: "the engine's calculus cannot tell A from B" → "limits and CLT covariances cannot; the traced graph can (bias exponent −½; `copy_common`)". The conjecture "no graph procedure" is then false in the witness family: remove or restrict to graphs whose n^{−½}-scaled terms are not exponent-visible.
S3. CE-S model: W10 changes T3 Ex 6.3 silently. In T3, x = Uξ, so g_q(θ₀) = χ₀⟨x−1,u−ū⟩/n is n^{−½}·N(0,‖ξ‖²v_u), not 0. W10's "exactly 0" and S₃/n = α₂V_n + 2t n^{−½}η_n need x ≡ const (then ⟨y₀−1,u−ū⟩ = 0 exactly). State that model. With T3's x the conclusion survives (variance v_u(‖ξ₃‖²+4t²) > 0).
S4. CE-S also needs: q is stepped at step 2 (q₂ ≠ 0: g_q(θ₁) = χ₁α₁V_n is order 0, undamped), so f at θ₂ gains q₂S₃/n; χ̄₂ on the complement event shifts by q₂α₂V (= 2t² v_u when signs agree). Harmless on {α₂ = 0}; state χ̄₂ ≠ 0 generically on the complement. Scope: CE-S needs an atom in the source's law ({α₂ = 0}), i.e. a source in regime (a) (sign/Lion). In regime (b) α₂ has no atom (Thm B), g_q's leader is then order 0, deterministic: event-valued leaders need an atomic source. Add it; it is the useful half of CE-S.
S5. E3: refuse not only for ∇F ≠ 0, ∇F ⟂ S but whenever q ≡ 0 on S at the first non-vanishing j (e.g. F = (a₁−a₂)a₃ with ζ₁ = ζ₂: j = 2, D²F[ζ,ζ] ≡ 0 on S).
S6. Prop R: the window set is the entries the optimizer reads: all l for Adam β₁ > 0, {m} for sign and β₁ = 0 (T5 Cor 1.2). W10's J(i) := {l : G_l ≠ 0} is right for β₁ > 0 only; for sign, the cell is {i : G_m(ω_i) ≠ 0}.
S7. B0 needs χ̄₀ ≠ 0 (Ex Z's degeneracy): Var ĝ₁ = χ̄₀²σ_R²K_v. State it with `UNIT_LOSS_GRADIENT`.
S8. Adam in (a), rank-one: Φ^∞ = sign ĝ₁·(1 + N₂/R₂); atom iff N₂/R₂ = −1. N₂/R₂ → κ₂ (λ → +∞), → −κ₂ (λ → −∞), > 0 at λ = 0, so by IVT an exceptional λ exists whenever κ₂ > 1 (√(1+β₂) > 1+β₁, e.g. β₁ = 0.1, β₂ = 0.99), a closed null set in (t, δ). W10's "no atom in (a) for any β₂ > 0" holds under (INN) only; add "off the rank-one closed null set".
S9. Prop B5: ρ_L = 1 also at r̂ = −1 with c₁′σ₁ > c₂′σ₂ (then c₁′ĝ₁ + c₂′ĝ₂ = ĝ₁(c₁′ − c₂′σ₂/σ₁) has ĝ₁'s sign; mass 0), and ρ_L = −1 at r̂ = −1, c₂′σ₂ > c₁′σ₁ (mass 1). "Positive iff r̂ < 1" → "iff ρ_L < 1; for |r̂| < 1 always". "at every ε": Lion has no ε; say "independent of ε̃".
S10. B6: "mass arccos(r̂)/π within O(ε̃) of 0" → "for every η > 0 there is C with liminf_{ε̃→0} P(|α₂|/t ≤ Cε̃) ≥ arccos(r̂)/π − η" (the bound has a random coefficient ε̃(1/x + 1/y)).
S11. Frobenius conversion: needs exact rank ≤ r or the tail bound ε^{−q}‖tail of M‖_F; state it (flat declarations have exact rank in `FLAT_GRADIENT_SPECTRUM`?: check; if a tail exists the bound fails).
S12. E1(ii) certificate: d ∈ ℚ_{≤0} (e_l, e_r are Fractions), p ∈ {1,2} with C = max a_l/b_l at p = 1; the matrix case is not a verified-core object (as W10 says): ship the rank-one/entrywise case only.
S13. (INN) at engine level: derive from "ν-a.e. δ ⇒ |r₁₂(δ)| < 1" needs K_v non-degenerate on the data law; the engine cannot check that without a data-law fact. State it as an assumption (stated), not derived.

## 5. Engine consequences E1–E7

- **E1 (Thm F).** Sound in orders for Kronecker with every = 1 and e_l + e_r > ½. Unsound readings remaining: (1) `Kronecker.every > 1`, any other root-refresh or stale-statistic transform: `_step_order` has no (W) test (M1a); (2) the constant in FALLING_STEP (M1b); (3) the `lower` (unaligned) recurrence also reads the cap, which is an upper bound of the update, so a downstream gradient it produces is an upper reading: it must be listed by `unattained_gradients` (W10 says "upper bound otherwise" in §2 but E1 does not state this consequence). Implement: refuse (or Thm F(i) with the history max of upper readings) when (W) fails; plant: a falling step with every > 1 read at the cap is a fault, matched memory is the clean case (W10 §6 item 6 ✓).
- **E2 (Thm S).** Replace by M2. No certificate for later steps: ✓.
- **E3 (Thm Z).** Sound with S5. Refusal remains `EPS_DAMPED_ONSET`.
- **E4 (Prop R).** Sound with S6 (no exponent changes).
- **E5 (M1/M2).** Sound: M2 stays undetermined; M1's regime label inherits c_n's label.
- **E6.** Sound and important; it is the same obstruction as M2 here (log or power inflated sources put a CLT-sized ε in (a)). Add: the tie case of E2.
- **E7.** Sound for Model F k = 3 with (INN) assumed (S13) and one-sign r̂ ≥ 0 or the rank-one check of M4; the "or type T" branch is CONDITIONAL (M3). The rank-one finite check is correct: refuse iff β₁ = 0 and ĝ₂ = −ĝ₁ possible.
- Engine still reading unsoundly after W10: `every` > 1 falling steps; the cap constant with momentum; nothing else found in `_step_order` (the `eps_at is None` falling fall-through is unreachable: `assumptions_for` raises for an undamped falling step).

## 6. Best statements for RESULT.md

**Thm F (falling steps; PROVED).** Q_ε(h) = N(W+ε)^{−q}, N = Σa_l h_l, W = Σ b_l|h_l|^p, q = (1−d)/p, d ≤ 0, ε > 0 constant. (i) |Q| ≤ ε^{−q}max_l|h_l|. (ii) If a_l > 0 ⇒ b_l > 0 then, for every history, |Q| ≤ C ε^{d/p} with C = (Σ a_l^{p′}b_l^{−p′/p})^{1/p′} (p = 1: max a_l/b_l) and the supremum over histories is C·(−d)^{−d/p}(1−d)^{−(1−d)/p}ε^{d/p}. For L, R and p = 2, (L+ε)^{−e_l}M(R+ε)^{−e_r} with e_l, e_r ≥ 0, e_l+e_r ≥ ½: ‖Q‖_op ≤ Cε^{d/2}, d = 1 − 2(e_l+e_r). Without (W) only (i) holds (CE-F2). A reading of the current gradient is no bound (CE-F1).

**Thm S (PROVED).** At the first read of a downstream gradient: exact power max(ord d_n, −½) where ord d_n ≠ −½; at ord d_n = −½ the size is determined by lim √n d_n ∈ [0,∞] (not by exponents), hence regime label and atoms are not derived. Premises: ‖w‖ > 0, ρ_w ≠ 0, √nρ(B,b) tight, (Δ,Z′) with PD covariance at ties.

**CE-S (PROVED).** A downstream scalar whose gradient is n^{−½}-Gaussian on an atomic event of the source ({α₂ = 0}, probability arccos(r₁₂)/π) and order 0 on its complement: no single exact order for a memoryless reader (sign with ε, β₁ = 0 numerator). Needs an atom in the source's law (regime (a)).

**Thm Z (PROVED).** Scalar F(a_n) with first non-vanishing full differential of order j and q ≢ 0 on supp Σ: n^{j/2}s_n ⇒ q(ζ), exact degree j/2. **CE-Z:** limits and CLT covariances do not determine the degree when ∇F ⟂ supp Σ (first-order data); exponent-visible graph terms can.

**Prop R, M1 (PROVED); M2 (status).** As W10 with S6. M2: no exact order for zeros of order ≥ 2; simple zeros n^{−½}log n (T4b CE1); double zeros n^{−¼} is T4b's CE1-power (numerical constant), not CE1.

**O11 (PROVED in Model F; CONDITIONAL for type T under FB).** Fixed ε̃ > 0, fresh batches: sign and Adam (β₂ < 1) have no atom at k = 2 (χ̄₀ ≠ 0) and at k = 3 under (INN) (|r̂₁₂| < 1); rank-one: atom iff β₁ = 0, ĝ₂ = −ĝ₁. Adam β₂ > 0 has no atom in (a) under (INN) either; sign has arccos(r̂)/π in (a); Lion arccos(ρ_L)/π for ρ_L < 1, independent of ε̃. Non-uniform in ε̃ (B6).
