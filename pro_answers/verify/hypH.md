# Referee: `hypH-fable.txt` (task 57, Hypothesis H with the first layer trained)

Scripts in `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref_H/`:
`sim.py` (executed net, with all three groups trained), `w1.py` (W1 stress test), `window.py` (W3's window sums) and
`consts.py` (the constants, from the answer's text formulas rather than its script). Every script uses the executed
step: both moments bias-corrected, ε outside the root, and ϑ = (a, u, nA) as checked in `verify/adameta0.md`.

## Re-derivations

- **Duality (L2): correct.** |Δa_i| ≤ λ_t holds because |z| ≤ 1 and h is increasing. Then
  (|a_t| − L_t)₊ ≤ (|a₀| − L₀)₊ and f − t₀ ≤ L m. Under momentum, L_t = L₀ + ηE₃ + Σ η min(c̄, (1+√β₁)ρ_s/ε) needs one
  unwritten line. W1's time average and the pointwise bound q ≤ (1+√β₁)ρ/ε combine only because ρ is nonincreasing (W2):
  the switch to the pointwise bound happens once. If ρ could rise again, the budget saved early could be spent later.
- **Theorem S₀: correct.** I re-derived L1–L5, (★), the pre-phase and its first-exit dichotomy, the anchor (a left
  Riemann sum of a decreasing integrand) and the invariant.
  - The invariant uses log(1 − x) ≥ −λa/L because a ≤ 1, Σλ/L ≤ (1+η) log, and the g-integral in partial fractions
    equals J.
  - **One slip in H_loc:** "f − t₀ ≤ ⟨(az)₊ 1_{|a|≤L}⟩" is false, because ⟨|a| 1_{|a|>L}⟩ > t₀. The fix is
    f − t₀ ≤ ⟨min(|a|, L)|z| 1_{az>0}⟩, after which μ(G_t) ≥ w_t/2 follows as written.
- **W1: correct, every step re-derived.** The steps are V_t ≤ (ε+ŝ)², Jensen on π¹, Σ_{t≥s} π¹β₂^{−(t−s)} ≤ κ₁₂/(1−β₁^{s+1}),
  x ≤ −log(1−x) telescoping, the bias-correction sum β₁/(1−β₁)², and √(T(aT+b)) ≤ √a T + b/(2√a). c̄ = 1.00478 at
  (0.9, 0.999), and C₁₂ checks.
  - Stress test: 8 β pairs × 3 values of ε × 10 sequence families (geometric growth and sawtooth growth included), plus a
    greedy adversary.
  - Worst ratios: Σq²/bound = 0.78, Σq/(c̄T + E₃) = 0.85 and max q/C₁₂ = 1.000. The last is attained at β₁ = 0, where
    C₁₂ = (1−β₂)^{−1/2}.
  - The greedy adversary's mean q is 1.000, so c̄ ≈ 1 is essentially sharp.
- **W2: correct.** The truncated geometric average is at most the full one, so the bias correction is harmless.
- **W3 (checked hardest): correct; the constants are loose.**
  - z_i(ξ)M_i ≥ H(z² − d_i) holds, but only because |z_i(ξ)| ≤ 1. Expanding naively leaves a cross term
    |δ||z(ξ) − z|, so the proof should say this.
  - The sign cases, the bound (Minkowski) s_i ≤ S|z| + e_i and the bound z²/(ε+S|z|+e) ≥ z²/(ε+S|z|) − e/max(ε, S)² check.
  - Jensen holds, since x²/(ε+Sx) has f″ = 2ε²/(ε+Sx)³.
  - The u/A deficits come from P2 through sign(c) = sign(b), sign(p) = sign(a) and sign(x) = sign(u). The Hölder step
    ‖Δφ′‖₄ ≤ (L₂‖Δv‖)^{1/2} checks.
  - **Unstated:** C_b's linear form needs (k+1)ηC₁₂ ≤ 1. The window tail beyond k ≈ 1/(ηC₁₂) has weight β₁^{k/2} and is
    negligible, but it needs a sentence.
  - **Loose constants** (`window.py`): the exact max-over-t window sums are 36 and 38 against D₁ − 1 = 360 and D_w = 380
    at β₁ = 0.9 (the (1−β₁) factor was dropped). Σπ²k² is 2/(1−β₂)² against the answer's 7.68/(1−β₂)².
  - On the trajectory, the per-row inequality with the exact window sums and ξ = θ_{t+1} has **0 violations** in 4 runs,
    at every 100th–2000th step and every row.
- **W4: correct.**
  - Regime 1 checks, J′ included.
  - Regime 2 is simpler than written. ΔF ≥ λm/Γ₁ with m ≥ F/L gives d log L ≤ Γ₁ d log F, so
    L grows by a factor of at most (Ŷ/(Ŷ − ρ₁))^{Γ₁} ≈ 1 + Γ₁ρ₁/Ŷ. The condition ε ≲ F̲_A w̲/Γ₁ is not needed.

## Theorem S and W5

- **ε₀′:** the text's formula 1.5w̲²/ā₂ gives 1.15·10⁻¹¹ against the answer's ≈ 8·10⁻¹². My re-derivation of the crude
  regime-2 A-path, ā₂c̄ε/((1−4ϑ)w̲²) ≤ 1, gives 7.3·10⁻¹².
- **W5 is not needed for the statement.** The regime-2 A-path bound uses only ā₂ and w̲. Neither depends on Ā, and
  nothing feeds Ā back into w̲, σ* or ε₀. So defining Ā := Ā₀ + 2σ* + 2 + ā₂c̄ε/((1−4ϑ)w̲²) closes Theorem S for every
  ε ≤ ε₀.
  - The cost is c = 2^−98.9 at ε = 10⁻⁸ (against 2^−98.4) and 2^−102 at ε = 8·10⁻⁸.
  - So Theorem S is proved for ε ≤ ε₀, given W1–W4. W5 only sharpens constants.
- **ε₀:** the text's formula (ε ≤ σ_A(m̲/2)²/(200Λ₀)) gives **4.5·10⁻⁸**. The answer's 8·10⁻⁸ comes from its script,
  which uses 0.9/(100Λ₀). Either way it covers the engine's documented base ε = 10⁻⁸ (`codegen`; `base_eps` is chosen by
  the user). The cap itself is a free choice, not a limit of the method.

## Constants (`consts.py`, the text's formulas, ϑ = 0.01)

| | S₀ (0,0) | S (0.9, 0.999) | answer |
|---|---|---|---|
| η₀/ε, Y = 1 | 2^−76.5 | 2^−98.4 | 2^−75 / 2^−98 |
| η₀/ε, Y = 10 | 2^−96.7 | 2^−119 | 2^−95 / 2^−120 |
| w̲ | 6.7·10⁻⁴ | 2.0·10⁻⁴ | 6.3·10⁻⁴ / 2.0·10⁻⁴ |
| clock σ* | 1.49·10³ | 5.07·10³ | 1.6·10³ / 5.1·10³ |

- σ_A = 0.0276 and F̲_A = 0.0050/0.0046 check. The width threshold 0.6 log(2/δ)/φ₀² = 2^18.95 checks.
- **The Lean route needs a new operator event.** Lean has only ‖A₀‖ ≤ 8 (`operator_bad_le`). At Ā₀ = 8 and φ₀ = 0.003,
  F̲_A < 0 and the anchor fails. φ₀ = 8·10⁻⁴ restores it at c = 2^−107 (for S) and width 2^22.8. So the existing event
  suffices at a cost of about 9 bits; 2.2 would need a sharp Gaussian operator-norm bound, which Lean lacks.
- **The "today" column:** η₀ ≈ 2^(−5.0·10¹¹) at ε = 10⁻⁸ checks (m* = 2.57·10⁸, log₂α = −60.6). But the width
  comparison mixes values of ε: today's width at ε = 10⁻⁸ is 16/α² = **2^125**, not 2^73.

## Numerics (`sim.py`, own code)

- **All 7 rows reproduce** at their seeds. Step counts agree to within 3. min⟨|z|⟩, min K, the row clocks, the end-of-run
  ‖a‖ₙ and ‖a‖₄ and ‖A‖ match to the printed digits. The fixed-set fraction is 1.00 everywhere.
- **The w column used L₀ = 3, not the text's 3.5** (0.259 = 1/(3 + 0.858)). With L₀ = 3.5 the values are, for example,
  0.229 and 0.0254 → 0.616. w is nondecreasing after clock 0.1 in every run under either choice.
- **Extra runs:**
  - y = −3 (β = (0.9, 0.999)), y = 30 (148k steps), n = 400;
  - β₁ = 0 < β₂ at c = 0.005, β₂ < β₁ = (0.9, 0.5), and c = 10⁻⁴ at ε = 0.1.

  In all of them the fixed-set fraction is 1.00, the L2 slack is ≥ 1.29, and m ≥ 0.38. The max row clock stays
  ≤ σ_S (the S clock), even without ηE₃.
- **Progress ratio** (Δf / (ηρm²/(ε+ρm))):
  - At β = 0 it is ≥ 1.000. It is tight at y = 30, where Jensen is nearly an equality.
  - Under momentum it is 0.05–0.41 at c = 0.2 and 0.005, but 2.33 at c = 10⁻⁴.
  - This is a working negative control: W2's quasi-static condition κ′ ≪ 1−β₂ does real work, as the theory says. Nothing
    here contradicts the theorem, whose c is far smaller.

## Engine value

- **Unchanged: 0 coefficients.** `adam_uniform_in_time` stays in the map's "cited" bucket, and a sibling
  `adam_uniform_in_time_base_eps` would be cited too. It changes no exponent. Its content is the stated assumption behind
  `_HORIZON_ADAM`, now at the base ε, for order-one targets, with u trained.
  - `_HORIZON_ADAM` could quote 2^−98 at Y = 1 (or 2^−107 on Lean's ‖A‖ ≤ 8 event) and must still say "no practical lr".
  - The sibling claim must carry β₁ < β₂ (β₂ > 0 for `fixed_time`), ε ≤ ε₀(Y) and a c that depends on β₂.
- **W1 has standalone value.** It is the time-averaged counterpart of `adam_direction_bound` / `adam_clock_bound` (the
  latter read by `sde.schedule`). The pointwise sup is 7.3 at (0.9, 0.999) and grows like (1−β)^{−1/2} under duration
  rules. The average speed c̄ = √(κ₁₂ℓ₂) stays bounded when 1−β₁ and 1−β₂ shrink together; the transient E₃ ∝ 1/(1−β₂)
  does not. It changes no exponent either, so it also earns 0 coefficients.
- **Rank:** still last among the Lean items (after O6, P0.3, P0.2 and R3). Within task 57:
  1. Lemma 1′, which W2 reuses;
  2. W1 and L2, which are small and in `Core` generality;
  3. Theorem S, after a second referee pass on W3/W4 and statement review. Its size is about `Closure` + `Secant`
     (≈1.5k lines) plus a new init event (m₀, t₀, |f₀| ≤ φ₀), and the claim on top.
- **Theorem F is superseded** (it froze the first layer). Drop its formalisation.

## Verdicts

| Claim | Verdict |
|---|---|
| H, time-indexed form, proved; fixed-set form open | Correct. H_loc is a corollary of the mass bound m_t ≥ w̲, which is what the contraction uses. Fix: the H_loc split. Fixed set: open; 1.00 in 13 runs |
| Duality f − t₀ ≤ L⟨\|z\|⟩ | Correct, and exact in every run. Under momentum it needs the one-line monotone-ρ argument |
| Theorem S₀ | **Correct** (same H_loc fix) |
| Theorem S, proved for ε ≤ 8e-12 | **Correct, and stronger than claimed.** With Ā enlarged by the crude regime-2 path it holds for ε ≤ ε₀ (4.5e-8 by the text's formula) without W5. ε₀′ by formula is 1.15e-11 (7.3e-12 re-derived) |
| W5 | Outline; only improves constants. Needed for nothing in the statement |
| W1, c̄ = 1.0048 | **Correct**; stress test passed; essentially sharp |
| W3 bookkeeping | **Correct.** Add the \|z(ξ)\| ≤ 1 step and the (k+1)ηC₁₂ ≤ 1 truncation. D₁, D_w are 10× loose and the e-sum 3.8× loose. 0 violations on trajectories |
| W2, W4 | Correct; regime 2 is simpler than written |
| Corollaries 1, 3 | Correct given S. Corollary 3 also needs P(𝓔) → 1 for the new event; ‖A₀‖ ≤ 2.2 is not in Lean (8 is) |
| Constants 2^−75 / 2^−98, width 2^19 | Reproduced (2^−76.5 / 2^−98.4, 2^18.95). Today's width at ε = 1e-8 is 2^125, not 2^73 |
| Numerics | All 7 rows reproduce. The w column used L₀ = 3 |
| Engine tie | Right: still 0 coefficients, cited. Rank last among the Lean items; it replaces Theorem F |
