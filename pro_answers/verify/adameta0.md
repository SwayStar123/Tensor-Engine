# Referee: `adameta0-fable.txt` (task 57, Adam at a practical lr)

Scripts: `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref_adam57/`
(`k0.py` quadrature, `lin.py` linear recursions, `net.py`/`one2.py` executed weight-space Adam, `p8.py` today's constants).

## Executed Adam
The answer's step is the shipped one. `calculus.Elementwise` / `Training.adamUpd` compute (m/(1−β₁ᵗ))/(√(w/(1−β₂ᵗ)) + ε_p)
with both moments bias-corrected, ε outside the root and β₂ free. `Update.bias_corr` turns this into `piW`, and
`Adam.upd`/`IsTraj` match the answer's entrywise step. In the answer's ϑ = (a, u, nA) with weights 1/n, 1/n, 1/n² this is
exactly `State`'s norm (`pack`), ψ = `Tanh.G`. ε is the μP base ε (`Cfg.ε`; ε/n, ε/(n√n) cancel the width factors).
My weight-space reimplementation of `AdamMlp.step` reproduces every number in the answer.

## Re-derivations
- **Lemma 1: correct.** H_t ≤ r_t(1+√β)/(1+β^{(t+1)/2}) checks, as do both ratio bounds and the induction order. The
  constant-kernel recursion λ² − (1+β−κ(1−β))λ + β has a double root √β exactly at κ = (1−√β)/(1+√β), so
  "critical damping" is exact. Numerically, constant κ at 1.05× flips sign. Random kernels at 1.3× need not flip, so
  the answer's "the sign flips" holds for constant kernels only.
- **Lemma 2: correct.** The EMA identity, w_{t+1} = 1−β−β/(κ'−1/w), the fixed point w* = (1+ρ*)/κ ≤ 1−β = w₀, the
  monotonicity in w and κ' on κ'w > 1, and existence of ρ* all check. Numerically the ratio is ≤ −ρ* to 1e-9
  (β = 0.5, 0.9). β ∈ {0, 0.5, 0.9} diverges at 1.01κ_c and decays at 0.99κ_c.
- **Theorem A: correct**, with one statement fix. The proof uses B only as a bound on sup_𝔹‖ψ‖. Corollary A uses both
  B ≤ 28 (step) and B ≤ (17/16)√K₀ (confinement), but B := √K₀ + d can reach 29.75 when only ‖G θ₀‖ ≤ 28 is known.
  Fix: state Theorem A for any B ≥ sup_𝔹‖ψ‖ and take B = min(28, (17/16)√K₀).
  - Checked: the secant, the bound |κ_{t,s}| ≤ ηB²/ε, the lower bound (Minkowski in π², ‖σ‖ ≤ d, the truncation sets),
    the path sum and the induction order.
  - A₀ (β₁ = 0) is correct.
- **Theorem C: correct**, with one modulus fix. The ξ_μ differ per input, so the modulus must hold per μ
  (Σ_μ sup_𝔹‖ψ_μ − ψ⁰_μ‖² ≤ d²).
  - Checked: the vector lower-ratio induction, the split, the bound κ₊²(1+√β)²/(1−√β) and the PSD truncation.
- **Lemma 3: correct but trivial**, and only useful with N1. One side remark is garbled: "K vanishes only at a = 0,
  v = 0" should read "only if h = 0 and (a = 0, or x = 0 and Aᵀa = 0)".

## Numbers
- **K₀:** Hermite quadrature (200 points) gives q₁ = 0.394294, q₂ = 0.236450, m₁ = 0.464403, m₂ = 0.636545, so
  **K₀ = 0.783050**. The TP cross term vanishes because E[a·tanh''] = 0. Empirical K₀ at n = 400 is 0.831.
- **η_c(ε = 1):** 2.554 at β₁ = 0 and 48.53 at β₁ = 0.9.
- **Corollary A:** checked.
  - 784 = 28² (`gradient_estimates`).
  - (1−√.9)/(1+√.9) = 0.026334, and /784 gives 3.36e-5 = **2^-14.86**.
  - T² ≤ 65552ζ²/725² = 0.1247ζ² ≤ ζ²/8, and k/K₀ ≥ 0.5244.
  - Confinement constant 4.05 ≤ 4.25; ρ₀ = 2^-46 (ζ² = 2^-14) and 2^-29.5 (ζ² = 1/8).
  - Width thresholds 4/ρ₀² = 2^94 and 2^61. The Hoeffding constant E tanh²(√.3 g) = 0.1973.
- **Today's constants:** recomputed from `Defs.lean`: log₂α = −34.58, m* = 4, log₂M = 140.3, log₂ν = −174.9,
  log₂η₀ = −5312.5, rate 2^-5664, init width 16/α² = 2^73.2. All as claimed.
- **Escape (n = 400, ε = 1, β₂ = .999):**
  - At 1.2η_c, β₁ = 0: |f| goes 0.035 → 0.101 at t = 4 (ρ* = 1.4).
  - At 1.2η_c, β₁ = .9: |f| reaches 16.6.
  - At 0.8η_c, β₁ = .9: |f| reaches 6.92.
  - All of these runs re-converge to |f| ≈ 1e-16. At β₁ = .9 the edge is therefore invisible at real widths: 0.8η_c
    blows up as much as 1.2η_c. The answer says so; the threshold is only asymptotic.
- **Transient amplification A (β = .9):** κ = 3, 4, 5 gives 2, 3, 4.16. κ = 10 and 20 give 63.6 and 4.99e4. 0.8κ_c gives
  **1.52e9** and 0.9κ_c gives 6.6e11. A = 1 for κ ≤ 2 at β ∈ {0, .5, .9, .99, .999}.
- **Order-one table:** reproduced row by row (seed 0, n = 300).
  - Monotone runs. inf K/K₀ is 0.993 / 0.81 / 0.78 / 0.82 / 0.998, and ‖z‖, ‖x‖ never drop below their initial values.
  - sup‖a‖ is 0.99 / 1.56 / 3.31 / 1.54, and sup‖a‖₄ is 1.29 / 1.91 / 3.54 / 1.84.
  - The ε = 1e-2 run needs about 3·10⁴ steps.
  - At η = 4 the run converges with sup|r| = |r₀|, but not monotonically.

## Small-target basin: regression?
Only if it replaced today's claim. It covers a different regime.
- **Today's claim:** order-one targets, the whole nonlinear trajectory, η ≈ 0.
- **Corollary A:** η ∝ ε, but |y| ≤ 2^-47 and a path ≤ R = ζ²/2²² ≈ 2^-36, so it is a stability statement near init.
- **Width thresholds:** 2^94 vs 2^73 changes nothing that matters. Neither is reachable, and the Lean statement is a
  `Tendsto` that does not expose the threshold.

The right shape is the SGD pattern: a second claim (`adam_uniform_in_time_small`) next to the existing one, as
`uniform_in_time` (η ≤ 1/784) sits next to `uniform_in_time_order_one`. The 2^-14.9 vs 2^-5313 comparison is across
different basins and should say so.

## "Constants lost in M and α, not the union bound"
**Right.** `research/uniform_in_time.md` §9 gives η₀ ∝ α²²M⁻³², and the init width comes from Chebyshev on |f₀| ≤ α/4.
The two union bounds cost no exponents:
- `Core.all_time_from_fixed_time` takes a qualitative union over finitely many t < T, with no constants.
- `event_bad_le` sums 5 terms of size O(1/n).

## Engine tie and statement quality
- **What it would verify:** in the claim's one instance (μP tanh MLP, one input, executed bias-corrected Adam, μP
  epsilons, Gaussian init), `solve.derive`'s width exponents read at every step count for 0 < η ≤ c(β₁)ε, uniformly in
  β₂, on |y| ≤ 2^-47.
- **The lr condition:** "η ≤ cε" is correctly a condition on base constants (`Cfg.η`, `Cfg.ε`), width-free.
  - c = (1−√β₁)/(784(1+√β₁)) also depends on this instance's init law, through 28, and on the target basin.
  - It is "practical" only when the base ε is Θ(1) relative to the normalized per-entry gradients. At a base ε of 1e-8
    it forces η of about 1e-13.
  - The answer's own y = 0 escape shows this is forced for any all-time statement: near the target Adam becomes
    ε-dominated. So uniform-in-time is not the reading for η ≫ ε. Say so in `_HORIZON_ADAM`, not "practical lr".
- **The proposed `_HORIZON_ADAM` text** must name:
  - the basin |y| ≤ 2^-47;
  - c at β₁ = 0.9 (2^-14.9) and its (1−β₁)/4 decay as β₁ → 1;
  - that the "fails above 2(1+β₁)/(1−β₁)" clause is y = 0 only, with K₀ = 0.783 a derived Gaussian moment, and an
    unproved sketch.
- **Gap between sufficient and necessary:** η_c/η₀ ≈ 1.4e6 at β₁ = .9 (1443 × B²/K₀). It is Θ(ε) in both directions
  only in ε, not in β₁ or in the constants.

## Verdicts
| Claim | Verdict |
|---|---|
| ε-independent η₀ impossible, η_c formula, K₀ = 0.78305 | Linear core (Lemma 2) proved and numerically confirmed. The nonlinear transfer is a plausible sketch, not a proof. |
| Lemma 1 | Correct. The threshold is exact critical damping. |
| Theorem A / A₀ | Correct. Fix: B is any bound on sup_𝔹‖ψ‖. |
| Corollary A, 2^-14.9 | Correct arithmetic. Needs an Adam init event with ‖b₀‖₄ ≤ 16: in `Event.lean` for SGD, missing from `Adam.InitEvent`, and missing from the §8 plan. Not a regression if added as a variant. |
| Lemma 3 | Correct, trivial. One side remark is wrong. |
| Theorem C | Correct. Fix: per-μ modulus. Conditional on λ_min(Θ⁰) > 0 (not in Lean). |
| §1 heuristics (m = √(1+sup\|r\|/ε)), §7, N1 | Heuristic or open, not checked. N1 is the right next target. |
| Numerics | All reproduced exactly. |

## Formalise now?
**Yes, for Lemma 1, Theorem A and A₀ in `Core` generality, then Corollary A as a new small-target claim.**
- Short and correct, and it replaces the M/α machinery for the small basin.
- Requirements: the restated B, the ‖b₀‖₄ event transported to `netLawD 2`, and the ρ₀/2 output term in the event.
- Statement review: the claim keeps `0 < β₂` (`fixed_time` needs it), even though Theorem A allows β₂ = 0.

**Defer the rest.**
- Lemma 2 alone verifies nothing in the engine without the nonlinear transfer.
- Theorem C needs a Gram event not yet in Lean.
- Lemma 3 waits for N1.
