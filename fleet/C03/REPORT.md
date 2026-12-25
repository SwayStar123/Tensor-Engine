# F200-C03 — referee: loss-optimal duration exponent on the separable class

Master bbf02df. Derived from the statement first, then compared with `tensor_engine/sde.py`
(`asserted_duration_exponent`, `_unasserted_duration`) and findings 2026-11-19. No engine edits.
Numerics: `python fleet/C03/check.py` (numpy only; output quoted below). Nothing here was run through the suite.

## Derivation (independent)

R(τ) = F (τD)^-π + G τ (τD)^σ, F, G > 0. dR/dτ = 0 gives τ^(1+ρ) = πF / ((1+σ)G) · D^-ρ, so
τ* = c D^(-ρ/(1+ρ)), T* = τ*D ∝ D^(1/(1+ρ)), R* ∝ D^(-π/(1+ρ)). It is the unique global minimiser iff
**π > 0 and σ > -1** (R → ∞ at both ends). Shift from τ ∝ D^-½: ½ − ρ/(1+ρ) = (1−ρ)/(2(1+ρ)).

lr ↔ τ. With per-step drift η·d and per-step variance η²·v at fixed B: T = η d D, τ = η v / d. T = τD iff d² = v in
D power (the 2m − Γ = h condition as I read it), and then the matched lr (diffusive displacement η√(vD) = Θ(1)) is
exactly τ ∝ D^-½, i.e. η ∝ τ · D^(matched + ½). Hence γ_D = matched + (1−ρ)/(2(1+ρ)). Checked by hand on Adam/SGD
(matched −½, τ ∝ η) and the slow-clock sign step (d ∝ √D, v ∝ D, matched −1, τ = η√D).

## Verdicts

| # | Claim | Verdict |
|---|---|---|
| 1 | minimiser of F(τD)^-π + Gτ(τD)^σ is τ* ∝ D^(-ρ/(1+ρ)) | **CORRECT UNDER ADDED HYPOTHESIS**: π > 0, σ > −1, F, G > 0. ρ ≥ 0 does not imply them. Counterexamples: π = 0 (inf at τ → 0, no minimiser; formula says −σ/(1+σ)); σ ≤ −1 (R decreasing, τ → ∞). |
| 2 | γ_D = matched + (1−ρ)/(2(1+ρ)) | **CORRECT UNDER ADDED HYPOTHESIS**: (1)'s, and γ_D read as the D power of the effective step lr·gain^p/Δ at fixed batch and schedule shape (what the engine asserts), not raw lr. For moving clocks the separation with D-independent f, S is itself a premise: T = τD (exponent algebra) does not deliver it when the memory is Θ(run), where no Markov SDE in T exists. Algebra only there; not simulated. |
| 3 | Adam/SGD: γ_D = −ρ/(1+ρ) | **CORRECT** (−½ + (1−ρ)/(2(1+ρ)) = −ρ/(1+ρ)); same hypotheses as 2. Consistent with the engine's "[−1, 0]". |
| 4 | bracket over ρ ∈ [0, ∞) is matched + (−½, ½] | **CORRECT as algebra** (monotone decreasing, ½ at ρ = 0, → −½). **Imprecise as a statement about optima**: ρ = 0 needs σ = −π ∈ (−1, 0) by (1); on the stated class S = Σ q(1 − e^(−2λT))/4 is nondecreasing and concave, so σ ∈ [0, 1] and ρ > 0: exact power laws realise only the open (−½, ½). Both ends are reached, symmetrically, by non-power laws only (f = 1/log T → 0; f = e^-T → −1, each with log factors). The asymmetric half-open bracket has no content; the engine's closed [−1, 0] in Θ-exponent sense is the better statement. |
| 5 | under two-sided power bounds every minimiser has that D power | **CORRECT UNDER ADDED HYPOTHESIS**: π > 0, σ > −1; bounds c₁T^-π ≤ f ≤ c₂T^-π, d₁T^σ ≤ S ≤ d₂T^σ for T ≥ T₀, **and inf f > 0 on (0, T₀]** (true on the class: f positive, decreasing). Proof: R(τ₀) ≤ (c₂+d₂) D^(-π/(1+ρ)) at τ₀ = D^(-ρ/(1+ρ)); at τ = kτ₀, R ≥ max(c₁k^-π, d₁k^(1+σ)) D^(-π/(1+ρ)), so (c₁/(c₂+d₂))^(1/π) ≤ k ≤ ((c₂+d₂)/d₁)^(1/(1+σ)). Gives Θ, not a constant; existence of a minimiser is separate (lower semicontinuity). Counterexample without the last clause: f vanishing on a bounded T interval gives τ* ∝ D^-1 for any π. |
| 6 | shift = D power of the frontier-mode displacement when σ = 0 | **CORRECT UNDER ADDED HYPOTHESIS** (a definition; none is in the repo at this commit). With frontier mode λ_f = 1/T* and displacement √(R*/λ_f) = √(R*T*) (equivalently the bias displacement √(f(T*)T*)): power (1−π)/(2(1+ρ)), equal to the shift **iff σ = 0** — necessary as well as sufficient. With displacement = the mode's own random walk √(τ*T*) = τ*√D at a D-independent per-mode noise, the equality holds for every σ and is just the definition of "matched". The claim must say which. |

No step is WRONG; every gap is a missing hypothesis or an unstated definition.

## Against the engine

- `_unasserted_duration` says "in [−1, 0] under a constant or floored schedule with noise dominance (−1
  transport-limited, 0 logarithmic loss)": agrees with 3–4 for matched −½. That string is emitted for every joint
  match, including matched −1, where this claim gives [−3/2, −½]. Either the range is of the Adam/SGD form only, or
  it should read matched + [−½, ½]. Not edited (task forbids); worth a todo line.
- Findings 2026-11-19 says "loss or noise-growth power laws do not identify" γ_D. No contradiction: here they do
  only because the separation R = f(T) + τS(T) with D-independent f, S is assumed.

## Numerical check (output of `fleet/C03/check.py`)

- Exact power laws, 7 (π, σ) pairs incl. σ < 0: fitted τ* slope equals −ρ/(1+ρ) to 4 decimals. √(R*T*) slope
  equals the shift for σ = 0 (+0.1667, 0.0000, −0.1667) and not otherwise (π = σ = ½: +0.125 vs 0).
- Missing hypotheses: π = 0 and σ = −1.5 put the argmin on the grid edge; f zero near T = 1 gives slope −1.0000
  against the formula's −0.5.
- Endpoints: f = 1/log(e+T) slope −0.11, f = e^-T slope −0.95 over D = 1e6..1e12 (log-slow approach to 0 and −1).
- Two-sided bounds with prefactors oscillating in [1, 3]: k = τ*D^(ρ/(1+ρ)) stays inside the proved band in all
  three cases (e.g. π = 1, σ = 0: k ∈ [0.55, 4.05], band [0.167, 6]).
- Fixed-spectrum OU with exact f, S (λ_i = i^-a, 2e5 modes): τ* slopes −0.499 / −0.332 / −0.600 / −0.599 against
  −0.500 / −0.333 / −0.600 / −0.600; √(R*T*) slope matches the shift for σ = 0 and misses it for σ = ½ (0.00 vs
  −0.10), where τ*√D matches (−0.10).
