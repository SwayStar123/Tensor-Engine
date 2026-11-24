## Referee report on S2 (shared-lr weight w_g)

All files are in `<scratch>/work3/REF_S2/`:
- Scripts: `t1_cubic.py`, `pairb.py`, `lincell.py`, `lincell_an.py`, `drift_check.py`, `numA.py`, `burst.py`
- Logs: a matching `.out` for each.

Everything used numpy, one thread, one process at a time. I made no repo edits.

### Verdicts

| Claim | Verdict | My numbers beside theirs |
|---|---|---|
| T1 (shift = −Σ w_g δ_g) | CONFIRMED as a statement about the continuous argmin | Random cubic+quartic F, G = 3, 20 functions, ∇F ≠ 0 but 1ᵀ∇F = 0. Median error / \|δ\|² = 0.093, 0.095, 0.106, 0.100, 0.098 at \|δ\| = 0.4 … 0.025. So the remainder is O(\|δ\|²). |
| T1 under a grid-tuned base lr | CORRECTED | The premise 1ᵀ∇F = 0 holds at the true optimum s₀, so w and the shift Δ = −wδ are unaffected by the grid. If the transferred point is s₀ + e, with \|e\| up to h/2 = 0.25 octave, the target error is Δ − e. The excess regret is then c(½Δ² − eΔ), which is first order in Δ. At Δ = ±τ, e = 0.25 it ranges from −0.017c to +0.024c, against ½cΔ² = 0.0034c. Separately, the gate reads a cubic-interpolant argmin whose grid-phase bias moves as the optimum moves; that bias is not bounded here (open). |
| T2 (costs) | CONFIRMED (both formulas re-derived) | Regret error / \|δ\|³ ≈ 0.08–0.11; retuned-cost error / \|δ\|³ ≈ 0.07–0.11. The correction that the prompt's formula needs the gᵀδ term is right. ½cw²δ² is the regret only when the exact proxy optimum is transferred (see the grid row). |
| T3 (range of w) | CONFIRMED, one gloss corrected | Cauchy–Schwarz bound, entrywise bound and the PD counterexample (−½, 3/2) all check. A family [[1,−k],[−k,k²+ε]] shows w is unbounded even under PD. Wrong gloss: "negative ⇔ under-stepped". Negative w needs only the concave part of the group's own curve, which can be on either side of its own minimum. |
| T4 (one-step greedy formula) | CONFIRMED as algebra; it fails as a predictor, as the author says | Derivation: c = A, w = 2κ − α. |
| T5 (rate-additive class) | CONFIRMED (re-derived) | Σ_g ∂ρ_gk/∂θ_g' = 0, so (H1)_g = Σ_k ρ_gk h_k. Holds for SGD only. |
| T1′ (meaning of mis-scaling) | CORRECTED | See section A. |
| Demo table arithmetic | CONFIRMED | Recomputed to 4 digits. The gate's least-squares slope (a = (−.3, −.1, .1, .3)) is within 0.001 of their "secant" in every row: 0.0299 / 0.0672 / 0.1530 / 0.3836 for h = 40 / 100 / 300 / 2600. Sup of the per-doubling factor is 0.5, so the bound is 2τ = 0.166. |
| "\|w_g\| ≤ 0.166 safe at any fan" | CORRECTED | First order only. δ_g(2048) = −0.46 / −0.86 / −1.15 / −1.5 at h = 300 / 1000 / 2600 / ∞. In the lin toy, the shift per unit δ at \|δ\| = 1 exceeds the first-order w by 24% (W: 0.336 against 0.270). Also needs w_g width-stable and every other channel zero. |
| Sign: "optimum rises" | CORRECTED | F_g gives only δ_g < 0. The sign of the drift is sign(w_g), so the claim needs w_g > 0, which T3 says can fail. |
| (a) decoupled-family impossibility | CONFIRMED, with caveats | Group g's statistics, ∂F/∂θ_g and H_gg are trivially K-free, under any optimizer. Adam/sign scale invariance is needed only so the rest's optimum stays at s₀; with ε = 1e-8 that holds only approximately. Needs both own optima at s₀. Covers only w ∈ (0,1). |
| (b) matched pair 0.115 vs 0.825 | CONFIRMED, wording CORRECTED | Independent recursion: w = 0.1157 / 0.8254. Symmetric direct shift: 0.1158 / 0.8254 at δ = ±0.02, and 0.118 / 0.825 at ±0.1. Their "0.140" is the one-sided δ = −0.1 value; the +0.1 side gives 0.096. Matching is in lr-free gradient statistics at a common lr, and in shares. At each network's own tuned lr, g's step-1 gain is 0.304 vs 0.216 and its curvature 0.0244 vs 0.0124. The class is SGD, not Adam. |
| (c) negative weight | UNCHECKED by me | The author notes the optimum is degenerate. |
| Adam LinToy cell, m = (0, −5) | CONFIRMED | See section B. |
| Corner estimator and noise formula | Estimator CONFIRMED; noise formula and N CORRECTED | See section C. |
| QK-norm claims | CONFIRMED | `F.rms_norm` with no weight on q and k per head (d = 64), then SDPA scale 1/8. So logit = 8·cos(q, k): sd ≈ 1 at init, since Wq and Wk are independent even at i = j. ∂out_i/∂ℓ_ij = a_ij(v_j − v̄), which is first order. Arithmetic checks: 1/Σp² = 129.34, pooled share 0.0150 (uniform) / 0.0255 (sd-1 logits), 1.5n² of 43n² (SwiGLU hidden 11n/4). Premise to state: these use an i.i.d. unigram law. Real text (`tokens_8M`, 400 windows) has a within-context collision rate of 0.0105 against Σp² = 0.0077, which raises the share to 0.0177. |

### A. T1′
- **Under global premise T (pure translation):** δ = c_rule − c° is well defined, and the identity is trivial.
- **When the landscape deforms:** the "local version" is a definition, not a result. The exact relation is ds*/dν = −1ᵀ(∂_ν∇L_n + Hċ)/c, and only the scalar 1ᵀ∂_ν∇L_n is identified.
  - Writing it as Σ w_g(ċ°_g − ċ_g) with ċ° = −H⁻¹∂_ν∇L makes ċ°_g depend on the whole H⁻¹.
  - So "group g's mis-scaling" is then not a property of group g. It is undefined when H is singular, and it changes with width as H does.
  - "Holds to first order" is wrong wording: the relation is exact as a derivative but carries no per-group content.
- **Extra premises the demo table needs (F_g made explicit):**
  1. ∂_ν∇L_n has only a translation component along e_g: group g's width enters only through its own-output step factor √(1+h/n).
  2. Every other group is exactly scaled, or its drift is added separately.
  3. w_g is stable from width 256 to 2048.
  4. Linearity holds at \|δ\| up to about 1.5.
  5. The gate's interpolated argmin reads s* without phase bias.

### B. Adam LinToy cell, my numbers beside theirs
Own implementation and own seeds 7000–7015; set A (8 seeds) gives the weights, set B (8 seeds) the shifts.

| Quantity | Theirs | Mine |
|---|---|---|
| s* | −2.54 | −2.49 (26) |
| w_E, b = 0.5 | 0.632 (13) | 0.652 (7) |
| w_E, b = 0.25 | — | 0.680 (15) |
| w_W, b = 0.5 | 0.270 (14) | 0.283 (20) |
| w_W, b = 0.25 | — | 0.302 (21) |
| Planted shift at n = 2048 (δ = −0.461), E | +0.299 (6) | +0.305 (9); predicted 0.301 |
| Planted shift at n = 2048, W | +0.152 (19) | +0.144 (25); predicted 0.130 |

- Σw is 0.90 in their b = 0.5 log and 0.935 in mine, not 0.92–1.00. Stencil bias (0.02–0.03 between b = 0.25 and 0.5) is comparable to the SEs.
- Minor: their lin m = (8, −5) W "2.2σ miss" is 1.8σ by their own numbers.

### C. Measurement design
- The noise formula sd(w) ≈ σ/(2abc)/√N omits curvature noise. It assumes i.i.d. per-point noise and ignores the denominator c.
- **Denominator noise.** Delta method: var(w) ∝ σ²/(4a²b²) + w²·var(c).
  - With c from the ±2a stencil the c term is small (factor 1 + 1.5w²).
  - With NUM's ±a stencil the factor is 1 + 24w², which doubles the variance at w = 0.2.
- **CPU-shape check against NUM's 3 complete seeds.**
  - Residual σ of the width-64 shared curves is 0.0127 nats, not the "0.02–0.04" the author used.
  - The spread of r is 1.8× the i.i.d. prediction, and the spread of c is 2.7×. These are n = 3 estimates, so only indicative.
  - The 3-point c per seed is 0.245 / 0.300 / −0.296.
  - c is not resolved at the CPU shape: 0.083 ± 0.19 from the 3-point stencil, 0.065 ± 0.12 from a 6-point quadratic fit, against the author's assumed 0.18. Their "about 3 seeds give ±0.05" does not survive.
- **NUM rows for block 0's wq/wk/wv** (`A.jsonl`, 15 rows, width 64, a = b = ½, EMA loss):
  - r = (H1)_Q0 = +0.056 ± 0.027 nats/oct² (2.1σ > 0).
  - Per-seed ratios are 0.07, 0.14, −0.36.
  - w_Q0 = 0.67 ± 1.8 with the per-seed c; 0.31 ± 0.15 if c = 0.18 is assumed; 0.86 ± 0.41 with the pooled c.
  - **Verdict: undetermined at the CPU shape.** Only (H1)_Q0 > 0 at 2σ, and that is CPU shape only.
- **Seeds needed at the demo shape.** With h = ½, σ/c = r/4, so per-seed sd(w) = r/(8ab).
  - At a = b = ½ that is r/2: 0.0015–0.15 across the bracket r = 0.003–0.3.
  - For ±0.05 this needs N = 1 for r ≤ 0.1 and N = 9 at r = 0.3. Resolving w against 0.17 at 2σ needs N ≤ 4.
  - With the CPU-like overdispersion (2–3×), N is 30–80 at r = 0.3.
  - a = b = 1 cuts the noise 4× but puts c at s₀ ± 2 (the edge of the 9-point grid) and group offsets up to 2 octaves. Stencil bias there is ≥ 25% (lin toy Σw = 0.75 at b = 1). Do not recommend it.
  - Pool c across all classes or from the full curve fit, and use Σ_g r_g = c as a check.

### Statements that must not appear in the final answer
1. "|w_g| ≤ 0.166 is safe at any fan" without: first order, premise F_g, other channels zero, and w_g width-stable.
2. "F_g ⇒ the optimum rises" (it also needs w_g > 0).
3. "Transfer regret = ½c w_g²δ_g²" for a grid-tuned proxy (the e-cross term is missing).
4. "Direct shift 0.140 / 0.824" as a confirmation (use the symmetric 0.116 / 0.825).
5. "Matched step-1 statistics" without "lr-free, at a common lr; SGD rate-additive class".
6. "T1′: the identity holds to first order when the landscape deforms", read as defining a per-group δ_g.
7. "σ 0.02–0.04, c ≈ 0.18 at the CPU shape, about 3 seeds give ±0.05", and the a = b = 1 recommendation.
8. "Negative w ⇔ under-stepped."
9. Any number for w_Q0 beyond "(H1)_Q0 > 0 at 2σ at the CPU shape; w undetermined".

T5′ and (c) are unchecked.
