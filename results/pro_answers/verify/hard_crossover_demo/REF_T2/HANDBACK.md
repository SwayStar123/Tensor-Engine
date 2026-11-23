Referee report on T2: the sign-step crossover past step 1 under Adam (HANDBACK.md in work/T2)

All scripts and logs are in `<scratch>/work/REF_T2/`. This reply is the full report; no REPORT.md was written. The code is my own: numpy and scipy, 1 thread, under 1.5 GB, and nothing imported from the author.

| file | what it checks |
|---|---|
| `scalar.py` / `scalar.out` | scalar Adam constants: quadrature and direct Monte Carlo |
| `c2quad.py` / `c2quad.out` | an exact two-time quadrature for c₂, which the report lists as open |
| `matrix_mc.py`, `mc_*.out`, `fans.py` / `fans.out` | matrix Monte Carlo of L1, L2, L4 and L5 |
| `l4.py` / `l4.out` | the closed L4 law, its limits, the §7 table rows, the horizon, the secants |
| `sched.py` / `sched.out` | T_eff for the schedule, the EMA and weight decay |
| `toy.py`, `toy_scan.py`, `toy_action.py`, `toy_scan*.out` | where the optimal base lr sits in quadratic toys (tests premises F/Q/R) |

## Overall

The algebra and quadratures are right. Every number I recomputed matches, to rounding. The matrix law (L1, L2, L4, L5) holds within 0–5% when the unigram is mild. With a heavy head it is 9–13% low on h (≈10% high on C). That fits the report's M3 caveat, but the 12% case is outside its stated "−3 to −8%" Zipf range.

There are three material problems.

1. **Premise Q is derivable in the report's own model; leaving it undetermined is too weak.** In the report's no-feedback model (M1–M3 plus a quadratic loss), Q follows exactly. In quadratic toys with feedback, the optimum's drift follows **none** of F, Q or R:
   - Its sign can be opposite to F/Q.
   - It can be 5–10× larger.
   - It is identical under SGD, so the sign/Adam crossover does not drive it.
2. **A hidden premise in L1/L2.** The cotangents must be independent of the atoms' column values. This holds at step 1 and under M2. It fails as soon as the residual depends on W·x, which is the case in any real run.
3. **The past-step-1 "sign crossover" is almost entirely the linear (SGD-type) sample-Gram interference.** The report never says so. Stationary Adam is 98.8% linear: E u²/Σg² = 1.0126. With orthogonal features this crossover nearly vanishes.

## Verdict table

| # | Claim | Verdict | Check |
|---|---|---|---|
| 1 | E u² = 0.05110, κ = 0.09716, c = 0.98535, Σg² = 0.050468 at (0.9, 0.95) | CORRECT | my scipy quadrature gives 0.051102 / 0.097157 / 0.985347 / 0.050468. MC (4×10⁵ replicas): E u² 0.05100(7), κ 0.09724(27), Σ_{l<120} g 0.9812(40) |
| 2 | History factor 1, 1.484, 1.883, 2.469, 3.179, 3.469, 3.446 at s = 1, 2, 3, 5, 10, 20, ∞ | CORRECT | quadrature: 1.00000, 1.48425, 1.88309, 2.46902, 3.17907, 3.46879, 3.44644. MC: 1.0012(15), 1.4877(62), 1.8878(61), 2.4722(75), 3.189(11), 3.444(34) |
| 2a | Non-monotone between s = 20 and ∞ | CORRECT | real: 3.4049 (s = 15), 3.4688 (20), **3.4781 (30, the maximum)**, 3.4580 (50), 3.4473 (100), 3.4464 (∞). The quadrature resolves it (rel. tol 1e-11); MC cannot (SE 0.02–0.03) |
| 3 | Frozen-v limit (2/π)/(1−β₁²) = 3.351 | CORRECT [proved] | v ≡ 1 gives E u² = (1−β₁)/(1+β₁) and κ = 1−β₁ |
| 4 | c₂ = 0.977–0.982 [numerical]; "exact two-time quadrature not derived" | CORRECT; now closed | `c2quad.py` gives **c₂ = 0.979326** at grids 160 and 260 (identical). Lag sum converged by l = 126. c₂/c² = **1.00867**. The R(0) check equals E u² exactly. MC difference estimator: 0.9788 |
| 5 | L1: A² = nD + n(n−1)C, Stein form E[X*f\|H] = Σ k_t E∂f/∂z_t | CORRECT, but "[proved]" needs a premise added | it is exact only if the cotangents (a_t) are independent of the atoms' column values. This holds at step 1 and under M2. It fails once d depends on W x (every real run; my regression toys). Not stated |
| 6 | L1: "D = E f² + εC, ε = 0 sign, 2 linear" | CORRECT as stated. The author's use of ε = 2 for every T > 1 (in `mc.py` and the §5 "(1 + 1/n)") is an unstated choice | for stationary Adam ε is neither 0 nor 2 exactly. It shifts h by O(1), immaterial at h ≫ 1. §5's (1 + 1/n) contradicts h = D/C − 1, which assumes ε = 0; with ε = 0 the factor is (1 − 1/n) |
| 7 | L2 kernels: fresh Ω + δ/P_x; in-batch Ω + 1/P_in; 1/P_in = 1/P_x + (1+2ρ²)/P | CORRECT | re-derived. Exact multinomial: Z2 0.0085782 vs formula 0.0085902; Z3 0.0095389 vs 0.0095473 |
| 8 | L2 against matrix MC | CORRECT within the M3 bias | 24 seeds, 48 rows, N = 2048, n ∈ {64, 256, 1024}, T ≤ 100; table below |
| 9 | L4 closed form, linear regime, T_mix = P_Ḡ/(ρ²P_x), limits 1.009·P_x − 1 and [P_Ḡ − 1, (π/2)P_Ḡ − 1] | CORRECT [algebra] | (h∞+1)/P_Ḡ is monotone in ρ²: 1.0000, 1.0063, 1.0774, 1.2561, 1.5451 at ρ² = 1e-4, 0.1, 1, 10, 1000 |
| 10 | Step 1: h(1) = (π/2)(1+ρ²)/(ρ²/P_Ḡ + 1/P_x) − 1 | CORRECT (fresh, ratio of expectations) | Z2 law 175.2 vs MC 179.2 ± 2.9 |
| 11 | Horizon T*_eff(n) | CORRECT formula; table mislabelled | the §7 numbers (49, 12.5, 0.03, 0; 60, 21, 7.4, 1.8) come from the nonlinear moments. The printed linear formula gives 47.9, 12.0, 0, 0 and 58.8, 20.3, 7.2, 1.7 |
| 11a | "Never if n + 1 ≤ P_Ḡ" | INCOMPLETE | when P_Ḡ > n + 1 > 1.009·P_x, the width starts past the crossover and leaves it at T* (the case-D direction). The formula then gives an exit time, not a horizon |
| 12 | §7 table rows | CORRECT | P_x=100/P_Ḡ=30/ρ²=0.01: 153, 73, 46, 34, 29, T_mix 30, drift .026. 300/100/1: 235, 115, 108, 107, 107, .33, .072. 3000/1000/0.01: 4620, 2301, 1520, 1170, 999, 33.3, .304. 1000/100/.01: 1441, 408, 183, 123, 99. The h(20) entries carry the stated ≈8% finite-T error of the stationary constants |
| 13 | L5 stationary step and limits; "collision-dominated: h → 1.0126·P_x − 1; dilution cancels" | CORRECT (≈12% M3 bias at a heavy head) | Z1 (P·Σp² = 29.9, P_x = 34.3): law 33.5, **MC 38.0 ± 1.0**; the independent-history value would be 178.8 (refuted). Uniform (P·Σp² = 0.12): law 830, MC 828.3 ± 5.2. Ratio stationary/step-1: MC 0.68, law 0.65 |
| 14 | §3 counterexamples (memory both raises and lowers each fan) | CORRECT | my U: in-batch step 359 → 828; fresh step 3221 → 2071. My Z3 (rare signal, P_Ḡ = 1024): accumulated 189 → 156 → 196 → 346 at T = 1, 10, 30, 100; L4 gives 356.7 at T = 100 |
| 15 | §5 width law and local exponent −h/(2(n+h)); F secant table; gate h ≤ 128.2; local h ≤ 0.199n | CORRECT [algebra] | 128.16. Secants .0041/.0231/.0378/.0678/.0829/.1536/.2868/.3946. Local 51.0, 101.9, 203.8, 407.6 |
| 16 | "Engine exponent −1 is right" | CORRECT only as a limit statement about the coherent action | as a transfer claim it is not supported: see #18 |
| 17 | Q "[heuristic], twice F" | UNDER-LABELLED: Q is **[proved]** in the report's own one-window, no-feedback model | E L = L₀ − η S₁ c Σ Ḡ²/σ + ½η² m A_fresh². The linear term has no crossover and the curvature reads the fresh action ∝ n(n+h). So η₀* ∝ 1/(1 + h/n), which is Q exactly |
| 18 | "Optimum drift undetermined without naming the functional; one of F/Q/R" | CONCLUSION CORRECT, framing OVERSTATED | toys (a check of the premise, not an input), T = 128 with warmup 2% and cosine to 10%, lr = η₀/n, P = 64–256, τ = 1, 3–6 seeds, paired SE ≤ 0.04 oct/doubling except the gauss-teacher 64→128 step (0.048). Results below |
| 19 | T_eff = 383.6; with EMA(32) 370.3; with decay 372.1 / 387.2; W₀ retention 0.755; constant lr + EMA 490.6 (×0.911 / ×0.866) | CORRECT | 383.65 / 370.31 / 372.10 / 387.31 / 0.7548 / 490.62. Conventions differ by ≤ 0.6. The 372.1 and 387.2 values include the EMA (wording ambiguous) |
| 20 | "Warmup sign-like steps carry about 0.5% of the noise weight" | WRONG number, harmless | Σ_{t≤10} ω²/Σω² = 1.8–1.9% |
| 21 | "EMA of weights adds no new averaging of noise" | OVERSTATED | true only under linear accumulation (M2, no curvature). With a restoring force (any quadratic), iterate averaging does reduce the stationary noise (Polyak). Under the report's model the EMA lowers T_eff (384 → 370) |
| 22 | §0.4 / §7: at the demo batch T_mix < 1 step | CORRECT given its inputs (token-indexed matrices, uniform γ ≳ 1e-4, P_Ḡ < P_x) | it does **not** make the step-1 and accumulated fans coincide unless ρ² ≫ 1. At ρ² = 1: 235 vs 107. The stationary single step and the accumulated fan coincide only when E u² ≈ E F² (ρ² ≫ 1). Z2 (ρ² = 0.1, T_mix 3.1): 58 vs 47 |
| 23 | S1 formulas: 1/P_x = λ² + (1−λ²)/P_res; caps at 100 and ≈10 | CORRECT | re-derived |
| 24 | Premise W (ρ², P_x, P_Ḡ width-independent) | PLAUSIBLE at init for token-level atoms, UNVERIFIED beyond | see Hidden issues, item 2 |
| 25 | §4 checks table (statistics and nulls) | not checked | outside scope; no run data |

## Matrix MC against the report's closed formulas

The table shows the A²/n ratio MC/formula and the fan h (two-width secant 64/1024, jackknife SE).

| case (V, P, kernel) | stationary in-batch step at T = 100: MC/L5 | fan MC vs L5 | accumulated fresh at T = 100: MC/L4 | fan MC vs L4 |
|---|---|---|---|---|
| U: uniform, noise (P_x 2048, P_in 228) | 1.002–1.003 (±.004) | 828 ± 5 vs 830 | 1.113–1.120 (finite-T transient in D, which the report flags) | 2108 ± 4 vs 2065 |
| Z1: Zipf (1, 0), V = 1024, noise (P_x 34.3, P_in 33.2) | 0.89–0.93 (±.02) | 38.0 ± 1.0 vs 33.5 | 0.98–1.02 | 38.8 ± .7 vs 33.6 |
| Z2: Zipf (1, 2.7), ρ² = 0.1 (P_x 135, P_Ḡ 41.9) | 0.97–0.99 | 58.1 ± 1.1 vs 55.5 | 0.975–0.990 (±.005) | 46.8 ± .1 vs 44.9 |
| Z3: rare signal, ρ² = 0.03 (P_x 117, P_Ḡ 1024) | 1.003–1.006 | 172 ± 3 vs 171.5 | 1.02–1.04 | 346 ± 3 vs 357 |

Step 1 (P300 law): U in-batch 359 ± 2 vs 357, fresh 3221 ± 8 vs 3216; Z1 in-batch 55.7 ± 1.4 vs 51.2; Z2 fresh 179 ± 3 vs 175. The Z1 gap matches the ratio-of-expectations bias, which grows with the top token's mass (p₁ = 0.13 here).

## Toy results on premises F/Q/R (a check in a toy, never an input)

Optimal log₂ η₀ drift, in octaves per doubling:

| toy | Adam | SGD control | F prediction | Q prediction |
|---|---|---|---|---|
| gaussA: Gaussian embeddings, per-token targets (width-independent target function), V = 128 uniform, h_law ≈ 127, n 128→2048 | −1.16, −0.86, −0.45, −0.24 | −1.27, −0.87, −0.47, −0.23 | +.21, +.13, +.076, +.041 | twice F |
| gaussA at T = 512 | −0.91, −0.45, −0.29 | −0.95, −0.46, −0.30 | | |
| gauss teacher W* ∈ R^{m×n}, V = 1024 Zipf, P = 256 (h_law ∈ [36, 58]), n 64→1024 | +0.88, +1.02, +0.72, +0.32 | +1.15, +1.08 (larger widths diverged on the coarse grid) | +.17, +.11, +.06, +.03 | twice F |
| orthogonal embeddings (task exactly width-invariant), V = 256 | −0.026, −0.006, −0.004 | 0.000 | | |

Reading:
- The orthogonal toy is R-like, but there the post-step-1 crossover itself nearly vanishes. Measured late per-step action: 2.134e-4 at n = 256 vs 2.108e-4 at n = 2048, so h_late ≈ 4; the first five steps give h ≈ 80.
- In both Gaussian-atom toys the drift comes from the same 1/n sample Gram acting on the **curvature spectrum** (task conditioning), not from the sign/Adam step. SGD drifts the same.
- The Gaussian-teacher toy also changes its task with n, which is a toy artefact.

## Corrections (formulas and numbers)

1. Add to L1/L2 the premise: the cotangent law is independent of the atoms' column values. Without it, a correction of the same order as the n·D term is possible after step 1. Its size is unquantified.
2. §5: with ε = 0, (ηA)² = η₀² S₂ c² [(T_eff ρ²/P_Ḡ + 1/P_x)(1 − 1/n) + (T_eff ρ² + c₂/c²)/n]. If ε = 2 is kept, h = D/C + 1. State one convention.
3. c₂ = 0.979326 (exact quadrature) and c₂/c² = 1.00867. Noise-side fan: 1.0087·P_x − 1.
4. History factor at (0.9, 0.95): maximum 3.478 at s ≈ 30, then down to 3.4464.
5. The horizon numbers in §7 are from the nonlinear moments. The linear formula gives 47.9 / 12.0 / 0 / 0. When P_Ḡ > n + 1 > c₂P_x/c², T* is an **exit** time.
6. Warmup share of the noise weight: 1.8–1.9%, not 0.5%.
7. Q is proved in the one-window, no-feedback quadratic model: drift = log₂[(1+h/n)/(1+h/2n)] per doubling. "Undetermined" applies only once feedback or curvature effects are admitted, and those dominate in toys.
8. M3 over-read: up to ≈12% on h (≈10–11% on C) with a heavy top token (Zipf a = 1, q = 0, p₁ = 0.13). The "3–15%" range in §9 should be tied to Σp³/(Σp²)^{3/2} or p_max.
9. "EMA adds no new averaging" should read: within linear accumulation (no curvature), the EMA only reweights ω_t (T_eff 383.6 → 370.3).
10. Single-step and accumulated fans coincide only for ρ² ≫ 1. T_mix < 1 is not sufficient.

## Claims allowed into a final answer

- **[proved]**
  - L1 under M1 plus cotangents independent of the column values.
  - L2's Stein reduction.
  - The cross-step structure E[(u_t x*)(u_s x*)]/m = n E F² + n(n−1)Ω(E F′)² beyond memory.
  - The L3 integral representations.
  - Frozen-v limit 3.351.
  - The T_eff algebra.
  - Decoupled decay does not enter u.
  - 1/P_x = λ² + (1−λ²)/P_res.
  - The F/Q secant algebra.
  - **Q exact in the one-window, no-feedback quadratic model** (my addition).
- **[proved under M1–M3]** L2's C, L5, the L4 limits [P_Ḡ − 1, (π/2)P_Ḡ − 1] (monotone in ρ²), and the horizon condition n > h_∞.
- **[numerical, exact quadrature]** E u², κ, c, Σg², the history factors including the non-monotonicity, and **c₂ = 0.97933**.
- **[numerical, MC]**
  - The L4/L5 fans hold within 0–5% for mild unigrams and 9–13% for heavy heads. Collision-dominated dilution-cancellation is confirmed (Z1).
  - Memory raises or lowers each fan (§3 counterexamples).
  - Toy evidence: the optimum's drift is not predicted by F, Q or R once there is feedback.
- **[heuristic]** M3, M2 on a real run, premise W, L4's stationary constants at T < 20, F/R as transfer premises, and the §7 illustrative laws.

## Hidden issues (item 7)

1. **What the past-step-1 crossover is.** E u²/Σg² = 1.0126, so 98.8% of the stationary Adam step is linear in the gradient history. Past step ≈ 20, the incoherent n·D term in M1 is almost entirely random-feature (sample-Gram) interference, the same as SGD's P300 #3 law. Only ≈1.2% is the sign nonlinearity. Consequences:
   - The law is right in M1.
   - Whether the demo sees it depends on the features having iid, Gaussian-like coordinates, not on the sign step.
   - With orthogonal or structured features it vanishes (measured h_late ≈ 4 vs ≈ 256 in M1).
2. **Premise W.** P_x and P_Ḡ are defined on the population Gram, with the 1/n sample part sitting in n·D. For token atoms at init (iid coordinates) this is plausible. It also matches how the diagnosis used `law.inv_p`. But the same 1/n Gram also moves the curvature spectrum. In the toys that, not the action, sets the optimum: −0.24 oct/doubling at n/V = 16.
3. **M2.** Because T_mix < 1 at the demo batch, M2's failure mostly matters through the instantaneous P_Ḡ(t), since D and C both use the same Ḡ double sums. So the fan is probably robust if P_Ḡ is read along the trajectory. The larger damage is elsewhere: the feedback that M2 removes is what decides the optimum (toys), and it also breaks L1's independence premise. That makes the drift prediction (§5, §7 "drift" columns), not the fan, the weak link.

## Open

1. The expectation-of-ratio version of L2 past step 1.
2. The size of the cotangent–column dependence correction after step 1.
3. A functional for the optimum that includes feedback (curvature spectrum and finite-T under-training). Neither the report nor F/Q/R contains it, and the toys show it can flip the sign of the drift.
4. P_Ḡ(t) and the correlation time of Ḡ on a real run.
5. Non-Gaussian atoms and heavy-tailed cotangents.
6. Position-mixed matrices (needs Target 1).
