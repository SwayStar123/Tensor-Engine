## Referee report on R3 (O2/O3 step-1 estimands)

My scripts and logs are in `<scratch>/work2/REF_R3/`: `r1_a1`, `r1b`, `r2_counter`, `r3_w2`, `r3b_premise`, `r4_wo`, `r5_bounds`, each with its `.out`. All runs used numpy/scipy on 1 thread.

### Verdict table

| Claim | Verdict | Mine vs theirs |
|---|---|---|
| **A1** Laplace integral for E[dᵀS²d/dᵀSd] | **CONFIRMED** [proved] | Derivation is right: 1/D = ∫e^{-tD}dt, the tilted covariance is Γ(I+2tSΓ)⁻¹, and the a_k form follows by push-through. On 7 fresh random PSD pairs (rank S = 1, 2, 3, 5, 12; singular Γ of rank 2, 3 or 4 included), my quadrature agrees with 400k-draw MC: \|z\| ≤ 1.5 every time. Examples: 14.70489 vs 14.70489 ± 0.0030; 91.365 vs 91.378 ± 0.029. A rank-1 S = 2.5vvᵀ integrates to 2.5000 (exact). The 2×2 case gives 1.13397 = 2 × 0.566987. The author's `lap.py` matches my integrator to 1e-8, except for rank 1, where it has a −7e-6 bias from its truncated grid. That bias is harmless. Convergence at rank 1 and 2 (t^{-3/2}, t^{-2}) is fine. |
| A2 factor reduction and Γ = T − 11ᵀ/V given the batch | CONFIRMED by inspection (algebra) | – |
| **A3 counterexample** (equal β_v, different estimand) | **CONFIRMED** [numerical] | I used my own laws and seed (Zipf 1.1, V = 64, θ = 0.3, P = 65,536). β_v is identical for every v (0.104219). Distinct successors: 0.15889 ± 0.00050 (P_eff 6.29); theirs 6.30. Shared successor: 0.18882 ± 0.00022 (P_eff 5.30); theirs 5.32. The roe gives 5.15 for both. Note: for the shared-successor law, the P→∞ limit equals the roe (5.15), so convergence to the limit is slow (still 5.30 at P = 65,536). |
| A3 closure error numbers (+0.07, +0.04, −0.61 ± 0.20, +0.43 ± 0.38, 0.00%; worst −1.5%, 2.3σ) | CONFIRMED against `a_small.out` / `a_counter.out` | The worst case is table vs brute MC, not vs the per-batch exact value. |
| **A4 lower bound** 1/P_eff ≥ (EN)²/(P·E[ND]), with E[ND] = tr(CΣ)trΣ + 2tr(CΣ²) | **CONFIRMED** [proved, Cauchy–Schwarz] | The E[ND] formula matches MC: 3.9013e11 vs 3.9002e11 ± 0.011e11. The bound holds: 0.0823 ≤ 0.1151. |
| **A4 upper bound** "p_max ≥ 1/P_eff" | **CORRECTED** | It is valid only for the table form with c = Pp. For sampled counts the general bound is 1/P_eff ≤ E[c_max]/P. Counterexample: uniform p, V = 64, P = 64, deterministic successors. There 1/P_eff = 0.03709 ± 0.00007, against p_max = 0.0156. The demo numbers 24.65 ≤ P_eff ≤ 61.0 stand, because they are computed in table form. |
| A4 "roe is neither bound when Γ ≠ I" | **CONFIRMED** [numerical] | Over 300 random laws at P = 1e6 in table form, exact exceeds the roe by more than 1% in 51 cases and falls below it by more than 1% in 243. All of the author's own logs show only one direction, so this claim had no backing in their logs. |
| A4 demo table (39.56/39.55/39.55, 39.51 ± 0.17, 39.42, 39.21, 38.96, roe 35.76, 9% low, +0.5 ± 1.0%) | **CONFIRMED** against `a_real*.out` / `a_mc.out` | – |
| A4 "P_Ḡ 35.72", "replica ρ² 40.84 vs 66.5" | **UNCHECKED**: these numbers are in no `.out` file | – |
| A5 head-row integral | CONFIRMED by inspection (the identity is exact under Poissonisation); small-V check numbers match `a_head_small.out` | – |
| A5 demo table | CONFIRMED against `a_head.out` | – |
| A5 closed form 0.46207 / 32.73 | **UNCHECKED**: not in any log | – |
| A5 "counted 0.524 gives 46.65" | **CORRECTED** | The log's absent fraction is 0.5254, which gives 46.57. Using 0.524 gives 46.63. The conclusion is unchanged. |
| **B1 / B2 `w2` law** | **CONFIRMED** [proved form]; numerical check passes | Synthetic batch: Gaussian scale-mixture coordinates s = silu(a), a, b ~ N(0, 1/3); collision Gram V = 24, P = 240, 48 rows. The law gives 1/P_eff = 0.11227 (P_eff 8.91). Direct sign-step MC of A² = nD + n(n−1)C gives 0.11112 ± 0.00070 at n = 96 (z +1.65) and 0.11259 ± 0.00092 at n = 24 (z −0.35), so the law has no n-dependence. The Gaussian-coordinate estimand on the same batch is 5.94, so the scale-mixture effect is real and large. |
| Factor 0.532 and kurtosis 18.3 | **CONFIRMED** | Adaptive quadrature gives (E\|s\|)²/E s² = 0.53173 and kurtosis 18.346. My Gauss–Hermite version gave 0.5345, which is quadrature error at \|s\|'s kink. A dominant-token row in the law gives 0.534 by that same quadrature, consistent with 0.532. |
| Premise "cotangents independent of the coordinates" | **NEEDED; the refusal rule must be CORRECTED** | Test: Gaussian coordinates, d_{p,i} += κ·x_p·r_i/√n, so the dependence is only O(1/√n) per coordinate. Direct MC minus the law on the realised d: κ = 0: z −0.8. κ = 0.3: +0.7%, z 3.3. κ = 1: +2.0%, z 8.8. κ = 3: +1.8%, z 7.8 (n = 96). So "refuse only beyond O(1/√n)" is not justified. Dependence at O(1/√n) per coordinate already biases the result by about 2% at n = 96. The size of this bias as n grows was not tested. |
| B2 "1 + (3/8)(κ_s−1)·IPR" | **UNCHECKED**: labelled heuristic, no log | – |
| B3 table (56.95, 54.4, 57.23, 58.7, 55.22, 54.9; 88.4 vs 88.2) | CONFIRMED against `b_w2.out` / `c_compare_B4.out` | – |
| **C wo reconciliation** (true target ≪ white) | **CONFIRMED qualitatively** [numerical] | Synthetic causal attention: unit-variance logits, Markov tokens, V = 64, S = 96. True-target P_eff is 5.3 / 6.1 / 5.2 at B = 2 / 4 / 8; white is 7.3 / 10.0 / 10.6. The B-flatness under true targets is reproduced, and the white value grows with B. A direct sign step agrees with A1: true target, law 4.26 vs direct 4.21 ± 0.12; white, law 7.12 vs direct 7.20 ± 0.29. The demo values (4.20, 17.25, 3.65) match `summary.out`. |
| C heuristic P_eff → ⟨s⟩/π₂ | **CORRECTED: treat as an order-of-magnitude guide only** | My synthetic gives 3.5–4.0 against an exact 5.2–6.1, 30–35% low. The real iid case gives 3.25 vs 3.65, 11% low. |
| C "copies add at most +7%" | **CORRECTED** | 3χ·(π/2)·P_eff/n at χ = 1, P_eff = 4.2, n = 256 gives about 7.7%. At the measured χ ≈ 0.6 it is about 4.6%. |
| C wo "B-independent (4.35 at B = 2, 4.6 at B = 4)" | CORRECTED to "consistent with B-independence" | B = 2 is a single batch with SE ±0.6, from `c_kernel_win_B2_s1.json`. |
| C structural forms for wq/wk/wv (B_p, K^q, RoPE ρ) and their values | **UNCHECKED** in structure; the numbers match `summary.out` / `c_compare_B4.out` | – |
| "k̄ = 0.0150 vs 0.0217" (the T1 explanation) | **UNCHECKED**: not in any log | – |
| Init claim "every number holds for both inits at width 256" | **CORRECTED** | Only block 0 matches under the Gaussian redraw. At block 3, wq reads 107 vs 95 (z +6.6) and wv 58.9 vs 54.4 (z +10.8) (`c_gauss.out`). Also, `engine_init` was built at vocab 4096 / seq 128, and torch-default Linear init is uniform rather than Gaussian. |
| Demo-shape tables in general | Spot-check CONFIRMED | Every number I traced (A4, A5, B3, C table, model comparison) matches its log to the stated rounding, apart from the unlogged items listed above. |

### Statements that must not appear in the final answer
1. "p_max ≥ 1/P_eff" as a general [proved] bound. Say "1/P_eff ≤ E[c_max]/P; equal to p_max for the table form c = Pp".
2. "Every number holds for both inits at width 256" without restricting it to block 0 and the matrix stds.
3. "Refuse only cotangents dependent on their own coordinates *beyond O(1/√n)*". O(1/√n) dependence already shifts the result by about 2% at n = 96. Keep the independence premise as a premise.
4. Any value taken from ⟨s⟩/π₂ or from 1 + (3/8)(κ_s−1)·IPR as an estimand, rather than as a labelled heuristic.
5. The unlogged numbers: P_Ḡ 35.72, ρ² 40.84/66.5, closed-form absent fraction 0.46207 / 32.73, k̄ 0.0150 / 0.0217, and "46.65" (the log gives 46.57). These need logs before they can be used.
6. "The wo copy term is at most +7%". Say about 8% at χ = 1, about 5% at the measured χ.
7. "wo is B-independent" as a fact. Say "consistent with B-independence (B = 2 is one batch, ±0.6)".
8. "Table form exact" without the "closure" label. The finite-P error is up to 1.5% in their checks, and convergence to the P→∞ limit can be slow (shared-successor law: 5.30 at P = 65,536 vs the limit 5.15).
9. Any [proved] label on the wq/wk/wv structural formulas until they are checked independently. They are UNCHECKED here; only the shipped-model z-scores (\|z\| ≤ 2 at block 0) support them.