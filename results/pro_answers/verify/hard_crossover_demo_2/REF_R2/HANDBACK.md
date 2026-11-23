## Referee report: R2 (trained Gram, collapse, k*)

My scripts and logs are in `<scratch>/work2/REF_R2/`: `kappa_mc.py/.out`, `f3_mc.py/.out`, `f4_check.py`, `thr.py/.out` and `p3_declared.py/.out`. All numpy, 1 thread, no torch. The measured s_t values come from R2's `p_*.out` files and NUM2's `A/tables.md` and `runA.log`. NUM2's B and C logs are empty.

### Verdicts

| Claim | Verdict | Their number / my number, and notes |
|---|---|---|
| §0: lr·fan_in = base·256·(fan_in/n) for every group | CONFIRMED, with a scope limit | `groups.out` reads widths 64 and 128 only. Widths 256–2048 follow from the rendered ∝ width⁻¹ rule. Head: lr/σ_w = base·√768, width-free. Embedding and gains: lr = base. Hidden wd scales as 0.1·n/256 (0.8 at width 2048), so lr·wd = 0.1·base is width-free. |
| P1: per-step rate bound, c_A ≤ 1.165 | CONFIRMED [proved] | Cauchy-Schwarz on the EMAs checks: 0.1/√(0.05·0.1474) = 1.165. The bound excludes the decoupled weight-decay term. |
| P2: κ² = 1 − ψ(c), c² = (1−σ)b/(στ) | CONFIRMED [proved for Gaussian rows] | My synthetic sign-step MC (f = 2048, P = 512, 4 seeds), MC vs formula: σ = 0.094, τ = 5.0: 0.504 ± 0.005 vs 0.503. σ = 0.5, τ = 5: 0.774 vs 0.773. σ = 0.094, τ = 27.6: 0.725 vs 0.723. σ = 0.5, τ = 107: 0.946 vs 0.948. τ = 1: 0.145 vs 0.142. Anisotropic bulk: within 2%. **Correction:** "writes −(batch-mean cotangent) with size κ·…" is wrong as a direction. The written vector's alignment with the mean cotangent is E[z·cos]/κ = 0.99, 0.96, 0.89 and 0.81 at c = 3, 1, 0.3, 0.03. So at the demo (κ → 1) only 0.81 of the write lies along d. P3 overstates A by up to 1.23 there. The init deviations of ±20% therefore come from premise violations, not from the formula. |
| P2's declared σ_wo and τ | CORRECTED to [heuristic, partly contradicted] | P2 depends on S and on B·S separately. The data says otherwise. Declared κ gives Λ*_model = 2.14 at B = 2, S = 64 and 3.22 at B = 8, S = 16. Both measure 3.7. |
| P3 band κ ∈ [0.31, 0.63] | REFUTED as a prediction; it is a post-hoc bracket | 0.31 is no declared value. The declared values are 0.497 at S = 64, 0.36 with the e factor, and 0.649 at S = 128. With κ from the declared σ and τ only (κ_o = κ_v = 0.497 at S = 64, 0.649 at S = 128), model vs measured: w128 S64: t3 0.196/0.078, t4 0.771/0.359, t5 0.964/0.843. w256 S128: t3 0.471/0.191, t4 0.932/0.775. The model is early in **every** one of 10 runs. Λ*_meas/Λ*_model = 1.41, 1.18, 1.29, 1.53, 1.30 (S64 runs), 1.33, 1.26, 1.45 (S128), 1.75 (B = 2), 1.16 (S = 16). So P3 at declared κ is a heuristic with a systematic 1.2–1.75× early bias in Λ*. It does not bracket the data. |
| "s runs 0.03 → 0.8 within about one unit of Λ" | CORRECTED | 1.4 units of Λ (w256, S128) to 2.4 units (w128, S64). |
| P3: "Λ* ≥ 0.8 [proved lower bound within the model's mean channel]" | MISLABELLED | This is a bound inside a heuristic model that omits the MLP channels. It also uses c_A = 1, not 1.165. It must be labelled [heuristic]. |
| P4: width-independence | CORRECTED to [heuristic, weak numerics] | There is one clean width pair (64 vs 128, S = 64): Λ* = 1.88 vs 2.26, a 20% rise per doubling in the direction of slower collapse at larger width. Width 256 used a different S and head dim. The asymptotic argument (floor 1/(c1√f) → 0) is fine. If the 1.2× per doubling persisted, Λ* would rise 1.7× from 256 to 2048, and k* would still be ≤ ~15. |
| F1 | CONFIRMED [algebra] | Exact on the dense Gram. |
| F2 | UNCHECKED | Only the limit → s was checked. |
| F3 closed form | CONFIRMED numerically, label CORRECTED | It is exact only to leading order in concentration (P0 ≫ 1, Σ D_v² ≈ P), not "[proved]". My dense-Gram MC, P = 1024, 4 Grams × 4000 draws, P_eff MC vs closed: s = 0.1: 58.9 ± 1.6 vs 57.4. 0.31: 12.95 vs 12.79. 0.5: 5.67 vs 5.61. 0.8: 2.23 vs 2.21. Theirs: 58.4/56.9, 12.72/12.76, 5.69/5.61, 2.23/2.21. The closed form runs 1–3% low, 3% at s ≤ 0.1. My derivation reproduces the formula exactly under that approximation. |
| F3 direct sign step | CONFIRMED, with a caveat | Mine: 60.0 ± 1.3, 13.09 ± 0.23, 5.73 ± 0.09, 2.25 ± 0.01. T1.1 on the same Gram: 54.1, 12.83, 5.67, 2.22. Theirs: 63.5 ± 4, 14.2 ± 0.9, 6.09 ± 0.3, 2.31 ± 0.08. At s = 0.1 the sign step exceeds T1.1 by 11%, a residual of the 1/n effect. RoE is rejected, as they say. |
| F4 | CONFIRMED [proved] | The proof (Rayleigh plus Jensen; convex in the rest) is correct. MC 1/P_eff vs bound: 0.1786 ≥ 0.1754 (s = 0.5), 0.4534 ≥ 0.4519 (0.8), 0.7856 ≥ 0.7841 (0.97). It is nearly tight at large s. |
| §3 thresholds, white column (0.071 / 0.156 / 0.169 / 0.403) | CONFIRMED by my recompute; **their log does not support it** | `thresholds.out` prints "s ≥ 0" for every white threshold (psi overflow). My closed form gives 0.071 / 0.156 / 0.169 / 0.403, with MC h = 120.5 / 55.8 / 11.8 at those s. |
| §3 demo-batch column (0 / 0.015 / 0.020 / 0.117) | CORRECTED in scope | It uses γ = π₂, the cotangent mean at init. The measured γ_t falls to 0.002–0.01 once the unigram is fitted. The column describes the steps before the unigram is fitted, not the run. |
| k* arithmetic at the demo | CONFIRMED | Λ_t = t(t+1)/20 holds (warmup = round(10.24) = 10). Λ*(½) = 0.807 and Λ*(0.1) = 0.496 at κ_demo = 0.987. k* for Λ* = 0.8 / 1.6 / 2.57 at log2 lr −7, −8, −9, −10, −11: 3,4,6,8,11 / 4,6,8,11,18 / 5,7,10,15,26. |
| k* with the measured P3 bias carried to the demo | My estimate | Λ* ≈ 0.95–1.4. k* = 5–6 at 2⁻⁸, 7–8 at 2⁻⁹, 9–11 at 2⁻¹⁰. The release grid is centred at 2⁻⁸ with 9 half-octave points (2⁻¹⁰..2⁻⁶), so 2⁻¹⁰ is on the grid, not hypothetical. A tuned lr 4× smaller than 2⁻⁸ gives k* ≤ 11, or 15 at the CPU κ. Even Λ* = 3.5 at 2⁻¹¹ gives 33. **k* ≪ 512 is robust.** |
| Noise weight before k*: 0.15% / 0.7% / 1.9% | CONFIRMED arithmetic | I get 0.0015 / 0.0068 / 0.0187, with weight ∝ sched². That weighting is a premise (M1). k* = 15 gives 4.3%; k* = 26 gives 9.6%. |
| §4: P_x,run ≤ 9.9, h ≤ 9.0 "[proved under M1, M3 and s ≥ s_min]" | CORRECTED to conditional, and fragile | The arithmetic holds: 9.87 / 8.96. Sensitivity to s_min: 0.2 gives h ≤ 20.6; 0.1 gives 56.7, above the 51 and 57 thresholds; 0.05 gives 98. s_min = 0.31 is a measured value: a top share at t = 256 at the CPU shape, B·S = 1024. Every CPU run shows s still falling at the end (0.98 → 0.64 at t = 64 → 0.31–0.59 at t = 256). R2's own F6 finds that frozen-kernel T2.2 does not describe the run's accumulated update. That undercuts the M1/M3 basis of this bound. |
| §5 counterexamples (uniform data, bias at 256×, bias at 1×, iid, perm) | CONFIRMED against the logs | Uniform: mean ≤ 0.051, top 0.90 at t = 16. Bias at 1×: equal to 4 digits to t = 9. Bias at 256×: 0.49 at t = 9, 0.95 at t = 12. |
| F5, F6 | UNCHECKED | No independent run. The labels are honest. |

### Central demo step (point 5)
- **Proved:**
  - P1: the per-step write is width-free given lr·fan_in = Θ(1). That is true for every group at every width per the rendered rule.
  - F1 and F4: given a spike of share s.
- **Heuristic, biased early by 1.2–1.75× in Λ*:** the onset law P3.
- **Premises, not derived:**
  - s_t ≥ s_min after k*. It is not derivable from the given material, and the CPU trend is downward.
  - M1/M3 for the accumulated estimand. R2's own F6 contradicts it.
  - Width-independence beyond widths 64–256.
- **What could break at B·S = 262,144, 512 steps:**
  - 512× more tokens per step fits the unigram in a few steps. Token-specific growth per step is no slower, so the post-collapse decay of s could be faster and deeper than at the CPU shape.
  - γ_t falls, so the signal-side thresholds no longer apply.
  - Attention at S = 1024 stops being uniform.
- **Reads not covered by "h ≤ 9–21":**
  - Block-0 wq/wk/wv (O6 open; h ~ 129 or more).
  - Block-0 w1/w3: s peaks at 0.15, then returns to 0.03 by t = 40, so P_x ≈ 116. NUM2 width 256: b0.w1 never reaches P_x < 20.
  - Their input is position-mixed (it contains attention), so "position-mixed reads" does not exclude them.
- "h ≤ 9–21" mixes two estimands: the 9 is F5's accumulated noise-side bound at s_min = 0.31; the 21 is F4's step-1 bound.

### Statements that must not appear in the final answer
1. Any claim that P3 predicts s_t, or that "κ ∈ [0.31, 0.63] brackets the data" as a derivation. The band is post-hoc; declared κ is early in all 10 runs.
2. "Λ* ≥ 0.8 is a proved lower bound."
3. F3 labelled [proved] without "leading order in concentration, ≤3% error".
4. "Trained fans are width-independent [numerical]" as established. There is one clean pair (64/128), showing +20% per doubling.
5. "h ≤ 9 (or 9–21) over the run" without both conditionals: s_min ≥ 0.31 unproven, plus M1/M3, which F6 undercuts. Also without the exclusion of block-0 token and MLP readers.
6. "Position count B·S decides, via κ(σ(S), τ(B·S))". The data agrees with B·S; P2's σ(S) disagrees.
7. White-column thresholds cited to `thresholds.out`. The log shows "s ≥ 0"; cite a recompute.
8. The demo-batch (γ = π₂) thresholds applied after the unigram is fitted.
9. "One step writes −(mean cotangent) with size κ…" as a write along d. At κ → 1 only 0.81 of it lies along d.

**Safe to state:** k* ≤ ~11 for base lr in 2⁻¹⁰..2⁻⁷ (≤ 33 in the worst case examined), well below 512 [heuristic, bias-corrected]. The weight before k* is ≤ 2–10%. P1, P2 (as a formula under Gaussian rows), F1 and F4 are proved. "No common mean ⇒ no collapse" and "a head bias prevents it" are false (numerical counterexamples).
