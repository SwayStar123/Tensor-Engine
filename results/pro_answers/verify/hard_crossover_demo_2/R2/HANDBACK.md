# R2 / O5 hand-back: the trained Gram, why the fans collapse, and k*

Work dir: `<scratch>/work2/R2`. Full write-up: `DETAILS.md` there (accepted by the harness). Scripts and logs: `probe.py` + `p_*.out/json` (shipped Engine arm, width ≤ 128, S ≤ 64, B ≤ 8, ≤ 40 steps), `kappa.py`, `model.py`, `fan_spike.py`, `px_check.py`, `coldep.py`, `thresholds.py`, `groups.py`. No repo edits, no git, no pytest/lake.

**Headline.** The collapse is the stream's mean over positions, pumped by the writers through a depth product of gains that each grow at a width-free rate. The onset law reproduces "between step 2 and 8" and s_t for t = 2..5; it fails after s ≈ 0.9. At the demo shape it gives k* = 3–10 steps, far below 512, at every width. Two tempting statements are false: "no common mean ⇒ no collapse" and "a head bias prevents it".

## 0. Rendered Engine arm [numerical read, `groups.out`]
- `tok`: std 1, lr = base.
- Hidden matrices: std 1/√(3·fan_in), lr = base·256/n.
- `out`: std (1/√768)·(256/n), lr = base·256/n.
- So lr × fan_in = base·256·(fan_in/n) at every width: 1 (wq, wk, wv, wo, w1, w3) and 2.75 (w2) at base 2⁻⁸.
- Unit used below: Λ_t = (base/2⁻⁸)·Σ_{t'<t} sched(t'). TRAIN schedule (5 warmup steps): Λ = 0.6, 1.2, 2, 3, 6 at t = 2, 3, 4, 5, 8. Demo (10 warmup steps): Λ_t = t(t+1)/20.

## 1. Law for the shared direction

**What it is [numerical, width 128, S = 64, B = 8, lr 2⁻⁸].**
- Mean share s = |E_p h_p|²/E|h_p|² of the head input: 0.015, 0.014, 0.023, 0.078, 0.36, 0.84, 0.95, 0.973, 0.978 at t = 0..8. Seed 2 agrees to ±0.02.
- The pre-norm stream's squared norm goes 141 → 29,100 (t = 8) → 352,000 (t = 40): one common vector, 15–50× the embedding per coordinate.
- The four `wo` lead; the `w2` take over after t ≈ 16.
- The cotangent's common-mean share stays 0.003–0.011 (π₂ = 0.0077 at init). What grows is every writer's input mean, not the cotangent mean. The prompt's candidate (rank-one gradient = shared cotangent ⊗ mean input) is right in structure.

**P1 [proved] rate bound.** |(ΔW a)_i| ≤ η·c_A·‖a‖₁, with c_A = 1 at step 1 and ≤ (1−β1)/√((1−β2)(1−β1²/β2)) = 1.165 at any step. With the rendered lr this is width-free.

**P2 [proved for Gaussian rows; checked] coherence of one sign step on the mean input.**
- σ = input mean share; τ = |Σ_p δ_p|²/Σ_p|δ_p|²; b = bulk energy factor (1 if white).
- κ² = E_z[στz²/(στz² + (1−σ)b)] = 1 − ψ(c), c² = (1−σ)b/(στ), ψ(c) = c√(π/2)·e^{c²/2}·erfc(c/√2).
- One step writes −(batch-mean cotangent) with size κ·√(2/π)·η·f·rms(ā) per coordinate.
- Check at the Engine init, measured vs formula on the batch's own (σ, τ, b):

| matrix | width 128 | width 64 |
|---|---|---|
| `wo` | 0.39–0.43 vs 0.44–0.48 | 0.42–0.47 vs 0.35–0.42 |
| `wv` | 0.33–0.39 vs 0.37–0.41 | 0.40 vs 0.36–0.37 |
| `w2` | 0.23–0.26 vs 0.23–0.25 | 0.27 vs 0.27 |

- Token readers (wq, w1, w3): 0.20–0.22 measured against 0.10–0.13 plus an incoherent floor 1/√(0.64f) = 0.11. The formula is 20–30% low there.
- Declared-law ingredients [heuristic]: σ_wo = π₂/(π₂ + H_S/S) = 0.094 (S = 64; measured 0.086–0.102), 0.154 (S = 128), 0.513 (S = 1024). τ = 1 + B·S·π₂ = 5.0 (measured 5.1–5.6), 8.9, 2028. So κ_o = 0.50, 0.65, 0.99.
- `wv`'s τ is off by 2.3× (formula 67, measured 27–31).

**P3 [heuristic] onset recursion (`model.py`), attention mean channel only.**
- A(Λ) = c₁ρ(κ_o + c₁κ_v)Λ + c₁²κ_oκ_vΛ², with c₁ = √(2/π), ρ = 1/√3.
- μ_l = μ_{l−1} + A·m_{l−1}, m = μ/√(1+μ²), μ₀² = π₂/(1−π₂), s = μ_L²/(1+μ_L²), L = 4.
- Linear regime: s = π₂·Π(1+A_l)². There is no within-pass loop; the explosion is the depth product.

s(t) at lr 2⁻⁸, TRAIN schedule (model columns by κ):

| t (Λ) | κ=1 | 0.63 | 0.5 | 0.31 | w128 S64 | w64 S64 | w256 S128 (NUM2) |
|---|---|---|---|---|---|---|---|
| 2 (0.6) | 0.200 | 0.048 | 0.030 | 0.017 | 0.023 | 0.030 | 0.035 |
| 3 (1.2) | 0.902 | 0.432 | 0.200 | 0.047 | 0.078 | 0.126 | 0.191 |
| 4 (2.0) | 0.990 | 0.921 | 0.776 | 0.224 | 0.359 | 0.583 | 0.775 |
| 5 (3.0) | 0.998 | 0.987 | 0.964 | 0.700 | 0.843 | 0.904 | 0.949 |
| 8 (6.0) | 1.000 | 0.999 | 0.998 | 0.986 | 0.978 | 0.978 | 0.969 |

- Width 256 at lr 2⁻⁹ (NUM2), t = 4, 5, 6: 0.128, 0.456, 0.808. Model at κ = 0.5: 0.107, 0.421, 0.776.
- Band: κ ∈ [0.31, 0.63] brackets every measured s_t for t = 2..5 at widths 64–256.
- **Fails:** at t = 8 it reads 0.99–1.00 against 0.97; at t = 32 it tends to 1 against 0.83–0.90. It has no saturation and no decay. At B = 2 it is too fast (Λ* 2.2 against 3.7).

**P4 width.**
- [heuristic] Every increment is (η·fan_in) × an O(1) statistic, so s_t is width-independent to leading order. The only width term is P2's floor 1/√f, which makes small widths slightly faster.
- [numerical] s crosses ½ at t = 3.8 (width 64) and 4.3 (128) at S = 64; 3.5 (256, S = 128). Round 1 saw the same top shares at 256 and 512.
- So the trained fans are width-independent and the crossover is passed uniformly.

**P5 scaling [numerical].**
- Λ*(s = ½) = 2.3, 2.1, 2.45 at lr 2⁻⁸, 2⁻⁹, 2⁻⁷ (width 128). At width 256, S = 128: 1.6 and 1.75. Steps and lr trade through Λ within 15%.
- B = 2, S = 64 and B = 8, S = 16 (both 128 positions): Λ* = 3.7 each. The position count B·S decides, through τ.

## 2. Fan given the spike

**F1 [proved]** 1/P_x(s) = s² + 2s(1−s)μ₀ + (1−s)²/P₀, where μ₀ is the residual's own mean share. For token features this is s² + (1−s²)π₂.
- Check on round 1's width-256 table, s := top eigen-share, 45 cells: measured/formula geometric mean 0.90, range 0.42–1.22. The low cells are `w2`.
- Example, b1.w1: 1.31/1.35, 1.77/1.76, 3.92/4.47 at t = 8, 32, 128.

**F2 [proved]** 1/P_Ḡ(s) = [s²γ + (1−s)²θ/P_Ḡ0]/[sγ + (1−s)θ] (plus the μ₀ cross term), which tends to s.
- γ/θ = 0.0077/2.41e-4 = 32, so half the population gradient is on the spike at s = 0.03.
- Round 1's measured P_Ḡ against 1/s for the head: 1.04/1.03, 1.18/1.15, 2.80/1.68, 2.49/2.28.

**F3 [proved: Gaussian cotangents, concentrated bulk] step-1 estimand (T1.1), expectation of the ratio.**
- White cotangents: 1/P_eff(s) = s + 2(1−s)/P₀ − (s + (1−s)/P₀)·ψ(√((1−s)/s)). Ratio of expectations: s² + (1−s²)/P₀. h = (π/2)P_eff − 1.
- Exact MC / closed / roe, real unigram counts, P = 1024: 58.4/56.9/53.0 (s = 0.1), 12.72/12.76/9.51 (0.31), 5.69/5.61/3.91 (0.5), 2.23/2.21/1.56 (0.8). MC se ≤ 1.2%.
- The roe/exact gap is 1.10, 1.34, 1.46, 1.43 at those s (peak ≈ 1.46 near s = 0.5–0.64). This is the χ²₁ atom behind M3.
- With the common-mean cotangent at the demo batch (γP = 2019), a 2-D quadrature: 9.93/9.59/9.27, 3.27/3.20/3.17, 2.04/1.99/1.99. Gap ≤ 1.07.
- Direct sign-matrix MC (n = 512, P = 1024, 6 seeds): 14.2 ± 0.9, 6.09 ± 0.30, 2.31 ± 0.08 at s = 0.31, 0.5, 0.8. Exact T1.1: 13.5, 5.89, 2.26. roe 10.2, 4.11, 1.59 is rejected.

**F4 [proved, white Gaussian cotangents]** P_eff ≤ 1/(s₁(1 − ψ(√((1−s₁)/s₁)))), s₁ the top eigen-share.
- h ≤ 21.3, 8.1, 4.6, 1.0 at s₁ = 0.31, 0.5, 0.64, 0.97.
- Round 1's in-batch P_eff is below it in every collapsed cell.

**F5 accumulated estimand.**
- [proved under M1, M3] By T2.2 it is a weighted harmonic mean, so 1/s − 1 ≲ h_acc ≤ 1.0087·P_x(s) − 1.
- Its expectation of the ratio is **not derived**. The row's coefficient on the spike atom is one Gaussian per row at any T, so the gap does not average out (round 1 case E: 0.78–0.89).
- F3 brackets it: ≤ 1.46 on the noise side, ≤ 1.07 on the signal side [heuristic].

**F6 cotangent–column dependence [numerical toy; share formula heuristic].** The identity A² = nD + n(n−1)C needs only exchangeability. For a quadratic row the gradient is G⁰ + ΔW·Ĉ; split Ĉ into its diagonal (own-column) and the rest.
- Own-column share of the feedback energy: ε_col = P_G(h+1)/(n(n+h)). That is 0.02–0.03 for collapsed reads at n = 256, and 0.17 for block-0 token readers at 256 (0.02 at 1024).
- Toy (real unigram, Adam, P = 1024, 6 seeds): the own-column part alone moves the accumulated fan by −5/−9/−8% (n = 256) and −1.5/−3/−5% (n = 1024) at T = 5/20/60. Removing it from the full feedback changes h by −0.5 ± 4%.
- The coherent part is not small: with full feedback the accumulated fan is 154 against 58 at T = 5, and it has no finite value by T = 20–60 (C → 0). So T2.2 on frozen kernels describes a step, or a window of the 1–4-step correlation time, not the run's accumulated update. No bound proved.

## 3. k*
- Every step-1 fan is already below 256 at the demo (round 1), so "below w" gives k* = 0. The plateau thresholds are the useful ones.

| fan target | s needed, white exact (F3) | common-mean cotangent, demo batch | noise side (F5) |
|---|---|---|---|
| h ≤ 128 | 0.071 | 0 | 0.009 |
| h ≤ 57 / 51 | 0.156 / 0.169 | 0.015 / 0.020 | 0.099 / 0.108 |
| h ≤ 12 | 0.403 | 0.117 | 0.265 |

- s runs 0.03 → 0.8 within about one unit of Λ, so all thresholds fall within about one step.
- k* = min{t : Λ_t ≥ Λ*}; inside a warmup of w_s steps, k* ≈ √(2w_sΛ*/(base/2⁻⁸)).
- Λ*(s = 0.1 / 0.5) from P3: 0.49 / 0.80 (κ = 1), 0.98 / 1.59 (0.5), 1.58 / 2.57 (0.31).
- Dependences: B, S through κ(σ(S), τ(B·S)); the token law through π₂; β1, β2 only through c_A ∈ [1, 1.165]; not width.
- **CPU shape (TRAIN):** model k*(½) = 4–5. Measured s = 0.19 (t = 3), 0.78 (t = 4), 0.97 (t = 8) at width 256. "Between step 2 and 8" is reproduced; the t = 32 value is not (above).
- **Demo shape:** κ_o = 0.98–0.99, so Λ* ∈ [0.8, 1.6]. k* = 4–6 at 2⁻⁸, 6–8 at 2⁻⁹, 3–4 at 2⁻⁷. With the CPU κ = 0.31: 7, 10, 5. k* ∝ lr^(−1/2) inside the warmup.
- A CPU run with the demo's warmup (width 128): s = 0.51 at t = 6, 0.94 at t = 8.
- So k* ≤ 10 ≪ 512 at widths 256–2048 [heuristic; nothing was run at B·S = 262,144].
- **Never collapse:** block 0's wq, wk, wv. Their mean share stays 0.008–0.009 to t = 40; round 1's P_x stays 115–145 to t = 256.
  - Fan: P_Ḡ ≥ 1/p_max = 24.6 [proved].
  - The fan is ≤ 129.5 only under the premise that per-token gradient energy μ_v² ≲ 1/p_v. Otherwise it can exceed 129.5. **Undetermined** (O6 stays open).
- Block 0's w1/w3: s peaks at 0.15 (t = 16); F1 gives P_x = 33–38 there, and round 1 measured 34. It returns to 0.03 by t = 40.
- The embedding has no fan sum.

## 4. Persistence
- [numerical] s = 0.98 (t = 8–16), 0.84 (32), 0.76 (40) at width 128. NUM2 at width 256: 0.64 at t = 64. Round 1: 0.31–0.59 at t = 256.
- [heuristic] Once the unigram is fitted (KL(p‖π̄) 3.18 → 0.96 by Λ = 6), the mean channel has no gradient, and token-specific writes dilute s.
- A lower bound on s_t is **not derived**.
- [proved under M1, M3 and the premise s_t ≥ s_min after k*] The steps before k* carry 0.15% / 0.7% / 1.9% of the demo's noise weight (k* = 4 / 7 / 10). So P_x,run ≤ 9.9 and h ≤ 9.0 at s_min = 0.31 (≤ 3.0 at 0.5).
- Step-1 form: h ≤ 21.3 (F4). s_min = 0.31 is round 1's measured minimum, not derived.

## 5. Counterexamples [numerical, same arm, width 128]
- **False: "no common mean ⇒ no collapse".** Uniform ids and targets: the mean share stays ≤ 0.05, but the top eigen-share goes 0.014 → 0.20 (t = 10) → 0.90 (t = 16). It is a zero-mean direction, about 5× later in Λ.
- i.i.d. real-unigram tokens (mean only): s = 0.18, 0.65, 0.91 at t = 3, 4, 5, faster than real text.
- Uniform unigram with a learnable permutation bigram: s = 0.16, top share 0.21 at t = 24. No collapse within Λ = 22.
- **False: "a head bias prevents it".** With a bias at 256× lr, s is unchanged through t = 5; it dips to 0.49 at t = 9 and is back at 0.95 at t = 12. With a bias at base lr, s is identical to 4 digits.
- Batch-centred cotangents [proved, one line]: G cannot see the common input component.
- **Strongest true statement [heuristic]:** under a per-entry sign step with lr·fan_in = Θ(1), any persistent rank-one gradient component is amplified through the depth product in Λ* = O(1/κ), independent of width. Real text supplies one at step 1 (input share π₂, τ = 1 + B·S·π₂); pure noise supplies one later.

## Open / minimal premises
1. A lower bound s_min for t > k* (decides §4's bound).
2. The block-0 reader premise μ_v² ≲ 1/p_v (decides O6).
3. The accumulated estimand's expectation of the ratio, and the coherent curvature feedback of F6.
4. P3 beyond onset (MLP channel, saturation), τ_v, and a law for the noise-grown direction.
5. A demo-shape run to confirm k* ≤ 10.

Not run: width 32 (head-dim constraint). The B = 2, S = 16 and bias runs were first lost to an argument-order bug and rerun.