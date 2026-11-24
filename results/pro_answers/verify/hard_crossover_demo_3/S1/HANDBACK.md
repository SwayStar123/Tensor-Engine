# S1 hand-back: block 0's token readers in training

Work dir: `<scratch>/work3/S1`. Full write-up: `<scratch>/work3/S1/DETAILS.md`. Every script has its `.out` there.

**Headline.** The no-collapse is proved for the first ~20 steps and explained heuristically after. The fan has an exact two-part form that matches the probe. But no law derived here predicts the measured rise of `wq`'s signal count (54 from t = 4, 106–405 at t = 32), and the brief's "rare tokens carry more residual energy" mechanism is false. The "excursions" are noise-dominated steps whose cotangent energy sits on a few sequence-start positions.

Scope limits: the probe has no data at t = 128 or 512 (width 256 stops at 32, widths 512/1024 at 16), so those are predictions only. "Harness" = shipped Engine arm, width 128, head dim 16, B 8, S 128, lr 2^-8, the demo's schedule, 64 steps, seeds 1–3. Constants: π₂ = 0.0077317 (1/π₂ = 129.3), π₂/π₃ = 32.73, 1/p_max = 24.65.

## 1. Why they do not collapse

- **[proved] T1.1** Input Gram S = Z K Zᵀ, K(u,v) = x_u·x_v/n. Mean share s = pᵀKp, and E s = π₂ at init. Harness at t = 0: 0.00785, 0.00765, 0.00876.
- **[proved] T1.2 rate bound.** With a_t = c_A·base·Λ_t (c_A ≤ 1.165, Λ_t = Σ sched): √s_t ≤ (√s₀ + 2a_t)(1 + a_t)/(1 − a_t). Decoupled weight decay (0.1 on the embedding) rescales every row equally and drops out under rmsnorm. Absent rows move at most 13·lr by momentum.
  - At base 2^-8: s ≤ 0.0096, 0.0156, 0.0457, 0.0695 at t = 4, 8, 16, 20.
  - Round 2 T2.6 needs s ≥ 0.071 for h ≤ 128, so no collapse is possible before t = 21, whatever the gradients. Deeper reads collapse at k* = 4–5.
  - The rate separation is 256 at every width (lr × fan_in for writers against lr × 1 for the embedding).
  - Counterexample: "they can never collapse" is false as a worst case. The bound is vacuous from t ≈ 60.
- **[heuristic] T1.3** A common drift needs a batch-mean cotangent, which lasts only k* steps. Then s ≤ π₂ + (c_A·base·Λ_k*)² = 0.0080 (k* = 8) or 0.0105 (k* = 16).
  - Harness: s peaks at +5.5%, +5.5%, +6.0% of its init value and stays within +6% to t = 64.
  - Probe: unweighted P_x 122–132 and top eigen-share 0.042–0.053 at every t ≤ 32.
- **`w1`/`w3` rebound [numerical, not derived].** Their input is rmsnorm(e + a), with a the block-0 attention write. Harness seeds 2, 3:
  - E‖a‖²/E‖e‖² goes 0.01 → 0.33, 0.18 (t = 16) → 0.11, 0.09 (t = 64).
  - The write's mean share goes 0.06–0.11 → 0.72 → 0.27–0.35.
  - `w1` input share goes 0.19, 0.12 (t = 16) → 0.02; its unweighted P_x 19, 40 → 108, 117.
  - The dip is capped because the embedding cannot be diluted (T1.2). The rebound is the decay of the write's position-mean: ‖ā‖²/n 0.24, 0.13 → 0.030.
  - False: "attention sharpening". The attended count stays 36.9 → 35.5.
  - Why the mean is unwound is open.

## 2. The fan

- **[proved] T2.1** With orthogonal token features, R = Σ_u (c_u/P) D_u² / Σ_u D_u². The in-batch inverse count is the mean token frequency under the row gradient's energy.
- **[proved as a ratio of expectations; exact form is round 2 T3.1] T2.2**
  1/P_in = (ρ²/P_Ḡ + 1/P_N)/(1 + ρ²), with ρ² = PΣp²μ²/Σpσ², P_Ḡ = Σp²μ²/Σp³μ², P_N = Σpσ²/Σp²σ².
  Here μ_u is the token-conditional mean cotangent and σ_u² its per-occurrence variance. P_N is the probe's cotangent-weighted P_x.
  - Check on the probe (195 block-0 cells): log2(measured pooled P_eff_in / law) = −0.005, sd 0.133; sd 0.039 on the 140 cells with ρ² ≥ 10.
  - So the measured quantity is the in-batch fan. It sits at P_Ḡ when ρ² ≫ 1 and moves to P_N when ρ² ≲ 1.
- **T2.3 table values [closed forms on declared tables]:**
  - Token-blind mean (`wv`): P_Ḡ = π₂/π₃ = 32.73 (h 50.4). Probe medians 33, 32, 32, 33, 34, 38, 36 at t = 0…32, range 29–53. **Passes at every t.**
  - Direct read, stage 0 (μ² = β_u − 1/V): P_Ḡ 35.8, ρ² 71. Probe `w1` at t ≤ 2: 36–40. Passes.
  - P_N = 125.3–129.3. Probe at t ≤ 2: 121–149. Passes.
  - Unigram fitted (stage 1): P_Ḡ 35.1. **Fails.** Probe `wq` 56 [56, 60] at t = 4 and 54 [49, 66] at t = 8 (9 runs, 3 widths); `w1` 49 at t = 4; `wk` 28 at t = 4. No table here gives these.
  - Front model (top k bigram rows fitted): P_Ḡ 69, 258, 830 at k = 3, 10, 30. The in-batch count over all fronts is at most 352 (h 552) under token-blind noise. `wq`'s 106–405 at t = 32 corresponds to k ≈ 4–15. The front's law is undetermined.
- **The brief's mechanism is false as stated.** At the logits the energy is 1 − 2p_y + π₂ ≥ 0.93 for a unigram-level model and depends on the target, not the input token. Harness energy per occurrence is flat within ±30% for `wv`/`w1` outside the transient.
- **T2.4 norm-growth profile for `wq`/`wk` [heuristic; no fitted constant].** QK-norm makes the cotangent ∝ 1/ν_u, ν_u = ‖q_u‖/‖q_u(0)‖. Under sign steps:
  ν_u² += 3λ_t²[(2/π)·p_u w_u/Σp_v w_v + 1/n], w = 1/ν².
  - Predicted P_N at n = 256: 140, 168, 200, 253, 266 at t = 8, 16, 32, 128, 512 (354 at n = 1024, 386 at n = 2048). P_Ḡ moves only 32.7 → 37.
  - Toy with the premises built in (demo token counts, 3 seeds): 142(3), 171(8), 202(11), 232(10) against 140, 168, 200, 231.
  - Harness uniform part: 0.040, 0.208, 0.542, 0.961 against 0.048, 0.231, 0.604, 1.334.
  - Harness energy ratio, top-frequency bin over rare bins, `wk` at t = 32–64: 0.54, 0.43, 0.44 against 0.48, 0.45, 0.44.
  - Harness P_N increase over t = 0: +25, +68, +90, +108 against +10, +36, +60, +79. The law is low by 0.4–0.75× in the increment.
  - **Failed and withdrawn:** a persistent-signal clock gave P_N 2434 at t = 32; the toy gives 265(27).
  - Norm growth therefore reaches P_N ≈ 200–370 only. It does not explain `wq`'s P_N 1700–2100 or P_Ḡ > 100 at t = 32.
- **T2.5 excursions [numerical].** Harness seed 1, 6144 held-out positions:
  - At t = 8–12 the cotangent energy of all four reads sits on 1–6 positions, with 78–100% on sequence positions < 4.
  - P_N over all positions is 1325–3121 (t = 8) and 1.6e5 (t = 12). Restricted to positions ≥ 16 it is 78–127.
  - Mechanism [heuristic]: context-free positions miss the pumped stream mean, so their norm Jacobian is 10²–10³× larger.
  - Probe at t = 8: cotangent-weighted P_x 215–6436 in all 27 `wq`/`wk`/`wv` cells against unweighted 127–132; ρ² median 1.5 (from 15–130 at t ≤ 4).
  - The 2576 (width 1024, seed 2, t = 16) is the band top at ρ² = 0.14 ± 0.30 with P_x^w = 2845. That step's in-batch count is 842–890. It is real for that batch gradient, not for the population gradient.
  - For Adam's own step the signal is averaged over ~19 batches [heuristic], so its fan is nearer P_Ḡ.

## 3. Floor and width

- **[proved] T3.1** For any cotangent, any step: P_eff ≥ P/c_max → 24.65, so h ≥ 37.7. For a general K, R ≤ top eigen-share of the input Gram. Probe: the smallest of 603 in-batch `wq`/`wk`/`wv` cells is 25.98, the largest 1952.
- **[proved to first order; MC] T3.2** R_raw = R_tok + (1 − R_tok)/n. The embedding Gram's off-diagonals are the "1" of 1 + h/n; there is no extra N_loaded/n term in a step's fan. MC: n·(R_raw − R_tok) = 0.96(3), 0.97(3), 0.97(6), 1.06(9) at n = 256…2048. Round 2's resolved count concerns the lr optimum, not the step fan.
- **Width.** The token-level count is width-free to leading order. Probe P_Ḡ medians at 256/512/1024: 33, 37, 34 (t = 8) and 44, 38, 36 (t = 16). So h/n falls as 1/n on the signal side and as n^-0.82 on the noise side under the norm clock at t = 512.

## 4. Consequences

Own-output step ratio √(1 + h/n) at n = 256 / 512 / 1024 / 2048:

| fan | P | ratio |
|---|---|---|
| floor | 24.65 | 1.071 / 1.036 / 1.018 / 1.009 |
| signal, `wv` | 32.73 | 1.094 / 1.048 / 1.024 / 1.012 |
| noise, token-blind | 129.3 | 1.338 / 1.181 / 1.094 / 1.048 |
| noise, norm clock at t = 512 | 266–386 | 1.622 / 1.398 / 1.242 / 1.138 |

Probe at 256 / 512 / 1024: at the median P_Ḡ, 1.093 / 1.055 / 1.025 (t = 8); at the median in-batch count, 1.159 / 1.131 / 1.055; at the largest, 1.48 / 1.23 / 1.09 (t = 8) and 1.36 / 1.30 / 1.51 (t = 16).

**Minimal premises:** token-determined input; near-orthogonal token features; the per-token profiles (μ_u², σ_u²) and ρ².

**Undetermined:**
- ρ²(t) past the transient.
- `wq`'s signal profile (the fitting front, or the query cotangent's token profile).
- How long sequence-start noise lasts at the demo shape; whether it explains `wq`'s P_N at t = 32 is unmeasured.
- Why the block-0 write's mean decays.
- A whole-run bound on s.
- The weight of these reads in the optimum (untouched here).

**Flagged in the givens:** the brief's "P_eff rises because fitted tokens leave per-occurrence noise larger on rare tokens" does not hold. The rise at t = 8 is ρ² collapsing plus sequence-start noise; the later `wq` rise is in the signal count, not the noise count.

**Caveats on the checks:** the harness is at CPU shape (P = 1024), where gradients are noise-dominated; the sequence-start result is one seed; harness seed 1 lacks the `w1`/attention block.