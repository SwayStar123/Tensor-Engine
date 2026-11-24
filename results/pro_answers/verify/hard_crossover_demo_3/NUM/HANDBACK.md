## NUM round 3 hand-back. Every result here is [numerical].

Work dir: `<scratch>/work3/NUM/`. Full write-up is in `DETAILS.md`. Raw rows are in `A.jsonl` (task A, including the per-step aligned-gain series on centre rows) and `C.jsonl` (task C). Tables are in `analyzeA.out` and `C_table.out`. Scripts: `lrsens.py`, `analyzeA.py`, `creaders.py`, `runA.sh`, `queue3.sh`, `queue4.sh`.

**Harness.** Round 2's shipped path, unchanged: `plan.config` → `arms.build` → AdamW on the engine's groups, with the release schedule and EMA. Settings are T 128, B 8 × S 128, head dim 16, EMA half-life 8, and 256 fixed validation windows.
- I reran all 5 centre runs (w64 seeds 1–3, w256 seeds 1–2, log2 lr −8). Each is bit-identical, EMA and raw, to round 2's `C.jsonl`. So round 2's quarter-octave shared-lr points serve as paired points.
- Every engine group holds exactly one parameter, so each group belongs to exactly one class (asserted).
- A class perturbation multiplies the group lr by 2^a, which is what `arms.apply_group_lr` does. Torch AdamW's weight decay scales with that lr.

### Task A
**Noise finding.** The final EMA loss jitters around a smooth lr curve by σ ≈ 0.007–0.021 per run, at both widths. Common random numbers do not remove it, because trajectories decorrelate.
- At step ½ octave, the mixed difference has noise ≈ 0.02–0.04 against a signal ≈ 0.01, so it cannot be resolved.
- Q0 at h = ½: r = 0.056 ± 0.027, with seeds giving 0.017, 0.043 and 0.106. Seed 3's 3-point κ at h = ½ came out −0.30.
- I therefore switched to h = 1 octave for Q0, M0 and E.

**Curvature κ.** I fitted a quadratic to all shared-lr points with |e| ≤ 1 (round 2's grid plus new e = ±1 runs).
- Width 64: κ = 0.079 ± 0.038 (seeds 0.096, 0.135, 0.007).
- Width 256: κ = 0.158 ± 0.014.
- The w_c columns below use w_c = mean r_c / mean κ, with a leave-one-seed-out jackknife for the s.e.

**Width 64, 3 seeds, h = 1, EMA loss** (raw loss is within 0.01 everywhere):

| class | r_c | w_c | g_c | d_c | aligned-gain share |
|---|---|---|---|---|---|
| Q0 | +0.0223 ± 0.0124 | +0.28 ± 0.19 | +0.0101 ± 0.0050 | +0.041 ± 0.012 | 0.017 ± 0.001 |
| M0 | −0.0238 ± 0.0095 | −0.30 ± 0.27 | −0.0498 ± 0.0031 | +0.005 ± 0.053 | 0.039 ± 0.001 |
| E | −0.0051 ± 0.0026 | −0.065 ± 0.016 | −0.0035 ± 0.0008 | −0.020 ± 0.024 | 0.005 |
| R | not run | | | | 0.28 ± 0.015 |
| H | not run | | | | 0.65 ± 0.016 |
| G | not run | | | | 0.005 |

- The shared slope at 2^-8 is −0.035 ± 0.005 per octave, so at width 64 the optimum lies slightly above 2^-8.
- Σ w_c ≈ 1 could not be checked because R, H and G were not run. The partial sum r(Q0+M0+E) = −0.007 ± 0.016.
- Σ g over Q0, M0 and E is −0.043, against the shared slope of −0.035. That implies R+H+G ≈ +0.008, which was not measured.

**Width 256, Q0 only, 2 seeds, h = 1:**
- r_Q0 = +0.030 ± 0.010 (seeds 0.041 and 0.020).
- κ_fit = 0.158 ± 0.014; the 3-point κ is 0.1436 ± 0.0003.
- w_Q0 = 0.19; per-seed r/κ = 0.21 ± 0.07.
- Shared slope is +0.027 ± 0.020.

**Readings:**
- **Q0.** r is positive at both widths. Pooled over the 5 seed-width cells, r_Q0 = +0.025 ± 0.008 (about 3σ). w_Q0 ≈ 0.2–0.3.
  - Whether w_Q0 changes with width is not resolved (0.28 ± 0.19 vs 0.19).
  - On its own lr, Q0 sits about 0.25 octave above its optimum (g/d; g is 2σ).
- **M0.** g_M0 = −0.050 ± 0.003 (16σ): raising only block 0's w1/w3 lr lowers the loss clearly, so M0 sits below its own optimum.
  - r_M0 is negative at 2.5σ, so w_M0 is negative.
  - The PSD bound √(d/κ) = 0.26 is inconclusive because d_M0 is not resolved.
- **E.** w_E = −0.065 ± 0.016. d_E is negative but not resolved, so the Hessian is not resolvably PSD in the E direction at this point.
- **Aligned-gain proxy fails as a stand-in for w_c.** The proxy is Σ_t −⟨grad_g, Δθ_g⟩ over the actual AdamW step, decay included.
  - It is positive by construction, yet w_M0 and w_E come out negative.
  - Q0's share (0.017 at w64; 0.033 and 0.077 for the two w256 seeds) is about an order of magnitude below w_Q0.
  - Totals are about 27–30 nats against an actual loss drop of about 3.5–4, so first-order gains are largely cancelled.
  - H dominates the share: 0.58–0.61 in steps 0–8, rising to 0.72–0.76 in steps 32–128.

### Task B
- **S1:** there was no `NEEDS.md` at either check.
- **S2** (block 0 wq+wk+wv, a = b = 1):
  - Items 1–3 (corners, shared curve, w_g with paired-seed s.e.) are done at w64 (3 seeds) and w256 (2 seeds). These are the Q0 h = 1 rows above.
  - Item 4 is done for own curvature at w64: H_gg = 0.041 ± 0.012, giving the PSD bound |w| ≤ 0.72. Embedding corners are also done at w64.
  - Item 5 is the w256 Q0 result above.
  - Skipped: the separate g_qk / g_v split, and the head corners.

### Task C
One seed, width 64 and 256, lr 2^-8. Statistics are taken before update t; t = 128 uses one extra stream batch.
- **Block 0's wq/wk/wv input matches unigram collision mass.** Its mean share is 0.0075–0.0083 and its held-out P_x is 133–136 at every t and both widths.
  - Check: Σ_u p_u² = 0.007732 from `unigram.npy`, so 1/Σp² = 129.3.
  - The embedding barely moves. The unigram-weighted mean row norm falls 2.5% (w64) and 2.6% (w256) over 128 steps.
  - The off-diagonal Gram energy × n is 0.95–0.98, close to 1, which is what random directions give.
- **Block 0's w1 input collapses, then recovers.** P_x drops to 23–28 at t = 8–16 at w64 (57 at w256; mean share about 0.16 and 0.10). It is back to about 135 by t = 64. This matches the rebound seen at the demo shape.
- **In-batch P_eff (row/pool)** for wq goes 114 → 44 (t = 8) → 205 at w64, and 129 → 435 at w256. wk ends at 136–156, wv at 85–89. w1 goes 123 → 18 (t = 16) → 116 at w64, and 121 → 19 → 243 at w256.
- The full per-step table is in `DETAILS.md`. No s.e. (one seed).

### Deviations and what failed
- η* = 2^-8 at both widths, as asked, to keep the runs paired. At w64 the slope there is not zero.
- h = 1 instead of ½ for M0 and E. For Q0 both steps were run; the ½-octave result is noise-dominated.
- R, H and G were never run, so the Σ w_c check is missing. Width 128 was not run. Width 256 has Q0 only, 2 seeds, and no diagonal runs.
- Other workers loaded the box, so runs took 90–230 s each.
- **Not resolved at 2σ:**
  - w_Q0 and w_M0 individually (only their r values clear 2σ).
  - Whether w_Q0 changes with width.
  - d_M0 and d_E.
  - κ at w64 itself (2.1σ).
