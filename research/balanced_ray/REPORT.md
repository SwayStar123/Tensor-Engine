# Balanced-ray hybrid embedding lr (P136): report

Pre-registration: `PREREG.md`, committed and pushed in `a6022fb` (08:26:51 UTC; first run 08:27:00) before any measurement run.
Raw runs: `raw/*.jsonl` (1228 runs). Decisions: `analyze.py` → `results.json`, `analysis.txt`. CPU only, 4 workers.

## Verdict

- **Planted control did not fire** (z +0.4, +0.2). By the pre-registered rule, the λ and equal-movement verdicts on the
  hybrids are **void**. The reason is itself the main result. A 1/16 reparametrisation shifts the curve exactly
  (planted ×32 against unplanted ×2: −0.003 ± 0.010 and +0.002 ± 0.007), and the planted contrast reads the unplanted
  curve at ×⅛ against ×½. The hybrid loss is flat in the embedding lr from ×¼ to ×32 at 8 paired seeds, so there is
  no curvature for any ratio predictor to be tested against.
- **The same detector fires in dense** (natural control). The argmin is ×32 in both corpora. λ's contrast is z −3.3
  (prose) and −1.7 (code); equal movement's is z −6.7 and −6.1.
- **Engine (shared base constant): supported in the hybrids.** It passes in 4 of 4 cells: no multiplier beats ×1 by
  more than 0.02 nats at 3 SE. It **fails in dense**, where ×32 beats it by 0.050 ± 0.008 and 0.043 ± 0.007.
- **The referee's "×2 already loses" does not replicate** once D is re-scanned and 8 seeds are used. ×2 − ×1 is
  −0.011 ± 0.015, −0.070 ± 0.019\*, −0.004 ± 0.011 and −0.005 ± 0.007.
- **B's full λ ray is mixed.** It wins in GDN (−0.047 ± 0.014, −0.071 ± 0.021\*) and loses in KDA (+0.022 ± 0.010,
  +0.024 ± 0.010).

\* GDN/code's m = 1 arm sits at D = 0.024 (P132 D\* × 2), on the edge of stability. Its held-out seeds spread
1.92–2.08 (A/A SD 0.094), and tuning picked it over D\* × √2 by 0.003 nats. Every GDN/code contrast against m = 1 is
inflated by this. Verdicts are kept as registered.

## Pass / fail (held-out seeds 10–17, paired; diff ± SE, z, exact sign-flip p)

| prediction | GDN/prose | GDN/code | KDA/prose | KDA/code | overall (rule) |
|---|---|---|---|---|---|
| λ: L(×8) − L(×2) < 0 | −0.009 ± 0.013 (−0.7, .49) unres. | +0.022 ± 0.015 (+1.5, .22) unres. | −0.008 ± 0.006 (−1.4, .24) unres. | −0.005 ± 0.004 (−1.2, .31) unres. | mixed; **void** (planted) |
| equal movement: L(×g) − L(×1) < 0 | g = 2: −0.011 ± 0.015 (−0.7, .48) unres. | g = 4: −0.054 ± 0.024 (−2.2, .08) PASS\* | g = 8: −0.012 ± 0.007 (−1.7, .07) unres. | g = 8: −0.009 ± 0.004 (−2.5, .03) PASS | mixed; **void** (planted) |
| engine: no m beats ×1 by > 0.02 at 3 SE | PASS (regret 0.029) | PASS (0.070\*) | PASS (0.012) | PASS (0.024) | **supported** |
| λ ray (secondary) − ×1 < 0 | −0.047 ± 0.014 (−3.3, .008) PASS | −0.071 ± 0.021 (−3.4, .03) PASS\* | +0.022 ± 0.010 (+2.2, .05) FAIL | +0.024 ± 0.010 (+2.4, .06) FAIL | mixed |
| held-out argmin m | 4 | 2 | 8 | 4 | — |

Regret is L̄(×1) − min_m L̄(×m), which is biased upward by the min over 8 arms.

Controls:

| control | GDN/prose | KDA/prose | dense/prose | dense/code |
|---|---|---|---|---|
| planted (×1/16): L(×8) − L(×2), must be z < −2 | +0.007 ± 0.017 (+0.4) **did not fire** | +0.002 ± 0.009 (+0.2) **did not fire** | — | — |
| planted ×32 − unplanted ×2 (exactness) | −0.003 ± 0.010 | +0.002 ± 0.007 | — | — |
| natural: λ contrast | — | — | −0.024 ± 0.007 (−3.3, .008) | −0.016 ± 0.009 (−1.7, .12) |
| natural: equal movement (g = 32) | — | — | −0.050 ± 0.008 (−6.7, .008) | −0.043 ± 0.007 (−6.1, .008) |
| natural: engine | — | — | FAIL (0.050) | FAIL (0.043) |
| natural: λ ray − ×1 | — | — | −0.011 ± 0.011 | −0.007 ± 0.007 |

- **A/A null.** Same config, batch order 5000 + seed: z −0.6, −0.1, +2.1, +1.3, −0.8, +0.6 (GDN p/c, KDA p/c, dense
  p/c). That is |z| < 2 in 5 of 6, calibrated by the registered rule. One |z| ≥ 2 in 6 is consistent with the nominal
  ~9 % rate of a t₇.
- **A/A SD.** 0.029 / 0.094\* / 0.012 / 0.021 / 0.028 / 0.022. This is the data-order part of the noise, comparable to
  or above the arm contrasts' paired SDs.

## Held-out curves (mean loss, D̂ per arm)

```
gdn_prose  ¼ 2.340  ½ 2.366  1 2.359  2 2.348  4 2.331  8 2.340  16 2.363  32 2.347   λray 2.313
gdn_code   ¼ 1.944  ½ 1.972  1 1.998* 2 1.928  4 1.944  8 1.950  16 1.954  32 1.969   λray 1.927
kda_prose  ¼ 2.279  ½ 2.271  1 2.262  2 2.258  4 2.261  8 2.250  16 2.261  32 2.263   λray 2.284
kda_code   ¼ 1.868  ½ 1.866  1 1.877  2 1.873  4 1.854  8 1.868  16 1.867  32 1.877   λray 1.901
dense_prose ¼ 2.429 ½ 2.424  1 2.422  2 2.420  4 2.412  8 2.396  16 2.385  32 2.372  64 2.392  λray 2.410
dense_code  ¼ 2.045 ½ 2.045  1 2.042  2 2.036  4 2.040  8 2.021  16 2.014  32 1.999  64 2.004  λray 2.036
```

Hybrid curves vary by 0.02–0.04 nats over 7 octaves, with no consistent shape across cells or corpora. Dense curves
fall monotonically to ×32 (0.05 nats) and turn up at ×64.

## Predictions as registered

- **λ** (fable §4.3): 8 ≤ m\* ≤ 51 (α = 1 gives 51).
- **Equal movement.** Probed in float32 with the training map's norm eps: GDN 1.56 / 3.32, KDA 9.99 / 9.59, dense
  24.3 / 28.3 (prose / code). P132's float64 probe gives 1.63 / 2.64, 10.01 / 9.61 and 24.3 / 28.3. The dtype matters
  for GDN/code only (3.3 against 2.6).
- **Engine.** ×1, ratios undetermined. At the testbed's width every Adam rule factor is 1. On dense and KDA,
  `derive_for(ADAM)` traces with no unresolved issues: the embedding's lr goes as width⁰ and the matrices' as width⁻¹.
  The trace swaps in the engine's RoPE marker for tracing only. GDN's mixer is refused by the frontend (an unsupported
  op), so its arm is untraced.

## Wall-clock

- Measurement ran 08:27–13:28 UTC: 5 h 01 min, 1228 runs on 4 single-thread workers.
  - Tuning: 684 runs in 4 rounds, 2 h 49 min.
  - Held-out eval and A/A: 544 runs, 2 h 12 min.
- A hybrid run takes ~72 s; a dense run ~11 s.
- Before registration: `predict.py` (~5 min) and 4 reproduction/timing runs. Those runs match P132 bit for bit
  (GDN 2.37069704135259, KDA 2.2805097103118896, dense 2.393815795580546).

## What it means for the engine's "ratios undetermined" stance

**Hybrids.** The stance survives the decisive test.
- The embedding lr is weakly identified from ×¼ to ×32. No multiplier beats the shared base constant by 0.02 nats at
  3 SE.
- Neither graph predictor could be confirmed, because the planted shift of a flat curve stays flat. So nothing licenses
  shipping λ, or equal movement, as a hybrid default.
- B's full λ ray helps GDN and hurts KDA, which is the opposite of a graph rule that holds across these hybrids.

**Dense.** The same detector shows the stance has a cost where the curve does curve.
- The embedding wants ×32 there, inside λ's [8, 51] and near equal movement's 24–28.
- The shared constant leaves 0.04–0.05 nats.

**The defensible engine position.**
- Report the embedding-to-matrix constant as undetermined, with one shared base by default.
- Offer λ's coherent-alignment ratio only as an explicitly stated, opt-in assumption, whose evidence so far is
  dense-only.
- Do not claim the ratio is graph-determined.

The P136 referee's prior that hybrids "want ≤ 2×" is not supported either. ×2 does not lose with D re-scanned, and the
held-out argmins are 2–8. The hybrid optimum is simply not resolved at this scale.

## Deviations and limits

- **No protocol deviations.** The GDN/code m = 1 edge-of-stability pick is a registered outcome, flagged above.
- **Out of scope:** the referee's L0 / K arms, the three-start free reference and the head-norm eps mechanism control.
- **The planted control fails as a power check on flat curves.** It cannot distinguish "the detector is blind" from
  "the curve is flat". The exactness row and dense's firing show that the detector works and the hybrid curve is flat.
