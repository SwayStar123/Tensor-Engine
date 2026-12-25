# F200-V30 preregistration (written before any probe or sweep result)

**Question (todo P0.6).** HyperP's optimal lr drifts by -0.18 to -0.28 octaves per width doubling on vision.
Hypothesis H: the drift is set by the rank deficit of the hidden-matrix sphere step (MuonH, relative-Frobenius step).

**Mechanism / frozen formula.** A sphere step of Frobenius size lr·R and stable rank r has operator norm lr·R/sqrt(r).
The rules size lr assuming a full-rank step (r ∝ min fan ∝ n). If the measured r ∝ n^g, the per-lr output change grows
as n^((1-g)/2) and the optimum drifts by **D_pred = (g - 1)/2 octaves per width doubling**. g is the slope of
log2(median stable rank of the hidden-matrix steps, steps ≥ T/8, median over seeds) on log2 width, measured at the
reference lr (2^-5) before any sweep. No fitted constant.

**Setup (CPU).** `fleet/V30/v30.py`, the shipped path (`experiments/xarch_common.run`, engine `hyperp` preset,
`EngineOptimizer`): ViT (patch 4, head_dim 32, depth 2) on 16×16 images, widths 64/128/256/512, batch 64, 400 steps,
cosine with 5% warmup, base lr tuned at width 64. lr grid 2^-7..2^-3 by octaves (extended at an edge if the optimum
sits there), 3 seeds. Drift = slope of the parabola-fitted optimum of mean val loss on log2 width (per-seed slopes
reported for spread).
- **Vision task:** CIFAR-10 average-pooled to 16×16.
- **Control task:** i.i.d. Gaussian 16×16 images labelled by a fixed random linear teacher (fresh samples each batch):
  isotropic inputs, expected to give a near-full-rank step (g ≈ 1, so D_pred ≈ 0). The control counts as full-rank
  only if its measured g ≥ 0.8; otherwise it is a second prediction test, not a control.

**Decision rules.**
- SUPPORT (DONE): vision drift negative and |D_meas - D_pred| ≤ 0.1 oct/doubling on both tasks, and control drift
  |D| ≤ 0.1 when the control is full-rank.
- KILL (NEGATIVE): the control is full-rank (g ≥ 0.8) and its drift ≤ -0.15 (drift persists at full rank), or the vision
  drift misses D_pred by more than 0.15 with the wrong magnitude ordering (|D_pred| small, drift large).
- Otherwise inconclusive (reported as such): e.g. no negative drift reproduced at this scale, or grids unbracketed.
- Caveat stated now: 400 CPU steps at 16×16 is far below the findings' runs (CIFAR 32×32, 2000 steps); a missing drift
  here is not a refutation of the original observation.
