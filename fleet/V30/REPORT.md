# F200-V30 report: HyperP lr drift vs sphere-step rank deficit (CPU)

Harness `v30.py` (shipped path: `xarch_common.run`, engine `hyperp` preset with the compiled core, `EngineOptimizer`);
ViT depth 2, patch 4, 16×16 CIFAR-10, batch 16, 150 steps, base lr at width 64. PREREG.md (+ amendment 1) and
prediction.md were committed before the grid was read.

**Rank probe (lr 2^-5, 3 seeds).** Median stable rank of the hidden MuonH sphere steps: 24.8 / 34.1 / 45.0 / 55.2 at
widths 64-512 (r/width 0.39 → 0.11); g = 0.387, frozen **D_pred = -0.31 oct/doubling**.

**Sweep (2^-7..2^-4, 3 seeds; 2^-3 incomplete at 512 at the deadline and excluded).** Every width's optimum is bracketed at
grid 2^-5; parabola optima -5.25 / -5.26 / -5.02 / -4.97. **D_meas = +0.11** (per seed +0.13, +0.18, +0.06).

**Verdict.** The frozen prediction misses by 0.42 octaves with the wrong sign: a strong rank deficit (g ≈ 0.39) coexists
with no negative drift, so "drift ∝ rank deficit" (via ||D||_op = ||D||_F/√r) is contradicted at this scale. By
PREREG's letter this falls under "no negative drift reproduced" (inconclusive for the original -0.18..-0.28 observation,
measured at 32×32, 2000 steps, batch 128); for the hypothesis it is a failed frozen prediction.

**Control: not achieved.** The Gaussian-teacher control was not full rank (g = 0.31, D_pred -0.35): batch 16×16 tokens
= 256 < width 512 caps the step rank, and its val loss barely moved (2.27-2.28 vs ln10). Its sweep was stopped for
compute after the probe; no control drift is reported. A valid control needs tokens per batch ≫ width.
