# Pre-registration: the depth exponent of the branch-output factor, measured directly

Committed before any measurement run (only the pilot below ran). It tests the two post-hoc readings of
`research/attnres_depth/REPORT.md` ("Post-hoc: the branch-output factor itself"): on Block AttnRes the best wo / w2 factor
falls with depth (exponent ≤ −⅓ against the engine's 0); on pre-norm it rises against CompleteP's L^-1 (≈ L^-0.44 ± 0.20).

## Models and training (unchanged from `research/attnres_depth/PREREGISTRATION.md`)

`research/attnres_depth/models.py`, width 64: **attnres** (Kimi K3's Block AttnRes wiring, one layer per block, the
shipped `depth_stack` / `depth_read` / `depth_push`) and **prenorm** (the same layers on a pre-norm stream). Byte-level
CPython stdlib source, Adam (0.9, 0.99), base ε 1e-8, no decay, batch 32 × 64, 5% warmup + cosine, **400 steps** (pilot
below). Val loss (256 held-out windows) selects; test reported alongside. Engine at this branch's base (`958e2b5`),
unchanged: trace → `derive_for(ADAM)` (`unresolved == []`) → `parameterize(MultiplierFree)` → `init_` /
`param_groups` (`attnres_depth/run.build`, engine arm).

## The quantity

The branch outputs are wo and w2 (they write the block's sum / the stream). On top of the engine, their init std and lr
are multiplied together by 2^(k + δ log2(L/4)): δ = 0 is the engine arm, δ ≠ 0 the control. For each depth L the scan
finds k*(L), the optimal k. The **measured exponent** is e = e_declared + b, where b is the slope of k* against log2 L
and e_declared is the arm's own exponent on the branch-output init and lr (engine + δ).

## Predictions (exponent of the branch-output init and lr factor in L)

Engine exponents as dumped from the derivation at `958e2b5` (init_std / lr / ε of `blocks.*.mixer.wo`, `blocks.*.mlp.w2`):
attnres 0 / 0 / −1, prenorm −1 / −1 / 0. CompleteP: `docs/papers/completep.md` §4.1 Table 1, α = 1: branch multiplier
m_L^-1, every lr depth-free, so in the multiplier-free gauge init and Adam lr × L^-1 (applied to AttnRes by analogy,
as in `attnres_depth`).

| model | arm | declared e | engine predicts e | CompleteP predicts e | slope b if the engine is right |
|---|---|---|---|---|---|
| attnres | engine (δ = 0) | 0 | **0** | **−1** | 0 |
| prenorm | engine (δ = 0) | −1 | **−1** | **−1** | 0 |
| prenorm | control (δ = −1, deliberately wrong) | −2 | −1 | −1 | +1 |

## Measurement

- L ∈ {4, 8, 16, 32}; base lr fixed per model at the engine-tuned L = 4 optimum at 400 steps with k = 0, from the
  pre-registered sweep of `attnres_depth` (val optima −7.85 and −5.57), on its half-octave grid: **attnres 2^-8,
  prenorm 2^-5.5** (the same lrs as the post-hoc scan).
- **Fresh seeds** (the post-hoc scan used 0, 1, 2 and runs are deterministic): engine arms 10, 11, 12; control 20, 21, 22.
- k on an integer (octave) grid. L = 4: 5 points centred on the pilot's / post-hoc optimum, attnres 0..4, prenorm
  −3..1 (centre −1, the post-hoc −1.51 rounded toward 0). Other L: 5 points centred on the arm's own L = 4 seed-mean
  optimum rounded (the arm's prediction: k* fixed in its own coordinates). Any grid grows by 2 points past an edge while
  the seed-mean minimum sits on it (bounds |k| ≤ 6). A diverged run scores ln 256. `scan.py`.
- **Not-flat check at L = 4** (the pilot's criterion): the seed-mean L = 4 curve's quadratic fit is convex with its
  vertex inside the window, and the curve 2 octaves either side of the argmin is higher than the minimum by more than
  2 SE (SE of the difference over seeds). If it fails, the result is reported as "L = 4 flat" alongside the verdict.

## Fit

- k*(L, seed): vertex of a quadratic in k fitted to that seed's val over the argmin ± 2 grid points (5 points), clamped
  to the window and flagged if not convex or outside (`analyze.fit_optimum`).
- b: OLS slope of the 12 per-(L, seed) k* on log2(L/4); **SE: the OLS standard error (10 df)**. Reported alongside: the
  slope of the seed-mean-curve optima, the three per-seed slopes, and the test-loss fit.

## Pass criterion (per model, per prediction)

**Pass**: |e_measured − e_predicted| ≤ 2 SE **and** SE ≤ ¼. SE > ¼ is "underpowered" whatever the point estimate.
Otherwise **fail**.

## The test can fail: the control arm

prenorm with δ = −1 (declared −2: the branch outputs shrink an extra L^-1, deliberately wrong under both the engine and
CompleteP). Its grids are centred on its own declared prediction, so at L = 32 the optimum sits 3 octaves (if the
engine is right) or about 1.7 octaves (if the post-hoc −0.44 holds) from its starting centre; the edge-growth rule must
find it. Required: (a) the control's measured e agrees with the prenorm engine arm's within 2 combined SE (the fit
recovers the planted offset: its slope is the engine arm's + 1), and (b) its own declared −2 fails the pass criterion.
If (a) or (b) fails, the whole result is reported as "the measurement cannot detect a wrong exponent" and no verdict is
drawn. The control runs on prenorm only (budget: attnres at L = 32 costs ≈ 1400 s per run against ≈ 250 s).

## If an engine prediction fails: the stated assumptions, measured directly

Every run probes a fixed 8-sequence batch at 0, 5, 10, 25, 50, 100% of training (`train.py`). Reported for the engine
arms at k = the arm's L = 4 centre, seed means, per L:

| assumption (engine) | probe | holds if |
|---|---|---|
| `uncorrelated depth sources` (attnres; at init) | mean pairwise cosine of the RMS-normalised sources of each read (n ≥ 2) | |cos| ≤ 0.05 at step 0 at every L (the assumption is stated at init; its value over training is reported) |
| `query update as a readout` (the reads stay spread, weights ~ 1/n) | n_eff / n per read, n_eff = exp(entropy); n × max weight | at the end of training n_eff / n ≥ ½ at every L and its log-log slope in L is ≥ −0.1 (no concentration growing with depth) |
| `depth coherence policy` (HORTH: a block's write orthogonal to its input at init; blocks' changes summed as a residual sums its branches) | cosine of each block's write with its input (stack mean / stream) at step 0; \|Σ_b Δw_b\| / Σ_b \|Δw_b\| over blocks (1 coherent, L^-½ independent) | write-input |cos| ≤ 0.1 at step 0; the sum ratio's log-log slope in L lies within ±0.1 of 0 at the end of training |

The departure is attributed to the assumption whose probe fails and whose depth trend has the sign of the departure
(a falling optimum means the branch's effect grows with L faster than the derivation counts: weights concentrating, or
changes summing more coherently than counted). The same probes (coherence, write-input cosine) are read for prenorm
against α = 1 if prenorm fails. A further consistency check, reported but not a criterion: at fixed k the final hidden
state's relative change from init should not trend with L if the exponent is right.

## Pilot (ran before this file; recorded, not part of the measurement)

attnres, L = 4, lr 2^-8, seeds 0 and 1, k ∈ {−1..5}, at 400 and 1000 steps (`attnres_depth/run.py --branch`). Val per
k (seed mean):

| steps | −1 | 0 | +1 | +2 | +3 | +4 | +5 |
|---|---|---|---|---|---|---|---|
| 400 | 2.1212 | 2.0615 | 2.0292 | 2.0237 | 2.0242 | 2.0613 | 2.0943 |
| 1000 | 1.7303 | 1.7017 | 1.6792 | 1.6709 | 1.6859 | 1.6872 | 1.6786 |

The post-hoc scan's L = 4 "plateau" was its grid stopping at +3: at 400 steps the surface rises 0.04 nats 2 octaves
past the minimum (+4, +5) and 0.04 below it (0), against a per-run seed spread of ≈ 0.03. At 1000 steps it is flatter on
the high side (+5 within 0.008 of the minimum) and costs 2.5×. So **400 steps**; the L = 4 attnres grid starts at 0..4.

## Budget

≈ 16 CPU-hours: attnres 15 runs per depth (≈ 2040 s per (k, seed) over the four depths), prenorm 2 arms × 15 runs per
depth (≈ 470 s), plus growth. Order: L = 4 cells, then every other cell longest first. Anything not run is reported.
