# F200-V05 report: the hidden gradient behind a CE head is K^0, not K^1/2

Verdict: **DONE, K^0**. All four CE cells sit in the derivation's band; plant and control pass. Predictions were
frozen in `PREREG.md` (commit 2496a55) before `measure.py` ran. Full tables: `tables.md`; raw: `results.json`.

## Result (slope of log seed-mean g_h on log K, K = 64..16384, n = 128, 3 seeds)

| cell | init | after 30 Adam steps | band |
|---|---|---|---|
| CE, uniform targets | +0.001 | -0.007 | derivation [-0.10, 0.10] |
| CE, Zipf targets | +0.000 | -0.008 | derivation [-0.10, 0.10] |
| plant (sum of K BCE terms) | +0.537 | +0.504 | [0.40, 0.60] at init: pass |
| control, MSE (K >= 512) | -0.028 | -0.127 (reported only) | [-0.10, 0.10] at init: pass |

g_h under CE is 0.0505 at K = 64 and 0.0509 at K = 16384 (uniform, init); seeds agree within 2%. fc2's weight
gradient is as flat (slopes -0.005 to -0.018). Neither engine band (K^1/2, K^1) is near.

## What the engine reads (`engine_read.log`, master bbf02df)
Without the verified core (its build failed here: the image has no GMP >= 6.3 and apt has no `libgmp-dev`) and at fixed
width, the engine gives fc1/fc2 `Derivation.grad` and Adam eps ∝ **classes^1** behind CE, not the K^1/2 the task
states; with a width axis it refuses (`propagation share for head.weight ... without the verified core`). The reading
with the core was not obtained. Either exponent is refuted by the measurement.

Cause: `objectives.seed` returns one per entry under CE's feature sum, and the backward pass then propagates K entries
of Theta(1) through the head. The rule's own note says CE's cotangent "is RMS classes^-1/2 (l1 at most 2)", but the
seed does not use it. Since ||W^T (p - e_y)|| <= 2 max_k ||W_k||, the hidden gradient is K^0 whenever head rows are.

## Consequence for upstream Adam eps
eps tracks the gradient, so the engine's upstream eps grows with K while the gradient does not. Rerunning CE/uniform
with fc1/fc2 eps = eps0 (K/64)^e (eps0 = fc2's gradient RMS at K = 64), fc2's 30-step displacement:

| e | K = 64 | K = 16384 | slope |
|---|---|---|---|
| 0 | 0.00594 | 0.00451 | -0.044 |
| 1/2 | 0.00594 | 0.000547 | -0.429 |
| 1 (engine, coreless) | 0.00594 | 0.0000364 | -0.932 |

An eps ∝ K^1/2 or K damps upstream layers into the SGD regime with a step ∝ K^-1/2 or K^-1: at K = 16384 fc2 moves
11x or 163x less than at K = 64, so a base eps tuned at small K does not transfer along classes. The K^0 eps keeps it
within 24% (preregistered: 25%, so only just).

## Caveats
- Small MLP, n = 128, torch default init, CPU, 30 steps; no transformer, no weight tying.
- The e > 0 displacements fall 20-25% faster than the preregistered (1 + (K/64)^e)^-1 form (reported in `tables.md`).
- The MSE control drifts after training (slope -0.127 over K >= 512, -0.39 over all K): its gradient shrinks as the
  small-K models fit; at init it matches sqrt(1 + n/K) within 0.4% for K >= 512 (10-22% above it for K <= 128).
- The plant's fc2 weight-gradient slope at init is 0.65, above its g_h slope (0.54); g_h was the frozen statistic.
- No engine, test or doc file was changed. A fix belongs in the seed (CE's cotangent law over a scaled class dim).
