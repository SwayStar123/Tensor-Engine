# F200-V12 report: AdamW equilibrium under the engine's decay coefficients

Master bbf02df, verified core built. 81 runs, 0 errors, ~107k steps. Prereg: `PREREG.md`; tables: `tables.md`
(`analyze.py` over `results/fleet_V12/runs.jsonl`, gitignored); runs: `adamw_equilibrium.py run`.

## Verdicts (prereg rules, tolerances unchanged)

| | verdict | numbers |
|---|---|---|
| P1 theta_eq width/depth-invariant | **VOID (no power)**; by the slope rule alone it would read REFUTED | max abs slope 0.42; plant slopes -5.9..+0.43, not the predicted 0.25 |
| P2 t_eq ~ 1/(lr wd) | **CONFIRMED**, on few groups | median slope -1.01; equal-product ratio 0.94 |
| P3a `init` holds the Frobenius ratio | **NOT HELD** | width slope of F up to +3.6; F = 3e-4..0.25 on block matrices |
| P3b aligned share ~ n^1/2 | **WEAKER** | median width slope +0.19; unembed +0.45..+0.47 |
| Control `Sphere(ADAM)` | F flat (abs(F-1) <= 1.3e-7, every matrix, size, checkpoint) | theta flat except unembed (early / plateau 2.2..2.5) |

## What the runs show

- The random-walk equilibrium theta = sqrt(2 lr wd) (0.141 here) is not what these runs sit at. Measured theta_eq is
  0.028 on embed (0.2x), 0.0056 on unembed, 5e-4..1e-3 on W_v / W_o / W_up / W_down (~0.5%), and ~2.5e-8 on W_q / W_k,
  whose norm falls to 3.6e-4 of init = exp(-lr wd T): pure decay, no effective step. Why is not established here
  (untested candidates: steps that are a steady drift not a random walk; Adam steps below lr under eps).
- P1, where the statistic resolves: embed, unembed, W_q, W_k have width and depth slopes within +-0.025 (seed std
  <= 0.024). The four block matrices' slopes are seed noise (std 0.1..0.9), which is what trips the rule.
- Plant: the engine-read sqrt(2 lr wd) carries the planted +0.25 exactly, but the measured theta does not follow it
  (embed +0.43, unembed -0.05, block matrices -5.7: the width-4 plant run degrades, loss 2.4 vs 1.35). So this
  statistic cannot certify the wd exponent at these settings; the loss did see the plant.
- P2: only embed, unembed (and W_q / W_k at two points) have a resolvable warmup; their t_eq is 79..108 / 287..708 /
  1547..3080 steps at lr wd = 0.04 / 0.01 / 0.0025. The init-overlap e-folding time x lr wd is 0.96..1.10 for most
  groups (near-tautological: it is the decay factor). The wd 4 runs are short (250 steps, loss 2.9).
- P3: under `init` only unembed keeps F ~ 1.1..1.3, and there A grows with slope +0.45..+0.47, as predicted. The
  block matrices are not at an init-radius equilibrium at all (F << 1, rising steeply with width as lr wd falls like
  1/width), so the prediction is untested for them. The default arm shows the same unembed slope (+0.43..+0.45): the
  growth is not specific to `init`.

## Deviations from the prereg (all made before the grid ran, after the 100-step speed run)

- `init` arm base wd 4 -> 1: at wd 4 the width-4 depth-2 speed run collapsed (loss 3.38, near ln 32).
- `init` run cap 6000 -> 2400 steps (width 4 ran 6 horizons, above the 5-horizon exclusion); checkpoints 200 -> 100;
  plant at depth 1 only; sphere runs 300 steps. All for the time budget.
- In `tables.md` P2, `-` also covers a t_eq that never settled (NaN), not only "no resolvable warmup".

## Not done
No second pass at smaller lr wd or eps to reach the random-walk regime, which is what P1 and P3 need to be tested.
