# Hypothesis H on the optimizer switch: frozen predictions

Frozen before any training run. Engine at master `1f80f5e147` with the compiled verified core. The first-step
constants fixes (SGD cross term, Adam sign-norm overcount) are not pushed: `origin/cr-int-calc-2` has no descendant
branch on 2026-12-25, so these are the shipped `step_constants`.

**H.** The engine's first-step response sizes per parameter class and optimizer transform predict the ratios of
loss-optimal per-class lrs between optimizers: `m*_O,g = m*_adam,g * ratio_O,g`.

## Setup (`common.py`)

- `mlp`: `model_zoo.models.mlp(2)` (relu, biases), in 32, hidden 128, out 16, batch 64, fixed tanh teacher labels.
- `lm`: `model_zoo.models.gpt(2)`, d_model 64, 4 heads, vocab 256, context 32, batch 16, bytes of this repository.
- Shipped path: `GraphModel`, `param_groups`, `EngineOptimizer`; float64; constant lr; no weight decay; betas
  (0.9, 0.99), eps 1e-12; Muon's momentum 0.95.
- Classes from `param_geometry` predicates: vector, lookup, readout, hidden. A run's hyperparameters are one
  multiplier per class on the engine's rendered lr at base lr 1.
- Horizons T = 1, 4, 16, 64, 256, 1024 steps, each with its own runs of exactly T steps. Loss: held-out mean
  cross-entropy.

## Predictors (`predict.py`; numbers in `frozen/predictions_*.json`)

| name | ratio | reading |
|---|---|---|
| `gain` (H, primary) | gain_adam / gain_O | equal first-order loss decrease, `StepConstants.group_constants` |
| `rms` | rms_adam / rms_O | equal function-space step size |
| `greedy` | greedy_O / greedy_adam | one-step quadratic optimum of the class alone |
| `fro` | fro_adam / fro_O | equal parameter-space step (Moonlight's matching at step one) |
| `stat_gain`, `stat_rms` | the above times a filter factor | below |

`stat_*` is my addition, not an engine output: the same first-step ratios times the transforms' stationary filter
factors in the noise-dominated limit (per-entry gradient s + sigma xi_t, |s| << sigma, i.i.d. over steps). Aligned
step over the first step's: Adam sqrt(pi/2) = 1.253, Lion 8.43, Muon 5.74, SGD 1. Size: Adam
sqrt((1 - b1)/(1 + b1)) = 0.229, the others 1. Closed forms from the executed filters, nothing measured. A
signal-dominated gradient gives factor 1, so `gain` and `stat_gain` bracket the filter's effect.

MLP ratios (multiplier of O over Adam's):

| O | class | gain | rms | greedy | fro | stat_gain | stat_rms |
|---|---|---|---|---|---|---|---|
| lion | all four | 1 | 1 | 1 | 1 | 0.149 | 0.229 |
| muon | vector (runs Adam) | 1 | 1 | 1 | 1 | 1 | 1 |
| muon | lookup | 9.99 | 10.8 | 11.7 | 13.7 | 2.18 | 2.48 |
| muon | readout | 13.4 | 20.7 | 32.1 | 13.3 | 2.92 | 4.76 |
| muon | hidden | 19.0 | 31.8 | 53.3 | 17.5 | 4.15 | 7.30 |
| sgd | vector | 53.9 | 43.5 | 35.0 | 86.7 | 67.6 | 9.97 |
| sgd | lookup | 677 | 722 | 770 | 975 | 849 | 166 |
| sgd | readout | 44.9 | 39.2 | 34.2 | 58.7 | 56.3 | 8.99 |
| sgd | hidden | 138 | 135 | 131 | 177 | 173 | 30.9 |

LM ratios, frozen in two commits (amended 2026-12-25 before any LM run; the MLP runs were done):

- **Lion** (this commit, before any LM run): its first step is Adam's sign step, so every first-step ratio is 1 for
  all four classes by construction (as the MLP's computed numbers show), and `stat_gain` = 0.149, `stat_rms` = 0.229.
- **Muon**: needs `step_constants` on the GPT, whose certified softmax quadrature had not returned after 45 minutes
  on the box. Its ratios are appended (with `frozen/predictions_lm.json`) in a commit that precedes every LM Muon
  run; LM Adam and Lion runs start before it. If it does not return, the LM has no Muon arm.
- LM budget cuts (a step costs ~0.15 s on the executor): horizons 1, 4, 16, 64, 256, 512; held-out batch 128
  windows; the descents at T >= 256 start at the previous horizon's optimum with at most two rounds; no SGD arm.

## Measurement (`sweep.py`, `arms.py`)

- Optimum per (model, optimizer, T): coordinate descent over the four class multipliers on 1.5x grids, seeds 0-2,
  vertex of the parabola through the grid minimum and its neighbours; a global 2x scan (or, for the LM at
  T >= 256, the previous horizon's optimum) starts it.
- Regret per (model, O, T), fresh seeds 100-107, paired by seed: loss at the predicted multipliers minus loss at
  O's own measured optimum, in nats, against the seed sd of the loss at the optimum.
- Arms: each predictor above; `copy` (Adam's multipliers unchanged, ratio 1); `perm` (the `gain` ratios permuted
  across classes: the three cyclic shifts, the negative control); `geo` (the geometric mean of the `gain` ratios
  applied to every class: the global part without the per-class part).

## Frozen criteria

- H passes at a horizon if, for Muon and for SGD, every class with a resolved optimum (on both sides of the last
  sweep's minimum some point is higher by more than twice the standard error of the seed-paired difference; amended
  after the MLP runs: the unpaired seed sd is dominated by the init loss's spread and resolved nothing) is within 1.5x of `gain`'s prediction **and** the `gain`
  arm's regret is at most twice the seed sd. Lion's `gain` ratio is 1 (its first step is Adam's): it passes if
  Lion's optimum is within 1.5x of Adam's.
- The negative control has power at a horizon if the `perm` arms' mean regret exceeds twice the seed sd; H is
  credited there only if `gain`'s regret is below `perm`'s by more than that.
- Reported regardless: at which horizon each predictor stops passing, and whether the large global part (`geo`
  against `copy`) survives where the per-class part does not.

## Expectations (stated, not criteria)

From the red team's regime table: `gain` should hold at T = 1 and fail by T = 16-64; if response matching holds at
all past step one, `stat_*` should replace it there (Lion's optimum ~4-7x below Adam's, Muon's ratios ~4.5x below
`gain`); at T = 1024 neither is expected to place every class within 1.5x.
