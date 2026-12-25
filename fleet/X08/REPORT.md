F200-X08 | DONE | Blind and engine agree on every batch exponent; engine is right on duration (lr D-power is open, tuned slopes near its matched horizon, not my blind D^-1)

# F200-X08: blind batch/duration exponents vs `tensor_engine/sde.py`

Master bbf02df. Blind derivation: `BLIND.md` (commit 409c84b, made before reading the engine). Engine values:
`engine_table.py` -> `engine_table.txt` (verified core built). Experiment: `duration_sweep.py`,
`lion_slow_sweep.py` -> `*.json`. `B` batch, `D` samples seen, `K = D/B` steps (same convention both sides).
Engine scale: `TrainingScale.noise_dominated` (A ~ sigma D^-1/2); gamma_D = its `duration_exponent`.

## Table (noise-dominated; identical for all 6 MLP-2 and all 19 transformer parameters, both sides)

| quantity | blind | engine | verdict |
|---|---|---|---|
| lr, B-power: SGD / SGD+mom fixed | 1 | 1 | agree |
| lr, B-power: SGD heavy ball, slow | 2 | 2 | agree |
| lr, B-power: Adam (any class) | 1/2 | 1/2 | agree |
| lr, B-power: Lion, Muon fixed / slow | 1/2 / 1 | 1/2 / 1 | agree |
| lr, D-power: SGD, Adam, Lion/Muon fixed | -1 | undetermined, gamma_D in [-1, 0]; matched -1/2 | **engine right** |
| lr, D-power: SGD heavy ball slow | -2 | gamma_D - 1 (matched -3/2) | same disagreement (gamma_D) |
| lr, D-power: Lion / Muon slow | -3/2 | undetermined; matched -1 | **engine right** |
| Adam eps | B^-1/2 D^0 | B^-1/2 D^0 | agree |
| Muon eps, fixed | B^-1/2 | B^-1/2 | agree |
| Muon eps, slow | D^-1/2 (EMA form assumed) | B^-1 D^1/2 | agree up to form: engine's heavy-ball sum has gain D/B |
| 1-beta1, 1-beta2 slow / fixed | B D^-1 / 1 | B D^-1 / 1 | agree |
| hybrid (Adam) | not derived blind | beta1 fixed, 1-beta2 ~ B/D, lr as Adam | no blind value |
| per-step decay (theta -= l theta) | B D^-1 | B D^-1 | agree |
| decay multiplied by lr (AdamW, SGD) | (B/D)/lr with gamma_D = -1 | (B/D)/lr | differs only through gamma_D |

At `duration_exponent=-1` the engine reproduces every blind lr and decay entry except slow Lion/Muon.
SGD hybrid, Lion hybrid, Muon hybrid are refused (no running second moment), as they should be.

## The disagreements

**1. lr along D.** Blind kept the drift time `lr * K` fixed at a fixed mean gradient A, so the temperature falls
like 1/D: one end of a family, not the tuned optimum. The engine balances drift and diffusion (A ~ sigma D^-1/2 at
the tuned point), calls gamma_D not graph-determined, names -1 "transport-limited" and -1/2 the matched horizon.
Cleaner derivation: with diffusion displacement `lr^2 K` (Adam) held Theta(1), lr ~ K^-1/2; holding drift alone
ignores that a colder run can afford a larger step. The engine's position is the correct one.

**2. Slow Lion/Muon along D.** Blind D^-3/2 is the same fixed-A drift argument. On the engine's family my own
sign-saturation formulas give drift `lr sqrt(B n) (A/sigma) K = lr D/B` and diffusion `lr^2 K n = (lr D/B)^2`
(n = D/B): both give lr ~ B/D, the engine's matched -1. Engine right; blind premise (fixed A) wrong.

## Experiment (3 seeds; online teacher-student 2-layer ReLU MLP, width 64, label noise 1, constant lr)

Tuned lr = argmin over a half-octave grid of the seed-mean final population loss; slope over 4 points spanning
64x in D (B = 16) or B (D = 65536). In brackets: slopes of each seed's own argmin.

| optimizer | D-slope of tuned lr | blind | engine matched | B-slope | blind = engine |
|---|---|---|---|---|---|
| SGD | -0.37 [-0.20, -0.38, -0.48] | -1 | -1/2 | 1.04 [1.30, 1.00, 1.08] | 1 |
| Adam (fixed betas) | -0.65 [-0.53, -0.30, -0.65] | -1 | -1/2 | 0.60 [0.40, 0.68, 0.60] | 1/2 |
| sign (Lion, fixed) | -0.49 [-0.50, -0.53, -0.50] | -1 | -1/2 | 0.45 [0.35, 0.45, 0.55] | 1/2 |
| sign of EMA, 1-beta = 8/K (Lion slow) | -0.81 [-1.10, -1.05, -0.88] | -3/2 | -1 | 0.94 [1.23, 1.13, 1.08] | 1 |

Every D-slope lies in the engine's [-1, 0] band and nearer its matched horizon than the blind value; every B-slope
supports the shared batch exponent, including the memory-class split of Lion (1/2 fixed, 1 slow).

## Limits

- One toy task, last-iterate loss, half-octave lr grid, 4 points per slope: seed spread is about +-0.15 (up to
  0.35 for Adam along D), so the slopes separate -1/2 from -1 for sign and SGD but only weakly for Adam; they do not
  test that gamma_D is exactly -1/2, which the engine does not claim.
- A first slow-sign run hit the lr grid's lower edge and was discarded; `lion_slow_sweep.py` is its rerun on a
  lower grid.
- Not tested by experiment: eps, betas, weight decay (blind and engine agree), Muon, the transformer (engine
  schedules read only; uniform over its parameters), the signal-dominated regime.
- Muon's engine values needed `stationary_response="centred"` stated (as the repo's tests do).
- Full pytest suite not run (no engine/tests edits).
