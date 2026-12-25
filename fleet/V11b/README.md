# F200-V11b: warmup clock transfer, nine-cell slope test — NEGATIVE (underpowered, control does not lose)

Master bbf02df, shipped engine path with the verified core built (no engine warnings). Protocol: `PREREG.md`
(committed before any run; addendum 1 fixes the base constants from the pilot; addendum 2 is a post hoc follow-up).
Raw: `pilot.json` (72 runs), `main.json` (810), `followup.json` (432). Scores: `summary_main.json`,
`summary_followup.json` (`python analyze.py X.json summary_X.json`). Reproduce: `python run.py pilot pilot.json`,
`python run.py main main.json 0.032 0.064`, `python run.py main followup.json 0 0.128`. 3 seeds per point.

## Scores (frozen analysis)

| prediction | main (η_P 0.032, η_S 0.064) | follow-up, post hoc (η_S 0.128) |
|---|---|---|
| P2 stability = steps clock, cells passing | 5/9 (2 uninformative, W* = 0) | 6/9 (1 uninformative) |
| P1 profile = fraction clock | 4/9 (1 uninformative) | not run |
| control S, wrong − right clock, forward | +0.0030 ± 0.0021 (n = 7): does not lose | −0.0010 ± 0.0049 (n = 8): does not lose |
| control S, reverse | +0.0039 ± 0.0007 (n = 2 cells only) | +0.0029 ± 0.0061 (n = 2) |
| control P, forward / reverse | +0.0019 ± 0.0012 (n = 8) / +0.0030 ± 0.0012 (n = 2) | — |
| P3 width invariance (width-16 argmin admissible at ×2, ×8) | S 6/12, P 5/12 | S 10/12 |
| P4a stability W* ∈ {20, 40} | 5/18 | 7/18 |
| P4b lr·s_ent no worse than tuned linear | 10/18 | 14/18 |

No prediction is confirmed and none is cleanly refuted: the test lacks power.

## Why it lacks power

- The loss is nearly flat in W. Typical spread over the whole W grid is 0.005–0.02 nats against paired SEs of
  0.002–0.01, so the argmin is mostly seed noise (argmins jump between 0 and 320 in neighbouring cells) and the
  admissible sets cover most of the grid. Pass counts near half are what a flat curve gives.
- The frozen rule for η_S picked the weakest lr with any effect (+0.013). The profile role at the no-warmup-optimal
  cosine peak shows no interior optimum that stands out of noise; at 4·K0 and batch ≥ 16 both roles drift toward the
  longest warmup (W = 320 is the grid edge in 5 cells), a trend the frozen grid cannot resolve.
- An over-long stability warmup costs nothing measurable here, so the fraction clock (4·W*) does not lose forward.
  The only direction in which the wrong clock can lose (too short) is the reverse one, scorable in 2 cells.

## What the follow-up does show (descriptive, post hoc, 2 cells)

At η_S = 0.128 a real no-warmup penalty exists only at batch 4, widths 16 and 32:

| cell | K | W = 0 | 5 | 10 | 20 | 40 | 80 | 160 | 320 |
|---|---|---|---|---|---|---|---|---|---|
| b4 w16 | 200 | 3.416 | 3.345 | 3.362 | 3.186 | 3.178 | 3.189 | | |
| b4 w16 | 800 | 3.351 | 3.287 | 3.087 | 3.101 | 3.102 | 3.081 | 3.083 | 3.084 |
| b4 w32 | 200 | 3.363 | 3.159 | 3.159 | 3.138 | 3.150 | 3.139 | | |
| b4 w32 | 800 | 3.184 | 3.057 | 3.069 | 3.059 | 3.055 | 3.060 | 3.057 | 3.069 |

- The warmup needed to remove the penalty is 10–20 steps at width 16 and 5 steps at width 32 at both durations: it
  does not grow ×4 with K. This agrees with the steps clock (P2) and with the entrance order 3/(1 − β1) = 30 steps
  within a factor 1.5–6, in two cells; lr·s_ent is no worse than the tuned linear warmup (2 SE) in all 4 rows and
  better in the K = 800 rows.
- Against P3 as I read it: the penalty at fixed base lr is not width-invariant (W = 0 costs 0.24 at width 16, 0.20
  at 32, 0.018 at 128 for K0) and is absent at batch 16 and 64. So whether a stability warmup is needed, and its
  threshold (20 → 5 steps from width 16 to 32), moved with width and batch here. Two widths and one lr: an
  observation, not a finding.

## Deviations and limits

- Batch and duration: base lr held fixed (no SDE rescaling), as preregistered. Depth not varied.
- The follow-up lr was chosen after seeing the main run (addendum 2).
- Small task (loss 2.5–3.4 vs ln 32 = 3.47; K0 = 200 steps): the profile role may need longer training to show.
- A powered rerun needs a stability lr with a penalty in every cell (tuned per cell or scaled with batch), a finer
  W grid below 20, a threshold statistic (smallest W within band) in place of the argmin, and more seeds.
