# F200-V11 report: which clock does a warmup transfer on?

`F200-V11 | NEGATIVE | stability warmup: steps beats fraction (supported); profile-as-fraction and width invariance fail their preregistered rules`

Setup, analysis and verdict rules: `PREREG.md` (committed before the runs). 198 runs, 3 seeds per cell, no
divergence (no non-finite loss). Full table: `analysis.txt` (`python fleet/V11/analyze.py`).

## Verdicts (by the preregistered rules)

| Prediction | Verdict | Evidence |
| --- | --- | --- |
| P1 profile = fraction of training | **Refuted, weakly** | duration down: steps beats fraction by 0.012 nats, all 3 seeds; duration up: no measurable difference (0.002) |
| P2 stability = steps | **Supported** | duration down: steps beats fraction by 0.120 nats, all 3 seeds; duration up: no difference (0.000) |
| P3 width-invariant schedule | **Refuted by the rule** | unchanged W has regret 0.001 / 0.000 at width x8, but the stability role's W_min moves 200 -> 50 (two grid steps) |

Wrong-clock control: passes for the stability role, fails for the profile role (the fraction clock is the one that
loses there).

## What the numbers say beyond the verdicts

- **No profile role was realised.** At the best cold lr the loss is flat in W (ref: 0.593 to 0.627 with seed sd
  0.02 to 0.05; duration4: 0.455 to 0.457 up to W = 400). P1's refutation rests on a 0.012 nat gap just over the 0.01
  threshold; read it as "no fraction-clock optimum found", not as a strong steps-clock result.
- **The needed stability warmup is not constant in steps either.** W_min is 200 at T = 400 and 50 at T = 1600
  (implied exponent -1): a longer run recovers from early damage, so the steps clock still has 0.218 nats regret going
  down. W_min at T = 400 sits at the grid edge (T/2), so its true value is censored.
- **Batch x16 (fixed tokens, peak lr x4):** the fraction clock fails badly in both roles (regret 0.75 and 1.66 nats).
  In the stability role constant slope (4W) beats constant steps by 0.060 nats, all 3 seeds; the direct W_min doubles
  (50 -> 100). At batch 128 the "profile" lr also needs a warmup (cold 1.61 vs 0.61), so that role is a stability
  role there.
- **Width:** the wide model is far less sensitive to a cold start (0.12 nats at width x8 vs 0.60 at ref), so the
  shortest safe warmup shrinks while the transferred W costs nothing.

## Limits

- Depth was not varied; one task (order-2 Markov, 16 symbols), one architecture, tiny runs (100 to 1,600 steps).
- Betas held at (0.9, 0.99) across batch (fixed memory class) and the peak lr held across duration (gamma_D
  unasserted): both stated choices, not derived.
- The predictions are the task's, not engine derivations; nothing here is an input to the engine.
- Setup needed the verified core (`tools/build_core.py`; elan, libgmp-dev, libuv1-dev) and `pip install -e .`.
