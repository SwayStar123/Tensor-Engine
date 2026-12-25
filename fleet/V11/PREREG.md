# F200-V11 preregistration: which clock does a warmup transfer on?

Written before any confirmatory run (master bbf02df). Script: `warmup.py`.

## Predictions (given by the task, not derived by the engine)

- P1. A *profile* warmup (it shapes the trajectory; the run is stable without it) transfers as a fraction of training.
- P2. A *stability* warmup (it avoids early damage at a peak lr the run cannot take cold) transfers in steps.
- P3. Warmup parameters are width-invariant in the engine's parameterisation.

## Setup

- Model: the engine's `deep_transformer(pos_embed=True)`, `derive_for(..., ADAM)`, `GraphModel`, `param_groups`
  (stock Adam, betas (0.9, 0.99) at every batch: the fixed memory class; eps base 1e-12). Base d_model 32, 2 heads,
  d_ff 128, 2 blocks, context 32.
- Data: a fixed sparse order-2 Markov source over 16 symbols, fresh samples every step; loss = cross-entropy on 1,024
  held-out sequences at the end. A non-finite loss counts as ln 16 and is flagged.
- Schedule: lr(t) = peak x min(1, (t+1)/W) x (0.1 + 0.9 cos-decay on t/T). Only W moves.
- Conditions (width ratio, batch, steps T): ref (1, 8, 400); duration4 (1, 8, 1600); width8 (8, 8, 400);
  batch16 (1, 128, 100), which has duration4's tokens, peak lr x4 (the engine's lr ~ B^1/2 at fixed tokens).
  Duration: the engine leaves gamma_D unasserted, so the peak lr is held across duration (stated).
  Depth is not varied (time budget); P3 is tested along width only.
- Roles = peak base lr, fixed from a disclosed pilot (ref condition only, seed 100, W in {1, 50}, lr 0.003..1):
  profile 0.03 (the best cold lr; warmup changed the loss by < 0.01), stability 0.1 (cold 1.03 vs 0.71 at W = 50).
- Seeds 0, 1, 2 for every cell. W grids are in `warmup.py` (`CONDITIONS`), fixed now.

## Analysis (fixed now)

- Selected warmup in a source condition: profile role, W_opt = argmin of the seed-mean loss; stability role,
  W_min = the smallest W whose seed-mean loss is within 0.02 nats of the role's best.
- Transfer source -> target under a clock: steps, W unchanged; fraction, W x T_target / T_source; (batch arm only)
  slope, W x peak ratio = 4W. Mapped values snap to the nearest target grid point in log W.
- Arms: duration up (ref -> duration4), duration down (duration4 -> ref), batch (duration4 -> batch16),
  width (ref -> width8, where the clocks coincide).
- Regret of a clock = target loss at the mapped W minus the target's best seed-mean loss. A difference between two
  clocks is *measurable* if the paired per-seed difference has the same sign in all 3 seeds and its mean exceeds
  0.01 nats.
- Also reported: W_opt / W_min estimated directly in every condition and the implied exponent
  log(W_target / W_source) / log(T_target / T_source) (0 = steps, 1 = fraction).

## Verdicts

- P1 supported: in the profile role the fraction clock measurably beats the steps clock in at least one duration
  direction and never measurably loses. Refuted: the steps clock measurably wins. Otherwise undetermined (the control
  has no power: the profile warmup does not matter enough here).
- P2 supported: in the stability role the steps clock measurably beats the fraction clock on duration down and does
  not measurably lose on duration up. Refuted: fraction measurably wins. Otherwise undetermined.
- Batch arm: reported per role with the same rule (steps vs fraction vs slope); it does not enter P1 / P2's verdict
  because "steps" and "constant slope" differ there and the task's statement does not separate them in advance.
- P3 supported: for both roles the unchanged W has regret <= 0.02 at width8 and the directly estimated W is within
  one grid step of ref's. Refuted otherwise. Width has no wrong-clock control (the clocks coincide).
- Control ("the wrong clock must lose measurably") passes for a role iff its supported verdict above is reached.
