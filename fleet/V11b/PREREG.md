# F200-V11b preregistration: warmup clock transfer (profile vs stability), nine-cell slope test

Written before any run other than a setup/step-time probe. Master bbf02df. Experiments validate; nothing here feeds the engine.

## Predictions under test (frozen; from the schedule-transfer derivation as given in the task)

- **P1 profile clock.** A warmup whose role is shaping the trajectory transfers as a *fraction of training*: tuned
  f* = W*/K is the same at duration K0 and 4·K0.
- **P2 stability clock.** A warmup whose role is avoiding early divergence transfers at *constant slope in steps*:
  at fixed peak lr the tuned W* (steps) is the same at K0 and 4·K0.
- **P3 width invariance.** Under the engine's parameterisation the tuned schedule parameter of either role is the same
  at width ×1, ×2, ×8 (depth is not varied here: no budget).
- **P4 entrance.** Adam's entrance under noise is s_ent(t) = sqrt(tanh(κ1 t / 2)), κ1 = 1 − β1 per step, with share
  ≈ 3/((1 − β1)K) of the run (30 steps at β1 = 0.9: 15 % of K0 = 200, 3.75 % of 800). Read here as: (a) the stability
  role's tuned W* is of order 3/(1 − β1) = 30 steps (pass: within a grid factor of 2, i.e. W* ∈ {20, 40}); (b) the
  parameter-free schedule lr·s_ent(t) is no worse than the best tuned linear warmup (same pass rule as below).
- Batch: the task states no batch law for the warmup; the tuned values per batch are reported, and P1/P2/P3 are tested
  within each batch. My reading (weaker, flagged): both are batch-invariant at fixed step count.

## Setup

- Model: the README's decoder quickstart (pre-norm, QK-norm causal attention, GELU MLP, 2 blocks, 2 heads, vocab 32),
  traced, derived (ADAM, CROSS_ENTROPY), initialised and given param groups by the shipped engine path
  (`fleet/V11b/model.py`); reference build width 16. If the verified core cannot be built in budget, the causal trace
  is refused; the fallback is a hand-written μP table from README "Scaling rules in plain language", reported as a
  deviation (not the shipped path).
- Data: fresh samples from a fixed synthetic source (next token ~ table[prev, prev2 mod 4], logits N(0, 2²)),
  16 positions; metric = cross-entropy on a fixed held-out set of 1024 sequences at the final step; non-finite or
  > ln 32 is recorded as ln 32.
- Cells: batch 4 × {1, 4, 16}, width 16 × {1, 2, 8}, duration K0 × {1, 4}, K0 = 200 steps (9 batch×width cells, each
  at two durations). Seeds 0, 1, 2 (init and data; paired across schedules). Adam betas (0.9, 0.99), base eps 1e-8,
  no weight decay. Base lr is held fixed across batch and duration (no SDE rescaling: the test isolates the warmup
  clock); width scaling is the engine's.
- Roles: **S (stability)** = linear warmup over W steps to peak η_S, then constant. **P (profile)** = linear warmup
  over W steps to peak η_P, then cosine decay to 0 at K.
- Grid: W ∈ {0, 5, 10, 20, 40, 80} at K0; {0, 5, 10, 20, 40, 80, 160, 320} at 4·K0 (so both the steps clock and the
  fraction clock map K0 grid points onto 4·K0 grid points).
- Base constants (allowed tuning, base cell only: batch 4, width 16, K0, pilot seeds 100–102, disjoint from the main
  seeds): lr grid 1e-3·2^k, k = 0..7. η_P = argmin of role P's W = 0 loss. η_S = the smallest lr at which role S with
  W = 0 is worse than W = 40 by more than 2 paired SE (if none: the largest lr at which W = 40 stays below ln 32, and
  the stability role is reported as not established). The chosen values are committed as an addendum before the main run.

## Analysis (frozen)

- Tuned value per cell and role: argmin over the grid of the 3-seed mean loss. Admissible set: grid points whose
  paired difference to the argmin has mean ≤ 2 SE (SE of the 3 paired differences).
- P1/P2 per batch×width cell: W_pred at 4·K0 = W*(K0) under steps clock (S) / 4·W*(K0) under fraction clock (P).
  Pass if W_pred is in the 4·K0 admissible set. Headline count: passes out of 9 per role.
- **Control (wrong clock must lose).** Per cell: loss(wrong-clock W) − loss(right-clock W) at 4·K0, paired over seeds;
  wrong clock = fraction for S (4·W*), steps for P (W*). Also the reverse direction (tune at 4·K0, predict K0:
  S steps vs fraction W*/4; P fraction vs steps). "Loses measurably" = pooled over the 9 cells × 3 seeds, mean
  difference > 0 by more than 2 SE (SE over the 9 cell means). If W*(K0) = 0 the two clocks coincide and the cell is
  uninformative (counted and reported).
- P3: per batch and duration, the argmin at width ×2 and ×8 lies in... precisely: the width-16 argmin is in the
  admissible set of the width-32 and width-128 cells. Count out of 12 per role (3 batches × 2 durations × 2 widths).
- P4(b): lr·s_ent on role S's peak, 3 seeds per cell and duration; pass if its paired difference to the tuned linear
  argmin is ≤ 2 SE.
- Verdict: DONE if the runs complete and every prediction is scored (pass or fail stated per prediction);
  NEGATIVE if a role's interior optimum never appears (clock test uninformative) or the wrong-clock control does not
  lose; BLOCKED if the runs cannot be completed in budget.

## Addendum (before the main run): base constants from the pilot (`pilot.json`)

Verified core built (`tools/build_core.py`), so the shipped engine path is used, no fallback, no engine warnings.
By the frozen rule: η_P = 0.032 (argmin of P, W = 0: 3.0512), η_S = 0.064 (smallest lr with S(W=0) − S(W=40) > 2 SE:
+0.0134, SE 0.0040). Note the stability effect at η_S is small (at 0.128 it is +0.23).

## Addendum 2 (after the main run was scored, before the follow-up): stability role at η_S = 0.128

The main run's curves are nearly flat in W at η_S = 0.064 (the frozen rule picked the weakest lr with any effect), so
its stability clock test has little power. Follow-up, labelled post hoc: role S and the entrance schedule only, at
η_S = 0.128 (the pilot's next grid point, S(W=0) − S(W=40) = +0.23), same cells, seeds, grid and frozen analysis
(`followup.json`; role P entries in its summary reuse nothing and are absent). The main run's verdict stands as scored.
