# F200-V02 preregistration: measured P_eff of the release replicas' sign reads

Written before any measurement (master bbf02df). Scripts: `fleet/V02/peff.py`.

## Question
`finite_width.counted` declares each sign read's P_eff (`tests.coverage_replica.counted`). An audit reported
declared 700-3,900 against measured 11-48. Measure it on the reduced DeepSeek-V4.1 and Kimi K3 replicas.

## Build
`experiments.models.frontier.REDUCED["deepseek_v41"]`, `["kimi_k3"]` at the replica defaults (width 64, experts 4,
granularity 1) and depth 2 (the build `tests.coverage_replica.counted` counts at), batch 2 x seq 64 (the traced
example), vocab 256. If a default does not fit 16 GB / the time budget, the first fallback is fewer seeds, never a
different shape. Rules applied by the shipped path (`Traced.init_`, `Traced.param_groups(stock=True)`, AdamW,
betas (0.9, 0.99), eps 1e-8, lr 2^-8: `experiments.frontier_check`'s adam arm).

## Data
Tokens i.i.d. uniform over 256 (the counted laws' token premise); target = a fixed random permutation of the
current token (learnable, inputs stay i.i.d.). A fresh batch every step.

## Reads measured
Every key of `counted(model)` whose parameter is an `nn.Linear` weight (`Traced.use_names`), hooked for its input
x_u (T x n) and output cotangent d_u (T x m) over all its uses of the batch. Sign reads on raw `nn.Parameter`s
(per-head, routed expert tables) are listed as not measured: no generic hook reaches their per-use input.

## Estimators (per read, per seed, at steps 0, 8, 32; the gradient is read, no step taken by the probe)
Primary, sign-step coherence (P300 (8) inverted): U = sign(G), G = sum_u d_u x_u^T; over moving rows,
A^2 = mean_q mean_i (U x_q)_i^2, s = mean_q |x_q|^2 / n, 1/P_eff = (A^2 / (n s) - 1) pi / (2 (n - 1)).
- in-batch: x_q the uses of the batch that built G.
- fresh: x_q the uses of an independent batch (same model state).
Secondary (in-batch): the shipped `effective_positions.from_kernels(X X^T / n, D, coordinates=n)` (refusals at the
1/n floor are counted, not dropped silently).
Per read: mean and SE of 1/P_eff over seeds (8 seeds planned; >= 3 required for any claim); P_eff = 1 / mean.
A non-positive mean 1/P_eff is reported as "no coherence resolved" with its SE.

## Frozen prediction
In-batch P_eff at step 0 equals the counted value (its certified span where bracketed). The counted law is a
step-one law; steps 8 and 32 and the fresh readings are reported without a prediction from the engine.
Agreement: |1/P_meas - 1/P_counted| <= 3 SE (or inside the span widened by 3 SE). The audit's claim is confirmed
for a read if measured P_eff is below counted by more than 3 SE and by more than a factor 2.

## Control
A single `nn.Linear(n, m)` with x i.i.d. N(0, I_n) over T independent uses and d i.i.d. N(0, I_m) independent of
x: population 1/P_eff = 1/T exactly (S = I), i.e. `routed(T, 1)`. Run at (n, m, T) = (64, 64, 128) and (256, 64,
128), 64 draws, through the same estimator code. Fresh control: 1/P_eff = 0. The estimators must pass the control
within 3 SE before any replica number is read.

## Meetings
Per measured read: fan-in n, meeting h = `SignAction(positions).meeting` at counted and at measured P_eff
(in-batch, each step), each as a ratio to n (the base width's fan-in): where the meeting sits relative to the
gate's sweep (1x .. 32x).

## Outcome labels
DONE: control passes and every measurable read has >= 3 seeds. NEGATIVE: the audit's gap is not reproduced
(counted within the band for all measured reads). BLOCKED: setup or the control fails.
