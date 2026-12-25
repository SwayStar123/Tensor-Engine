# F200-X09b preregistration (committed before any training run of this task)

Master bbf02df, verified core built. Read so far: the X09 / V23a / V23b reports and scripts, and the engine's rule
tables (no training run of this task exists yet).

## Task 1: untied readout init along vocab

Model: X09's LM (`lm.py`: embedding, one pre-norm MLP block, final LayerNorm, untied bias-free readout, per-position).
Setup: the shipped path per fixed V (`trace` along width, `derive_for(ADAM)`, `init_`, `param_groups`,
`EngineOptimizer`; reference width 64, base lr 3e-3, base eps 1e-12, betas (0.9, 0.999)). The joint width x vocab
table's readout init is `min(V^1/2 n^-1, n^-1/2)`; `init_` refuses to move V at fixed width (`OpenBranchConstants`),
so the V factor is applied by hand to `lm.weight` only: **blind** sigma = the shipped width-only init (n^-1, V^0);
**engine** sigma = blind x (V/16)^1/2, the below-crossover branch (cells with V >= n are past the engine's own
crossover: run, reported, excluded from fits).

Sweeps (widths 64, 128, 256, 512; 3 seeds; slopes are least squares of log|mean over seeds| at n = 512):
- S1: B*T in {16, 64, 256, 1024, 4096, 16384} at V = 16 and at V = 64.
- S2: V in {16, 32, 64, 128, 256} at B*T = 1024.
- Data: `bigram` (target = fixed permutation of the input token) and `random` (targets independent of inputs).
  Step 1 trains on the probe batch in both. Later steps: bigram draws fresh batches, random refits the probe batch.

Statistics on the probe batch: T_k = mean over samples of [W0 (h_k - h_0)] at the sample's target (the target-logit
change the init readout reads; per step T_k / k), k in {1, 4, 16}; its RMS over all entries; the full target-logit
change; and at k = 1 the same T with only one channel's parameters stepped: `emb`, `hidden` (n1, fc1, fc2 and their
biases), `out` (final norm gain and bias). Stability (S3, n = 512, B*T = 1024, bigram fresh batches, V in {16, 64,
256}): a global lr multiplier 2^j, j = -2..6, 64 steps; the largest multiplier whose final loss is below the init
loss and never exceeded 2 x init loss ("max stable lr"), and the final loss at multiplier 1.

Predictions for T (exponent of V at fixed B*T | exponent of B*T at fixed V), engine init / blind init:

| | engine init | blind init |
|---|---|---|
| **E** engine, as derived (no premise on samples) | 0, 0 in every condition | -1/2 in V |
| **B** blind, as derived | +1/2 in V, 0 in B*T | 0, 0 in every condition |
| **R1** referee law, shared direction = the whole batch, N = min(V, B*T) | (V/N)^1/2 | N^-1/2 |
| **R2** referee law, shared direction = one input token, N = min(V, distinct targets among its B*T/V samples) | (V/N)^1/2: bigram +1/2 in V, 0 in B*T | N^-1/2 |
| **C** cell law (this session, derived before the data) | (V/N_c)^1/2 per channel | N_c^-1/2 |

C: with g the batch cotangent arranged as (update direction x class), T = c n sigma g_target / ||g||_F per channel,
N_c = ||g||_F^2 / g_target^2. Predicted: `emb` (one direction per token): bigram N = 1, random N = max(1, B*T/V);
`hidden` (a sign-like matrix step shared by all tokens): bigram N = distinct tokens in the batch ~ min(V, B*T),
random N = B*T; `out` (one direction for the batch): N = B*T for both. So under the engine init the `emb` channel on
bigram data grows as V^1/2 at any B*T, the `hidden` channel on bigram is flat once B*T >= V, and every random-label
channel falls as (B*T)^-1/2 with no floor at B*T = V^2 (where R2 flattens). The total is the base-constant-weighted
sum; at these sizes the hidden channel is expected to dominate it (its constant is ~n/64 times the others').

Decision rule. A predicted exponent holds if the fitted slope is within 0.15 of it for all three k (per channel:
k = 1). The engine's coefficient is **wrong** if under its init some channel's T grows with V in the regime it is
derived for (uniform ids, B*T >= V, learnable data) while the blind init's is flat there, or S3's max stable lr falls
with V under the engine init and not under the blind one. It is **right under a premise** if T is flat under the
engine init exactly where N ~ V and the blind init's T falls there; the premise is then the measured N condition.
Both can hold per channel; then the verdict names the channel.

## Task 2 (no prediction: a readout)

Print `EngineOptimizer`'s groups for V23a's Mamba LM under MUON (`member_shape`, transform per parameter).

## Task 3

- V23a AdamW, A_log / dt_proj.bias (measured -0.38 / -0.22 at torch eps 1e-8, 10 steps, widths 64-512). Rerun with
  the engine's eps law (n^-1 from the reference width 64, via `param_groups` if setup accepts the model, else the
  table by hand, said so). Hypotheses: **eps** (the slope is eps damping: both within +-0.10 of 0 under the engine
  eps); **saddle** (V23a's: slopes unchanged within +-0.10 by eps). Also run eps = 1e-30 as the undamped control.
- V23b SGD pwconv1 own-update (measured -0.34..-0.59 at 5 steps, widths 32-256). Rerun at 5, 10, 20, 50 steps,
  widths 32-512, 3 seeds, both blocks. **Transient**: |slope| < 0.15 at 50 steps. **Persistent**: still below -0.15
  at 50 steps (then an engine or shared-rule miss to explain).
