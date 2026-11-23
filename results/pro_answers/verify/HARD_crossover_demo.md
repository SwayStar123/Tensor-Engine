# HARD_crossover_demo: referee

Referee of `results/pro_answers/HARD_crossover_demo-claude.txt` (branch `claude/modest-planck-s9gabm`, b442b4a) against
the brief (`pro-answers`), P300, the release-check diagnosis (`cl-diagnose-misses`), `experiments/demos/PROTOCOL.md`,
the engine at `cl-train-v43` (10bb50f) and PR #418 (6b10547). Independent of the authors: every number below is
re-derived by hand or measured by the scripts in `HARD_crossover_demo.d/` (README there); none of the answer's referee
notes is used. Nothing here is fitted.

**Bottom line.** The answer's main conclusion stands: "no width drift" is not derivable for the demo, and the Engine
cell must not be registered "none". Its step-1 analysis is right in kind and its trained-regime observation is real: I
reproduce both on the shipped Engine arm at the demo's own shape, which the authors could not reach. Five things do not
stand as written:

1. The step-1 fans on the shipped path at the demo shape are 5-24% above the answer's table, and what sets them at 256
   sequences is the targets' unigram (a cotangent mean shared by every position), not the bigram dependence the
   answer's declared law is built on.
2. The interval [0, 0.17] is not an error bar. Its upper end is the largest fan the answer chose to admit; block 0's
   token readers exceed it in training by an order of magnitude at CPU shape, and they are not resolved at the demo
   batch. The gate reads one OLS slope over the four widths, never a single doubling.
3. The CPU-shape lr-optimum slope's error is understated twofold; it excludes nothing.
4. Section 6 is written against a tree without PR #418 and duplicates it. One Stated text is false, one refusal
   refuses the demo's own head, and its "none" test (on the plateau at step one) is unsound: a step-one count is not
   an upper bound on the trained one.
5. The registration has to cover six cells, not one: μP carries the Engine's update exponents and is registered "none"
   on all three architectures too.

## How it was checked

- **Hand**: T1.1-T1.4, T2.2-T2.3, T3.0, Q (below).
- **Executed, shipped path**: `experiments.demos.plan.config("dense" | "gdn" | "kda", "engine", ...)` through
  `experiments.release.arms.build` (the engine's trace, `derive_for`, `init_`, `param_groups`), `torch.optim.AdamW` on
  the engine's groups as `release/train.py` runs them, float64, real FineWeb-Edu text. The batch gradient G and the
  input second moment C = XᵀX of every `nn.Linear` are accumulated over chunks, so 256 x 1024 positions fit on CPU.
- **The observable** is the in-batch action of the step itself, not a kernel estimate: for the executed update ΔW,
  Σ_i ΔW_i C ΔW_iᵀ = Σ_i Σ_j ΔW_ij² C_jj · (1 + (2/π)(n − 1)/P_eff) (P300 (8)); h = πP_eff/2 − 1.
- **Null** (`calibrate*.py`): on a declared Zipf token law with a bigram share, log(detector / T1.2's law) is
  −0.033 ± 0.026, −0.005 ± 0.014, −0.010 ± 0.006 at n = 64, 256, 1024 (32 seeds).
- **The detector fires**: P_eff = P misses by +6 in log, the collision count by +0.8 to +1.2, the ratio of expectations
  by −0.21 to −0.43 (3-7 σ).
- **Corpus**: recounted on a different shard (`007_00003`; the answer used `000_00000`), 67.1M tokens, the release
  pipeline's tokeniser, EOS and crc32 split.
- **Deviation**: the trace's graph-equals-model check ran (and passed) on the 8 x 128 build; at sequence 1024 it
  exceeds 15 GB and was off, as in the answer.

## Verdicts

| # | Claim | Verdict | Basis |
|---|---|---|---|
| T1.1-T1.4 | P_eff as a Rayleigh quotient; token-determined inputs; collision count for independent cotangents; shared-signal interpolation | CORRECT | hand re-derivation; with the declared target law the ratio of expectations is (P b₃ + π₂ − b₂)/(P b₂ + 1 − b₁): 36.1 on the answer's sums, 37.1 on mine |
| T1.5, C2 | the ratio of expectations is not the estimand | CORRECT | `calibrate.py`: the ratio of expectations fails by −0.21 to −0.43; real windows at the demo batch: exact 41.6 ± 1.1 against 37.1 |
| §1 | corpus sums (π₂ 0.007732, b₁ 0.0630, b₂/b₃ 35.76); "sampling error on h under 1%" | CORRECT; the error NARROWED | second shard: π₂ 0.007604, b₁ 0.0643, b₂/b₃ 36.77, 1/π₂ 131.5: shards differ by 2-3%, halves of one shard by 0.5% |
| V1, §2.2 | step-1 fans at the demo shape: w1/w3 72-74, w2 84-90, head 72 / 116, wv 51-63, wo ≤ 24, wk not derived; all below 256 | NARROWED | executed, 3 seeds (§1 below): w1/w3 82-83, w2 98-100, head 89 / 122, wv 61-64, wo 6-7, wq 79-83, wk 75-79. All below 256: CORRECT. Control: uniform ids 21,000-70,000 |
| T1.6 | `wo`'s low count is the mixer output's shared direction | CORRECT | `wo` 5.0 → 48-55 with the batch mean of its input removed |
| T1.7, C3 | real-window P_eff falls with the batch (67.9 → 40.2) | CORRECT | 66.1 ± 3.1, 68.3 ± 2.6, 58.3 ± 1.1, 52.4 ± 0.9, 41.6 ± 1.1 at 1, 4, 8, 16, 256 sequences |
| §2.4, C1 | "the collision effect and the shared-target effect are both visible and separately removable" (targets shuffled: 53-60 → 64-78) | NARROWED | true at ≤ 16 sequences. At 256, shuffled targets leave every count where it was (token level 41.3 against 41.6; executed w1 51-54 against 53); uniform targets triple it (w1/w3 160-164). The shared part at the demo batch is the targets' unigram |
| V2, §3.5 | step ∝ √(1 + h/n); secant = τ at h 128 (F), 57 (Q); first doubling at 71; local at 51 | CORRECT (arithmetic) | `drift.py`: 128.8, 56.9, 71.5, 51.2 at τ = 1/12 |
| Q | the one-window quadratic optimum drifts 2F | CORRECT in its model | hand; minimised numerically to 4 digits, F as the failing control |
| F | the optimum tracks equal own-output change | UNVERIFIED (a premise, as the answer says) | not derived; nothing executed here decides it |
| §5.2-5.3 | "a per-pair test at τ can fail"; "none" needs the local slope at the proxy (h ≤ 51) "because the gate also reads single doublings" | REJECTED | `verdicts.optimum_drift` reads θ = the OLS slope over the four widths (0.3, 0.4, 0.3 of the three doublings) and nothing else; its thresholds are h 130 (F), 58 (Q) |
| §3.3 | scalar Adam constants; independent-history factors 1, 1.484, 1.883, 2.469, 3.179, 3.469; stationary 3.4464 | CORRECT | `adam_constants.py` (2·10⁶ chains): 1.001, 1.486, 1.885, 2.478, 3.177, 3.473 (± 0.001-0.012); stationary 3.451 ± 0.012, E u² 0.05116; frozen-v 3.351 as the differing control |
| T2.2-T2.3 | accumulated fan and horizon | CORRECT under M1-M3 (hand) | M1 is itself violated at the demo batch at init (ρ² ≈ 40-68 per step), so there the sign bracket [P_Ḡ − 1, (π/2)P_Ḡ − 1] carries the claim, not the law |
| T2.4, C6 | memory does not multiply the count where the batches' inputs recur | CORRECT (direction) | demo shape, steps 1-2: the executed Adam update's count is 0.85-0.88 of the sign count (48-49 against 56), not 1.48-1.88 times it |
| V3, §8.3 | trained fans ≤ 12 from step 8 in blocks 1-3 and the head; shared direction 0.3-0.97 | CORRECT, slightly NARROWED | 3 seeds at CPU shape, and the demo's own shape (§3): counts 1-10 from step 8 to 128 and 3-17 at 256, so h ≤ 13 except `w2` (9-26); executed at the demo shape ≤ 9 from step 5. Control: under uniform ids and targets step 8 is not collapsed (3,191 against 1-2) |
| V3 | block 0's token readers "keep unweighted P_x 115-145", fan "between the signal side and 129.5" | REJECTED for the count that matters | §3: their executed-gradient count rises to 170-780 at step 128 and to 1,300 at 256 (3 seeds); at 262,144 positions it is 46-175 (h 71-274). Unweighted P_x is not the count the step reads |
| M2, S1 | the population gradient decorrelates in 1-4 steps and oscillates; the input covariance grows a shared direction | CORRECT | 3 seeds: lag-1 correlation +0.73 to +0.97 at step 32, lag-4 −0.93 / −0.11 / −0.66; at step 128 lag 1 is +0.77 / −0.13 / −1.08. Top eigen-share of blocks 1-3's and the head's inputs 0.63-0.99 at step 8, 0.30-0.55 at 256; block 0's Q/K/V inputs 0.05 throughout |
| T3.0 | the aligned gain η‖G‖₁ has no crossover | CORRECT | hand (⟨G, −η sign G⟩) |
| T3.2-T3.3 | four-class count law of the logits; V_eff = V; Q_eff = P^J V heuristic | CORRECT in the isotropic case | `t3_mc.py`, 5 shapes: measured / law 0.988-1.003 (z −2.7 to +0.7); without the joint term z +2.9 to +108 |
| T3.4-T3.6, §4.4 | curvature-metric V_eff, KDA gate decomposition | UNVERIFIED | not load-bearing: the answer predicts neither row |
| V4, §5 | registered interval [0, +0.17], "inside τ" best reading | NARROWED | §2 below |
| §5.3 | CPU-shape lr optimum slope −0.011 ± 0.056 "excludes the step-1-fan readings by more than 2σ" | NARROWED: not proportionate | §4 below: the error is ±0.11; nothing is excluded |
| V5 | minimal deciding premises D1-D3 | NARROWED | D1 as stated; D2 must also bound block 0's token readers, which the CPU-shape run contradicts; D3 for the hybrids is narrower than stated: their step-1 fans at the demo batch are measured here (§1), so what is missing is the trained regime and the deeper gate rows |
| V6, §6 | the engine rule | NARROWED, three items REJECTED | §5 below |
| C4 | the embedding has no crossover | CORRECT | hand: a lookup has no fan-in sum |

## 1. Step-1 fans on real text (focus 1)

Executed first step, dense Engine arm, width 256, 256 x 1024 positions, float64, seeds 1-3 (model init and windows).
P_eff per seed, h from their geometric mean; blocks 1-3 are geometric means over blocks.

| kind | P_eff, seeds 1 / 2 / 3 | h | the answer's h | uniform ids, uniform targets | real ids, uniform targets | real ids, shuffled targets |
|---|---|---|---|---|---|---|
| block 0 wq | 59 / 46 / 49 | 79 | "as w1" | 40,253 | 130 | 61 |
| block 0 wk | 50 / 46 / 50 | 75 | not derived | 44,743 | 80 | 53 |
| block 0 wv | 42 / 32 / 45 | 61 | 51-63 | 30,297 | 74 | 40 |
| block 0 wo | 5.7 / 3.5 / 6.4 | 7 | ≤ 24 | 195 | 23 | 5.0 |
| block 0 w1, w3 | 54 / 54 / 51 | 82 | 72-74 | 38,246-41,387 | 160-163 | 51-52 |
| block 0 w2 | 61 / 69 / 63 | 100 | 84-90 | 13,510 | 164 | 55 |
| blocks 1-3 wq | 55 / 54 / 52 | 83 | | 29,828 | 138 | 62 |
| blocks 1-3 wk | 52 / 51 / 50 | 79 | | 25,339 | 93 | 65 |
| blocks 1-3 wv | 41 / 37 / 47 | 64 | | 23,194 | 84 | 42 |
| blocks 1-3 wo | 4.4 / 4.1 / 5.1 | 6 | | 150 | 16 | 3.9 |
| blocks 1-3 w1, w3 | 54 / 54 / 52 | 83 | | 26,021-26,852 | 162-164 | 54-55 |
| blocks 1-3 w2 | 61 / 67 / 62 | 98 | | 14,078 | 163 | 58 |
| head, uniform rows | 58 / 52 / 61 | 89 | 72 | 20,231 | 122 | 62 |
| head, target-weighted | 78 / 77 / 80 | 122 | 116 | 20,553 | 128 | |

- **V1 holds**: every fan is below the proxy width, against 21,000-70,000 under the release checks' law.
- **Levels**: the answer's table is a token-level quadrature, not the model. On the shipped arm the hidden readers are
  12-14% higher in h and the uniform-row head 24%. Its own shipped-path range at ≤ 16 sequences (h 78-94) was the
  better number.
- **`wk`** is 75-79, `wq` 79-83: both read like w1.
- **eps**: E[|g|/(|g| + 1e-8)] is 0.9985-0.9995 for the hidden matrices and 0.986 for the head; the executed count
  differs from the sign count by at most 1.7% (head).
- **Which signal**: the token-level estimand on real windows gives 41.6 ± 1.1 (Gaussian rows) and 48.5 ± 0.9
  (w1-type rows) with the real next token, and 41.3 ± 0.8 / 47.6 ± 0.8 with the targets permuted over the batch.
  The count is set by the targets' unigram: T1.4 with β_v = π₂ gives 35.1 against 37.1 with the counted bigram
  table. The bigram table moves the demo-batch count by about 5% and is needed only below about 16 sequences.
- **PR #418's collision law** at this shape (`effective_positions.collisions(256, 1024, tokens)` on the recounted
  table): P_eff 134.9, certified in [131.4, 138.6], h 211, under "independent tokens and targets". That is the
  uniform-target column (w1/w3 160-164, wq 130-138, head 122-128), not the demo: real targets read 2.4-3 times lower.
- **Width**: width 512, seed 1, same windows: the counts are width 256's within 10% (`w1` 49 against 54, `wq` 51 against 59,
  `w2` 58 against 61, head 57 / 77 against 58 / 78), inside the seed scatter. The executed step over width 256's is
  0.93-1.00 for the readers and 0.94 for the head, against the law's 0.93-0.95 and 0.93. One seed: it supports
  premise W at step one and does not resolve the slope. Widths 1024 and 2048 were queued and lost to a worker
  restart; not run.
- **Hybrids**: executed at the same shape, seed 1 (the answer stopped at 4 sequences: 125-185). GDN: delta blocks h 69-115,
  their `w2` 107-137, `wo` 16, the attention block's `w2` 151, head 82. KDA: delta blocks 70-108 (`f_down` 88-108,
  `f_up` 70-81), their `w2` 101-122, `wo` 15-19, the attention block's `wk` 113 and `w2` 129, head 71. So the hybrids
  sit where dense does, except `w2`, whose fan (up to 151) is past F's threshold of 130. Convolutions and gate
  vectors are not read.

## 2. The predicted drift and its premises (focus 2)

- **Arithmetic**: correct. With the executed fans the F reading of the gate's statistic (OLS slope) is +0.044 (`wv`)
  to +0.067 (`w2`) for the hidden matrices, +0.061 / +0.079 for the head, +0.005 for `wo`; Q doubles each.
  Every one is inside τ = 0.0833 under F, the target-weighted head by 0.004; under Q only `wo` is.
- **Q** is a theorem of its model: with the aligned gain width-flat (T3.0) and the curvature cost ∝ A², the optimum
  base lr is ∝ (1 + h/n)⁻¹. **F** is a premise. Neither is tied to the shipped training loop, and the answer says so.
- **The lower end, 0**, is sound: every no-feedback reading (F, Q, a read with no weight) is nonnegative.
- **The upper end, +0.17, is not a bound.** It is Q at h = 129.5, the stationary noise-side limit of a token-input
  read at the token-level P_x = 1/π₂. In training block 0's token readers leave that value (§3): at CPU shape their count is 170-780 at
  step 128, and seed 1's step-128 weights probed at the demo's 262,144 positions read h = 274 (`wq`), 169 (`wk`),
  139-144 (`w1`, `w3`), 71 (`wv`): F +0.05 to +0.145, Q up to +0.29. The first 16 steps at the demo's own shape stay
  lower (h ≤ 115). So the interval is "F or Q, and no weighted read above h = 129.5"; the second premise is the
  answer's own open item O6, and the one large-batch probe of a trained block 0 contradicts it.
- **The first-doubling clause** (+0.10 to +0.13) is correct arithmetic and irrelevant to the gate, which never reads a
  pair. τ itself is defined on the total offset over the three doublings (|β|·3 ≤ ¼ octave), which the secant and
  the OLS slope measure alike (they differ by under 0.002 here).
- **What the answer does not say**: the crossover is common to every Adam arm. μP has the Engine's update exponents
  (`predictions.json`: 0 mismatches) and is registered "none" in all three architectures; SP's "falls" is a mismatch
  relative to the Engine, so the same nonnegative term rides on it.

## 3. The trained regime (focus 3)

- `trained.py`: the dense Engine arm at 8 x 128 positions per step, 256 steps, base lr 2⁻⁸, the release schedule,
  float64, seeds 1-3; probes on two fixed 32 x 128 batches independent of training and of each other.
- `demo_steps.py`: the same arm at the demo's own shape (256 x 1024, the 512-step schedule, fp32 with float64
  kernels), its first 16 steps, read from the training batch itself.
- `big_probe.py`: seed 1's weights at step 128, probed on 2048 x 128 = 262,144 positions.

In-batch sign count of the gradient (P_eff; h = πP_eff/2 − 1), seeds 1 / 2 / 3, geometric mean over a kind's blocks:

| kind | t=0 | t=8 | t=32 | t=128 | t=256 | t=128 at 262,144 positions |
|---|---|---|---|---|---|---|
| blocks 1-3 wq | 114 / 113 / 111 | 28 / 3 / 7 | 2 / 4 / 3 | 3 / 4 / 4 | 6 / 6 / 6 | 2.4-3.7 |
| blocks 1-3 wk | 96 / 98 / 93 | 7 / 3 / 2 | 4 / 6 / 5 | 5 / 5 / 6 | 8 / 7 / 7 | 3.7-7.7 |
| blocks 1-3 wv | 59 / 57 / 68 | 9 / 2 / 1 | 2 / 2 / 3 | 3 / 3 / 3 | 5 / 4 / 5 | 2.4-5.9 |
| blocks 1-3 w1, w3 | 92 / 91 / 82 | 2 / 1 / 1 | 2 / 3 / 2 | 3 / 5 / 3 | 6 / 5 / 6 | 2.5-4.3 |
| blocks 1-3 w2 | 101 / 106 / 93 | 5 / 4 / 3 | 7 / 9 / 6 | 9 / 10 / 9 | 17 / 12 / 14 | 7.9-9.4 |
| blocks 1-3 wo | 16 / 16 / 17 | 1 / 1 / 1 | 1 / 1 / 1 | 2 / 1 / 2 | 3 / 3 / 3 | 1.5-1.7 |
| head | 47 / 40 / 49 | 1 / 1 / 1 | 1 / 2 / 1 | 2 / 3 / 2 | 4 / 3 / 4 | 2.8 |
| block 0 wq | 122 / 99 / 102 | inf / 76 / 81 | 344 / 436 / 158 | 671 / 715 / 783 | 1309 / 603 / 278 | 175 |
| block 0 wk | 95 / 92 / 93 | 2724 / 57 / 67 | 227 / 88 / 190 | 170 / 175 / 198 | 223 / 187 / 178 | 108 |
| block 0 wv | 57 / 52 / 66 | inf / 1170 / 103 | 86 / 89 / 199 | 77 / 70 / 71 | 116 / 112 / 105 | 46 |
| block 0 w1, w3 | 92 / 89 / 75 | 129 / 38 / 14 | 35 / 79 / 50 | 165 / 370 / 305 | 780 / 773 / 525 | 89-92 |
| block 0 w2 | 96 / 111 / 91 | 76 / 21 / 13 | 16 / 23 / 17 | 29 / 40 / 33 | 49 / 58 / 40 | 25 |
| block 0 wo | 19 / 14 / 23 | 104 / 7 / 2 | 4 / 5 / 5 | 21 / 25 / 15 | 29 / 25 / 17 | 16 |

- **The collapse is real** for blocks 1-3 and the head, in every seed: h ≤ 13 from step 8 on, except `w2` (h up to
  26 at step 256) and one seed's `wq` at step 8 (h 43). "Every fan ≤ 12" is the answer's T2.2 evaluation; the step's
  own count is a little above it.
- **It is not only the batch mean.** With the mean of the inputs removed the counts are 2-17 from step 32 (`w2` 10-57): the
  centred covariance has its own leading direction (share 0.24-0.83).
- **At the demo's own shape it happens in steps 4-7** (the answer's O9, early part): blocks 1-3 and the head go from
  42-64 at step 0 to 2-15 at step 4 and ≤ 8 from step 5; the executed Adam update's count is ≤ 9 from step 5 (h ≤ 13);
  the batch mean holds 0.54-0.99 of their inputs' second moment from step 7. The loss reaches the unigram entropy at
  step 10 (7.66).
- **Controls.** Steps 0 and 2 are not collapsed (20-121, `wo` aside). Under uniform ids and uniform targets, where nothing can be
  learned (loss 10.9-11.0 throughout), block 2's `w1` reads 3,191 at step 8, 21 at step 32 and 1.1 at step 128, with
  a top eigen-share of 0.99. So the shared direction is not the unigram being learned: it grows under this arm's Adam
  dynamics at this lr with pure noise too, only later. S1's failure is measured, as the answer says, and its
  mechanism is open.
- **Block 0's token readers go the other way** (inputs the normalised embedding: top eigen-share 0.05, mean share
  0.01 at every step). Their count rises 2-13 times over the run at CPU shape, and the population-gradient count
  with it (72-132 at step 128, 196-842 for `w1`/`w3` at 256), so the signal side is no ceiling at 129.5. At the
  demo's batch in positions the step-128 counts are 46-175: h = 71-274. In the first 16 steps at the demo's own shape
  Q/K/V's executed count stays 22-74 (h 34-115); single-step sign counts reach 212.
- **Block 0's `w1`/`w3` at the demo shape** read 6-9 by step 10 (executed 10-13) and 30-100 with the batch mean
  removed: their input, the stream after block 0's attention, has taken a mean share of 0.21-0.26.
- **M2 and S1 fail as the answer says.** The population gradient's lag-1 correlation is high at step 32 and its lag-4
  correlation negative in two seeds of three (−0.93, −0.66): an oscillation of period about 8 steps, not a slow
  drift. By step 128 the lags disagree in sign across seeds.
- **What the collapse does not give**: a fan of the own-output change dominated by one shared direction says that
  direction's step is width-flat. Whether the lr optimum is set by that direction or by the token-dependent part
  (block 0's readers, and the centred part of `w2`, h up to 88) is the open functional O1, not a consequence.

## 4. The CPU-shape lr optimum (focus 4)

`lr_optimum.py` on the authors' `TRAIN/B.jsonl` (47 runs).

- **Reproduced**: OLS over the seven per-seed optima gives −0.011 ± 0.056 (64-512) and −0.097 ± 0.059 (64-256).
- **The grid does not resolve an optimum**: all seven curves have their best grid point at 2⁻⁸. The slope is the
  slope of the parabola's sub-grid offset. Read with a quadratic through all points it is −0.152; read at the grid
  point it is exactly 0.
- **The error is about twice the claimed one.** The curves are rough (residual sd of a cubic through each: 0.013-0.056
  nats, pooled 0.032) against a curvature of 0.02-0.05 nats per half octave. Redrawing every loss with that roughness
  moves the min ± 1 slope with sd 0.110 (95% interval −0.31 to +0.11); the OLS residual SE also carries only 5
  degrees of freedom (t interval −0.16 to +0.13).
- **So**: F at the init fans (+0.18 to +0.24) is 1.7-2.3 σ away, not "more than 2σ" excluded, and the claim rests on
  one estimator of three that disagree in sign and size. The measurement is consistent with 0, with the trained
  fans' +0.04, and marginally with the init fans. "It does not resolve τ" is right; "the CPU-shape lr optimum
  agrees" (V4) should go. The one seed at width 512 is the smaller problem: the 256 → 512 pair alone reads +0.156.
- Not rerun: 47 runs gave ±0.11; resolving τ at this shape needs about 8 times the runs.

## 5. The engine rule, section 6 (focus 5)

**Its reading of the code is right** at `cl-train-v43`: `_pair` (crossover.py:502-522) emits the hard-uses crossover,
`crossed_by` (:137-144) never marks an "above" identity crossed, `positions` (graph.py:348-357) is only an exponent.

**It is not consistent with PR #418**, which already ships the same design under other names:

| section 6 | PR #418 | verdict |
|---|---|---|
| `Transform.action_meeting`, `crossover.Meeting`, `Derivation.met` | `Transform.action_law`, `finite_width.SignAction`, `finite_width.declare` / `report` (onsets, drift, delivered step, intervals) | drop section 6's; build on the PR |
| R16: refuse until P300 item 1 gives an own-output, expectation-of-ratio field | `effective_positions` has it (`collisions`, `gaussian`, `from_kernels`, `declared`) and does not read `sign_action` | R16 is lifted by the PR |
| R4: refuse where eps is not negligible (δ > 0.01); "(10) not shipped" | `SignAction(damping=u)` is P300 (10), u declared | REJECTED: R4 refuses the demo's own head (δ = 0.014, measured) for a 1.7% effect the PR's law carries |
| R15: mixed Gram with Γ ≠ I refused, "the exact estimand does not exist" | `effective_positions.gaussian(gram, cotangent_covariance)` is P300 (9) at any Γ | NARROWED: the estimand exists per batch; missing is its expectation over the token draw at T = 262,144 |
| R13, R5: shared parameters; reads past a mixing op | "several uses" and "past a token-mixing op" are undetermined, with the reason | consistent |
| collision law with independent cotangents | `collisions`, exact with a certified bracket | consistent; section 6 adds the shared target part, which the PR lacks and the demo needs (§1) |

**Stated texts.**
- `law P_eff`, `meeting constant`, `meeting scope`, `meeting coordinates`, `meeting past step one`, the narrowed
  `declared P_eff`: sound; `meeting scope` is the honest one ("says nothing of a trained Gram ... or the loss optimum").
- **`two-term batch reading`: REJECTED.** "1/P_eff = a + 1/(BS) ... exact for the trace form ... below the crossover
  P_eff and h grow like B" holds for independent cotangents only. Under the answer's own T1.4 the trace form is
  (P b₃ + π₂ − b₂)/(P b₂ + 1 − b₁), a Möbius map in P, and P_eff *falls* with B: 82 at 1024 positions, 37 at 262,144
  (ratio of expectations), 66 → 42 on real windows. The batch knee "B_sat = 0.13 sequences for the real table
  (already saturated at one sequence)" is the same error: the count keeps moving until r·P·π₂ ≫ 1, about 17
  sequences for the targets' unigram alone.
- `INDEPENDENT_TOKENS`, narrowed: fine, less the unproved "(it lowers P_eff)".

**Refusals.** R1-R3, R5, R7, R8, R10-R14 are sound. R4 and R16 as above. R9 names `w2` and `wo`; it must be the
structural flag of R6 only. R6's thresholds (`MIN_TERMS`, `KURTOSIS_BAND`, 1e-2) have no derived error behind them:
acceptable as flags, not as the boundary between "exact" and "approximate". Missing: `step_constants` refuses the
dense release model (GQA's `Expand` gate; PR #418's todo) and both hybrids (the mixers' L2 norm; PROTOCOL), so
`d.met(step_constants(...))` returns nothing on any demo variant whatever P300 item lands (not executed here).

**Inputs.** The per-token `target_collision` table is not needed at the demo batch (§1): the targets' unigram, which
`DataLaw` already carries, gives the count within 5%. A 50,304-row counted table is a registered input the rule can
do without.

**`predictions.py`: the "none" test is REJECTED.** "None only if every stepped group has an exact step-one meeting
and n₀ ≥ slope_onset(τ)" assumes the step-one count bounds the trained one. It does not (§3: block 0's token readers
rise from 90-120 to 170-1300 in 128-256 steps at CPU shape). The only structural bound is the hard use count. The sound
rule needs no data law: **"none" iff every stepped sign read is on its plateau at the hard-uses crossover of the
run's shape**, (π/2)·B·S ≪ n, else "undetermined". At the demo that is 411,774 against 256-2048: undetermined, for
every sign-stepped arm. The declared-law fans are an advisory field beside it.

## 6. What the demo should register (focus 6)

**Six cells, one change.** `predictions.json` registers the width drift "none" for `engine` and `mup` on `dense`,
`gdn` and `kda`. All six become **"undetermined"**: no gate 2.1 test (`plan.drift_test` returns no verdict for a
direction outside none / falls / rises, `width_gate` then stops the cell at the first look), the OLS slope and its
bounds reported. `sp` stays "falls".

PROTOCOL.md, in place of "no width drift" for those cells:

> Engine and μP width drift (dense, GDN, KDA): **undetermined, not tested.** The derived width exponents hold only
> past each sign read's finite-width crossover (P300 (8)). The derivation bounds it only by the hard use count,
> (π/2)·256·1024 ≈ 412,000 against widths 256-2048, and derives nothing about where it sits in training.
> Advisory, not a test: at step one at this shape the meeting fans of the Engine arm are 61-100 (dense hidden
> matrices), 6-7 (`wo`), 89 / 122 (head, uniform / target-weighted rows), 69-151 (hybrids). Every width is past its
> meeting and none is on its plateau. If the optimum tracked equal own-output change (not derived) the slope would
> be +0.04 to +0.09 octaves per doubling; at the one-window quadratic optimum (not derived), twice that. After the
> first five steps the fans of dense's blocks 1-3 and head are ≤ 13 (+0.01 / +0.02); block 0's token readers are
> not bounded (71-274 in the one trained probe at this batch: up to +0.15 / +0.29). No slope refutes an engine
> exponent.

- **Not to register**: [0, +0.17] as a prediction or error bar, the first-doubling clause, "inside τ" as the best
  reading, the CPU-shape optimum as support.
- **SP**: its "falls" is a mismatch relative to the Engine. The crossover adds the same nonnegative term to every
  Adam arm at the proxy's fans, so SP's one-sided test is conservative by at most that term. No change.
- **The headline** (zero-shot at every width against baselines tuned per width) pays |θ|·3 octaves of mistuning at
  width 2048 if the Engine's optimum rises by θ per doubling: inside the grid's resolution only for θ ≤ τ. State
  that dependence beside the headline; it is not a new test.
- **Counted inputs**: none is needed for the registration, which reads the hard use count. If the advisory fans are
  printed, their only input is the unigram table of the demo's own shard list; register its sha256.

## Engine work items

1. **Predictions (blocks the registration).** `experiments/demos/predictions.py`: an arm whose update exponents equal
   the Engine's is "none" only if every stepped sign read's hard-uses crossover at the run's shape (batch 256, sequence
   1024, not the trace's 8 x 32) is passed with τ's slope onset; otherwise "undetermined". `plan.drift_test` already
   returns no test for it and `width_gate` no FAIL. Test: the demo's three variants give "undetermined" for engine and
   μP; a one-use-per-step MLP gives "none". Control: the trace-shape count (8 x 32) must not be the one read.
2. **Build on PR #418.** No `action_meeting`, `Meeting`, `Derivation.met`, R4 or R16. Keep `finite_width.report` as
   the carrier of the advisory step-one reading.
3. **A shared-mean collision law** in `effective_positions`: cotangents white plus a mean shared through the targets'
   law (T1.4, the expectation of the ratio over the multinomial counts as `collisions` does it), reading
   `DataLaw.tokens` and `DataLaw.targets`. Acceptance at 256 x 1024 on the counted table: 41.6 ± 1.1 (Gaussian rows);
   executed counts 46-69 for the hidden readers, so it is stated approximate for product-input and gated rows.
   Controls: uniform targets must return `collisions`' 134.9; the ratio of expectations (37.1) must fail.
4. **Stated.** Do not add `two-term batch reading`. Resolve graph.py:351 against `PER_TOKEN_POSITIONS` by the law of
   item 3: P_eff is neither ∝ B nor fixed in B once the cotangents share a mean.
5. **Release checks**: compare change rows with `finite_width.declare` at the checks' own law (already PR #418's todo).

## Next

One theorem would turn "undetermined" into a prediction for 24 of the dense model's 29 matrices: in a bias-free
pre-norm network under Adam, the stream's shared direction after the loss has reached the unigram entropy (its share
of the stream's second moment, and the resulting P_eff = O(1) of every stream reader). §3 measures it; nothing
derives it. Block 0's token readers need the opposite theorem: the cotangent-energy-weighted collision count once the
shared cotangent mean is learned away.

## Limits

- One shard, 67M tokens; three seeds at width 256, one at 512, none at 1024 or 2048; the demo-shape training run is 16
  steps of one seed in fp32.
- The trained-regime counts are at 8 x 128 positions per step; only the first 16 steps and one probe are at the
  demo's batch.
- Only `nn.Linear` weights are read: the embedding, norm gains and the hybrids' convolutions and gate vectors are not.
- F, Q and the map from a fan to an lr optimum are not tested by anything here.

## Files (`HARD_crossover_demo.d/`)

`fans.py` (step-1 counts at any batch), `trained.py`, `big_probe.py`, `demo_steps.py` (trained regime), `stats.py`
(corpus sums, token-level estimand), `calibrate.py`, `calibrate_more.py` (null and controls), `drift.py`,
`lr_optimum.py`, `adam_constants.py`, `t3_mc.py`, `pr418_collisions.py`, `summarize.py` (every table), `tok.py`,
`refcommon.py`; `out/` holds each run's JSON, the small checks' logs, `tables.md` and `trained_tables.md`.
