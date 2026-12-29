# Width and the butterfly at saturation — preregistration addendum, 2026-10-30

Addendum to `experiments/width_butterfly_preregistration.md`, written and committed before any run of
`experiments/width_butterfly_saturation.py`. All outcomes are reported; a value outside its band is refuted, with the
numbers.

**Why.** The registered 300-step run confirmed H1 only before saturation: no precision pair reached half the seed null
(engine bf16/null D_f 0.08-0.09 at every width), so "weights diverge fully while D_f stays ~n^-1/2" is untested.
Saturation of the pair needs the finite-width dynamics to separate same-init runs (rate lambda > 0); in the limit both
runs follow the same init-conditioned trajectory, so the pair's ceiling is the O(n^-1/2) fluctuation scale, the same
order as the engine arm's seed null. S1 tests whether that ceiling is reached at all.

**Seen before writing this.** The registered run's numbers (`width_butterfly --report`). A step-1 probe of the engine
bf16 pair (3 seeds): D_f slope -0.45 over n = 64..8192 (-0.32 over 64..2048, -0.26 in the registered run), so sigma at
step 1 is below 1/2 by an amount comparable to its seed noise. The frontend reads base init stds off the traced modules'
unseeded random draws, so the engine arm's constants differed by ~1-3 % between processes; the trace is now seeded
(`torch.manual_seed(0)`), which changes no pair (both runs of a pair always shared one trace).

**Setup.** As registered (MLP 32 -> n -> n -> 10, teacher task, Adam (0.9, 0.99), eps 1e-12, batch 64, one data
stream, 1024 held-out inputs, 2 threads), except: 10 000 steps, linear warmup over 15 steps then constant lr; widths
64, 128, 256, 512; arms `engine` and `sp_inv` (`sp` at a fixed lr has no limit and is not retested); variants `ref`
(fp32) and `bf16` only (the reordered-fp32 pair escapes by rare gate flips, a separate mechanism); seeds 0, 1, 2; lrs
not retuned: engine 2^-8, sp_inv 2^-9 x 64/n (the registered tuning). Checkpoints 1, 3, 10, 30, 100, 300, 1000, 2000,
3000, 5000, 7000, 10000. Statistics, null pairing, slopes and the bitwise repeat check as registered. Budget: about 25
min CPU; widths beyond 512 are not affordable at 10k steps on this box.

**Predictions (final step; every seed must be in band).**
- S1 (saturation reached) engine: bf16/null D_f >= 0.5 at every width.
- S2 engine bf16 D_f slope in [-0.75, -0.15] (H1 at saturation).
- S3 weights diverge fully: (a) engine bf16/null fc2 D_W >= 0.5 at every width; (b) engine bf16 fc2 D_W slope in
  [-0.25, 0.25].
- S4 engine bf16/null D_f ratio: slope vs n in [-0.25, 0.25] (both at the n^-1/2 fluctuation scale).
- S5 sp_inv bf16/null D_f ratio: slope vs n in [-0.75, -0.15] (its null is O(1) random init, its precision pair is
  not).
- S6 (H9's sign) t* = first checkpoint with bf16 D_f >= 0.5 x null D_f (threshold fixed here, as registered); per width
  the seed median. sigma = -(seed-mean step-1 D_f slope). Predicted: t* non-increasing in n if sigma < 1/2,
  non-decreasing if sigma > 1/2; ties count as consistent, so with |sigma - 1/2| <~ 0.25 over three octaves the test
  can only fail by an increase. Not evaluable if any seed has no t* or the seeds' sigma straddle 1/2.

**Analysis.** S2-S4 test the saturation regime only if S1 is confirmed; otherwise they are reported as pre-saturation
measurements at 10k steps and the H1 claim stays scoped to the pre-saturation regime. Diverged runs are reported and
excluded as registered.
