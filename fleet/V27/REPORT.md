# F200-V27 report: MoE expert exposure under the release trainer

Verdict: **NEGATIVE.** Balanced exposure B·a/N does not hold, and no balancing mechanism is active.

Setup as preregistered (PREREG.md): `DeepSeekV41` width 64, depth 1, N = 4, k = 2, built by `arms.construct(fast=True,
indexer_loss=True)`, loss `train.training_loss` (CE + indexer KL), AdamW lr 2^-8 with `train._schedule`, byte-level
stdlib text, B·T = 1024 tokens per step (B·a/N = 512), 200 steps, seeds 0-2. Control: uniform random top-k routing.
Raw output: `out/routed.json`, `out/uniform.json`, `out/analysis.txt` (`python fleet/V27/analyze.py fleet/V27/out`).

| | median max/mean | min share seen | last-50 share range |
|---|---|---|---|
| control (null) | 1.035 (q99 1.088) | 0.863 | ~1 ± 0.03 |
| encoder MoE, seeds 0/1/2 | 1.46 / 1.39 / 1.35 | 0.20 / 0.27 / 0.36 | [0.41, 1.42] / [0.47, 1.36] / [0.54, 1.36] |
| decoder MoE, seeds 0/1/2 | 1.74 / 1.88 / 1.66 | 0.06 / 0.02 / 0.02 | [0.31, 1.73] / [0.18, 1.89] / [0.13, 1.70] |

(max/mean ≤ 2 = k·... ceiling: share 2 means every token picks that expert.)

- Imbalance is present at init (step-0 max/mean 1.22-1.48, above the null q99) and grows then locks in: the
  per-expert ranking is stable from ~step 20 (drift first-50 → last-50 widens the spread, it never contracts).
- 6/6 seed-layers fail the preregistered rule (median max/mean > null q99, and a last-50 share outside [0.5, 1.5]).
  The worst expert sees 0.13-0.18x of B·a/N; the busiest 1.7-1.9x.
- Balance loss active: **no.** `training_loss` has no routing term; the `balance` buffer is never written (stayed exactly
  0 in all runs; no writer in the repo, `grep`), so the routing bias DeepSeek's aux-loss-free scheme relies on is inert.

Consequence: the engine's per-expert exposure (and its batch/duration clocks, β clocks per expert) rests on a premise
the release trainer does not realise; per-expert exposure spreads over ~0.1x-1.9x of B·a/N. Either the trainer gets the
bias update (or an aux loss), or the engine states balanced exposure as an unmet premise for this trainer.

Limits: CPU fp32, smallest replica (width 64, N = 4, vocab 256), byte text not the release shards, default init (not
the engine arm's), one lr. The mechanism (no balancing signal at all) does not depend on these; magnitudes may.
