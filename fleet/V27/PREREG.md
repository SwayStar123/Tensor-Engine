# F200-V27 preregistration: MoE expert exposure under the release trainer

Written before any run. Engine premise: each routed expert's data exposure per step is B·a/N tokens
(`sde.parameter_exposures`, the route's `exposure_scale` / `exposure_constant`), i.e. balanced exposure.

## Setup (fixed in advance)
- Model: `DeepSeekV41` (the release `arch="deepseek"` model; `frontier.REDUCED["deepseek_v41"]` is the same class) at the
  smallest replica config: width 64, depth 1, experts N = 4, granularity 1 (k = a = 2), `Dims()` defaults, vocab 256.
  Two MoE layers (encoder, decoder).
- Built through `experiments.release.arms.construct(cfg, fast=True, indexer_loss=True)` = `run_model`: the trainer's
  sparse executor and its routing (sqrt-softplus scores + `balance` buffer bias, top-k, normalised x 1.5).
- Loss: `experiments.release.train.training_loss` (CE + indexer KL), summed and backpropagated as in `train.main`.
- Optimizer: AdamW, betas (0.9, 0.95), eps 1e-8, wd 0.1, warmup 2% then cosine-ish schedule from `train._schedule`
  (warmup_frac 0.02, final 0.1), single lr 2^-8, default PyTorch init (SP-like). CPU, fp32.
- Data: byte-level tokens (vocab 256) of the Python stdlib sources (real structured text; release FineWeb shards are not
  available here). B = 8 sequences x T = 128 tokens = 1024 tokens per step; B·a/N = 512 per expert per layer.
- 200 steps, seeds 0, 1, 2. Logged every step, every MoE layer: per-expert token counts (top-k on scores + balance,
  as executed), the balance buffer, and the loss terms.
- Control: forced uniform routing — each token's k experts drawn uniformly without replacement (same model, data,
  loss); its count spread is the sampling null at this token count.

## Statistics and decision rule
Per (seed, layer, step): share_e = count_e / (B·T·k/N); max/mean = max_e count_e / mean; CV across experts.
Drift: mean share per expert over steps 0-49 vs 150-199.
- Balanced exposure HOLDS if, in every seed and layer, the median-over-steps max/mean is within the control's 99th
  percentile of max/mean, and no expert's average share over the last 50 steps leaves [0.75, 1.25].
- It FAILS (verdict NEGATIVE for the premise) if any seed/layer has median max/mean above the control's 99th percentile
  or an expert's last-50 share outside [0.5, 1.5] (one expert getting ≤ half or ≥ 1.5x its assumed exposure).
- In between: "approximately holds" with the numbers stated.
- Balance loss active: YES only if the trainer's loss contains a term depending on routing counts, or the `balance`
  buffer changes from zero during training. Predicted: NO on both (grep finds no writer; `training_loss` has only CE +
  indexer KL).
