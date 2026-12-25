# F200-V27 re-run with the MoE balancer: what is fixed

Protocol: `fleet/V27/PREREG.md` (branch `claude/fleet-v27-moe-exposure-9erj2k`, 041e74d), unchanged except:

- Model built with `arms.construct(cfg, fast=True, indexer_loss=True, balancer=True)` (what `arms.run_model` now builds
  for DeepSeek); loss = CE + indexer KL + balance loss (`train.training_loss`), and `train.rebalance` after every
  optimizer step, as `train.main` runs them.
- Widths 64 (V27's) and 256; everything else as V27 (depth 1, N = 4, k = 2, B·T = 1024, AdamW lr 2^-8, 200 steps,
  seeds 0-2, byte-level stdlib text, CPU fp32).
- Control: V27's uniform-routing run (`out/uniform.json`, copied): its load counts do not depend on the model.
- Comparison: the same script with `--off` (no balancer) at both widths; at width 64 it must reproduce V27.
- Statistics and decision rule: V27's, by `analyze.py` (last 50 steps = steps 150-199).
- Added readings: the bias buffer, the balance loss, the trainer's logged spread against the counted one, and the rate
  of top-k boundary ties (k-th and (k+1)-th selection score equal) in fp32 and with the router's scores under BF16
  autocast, with and without the fp32 bias.

Not preregistered (run after the 200-step result was seen, reported as such): the same runs at 1000 steps
(`--steps 1000`; the lr schedule then spans 1000 steps), to see where the bias update takes the loads once its travel
(0.001 per step) is no longer the limit.
