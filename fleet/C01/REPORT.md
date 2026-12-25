# F200-C01: default RMSNorm eps under bf16 autocast — NEGATIVE

Master bbf02df, torch 2.14.1+cpu, verified core built. No engine/test/doc edits. ~21 wall minutes.

## Result

**The bf16 eps (7.8e-3) never applies.** On torch 2.14.1, `F.rms_norm` / `nn.RMSNorm` with `eps=None` apply
float32's eps (1.19e-7) to bfloat16 and float16 inputs too, in and out of autocast, fused and unfused
(`rule_check.txt`: x = 1e-3 gives y = 0.945, where finfo(bfloat16).eps would give 0.0113). Only float64 gets its
own finfo eps. This contradicts torch's documented rule (finfo(x.dtype).eps).

Per site under `torch.autocast('cpu', dtype=torch.bfloat16)` (`sites.txt`, `sites_report.json`; eps measured by
probing the same call path, same dtype and autocast state):

| model | sites | float32 input | bfloat16 input | executed eps |
|---|---|---|---|---|
| deepseek_v41 (and headwise) | 43 | 20: stream norms, hc / collapse `F.rms_norm` | 23: q_norm, kv_norm, c_norm, kv_global_norm, per-head q norm, indexer norms | 1.19e-7 at all |
| kimi_k3 | 19 | 9: norm1 / norm2 / final | 10: KDA output norm, q_norm, kv_norm, moe.norm | 1.19e-7 at all |
| llama dense, QK-norm | 9 | 5: attn_norm / mlp_norm / final | 4: the parameter-free q and k norms (llama.py:42-43) | 1.19e-7 at all |

The stream stays float32 (embedding is not autocast; float32 + bf16 promotes), so stream norms see float32; every
norm fed by a Linear sees bf16. Either way the executed eps equals the traced one, so **the crossovers do not move**:
~46.6x and ~4.19e6x stand under bf16 autocast (and with weights cast to bf16).

## Counterfactual: if finfo(bfloat16).eps applied

All four located crossovers sit on bf16-input sites, order -1 along width, so each scales by 2^-16
(`crossover_shift.txt`; re-derived by the engine with the graph's eps attrs set to 2^-7, `crossovers.py`):

| site | traced eps | bf16 eps |
|---|---|---|
| enc.0.attn.body.kv_norm | 4.19e6x (2^22) | **64x** |
| enc.0.attn.body.c_norm, kv_global_norm, dec.0.attn.body.kv_norm | 46.6x | **7.1e-4x**: below the base width, the base build is already eps-dominated |

Kimi's crossovers are underived ratios in the golden; its executed base moments (KDA output norm 1.8e-6,
moe.norm 2e-3) are both below 7.8e-3, so those sites would be eps-dominated at base too. Only deepseek_v41_headwise
/ deepseek_v41 was re-derived (351 s each); Kimi and Llama were not derived.

## What is actually wrong in the engine

The engine's rule "default eps = finfo(dtype).eps" disagrees with executed torch for half dtypes, in the opposite
direction to the task's premise (read from code, not executed here):

- `frontend.py:7469` (and 6782): tracing a bf16 record would store 7.8e-3 where torch executes 1.19e-7.
- `validate.executed_eps`, `primitives.base.default_eps(op, dtype)` / `other_eps`, `norm._eps` /
  `machine_epsilon`, `roles._above_floor`: all compute finfo(run dtype).eps, so a bf16 run is reported as executing
  another eps and off its stated branch when it is not.
- `other_eps` takes one run dtype; under autocast the input dtype differs per site.

## Proposed general fix (not patched)

1. One source for "the eps this op executes with": read by execution, not from finfo. The frontend probes each
   default-eps site's own call (as `sites.py: measured_eps`) in the recorded input dtype, or reads a
   dtype -> eps table built by that probe and checked by a Lean-vs-torch differential test. It must be version-read:
   torch's docs promise finfo(x.dtype).eps, so a later torch may make the counterfactual real.
2. Record the executed input dtype per site, and let the user declare the execution context (autocast dtype) at
   trace; replay it in the recorded forward so each site carries its own dtype. `executed_eps`, `other_eps`,
   `_above_floor` and the crossover location then read that per-site value.
3. State the eps and dtype each located crossover was read at (`Stated`), so a run in another context is refused or
   re-located instead of silently reusing the float32 location.

## Files

`rule_check.py/.txt` (bare-call rule), `sites.py`, `sites.txt`, `sites_report.json`, `sites.json` (per-site
execution), `crossovers.py`, `crossovers_*.json`, `crossover_shift.txt` (engine re-derivation).
