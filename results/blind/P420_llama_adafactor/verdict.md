# P420 verdict: llama_adafactor

Llama under Adafactor (factored second moment, clipping, absolute lr).

Engine frozen at `10bb50fd5` (origin/cl-train-v43). Cells: 96 (AGREE 94, DIFF 2).

| cell | engine | blind | referee | conf. | measured | class |
|---|---|---|---|---|---|---|
| `blocks.*.attn.q.weight / eps / width` | -5/2 | -3/2 | blind | medium | G^2 slope -2.50 +- 0.02 at init; -1.34 +- 0.05 (all n) / -1.49 +- 0.06 (n>=128) after 20 steps, -1.53 +- 0.10 with base std 0.02; drifts to about -0.8..-1.2 by 60 steps (not a clean plateau) | B2 |
| `blocks.*.attn.k.weight / eps / width` | -5/2 | -3/2 | blind | medium | G^2 slope -2.52 +- 0.02 at init; -1.35 +- 0.03 (all n) / -1.47 +- 0.05 (n>=128) after 20 steps, -1.48 +- 0.08 with base std 0.02; drifts to about -0.8..-1.2 by 60 steps (not a clean plateau) | B2 |

Classes: B1 = post-norm block: depth factor missing on the second branch and on the post-add norms; B2 = eps sized at the first step's gradient where training raises the gradient's scale; B3 = eps of a score-bias table shared by L blocks misses the sum over the blocks; G1 = exact width gauge (tied table / stream scale against the norm gain before the head); the engine's member rescales a constant-initialised gain; EQ = exact symmetry or zero-gradient parameter: same function; W = engine right, blind solver wrong.
