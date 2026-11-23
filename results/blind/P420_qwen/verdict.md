# P420 verdict: qwen

GQA + QK-norm (head dim fixed, heads grow). Opus solver, paper derivation. Thin referee support: the slope reaches 0 only in one window (steps 64-128) and is back at -1/2 by step 200.

Engine frozen at `10bb50fd5` (origin/cl-train-v43). Cells: 112 (AGREE 110, DIFF 2).

| cell | engine | blind | referee | conf. | measured | class |
|---|---|---|---|---|---|---|
| `blocks.*.attn.q_norm.weight / eps / width` | -1/2 | 0 | blind | medium | step 0: -0.53 +- 0.05; step 32: -0.20 +- 0.05; step 64: -0.05 +- 0.06; step 128: -0.17 +- 0.06 (step 200: -0.53 +- 0.11, confounded by width-dependent loss convergence) | B2 |
| `blocks.*.attn.k_norm.weight / eps / width` | -1/2 | 0 | blind | medium | step 0: -0.53 +- 0.04; step 32: -0.22 +- 0.04; step 64: -0.00 +- 0.06; step 128: -0.07 +- 0.06 (step 200: -0.47 +- 0.10, confounded by width-dependent loss convergence) | B2 |

Classes: B1 = post-norm block: depth factor missing on the second branch and on the post-add norms; B2 = eps sized at the first step's gradient where training raises the gradient's scale; B3 = eps of a score-bias table shared by L blocks misses the sum over the blocks; G1 = exact width gauge (tied table / stream scale against the norm gain before the head); the engine's member rescales a constant-initialised gain; EQ = exact symmetry or zero-gradient parameter: same function; W = engine right, blind solver wrong.
