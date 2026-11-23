# P420 verdict: ngpt

Engine answer from the zoo graph (the traced plain-torch nGPT is refused as infeasible: engine/trace_refusal.txt). s_z eps:width is the cleanest B2 cell (slope -0.47 at step 0, 0.00 from step 2). The q/k/s_q/s_k verdicts rest on a task the referee built; on the source's task the slope stays at the engine's value.

Engine frozen at `10bb50fd5` (origin/cl-train-v43). Cells: 158 (AGREE 127, DIFF 15, NA_BOTH 16).

| cell | engine | blind | referee | conf. | measured | class |
|---|---|---|---|---|---|---|
| `blocks.*.q.weight / eps / width` | -3/2 | -1 | blind | medium | step 0: -1.45 +- 0.04; attention-relevant task: -0.97 +- 0.16 (step 40), -0.87 +- 0.26 (step 80); source's own-token task: -1.28 to -1.78, never reaches -1 | B2 |
| `blocks.*.k.weight / eps / width` | -3/2 | -1 | blind | medium | k only in the 8-step own-token run: -1.45 +- 0.01 (step 0) to -1.32 +- 0.01 (step 7), tracking q; inconclusive on its own | B2 |
| `blocks.*.s_q / eps / width` | -3/2 | -1 | blind | medium | step 0: -1.44 +- 0.06; attention-relevant task: -1.00 +- 0.12 (step 20), -0.92 +- 0.18 (step 40); own-token task: -1.21 to -1.75 | B2 |
| `blocks.*.s_k / eps / width` | -3/2 | -1 | blind | medium | identical to s_q in the 8-step run (-1.43 +- 0.04 at step 0, -1.30 +- 0.02 at step 7); not separately tracked in the long runs | B2 |
| `blocks.*.s_q / width / invariant:eps_rel` | -3/2 | -1 | blind | medium | as s_q eps | B2 |
| `blocks.*.s_k / width / invariant:eps_rel` | -3/2 | -1 | blind | medium | as s_k eps | B2 |
| `ALPHA_SCALE / value / depth` | -1 | 0 | equivalent | high | A vs B effective-alpha and logit trajectories differ by exactly 0.0 over 30 steps at L=2,4,8 (float64, eps and wd active) | EQ |
| `blocks.*.alpha_attn / lr / depth` | -1 | 0 | equivalent | high | trajectory difference 0.0 | EQ |
| `blocks.*.alpha_attn / eps / depth` | 0 | -1 | equivalent | high | trajectory difference 0.0 | EQ |
| `blocks.*.alpha_attn / wd / depth` | 1 | 0 | equivalent | high | trajectory difference 0.0 | EQ |
| `blocks.*.alpha_mlp / lr / depth` | -1 | 0 | equivalent | high | trajectory difference 0.0 | EQ |
| `blocks.*.alpha_mlp / eps / depth` | 0 | -1 | equivalent | high | trajectory difference 0.0 | EQ |
| `blocks.*.alpha_mlp / wd / depth` | 1 | 0 | equivalent | high | trajectory difference 0.0 | EQ |
| `s_z / eps / width` | -1/2 | 0 | blind | high | grad slope -0.47 +- 0.05 at step 0, then -0.06 +- 0.01 (step 1) and 0.00 +- 0.01 from step 2 to 80, in both tasks | B2 |
| `s_z / width / invariant:eps_rel` | -1/2 | 0 | blind | high | as s_z eps | B2 |

Classes: B1 = post-norm block: depth factor missing on the second branch and on the post-add norms; B2 = eps sized at the first step's gradient where training raises the gradient's scale; B3 = eps of a score-bias table shared by L blocks misses the sum over the blocks; G1 = exact width gauge (tied table / stream scale against the norm gain before the head); the engine's member rescales a constant-initialised gain; EQ = exact symmetry or zero-gradient parameter: same function; W = engine right, blind solver wrong.
