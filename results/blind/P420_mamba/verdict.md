# P420 verdict: mamba

Reduced selective SSM (A fixed at -1; author_notes.md lists the refusals and two frontend crashes). Every step-0 slope matches the engine, every step-10 slope the blind side.

Engine frozen at `10bb50fd5` (origin/cl-train-v43). Cells: 112 (AGREE 107, DIFF 5).

| cell | engine | blind | referee | conf. | measured | class |
|---|---|---|---|---|---|---|
| `blocks.*.mixer.dt_in.weight / eps / width` | -2 | -1 | convention | medium | step 0: -1.95 +- 0.08; step 10: -1.13 +- 0.11 | B2 |
| `blocks.*.mixer.dt_proj.weight / eps / width` | -2 | -1 | convention | medium | step 0: -1.94 +- 0.08; step 10: -1.13 +- 0.11 | B2 |
| `blocks.*.mixer.dt_proj.bias / eps / width` | -2 | -1 | convention | medium | step 0: -2.00 +- 0.08; step 10: -1.22 +- 0.10 | B2 |
| `blocks.*.mixer.B_proj.weight / eps / width` | -1 | 0 | convention | medium | step 0: -0.99 +- 0.07; step 10: -0.00 +- 0.14 | B2 |
| `blocks.*.mixer.C_proj.weight / eps / width` | -1 | 0 | convention | medium | step 0: -0.97 +- 0.06; step 10: -0.03 +- 0.14 | B2 |

Classes: B1 = post-norm block: depth factor missing on the second branch and on the post-add norms; B2 = eps sized at the first step's gradient where training raises the gradient's scale; B3 = eps of a score-bias table shared by L blocks misses the sum over the blocks; G1 = exact width gauge (tied table / stream scale against the norm gain before the head); the engine's member rescales a constant-initialised gain; EQ = exact symmetry or zero-gradient parameter: same function; W = engine right, blind solver wrong.
