# P420 verdict: gemma

Soft-capped scores and logits, tied head (knob head_multiplier: n^-1/2 on both sides). Frozen without a causal mask and without Gemma 2's post-branch norms (author_notes.md: refusals).

Engine frozen at `10bb50fd5` (origin/cl-train-v43). Cells: 90 (AGREE 88, DIFF 2).

| cell | engine | blind | referee | conf. | measured | class |
|---|---|---|---|---|---|---|
| `blocks.*.attn.q_proj.weight / eps / width` | -5/4 | -3/4 | blind | medium | q grad RMS slope -1.279 +- 0.010 at step 0; -0.78 +- 0.04 at step 10 (lr 2e-2); -0.95 +- 0.04 at step 12 (lr 3e-3, pre-asymptotic) | B2 |
| `blocks.*.attn.k_proj.weight / eps / width` | -5/4 | -3/4 | blind | medium | k grad RMS slope -1.271 +- 0.011 at step 0; -0.78 +- 0.07 at step 10 (lr 2e-2); -0.97 +- 0.03 at step 12 (lr 3e-3, pre-asymptotic) | B2 |

Classes: B1 = post-norm block: depth factor missing on the second branch and on the post-add norms; B2 = eps sized at the first step's gradient where training raises the gradient's scale; B3 = eps of a score-bias table shared by L blocks misses the sum over the blocks; G1 = exact width gauge (tied table / stream scale against the norm gain before the head); the engine's member rescales a constant-initialised gain; EQ = exact symmetry or zero-gradient parameter: same function; W = engine right, blind solver wrong.
