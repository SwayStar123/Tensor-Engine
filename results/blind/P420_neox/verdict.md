# P420 verdict: neox

Parallel residual. Not refereed: its 4 q/k eps:width cells (engine -5/4, blind -3/4) are the gemma dispute (same optimizer, fixed head count, same n^-1/4 q/k split) and are classed B2 by reference. Engine report crash: derivation.undetermined() raises 'cannot capture final desiderata' with RoPE and the q/k exchange (engine/undetermined.error.txt).

Engine frozen at `10bb50fd5` (origin/cl-train-v43). Cells: 160 (AGREE 156, AGREE_IN_FAMILY 4).

Not refereed (classed by reference, see the note above):

- `layers.*.attention.query.weight|eps|width`: engine -5/4, blind -3/4 (B2)
- `layers.*.attention.query.bias|eps|width`: engine -5/4, blind -3/4 (B2)
- `layers.*.attention.key.weight|eps|width`: engine -5/4, blind -3/4 (B2)
- `layers.*.attention.key.bias|eps|width`: engine -5/4, blind -3/4 (B2)

Classes: B1 = post-norm block: depth factor missing on the second branch and on the post-add norms; B2 = eps sized at the first step's gradient where training raises the gradient's scale; B3 = eps of a score-bias table shared by L blocks misses the sum over the blocks; G1 = exact width gauge (tied table / stream scale against the norm gain before the head); the engine's member rescales a constant-initialised gain; EQ = exact symmetry or zero-gradient parameter: same function; W = engine right, blind solver wrong.
