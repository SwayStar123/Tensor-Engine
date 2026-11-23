# P420 verdict: llama_lion

Llama under Lion: full agreement, then a measurement audit (audit.json): 24 cells, all HOLDS.

Engine frozen at `10bb50fd5` (origin/cl-train-v43). Cells: 96 (AGREE 72, NA_BOTH 24).

Measurement audit of agreed cells: HOLDS 24.

Classes: B1 = post-norm block: depth factor missing on the second branch and on the post-add norms; B2 = eps sized at the first step's gradient where training raises the gradient's scale; B3 = eps of a score-bias table shared by L blocks misses the sum over the blocks; G1 = exact width gauge (tied table / stream scale against the norm gain before the head); the engine's member rescales a constant-initialised gain; EQ = exact symmetry or zero-gradient parameter: same function; W = engine right, blind solver wrong.
