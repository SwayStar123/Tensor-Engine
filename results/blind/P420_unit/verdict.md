# P420 verdict: unit

Unit gauge, 12 named multipliers: full agreement (120 cells), then a measurement audit (audit.json): 34 cells, 33 HOLDS, 1 CONVENTION (head wd:width, 0 trained / +1/2 at init). The o multiplier's O(1) unit constant drifts per layer and with depth by up to ~6% (author_notes.md).

Engine frozen at `10bb50fd5` (origin/cl-train-v43). Cells: 120 (AGREE 120).

Measurement audit of agreed cells: CONVENTION 1, HOLDS 33.

Classes: B1 = post-norm block: depth factor missing on the second branch and on the post-add norms; B2 = eps sized at the first step's gradient where training raises the gradient's scale; B3 = eps of a score-bias table shared by L blocks misses the sum over the blocks; G1 = exact width gauge (tied table / stream scale against the norm gain before the head); the engine's member rescales a constant-initialised gain; EQ = exact symmetry or zero-gradient parameter: same function; W = engine right, blind solver wrong.
