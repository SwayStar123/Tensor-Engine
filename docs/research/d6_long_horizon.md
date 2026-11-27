# d6 at long horizons: predictions and the onset (written before any new row)

Harness `experiments/d6_makeup.py` (GPT, n = 64, Adam, base lr 2^-7 at L0 = 4, corpus `b92220c0111bc31b`). k counts the
branch factor over the engine's coherent end; e_ind = −½, e_coh = −1 are read from `depth_factors` (`branch_exponents`).

## What d6 predicts for each new cell

With H̃(L) = 1 + (L − 1)ρ_T*(L) and ρ_T* the harness's estimator (the Gram ratio of the blocks' whole writes on the
probe batch, interpolated to the vertex; never fitted to optima), `predicted_shift` gives

  k*(L) − k*(4) = ½ log2(L/4) − ½ log2(H̃(L)/H̃(4))          (d6)
  ρ = 0 end: ½ log2(L/4);  ρ = 1 end: 0.

d6 vs the ρ = 0 end differ by ½ log2(H̃(L)/H̃(4)): only a deep L with ρ_T(L)·L well above ρ_T(4)·4 separates them.
The prediction is evaluated at each cell's measured ρ_T*. Forecasts below (for grids and power only) extrapolate
measured ρ_T, not optima: ρ_T*(4, 3000) = 0.18; ρ_T*(32) fell ×0.52 from 1000 to 3000 steps, applied to stage B's
1000-step ρ_T (0.036 at L = 64, 0.029 at 128); the upper end is ρ_T*(32, 3000) = 0.035 (ρ_T fell with L at every
horizon measured). For 9000 steps the same ×0.52 per 3× at L = 32, and ρ_T(4) between 0.18 and its ×1.41 rise (0.25).

| cell | forecast ρ_T(L) | d6 shift | ρ = 0 end | gap |
|---|---|---|---|---|
| L = 64, 3000 | 0.019–0.035 | +1.74 … +1.47 | +2.00 | 0.26–0.53 |
| L = 128, 3000 | 0.015–0.035 | +2.04 … +1.59 | +2.50 | 0.46–0.91 |
| L = 32, 9000 | 0.009–0.035 (ρ_T(4) 0.18–0.25) | +1.28 … +1.73 | +1.50 | −0.23–0.22 |

At 9000 steps d6 and the ρ = 0 end coincide within ±0.25 at L = 32: that cell tests whether d6 keeps holding, not the
separation. With k*(4, 3000) = 0.92 the predicted optima are k*(64) ≈ 2.4–2.9 (ρ = 0: 2.9), k*(128) ≈ 2.5–3.0
(ρ = 0: 3.4). k*(4) fell 1.6 octaves from 1000 to 3000 steps (log2 3 = 1.58: lr·T held fixed); the same fall gives
k*(4, 9000) ≈ −0.7, so k*(32, 9000) ≈ +0.6 … +1.0.

## When d6 should start to hold

d6 fixes the optimum's makeup m* = c*·H^½ across depth: it assumes the depth-L optimum is set by the same depth-free
target for the trained stream as the base depth's, with depth entering only through how the blocks' writes add (H).
Its only horizon channel is ρ_T(T). Measured, that channel is far too small to carry the onset: from 1000 to 3000 steps
d6's predicted shift at L = 32 moved +0.92 → +1.27 (+0.35), while the measured shift moved −1.30 → +1.22 (+2.5). So
the regime boundary is not a function of ρ_T and T inside d6, and nothing else in the theory (the engine's exponents,
ρ_T, g, the horizon) measures it. **It cannot be derived from quantities the theory has; no threshold is fitted.**

Stated premise, in words: **d6 applies when, at the tuning horizon, the target depth L at its own optimum trains to a
lower loss than the base depth L0 (the extra depth is used).** Below that regime the optimum is set by the horizon
(the base factor tracks lr·T at L = 4) rather than by the stream's makeup, and depth-free makeup has no reason to hold.
The premise is checked by a sign, F*(L) − F*(L0) < 0 with its interval below 0, not by a fitted constant. It predicts
for the new cells: where depth helps, d6 is not rejected. A cell where depth helps and d6 is rejected refutes it.

The engine cannot evaluate this premise from structure; `depth_factors` should list it as a stated assumption of the
d6 factor (design note on #503), not compute it.

**Retrospective check (old rows, after this note was committed):** at n = 256, 1000 steps, depth helps
(F*(32) − F*(4) = −0.024 [−0.037, −0.013]) and d6 is rejected. "Depth helps" is therefore not sufficient; the premise
above is contradicted as written. What remains: at n = 64 d6 failed at 1000 steps and held at 3000, at every width it
failed at 1000. The onset tracks the horizon, not whether depth helps; the theory still has no quantity for it.

## Outcome (tests 5–8)

d6 held at every new cell where depth helps: L = 64 at 3000 steps (residual −0.16), L = 32 at 9000 (−0.04). L = 128
at 3000 trains no better than L = 4, its optimum sits 0.76 below d6 (inside a wide interval), the same direction as
every 1000-step failure. No cell separated d6 from the ρ = 0 end by its registered rule; the 9000-step cell's interval
excludes that end, unregistered. The onset stays underived: d6 holds on every cell measured past the horizon at which
the depth is no longer undertrained, and "depth helps" alone is not that horizon (n = 256, 1000 steps).
