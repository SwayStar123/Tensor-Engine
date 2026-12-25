# F200-V23a: Mamba selective-SSM width exponents, blind vs engine

Master bbf02df, verified core built (GMP 6.3.0). Blind derivation committed first (`blind.md`, commit before any
engine run). Model: `mamba.py` (embed, RMSNorm, one residual Mamba block, head; di = 2n, R = n/4, N = K = 4).
Engine: `derive.py` -> `engine_output.txt` (trace widths 16/32/64). Coordinate check: `coord.py` -> `coord_output.txt`,
`coord_results.json` (widths 64-512, 3 seeds, 10 steps, RMS entry change of the parameter).

## Table (exponents of n; multiplier n^0 everywhere in both)

SGD, AdamW and sign (LION): all 30 init/lr cells agree (hidden: init -1/2, lr 0 / -1 / -1; vectors: init 0, lr
+1 / 0 / 0; x_B, x_C: init -1, lr -1). Muon: hidden 0, x_B/x_C -1/2, inits all agree. Disagreements:

| cell | blind | engine | measured (slope of RMS Δθ) | verdict |
|---|---|---|---|---|
| Muon lr conv1d.w/.b, dt_proj.bias, A_log, D | +1/2 | 0 | engine's execution (Adam on vectors), lr n^0: conv/D +0.00; literal NS-Muon: lr n^0 -0.50, lr n^(1/2) 0.00 | differing assumption, engine does not lose: the engine's MUON runs Adam on these (`Orthogonal` docstring: "vectors run Adam", A_log n x 4 classed vector); the blind assumed off-label NS on them, where +1/2 is right |
| x_proj as one tensor | init -1, lr per optimizer | refused ("not a power law ... use separate tensors") | not run | sound refusal; split into x_dt/x_B/x_C |

## Findings (not cells)
1. `exp(dt * A)`, A = -exp(A_log), is refused (sign of softplus x (-exp) not derived); `exp(-(dt*exp(A_log)))` traces.
2. Without the core, the refusal's own suggested form `exp(-softplus(x))` is also refused (conservative path).
3. `Traced.apply_multipliers` refuses the target LM(64): "builds trace differently at mamba_conv1d"; unresolved, so
   the coordinate check sets the engine table by hand (a reimplementation, not `EngineOptimizer`).
4. Agreed cells A_log / dt_proj.bias under Adam lr n^0 show RMS Δθ slopes -0.38 / -0.22 over 10 steps (conv, D flat):
   consistent with the B = C ≈ 0 init saddle (their gradients pass through B·C); not decided here.
