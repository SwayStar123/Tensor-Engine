# W7 verdict: mamba2

Mamba-2 / SSD (AdamW), nine frontend concessions. Every init and eps_init cell to the engine, every eps_trained cell to the blind side.

Engine frozen at `36fae2e31` (origin/master (36fae2e)). Cells: 220 (AGREE 200, DIFF 20).

| cell | engine | blind | referee | conf. | measured | class |
|---|---|---|---|---|---|---|
| `blocks.*.mixer.B_proj.weight:init_std:width` | -1 | -1/2 | engine | medium | trained-regime one-step change of B pre-activation: +0.39 +- 0.05 (top-3 widths +0.62) with init -1/2, -0.21 +- 0.05 with init -1 | W |
| `blocks.*.mixer.B_proj.weight:eps_init:width` | -1 | -1/2 | engine | medium | -1.01 +- 0.09 (init -1); -0.49 +- 0.08 (init -1/2) | W |
| `blocks.*.mixer.B_proj.weight:eps_trained:width` | -1 | 0 | blind | medium | -0.18 +- 0.09 (top-3 widths +0.06) | B2 |
| `blocks.*.mixer.conv_B.weight:eps_init:width` | -3/2 | -1/2 | engine | medium | -1.59 +- 0.08 (init -1); -0.55 +- 0.07 (init -1/2) | W |
| `blocks.*.mixer.conv_B.weight:eps_trained:width` | -3/2 | 0 | blind | medium | -0.21 +- 0.08 (top-3 widths -0.01) | B2 |
| `blocks.*.mixer.conv_B.bias:eps_init:width` | -1 | -1/2 | engine | medium | -1.08 +- 0.07 (init -1); -0.55 +- 0.07 (init -1/2) | W |
| `blocks.*.mixer.conv_B.bias:eps_trained:width` | -1 | 0 | blind | medium | -0.14 +- 0.09 (top-3 widths -0.01) | B2 |
| `blocks.*.mixer.C_proj.weight:init_std:width` | -1 | -1/2 | engine | medium | trained-regime one-step change of C pre-activation: +0.48 +- 0.06 (top-3 widths +0.83) with init -1/2, -0.12 +- 0.04 with init -1 | W |
| `blocks.*.mixer.C_proj.weight:eps_init:width` | -1 | -1/2 | engine | medium | -1.17 +- 0.09 (init -1); -0.60 +- 0.08 (init -1/2) | W |
| `blocks.*.mixer.C_proj.weight:eps_trained:width` | -1 | 0 | blind | medium | -0.06 +- 0.09 (top-3 widths +0.22) | B2 |
| `blocks.*.mixer.conv_C.weight:eps_init:width` | -3/2 | -1/2 | engine | medium | -1.71 +- 0.09 (init -1); -0.62 +- 0.08 (init -1/2) | W |
| `blocks.*.mixer.conv_C.weight:eps_trained:width` | -3/2 | 0 | blind | medium | -0.15 +- 0.08 (top-3 widths +0.19) | B2 |
| `blocks.*.mixer.conv_C.bias:eps_init:width` | -1 | -1/2 | engine | medium | -1.25 +- 0.07 (init -1); -0.69 +- 0.08 (init -1/2) | W |
| `blocks.*.mixer.conv_C.bias:eps_trained:width` | -1 | 0 | blind | medium | -0.07 +- 0.08 (top-3 widths +0.07) | B2 |
| `blocks.*.mixer.dt_proj.weight:eps_init:width` | -2 | -1 | engine | medium | -2.13 +- 0.09 (init -1); -1.05 +- 0.09 (init -1/2) | W |
| `blocks.*.mixer.dt_proj.weight:eps_trained:width` | -2 | -1 | blind | high | -0.90 +- 0.08 (top-3 widths -0.70) | B2 |
| `blocks.*.mixer.dt_bias:eps_init:width` | -2 | -1 | engine | medium | -2.07 +- 0.10 (init -1); -1.03 +- 0.10 (init -1/2) | W |
| `blocks.*.mixer.dt_bias:eps_trained:width` | -2 | -1 | blind | high | -0.89 +- 0.08 (top-3 widths -0.75) | B2 |
| `blocks.*.mixer.A_log:eps_init:width` | -2 | -1 | engine | medium | -2.15 +- 0.10 (init -1); -1.07 +- 0.10 (init -1/2) | W |
| `blocks.*.mixer.A_log:eps_trained:width` | -2 | -1 | blind | high | -0.78 +- 0.12 (top-3 widths -0.75) | B2 |

Measurement audit of agreed cells: HOLDS 21; planted controls: FALSIFIED, FALSIFIED, FALSIFIED.

Classes: N1 = eps at init where two backward paths cancel at the init state (the gradient is read at the larger path); N2 = SOAP sizes a fused matrix's eps on its smallest row block (Rotated declares no row-block share); N3 = eps_init along depth of a pre-stack parameter the loss reads only through the blocks (class-token read); B2 = eps_trained: the engine's one eps is the first steps' (stated: eps below the trained gradient); EQ = exact symmetry or zero-gradient parameter: same function; CV = convention: eps_init of a fused bias whose row blocks have different gradient scales (a family; the engine takes the smallest block); W = engine right, blind solver wrong.
