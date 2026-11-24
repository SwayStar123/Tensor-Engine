# W7 verdict: unet_adafactor

The same U-Net under Adafactor: only the dead k.bias cells differ.

Engine frozen at `36fae2e31` (origin/master (36fae2e)). Cells: 1280 (AGREE 1247, EPS_TRAINED_KNOWN 9, ONE_SIDED 24).

| cell | engine | blind | referee | conf. | measured | class |
|---|---|---|---|---|---|---|
| `down.1.blocks.*.attn.k.bias:lr:width` | n/a | -1/4 | equivalent | high | k.bias grad RMS slope +0.01 +- 0.38 (f32), +0.20 +- 0.38 (f64); rounding floor, ~1e-7 (f32) / ~1e-15 (f64) of q.bias grad | EQ |
| `down.1.blocks.*.attn.k.bias:lr:depth` | n/a | 0 | equivalent | high | k.bias grad RMS slope -0.41 +- 0.14 (f32), -0.10 +- 0.11 (f64); rounding floor | EQ |
| `down.1.blocks.*.attn.k.bias:eps_init:width` | n/a | -5/2 | equivalent | high | quantity eps is added to (g^2) is rounding noise: g RMS 3e-12..1.5e-11 (f32), 6e-21..4e-20 (f64), slope +0.01 +- 0.38 / +0.20 +- 0.38 | EQ |
| `down.1.blocks.*.attn.k.bias:eps_init:depth` | n/a | -2 | equivalent | high | g RMS slope -0.41 +- 0.14 (f32), -0.10 +- 0.11 (f64); rounding floor | EQ |
| `down.1.blocks.*.attn.k.bias:eps_trained:width` | n/a | -3/2 | equivalent | high | after 10 training steps g RMS slope +0.01 +- 0.38 (f32), +0.20 +- 0.38 (f64); rounding floor | EQ |
| `down.1.blocks.*.attn.k.bias:eps_trained:depth` | n/a | -2 | equivalent | high | g RMS slope -0.41 +- 0.14 (f32), -0.10 +- 0.11 (f64); rounding floor | EQ |
| `down.1.blocks.*.attn.k.bias:wd:width` | n/a | 1/4 | equivalent | high | output change from k.bias + N(0,1): 1.1e-7..1.9e-7 relative (f32), ~3e-16 (f64), slope +0.11 +- 0.10 / +0.04 +- 0.04; q.bias reference ~1e-2 | EQ |
| `down.1.blocks.*.attn.k.bias:wd:depth` | n/a | 0 | equivalent | high | output change from k.bias + N(0,1): slope +0.05 +- 0.03 (f32), +0.08 +- 0.03 (f64), at rounding floor | EQ |
| `mid_attn.k.bias:lr:width` | n/a | -1/4 | equivalent | high | k.bias grad RMS slope -0.25 +- 0.33 (f32), +0.15 +- 0.20 (f64); rounding floor, ~1e-7 / ~1e-15 of q.bias grad | EQ |
| `mid_attn.k.bias:lr:depth` | n/a | 0 | equivalent | high | k.bias grad RMS slope -0.24 +- 0.20 (f32), -0.30 +- 0.13 (f64); rounding floor | EQ |
| `mid_attn.k.bias:eps_init:width` | n/a | -5/2 | equivalent | high | g RMS 2e-12..9e-12 (f32), 6e-21..1.4e-20 (f64), slope -0.25 +- 0.33 / +0.15 +- 0.20 | EQ |
| `mid_attn.k.bias:eps_init:depth` | n/a | 0 | equivalent | high | g RMS slope -0.24 +- 0.20 (f32), -0.30 +- 0.13 (f64); rounding floor | EQ |
| `mid_attn.k.bias:eps_trained:width` | n/a | -3/2 | equivalent | high | after 10 training steps g RMS slope -0.25 +- 0.33 (f32), +0.15 +- 0.20 (f64); rounding floor | EQ |
| `mid_attn.k.bias:eps_trained:depth` | n/a | 0 | equivalent | high | g RMS slope -0.24 +- 0.20 (f32), -0.30 +- 0.13 (f64); rounding floor | EQ |
| `mid_attn.k.bias:wd:width` | n/a | 1/4 | equivalent | high | output change from k.bias + N(0,1): 1.1e-7..1.8e-7 (f32), ~3e-16 (f64), slope +0.09 +- 0.10 / +0.02 +- 0.04; q.bias reference ~5e-3 | EQ |
| `mid_attn.k.bias:wd:depth` | n/a | 0 | equivalent | high | output change from k.bias + N(0,1): slope +0.06 +- 0.02 (f32), +0.13 +- 0.04 (f64), at rounding floor | EQ |
| `up.0.blocks.*.attn.k.bias:lr:width` | n/a | -1/4 | equivalent | high | k.bias grad RMS slope -0.41 +- 0.24 (f32), +0.38 +- 0.34 (f64); rounding floor, ~1e-7 / ~1e-15 of q.bias grad | EQ |
| `up.0.blocks.*.attn.k.bias:lr:depth` | n/a | 0 | equivalent | high | k.bias grad RMS slope -0.54 +- 0.15 (f32), -0.43 +- 0.11 (f64); rounding floor (tracks the overall gradient scale, magnitude 3e-12 / 5e-21) | EQ |
| `up.0.blocks.*.attn.k.bias:eps_init:width` | n/a | -5/2 | equivalent | high | g RMS 3e-12..9e-12 (f32), 7e-21..3e-20 (f64), slope -0.41 +- 0.24 / +0.38 +- 0.34 | EQ |
| `up.0.blocks.*.attn.k.bias:eps_init:depth` | n/a | -2 | equivalent | high | g RMS slope -0.54 +- 0.15 (f32), -0.43 +- 0.11 (f64); rounding floor | EQ |
| `up.0.blocks.*.attn.k.bias:eps_trained:width` | n/a | -3/2 | equivalent | high | after 10 training steps g RMS slope -0.41 +- 0.24 (f32), +0.38 +- 0.34 (f64); rounding floor | EQ |
| `up.0.blocks.*.attn.k.bias:eps_trained:depth` | n/a | -2 | equivalent | high | g RMS slope -0.54 +- 0.15 (f32), -0.43 +- 0.11 (f64); rounding floor | EQ |
| `up.0.blocks.*.attn.k.bias:wd:width` | n/a | 1/4 | equivalent | high | output change from k.bias + N(0,1): 1.1e-7..1.7e-7 (f32), ~3e-16 (f64), slope +0.03 +- 0.09 / +0.02 +- 0.04; q.bias reference ~1e-2 | EQ |
| `up.0.blocks.*.attn.k.bias:wd:depth` | n/a | 0 | equivalent | high | output change from k.bias + N(0,1): slope +0.06 +- 0.03 (f32), +0.10 +- 0.04 (f64), at rounding floor | EQ |

Measurement audit of agreed cells: CONVENTION 1, HOLDS 20, INCONCLUSIVE 3; planted controls: FALSIFIED, FALSIFIED, FALSIFIED.

Classes: N1 = eps at init where two backward paths cancel at the init state (the gradient is read at the larger path); N2 = SOAP sizes a fused matrix's eps on its smallest row block (Rotated declares no row-block share); N3 = eps_init along depth of a pre-stack parameter the loss reads only through the blocks (class-token read); B2 = eps_trained: the engine's one eps is the first steps' (stated: eps below the trained gradient); EQ = exact symmetry or zero-gradient parameter: same function; CV = convention: eps_init of a fused bias whose row blocks have different gradient scales (a family; the engine takes the smallest block); W = engine right, blind solver wrong.
