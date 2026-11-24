# W7 verdict: resnet_bn

ResNet with training-mode BatchNorm (SGD + momentum; width, depth, batch). The stem conv before a BatchNorm is an exact scale gauge (trajectories equal to 1e-11); the engine's member keeps BN's fixed eps size-independent but declares no family.

Engine frozen at `36fae2e31` (origin/master (36fae2e)). Cells: 492 (AGREE 489, DIFF 3).

| cell | engine | blind | referee | conf. | measured | class |
|---|---|---|---|---|---|---|
| `conv1.weight:init_std:width` | 0 | -1/2 | equivalent | high | pre-BN std slope A +0.006 +- 0.002, B -0.494 +- 0.002; post-BN stem rms slope 0.000 +- 0.000 for both | EQ |
| `conv1.weight:lr:width` | 1 | 0 | equivalent | high | one-step stem-output change slope: A +0.001 +- 0.016 (init), +0.034 +- 0.021 (trained); B +0.001 +- 0.016, +0.029 +- 0.017; mixed controls at init -0.998 +- 0.016 and +0.948 +- 0.016 | EQ |
| `conv1.weight:wd:width` | -1 | 0 | equivalent | high | trained decay/update ratio slope: A -0.034 +- 0.021, B -0.029 +- 0.017; mixed controls +0.693 +- 0.020 and +0.238 +- 0.021 | EQ |

Measurement audit of agreed cells: CONVENTION 2, HOLDS 22; planted controls: FALSIFIED, FALSIFIED, FALSIFIED.

Classes: N1 = eps at init where two backward paths cancel at the init state (the gradient is read at the larger path); N2 = SOAP sizes a fused matrix's eps on its smallest row block (Rotated declares no row-block share); N3 = eps_init along depth of a pre-stack parameter the loss reads only through the blocks (class-token read); B2 = eps_trained: the engine's one eps is the first steps' (stated: eps below the trained gradient); EQ = exact symmetry or zero-gradient parameter: same function; CV = convention: eps_init of a fused bias whose row blocks have different gradient scales (a family; the engine takes the smallest block); W = engine right, blind solver wrong.
