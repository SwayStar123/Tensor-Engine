# W7 verdict: unet

Diffusion U-Net (AdamW), six concessions. q / k eps: engine at the first steps, blind once trained; k.bias has zero gradient (softmax shift), the blind side copied q.bias.

Engine frozen at `36fae2e31` (origin/master (36fae2e)). Cells: 1280 (AGREE 1238, DIFF 18, ONE_SIDED 24).

| cell | engine | blind | referee | conf. | measured | class |
|---|---|---|---|---|---|---|
| `down.1.blocks.*.attn.q.weight / eps_init / width` | -5/4 | -3/4 | engine | medium | -1.27 +- 0.04 (rms steps 2-30) | W |
| `down.1.blocks.*.attn.q.weight / eps_trained / width` | -5/4 | -3/4 | blind | high | -0.74 +- 0.02 (steps 400-600) | B2 |
| `down.1.blocks.*.attn.q.bias / eps_init / width` | -5/4 | -3/4 | engine | medium | -1.21 +- 0.06 (rms steps 2-30) | W |
| `down.1.blocks.*.attn.q.bias / eps_trained / width` | -5/4 | -3/4 | blind | high | -0.72 +- 0.02 (steps 400-600) | B2 |
| `down.1.blocks.*.attn.k.weight / eps_init / width` | -5/4 | -3/4 | engine | medium | -1.27 +- 0.04 (rms steps 2-30) | W |
| `down.1.blocks.*.attn.k.weight / eps_trained / width` | -5/4 | -3/4 | blind | high | -0.75 +- 0.02 (steps 400-600) | B2 |
| `down.1.blocks.*.attn.k.bias / lr / width` | zero-gradient | -1/4 | equivalent | high | no slope: gradient is round-off (1e-12 to 1.5e-9, vs 1e-5 to 1e-4 for q.bias) | EQ |
| `down.1.blocks.*.attn.k.bias / lr / depth` | zero-gradient | 0 | equivalent | high | no slope: gradient is round-off (2e-12 to 2e-11) at depth 1-8 | EQ |
| `down.1.blocks.*.attn.k.bias / eps_init / width` | zero-gradient | -3/4 | equivalent | high | no slope: gradient is round-off from the first step at all widths | EQ |
| `down.1.blocks.*.attn.k.bias / eps_init / depth` | zero-gradient | -1 | equivalent | high | no slope: gradient is round-off at depth 1-8 | EQ |
| `down.1.blocks.*.attn.k.bias / eps_trained / width` | zero-gradient | -3/4 | equivalent | high | no slope: gradient is round-off after 600 steps at all widths | EQ |
| `down.1.blocks.*.attn.k.bias / eps_trained / depth` | zero-gradient | -1 | equivalent | high | no slope: gradient is round-off after training at depth 1-8 | EQ |
| `down.1.blocks.*.attn.k.bias / wd / width` | zero-gradient | 1/4 | equivalent | high | no slope: output change per unit k.bias perturbation is 1e-7 (round-off) vs 1e-3 to 2e-2 for q.bias | EQ |
| `down.1.blocks.*.attn.k.bias / wd / depth` | zero-gradient | 0 | equivalent | high | no slope: output change per unit k.bias perturbation is 1e-7 (round-off) at depth 1-8 | EQ |
| `mid_attn.q.weight / eps_init / width` | -5/4 | -3/4 | engine | medium | -1.26 +- 0.04 (rms steps 2-30) | W |
| `mid_attn.q.weight / eps_trained / width` | -5/4 | -3/4 | blind | high | -0.70 +- 0.03 (steps 400-600) | B2 |
| `mid_attn.q.bias / eps_init / width` | -5/4 | -3/4 | engine | medium | -1.13 +- 0.04 (rms steps 2-30) | W |
| `mid_attn.q.bias / eps_trained / width` | -5/4 | -3/4 | blind | high | -0.68 +- 0.03 (steps 400-600) | B2 |
| `mid_attn.k.weight / eps_init / width` | -5/4 | -3/4 | engine | medium | -1.24 +- 0.04 (rms steps 2-30) | W |
| `mid_attn.k.weight / eps_trained / width` | -5/4 | -3/4 | blind | high | -0.71 +- 0.03 (steps 400-600) | B2 |
| `mid_attn.k.bias / lr / width` | zero-gradient | -1/4 | equivalent | high | no slope: gradient is round-off (1e-12 to 3e-10, vs 4e-6 to 8e-5 for q.bias) | EQ |
| `mid_attn.k.bias / lr / depth` | zero-gradient | 0 | equivalent | high | no slope: gradient is round-off (about 1.3e-11) at depth 1-8 | EQ |
| `mid_attn.k.bias / eps_init / width` | zero-gradient | -3/4 | equivalent | high | no slope: gradient is round-off from the first step at all widths | EQ |
| `mid_attn.k.bias / eps_init / depth` | zero-gradient | 0 | equivalent | high | no slope: gradient is round-off at depth 1-8 | EQ |
| `mid_attn.k.bias / eps_trained / width` | zero-gradient | -3/4 | equivalent | high | no slope: gradient is round-off after 600 steps at all widths | EQ |
| `mid_attn.k.bias / eps_trained / depth` | zero-gradient | 0 | equivalent | high | no slope: gradient is round-off after training at depth 1-8 | EQ |
| `mid_attn.k.bias / wd / width` | zero-gradient | 1/4 | equivalent | high | no slope: output change per unit k.bias perturbation is 1e-7 (round-off) vs 2e-3 to 1e-2 for q.bias | EQ |
| `mid_attn.k.bias / wd / depth` | zero-gradient | 0 | equivalent | high | no slope: output change per unit k.bias perturbation is 1e-7 (round-off) at depth 1-8 | EQ |
| `up.0.blocks.*.attn.q.weight / eps_init / width` | -5/4 | -3/4 | engine | medium | -1.31 +- 0.04 (rms steps 2-30) | W |
| `up.0.blocks.*.attn.q.weight / eps_trained / width` | -5/4 | -3/4 | blind | high | -0.74 +- 0.03 (steps 400-600) | B2 |
| `up.0.blocks.*.attn.q.bias / eps_init / width` | -5/4 | -3/4 | engine | medium | -1.19 +- 0.04 (rms steps 2-30) | W |
| `up.0.blocks.*.attn.q.bias / eps_trained / width` | -5/4 | -3/4 | blind | high | -0.72 +- 0.03 (steps 400-600) | B2 |
| `up.0.blocks.*.attn.k.weight / eps_init / width` | -5/4 | -3/4 | engine | medium | -1.30 +- 0.04 (rms steps 2-30) | W |
| `up.0.blocks.*.attn.k.weight / eps_trained / width` | -5/4 | -3/4 | blind | high | -0.74 +- 0.03 (steps 400-600) | B2 |
| `up.0.blocks.*.attn.k.bias / lr / width` | zero-gradient | -1/4 | equivalent | high | no slope: gradient is round-off (1e-12 to 3e-10, vs 4e-6 to 1e-4 for q.bias) | EQ |
| `up.0.blocks.*.attn.k.bias / lr / depth` | zero-gradient | 0 | equivalent | high | no slope: gradient is round-off (2e-12 to 2e-11) at depth 1-8 | EQ |
| `up.0.blocks.*.attn.k.bias / eps_init / width` | zero-gradient | -3/4 | equivalent | high | no slope: gradient is round-off from the first step at all widths | EQ |
| `up.0.blocks.*.attn.k.bias / eps_init / depth` | zero-gradient | -1 | equivalent | high | no slope: gradient is round-off at depth 1-8 | EQ |
| `up.0.blocks.*.attn.k.bias / eps_trained / width` | zero-gradient | -3/4 | equivalent | high | none | EQ |
| `up.0.blocks.*.attn.k.bias / eps_trained / depth` | zero-gradient | -1 | equivalent | high | none | EQ |
| `up.0.blocks.*.attn.k.bias / wd / width` | zero-gradient | 1/4 | equivalent | high | no slope: output change per unit k.bias perturbation is 1e-7 (round-off) vs 1e-3 to 1e-2 for q.bias | EQ |
| `up.0.blocks.*.attn.k.bias / wd / depth` | zero-gradient | 0 | equivalent | high | no slope: output change per unit k.bias perturbation is 1e-7 (round-off) at depth 1-8 | EQ |

Measurement audit of agreed cells: CONVENTION 3, HOLDS 21; planted controls: FALSIFIED, FALSIFIED, FALSIFIED.

Classes: N1 = eps at init where two backward paths cancel at the init state (the gradient is read at the larger path); N2 = SOAP sizes a fused matrix's eps on its smallest row block (Rotated declares no row-block share); N3 = eps_init along depth of a pre-stack parameter the loss reads only through the blocks (class-token read); B2 = eps_trained: the engine's one eps is the first steps' (stated: eps below the trained gradient); EQ = exact symmetry or zero-gradient parameter: same function; CV = convention: eps_init of a fused bias whose row blocks have different gradient scales (a family; the engine takes the smallest block); W = engine right, blind solver wrong.
