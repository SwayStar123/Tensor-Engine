# W7 verdict: vae

MLP VAE (Adam; width, depth, batch, duration). The encoder's first-step gradient is n^-1/2 below its trained one; the engine's eps has the trained value (W7_findings/eps_init_behind_small_heads.md).

Engine frozen at `36fae2e31` (origin/master (36fae2e)). Cells: 728 (AGREE 714, DIFF 12, EPS_TRAINED_KNOWN 2).

| cell | engine | blind | referee | conf. | measured | class |
|---|---|---|---|---|---|---|
| `encoder.inp.weight / eps_init / width` | -1 | -3/2 | blind | high | -1.49 +- 0.01 at init (drifts to -0.98 +- 0.02 by step 30) | N1 |
| `encoder.inp.bias / eps_init / width` | -1 | -3/2 | blind | high | -1.48 +- 0.03 at init (-1.03 +- 0.03 by step 30) | N1 |
| `encoder.blocks.*.norm.weight / eps_init / width` | -1 | -3/2 | blind | high | -1.50 +- 0.02 at init (-1.05 +- 0.02 by step 30) | N1 |
| `encoder.blocks.*.norm.bias / eps_init / width` | -1 | -3/2 | blind | high | -1.49 +- 0.02 at init (-1.07 +- 0.02 by step 30) | N1 |
| `encoder.blocks.*.fc1.weight / eps_init / width` | -1 | -3/2 | blind | high | -1.50 +- 0.01 at init (-1.01 +- 0.02 by step 30) | N1 |
| `encoder.blocks.*.fc1.bias / eps_init / width` | -1 | -3/2 | blind | high | -1.50 +- 0.02 at init (-1.03 +- 0.02 by step 30) | N1 |
| `encoder.blocks.*.fc2.weight / eps_init / width` | -1 | -3/2 | blind | high | -1.49 +- 0.02 at init (-1.03 +- 0.02 by step 30) | N1 |
| `encoder.blocks.*.fc2.bias / eps_init / width` | -1 | -3/2 | blind | high | -1.48 +- 0.03 at init (-1.05 +- 0.03 by step 30) | N1 |
| `encoder.norm.weight / eps_init / width` | -1 | -3/2 | blind | high | -1.58 +- 0.02 at init (slightly steeper than -3/2, pre-asymptotic; -0.99 +- 0.02 by step 30) | N1 |
| `encoder.norm.bias / eps_init / width` | -1 | -3/2 | blind | high | -1.49 +- 0.04 at init (-1.06 +- 0.03 by step 30) | N1 |
| `encoder.logvar.weight / eps_init / width` | 0 | -1/2 | blind | high | -0.48 +- 0.02 at init (-0.04 +- 0.02 by step 30) | N1 |
| `encoder.logvar.bias / eps_init / width` | 0 | -1/2 | blind | high | -0.52 +- 0.04 at init (-0.05 +- 0.04 by step 30) | N1 |

Measurement audit of agreed cells: CONVENTION 1, HOLDS 22; planted controls: FALSIFIED, FALSIFIED, FALSIFIED.

Classes: N1 = eps at init where two backward paths cancel at the init state (the gradient is read at the larger path); N2 = SOAP sizes a fused matrix's eps on its smallest row block (Rotated declares no row-block share); N3 = eps_init along depth of a pre-stack parameter the loss reads only through the blocks (class-token read); B2 = eps_trained: the engine's one eps is the first steps' (stated: eps below the trained gradient); EQ = exact symmetry or zero-gradient parameter: same function; CV = convention: eps_init of a fused bias whose row blocks have different gradient scales (a family; the engine takes the smallest block); W = engine right, blind solver wrong.
