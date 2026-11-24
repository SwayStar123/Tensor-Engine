# W7 verdict: vit_ls_shampoo

The same ViT under Shampoo. Referee and auditor recomputed the roots every step (the 10-step refresh blew up in their runs).

Engine frozen at `36fae2e31` (origin/master (36fae2e)). Cells: 220 (AGREE 201, DIFF 17, EPS_TRAINED_KNOWN 2).

| cell | engine | blind | referee | conf. | measured | class |
|---|---|---|---|---|---|---|
| `patch_embed.weight:eps_init:depth` | 0 | -1 | blind | medium | -1.017 +- 0.022 (Gram, init); -0.69 +- 0.03 after 1 step, -0.19 +- 0.03 after 20 | N3 |
| `patch_embed.bias:eps_init:depth` | 0 | -1/2 | blind | medium | -0.504 +- 0.010 (rms g, init); -0.36 +- 0.03 after 1 step | N3 |
| `pos_embed:eps_init:depth` | 0 | -1 | blind | medium | top eigenvalue -0.032 +- 0.011; other eigenvalues -1.009 +- 0.020 | N3 |
| `blocks.*.attn.qkv.weight:init_std:width` | -3/4 | -1/2 | engine | medium | under B: q/k/v coords -0.25 +- 0.01, logit spread -0.49 +- 0.01, proj output +0.01 +- 0.02; under A's cells a qkv step's effect on the branch output via v decays as -0.46 +- 0.02 | W |
| `blocks.*.attn.qkv.weight:lr:width` | -1/4 | -1/2 | engine | medium | under B per unit lr: logits +0.27 +- 0.03, v-path branch +0.249 +- 0.012; under A per unit lr: logits +0.41 +- 0.05, v-path +0.04 +- 0.02 | W |
| `blocks.*.attn.qkv.weight:eps_init:width` | 1/2 | 0 | engine | medium | +0.56 +- 0.05 (typical Gram eigenvalue, B's init); q/k-slice part alone -0.43 +- 0.06 | W |
| `blocks.*.attn.qkv.weight:eps_trained:width` | 1/2 | 1 | engine | medium | +0.535 +- 0.08 (depth 1), +0.47 +- 0.15 (depth 3); q/k and v slices both about +0.5 | W |
| `blocks.*.attn.qkv.weight:wd:width` | 1/4 | 0 | engine | medium | +0.266 +- 0.003 (trained, on qkv output coords), +0.253 +- 0.005 at depth 3 | W |
| `blocks.*.attn.qkv.bias:lr:width` | -1/4 | -1/2 | engine | medium | under B per unit lr: logits +0.255 +- 0.043, branch +0.250 +- 0.038; under A's cells the branch effect of a bias step decays as -0.485 +- 0.020 | W |
| `blocks.*.attn.qkv.bias:eps_init:width` | -5/4 | -1 | engine | low | q rows -1.20 +- 0.02 (last three sizes -1.30 +- 0.03); v rows -0.73 +- 0.04; whole tensor rms -0.73 +- 0.04 | CV |
| `blocks.*.attn.qkv.bias:eps_trained:width` | -5/4 | -1/2 | neither | medium | -0.715 +- 0.045 (depth 1; v rows -0.72, q rows -0.66); -0.54 +- 0.20 at depth 3 | B2 |
| `blocks.*.attn.qkv.bias:wd:width` | 1/4 | 1/2 | engine | medium | +0.215 +- 0.008 (last three sizes +0.251 +- 0.015), inconclusive on its own because it follows lr by construction | W |
| `blocks.*.attn.proj.weight:init_std:width` | -1/4 | -1/2 | engine | medium | proj output coords +0.011 +- 0.015 at init and -0.040 +- 0.007 trained with std n^-1/4 reading v coords of n^-1/4 | W |
| `blocks.*.attn.proj.weight:lr:width` | 1/4 | 0 | engine | medium | per unit lr -0.273 +- 0.008; at B's lr -0.023 +- 0.008 | W |
| `blocks.*.attn.proj.weight:eps_init:width` | -1/2 | 0 | engine | medium | -0.46 +- 0.05 (depth 1), -0.48 +- 0.06 (depth 3) | W |
| `blocks.*.attn.proj.weight:eps_trained:width` | -1/2 | 0 | engine | medium | -0.525 +- 0.048 (depth 1), -0.56 +- 0.13 (depth 3) | W |
| `blocks.*.attn.proj.weight:wd:width` | -1/4 | 0 | engine | medium | -0.233 +- 0.002 (last three sizes -0.244 +- 0.005) | W |

Measurement audit of agreed cells: HOLDS 17, INCONCLUSIVE 4; planted controls: FALSIFIED, FALSIFIED, FALSIFIED.

Classes: N1 = eps at init where two backward paths cancel at the init state (the gradient is read at the larger path); N2 = SOAP sizes a fused matrix's eps on its smallest row block (Rotated declares no row-block share); N3 = eps_init along depth of a pre-stack parameter the loss reads only through the blocks (class-token read); B2 = eps_trained: the engine's one eps is the first steps' (stated: eps below the trained gradient); EQ = exact symmetry or zero-gradient parameter: same function; CV = convention: eps_init of a fused bias whose row blocks have different gradient scales (a family; the engine takes the smallest block); W = engine right, blind solver wrong.
