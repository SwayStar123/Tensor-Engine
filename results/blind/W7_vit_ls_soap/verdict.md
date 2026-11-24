# W7 verdict: vit_ls_soap

The same ViT under SOAP. Blind agents found the literal 10-step eigenbasis refresh breaks the diagonal-gradient premise as width grows and measured with a per-step refresh.

Engine frozen at `36fae2e31` (origin/master (36fae2e)). Cells: 220 (AGREE 214, DIFF 6).

| cell | engine | blind | referee | conf. | measured | class |
|---|---|---|---|---|---|---|
| `patch_embed.weight:eps_init:depth` | 0 | -1/2 | blind | high | -0.459 +- 0.023 (n=32), -0.513 +- 0.015 (n=128) | N3 |
| `patch_embed.bias:eps_init:depth` | 0 | -1/2 | blind | high | -0.465 +- 0.043 (n=32), -0.510 +- 0.025 (n=128) | N3 |
| `blocks.*.attn.qkv.weight:eps_init:width` | -1/4 | 1/4 | blind | high | +0.242 +- 0.027 (query-row block alone: -0.279 +- 0.054) | N2 |
| `blocks.*.attn.qkv.weight:eps_trained:width` | -1/4 | 1/4 | blind | high | +0.309 +- 0.023, +0.247 +- 0.019, +0.239 +- 0.034 (three training configs) | N2 |
| `blocks.*.attn.qkv.bias:eps_init:width` | -5/4 | -3/4 | convention | medium | value rows -0.761 +- 0.035; query rows -1.279 +- 0.054; all rows rms -0.761 +- 0.035 | CV |
| `blocks.*.attn.qkv.bias:eps_trained:width` | -5/4 | -3/4 | blind | medium | all rows -0.660 +- 0.034, -0.688 +- 0.030, -0.689 +- 0.062; query rows -0.98 to -1.18 (pre-asymptotic) | B2 |

Measurement audit of agreed cells: CONVENTION 1, HOLDS 18, INCONCLUSIVE 1; planted controls: FALSIFIED, FALSIFIED, FALSIFIED.

Classes: N1 = eps at init where two backward paths cancel at the init state (the gradient is read at the larger path); N2 = SOAP sizes a fused matrix's eps on its smallest row block (Rotated declares no row-block share); N3 = eps_init along depth of a pre-stack parameter the loss reads only through the blocks (class-token read); B2 = eps_trained: the engine's one eps is the first steps' (stated: eps below the trained gradient); EQ = exact symmetry or zero-gradient parameter: same function; CV = convention: eps_init of a fused bias whose row blocks have different gradient scales (a family; the engine takes the smallest block); W = engine right, blind solver wrong.
