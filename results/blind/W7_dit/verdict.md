# W7 verdict: dit

DiT, adaLN-Zero (AdamW; head_dim, heads, depth; attention as nn.MultiheadAttention). The blind scheme for the fused in_proj / out_proj is stable but lazy.

Engine frozen at `36fae2e31` (origin/master (36fae2e)). Cells: 330 (AGREE 301, DIFF 14, NA_BOTH 15).

| cell | engine | blind | referee | conf. | measured | class |
|---|---|---|---|---|---|---|
| `blocks.*.attn.mha.in_proj_weight:init_std:head_dim` | -3/4 | -1/2 | engine | high | init alone inconclusive (attention output slope ~0 under both); trained dq/q per step: A scheme -0.009 +- 0.022, B scheme -0.370 +- 0.027 | W |
| `blocks.*.attn.mha.in_proj_weight:lr:head_dim` | -5/4 | -3/2 | engine | high | dlogit per unit lr, A scheme trained: +1.207 +- 0.027 (last three sizes +1.248 +- 0.070); B scheme: +1.671 +- 0.036 | W |
| `blocks.*.attn.mha.in_proj_weight:eps_init:head_dim` | -3/4 | -1 | engine | medium | grad RMS steps 3-6, A scheme: -0.712 +- 0.031 (B scheme: -0.951 +- 0.029) | W |
| `blocks.*.attn.mha.in_proj_weight:eps_trained:head_dim` | -3/4 | -1/2 | engine | medium | grad RMS steps 41-60, A scheme: -0.688 +- 0.025 (B scheme: -0.688 +- 0.031, not B's -1/2) | W |
| `blocks.*.attn.mha.in_proj_weight:wd:head_dim` | 5/4 | 1 | engine | high | (dq per unit lr)/q, A scheme trained: about +1.24 (B scheme: about +1.13) | W |
| `blocks.*.attn.mha.in_proj_bias:lr:head_dim` | -1/4 | -1/2 | engine | high | dlogit per unit lr, A scheme trained: +0.151 +- 0.033 (last three +0.214 +- 0.104, pre-asymptotic toward 1/4); (dq/lr)/q about +0.24; B scheme: +0.521 +- 0.034 | W |
| `blocks.*.attn.mha.in_proj_bias:eps_init:head_dim` | -3/4 | -1 | engine | medium | grad RMS steps 3-6, A scheme: -0.712 +- 0.031 (B scheme: -0.959 +- 0.030) | W |
| `blocks.*.attn.mha.in_proj_bias:eps_trained:head_dim` | -3/4 | -1/2 | engine | medium | grad RMS steps 41-60, A scheme: -0.726 +- 0.024 (B scheme: -0.898 +- 0.027, not B's -1/2) | W |
| `blocks.*.attn.mha.in_proj_bias:wd:head_dim` | 1/4 | 1/2 | engine | high | (dq per unit lr)//b/, A scheme trained: about +0.26 (B scheme: about +0.56) | W |
| `blocks.*.attn.mha.out_proj.weight:init_std:head_dim` | -1/4 | -1/2 | engine | high | attention output at init, A scheme: -0.007 +- 0.014 with v at -0.25; B scheme: 0.000 +- 0.014 (init alone inconclusive, decided by the linked in_proj cells) | W |
| `blocks.*.attn.mha.out_proj.weight:lr:head_dim` | -3/4 | -1 | engine | high | dout per unit lr, A scheme: +0.769 +- 0.014 early, +0.829 +- 0.037 trained; B scheme: +0.990 +- 0.014 early, +1.208 +- 0.039 trained | W |
| `blocks.*.attn.mha.out_proj.weight:eps_init:head_dim` | -5/4 | -1 | engine | medium | grad RMS steps 3-6, A scheme: -1.199 +- 0.030 (B scheme: -0.971 +- 0.029) | W |
| `blocks.*.attn.mha.out_proj.weight:eps_trained:head_dim` | -5/4 | -1 | engine | medium | grad RMS steps 41-60, A scheme: -1.143 +- 0.029 (last three sizes -1.224 +- 0.102); B scheme: -0.730 +- 0.036 | W |
| `blocks.*.attn.mha.out_proj.weight:wd:head_dim` | 3/4 | 1 | engine | high | (dout per unit lr)/out, A scheme: about +0.77 (B scheme: about +1.06) | W |

Measurement audit of agreed cells: HOLDS 18; planted controls: FALSIFIED, FALSIFIED, FALSIFIED.

Classes: N1 = eps at init where two backward paths cancel at the init state (the gradient is read at the larger path); N2 = SOAP sizes a fused matrix's eps on its smallest row block (Rotated declares no row-block share); N3 = eps_init along depth of a pre-stack parameter the loss reads only through the blocks (class-token read); B2 = eps_trained: the engine's one eps is the first steps' (stated: eps below the trained gradient); EQ = exact symmetry or zero-gradient parameter: same function; CV = convention: eps_init of a fused bias whose row blocks have different gradient scales (a family; the engine takes the smallest block); W = engine right, blind solver wrong.
