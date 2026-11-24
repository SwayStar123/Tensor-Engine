# W7 verdict: vit_ls

ViT + LayerScale, class-token read (Muon). The blind qkv / proj scheme is lazy; qkv.bias eps_trained is -3/4 (neither side).

Engine frozen at `36fae2e31` (origin/master (36fae2e)). Cells: 220 (AGREE 202, DIFF 16, EPS_TRAINED_KNOWN 2).

| cell | engine | blind | referee | conf. | measured | class |
|---|---|---|---|---|---|---|
| `blocks.*.attn.qkv.weight / init_std / width` | -3/4 | -1/2 | engine | medium | trained attn-branch output vs width: A-scheme -0.313 +- 0.031, B-scheme -0.002 +- 0.028 (init q coord: A -0.002, B -0.252 by construction) | W |
| `blocks.*.attn.qkv.weight / lr / width` | -1/4 | -1/2 | engine | high | B-state per-unit-lr: dlogit(q/k rows) +0.287 +- 0.030, dbranch(v rows) +0.258 +- 0.025; A-state: +0.221 +- 0.018 and -0.044 +- 0.031 | W |
| `blocks.*.attn.qkv.weight / eps_init / width` | 1/4 | 0 | engine | medium | /G_qkv/_F at init: B-state +0.173 +- 0.026 (pre-asymptotic), A-state -0.077 +- 0.026 | W |
| `blocks.*.attn.qkv.weight / eps_trained / width` | 1/4 | 1/2 | engine | medium | B-state trained /G/ +0.320 +- 0.035 (q/k/v parts +0.35/+0.32/+0.32), /M/ at 80 steps +0.222 +- 0.064; A-state /G/ -0.004 +- 0.035 | W |
| `blocks.*.attn.qkv.weight / wd / width` | 1/4 | 0 | engine | high | B-state trained: decay effect on q -0.220 +- 0.008 vs update +0.027 +- 0.028 (wd +0.25); on logits +0.052 +- 0.021 vs +0.287 +- 0.030 (wd +0.24) | W |
| `blocks.*.attn.qkv.bias / lr / width` | -1/4 | -1/2 | engine | high | B-state trained per-unit-lr: dlogit(bias q slice) +0.289 +- 0.015, dbranch(bias v slice) +0.267 +- 0.025 | W |
| `blocks.*.attn.qkv.bias / eps_init / width` | -5/4 | -1 | engine | medium | B-state init bias-grad rms: q slice -1.300 +- 0.049, v slice -0.804 +- 0.045; key slice ~1e-21 | CV |
| `blocks.*.attn.qkv.bias / eps_trained / width` | -5/4 | -1/2 | neither | medium | B-state trained (30 steps) bias-grad rms: q slice -0.649 +- 0.065, v slice -0.720 +- 0.038 (80 steps, noisy: -0.94 +- 0.26, -0.79 +- 0.20) | B2 |
| `blocks.*.attn.qkv.bias / wd / width` | 1/4 | 1/2 | engine | medium | trained bias rms: B-state -0.214 +- 0.017 (q), -0.233 +- 0.026 (v); A-state -0.490 +- 0.016 | W |
| `blocks.*.attn.proj.weight / init_std / width` | -1/4 | -1/2 | engine | medium | init branch output slope +0.001 +- 0.017 under both (inconclusive at init); trained branch: B -0.002 +- 0.028, A -0.313 +- 0.031 | W |
| `blocks.*.attn.proj.weight / lr / width` | 1/4 | 0 | engine | high | B-state per-unit-lr dbranch(proj): init -0.248 +- 0.027, trained -0.253 +- 0.034 | W |
| `blocks.*.attn.proj.weight / eps_init / width` | -1/4 | 0 | engine | high | /G_proj/_F at init: B-state -0.289 +- 0.028, A-state -0.039 +- 0.028 | W |
| `blocks.*.attn.proj.weight / eps_trained / width` | -1/4 | 0 | engine | medium | B-state trained /G/ -0.179 +- 0.035, /M/ -0.190 +- 0.036 (80 steps /M/ -0.283 +- 0.052) | W |
| `blocks.*.attn.proj.weight / wd / width` | -1/4 | 0 | engine | high | B-state trained: decay effect on branch -0.002 +- 0.029 vs update per lr -0.253 +- 0.034 (wd -0.25) | W |
| `patch_embed.weight / eps_init / depth` | 0 | -1/2 | blind | medium | /G/_F vs depth: step 1 -0.482 +- 0.015, step 2 -0.376 +- 0.016, step 4 -0.215 +- 0.020, step 8 -0.159 +- 0.024 | N3 |
| `patch_embed.bias / eps_init / depth` | 0 | -1/2 | blind | medium | rms bias grad vs depth: step 1 -0.497 +- 0.030, step 2 -0.386 +- 0.026, step 4 -0.203 +- 0.032, step 8 -0.159 +- 0.037 | N3 |

Measurement audit of agreed cells: FALSIFIED 2, HOLDS 19, INCONCLUSIVE 3; planted controls: FALSIFIED, FALSIFIED, FALSIFIED.

Classes: N1 = eps at init where two backward paths cancel at the init state (the gradient is read at the larger path); N2 = SOAP sizes a fused matrix's eps on its smallest row block (Rotated declares no row-block share); N3 = eps_init along depth of a pre-stack parameter the loss reads only through the blocks (class-token read); B2 = eps_trained: the engine's one eps is the first steps' (stated: eps below the trained gradient); EQ = exact symmetry or zero-gradient parameter: same function; CV = convention: eps_init of a fused bias whose row blocks have different gradient scales (a family; the engine takes the smallest block); W = engine right, blind solver wrong.
