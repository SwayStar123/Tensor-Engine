# P420 verdict: vitmoe

ViT with top-2-of-N MoE MLPs; axes width, depth, experts. Round 2: the engine's experts^-1/2 eps holds (-0.46 .. -0.55 measured; the blind -1 is > 15 se away). The router's init is held at n^-1 and flagged not maximal by the engine itself (engine/issues.txt); both sides give n^-1.

Engine frozen at `10bb50fd5` (origin/cl-train-v43). Cells: 276 (AGREE 260, DIFF 7, ONE_SIDED 9).

| cell | engine | blind | referee | conf. | measured | class |
|---|---|---|---|---|---|---|
| `blocks.*.attn.q.weight / eps / width` | -5/4 | -3/4 | convention | medium | init -1.235 +- 0.036 (A); steps 1-8 -0.97 to -1.12 +- 0.06, relative to v.weight +0.00 to +0.14 +- 0.05 (between A and B, pre-asymptotic) | B2 |
| `blocks.*.attn.q.bias / eps / width` | -5/4 | -3/4 | convention | medium | init -1.235 +- 0.036; steps 1-8 -0.97 to -1.13 +- 0.06 (identical to q.weight) | B2 |
| `blocks.*.attn.k.weight / eps / width` | -5/4 | -3/4 | convention | medium | init -1.240 +- 0.037; steps 1-8 -1.02 to -1.16 +- 0.06, relative to v.weight -0.03 to +0.09 +- 0.05 | B2 |
| `blocks.*.attn.k.bias / lr / width` | n/a (no step: dead parameter) | -1/4 | equivalent | high | max RMS grad 1.8e-8 (float noise) vs 1e-3 to 1e-2 for q.bias | EQ |
| `blocks.*.attn.k.bias / lr / depth` | n/a (no step: dead parameter) | 0 | equivalent | high | none (width run: grad is float noise) | EQ |
| `blocks.*.attn.k.bias / lr / experts` | n/a (no step: dead parameter) | 0 | equivalent | high | none (width run: grad is float noise) | EQ |
| `blocks.*.attn.k.bias / eps / width` | n/a (no step: dead parameter) | -3/4 | equivalent | high | max RMS grad 1.8e-8 (float noise) | EQ |
| `blocks.*.attn.k.bias / eps / depth` | n/a (no step: dead parameter) | -1 | equivalent | high | none (width run: grad is float noise) | EQ |
| `blocks.*.attn.k.bias / eps / experts` | n/a (no step: dead parameter) | 0 | equivalent | high | none (width run: grad is float noise) | EQ |
| `blocks.*.attn.k.bias / wd / width` | n/a (no step: dead parameter) | 1/4 | equivalent | high | none (width run: grad is float noise) | EQ |
| `blocks.*.attn.k.bias / wd / depth` | n/a (no step: dead parameter) | 0 | equivalent | high | none (width run: grad is float noise) | EQ |
| `blocks.*.attn.k.bias / wd / experts` | n/a (no step: dead parameter) | 0 | equivalent | high | none (width run: grad is float noise) | EQ |
| `blocks.*.moe.router.weight / eps / width` | -1/2 | 0 | convention | medium | init -0.412 +- 0.077 (A); steps 1-8 -0.10 to -0.40 +- 0.12-0.16, relative to v.weight +0.78 to +1.02 +- 0.10-0.13 (B predicts +1) | B2 |
| `blocks.*.moe.router.weight / eps / experts` | -1/2 | -1 | engine | medium | -0.463 +- 0.033 (t=1000, N=4..512); -0.45 to -0.48 at t=1..100; large-batch check -0.50 +- 0.04 | W |
| `blocks.*.moe.up / eps / experts` | -1/2 | -1 | engine | medium | -0.543 +- 0.020 (t=1000, N=4..512); -0.50 to -0.53 at t=1..100; large-batch check -0.58 +- 0.03 | W |
| `blocks.*.moe.down / eps / experts` | -1/2 | -1 | engine | medium | -0.553 +- 0.019 (t=1000, N=4..512); -0.49 to -0.53 at t=1..100; large-batch check -0.62 +- 0.03 | W |

Classes: B1 = post-norm block: depth factor missing on the second branch and on the post-add norms; B2 = eps sized at the first step's gradient where training raises the gradient's scale; B3 = eps of a score-bias table shared by L blocks misses the sum over the blocks; G1 = exact width gauge (tied table / stream scale against the norm gain before the head); the engine's member rescales a constant-initialised gain; EQ = exact symmetry or zero-gradient parameter: same function; W = engine right, blind solver wrong.
