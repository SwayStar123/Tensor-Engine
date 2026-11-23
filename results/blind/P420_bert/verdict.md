# P420 verdict: bert

Post-norm BERT, tied MLM head. B1 is the wave's clearest bug: attn.o gets L^-1 on init and lr, ffn.fc2 none; the post-add LayerNorm gains and biases get no L^-1 on lr (measured per-class depth slopes +1.0).

Engine frozen at `10bb50fd5` (origin/cl-train-v43). Cells: 208 (AGREE 167, DIFF 35, ONE_SIDED 6).

| cell | engine | blind | referee | conf. | measured | class |
|---|---|---|---|---|---|---|
| `tok_emb.weight / init_std / width` | 0 | -1 | equivalent | high | logit slope -0.49 +- 0.01 at init in both; A/B trajectories agree to 2e-11 | G1 |
| `tok_emb.weight / lr / width` | 0 | -1 | equivalent | high | dlogit per unit step: A +0.96 +- 0.01, B -0.04 +- 0.01 | G1 |
| `tok_emb.weight / eps / width` | -1 | 0 | equivalent | high | grad slope: A -0.00 +- 0.01, B -1.00 +- 0.01 | G1 |
| `tok_emb.weight / wd / width` | 0 | 1 | equivalent | high | A/B trajectories with wd=0.1 agree to 2e-11 | G1 |
| `pos_emb.weight / init_std / width` | 0 | -1 | equivalent | high | A/B trajectories agree to 2e-11 | G1 |
| `pos_emb.weight / lr / width` | 0 | -1 | equivalent | high | A/B trajectories agree to 2e-11 | G1 |
| `pos_emb.weight / eps / width` | -1 | 0 | equivalent | high | grad slope: A -0.02 +- 0.01, B -1.02 +- 0.01 | G1 |
| `pos_emb.weight / wd / width` | 0 | 1 | equivalent | high | A/B trajectories with wd=0.1 agree to 2e-11 | G1 |
| `type_emb.weight / init_std / width` | 0 | -1 | equivalent | high | A/B trajectories agree to 2e-11 | G1 |
| `type_emb.weight / lr / width` | 0 | -1 | equivalent | high | A/B trajectories agree to 2e-11 | G1 |
| `type_emb.weight / eps / width` | -1 | 0 | equivalent | high | A/B trajectories with non-negligible eps agree to 2e-11 (control with wrong eps differs by 1e-2) | G1 |
| `type_emb.weight / wd / width` | 0 | 1 | equivalent | high | A/B trajectories with wd=0.1 agree to 2e-11 | G1 |
| `head.norm.weight / init_std / width` | -1 | const | equivalent | medium | A/B trajectories agree to 2e-11 | G1 |
| `head.norm.weight / lr / width` | -1 | 0 | equivalent | high | A/B trajectories agree to 2e-11 | G1 |
| `head.norm.weight / eps / width` | 0 | -1 | equivalent | high | grad slope: A -0.98 +- 0.02, B +0.02 +- 0.02 | G1 |
| `head.norm.weight / wd / width` | 1 | 0 | equivalent | high | A/B trajectories with wd=0.1 agree to 2e-11 | G1 |
| `head.norm.bias / lr / width` | -1 | 0 | equivalent | high | A/B trajectories agree to 2e-11 | G1 |
| `head.norm.bias / eps / width` | 0 | -1 | equivalent | high | grad slope: A -0.99 +- 0.03, B +0.01 +- 0.03 | G1 |
| `head.norm.bias / wd / width` | 1 | 0 | equivalent | high | A/B trajectories with wd=0.1 agree to 2e-11 | G1 |
| `blocks.*.attn.q.weight / eps / width` | -5/4 | -3/4 | blind | medium | grad slope -1.24 +- 0.02 at init, -0.84 +- 0.05 after 16 steps (still drifting toward -0.75) | B2 |
| `blocks.*.attn.q.bias / eps / width` | -5/4 | -3/4 | blind | medium | grad slope -1.21 +- 0.04 at init, -0.77 +- 0.09 after 16 steps | B2 |
| `blocks.*.attn.k.weight / eps / width` | -5/4 | -3/4 | blind | medium | grad slope -1.25 +- 0.02 at init, -0.82 +- 0.06 after 16 steps | B2 |
| `blocks.*.attn.k.bias / lr / width` | none (no optimizer step: dead parameter) | -1/4 | equivalent | high | /grad k.bias///grad q.bias/ <= 1.2e-15 | EQ |
| `blocks.*.attn.k.bias / lr / depth` | none (no optimizer step: dead parameter) | 0 | equivalent | high | /grad k.bias///grad q.bias/ <= 1.2e-15 | EQ |
| `blocks.*.attn.k.bias / eps / width` | none (no optimizer step: dead parameter) | -3/4 | equivalent | high | /grad k.bias///grad q.bias/ <= 1.2e-15 | EQ |
| `blocks.*.attn.k.bias / eps / depth` | none (no optimizer step: dead parameter) | -1 | equivalent | high | /grad k.bias///grad q.bias/ <= 1.2e-15 | EQ |
| `blocks.*.attn.k.bias / wd / width` | none (no optimizer step: dead parameter) | 1/4 | equivalent | high | /grad k.bias///grad q.bias/ <= 1.2e-15 | EQ |
| `blocks.*.attn.k.bias / wd / depth` | none (no optimizer step: dead parameter) | 0 | equivalent | high | /grad k.bias///grad q.bias/ <= 1.2e-15 | EQ |
| `blocks.*.attn_norm.weight / lr / depth` | 0 | -1 | blind | high | dlogit at fixed step: +1.02 +- 0.01 (init), +1.00 +- 0.01 (trained) | B1 |
| `blocks.*.attn_norm.bias / lr / depth` | 0 | -1 | blind | high | dlogit at fixed step: +1.01 +- 0.01 (init), +0.93 +- 0.03 (trained) | B1 |
| `blocks.*.attn_norm.bias / wd / depth` | 0 | 1 | blind | medium | post-LN bias magnitude after training: -1.02 +- 0.01 (ffn_norm.bias; follows from lr L^-1) | B1 |
| `blocks.*.ffn.fc1.weight / eps / depth` | 0 | -1 | blind | high | grad slope -0.99 +- 0.01 (init), -1.01 +- 0.01 (trained) under A's fc2 init; -0.00 +- 0.02 under B's | B1 |
| `blocks.*.ffn.fc1.bias / eps / depth` | 0 | -1 | blind | high | grad slope -0.96 +- 0.02 (init), -1.06 +- 0.02 (trained) under A's fc2 init | B1 |
| `blocks.*.ffn.fc2.weight / init_std / depth` | 0 | -1 | blind | high | branch ratio per block: A -1.00 +- 0.00, B +0.00 +- 0.00 (confirms each scheme; criterion 3 decides) | B1 |
| `blocks.*.ffn.fc2.weight / lr / depth` | 0 | -1 | blind | high | dlogit at fixed step: +1.00 +- 0.01 (init), +0.96 +- 0.01 (trained) | B1 |
| `blocks.*.ffn.fc2.weight / wd / depth` | 0 | 1 | blind | high | none (follows from init -1 and lr -1) | B1 |
| `blocks.*.ffn.fc2.bias / lr / depth` | 0 | -1 | blind | high | dlogit at fixed step: +1.01 +- 0.01 (init), +0.93 +- 0.03 (trained) | B1 |
| `blocks.*.ffn.fc2.bias / wd / depth` | 0 | 1 | blind | medium | /fc2.bias/ after training: -1.02 +- 0.01 (follows from lr L^-1) | B1 |
| `blocks.*.ffn_norm.weight / lr / depth` | 0 | -1 | blind | high | dlogit at fixed step: +1.01 +- 0.01 (init), +1.01 +- 0.01 (trained) | B1 |
| `blocks.*.ffn_norm.bias / lr / depth` | 0 | -1 | blind | high | dlogit at fixed step: +1.01 +- 0.01 (init), +0.93 +- 0.03 (trained) | B1 |
| `blocks.*.ffn_norm.bias / wd / depth` | 0 | 1 | blind | medium | /ffn_norm.bias/ after training: -1.02 +- 0.01 (follows from lr L^-1) | B1 |

Classes: B1 = post-norm block: depth factor missing on the second branch and on the post-add norms; B2 = eps sized at the first step's gradient where training raises the gradient's scale; B3 = eps of a score-bias table shared by L blocks misses the sum over the blocks; G1 = exact width gauge (tied table / stream scale against the norm gain before the head); the engine's member rescales a constant-initialised gain; EQ = exact symmetry or zero-gradient parameter: same function; W = engine right, blind solver wrong.
