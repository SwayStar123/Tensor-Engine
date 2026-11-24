Cell ids have the form `<parameter>|<coefficient>|<axis>`. Axes: width (n), depth (L), batch (B), duration (D).
`eps_init` is eps read at the first optimizer steps from initialisation; `eps_trained` after training has aligned things.
All 12 disputed cells are to be measured.

## Linked group 1: encoder parameters, eps_init along width

Every disputed cell is an `eps_init` width exponent of an encoder parameter; all of them sit upstream of the latent
sample, so they may be one underlying disagreement about the encoder's gradient scale at initialisation.

### Disputed cells (to be measured)

- `encoder.inp.weight|eps_init|width`: A = -3/2, B = -1
- `encoder.inp.bias|eps_init|width`: A = -3/2, B = -1
- `encoder.blocks.*.norm.weight|eps_init|width`: A = -3/2, B = -1
- `encoder.blocks.*.norm.bias|eps_init|width`: A = -3/2, B = -1
- `encoder.blocks.*.fc1.weight|eps_init|width`: A = -3/2, B = -1
- `encoder.blocks.*.fc1.bias|eps_init|width`: A = -3/2, B = -1
- `encoder.blocks.*.fc2.weight|eps_init|width`: A = -3/2, B = -1
- `encoder.blocks.*.fc2.bias|eps_init|width`: A = -3/2, B = -1
- `encoder.norm.weight|eps_init|width`: A = -3/2, B = -1
- `encoder.norm.bias|eps_init|width`: A = -3/2, B = -1
- `encoder.logvar.weight|eps_init|width`: A = -1/2, B = 0
- `encoder.logvar.bias|eps_init|width`: A = -1/2, B = 0

### Context: agreed cells of the same parameters and of the adjacent heads / decoder layers (A = B)

Width / depth exponents (init_std, lr, eps_init, eps_trained, wd). Batch and duration cells of these parameters are
agreed and identical for every parameter: lr B^1/2 D^-1/2, eps B^-1/2 D^0 (both readings), wd B^1/2 D^-1/2,
1-beta1 and 1-beta2 B^1 D^-1, init_std B^0 D^0; one_minus_beta width / depth 0.

| parameter | init_std w, d | lr w, d | eps_init w, d | eps_trained w, d | wd w, d |
|---|---|---|---|---|---|
| encoder.inp.weight | 0, 0 | 0, 0 | (disputed), 0 | -1, 0 | 0, 0 |
| encoder.inp.bias | zero, zero | 0, 0 | (disputed), 0 | -1, 0 | 0, 0 |
| encoder.blocks.*.norm.weight | const, const | 0, 0 | (disputed), -1 | -1, -1 | 0, 0 |
| encoder.blocks.*.norm.bias | zero, zero | 0, 0 | (disputed), -1 | -1, -1 | 0, 0 |
| encoder.blocks.*.fc1.weight | -1/2, 0 | -1, 0 | (disputed), -1 | -1, -1 | 1, 0 |
| encoder.blocks.*.fc1.bias | zero, zero | 0, 0 | (disputed), -1 | -1, -1 | 0, 0 |
| encoder.blocks.*.fc2.weight | -1/2, -1 | -1, -1 | (disputed), 0 | -1, 0 | 1, 1 |
| encoder.blocks.*.fc2.bias | zero, zero | 0, -1 | (disputed), 0 | -1, 0 | 0, 1 |
| encoder.norm.weight | const, const | 0, 0 | (disputed), 0 | -1, 0 | 0, 0 |
| encoder.norm.bias | zero, zero | 0, 0 | (disputed), 0 | -1, 0 | 0, 0 |
| encoder.logvar.weight | -1, 0 | -1, 0 | (disputed), 0 | 0, 0 | 1, 0 |
| encoder.logvar.bias | zero, zero | 0, 0 | (disputed), 0 | 0, 0 | 0, 0 |
| encoder.mu.weight | -1, 0 | -1, 0 | -1/2, 0 | (not in dispute here), 0 | 1, 0 |
| encoder.mu.bias | zero, zero | 0, 0 | -1/2, 0 | (not in dispute here), 0 | 0, 0 |
| decoder.inp.weight | 0, 0 | 0, 0 | -1, 0 | -1, 0 | 0, 0 |
| decoder.inp.bias | zero, zero | 0, 0 | -1, 0 | -1, 0 | 0, 0 |
| decoder.out.weight | -1, 0 | -1, 0 | 0, 0 | 0, 0 | 1, 0 |
| decoder.out.bias | zero, zero | 0, 0 | 0, 0 | 0, 0 | 0, 0 |

Both claims use init_std `zero` for every bias and `const` (ones) for every LayerNorm gain.
