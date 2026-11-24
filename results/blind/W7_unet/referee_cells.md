Cell ids have the form `<parameter>|<coefficient>|<axis>`. Axes: width (n), depth (L).
`eps_init` is eps read at the first optimizer steps from initialisation; `eps_trained` after training has aligned things.
init_std `zero` = zero init kept, `const` = the constant init of the source kept.
42 cells are disputed: 40 are to be measured; the 2 marked otherwise are to be judged by derivation and consistency with the measured cells.

Declarations that apply to every group below:

- A declares the q / k exponents an open family: q coordinates n^-a, k coordinates n^-b with a + b = 1/2; q.weight init -1/2-a, lr -1-a, eps -1/2-a, wd 1+a; q.bias lr -a, eps -1/2-a, wd a; likewise k with b. A's chosen member is a = b = 1/4.
- A states that k.bias receives exactly zero gradient and that the exponents it lists for k.bias (copied from q.bias) have no effect.
- B declares k.bias untrained (exactly zero gradient) and gives no lr, eps or wd exponent for it.

## Linked group 1: q / k of the attention blocks of the repeated 4 x 4 down sequence (`down.1.blocks.*.attn`)

The eps width exponents of q.weight, q.bias and k.weight and the k.bias rows may be one underlying disagreement about the q / k gradient scale and the q-against-k split.

### Disputed cells

- `down.1.blocks.*.attn.q.weight|eps_init|width` (to be measured): A = -3/4, B = -5/4
- `down.1.blocks.*.attn.q.weight|eps_trained|width` (to be measured): A = -3/4, B = -5/4
- `down.1.blocks.*.attn.q.bias|eps_init|width` (to be measured): A = -3/4, B = -5/4
- `down.1.blocks.*.attn.q.bias|eps_trained|width` (to be measured): A = -3/4, B = -5/4
- `down.1.blocks.*.attn.k.weight|eps_init|width` (to be measured): A = -3/4, B = -5/4
- `down.1.blocks.*.attn.k.weight|eps_trained|width` (to be measured): A = -3/4, B = -5/4
- `down.1.blocks.*.attn.k.bias|lr|width` (to be measured): A = -1/4, B = no exponent (declared zero gradient)
- `down.1.blocks.*.attn.k.bias|lr|depth` (to be measured): A = 0, B = no exponent (declared zero gradient)
- `down.1.blocks.*.attn.k.bias|eps_init|width` (to be measured): A = -3/4, B = no exponent (declared zero gradient)
- `down.1.blocks.*.attn.k.bias|eps_init|depth` (to be measured): A = -1, B = no exponent (declared zero gradient)
- `down.1.blocks.*.attn.k.bias|eps_trained|width` (to be measured): A = -3/4, B = no exponent (declared zero gradient)
- `down.1.blocks.*.attn.k.bias|eps_trained|depth` (to be measured): A = -1, B = no exponent (declared zero gradient)
- `down.1.blocks.*.attn.k.bias|wd|width` (to be measured): A = 1/4, B = no exponent (declared zero gradient)
- `down.1.blocks.*.attn.k.bias|wd|depth` (to be measured): A = 0, B = no exponent (declared zero gradient)

### Context: agreed cells of the same block (A = B; width, depth)

| parameter | init_std | lr | eps_init | eps_trained | wd |
|---|---|---|---|---|---|
| down.1.blocks.*.attn.norm.weight | const, const | 0, 0 | -1, -1 | -1, -1 | 0, 0 |
| down.1.blocks.*.attn.norm.bias | zero, zero | 0, 0 | -1, -1 | -1, -1 | 0, 0 |
| down.1.blocks.*.attn.q.weight | -3/4, 0 | -5/4, 0 | (disputed), -1 | (disputed), -1 | 5/4, 0 |
| down.1.blocks.*.attn.q.bias | zero, zero | -1/4, 0 | (disputed), -1 | (disputed), -1 | 1/4, 0 |
| down.1.blocks.*.attn.k.weight | -3/4, 0 | -5/4, 0 | (disputed), -1 | (disputed), -1 | 5/4, 0 |
| down.1.blocks.*.attn.k.bias | zero, zero | (disputed), (disputed) | (disputed), (disputed) | (disputed), (disputed) | (disputed), (disputed) |
| down.1.blocks.*.attn.v.weight | -1/2, 0 | -1, 0 | -1, -1 | -1, -1 | 1, 0 |
| down.1.blocks.*.attn.v.bias | zero, zero | 0, 0 | -1, -1 | -1, -1 | 0, 0 |
| down.1.blocks.*.attn.proj_out.weight | zero, zero | -1, -1 | -1, 0 | -1, 0 | 1, 1 |
| down.1.blocks.*.attn.proj_out.bias | zero, zero | 0, -1 | -1, 0 | -1, 0 | 0, 1 |

## Linked group 2: q / k of the middle attention block (`mid_attn`)

The eps width exponents of q.weight, q.bias and k.weight and the k.bias rows may be one underlying disagreement about the q / k gradient scale and the q-against-k split.

### Disputed cells

- `mid_attn.q.weight|eps_init|width` (to be measured): A = -3/4, B = -5/4
- `mid_attn.q.weight|eps_trained|width` (to be measured): A = -3/4, B = -5/4
- `mid_attn.q.bias|eps_init|width` (to be measured): A = -3/4, B = -5/4
- `mid_attn.q.bias|eps_trained|width` (to be measured): A = -3/4, B = -5/4
- `mid_attn.k.weight|eps_init|width` (to be measured): A = -3/4, B = -5/4
- `mid_attn.k.weight|eps_trained|width` (to be measured): A = -3/4, B = -5/4
- `mid_attn.k.bias|lr|width` (to be measured): A = -1/4, B = no exponent (declared zero gradient)
- `mid_attn.k.bias|lr|depth` (to be measured): A = 0, B = no exponent (declared zero gradient)
- `mid_attn.k.bias|eps_init|width` (to be measured): A = -3/4, B = no exponent (declared zero gradient)
- `mid_attn.k.bias|eps_init|depth` (to be measured): A = 0, B = no exponent (declared zero gradient)
- `mid_attn.k.bias|eps_trained|width` (to be measured): A = -3/4, B = no exponent (declared zero gradient)
- `mid_attn.k.bias|eps_trained|depth` (to be measured): A = 0, B = no exponent (declared zero gradient)
- `mid_attn.k.bias|wd|width` (to be measured): A = 1/4, B = no exponent (declared zero gradient)
- `mid_attn.k.bias|wd|depth` (to be measured): A = 0, B = no exponent (declared zero gradient)

### Context: agreed cells of the same block (A = B; width, depth)

| parameter | init_std | lr | eps_init | eps_trained | wd |
|---|---|---|---|---|---|
| mid_attn.norm.weight | const, const | 0, 0 | -1, 0 | -1, 0 | 0, 0 |
| mid_attn.norm.bias | zero, zero | 0, 0 | -1, 0 | -1, 0 | 0, 0 |
| mid_attn.q.weight | -3/4, 0 | -5/4, 0 | (disputed), 0 | (disputed), 0 | 5/4, 0 |
| mid_attn.q.bias | zero, zero | -1/4, 0 | (disputed), 0 | (disputed), 0 | 1/4, 0 |
| mid_attn.k.weight | -3/4, 0 | -5/4, 0 | (disputed), 0 | (disputed), 0 | 5/4, 0 |
| mid_attn.k.bias | zero, zero | (disputed), (disputed) | (disputed), (disputed) | (disputed), (disputed) | (disputed), (disputed) |
| mid_attn.v.weight | -1/2, 0 | -1, 0 | -1, 0 | -1, 0 | 1, 0 |
| mid_attn.v.bias | zero, zero | 0, 0 | -1, 0 | -1, 0 | 0, 0 |
| mid_attn.proj_out.weight | zero, zero | -1, 0 | -1, 0 | -1, 0 | 1, 0 |
| mid_attn.proj_out.bias | zero, zero | 0, 0 | -1, 0 | -1, 0 | 0, 0 |

## Linked group 3: q / k of the attention blocks of the repeated 4 x 4 up sequence (`up.0.blocks.*.attn`)

The eps width exponents of q.weight, q.bias and k.weight and the k.bias rows may be one underlying disagreement about the q / k gradient scale and the q-against-k split.

### Disputed cells

- `up.0.blocks.*.attn.q.weight|eps_init|width` (to be measured): A = -3/4, B = -5/4
- `up.0.blocks.*.attn.q.weight|eps_trained|width` (to be measured): A = -3/4, B = -5/4
- `up.0.blocks.*.attn.q.bias|eps_init|width` (to be measured): A = -3/4, B = -5/4
- `up.0.blocks.*.attn.q.bias|eps_trained|width` (to be measured): A = -3/4, B = -5/4
- `up.0.blocks.*.attn.k.weight|eps_init|width` (to be measured): A = -3/4, B = -5/4
- `up.0.blocks.*.attn.k.weight|eps_trained|width` (to be measured): A = -3/4, B = -5/4
- `up.0.blocks.*.attn.k.bias|lr|width` (to be measured): A = -1/4, B = no exponent (declared zero gradient)
- `up.0.blocks.*.attn.k.bias|lr|depth` (to be measured): A = 0, B = no exponent (declared zero gradient)
- `up.0.blocks.*.attn.k.bias|eps_init|width` (to be measured): A = -3/4, B = no exponent (declared zero gradient)
- `up.0.blocks.*.attn.k.bias|eps_init|depth` (to be measured): A = -1, B = no exponent (declared zero gradient)
- `up.0.blocks.*.attn.k.bias|eps_trained|width` (judge by derivation and consistency with the measured cells): A = -3/4, B = no exponent (declared zero gradient)
- `up.0.blocks.*.attn.k.bias|eps_trained|depth` (judge by derivation and consistency with the measured cells): A = -1, B = no exponent (declared zero gradient)
- `up.0.blocks.*.attn.k.bias|wd|width` (to be measured): A = 1/4, B = no exponent (declared zero gradient)
- `up.0.blocks.*.attn.k.bias|wd|depth` (to be measured): A = 0, B = no exponent (declared zero gradient)

### Context: agreed cells of the same block (A = B; width, depth)

| parameter | init_std | lr | eps_init | eps_trained | wd |
|---|---|---|---|---|---|
| up.0.blocks.*.attn.norm.weight | const, const | 0, 0 | -1, -1 | -1, -1 | 0, 0 |
| up.0.blocks.*.attn.norm.bias | zero, zero | 0, 0 | -1, -1 | -1, -1 | 0, 0 |
| up.0.blocks.*.attn.q.weight | -3/4, 0 | -5/4, 0 | (disputed), -1 | (disputed), -1 | 5/4, 0 |
| up.0.blocks.*.attn.q.bias | zero, zero | -1/4, 0 | (disputed), -1 | (disputed), -1 | 1/4, 0 |
| up.0.blocks.*.attn.k.weight | -3/4, 0 | -5/4, 0 | (disputed), -1 | (disputed), -1 | 5/4, 0 |
| up.0.blocks.*.attn.k.bias | zero, zero | (disputed), (disputed) | (disputed), (disputed) | (disputed), (disputed) | (disputed), (disputed) |
| up.0.blocks.*.attn.v.weight | -1/2, 0 | -1, 0 | -1, -1 | -1, -1 | 1, 0 |
| up.0.blocks.*.attn.v.bias | zero, zero | 0, 0 | -1, -1 | -1, -1 | 0, 0 |
| up.0.blocks.*.attn.proj_out.weight | zero, zero | -1, -1 | -1, 0 | -1, 0 | 1, 1 |
| up.0.blocks.*.attn.proj_out.bias | zero, zero | 0, -1 | -1, 0 | -1, 0 | 0, 1 |

## Context for all groups

Both claims agree on every other parameter of the model. In particular: hidden weights (conv1, emb, v, skip, time MLP, sampling convs) init -1/2 width, lr -1 width, eps -1 width, wd 1 width; GroupNorm gains / biases and all other biases lr 0 width; inside the repeated sequences every parameter's eps has depth -1 except the zero-initialised conv2 / proj_out weight and bias (eps depth 0, lr depth -1, wd depth 1); out.weight lr -1, eps 0 in width.
