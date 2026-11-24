Cell ids have the form `<parameter>|<coefficient>|<axis>`. Axes: width (n), depth (L).
`eps_init` is eps read at the first optimizer steps from initialisation; `eps_trained` after training has aligned things.
There are no knobs. All 16 disputed cells are to be measured.

## Linked group 1: attention projections, width

Every disputed cell here is a width exponent of the fused query / key / value projection, its bias, or the attention
output projection. The value rows of the fused projection feed the output projection, and the query and key rows set
the attention logits, so these cells may be one underlying disagreement about how the width scaling is split between
the query / key rows, the value rows and the output projection.

### Disputed cells (to be measured)

- `blocks.*.attn.qkv.weight|init_std|width`: A = -1/2, B = -3/4
- `blocks.*.attn.qkv.weight|lr|width`: A = -1/2, B = -1/4
- `blocks.*.attn.qkv.weight|eps_init|width`: A = 0, B = 1/4
- `blocks.*.attn.qkv.weight|eps_trained|width`: A = 1/2, B = 1/4
- `blocks.*.attn.qkv.weight|wd|width`: A = 0, B = 1/4
- `blocks.*.attn.qkv.bias|lr|width`: A = -1/2, B = -1/4
- `blocks.*.attn.qkv.bias|eps_init|width`: A = -1, B = -5/4
- `blocks.*.attn.qkv.bias|eps_trained|width`: A = -1/2, B = -5/4
- `blocks.*.attn.qkv.bias|wd|width`: A = 1/2, B = 1/4
- `blocks.*.attn.proj.weight|init_std|width`: A = -1/2, B = -1/4
- `blocks.*.attn.proj.weight|lr|width`: A = 0, B = 1/4
- `blocks.*.attn.proj.weight|eps_init|width`: A = 0, B = -1/4
- `blocks.*.attn.proj.weight|eps_trained|width`: A = 0, B = -1/4
- `blocks.*.attn.proj.weight|wd|width`: A = 0, B = -1/4

Declarations by A:
- `blocks.*.attn.qkv.weight|wd|width`: A states this exponent is open within [0, 1/2] (decay measured on the q, k, v
  coordinates or on the attention logits) and chooses 0.
- `blocks.*.attn.qkv.weight|eps_trained|width` and `blocks.*.attn.qkv.bias|eps_trained|width`: A states that one eps
  serves parts of different trained scale in the fused projection, with a family running from the value-part value
  (0 for the weight, -1 for the bias) to the query-part value (+1/2 for the weight, -1/2 for the bias), and chooses
  the query-part value.
- `blocks.*.attn.qkv.bias`: A states that the key slice of the bias has exactly zero gradient, so its exponents are
  free, and gives whole-parameter values that follow the query slice.

### Context: agreed cells of the same parameters (A = B)

Width / depth exponents (init_std, lr, eps_init, eps_trained, wd).

| parameter | init_std w, d | lr w, d | eps_init w, d | eps_trained w, d | wd w, d |
|---|---|---|---|---|---|
| blocks.*.attn.qkv.weight | (disputed), 0 | (disputed), 0 | (disputed), -1 | (disputed), -1 | (disputed), 0 |
| blocks.*.attn.qkv.bias | zero, zero | (disputed), 0 | (disputed), -1 | (disputed), -1 | (disputed), 0 |
| blocks.*.attn.proj.weight | (disputed), 0 | (disputed), 0 | (disputed), -1 | (disputed), -1 | (disputed), 0 |

## Linked group 2: patch embedding, eps_init along depth

Both disputed cells are the depth exponent of `eps_init` for the patch-embedding convolution's weight and bias, which
feed the same patch tokens, so they may be one underlying disagreement about that gradient's depth scaling at
initialisation.

### Disputed cells (to be measured)

- `patch_embed.weight|eps_init|depth`: A = -1/2, B = 0
- `patch_embed.bias|eps_init|depth`: A = -1/2, B = 0

### Context: agreed cells of the same parameters and of the other embeddings (A = B)

| parameter | init_std w, d | lr w, d | eps_init w, d | eps_trained w, d | wd w, d |
|---|---|---|---|---|---|
| patch_embed.weight | 0, 0 | 1/2, 0 | -1/2, (disputed) | -1/2, 0 | -1/2, 0 |
| patch_embed.bias | zero, zero | 0, 0 | -1, (disputed) | -1, 0 | 0, 0 |
| cls_token | 0, 0 | 1/2, 0 | -1/2, 0 | -1/2, 0 | -1/2, 0 |
| pos_embed | 0, 0 | 1/2, 0 | -1/2, 0 | -1/2, 0 | -1/2, 0 |

## Other agreed cells (A = B), for reference

| parameter | init_std w, d | lr w, d | eps_init w, d | eps_trained w, d | wd w, d |
|---|---|---|---|---|---|
| blocks.*.norm1.weight, norm2.weight | const, const | 0, 0 | -1, -1 | see note | 0, 0 |
| blocks.*.norm1.bias, norm2.bias | zero, zero | 0, 0 | -1, -1 | see note | 0, 0 |
| blocks.*.attn.proj.bias, mlp.fc1.bias, mlp.fc2.bias | zero, zero | 0, 0 | -1, -1 | -1, -1 | 0, 0 |
| blocks.*.ls1.gamma, ls2.gamma (init = constant value) | 0, -1 | 0, -1 | -1, 0 | -1, 0 | 0, 1 |
| blocks.*.mlp.fc1.weight, mlp.fc2.weight | -1/2, 0 | 0, 0 | 0, -1 | 0, -1 | 0, 0 |
| norm.weight | const, const | 0, 0 | -1, 0 | -1, 0 | 0, 0 |
| norm.bias | zero, zero | 0, 0 | -1, 0 | -1, 0 | 0, 0 |
| head.weight | -1, 0 | -1/2, 0 | 1/2, 0 | 1/2, 0 | 1/2, 0 |
| head.bias | zero, zero | 0, 0 | 0, 0 | 0, 0 | 0, 0 |

Note: the eps_trained cells of the norm1 / norm2 gains and biases are not in dispute here (depth -1 on both sides;
norm2 width -1 on both sides).
