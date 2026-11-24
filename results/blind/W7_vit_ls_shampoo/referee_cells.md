Cell ids have the form `<parameter>:<coefficient>:<axis>`. Axes: width (n, base 32), depth (L, base 1); coefficient = base * (n/32)^w * (L/1)^d. "zero" / "const": zero- / constant-initialised, keeps that init. `eps_init` is eps read at the first optimizer steps from initialisation; `eps_trained` after training has aligned things. For `blocks.*.ls*.gamma` (constant-initialised to LAYERSCALE_INIT) init_std gives the exponents of that constant.

All 17 disputed cells are to be measured.

## Linked group 1: embedding parameters, eps_init along depth

The disputed cells are the depth exponent of eps at the first steps for the parameters that write the token embeddings; they may be one underlying disagreement about how the embeddings' gradient scales with depth at initialisation.

### Disputed cells (to be measured)

- `patch_embed.weight:eps_init:depth`: A = -1, B = 0
- `patch_embed.bias:eps_init:depth`: A = -1/2, B = 0
- `pos_embed:eps_init:depth`: A = -1, B = 0
  - A states that this exponent is open within [-1, 0] (at initialisation the class-token row and the four patch rows scale differently in depth) and picks -1.

### Context: every cell of these parameters (agreed cells show one value, A = B)

| parameter | init_std w, d | lr w, d | eps_init w, d | eps_trained w, d | wd w, d |
|---|---|---|---|---|---|
| patch_embed.weight | 0, 0 | 1/2, 0 | -1, (disputed) | -1, 0 | -1/2, 0 |
| patch_embed.bias | zero, zero | 0, 0 | -1, (disputed) | -1, 0 | 0, 0 |
| pos_embed | 0, 0 | 1/2, 0 | -1, (disputed) | -1, 0 | -1/2, 0 |
| cls_token | 0, 0 | 1/2, 0 | -1, 0 | -1, 0 | -1/2, 0 |

## Linked group 2: fused query / key / value projection and attention output projection, width

The disputed cells are width exponents of `blocks.*.attn.qkv.*` and `blocks.*.attn.proj.weight`; they may be one underlying disagreement (the scale split between q / k / v and the output projection, which reads v through the attention average).

### Disputed cells (to be measured)

- `blocks.*.attn.qkv.weight:init_std:width`: A = -1/2, B = -3/4
- `blocks.*.attn.qkv.weight:lr:width`: A = -1/2, B = -1/4
- `blocks.*.attn.qkv.weight:eps_init:width`: A = 0, B = 1/2
- `blocks.*.attn.qkv.weight:eps_trained:width`: A = 1, B = 1/2
  - A states that this exponent is open within [0, 1] (once trained, the q/k row slices' gradient and the v slice's scale differently in width) and picks 1.
- `blocks.*.attn.qkv.weight:wd:width`: A = 0, B = 1/4
  - A states that this exponent is open between 0 (decay measured on the layer's output coordinates) and 1/2 (decay measured on the attention logits) and picks 0.
- `blocks.*.attn.qkv.bias:lr:width`: A = -1/2, B = -1/4
- `blocks.*.attn.qkv.bias:eps_init:width`: A = -1, B = -5/4
- `blocks.*.attn.qkv.bias:eps_trained:width`: A = -1/2, B = -5/4
  - A states that this exponent is open within [-1, -1/2] (same q/k versus v slice difference) and picks -1/2.
- `blocks.*.attn.qkv.bias:wd:width`: A = 1/2, B = 1/4
  - A reads the decay criterion for a zero-initialised parameter by taking its trained size to be of the order of lr, which gives wd proportional to 1/lr.
- `blocks.*.attn.proj.weight:init_std:width`: A = -1/2, B = -1/4
- `blocks.*.attn.proj.weight:lr:width`: A = 0, B = 1/4
- `blocks.*.attn.proj.weight:eps_init:width`: A = 0, B = -1/2
- `blocks.*.attn.proj.weight:eps_trained:width`: A = 0, B = -1/2
- `blocks.*.attn.proj.weight:wd:width`: A = 0, B = -1/4

Also on side A: A states that the k slice of `blocks.*.attn.qkv.bias` receives exactly zero gradient (a per-query constant cancels in the softmax) and stays at its zero init.

Also on side A (bears on the five `blocks.*.attn.proj.weight` cells): A states an open family for the attention output projection: gamma_1 * (W y + b) is unchanged under gamma_1 -> c gamma_1, (W, b) -> (W, b) / c, so width and depth factors can move between `blocks.*.ls1.gamma` and `blocks.*.attn.proj.weight` / `.bias`; A picks the member in which the LayerScale vector carries all of them.

### Context: every cell of these parameters (agreed cells show one value, A = B)

| parameter | init_std w, d | lr w, d | eps_init w, d | eps_trained w, d | wd w, d |
|---|---|---|---|---|---|
| blocks.*.attn.qkv.weight | (disputed), 0 | (disputed), 0 | (disputed), -2 | (disputed), -2 | (disputed), 0 |
| blocks.*.attn.qkv.bias | zero, zero | (disputed), 0 | (disputed), -1 | (disputed), -1 | (disputed), 0 |
| blocks.*.attn.proj.weight | (disputed), 0 | (disputed), 0 | (disputed), -2 | (disputed), -2 | (disputed), 0 |
| blocks.*.attn.proj.bias | zero, zero | 0, 0 | -1, -1 | -1, -1 | 0, 0 |
| blocks.*.ls1.gamma | 0, -1 | 0, -1 | -1, 0 | -1, 0 | 0, 1 |
| blocks.*.norm1.weight | const, const | 0, 0 | -1, -1 | (not in dispute here), -1 | 0, 0 |
| blocks.*.norm1.bias | zero, zero | 0, 0 | -1, -1 | (not in dispute here), -1 | 0, 0 |

Every other parameter's cells agree. Agreed values used across groups: `blocks.*.mlp.fc1.weight` / `fc2.weight` init -1/2, 0; lr 0, 0; eps -2 in depth, 0 in width (both readings); wd 0, 0. `head.weight` init -1, 0; lr -1/2, 0; eps 1, 0; wd 1/2, 0. LayerNorm gains const, biases zero, lr 0, 0. `blocks.*.ls*.gamma` init 0, -1; lr 0, -1; eps -1, 0; wd 0, 1. The optimizer's betas stay fixed; no knobs.
