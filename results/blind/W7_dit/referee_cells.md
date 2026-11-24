Cell ids have the form `<parameter>:<coefficient>:<axis>`. Axes: head_dim (h, heads fixed at 2), heads (H, head size
fixed at 16), depth (L); width n = H x h under either of the first two. `eps_init` is eps read at the first optimizer
steps from initialisation; `eps_trained` after training has aligned things. All 14 disputed cells are to be measured.

## Linked group 1: attention parameters along head_dim

Every disputed cell is a head_dim exponent of the attention's fused q / k / v projection or of its output projection;
the scores scale is fixed at 1/sqrt(head_dim), so these may be one underlying disagreement about how the attention
parameters share that factor along head_dim.

### Disputed cells (to be measured)

- `blocks.*.attn.mha.in_proj_weight:init_std:head_dim`: A = -3/4, B = -1/2
- `blocks.*.attn.mha.in_proj_weight:lr:head_dim`: A = -5/4, B = -3/2
- `blocks.*.attn.mha.in_proj_weight:eps_init:head_dim`: A = -3/4, B = -1
- `blocks.*.attn.mha.in_proj_weight:eps_trained:head_dim`: A = -3/4, B = -1/2
- `blocks.*.attn.mha.in_proj_weight:wd:head_dim`: A = 5/4, B = 1
- `blocks.*.attn.mha.in_proj_bias:lr:head_dim`: A = -1/4, B = -1/2
- `blocks.*.attn.mha.in_proj_bias:eps_init:head_dim`: A = -3/4, B = -1
- `blocks.*.attn.mha.in_proj_bias:eps_trained:head_dim`: A = -3/4, B = -1/2
- `blocks.*.attn.mha.in_proj_bias:wd:head_dim`: A = 1/4, B = 1/2
- `blocks.*.attn.mha.out_proj.weight:init_std:head_dim`: A = -1/4, B = -1/2
- `blocks.*.attn.mha.out_proj.weight:lr:head_dim`: A = -3/4, B = -1
- `blocks.*.attn.mha.out_proj.weight:eps_init:head_dim`: A = -5/4, B = -1
- `blocks.*.attn.mha.out_proj.weight:eps_trained:head_dim`: A = -5/4, B = -1
- `blocks.*.attn.mha.out_proj.weight:wd:head_dim`: A = 3/4, B = 1

Declaration by B: the key part of `in_proj_bias` has exactly zero gradient, so its lr and eps do not matter for that
part; B's `in_proj_bias` exponents are set by the query and value parts.

### Context: agreed cells of the same parameters and of the adjacent layers (A = B)

Exponents as head_dim, heads, depth. "(disputed)" marks a cell listed above.

| parameter | init_std | lr | eps_init | eps_trained | wd |
|---|---|---|---|---|---|
| blocks.*.attn.mha.in_proj_weight | (disputed), -1/2, 0 | (disputed), -1, 0 | (disputed), -1, -1 | (disputed), -1, -1 | (disputed), 1, 0 |
| blocks.*.attn.mha.in_proj_bias | zero | (disputed), 0, 0 | (disputed), -1, -1 | (disputed), -1, -1 | (disputed), 0, 0 |
| blocks.*.attn.mha.out_proj.weight | (disputed), -1/2, -1 | (disputed), -1, -1 | (disputed), -1, 0 | (disputed), -1, 0 | (disputed), 1, 1 |
| blocks.*.attn.mha.out_proj.bias | zero | 0, 0, -1 | -1, -1, 0 | -1, -1, 0 | 0, 0, 1 |
| blocks.*.mlp.fc1.weight | -1/2, -1/2, 0 | -1, -1, 0 | -1, -1, -1 | -1, -1, -1 | 1, 1, 0 |
| blocks.*.mlp.fc1.bias | zero | 0, 0, 0 | -1, -1, -1 | -1, -1, -1 | 0, 0, 0 |
| blocks.*.mlp.fc2.weight | -1/2, -1/2, -1 | -1, -1, -1 | -1, -1, 0 | -1, -1, 0 | 1, 1, 1 |
| blocks.*.mlp.fc2.bias | zero | 0, 0, -1 | -1, -1, 0 | -1, -1, 0 | 0, 0, 1 |
| blocks.*.adaLN_modulation.1.weight | zero | -1, -1, 0 | -1, -1, -1 | -1, -1, -1 | 1, 1, 0 |
| blocks.*.adaLN_modulation.1.bias | zero | 0, 0, 0 | -1, -1, -1 | -1, -1, -1 | 0, 0, 0 |
| t_embedder.mlp.2.weight | -1/2, -1/2, 0 | -1, -1, 0 | -1, -1, 0 | -1, -1, 0 | 1, 1, 0 |
| x_embedder.weight | 0, 0, 0 | 0, 0, 0 | -1, -1, 0 | -1, -1, 0 | 0, 0, 0 |
| final_layer.linear.weight | zero | -1, -1, 0 | 0, 0, 0 | 0, 0, 0 | 1, 1, 0 |

"zero": zero-initialised (keeps that init). Every other parameter of the model is agreed on every cell.
