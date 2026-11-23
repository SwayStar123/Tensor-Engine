Exponents are of width n and depth L; a cell's value is the exponent along that axis.

## Linked group 1: query / key projection eps along width (q_proj with k_proj)

Disputed cells:

| cell id | A | B |
|---|---|---|
| `blocks.*.attn.q_proj.weight|eps|width` | -5/4 | -3/4 |
| `blocks.*.attn.k_proj.weight|eps|width` | -5/4 | -3/4 |

B declared the family {-3/4 (gradient scale once trained), -5/4 (first step only)}; chose -3/4.

Context (all cells of these parameters; disputed ones marked):

| parameter | coefficient | A width | A depth | B width | B depth |
|---|---|---|---|---|---|
| `blocks.*.attn.q_proj.weight` | init_std | -3/4 | 0 | -3/4 | 0 |
| `blocks.*.attn.q_proj.weight` | lr | -5/4 | 0 | -5/4 | 0 |
| `blocks.*.attn.q_proj.weight` | eps | (disputed) -5/4 | -1 | (disputed) -3/4 | -1 |
| `blocks.*.attn.q_proj.weight` | wd | 5/4 | 0 | 5/4 | 0 |
| `blocks.*.attn.k_proj.weight` | init_std | -3/4 | 0 | -3/4 | 0 |
| `blocks.*.attn.k_proj.weight` | lr | -5/4 | 0 | -5/4 | 0 |
| `blocks.*.attn.k_proj.weight` | eps | (disputed) -5/4 | -1 | (disputed) -3/4 | -1 |
| `blocks.*.attn.k_proj.weight` | wd | 5/4 | 0 | 5/4 | 0 |
