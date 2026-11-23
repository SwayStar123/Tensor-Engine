Exponents are of width n and depth L; a cell's value is the exponent along that axis.

## Linked group 1: QK-norm gain eps along width (q_norm with k_norm)

Disputed cells:

| cell id | A | B |
|---|---|---|
| `blocks.*.attn.q_norm.weight|eps|width` | 0 | -1/2 |
| `blocks.*.attn.k_norm.weight|eps|width` | 0 | -1/2 |

A declares this exponent an open family: -1/2 at initialisation, 0 once trained; chose 0.

Context (cells on which A and B give the same value; listed for both sides):

| parameter | coefficient | A width | A depth | B width | B depth |
|---|---|---|---|---|---|
| `blocks.*.attn.q_norm.weight` | init_std | constant (ones), 0 | constant (ones), 0 | constant (ones), 0 | constant (ones), 0 |
| `blocks.*.attn.q_norm.weight` | lr | 0 | 0 | 0 | 0 |
| `blocks.*.attn.q_norm.weight` | eps | (disputed) 0 | -1 | (disputed) -1/2 | -1 |
| `blocks.*.attn.q_norm.weight` | wd | 0 | 0 | 0 | 0 |
| `blocks.*.attn.k_norm.weight` | init_std | constant (ones), 0 | constant (ones), 0 | constant (ones), 0 | constant (ones), 0 |
| `blocks.*.attn.k_norm.weight` | lr | 0 | 0 | 0 | 0 |
| `blocks.*.attn.k_norm.weight` | eps | (disputed) 0 | -1 | (disputed) -1/2 | -1 |
| `blocks.*.attn.k_norm.weight` | wd | 0 | 0 | 0 | 0 |
| `blocks.*.attn.q.weight` | init_std | -1/2 | 0 | -1/2 | 0 |
| `blocks.*.attn.q.weight` | lr | -1 | 0 | -1 | 0 |
| `blocks.*.attn.q.weight` | eps | -1 | -1 | -1 | -1 |
| `blocks.*.attn.q.weight` | wd | 1 | 0 | 1 | 0 |
| `blocks.*.attn.k.weight` | init_std | -1/2 | 0 | -1/2 | 0 |
| `blocks.*.attn.k.weight` | lr | -1 | 0 | -1 | 0 |
| `blocks.*.attn.k.weight` | eps | -1 | -1 | -1 | -1 |
| `blocks.*.attn.k.weight` | wd | 1 | 0 | 1 | 0 |
