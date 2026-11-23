## Linked group 1: `blocks.*.attn.q.weight` and `blocks.*.attn.k.weight` (eps)

Disputed cells:

| id | A | B |
|---|---|---|
| `blocks.*.attn.q.weight\|eps\|width` | -3/2 | -5/2 |
| `blocks.*.attn.k.weight\|eps\|width` | -3/2 | -5/2 |

A declared the family {-3/2 (gradient scale once trained), -5/2 (gradient scale at initialisation)} for these two
cells and chose -3/2.

Context (agreeing cells of the same parameters; both sides give these values):

| parameter | coefficient | width (A) | width (B) | depth (A) | depth (B) |
|---|---|---|---|---|---|
| `blocks.*.attn.q.weight` | init_std | -3/4 | -3/4 | 0 | 0 |
| `blocks.*.attn.q.weight` | lr | -5/4 | -5/4 | 0 | 0 |
| `blocks.*.attn.q.weight` | eps | (disputed) | (disputed) | -2 | -2 |
| `blocks.*.attn.q.weight` | wd | 5/4 | 5/4 | 0 | 0 |
| `blocks.*.attn.k.weight` | init_std | -3/4 | -3/4 | 0 | 0 |
| `blocks.*.attn.k.weight` | lr | -5/4 | -5/4 | 0 | 0 |
| `blocks.*.attn.k.weight` | eps | (disputed) | (disputed) | -2 | -2 |
| `blocks.*.attn.k.weight` | wd | 5/4 | 5/4 | 0 | 0 |
