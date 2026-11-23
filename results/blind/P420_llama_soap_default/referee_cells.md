Cell ids have the form `<parameter>|<coefficient>|<axis>`. Exponents are of the scaling factor relative to the base
size (width base 32, depth base 1). `"const"` means the parameter keeps its constant init.

## Linked group 1: query and key projections (`blocks.*.attn.q.weight`, `blocks.*.attn.k.weight`)

Disputed cells:

| cell id | A | B |
|---|---|---|
| `blocks.*.attn.q.weight\|eps\|width` | 1/4 | -1/4 |
| `blocks.*.attn.k.weight\|eps\|width` | 1/4 | -1/4 |

Context: both sides' values for the agreeing cells of the same parameters (identical on both sides):

| parameter | coefficient | width | depth |
|---|---|---|---|
| `blocks.*.attn.q.weight` | init_std | -3/4 | 0 |
| `blocks.*.attn.q.weight` | lr | -1/4 | 0 |
| `blocks.*.attn.q.weight` | eps | (disputed) | -1 |
| `blocks.*.attn.q.weight` | wd | 1/4 | 0 |
| `blocks.*.attn.k.weight` | init_std | -3/4 | 0 |
| `blocks.*.attn.k.weight` | lr | -1/4 | 0 |
| `blocks.*.attn.k.weight` | eps | (disputed) | -1 |
| `blocks.*.attn.k.weight` | wd | 1/4 | 0 |

Declarations: A declared the q / k eps width exponent open over the family [-1/4, 1/4] (the lower end sized at
initialisation, the upper end in the trained, aligned regime) and chose 1/4. A also declared the split of the fixed
score scale between q and k open (q and k output scales n^(-a) and n^(-(1/2-a)), a in [0, 1/2], with eps width
exponents +a and +(1/2-a)) and chose the symmetric a = 1/4. B declared nothing open for these cells.
