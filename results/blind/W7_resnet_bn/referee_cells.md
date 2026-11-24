Exponents are for `coefficient(P) = base(P) * (n/32)^width * (L/1)^depth * (B/4)^batch`. "const" / "zero" mean the
parameter keeps its constant / zero initial value. `1 - momentum` is the exponent of (1 - mu).

## Linked group 1: `conv1.weight` (the stem convolution, n x 3 x 3 x 3)

Disputed cells:

| id | coefficient | axis | A | B |
|---|---|---|---|---|
| conv1.weight:init_std:width | init_std | width | 0 | -1/2 |
| conv1.weight:lr:width | lr | width | 1 | 0 |
| conv1.weight:wd:width | wd | width | -1 | 0 |

B declares a one-parameter family for this parameter's width exponents (init_std a, lr 1+2a, wd -(1+2a), a free)
and picks a = -1/2. A declares no family.

Context (agreed cells of the same parameter, identical on both sides):

| coefficient | width | depth | batch |
|---|---|---|---|
| init_std | (disputed) | 0 | 0 |
| lr | (disputed) | 0 | 2 |
| wd | (disputed) | 0 | -1 |
| 1 - momentum | 0 | 0 | 1 |

## Agreed values for every other parameter (identical on both sides; use them for the rest of the model)

`stages.k.*` are the L identical blocks of stage k; `transitions.k` the two non-repeating transition blocks.

| parameters | init_std (w, d, b) | lr (w, d, b) | wd (w, d, b) | 1 - momentum (w, d, b) |
|---|---|---|---|---|
| `bn1.weight`; `transitions.k.bn1.weight`, `.bn2.weight`, `.shortcut.1.weight` | const | 1, 0, 2 | -1, 0, -1 | 0, 0, 1 |
| `bn1.bias`; `transitions.k.bn1.bias`, `.bn2.bias`, `.shortcut.1.bias` | zero | 1, 0, 2 | -1, 0, -1 | 0, 0, 1 |
| `transitions.k.conv1.weight`, `.conv2.weight`, `.shortcut.0.weight` | -1/2, 0, 0 | 0, 0, 2 | 0, 0, -1 | 0, 0, 1 |
| `stages.k.*.conv1.weight`, `stages.k.*.conv2.weight` | -1/2, 0, 0 | 0, 1, 2 | 0, -1, -1 | 0, 0, 1 |
| `stages.k.*.bn1.weight` | const | 1, 1, 2 | -1, -1, -1 | 0, 0, 1 |
| `stages.k.*.bn1.bias` | zero | 1, 1, 2 | -1, -1, -1 | 0, 0, 1 |
| `stages.k.*.bn2.weight` (constant init value scaled) | 0, -1, 0 | 1, -1, 2 | -1, 1, -1 | 0, 0, 1 |
| `stages.k.*.bn2.bias` | zero | 1, -1, 2 | -1, 1, -1 | 0, 0, 1 |
| `fc.weight` | -1, 0, 0 | -1, 0, 2 | 1, 0, -1 | 0, 0, 1 |
| `fc.bias` | 0, 0, 0 | 0, 0, 2 | 0, 0, -1 | 0, 0, 1 |
