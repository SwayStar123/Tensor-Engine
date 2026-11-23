Exponents are of width n and depth L; a cell's value is the exponent along that axis.

## Linked group 1: eps along width on the scan-parameter path (dt_in, dt_proj weight and bias, B_proj, C_proj)

Disputed cells:

| cell id | A | B |
|---|---|---|
| `blocks.*.mixer.dt_in.weight|eps|width` | -2 | -1 |
| `blocks.*.mixer.dt_proj.weight|eps|width` | -2 | -1 |
| `blocks.*.mixer.dt_proj.bias|eps|width` | -2 | -1 |
| `blocks.*.mixer.B_proj.weight|eps|width` | -1 | 0 |
| `blocks.*.mixer.C_proj.weight|eps|width` | -1 | 0 |

B declared the eps width exponents of these five parameters an open family: its chosen value minus c, c in [0, 1] (B_proj, C_proj: 0 down to -1; dt_in, dt_proj.weight, dt_proj.bias: -1 down to -2); it chose c = 0.
B also declared open (agreeing cells, chosen members shown): the B_proj / C_proj init width exponent (any <= -1, chose -1), and a rescaling trade-off between dt_in and dt_proj.weight (width exponents of init, lr, wd shifted by +a / -a and eps by -a / +a; chose a = 0).

Context (all cells of these parameters; disputed ones marked):

| parameter | coefficient | A width | A depth | B width | B depth |
|---|---|---|---|---|---|
| `blocks.*.mixer.dt_in.weight` | init_std | -1/2 | 0 | -1/2 | 0 |
| `blocks.*.mixer.dt_in.weight` | lr | -1 | 0 | -1 | 0 |
| `blocks.*.mixer.dt_in.weight` | eps | (disputed) -2 | -1 | (disputed) -1 | -1 |
| `blocks.*.mixer.dt_in.weight` | wd | 1 | 0 | 1 | 0 |
| `blocks.*.mixer.dt_proj.weight` | init_std | -1/2 | 0 | -1/2 | 0 |
| `blocks.*.mixer.dt_proj.weight` | lr | -1 | 0 | -1 | 0 |
| `blocks.*.mixer.dt_proj.weight` | eps | (disputed) -2 | -1 | (disputed) -1 | -1 |
| `blocks.*.mixer.dt_proj.weight` | wd | 1 | 0 | 1 | 0 |
| `blocks.*.mixer.dt_proj.bias` | init_std | const init | const init | const init | const init |
| `blocks.*.mixer.dt_proj.bias` | lr | 0 | 0 | 0 | 0 |
| `blocks.*.mixer.dt_proj.bias` | eps | (disputed) -2 | -1 | (disputed) -1 | -1 |
| `blocks.*.mixer.dt_proj.bias` | wd | 0 | 0 | 0 | 0 |
| `blocks.*.mixer.B_proj.weight` | init_std | -1 | 0 | -1 | 0 |
| `blocks.*.mixer.B_proj.weight` | lr | -1 | 0 | -1 | 0 |
| `blocks.*.mixer.B_proj.weight` | eps | (disputed) -1 | -1 | (disputed) 0 | -1 |
| `blocks.*.mixer.B_proj.weight` | wd | 1 | 0 | 1 | 0 |
| `blocks.*.mixer.C_proj.weight` | init_std | -1 | 0 | -1 | 0 |
| `blocks.*.mixer.C_proj.weight` | lr | -1 | 0 | -1 | 0 |
| `blocks.*.mixer.C_proj.weight` | eps | (disputed) -1 | -1 | (disputed) 0 | -1 |
| `blocks.*.mixer.C_proj.weight` | wd | 1 | 0 | 1 | 0 |
