Exponents are for `coefficient(P) = base(P) * (n/32)^width * (L/1)^depth`. "zero" / "const" mean the parameter keeps its zero / constant initial value. `blocks.*` are the L identical blocks.

## Linked group 1: State input / output path: `blocks.*.mixer.B_proj.weight`, `blocks.*.mixer.conv_B.weight`, `blocks.*.mixer.conv_B.bias`, `blocks.*.mixer.C_proj.weight`, `blocks.*.mixer.conv_C.weight`, `blocks.*.mixer.conv_C.bias`

Disputed cells (all to be measured):

| id | coefficient | axis | A | B |
|---|---|---|---|---|
| blocks.*.mixer.B_proj.weight:init_std:width | init_std | width | -1 | -1/2 |
| blocks.*.mixer.B_proj.weight:eps_init:width | eps_init | width | -1 | -1/2 |
| blocks.*.mixer.B_proj.weight:eps_trained:width | eps_trained | width | -1 | 0 |
| blocks.*.mixer.conv_B.weight:eps_init:width | eps_init | width | -3/2 | -1/2 |
| blocks.*.mixer.conv_B.weight:eps_trained:width | eps_trained | width | -3/2 | 0 |
| blocks.*.mixer.conv_B.bias:eps_init:width | eps_init | width | -1 | -1/2 |
| blocks.*.mixer.conv_B.bias:eps_trained:width | eps_trained | width | -1 | 0 |
| blocks.*.mixer.C_proj.weight:init_std:width | init_std | width | -1 | -1/2 |
| blocks.*.mixer.C_proj.weight:eps_init:width | eps_init | width | -1 | -1/2 |
| blocks.*.mixer.C_proj.weight:eps_trained:width | eps_trained | width | -1 | 0 |
| blocks.*.mixer.conv_C.weight:eps_init:width | eps_init | width | -3/2 | -1/2 |
| blocks.*.mixer.conv_C.weight:eps_trained:width | eps_trained | width | -3/2 | 0 |
| blocks.*.mixer.conv_C.bias:eps_init:width | eps_init | width | -1 | -1/2 |
| blocks.*.mixer.conv_C.bias:eps_trained:width | eps_trained | width | -1 | 0 |

B declares the width exponent of `B_proj.weight` / `C_proj.weight` init_std open within [-1, -1/2] and picks -1/2; for the member -1 it states eps_init width -1 for `B_proj.weight` / `C_proj.weight` and -3/2 for `conv_B.weight` / `conv_C.weight` (depth -1). A declares no family.

Context (cells of the same parameters; "(disputed)" marks the cells above, every other entry is identical on both sides; each entry is width, depth):

| parameter | init_std | lr | eps_init | eps_trained | wd |
|---|---|---|---|---|---|
| `blocks.*.mixer.B_proj.weight` | (disputed), 0 | -1, 0 | (disputed), -1 | (disputed), -1 | 1, 0 |
| `blocks.*.mixer.conv_B.weight` | 0, 0 | 0, 0 | (disputed), -1 | (disputed), -1 | 0, 0 |
| `blocks.*.mixer.conv_B.bias` | zero | 0, 0 | (disputed), -1 | (disputed), -1 | 0, 0 |
| `blocks.*.mixer.C_proj.weight` | (disputed), 0 | -1, 0 | (disputed), -1 | (disputed), -1 | 1, 0 |
| `blocks.*.mixer.conv_C.weight` | 0, 0 | 0, 0 | (disputed), -1 | (disputed), -1 | 0, 0 |
| `blocks.*.mixer.conv_C.bias` | zero | 0, 0 | (disputed), -1 | (disputed), -1 | 0, 0 |

## Linked group 2: Per-head step and decay: `blocks.*.mixer.dt_proj.weight`, `blocks.*.mixer.dt_bias`, `blocks.*.mixer.A_log`

Disputed cells (all to be measured):

| id | coefficient | axis | A | B |
|---|---|---|---|---|
| blocks.*.mixer.dt_proj.weight:eps_init:width | eps_init | width | -2 | -1 |
| blocks.*.mixer.dt_proj.weight:eps_trained:width | eps_trained | width | -2 | -1 |
| blocks.*.mixer.dt_bias:eps_init:width | eps_init | width | -2 | -1 |
| blocks.*.mixer.dt_bias:eps_trained:width | eps_trained | width | -2 | -1 |
| blocks.*.mixer.A_log:eps_init:width | eps_init | width | -2 | -1 |
| blocks.*.mixer.A_log:eps_trained:width | eps_trained | width | -2 | -1 |

Context (cells of the same parameters; "(disputed)" marks the cells above, every other entry is identical on both sides; each entry is width, depth):

| parameter | init_std | lr | eps_init | eps_trained | wd |
|---|---|---|---|---|---|
| `blocks.*.mixer.dt_proj.weight` | -1/2, 0 | -1, 0 | (disputed), -1 | (disputed), -1 | 1, 0 |
| `blocks.*.mixer.dt_bias` | 0, 0 | 0, 0 | (disputed), -1 | (disputed), -1 | 0, 0 |
| `blocks.*.mixer.A_log` | const | 0, 0 | (disputed), -1 | (disputed), -1 | 0, 0 |

## Agreed values for every other parameter (identical on both sides; use them for the rest of the model)

Each entry is width, depth.

| parameter | init_std | lr | eps_init | eps_trained | wd |
|---|---|---|---|---|---|
| `encoder.weight` | 0, 0 | 0, 0 | -1, 0 | -1, 0 | 0, 0 |
| `encoder.bias` | zero | 0, 0 | -1, 0 | -1, 0 | 0, 0 |
| `blocks.*.norm.weight` | const | 0, 0 | -1, -1 | -1, -1 | 0, 0 |
| `blocks.*.mixer.z_proj.weight` | -1/2, 0 | -1, 0 | -1, -1 | -1, -1 | 1, 0 |
| `blocks.*.mixer.x_proj.weight` | -1/2, 0 | -1, 0 | -1, -1 | -1, -1 | 1, 0 |
| `blocks.*.mixer.conv_x.weight` | 0, 0 | 0, 0 | -1, -1 | -1, -1 | 0, 0 |
| `blocks.*.mixer.conv_x.bias` | zero | 0, 0 | -1, -1 | -1, -1 | 0, 0 |
| `blocks.*.mixer.D` | const | 0, 0 | -1, -1 | -1, -1 | 0, 0 |
| `blocks.*.mixer.norm.weight` | const | 0, 0 | -1, -1 | -1, -1 | 0, 0 |
| `blocks.*.mixer.out_proj.weight` | -1/2, -1 | -1, -1 | -1, 0 | -1, 0 | 1, 1 |
| `norm_f.weight` | const | 0, 0 | -1, 0 | -1, 0 | 0, 0 |
| `head.weight` | -1, 0 | -1, 0 | 0, 0 | 0, 0 | 1, 0 |
| `head.bias` | zero | 0, 0 | 0, 0 | 0, 0 | 0, 0 |
