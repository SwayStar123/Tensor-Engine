Exponents are per axis (width n, base 32; depth L, base 1): coefficient = base * (n/32)^w * (L/1)^d. "zero": zero-initialised, keeps that init. "n/a": no value given. All 24 disputed cells are to be measured.

## Linked group 1: `down.1.blocks.*.attn.k.bias` (attention blocks in the repeated 4 x 4 down sequence)

Side A: This side declares this parameter's gradient exactly zero, so that its lr, eps and wd have no effect; the values listed for it are the ones this side gives q.bias.

Side B: This side gives no value for this parameter's lr, eps or wd (not applicable): it declares the parameter untrained (zero gradient).

### Disputed (to be measured)

| id | coefficient | axis | A | B |
|---|---|---|---|---|
| down.1.blocks.*.attn.k.bias:lr:width | lr | width | -1/4 | n/a |
| down.1.blocks.*.attn.k.bias:lr:depth | lr | depth | 0 | n/a |
| down.1.blocks.*.attn.k.bias:eps_init:width | eps_init | width | -5/2 | n/a |
| down.1.blocks.*.attn.k.bias:eps_init:depth | eps_init | depth | -2 | n/a |
| down.1.blocks.*.attn.k.bias:eps_trained:width | eps_trained | width | -3/2 | n/a |
| down.1.blocks.*.attn.k.bias:eps_trained:depth | eps_trained | depth | -2 | n/a |
| down.1.blocks.*.attn.k.bias:wd:width | wd | width | 1/4 | n/a |
| down.1.blocks.*.attn.k.bias:wd:depth | wd | depth | 0 | n/a |

### Context: cells both sides agree on (same value on A and B)

| parameter | coefficient | axis | value |
|---|---|---|---|
| down.1.blocks.*.attn.k.bias | init_std | width | zero |
| down.1.blocks.*.attn.k.bias | init_std | depth | zero |
| down.1.blocks.*.attn.q.bias | init_std | width | zero |
| down.1.blocks.*.attn.q.bias | init_std | depth | zero |
| down.1.blocks.*.attn.q.bias | lr | width | -1/4 |
| down.1.blocks.*.attn.q.bias | lr | depth | 0 |
| down.1.blocks.*.attn.q.bias | eps_init | width | -5/2 |
| down.1.blocks.*.attn.q.bias | eps_init | depth | -2 |
| down.1.blocks.*.attn.q.bias | eps_trained | depth | -2 |
| down.1.blocks.*.attn.q.bias | wd | width | 1/4 |
| down.1.blocks.*.attn.q.bias | wd | depth | 0 |
| down.1.blocks.*.attn.k.weight | init_std | width | -3/4 |
| down.1.blocks.*.attn.k.weight | init_std | depth | 0 |
| down.1.blocks.*.attn.k.weight | lr | width | -5/4 |
| down.1.blocks.*.attn.k.weight | lr | depth | 0 |
| down.1.blocks.*.attn.k.weight | eps_init | width | -5/2 |
| down.1.blocks.*.attn.k.weight | eps_init | depth | -2 |
| down.1.blocks.*.attn.k.weight | eps_trained | depth | -2 |
| down.1.blocks.*.attn.k.weight | wd | width | 5/4 |
| down.1.blocks.*.attn.k.weight | wd | depth | 0 |
| down.1.blocks.*.attn.q.weight | init_std | width | -3/4 |
| down.1.blocks.*.attn.q.weight | init_std | depth | 0 |
| down.1.blocks.*.attn.q.weight | lr | width | -5/4 |
| down.1.blocks.*.attn.q.weight | lr | depth | 0 |
| down.1.blocks.*.attn.q.weight | eps_init | width | -5/2 |
| down.1.blocks.*.attn.q.weight | eps_init | depth | -2 |
| down.1.blocks.*.attn.q.weight | eps_trained | depth | -2 |
| down.1.blocks.*.attn.q.weight | wd | width | 5/4 |
| down.1.blocks.*.attn.q.weight | wd | depth | 0 |

## Linked group 2: `mid_attn.k.bias` (middle attention block)

Side A: This side declares this parameter's gradient exactly zero, so that its lr, eps and wd have no effect; the values listed for it are the ones this side gives q.bias.

Side B: This side gives no value for this parameter's lr, eps or wd (not applicable): it declares the parameter untrained (zero gradient).

### Disputed (to be measured)

| id | coefficient | axis | A | B |
|---|---|---|---|---|
| mid_attn.k.bias:lr:width | lr | width | -1/4 | n/a |
| mid_attn.k.bias:lr:depth | lr | depth | 0 | n/a |
| mid_attn.k.bias:eps_init:width | eps_init | width | -5/2 | n/a |
| mid_attn.k.bias:eps_init:depth | eps_init | depth | 0 | n/a |
| mid_attn.k.bias:eps_trained:width | eps_trained | width | -3/2 | n/a |
| mid_attn.k.bias:eps_trained:depth | eps_trained | depth | 0 | n/a |
| mid_attn.k.bias:wd:width | wd | width | 1/4 | n/a |
| mid_attn.k.bias:wd:depth | wd | depth | 0 | n/a |

### Context: cells both sides agree on (same value on A and B)

| parameter | coefficient | axis | value |
|---|---|---|---|
| mid_attn.k.bias | init_std | width | zero |
| mid_attn.k.bias | init_std | depth | zero |
| mid_attn.q.bias | init_std | width | zero |
| mid_attn.q.bias | init_std | depth | zero |
| mid_attn.q.bias | lr | width | -1/4 |
| mid_attn.q.bias | lr | depth | 0 |
| mid_attn.q.bias | eps_init | width | -5/2 |
| mid_attn.q.bias | eps_init | depth | 0 |
| mid_attn.q.bias | eps_trained | depth | 0 |
| mid_attn.q.bias | wd | width | 1/4 |
| mid_attn.q.bias | wd | depth | 0 |
| mid_attn.k.weight | init_std | width | -3/4 |
| mid_attn.k.weight | init_std | depth | 0 |
| mid_attn.k.weight | lr | width | -5/4 |
| mid_attn.k.weight | lr | depth | 0 |
| mid_attn.k.weight | eps_init | width | -5/2 |
| mid_attn.k.weight | eps_init | depth | 0 |
| mid_attn.k.weight | eps_trained | depth | 0 |
| mid_attn.k.weight | wd | width | 5/4 |
| mid_attn.k.weight | wd | depth | 0 |
| mid_attn.q.weight | init_std | width | -3/4 |
| mid_attn.q.weight | init_std | depth | 0 |
| mid_attn.q.weight | lr | width | -5/4 |
| mid_attn.q.weight | lr | depth | 0 |
| mid_attn.q.weight | eps_init | width | -5/2 |
| mid_attn.q.weight | eps_init | depth | 0 |
| mid_attn.q.weight | eps_trained | depth | 0 |
| mid_attn.q.weight | wd | width | 5/4 |
| mid_attn.q.weight | wd | depth | 0 |

## Linked group 3: `up.0.blocks.*.attn.k.bias` (attention blocks in the repeated 4 x 4 up sequence)

Side A: This side declares this parameter's gradient exactly zero, so that its lr, eps and wd have no effect; the values listed for it are the ones this side gives q.bias.

Side B: This side gives no value for this parameter's lr, eps or wd (not applicable): it declares the parameter untrained (zero gradient).

### Disputed (to be measured)

| id | coefficient | axis | A | B |
|---|---|---|---|---|
| up.0.blocks.*.attn.k.bias:lr:width | lr | width | -1/4 | n/a |
| up.0.blocks.*.attn.k.bias:lr:depth | lr | depth | 0 | n/a |
| up.0.blocks.*.attn.k.bias:eps_init:width | eps_init | width | -5/2 | n/a |
| up.0.blocks.*.attn.k.bias:eps_init:depth | eps_init | depth | -2 | n/a |
| up.0.blocks.*.attn.k.bias:eps_trained:width | eps_trained | width | -3/2 | n/a |
| up.0.blocks.*.attn.k.bias:eps_trained:depth | eps_trained | depth | -2 | n/a |
| up.0.blocks.*.attn.k.bias:wd:width | wd | width | 1/4 | n/a |
| up.0.blocks.*.attn.k.bias:wd:depth | wd | depth | 0 | n/a |

### Context: cells both sides agree on (same value on A and B)

| parameter | coefficient | axis | value |
|---|---|---|---|
| up.0.blocks.*.attn.k.bias | init_std | width | zero |
| up.0.blocks.*.attn.k.bias | init_std | depth | zero |
| up.0.blocks.*.attn.q.bias | init_std | width | zero |
| up.0.blocks.*.attn.q.bias | init_std | depth | zero |
| up.0.blocks.*.attn.q.bias | lr | width | -1/4 |
| up.0.blocks.*.attn.q.bias | lr | depth | 0 |
| up.0.blocks.*.attn.q.bias | eps_init | width | -5/2 |
| up.0.blocks.*.attn.q.bias | eps_init | depth | -2 |
| up.0.blocks.*.attn.q.bias | eps_trained | depth | -2 |
| up.0.blocks.*.attn.q.bias | wd | width | 1/4 |
| up.0.blocks.*.attn.q.bias | wd | depth | 0 |
| up.0.blocks.*.attn.k.weight | init_std | width | -3/4 |
| up.0.blocks.*.attn.k.weight | init_std | depth | 0 |
| up.0.blocks.*.attn.k.weight | lr | width | -5/4 |
| up.0.blocks.*.attn.k.weight | lr | depth | 0 |
| up.0.blocks.*.attn.k.weight | eps_init | width | -5/2 |
| up.0.blocks.*.attn.k.weight | eps_init | depth | -2 |
| up.0.blocks.*.attn.k.weight | eps_trained | depth | -2 |
| up.0.blocks.*.attn.k.weight | wd | width | 5/4 |
| up.0.blocks.*.attn.k.weight | wd | depth | 0 |
| up.0.blocks.*.attn.q.weight | init_std | width | -3/4 |
| up.0.blocks.*.attn.q.weight | init_std | depth | 0 |
| up.0.blocks.*.attn.q.weight | lr | width | -5/4 |
| up.0.blocks.*.attn.q.weight | lr | depth | 0 |
| up.0.blocks.*.attn.q.weight | eps_init | width | -5/2 |
| up.0.blocks.*.attn.q.weight | eps_init | depth | -2 |
| up.0.blocks.*.attn.q.weight | eps_trained | depth | -2 |
| up.0.blocks.*.attn.q.weight | wd | width | 5/4 |
| up.0.blocks.*.attn.q.weight | wd | depth | 0 |
