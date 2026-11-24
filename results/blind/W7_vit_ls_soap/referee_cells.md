Exponents are per axis (width n, base 32; depth L, base 1): coefficient = base * (n/32)^w * (L/1)^d. "zero" / "const":
the parameter is zero- / constant-initialised and keeps that init. All 6 disputed cells are to be measured.

## Linked group 1: `patch_embed` eps at the first steps, along depth

| id | A | B |
|---|---|---|
| patch_embed.weight:eps_init:depth | -1/2 | 0 |
| patch_embed.bias:eps_init:depth | -1/2 | 0 |

Context (both sides agree on these cells of the same parameters):

| parameter | coefficient | width | depth |
|---|---|---|---|
| patch_embed.weight | init_std | 0 | 0 |
| patch_embed.weight | lr | 1/2 | 0 |
| patch_embed.weight | eps_init | -1/2 | (disputed) |
| patch_embed.weight | eps_trained | -1/2 | 0 |
| patch_embed.weight | wd | -1/2 | 0 |
| patch_embed.bias | init_std | zero | zero |
| patch_embed.bias | lr | 0 | 0 |
| patch_embed.bias | eps_init | -1 | (disputed) |
| patch_embed.bias | eps_trained | -1 | 0 |
| patch_embed.bias | wd | 0 | 0 |

## Linked group 2: fused `attn.qkv` eps along width (weight and bias, both readings)

| id | A | B |
|---|---|---|
| blocks.*.attn.qkv.weight:eps_init:width | 1/4 | -1/4 |
| blocks.*.attn.qkv.weight:eps_trained:width | 1/4 | -1/4 |
| blocks.*.attn.qkv.bias:eps_init:width | -3/4 | -5/4 |
| blocks.*.attn.qkv.bias:eps_trained:width | -3/4 | -5/4 |

Declarations:

- A declares `blocks.*.attn.qkv.bias:eps_init:width` open: at the first steps the query rows' gradient is n^-1/2
  below the value rows'; A sizes eps on the value rows (-3/4) and states that sizing on the query rows would give -5/4.
- Both sides state that the key rows of `blocks.*.attn.qkv.bias` have exactly zero gradient (the softmax is invariant
  to them).

Context (both sides agree on these cells of the same parameters, and of the output projection that reads the value
rows):

| parameter | coefficient | width | depth |
|---|---|---|---|
| blocks.*.attn.qkv.weight | init_std | -3/4 | 0 |
| blocks.*.attn.qkv.weight | lr | -1/4 | 0 |
| blocks.*.attn.qkv.weight | eps_init | (disputed) | -1 |
| blocks.*.attn.qkv.weight | eps_trained | (disputed) | -1 |
| blocks.*.attn.qkv.weight | wd | 1/4 | 0 |
| blocks.*.attn.qkv.bias | init_std | zero | zero |
| blocks.*.attn.qkv.bias | lr | -1/4 | 0 |
| blocks.*.attn.qkv.bias | eps_init | (disputed) | -1 |
| blocks.*.attn.qkv.bias | eps_trained | (disputed) | -1 |
| blocks.*.attn.qkv.bias | wd | 1/4 | 0 |
| blocks.*.attn.proj.weight | init_std | -1/4 | 0 |
| blocks.*.attn.proj.weight | lr | 1/4 | 0 |
| blocks.*.attn.proj.weight | eps_init | -1/4 | -1 |
| blocks.*.attn.proj.weight | eps_trained | -1/4 | -1 |
| blocks.*.attn.proj.weight | wd | -1/4 | 0 |
| blocks.*.ls1.gamma | init (constant value) | 0 | -1 |
| blocks.*.ls1.gamma | lr | 0 | -1 |
