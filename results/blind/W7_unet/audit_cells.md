Every claimed exponent below is a cell with id `<parameter>|<coefficient>|<axis>` (use exactly that id in your
JSON). Axes: width (n), depth (L); base sizes width 32, depth 1. Coefficients: init_std (`zero` = zero init, `const` =
the constant init of the source, kept), lr, eps_init (eps read at the first optimizer steps from initialisation),
eps_trained (eps once training has aligned things), wd (AdamW convention). There are no knobs. Parameter names
with `*` stand for every block of a repeated sequence. An entry `not claimed` is not part of this claim; do not test it.

## time_in.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 0 |

## time_in.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## time_out.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 0 |

## time_out.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## conv_in.weight

| coefficient | width | depth |
|---|---|---|
| init_std | 0 | 0 |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## conv_in.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## down.0.blocks.*.norm1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## down.0.blocks.*.norm1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## down.0.blocks.*.conv1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 1 | 0 |

## down.0.blocks.*.conv1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1/2 | -1 |
| wd | 0 | 0 |

## down.0.blocks.*.emb.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 1 | 0 |

## down.0.blocks.*.emb.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## down.0.blocks.*.norm2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## down.0.blocks.*.norm2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## down.0.blocks.*.conv2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | -1 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 1 |

## down.0.blocks.*.conv2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | -1 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 1 |

## down.0.downsample.conv.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 0 |

## down.0.downsample.conv.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## down.1.blocks.*.res.norm1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## down.1.blocks.*.res.norm1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## down.1.blocks.*.res.conv1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 1 | 0 |

## down.1.blocks.*.res.conv1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## down.1.blocks.*.res.emb.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 1 | 0 |

## down.1.blocks.*.res.emb.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## down.1.blocks.*.res.norm2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## down.1.blocks.*.res.norm2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## down.1.blocks.*.res.conv2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | -1/2 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 1 |

## down.1.blocks.*.res.conv2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | -1 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 1 |

## down.1.blocks.*.attn.norm.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## down.1.blocks.*.attn.norm.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## down.1.blocks.*.attn.q.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -3/4 | 0 |
| lr | -5/4 | 0 |
| eps_init | not claimed | -1 |
| eps_trained | not claimed | -1 |
| wd | 5/4 | 0 |

## down.1.blocks.*.attn.q.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1/4 | 0 |
| eps_init | not claimed | -1 |
| eps_trained | not claimed | -1 |
| wd | 1/4 | 0 |

## down.1.blocks.*.attn.k.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -3/4 | 0 |
| lr | -5/4 | 0 |
| eps_init | not claimed | -1 |
| eps_trained | not claimed | -1 |
| wd | 5/4 | 0 |

## down.1.blocks.*.attn.k.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | not claimed | not claimed |
| eps_init | not claimed | not claimed |
| eps_trained | not claimed | not claimed |
| wd | not claimed | not claimed |

## down.1.blocks.*.attn.v.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 1 | 0 |

## down.1.blocks.*.attn.v.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## down.1.blocks.*.attn.proj_out.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | -1 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 1 |

## down.1.blocks.*.attn.proj_out.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | -1 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 1 |

## mid_res1.norm1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## mid_res1.norm1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## mid_res1.conv1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 0 |

## mid_res1.conv1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## mid_res1.emb.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 0 |

## mid_res1.emb.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## mid_res1.norm2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## mid_res1.norm2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## mid_res1.conv2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 0 |

## mid_res1.conv2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## mid_attn.norm.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## mid_attn.norm.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## mid_attn.q.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -3/4 | 0 |
| lr | -5/4 | 0 |
| eps_init | not claimed | 0 |
| eps_trained | not claimed | 0 |
| wd | 5/4 | 0 |

## mid_attn.q.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1/4 | 0 |
| eps_init | not claimed | 0 |
| eps_trained | not claimed | 0 |
| wd | 1/4 | 0 |

## mid_attn.k.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -3/4 | 0 |
| lr | -5/4 | 0 |
| eps_init | not claimed | 0 |
| eps_trained | not claimed | 0 |
| wd | 5/4 | 0 |

## mid_attn.k.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | not claimed | not claimed |
| eps_init | not claimed | not claimed |
| eps_trained | not claimed | not claimed |
| wd | not claimed | not claimed |

## mid_attn.v.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 0 |

## mid_attn.v.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## mid_attn.proj_out.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 0 |

## mid_attn.proj_out.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## mid_res2.norm1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## mid_res2.norm1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## mid_res2.conv1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 0 |

## mid_res2.conv1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## mid_res2.emb.weight

| coefficient | width | depth |
|---|---|---|
| init_std | 0 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 0 |

## mid_res2.emb.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## mid_res2.norm2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## mid_res2.norm2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## mid_res2.conv2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 0 |

## mid_res2.conv2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## up.0.merge.norm1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## up.0.merge.norm1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## up.0.merge.conv1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 0 |

## up.0.merge.conv1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## up.0.merge.emb.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 0 |

## up.0.merge.emb.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## up.0.merge.norm2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## up.0.merge.norm2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## up.0.merge.conv2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 0 |

## up.0.merge.conv2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## up.0.merge.skip.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 0 |

## up.0.merge.skip.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## up.0.blocks.*.res.norm1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## up.0.blocks.*.res.norm1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## up.0.blocks.*.res.conv1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 1 | 0 |

## up.0.blocks.*.res.conv1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## up.0.blocks.*.res.emb.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 1 | 0 |

## up.0.blocks.*.res.emb.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## up.0.blocks.*.res.norm2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## up.0.blocks.*.res.norm2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## up.0.blocks.*.res.conv2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | -1 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 1 |

## up.0.blocks.*.res.conv2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | -1 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 1 |

## up.0.blocks.*.attn.norm.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## up.0.blocks.*.attn.norm.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## up.0.blocks.*.attn.q.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -3/4 | 0 |
| lr | -5/4 | 0 |
| eps_init | not claimed | -1 |
| eps_trained | not claimed | -1 |
| wd | 5/4 | 0 |

## up.0.blocks.*.attn.q.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1/4 | 0 |
| eps_init | not claimed | -1 |
| eps_trained | not claimed | -1 |
| wd | 1/4 | 0 |

## up.0.blocks.*.attn.k.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -3/4 | 0 |
| lr | -5/4 | 0 |
| eps_init | not claimed | -1 |
| eps_trained | not claimed | -1 |
| wd | 5/4 | 0 |

## up.0.blocks.*.attn.k.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | not claimed | not claimed |
| eps_init | not claimed | not claimed |
| eps_trained | not claimed | not claimed |
| wd | not claimed | not claimed |

## up.0.blocks.*.attn.v.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 1 | 0 |

## up.0.blocks.*.attn.v.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## up.0.blocks.*.attn.proj_out.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | -1 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 1 |

## up.0.blocks.*.attn.proj_out.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | -1 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 1 |

## up.0.upsample.conv.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 0 |

## up.0.upsample.conv.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## up.1.merge.norm1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## up.1.merge.norm1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## up.1.merge.conv1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 0 |

## up.1.merge.conv1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## up.1.merge.emb.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 0 |

## up.1.merge.emb.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## up.1.merge.norm2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## up.1.merge.norm2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## up.1.merge.conv2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 0 |

## up.1.merge.conv2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## up.1.merge.skip.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 0 |

## up.1.merge.skip.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## up.1.blocks.*.norm1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## up.1.blocks.*.norm1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## up.1.blocks.*.conv1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 1 | 0 |

## up.1.blocks.*.conv1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## up.1.blocks.*.emb.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | -1 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 1 | 0 |

## up.1.blocks.*.emb.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## up.1.blocks.*.norm2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## up.1.blocks.*.norm2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## up.1.blocks.*.conv2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | -1 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 1 | 1 |

## up.1.blocks.*.conv2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | -1 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 1 |

## out_norm.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## out_norm.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## out.weight

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | -1 | 0 |
| eps_init | 0 | 0 |
| eps_trained | 0 | 0 |
| wd | 1 | 0 |

## out.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | 0 | 0 |
| eps_trained | 0 | 0 |
| wd | 0 | 0 |
