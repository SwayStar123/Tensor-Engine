Every claimed exponent below is a cell with id `<parameter>|<coefficient>|<axis>` (use exactly that id in your
JSON). Axes: width (n), depth (L); base sizes width 32, depth 1. Coefficients: init_std (`zero` = zero init, `const` =
the constant init of the source, kept; for the LayerScale vectors the exponents of their constant init value), lr,
eps_init (eps read at the first optimizer steps from initialisation), eps_trained (eps once training has aligned
things), wd (AdamW convention, `P <- P * (1 - lr * wd)`). There are no knobs. An entry `not claimed` is not part of
this claim; do not test it.

## patch_embed.weight

| coefficient | width | depth |
|---|---|---|
| init_std | 0 | 0 |
| lr | 1/2 | 0 |
| eps_init | -1/2 | not claimed |
| eps_trained | -1/2 | 0 |
| wd | -1/2 | 0 |

## patch_embed.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | not claimed |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## cls_token

| coefficient | width | depth |
|---|---|---|
| init_std | 0 | 0 |
| lr | 1/2 | 0 |
| eps_init | -1/2 | 0 |
| eps_trained | -1/2 | 0 |
| wd | -1/2 | 0 |

## pos_embed

| coefficient | width | depth |
|---|---|---|
| init_std | 0 | 0 |
| lr | 1/2 | 0 |
| eps_init | -1/2 | 0 |
| eps_trained | -1/2 | 0 |
| wd | -1/2 | 0 |

## blocks.*.norm1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | not claimed | -1 |
| wd | 0 | 0 |

## blocks.*.norm1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | not claimed | -1 |
| wd | 0 | 0 |

## blocks.*.attn.qkv.weight

| coefficient | width | depth |
|---|---|---|
| init_std | not claimed | 0 |
| lr | not claimed | -1/2 |
| eps_init | not claimed | -1 |
| eps_trained | not claimed | -1 |
| wd | not claimed | 0 |

## blocks.*.attn.qkv.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | not claimed | 0 |
| eps_init | not claimed | -1 |
| eps_trained | not claimed | -1 |
| wd | not claimed | 0 |

## blocks.*.attn.proj.weight

| coefficient | width | depth |
|---|---|---|
| init_std | not claimed | 0 |
| lr | not claimed | 0 |
| eps_init | not claimed | -1 |
| eps_trained | not claimed | -1 |
| wd | not claimed | 0 |

## blocks.*.attn.proj.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## blocks.*.ls1.gamma

| coefficient | width | depth |
|---|---|---|
| init_std | 0 | -1 |
| lr | 0 | -1 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 1 |

## blocks.*.norm2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## blocks.*.norm2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## blocks.*.mlp.fc1.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | 0 | 0 |
| eps_init | 0 | -1 |
| eps_trained | 0 | -1 |
| wd | 0 | 0 |

## blocks.*.mlp.fc1.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 1/2 |

## blocks.*.mlp.fc2.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -1/2 | 0 |
| lr | 0 | 0 |
| eps_init | 0 | -1 |
| eps_trained | 0 | -1 |
| wd | 0 | 0 |

## blocks.*.mlp.fc2.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | -1 |
| eps_trained | -1 | -1 |
| wd | 0 | 0 |

## blocks.*.ls2.gamma

| coefficient | width | depth |
|---|---|---|
| init_std | 0 | -1 |
| lr | 0 | -1 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 1 |

## norm.weight

| coefficient | width | depth |
|---|---|---|
| init_std | const | const |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## norm.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | -1 | 0 |
| eps_trained | -1 | 0 |
| wd | 0 | 0 |

## head.weight

| coefficient | width | depth |
|---|---|---|
| init_std | -3/2 | 0 |
| lr | -1/2 | 0 |
| eps_init | 1/2 | 0 |
| eps_trained | 1/2 | 0 |
| wd | 1/2 | 0 |

## head.bias

| coefficient | width | depth |
|---|---|---|
| init_std | zero | zero |
| lr | 0 | 0 |
| eps_init | 0 | 0 |
| eps_trained | 0 | 0 |
| wd | 0 | 0 |
