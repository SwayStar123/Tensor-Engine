Every claimed exponent below is a cell with id `<parameter>|<coefficient>|<axis>` (use exactly that id in your
JSON). Axes: width (n), depth (L), batch (B), duration (D); base sizes width 32, depth 1, batch 8, D = 8000.
Coefficients: init_std (`zero` = zero init, `const` = the constant init of the source, kept), lr, eps_init (eps
read at the first optimizer steps from initialisation), eps_trained (eps once training has aligned things), wd
(AdamW convention), one_minus_beta1, one_minus_beta2 (exponents of 1 - beta). There are no knobs.
An entry `not claimed` is not part of this claim; do not test it.

## encoder.inp.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | 0 | 0 | 0 | 0 |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | not claimed | 0 | -1/2 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.inp.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | not claimed | 0 | -1/2 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.blocks.*.norm.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | const | const | const | const |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | not claimed | -1 | -1/2 | 0 |
| eps_trained | -1 | -1 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.blocks.*.norm.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | not claimed | -1 | -1/2 | 0 |
| eps_trained | -1 | -1 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.blocks.*.fc1.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | -1/2 | 0 | 0 | 0 |
| lr | -1 | 0 | 1/2 | -1/2 |
| eps_init | not claimed | -1 | -1/2 | 0 |
| eps_trained | -1 | -1 | -1/2 | 0 |
| wd | 1 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.blocks.*.fc1.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | not claimed | -1 | -1/2 | 0 |
| eps_trained | -1 | -1 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.blocks.*.fc2.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | -1/2 | -1 | 0 | 0 |
| lr | -1 | -1 | 1/2 | -1/2 |
| eps_init | not claimed | 0 | -1/2 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 1 | 1 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.blocks.*.fc2.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | -1 | 1/2 | -1/2 |
| eps_init | not claimed | 0 | -1/2 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 0 | 1 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.norm.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | const | const | const | const |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | not claimed | 0 | -1/2 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.norm.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | not claimed | 0 | -1/2 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.mu.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | -1 | 1/2 | 0 | 0 |
| lr | -1 | 0 | 1/2 | -1/2 |
| eps_init | -1/2 | 0 | -1/2 | 0 |
| eps_trained | not claimed | 0 | -1/2 | 0 |
| wd | 1 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.mu.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | -1/2 | 0 | -1/2 | 0 |
| eps_trained | not claimed | 0 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.logvar.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | -1 | 0 | 0 | 0 |
| lr | -1 | 0 | 1/2 | -1/2 |
| eps_init | not claimed | 0 | -1/2 | 0 |
| eps_trained | 0 | 0 | -1/2 | 0 |
| wd | 1 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## encoder.logvar.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | 1/2 | 1/2 | -1/2 |
| eps_init | not claimed | 0 | -1/2 | 0 |
| eps_trained | 0 | 0 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.inp.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | 0 | 0 | 0 | 0 |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | -1 | 0 | -1/2 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.inp.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | -1 | 0 | -1 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.blocks.*.norm.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | const | const | const | const |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | -1 | -1 | -1/2 | 0 |
| eps_trained | -1 | -1 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.blocks.*.norm.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | -1 | -1 | -1/2 | 0 |
| eps_trained | -1 | -1 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.blocks.*.fc1.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | -1/2 | 0 | 0 | 0 |
| lr | -1 | 0 | 1/2 | -1/2 |
| eps_init | -1 | -1 | -1/2 | 0 |
| eps_trained | -1 | -1 | -1/2 | 0 |
| wd | 1 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.blocks.*.fc1.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | -1 | -1 | -1/2 | 0 |
| eps_trained | -1 | -1 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.blocks.*.fc2.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | -1/2 | -1 | 0 | 0 |
| lr | -1 | -1 | 1/2 | -1/2 |
| eps_init | -1 | 0 | -1/2 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 1 | 1 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.blocks.*.fc2.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | -1 | 1/2 | -1/2 |
| eps_init | -1 | 0 | -1/2 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 0 | 1 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.norm.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | const | const | const | const |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | -1 | 0 | -1/2 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.norm.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | -1 | 0 | -1/2 | 0 |
| eps_trained | -1 | 0 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.out.weight

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | -1 | 0 | 0 | 0 |
| lr | -1 | 0 | 1/2 | -1/2 |
| eps_init | 0 | 0 | -1/2 | 0 |
| eps_trained | 0 | 0 | -1/2 | 0 |
| wd | 1 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |

## decoder.out.bias

| coefficient | width | depth | batch | duration |
|---|---|---|---|---|
| init_std | zero | zero | zero | zero |
| lr | 0 | 0 | 1/2 | -1/2 |
| eps_init | 0 | 0 | -1/2 | 0 |
| eps_trained | 0 | 0 | -1/2 | 0 |
| wd | 0 | 0 | 1/2 | -1/2 |
| one_minus_beta1 | 0 | 0 | 1 | -1 |
| one_minus_beta2 | 0 | 0 | 1 | -1 |
