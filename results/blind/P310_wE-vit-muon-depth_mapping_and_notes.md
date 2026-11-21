# P310-wE-vit-muon-depth mapping and extraction notes

Private companion to the blind cells file.

## Mapping

| Label | Source | Input file |
| --- | --- | --- |
| R1 | sol | `results/pro_answers/P310-wE-vit-muon-depth-sol.txt` |
| R2 | astra | `results/pro_answers/P310-wE-vit-muon-depth-astra.txt` |
| R3 | engine | `results/pro_answers/P310-wE-vit-muon-depth-engine.txt` |

## Conversions applied

- **R1 (sol).** Read position `(a,b,c)` as exponents of `(n/64,L,F/4)`. Use its tabulated μ = `1`. Absorb the `L^-1` residual gain into each `proj` and `fc2` weight and bias, including the output bias at each exit. This multiplies σ and η by `L^-1` and ε and λ by `L` on those four roles. All other parameter settings carry over. Its Adam ε is already outside the square root, its Muon ε is in Frobenius-norm units, and its Muon η multiplies the specified shape-scaled update. Its prose fixes the two AdamW betas and the Nesterov coefficient.
- **R2 (astra).** Read its tuples in the same axis order. The bare `0` in a scaling cell means the zero exponent triple. Its opening paragraph supplies μ = `1` for all rows and specifies a gain of `L^-1` on both branch exits, including biases. Apply the same four-role affine map as for R1. The original Adam and Muon ε units and Muon learning-rate convention already match the question. Its prose fixes the two AdamW betas and the Nesterov coefficient.
- **R3 (engine).** Rename the table’s `n_layer` to `L` and `mlp_ratio` to `F`, with `n` retained. The axis metadata calls these `n_layer`, `mlp_ratio` and `width`. Read its literal parameter multipliers and lack of an additional branch gain as the canonical forward gauge. Keep the AdamW ε and the Muon NS ε values in their reported units. Keep the reported learning rates and decoupled decay. The optimizer block and the supplied format confirm the Muon shape factor and fixed Nesterov coefficient. The two displayed beta slots are `1` throughout. On the four Muon rows the Adam beta slots are inapplicable, recorded as `N/A` just as for R1 and R2, with fixed Muon momentum reported separately.

R1 and R2 share these exact changes. Each arrow goes from the original forward gauge to the canonical gauge.

| Parameter | σ | η | ε | λ |
| --- | --- | --- | --- | --- |
| `blocks.*.fc2.weight` | `n^-1/2 F^-1` → `n^-1/2 L^-1 F^-1` | `n^-1/2 F^-1` → `n^-1/2 L^-1 F^-1` | `NS: L^-1 F^1/2` → `NS: F^1/2` | `n^1/2 F` → `n^1/2 L F` |
| `blocks.*.proj.weight` | `n^-1/2` → `n^-1/2 L^-1` | `n^-1/2` → `n^-1/2 L^-1` | `NS: L^-1` → `NS: 1` | `n^1/2` → `n^1/2 L` |
| `blocks.*.fc2.bias` | `n^-1/2 F^-1/2` → `n^-1/2 L^-1 F^-1/2` | `1` → `L^-1` | `n^-1 L^-1` → `n^-1` | `1` → `L` |
| `blocks.*.proj.bias` | `n^-1/2` → `n^-1/2 L^-1` | `1` → `L^-1` | `n^-1 L^-1` → `n^-1` | `1` → `L` |

The affine identity and the state and decay mappings are in the cells file. The transformed exit weights and biases supply the same branch-input adjoints as the original gain, so Adam ε for each unmodified tensor carries over. All three sources use the canonical ε conventions and the question’s shape-scaled Muon update.

## Extraction readings and qualifications

- The literal question defines only **Table 1**, mixing Muon and AdamW. The generic comparison instructions also mention an AdamW-only table and a second Muon recipe. I used the question’s numbering and assignment, with 4 Muon roles and 15 AdamW roles. The complete parameter set comes from the model source supplied in the question.
- R1 and R2 explicitly use `blocks.*`. R3 prints only `blocks.0` at its reference depth of one. Its structural-depth premise describes a stack of repeated identical operations, and the answer supplies no index-specific qualifications. I use its block-zero entries as the repeated role rules. The R1 text explicitly rules out a separate block-index scaling rule.
- For R3, init `1` on `blocks.*.ln_1.weight`, `blocks.*.ln_2.weight` and `ln_f.weight` denotes a deterministic order-one gain. The corresponding bias `0` is an exactly zero tensor. The init `1` on `patch_embed.weight`, `patch_embed.bias`, `pos_embed.weight`, `blocks.*.fc1.bias`, `blocks.*.qkv.bias` and `head.bias` specifies exponent zero for a random tensor. In particular I read the latter three as full standard-deviation powers specifying order-one random entries. The `L^-1` entries for `proj.bias` and `fc2.bias` likewise specify the full random std scaling.
- R1 gives `σ=0` plus the initialized value for each LayerNorm tensor. R2 says `ones` or `zeros`. For all sources, the weight values map to `const Θ(1)` and the bias values to `0`. In R2, the scaling shorthand `0` is distinguished from the word `zeros` for deterministic initialization.
- R1 and R2 keep the source bias initializers in their original branch-gain gauge. R1 says bounded bias powers are optional. R2’s stated maximal i.i.d. initialization criterion is for weights and its bias policy is stated separately. Their prose and tables give the same numeric rules on these roles. I found no numeric prose correction or table–prose conflict requiring a different extraction.
- R1 and R2 specify initial ε for the smaller `ln_2` gradients, with a possible increase in gradient scale after alignment. R2 labels the whole ε column first-step matching. R3 has separate assumption entries for a training-scale reading from step 2, gradient support and a stabilizer sized at an earlier gradient scale. I treat these entries, along with R3’s rank and gradient-support premises, as qualifications to the reported table.
- The R3 `stated:` and `unresolved:` sections are assumption metadata. `unresolved` is empty and every row has a tabulated value. In R1 and R2, smaller ε, zero decay and decay intended to vanish are discussed as alternatives to the positive reference settings tabulated. I use the tabulated settings for the cell comparison.

## Not convertible or not comparable

None. The four Muon rows share `N/A` for the two AdamW beta quantities and have separately reported fixed Muon momentum. There are 128 agreeing hyperparameter cells and 5 differing hyperparameter cells, plus 19 agreeing update assignments. The raw branch-gain convention accounts for 14 additional raw differences that agree after conversion.
