# P310 Llama · Adafactor mapping and extraction notes

This file contains the source mapping for the normaliser.

## Mapping

| Label | Source | Answer file |
| --- | --- | --- |
| R1 | engine | `results/pro_answers/P310-wE-llama-adafactor-default-engine.txt` |
| R2 | sol | `results/pro_answers/P310-wE-llama-adafactor-default-sol.txt` |
| R3 | astra | `results/pro_answers/P310-wE-llama-adafactor-default-astra.txt` |

## Conversions by source

- **R1 (engine)** already expresses the two branch exits in the source gauge. Its two `format_table` sections supply the numeric cells. The printed axis symbols `n` and `L` are the question's width and depth. I rendered parenthesized fractions as bare fractions and put `n` before `L` in products. Its ε values already use Adafactor ε₁ in `G² + ε₁` for both tables. The three RMSNorm `1` initializers were read as deterministic order-one gains and rendered `const Θ(1)`. The embedding init `1` is the scale of a random draw. The two columns for `1−β₁` and `1−β₂` give `1` directly.
- **R2 (sol)** gives `L^-1` on both branch outputs and parameter μ equal to 1. In both tables I absorbed the branch factor into `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight`, multiplying σ and η by `L^-1`, ε₁ by `L^2`, and λ by `L`. The `(σ, η, ε₁, λ)` values for each exit go from `(n^-1/2, n^-1, n^-2 L^-2, n)` to `(n^-1/2 L^-1, n^-1 L^-1, n^-2, n L)`. All other hyperparameters carry over by the trajectory equivalence. I converted `(n,L)` exponent pairs to monomials, rendered exact zero standard deviation of the gains that start at one as `const Θ(1)`, and recorded the stated fixed betas as `1` in both columns.
- **R3 (astra)** gives the same branch-factor placement and per-parameter μ. I applied the same four conversions to the same two exits in both tables, with the same raw and canonical tuples. All other hyperparameters carry over by the same equivalence. I converted the pairs to monomials, expanded the grouped Table 2 rows to individual parameter roles, rendered “Ones” as `const Θ(1)`, and recorded the stated fixed betas as `1` in both columns.

All three report an ε₁ floor in squared-gradient units. The `L²` factor for the converted exits follows from their change of gradient coordinates. The exact optimizer-state and decay transformations are in the cells file.

## Extraction readings

- **Parameter inventory.** The question's model and the supplied `C:/blind/p310-models/llama.py` have the same source text apart from line endings. There are three top-level parameters and nine roles in each block. R1 prints `blocks.0` at the reference `L = 1` and describes the repeated stack in its assumptions. I used that rule for each block index, consistent with R2 and R3's wildcards. The source's Q/K normalization is functional and contributes no gain parameter.
- **Update assignment.** R1's table headers `AF_FACTORED (adafactor)` and `AF_ENTRY_NOCLIP (adafactor_unfactored_unclipped)` specify the respective update for the full table. This input has no separate optimizer-per-parameter block. R1 states that clipping leaves the scaling exponent unchanged in Table 1. The question stipulates inactive clipping, and I used that stipulation for the comparison. R2 and R3 explicitly give the factored-with-clipping and unfactored-without-clipping variants. No answer assigns any row a different optimizer.
- **Embedding shape annotation.** R1 gives `tok.weight` as `n256 x f50304` in its shape column. The stored embedding has shape `50304 × n`. If read as the orientation used for factoring, transposition is an exact equivalence. Transposing `G` exchanges row and column accumulators, whose totals are equal since both sum the same `G² + ε₁` with the same EMA. Their outer product and the reconstructed second moment transpose, as do the first moment and normalized update. The RMS, decoupled decay, and every hyperparameter including ε₁ are preserved. Transposing back restores the same step on the stored weight.
- **Table/prose precedence.** I used the tabulated powers and treated the statements about initialization, depth and optimizer state as assumptions. R1's `stated:` and `unresolved:` lines supply no alternative cells. R2's floor/learning-rate relation and bounded-shrinkage discussion describe alternatives to its tabulated choice of transferring the tuned floor ratio and per-step shrinkage. R3 also distinguishes its tabulated choice from the latitude allowed by a negligible floor or weaker decay. None gives an explicit correction to a cell.
- **Decay and fixed quantities.** All tabulated decay powers preserve the per-step shrinkage. R2 and R3 explicitly keep a zero reference decay at zero. Batch size, sequence length, step count and vocabulary are fixed by the question, leaving only `n` and `L` as scaling axes.

## Not convertible or not comparable

None. Each of the two tables has 84 comparable scaling cells and 12 matching update assignments. Per table, 8 raw scaling cells differ by gauge and 3 init cells use different descriptions of the same deterministic initialization. Every canonical scaling cell agrees.
