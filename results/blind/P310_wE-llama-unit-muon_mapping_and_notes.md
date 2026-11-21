# P310-wE-llama-unit-muon mapping and extraction notes

## Label mapping

| Label | Source | Input |
| --- | --- | --- |
| R1 | astra | `results/pro_answers/P310-wE-llama-unit-muon-astra.txt` |
| R2 | sol | `results/pro_answers/P310-wE-llama-unit-muon-sol.txt` |
| R3 | engine | `results/pro_answers/P310-wE-llama-unit-muon-engine.txt` |

## Extraction and scope

- The question defines one parameter-wise recipe, Table 1. I used the mixed table as specified and matched every assignment to the model. R1 and R2 explicitly name each optimizer. For R3 I used its optimizer-per-parameter block and the supplied definitions of its Adam and shape-scaled Muon steps. R1's second table is an implementation and rationale table.
- The complete model in the question gives 12 parameter roles, nine repeated per block and three global. R1 and R2 give wildcard rules. I interpreted R3's `blocks.0` rows as the repeated block template because the table is at the base depth `L = 1` and its depth assumption describes a stack with identical repeated operations. None of the answers distinguishes any block index.
- The scaling axes are `n` and `L`. I rewrote the human exponent pairs and the engine's axis notation in those letters. Batch size, sequence length, steps, vocabulary and data are fixed by the question.
- R1 and R2 explicitly initialize the three RMSNorm gains deterministically at 1. R3's init `1` for these gains is a deterministic order-one value, with zero standard deviation. Its init `1` on the linear and embedding weights means order-one random entries. All 12 rows use the same reading of init type across the three answers.
- R1's prose fixes both AdamW betas and Muon momentum. R2 supplies the fixed coefficients by row. R3 prints both beta fields as `1` on all rows. On AdamW those are the two exponent-zero fields. On Muon I recorded first-momentum scaling `1` for the single fixed `β_M = 0.95`, and treated the second field as inapplicable to the defined update.
- R3's named assumptions include a gradient-rank premise at least as large as every fan and conditions on the Muon input overlap and spectrum. R1 and R2 explicitly discuss fixed-token, fixed-step rank bounds instead. I logged the scope difference in assumptions and retained the agreed update assignment and reported exponents. R3's `stated:` and `unresolved:` entries are assumption metadata.
- R2 discusses an alternate family of depth rules for a different aggregate-update criterion. Its main table explicitly selects `L^-1` at each addition, as does R1. The alternate family is explanatory prose rather than a second table of hyperparameters.

## Conversion ledger

For all three sources I used `W = c W_s`. Thus `σ` and `η` are multiplied by `c`, while `ε` and `λ` are divided by `c`. I set the canonical μ to `1`. The argument in the cells file accounts for state, decay, ε and all upstream and downstream parameters.

- **R1.** I used `c = n^-1/2` for the five non-exit block matrices and `c = n^-1/2 L^-1` for `wo` and `w2`, including its separate `L^-1` at each residual addition. I used `c = n^-1` for `out.weight`. The gains and embedding have `c = 1`. For `wv` I used the header-aligned fields as detailed below.
- **R2.** I used the same three groups and factors as for R1, again combining the separate branch factor with the exit projection μ. The gains and embedding have `c = 1`.
- **R3.** Its printed multipliers directly give `c = n^-1/2` for the five non-exit block matrices, `c = n^-1/2 L^-1` for the two exits and `c = n^-1` for the readout. The depth factor is already in the exit rows, so it is absorbed once. The gains and embedding have `c = 1`.
- All three use the outside-root Adam ε convention, Frobenius units for the Muon normalizer ε, the question's shape-scaled Muon step, and decoupled shrinkage by `ηλ`. I applied only the matrix-coordinate rescaling to these hyperparameters. In particular R3's raw Muon normalizer entries keep the `NS:` units and are divided by `c` during gauge conversion.

| Parameter group | Sources | Stored `(σ, η, ε, λ)` | Canonical `(σ, η, ε, λ)` |
| --- | --- | --- | --- |
| `wq`, `wk`, `w1`, `w3` | R1–R3 | `(1, 1, NS: n^-1/2 L^-1, 1)` | `(n^-1/2, n^-1/2, NS: L^-1, n^1/2)` |
| `wv` | R2, R3 | `(1, 1, NS: n^-1/2 L^-1, 1)` | `(n^-1/2, n^-1/2, NS: L^-1, n^1/2)` |
| `wv` | R1, header-aligned | `(1, 1, NS: 1, n^-1/2 L^-1)` | `(n^-1/2, n^-1/2, NS: n^1/2, L^-1)` |
| `wo`, `w2` | R1–R3 | `(1, 1, NS: n^-1/2 L^-1, 1)` | `(n^-1/2 L^-1, n^-1/2 L^-1, NS: 1, n^1/2 L)` |
| `out.weight` | R1–R3 | `(1, 1, n^-1, 1)` | `(n^-1, n^-1, 1, n)` |

## R1 value-projection row

The input header has seven columns. The row has eight:

```text
| `blocks.*.mixer.wv.weight` | Muon | \((0,0)\) | \((-1/2,0)\) | \((0,0)\) | \((0,0)\) | \((-1/2,-1)\) | \((0,0)\) |
```

I used the printed ε and λ columns in order and left the extra `(0,0)` unassigned. On that basis, ε has zero raw exponents and λ has raw exponents `(-1/2,-1)`. This preserves what falls under each header and leaves the author's intended alignment unresolved.

The Muon paragraph instead assigns the Frobenius scale `n^-1/2 L^-1` to the block matrices, and the optimizer-constants paragraph says that its decay column preserves `ηλ`. For this row's fixed η the latter requires a fixed λ. Dropping the first of the three entries after η would match both statements, with raw ε `NS: n^-1/2 L^-1` and λ `1`. Dropping the middle entry would give ε `NS: 1` and λ `1`. Neither deletion is explicitly specified. The cells file retains the table-first alignment and classifies both differences as extraction.

## Not convertible or not comparable

- The forward factors all have an exact parameter map.
- Seven Muon `1−β2` cells are `n/c` because the update has no second beta.
- The two R1 value-projection entries have an exact gauge conversion under the chosen alignment. Their intended source values remain ambiguous.
