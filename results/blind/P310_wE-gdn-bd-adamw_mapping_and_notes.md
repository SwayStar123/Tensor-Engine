# P310-wE-gdn-bd-adamw — private mapping and extraction notes

## Mapping

| Label | Source | File |
|---|---|---|
| R1 | engine | `D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_answers/P310-wE-gdn-bd-adamw-engine.txt` |
| R2 | astra | `D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_answers/P310-wE-gdn-bd-adamw-astra.txt` |
| R3 | sol | `D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_answers/P310-wE-gdn-bd-adamw-sol.txt` |

## Scope and rows

- The question specifies one optimizer table, with AdamW on all tensors. R1 labels its sole table `ADAMW_BD`. It has no separate per-parameter optimizer block, and the table makes no row exceptions. R2 and R3 both give all parameter values under AdamW. Their sections numbered Table 2 complete the same optimizer's `B,D` rules.
- The Python source embedded in the question matches `C:/blind/p310-models/hybrid.py`. The union of expanded rows in each answer matches the 60 parameter names in the question. The 19 displayed rows use `blocks.*` for 9 suffixes with values identical in all four blocks, including `mixer.w{q,k,v,o}.weight`. R2 and R3 explain those four projections separately for Gated DeltaNet and GQA, with identical entries. Seven other suffixes are Gated DeltaNet only, shown as `blocks.[0-2]`. The remaining three names are `tok.weight`, `norm.weight`, and `out.weight`.

## Conversions applied by source

### R1 — engine

- The supplied convention is AdamW with ε outside the root and decoupled decay. Multiplier is `1` throughout. No separate residual multiplier is shown, which is read as the model's unit residual coefficients. The row values need no parameter, optimizer, or ε exponent conversion. The identity-map argument is in the cells file.
- Reordered monomial factors into `n, B, D` order and removed parentheses around exponents. The table already uses those letters. In its accompanying metadata, `width` means `n`, `batch` means `B`, and `tokens` means `D`. No other axis appears in the cells.
- Read init `1` for `blocks.*.attn_norm.weight`, `blocks.*.mlp_norm.weight`, and `norm.weight` as order-one deterministic gains set to `1`. Read the same token for `blocks.[0-2].mixer.decay_bias` as the order-one deterministic value `−4`. These 12 expanded cells are `const Θ(1)`. Init `1` on `tok.weight` and the nine convolution tensors is a random std with exponent zero. No init entry gives zero-initialized parameter values.
- Kept each η, ε, λ and both memory gaps as the stated monomial. The metadata records singleton batch and token ranges and `regime_change=False`. This supplies no separate joint or finite-run law and does not specify the convention for measuring a finite-run memory length. Neither the metadata nor the `stated:` and `unresolved:` lists are used as cells.

### R2 — astra

- The written gauge is μ = 1 with unit residual coefficients. The ε formula is outside the square root and λ is decoupled. All three carry over directly.
- Table 1 gives width powers. Expanded its parameter groups and multiplied each row by the Table 2 factors, with the listed reference normalization. The two memory-gap powers share the same width entry and are recorded separately. Each “exactly zero” init std comes with a fixed parameter value, so it is encoded as `const Θ(1)`.
- For matched ε and η, kept the full factors `b^-1/2 F` and `sqrt(b/d) F`. For nonzero λ, kept the table's `sqrt(b/d)/F` at small per-step shrinkage and the exact finite-run shrinkage formula in the prose. The latter solves for λ as `Λ(η)` in the cells file. It supplements the table's small-step form. Retained the noise- and mean-dominated powers and the latter's “if reached” qualification.
- Kept the table's e-folding memory factor `Ei` and its slow-memory powers. The prose also explicitly permits the exact reciprocal-memory form `1−βi = (1−βi,0)b/d` when it defines a valid slow memory. This is the second choice carried into the cells.

### R3 — sol

- The written gauge is μ = 1 with unit residual coefficients. The ε formula is outside the square root and λ is decoupled. All three carry over directly.
- Converted Table 1 exponent triples in `(n,B,D)` order to monomials and expanded names. Carried both memory gaps as separate quantities. “Zero, fixed init” for gains and biases is zero std of the listed nonzero deterministic constant, recorded as `const Θ(1)`.
- Kept Table 2's matched ε and η prescriptions and exact finite-run λ and β formulas. In the matched case, normalizing the second-moment factor `H` and the rate at the reference gives R2's `F` notation, with `r0² = c² B0/D0`. This is a symbolic equality of factor shapes for the same reference ratio. The sources leave the ratio and movement calibration unspecified for each parameter. Using the given leading λ rule `λ ∝ 1/(η S)` with the matched rate writes its power factor as the long-run monomial times `1/F`. The exact λ formula stays in the same cell as `Λ(η)`. Normalized the e-folding rule as the relative gap `Ei`.
- Kept the general ε–η coupling as a conditional statement alongside the matched choice. The exact finite-run λ formula uses the actual η, including if the conditional rate is chosen.

## Extraction and comparison choices

- R2 and R3 both state that the model initialization change is at the readout. R2 gives the target std as its reference std times `256/n`. R3 multiplies the default fan-in std by `sqrt(256/n)`. These describe the same target, since the default std already scales as `n^-1/2`. R1's init cell for that parameter is also `n^-1`.
- No table/prose conflict required an override. R2's conditional qualifications and its finite-run shrinkage and reciprocal-memory formulas supplement the width and batch-duration tables. R3 explicitly gives long-run exponents in Table 1 and finite-run or joint rules in Table 2. The “undetermined” statements in R2 and R3 concern irrelevant ε or decay under the movement criterion and leave their matched-floor and nonzero-decay table columns intact.
- The raw DIFF table uses the question's axes and omits fixed reference constants. It retains the R2 and R3 joint-factor forms before identifying them algebraically and keeps the common long-run powers where needed. The canonical counts treat added joint and finite-run prescriptions as differences in the complete entries. The separate long-run tally checks width and batch-duration powers for all 60 tensors and seven quantities. Strings describing a secondary convention or overlapping scope are counted once per cell.

## Not convertible or not comparable

There are zero primary n/c cells and no nonconvertible parameter multipliers or optimizer updates. Exact finite-run predictions cannot be compared with a missing finite-run prescription. R1 supplies only monomials, so the additional coverage is recorded by quantity in the DIFF list. R3's free-ε coupling is conditional and has no corresponding general-ε formula in R1 or R2. It is outside the primary matched-floor cells. The question imposes no other optimizer or associated ε.

The two finite-run memory definitions were kept as stated. Replacing one with the other would change some β values and generally changes the moment trajectories. They match as long-run exponents. No exact trajectory equivalence is claimed for a crossover movement factor, which R2 and R3 give as an order-scaling rule.
