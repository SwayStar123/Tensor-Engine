# P310 · mHC Lion mapping and extraction notes

Keep this file separate from the cells file for blind review.

## Mapping

| Label | Source | Answer file |
|---|---|---|
| R1 | sol | `results/pro_answers/P310-wE-mhc-lion-sol.txt` |
| R2 | astra | `results/pro_answers/P310-wE-mhc-lion-astra.txt` |
| R3 | engine | `results/pro_answers/P310-wE-mhc-lion-engine.txt` |

## Conversions and readings by source

### R1 · sol

- The only optimizer table is Lion. Read each exponent pair as `(n,L)`. Translate `U` to `L undetermined (fixed numerical Sinkhorn ε and no established depth-transport rule)`. Retain the width power for all random init, η and λ entries. The provisional geometric expressions and the comparison with exact double stochasticity are analyses in the prose. The table explicitly supplies no resulting depth exponents or joint-limit branch multiplier.
- Use `μ = 1` and the source forward rule in the fixed-depth table. Read deterministic ones at the three RMSNorm roles and deterministic `0.01` at the `alpha` roles as `const Θ(1)`. Read every `base` initializer as zero. The table and prose mention optional asymmetric `base_pre`, `base_post` and `collapse.base` choices. The main init cells give the source's zero initializer, so the optional choices stay in the notes.
- The stated decay powers are for fixed nonzero `ηλ`. The β values are fixed and Lion ε is absent, entered as `1`, `1` and `N/A`.

### R2 · astra

- Read pairs as `(n,L)` and expand the grouped names. The reported ordinary parameter multipliers all equal `1`. The answer's second table supplies a separate whole-increment forward rule. The exception is `blocks.0.attn`, which uses the source sublayer formula. The interpolation applies to `blocks.0.mlp` and every sublayer in subsequent blocks. At `L = 1` the interpolation becomes the source formula throughout, while R2's proposed initializer for `base_post` is still different.
- Record deterministic ones at the RMSNorm roles, `0.01` at the `alpha` roles, and zeros at `base_pre`, `base_res` and `collapse.base`. Keep the fixed unequal `base_post` vector as `const Θ(1) (fixed unequal entries)` in all sublayers. The vector `(-1, -1/3, 1/3, 1)` is an example. Its sampling standard deviation is zero, and the across-coordinate spread is order one.
- The write-only map to an intermediate forward rule is exact if the interpolated mixer stays in place. For each later `attn.body.wo.weight` or `mlp.body.w2.weight`, `s = L^-1` gives `W = sW′`, `σ = sσ′`, `η = sη′` and `λ = λ′/s`. This gives the intermediate powers `n^-1/2 L^-1`, `n^-1 L^-1` and `n L`. Positive scale invariance of Lion, preservation of the shrink factor, and identity of all other parameter gradients in the intermediate map are shown in the cells file. At `blocks.0.attn.body.wo.weight` the factor is `1`. Since the changed skip cannot be absorbed, none of these intermediate joint-depth powers is substituted for a canonical cell.
- Decay is already in decoupled units with fixed nonzero `ηλ`. Fixed betas become `1` in both columns. Lion ε becomes `N/A`. The forward rule explicitly keeps the numerical Sinkhorn ε fixed.

### R3 · engine

- The supplied file prints a single `LION` table and no separate optimizer-per-parameter block. Its heading and the `eps` dash throughout agree with universal Lion. Each `multiplier` is `1`, so the table uses the question's per-parameter multiplier gauge. Rewrite `n^(-1/2)` as `n^-1/2` and order factors as `n` then `L`. All reported `wd` factors are the inverse power of the corresponding `lr`. Both β complement columns are `1` and every optimizer ε dash is `N/A`. No optimizer unit conversion is needed.
- Interpret init `1` as random order-one entries for `embed.weight`. Interpret it as `const Θ(1)` for every `alpha` and RMSNorm gain. The model supplies their deterministic initial values `0.01` and `1` respectively. Every `base` init entry is `0` and is read as all zeros.
- The only printed block is `blocks.0`. Apply those rows to the repeated block roles using the stated structural-depth reading of a repeated identical block. This replication is an extraction inference. R1 groups blocks uniformly. R2 gives uniform parameter values and singles out the first attention sublayer in its forward rule, so all 12 attention roles are displayed separately at `i = 0` and `1 ≤ i < L`. The MLP roles are uniform across all indices. This gives 6 outside-block, 24 attention and 11 MLP rows, or 41 per quantity.
- Two statements tie positive numerical Sinkhorn ε to depth. The finite mixing statement gives it scale `L^-1`. The positive epsilon transfer statement holds it times composed depth fixed. Read these as a scope condition on the joint-depth claims, even though the ordinary optimizer ε column has dashes. The prompt fixes the numerical constant at `10⁻⁶`. Preserve all tabulated powers in the raw cells, including `n^-1/2 L^-1`, `n^-1 L^-1` and `n L` at both exits, and record the numerical ε difference separately. The assumptions describe a coherent sum of trained changes over depth. They supply context, including for the exit powers, without adding per-parameter cells.
- The `stated` and `unresolved` lists contain assumptions and status information. The numerical Sinkhorn ε scope reading comes from the assumptions. The input contains no explicit prose correction that replaces a table entry.

## Not convertible or not comparable

- **R2 whole-increment interpolation.** Its write factor alone admits the map above. The added identity contribution changes the mixer and defeats equivalence to the source forward pass. The table retains R2's fixed-depth width powers and marks its joint-depth random-init, η and λ prescriptions as not convertible.
- **R3 numerical Sinkhorn ε.** The tabulated prescriptions are in the original parameter units, with a depth-dependent forward ε assumption. A fixed-ε mixer cannot generally reproduce the changed mixer by altering the logits. The table retains R3's width powers and marks the corresponding joint-depth prescriptions as not convertible in the fixed-ε scope. At the reference depth, read the ε assumption as anchored to the question's numerical value.
- **R1 missing depth powers.** This affects 17 random-init, 41 η and 41 λ cells. All 99 are `n/c` in the three-way comparison. The 3 substantive differences concern comparative initializer settings for `base_post`, even though all three responses use deterministic values there. Fixed choices for update, parameter multipliers, optimizer ε and β are comparable directly and counted across all rows. The numerical Sinkhorn ε and whole-increment rule are scope differences outside those counts.
