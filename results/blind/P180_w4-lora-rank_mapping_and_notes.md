# P180 w4-lora-rank blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | sol | `results/pro_answers/P180-w4-lora-rank-sol.txt` |
| R2 | engine | `results/pro_answers/P180-w4-lora-rank-engine.txt` |
| R3 | astra | `results/pro_answers/P180-w4-lora-rank-astra.txt` |

## Conversions applied

- **R1 (sol):** none. "Use μ = 1 everywhere, keep α/r = 1, and use unit residual multipliers"; ε outside the root
  (assumptions); decay "preserves a nonzero per-step shrinkage ηλ". Exponent pairs (a, b) for n^a r^b rewritten as
  monomials; "Zero identically" → `0`; β "Fixed" → `1`.
- **R2 (engine):** none. Multiplier column all `1` (gauge mup), ε added to √v̂, decoupled ηλ (λ = −η exponent on every
  row). Axis name rank → r. Its file has no "--- optimizer per parameter" block; its single table is headed
  ADAMW_ADAPTERS, and only the eight adapter rows carry training quantities (frozen rows show `-`), so every trainable
  parameter is on AdamW, as the question assigns.
- **R3 (astra):** none. All μ (0, 0) including residual multipliers and α/r; ε outside the root ("the power is the
  gradient power because ε is outside the square root"); decay preserves ηλ. Pairs rewritten as monomials; `P` (all four
  adapters, its Table 1) and `Q` (`c_proj`, `c_fc`, `c_out`, its Table 2) expanded.

No numerical check was run: no reparametrisation was applied, so there was no equivalence to verify.

## Extraction ambiguities and readings

- **R3's two tables.** R3 labels them "Table 1" (source init, conditional on each adapter retaining the pretrained
  activation and gradient scales) and "Table 2" ("one conditional finite-rank width-transfer choice", offered "if
  downstream adapters may warm up"). Both are AdamW; the question's Table 1 is AdamW only. Neither is written as a
  correction of the other, so both are recorded, as "first table; second table", in the six cells where they differ
  (σ of `c_proj.A`, `c_fc.A`, `c_out.A`; ε of the matching `B`). In the cells file they are called R3's first and second
  table to avoid a clash with the question's table numbering. Every one of those six cells is a DIFF whichever R3 table
  is used (R1 ≠ R2 there), so the counts do not depend on this reading. R3's first table equals R1 on every cell; R3's
  second table equals R2 on every cell for r < n.
- **R2's minima.** `min(rank^(1/2) n^-1, n^(-1/2))` (σ) and `min(rank^(1/2) n^(-3/2), n^-1)` (ε) kept as given, written
  `min(n^-1 r^1/2, n^-1/2)` and `min(n^-3/2 r^1/2, n^-1)`. Since the question has r < n, each minimum equals its first
  term on the whole admissible range; the switch is at r = n. Same fan constant issue for `c_out.A` (d_in = 4n): no
  exponent effect.
- **R2 shapes** print the rank dimension with an `n` prefix (`n8 x n64` for `c_attn.A`); read as r × n (8 = r at the
  base). Not a value.
- **R2 init "0"** on every `B`: zero init, matching R1 "Zero identically" and R3 "Exactly zero".
- **R2's reasons** for DIFFs 1-2 are paraphrased from its stated assumptions "readout coherence, generic constants"
  (init of `c_fc.A`, `c_out.A`, `c_proj.A`, `lm_head` read as acting on its input's change with the coherent gain; "where
  it vanishes a larger init of W is stable") and "nested built share" (the same three `A`). `c_attn.A` is absent from
  both lists, consistent with R3's frozen-input reason. Its "exact zero products" assumption is cited for the first-step
  zero `A` gradient; "traced power laws along width / rank" is rendered neutrally in DIFF 3 as "every quantity it reads
  along n and along r is a single power law".
- **R1's table is conditional.** R1 opens "There is no AdamW scaling table that satisfies the transfer criterion" and
  says its table applies to an isolated adapter with order-1/n incoming gradients or to r = Θ(n) with the cap removed,
  and "gives no independent-axis transfer rule for the model in the question". The table values were used (the prose is
  a scope restriction, not a correction of a value); the restriction is DIFF 3. R1 offers no alternative init.
- **R3's `A` ε** "(0, −1) under coherent backpropagation through learned B. Irrelevant on step 1": recorded `r^-1` with
  the qualification.
- **R1's and R3's λ** "for fixed fractional decay"; both say zero decay is valid; recorded as the exponents with the
  qualification. R2 identical exponents.
- **β:** R1 "Fixed" with exponent pair (0, 0); R2 columns `1`; R3 (0, 0). Recorded `1` for 1 − β1 and 1 − β2.
- **Frozen rows.** The question asks for no rows for the frozen base. R2 prints 17 frozen rows with init values (`wte`,
  `wpe` 1; LayerNorm weights 1 and biases 0; `*.base.weight` n^-1/2; `*.base.bias` 1; `lm_head` n^-1) and `-` for
  every training quantity; R1/R3 give none, but both describe the stored readout as order-1/n entries, matching R2's
  `lm_head` n^-1. Not compared (noted in the cells file without values except the readout).

## Not convertible / not comparable

None. Every cell of every answer mapped to the canonical gauge. DIFF 3 (whether a transfer table exists for the
question's limit) and DIFF 4 (R3's two tables) are scope items, not cells.
