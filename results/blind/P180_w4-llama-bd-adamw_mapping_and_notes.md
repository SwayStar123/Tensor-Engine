# P180 w4-llama-bd-adamw blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | engine | `results/pro_answers/P180-w4-llama-bd-adamw-engine.txt` |
| R2 | astra | `results/pro_answers/P180-w4-llama-bd-adamw-astra.txt` |
| R3 | sol | `results/pro_answers/P180-w4-llama-bd-adamw-sol.txt` |

## Conversions applied

- **R2 (astra):** residual-branch multiplier 1/L "immediately before adding it to the residual stream", i.e. on the outputs
  of `wo` and `w2` (single bias-free matrices). Converted only those two rows: σ × L^-1, η × L^-1, ε × L (ε outside the
  root), λ × L. Exact reparametrisation W = L^-1 W_B; no other row changes (argument in `P180_w4-llama-bd-adamw_cells.md`
  §Conversion rules 1). Raw R2 `wo`/`w2` row: σ (−½,0,0,0), η (−1,0,½,−½), ε (−1,−1,−½,0), λ (1,0,½,−½) → canonical σ
  n^-1/2 L^-1, η n^-1 L^-1 B^1/2 D^-1/2, ε n^-1 B^-1/2, λ n L B^1/2 D^-1/2.
- **R3 (sol):** none (μ = 1, 1/L absorbed into `wo`/`w2` init and lr, ε added to √v̂, decoupled decay).
- **R1 (engine):** none (multiplier 1 on every row; ε added to √v̂ and decoupled decay per the brief). Axis letters already
  n, L, B, D in its table (width, depth, batch, tokens).

## Extraction ambiguities and readings

- R1 prints only `blocks.0.*` (base depth 1). Read as applying to every block index; no answer distinguishes an index, so
  `blocks.*` wildcards are used throughout.
- R1 init `1`: on `tok.weight` (source init N(0,1), random) read as order-one entries → `1`; on the three RMSNorm gains
  (constant ones) read as `const Θ(1)`. R2 "Exactly ones" and R3 "Zero, gain initialized to one" (std exactly 0) → `const
  Θ(1)`. R2/R3 `tok.weight` (0,0,0,0) → `1`.
- `out.weight` init: R2's prose says "reference std times 256/n", R3's says "source init times √(256/n)"; the source
  nn.Linear default is ∝ n^-1/2, so both mean n^-1, matching both tables. R3 prose "multiply source init of `wo`/`w2` by
  1/L" matches its table (n^-1/2 L^-1).
- R2 groups wq/wk/wv/wo in one row and w1/w3/w2 in one row (its multiplier gauge makes them equal); split per parameter,
  then `wo`/`w2` converted.
- β: R1 `B D^-1`; R2 and R3 give long-run exponents (0,0,1,−1) and an exact β = β_0^(4096/S) (R2 also 1 − β = (1 − β_0)·4096/S).
  Recorded `B D^-1` for all.
- R1 table has no "--- optimizer per parameter" block; its single table header is the AdamW case, so every row is AdamW.
  R2/R3 state AdamW on every row.
- R2 and R3 give non-monomial crossover factors beyond the noise-dominated case (identical between them); R1 gives monomials
  only. Cells use the noise-dominated monomials of all three; recorded as qualifier 1 in the cells file.
- R2/R3 prose: ε and λ exponents not fixed by the displacement convention alone, fixed by preserving tuned ε/gradient ratio
  and cumulative decay (qualifier 2). R2 prose: lr undetermined without a temporal-noise assumption (qualifier 4). Tables
  give values, prose is not a correction, so tables used.
- R1's `stated:` list is assumptions, not cells; not compared.

## Not convertible / not comparable

None. Every cell of every answer mapped to the canonical gauge; no DIFF after conversion (96/96 AGREE over 8 quantities ×
12 rows, the update column included).
