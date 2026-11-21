# P170-pooling blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | sol | `results/pro_answers/P170-pooling-sol.txt` |
| R2 | astra | `results/pro_answers/P170-pooling-astra.txt` |
| R3 | engine | `results/pro_answers/P170-pooling-engine.txt` |

Cells were transcribed independently per source (exponents for R1/R2, printed monomials for R3) into
`C:/blind/p170-normaliser-pooling/gen.py`, normalised there and compared mechanically: 155 cells, 0 DIFF.

## Conversions applied

- **R1 (sol):** none. μ exponent 0 everywhere ("Use μ=1 for every parameter"), ε added to √v̂ (ε ≍ G*, the raw gradient
  entry scale), λ ∝ 1/η (ηλ fixed). Exponents → monomials only.
- **R2 (astra):** none. Same conventions (ε(n) = ε(256) r^g with g the gradient exponent, outside the root; ηλ fixed).
  Exponents → monomials only.
- **R3 (engine):** none. ε added to √v̂ (per brief), multiplier column all `1`, decoupled decay with ηλ the per-step shrink.

## Extraction ambiguities and readings

- `pos_bias` init: R1 and R2 "exactly zero"; R3 `0` → `0` (zero init).
- `tok.weight` init: R1/R2 exponent 0; R3 `1` on a random N(0, 1) tensor → `1` (order-one entries, PyTorch default kept).
- `out.weight` init: R1 "multiply the freshly initialized `out.weight` by √(256/n)", table −1; R2 "uniform on [−16/n, 16/n]",
  table −1; R3 `n^-1`. All std 16/(√3 n) ∝ n^-1. Consistent.
- β: R1 "fixed β1 = 0.9, β2 = 0.95, both with exponent 0" / "fixed momentum β = 0.9, exponent 0"; R2 "both have exponent 0" /
  "momentum coefficient ... exponent 0"; R3 prints `1` in both β columns of both tables. All → `1`.
- SGD 1 − β2: the question's SGD has a single coefficient. R1/R2 give none; R3 prints `1` in its `1-beta2` column of the SGD
  table. Recorded `N/A` for all three (the printed `1` would also agree if read literally). R3's `1-beta1` column of the
  SGD table read as 1 − β for the heavy-ball coefficient.
- SGD ε: R1 "SGD has no ε" (column omitted), R2 `—` ("irrelevant"), R3 `-` → `N/A`, agree (per brief).
- R1's η ≍ D*(1 + ε/G*) and R2's crossover formula for a non-tracking ε are alternatives in prose, not corrections; tables
  (monomial, ε tracking the gradient) used. "Decay tuned to zero stays zero" (R1, R2) is a remark, not a cell.
- R1/R2 degeneracy remarks (identical tokens per block kill the `z.weight` / `pos_bias` gradient; common-shift softmax
  symmetry; R2: `pos_bias` gradient sums to zero over the 4 positions per channel) recorded as qualifications, not cells.
- R3's `stated:` lists (assumptions) summarised neutrally in the cells file; not cells. Its "traced power laws along width"
  entry (exponents read from builds at several widths) and sign-update-specific items were left out or generalised, as they
  would identify the source. `unresolved: []` in every section: no undetermined cells.
- No source's table and prose disagreed.

## Table T tag → traced tensor (R3, AdamW `--- tensor scales` block)

| network | tag | expression | traced op line | traced tensor | forward / gradient / change |
|---|---|---|---|---|---|
| ProbePositionMean | [t1] | `h = self.a(self.tok(idx))` | `linear [a.weight]: tok.weight -> a.weight` | `a.weight` | 1 / n^-1 / 1 |
| ProbePositionMean | [t2] | `p = h.mean(dim=1)` | `position_reduce: a.weight -> mean` | `mean` | 1 / n^-1 / 1 |
| ProbePool | [t1] | `v = self.v(x)` | `linear [v.weight]: tok.weight -> v.weight` | `v.weight` | 1 / n^-1 / 1 |
| ProbePool | [t2] | `z = self.z(x)` | `linear [z.weight]: tok.weight -> z.weight` | `z.weight` | 1 / n^-1 / 1 |
| ProbePool | [t3] | `p = pool(v, z, RATIO, bias=self.pos_bias)` | `pool [pos_bias]: v.weight, z.weight -> pool` | `pool` | 1 / n^-1 / 1 |

Every tag has a traced tensor; the pool (reshape, bias add, softmax, product, sum) is one traced op whose output is exactly
[t3], so no Table T cell is `n/c`. The intermediate `z + bias` and softmax weights are untagged and not compared. The SGD
tensor blocks of R3 (identical numbers) were not used, per brief.

## Not convertible / not comparable

None.
