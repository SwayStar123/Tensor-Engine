# P190 w5-vit-sgd blind scoring: mapping and extraction notes (not for the blind referee)

## Mapping

| label | source | file |
|---|---|---|
| R1 | sol | `results/pro_answers/P190-w5-vit-sgd-sol.txt` |
| R2 | engine | `results/pro_answers/P190-w5-vit-sgd-engine.txt` |
| R3 | astra | `results/pro_answers/P190-w5-vit-sgd-astra.txt` |

## Conversions applied

- **R1 (sol) and R3 (astra):** both put a residual multiplier 1/L on each branch exit (`proj`, `fc2` outputs, biases
  included). Converted only those four roles with the exact heavy-ball-SGD map W = L^-1 W_B: σ × L^-1, η × L^-2, λ × L²
  (ηλ unchanged). Raw → canonical: `proj/fc2.weight` (σ n^-1/2, η L, λ L^-1) → (σ n^-1/2 L^-1, η L^-1, λ L);
  `proj/fc2.bias` (σ n^-1/2, η nL, λ n^-1 L^-1) → (σ n^-1/2 L^-1, η n L^-1, λ n^-1 L). Argument in `P190_w5-vit-sgd_cells.md`
  §1; checked numerically on `C:/blind/p190-models/vit.py` (L = 3, n = 64, float64, 15 steps: max parameter deviation
  2.2e-16) by `C:/blind/p190-normaliser-w5-vit-sgd/vit_check.py`; a toy check (`gauge_check.py` there) shows the Adam-style
  a¹ map deviates (0.24), so the a² factor matters.
- **R2 (engine):** none. Already μ = 1, no branch multiplier, ηλ fixed, no ε. Axis names rewritten (width → n, depth → L).
- Exponent pairs (p, q) of R1/R3 are relative to the reference (n/64)^p L^q; written as monomials n^p L^q.

## Extraction ambiguities and readings

- R2 prints only `blocks.0.*` (base build has L = 1). Read as the rule for every block index, matching R1/R3's
  `blocks.*` wildcard. No source distinguishes an index.
- R2 init `1` on `ln_*.weight` / `ln_f.weight`: constant gain → `const Θ(1)` (R1/R3: "zero std, initialized to one").
  R2 `0` on LayerNorm biases → `0`.
- R2 init `1` on `patch_embed.weight`, `pos_embed.weight`, `patch_embed.bias`, `qkv.bias`, `fc1.bias`, `head.bias`: these are
  random tensors under PyTorch's default init, so `1` = order-one entries (std exponent 0). For `qkv.bias`, `fc1.bias`,
  `head.bias` this departs from the default fan-in scaling (n^-1/2) that R1/R3 retain → DIFF. R2 `L^-1` on
  `proj.bias`/`fc2.bias` likewise vs R1/R3's converted n^-1/2 L^-1.
- R1/R3 call their bias stds "valid choices" (PyTorch defaults) and say zero (R1: also any bounded centred) bias init works
  in the active groups. Their stated admissible set appears to include R2's order-one value; recorded the table value
  (n^-1/2) per the table-over-prose rule, and the remark in the DIFF list.
- R2's `1-beta1` column read as 1 − β for the heavy-ball momentum coefficient (the only coefficient of the question's SGD).
  R2's `1-beta2` = `1` sits in a fixed-format column with no object under SGD; R1/R3 say β2 is inapplicable. Marked n/c.
- R2 ε `-` → `N/A`; R1 "inapplicable", R3 "SGD has no ε" → `N/A`. All agree.
- The SGD output carries no "--- optimizer per parameter" block; its single `=== SGD` table is read as heavy-ball SGD on
  every parameter, as the question assigns.
- R1/R3 both note the key slice of `qkv.bias` has zero data gradient (rate undetermined; the fused tensor uses the Q/V rate);
  R2's tensor-level value is the same nL. Recorded as a note, not a cell.
- R1/R3 both say decay is not fixed by the transfer criteria (fixed ηλ is a convention; zero decay can stay zero). R2's
  decay column is fixed ηλ in every row. All agree on the values.
- R1 and R3 both give LayerNorm's numerical eps exponent 0 / fixed; not a question cell, not recorded.
- R2's `stated:` list (assumptions) has no cell counterpart; not compared.

## Not convertible / not comparable

- Nothing was not convertible.
- `1-β2` (19 cells): not comparable (no β2 in the question's optimizer).
