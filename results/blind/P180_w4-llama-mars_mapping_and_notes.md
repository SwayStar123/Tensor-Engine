# P180 w4-llama-mars blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | astra | `results/pro_answers/P180-w4-llama-mars-astra.txt` |
| R2 | sol | `results/pro_answers/P180-w4-llama-mars-sol.txt` |
| R3 | engine | `results/pro_answers/P180-w4-llama-mars-engine.txt` |

## Conversions applied

- **R1 (astra):** residual multiplier r_L = 1/L on each branch output (`wo`, `w2`), μ = 1 elsewhere. Converted only
  `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight`: σ × L^-1, η × L^-1, ε × L (ε added to √v̂), λ × L; Lion η × L^-1,
  λ × L. Exact reparametrisation W = L^-1 W_B (argument and numerical check in `P180_w4-llama-mars_cells.md`). Raw → canonical:
  σ n^-1/2 → n^-1/2 L^-1, η n^-1 → n^-1 L^-1, ε n^-1 L^-1 → n^-1, λ n → n L. No other row changes. ε already outside the
  root ("Scaling Adam's ε by s").
- **R2 (sol):** the same multiplier s = 1/L on the attention and SwiGLU outputs, the same raw values on `wo`/`w2`, the same
  conversion. ε already outside the root ("ε scales as G", balance with √v̂).
- **R3 (engine):** none (gauge μ = 1, no branch multiplier, ε added to √v̂, ηλ fixed). Axis names rewritten width → n,
  depth → L.

Check script (numpy only, outside the repo): `C:/blind/p180-normaliser-w4-llama-mars/check.py`. Output: MARS-AdamW and
MARS-Lion trajectories identical to 0.0 under the maps; control with ε not rescaled differs by 0.20 in loss under
MARS-AdamW, 0.0 under MARS-Lion.

## Extraction ambiguities and readings

- R3 prints only `blocks.0.*` (base build L = 1 has one block); its entries carry explicit L exponents, read as the rule for
  every block index (`blocks.*`). R1 and R2 use `blocks.*` wildcards. No source distinguishes indices.
- R3 init `1` on `tok.weight` (random, nn.Embedding N(0,1)) read as order-one random entries (exponent 0), matching R1/R2
  (0,0). R3 init `1` on the RMSNorm gains read as a deterministic constant (`const Θ(1)`), matching R1 "Ones" and R2
  "Zero, gain 1".
- R1 Table 2 `norm.weight` row has six value cells under a five-column header: `Ones | (0,0) | (0,0) | (0,0) | — | (0,0)`.
  Positionally (as Markdown would render, dropping the surplus cell): ε (0,0), λ "—". Read instead as a duplicated (0,0):
  σ Ones, μ (0,0), η (0,0), ε —, λ (0,0). Grounds: R1's prose "Lion has no ε", all other R1 Lion rows have ε "—", R1's
  prose "The same feature-update and fractional-decay arguments apply to each group" (ηλ fixed with η exponent 0 gives
  λ (0,0)), and R1's Table 1 `norm.weight` λ (0,0). Under the positional reading λ would be missing (not a value
  disagreement either). Listed as DIFF item 2 (extraction, no value difference).
- R3's file has no "--- optimizer per parameter" block; its two tables are headed MARS and MARS_LION and apply to every
  row, matching the question's one-update-per-table assignment. R1 and R2 use the same assignment.
- R3 has no column for the MARS correction coefficient; R1 and R2 keep 0.475 fixed explicitly. Not a cell.
- R1 and R2 give pairs (a, b) for (n/256)^a L^b; read as monomials n^a L^b.
- R1/R2 prose: ε and λ are a preserving convention, not uniquely fixed by the desiderata (smaller ε = o(s), zero decay
  valid); R2 gives the non-monomial η ∝ d(1 + ε/G) if ε/G varies. Tables used; recorded as a qualifier in the cells file.
- R3's `stated:` list (assumptions) is not part of the cell comparison.

## Not convertible / not comparable

None. MARS-Lion ε is N/A in all three answers (counted as agreement on irrelevance).
