# P180 w4 (Llama, SOAP rank-one): mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | astra | `results/pro_answers/P180-w4-llama-soap-rank1-astra.txt` |
| R2 | engine | `results/pro_answers/P180-w4-llama-soap-rank1-engine.txt` |
| R3 | sol | `results/pro_answers/P180-w4-llama-soap-rank1-sol.txt` |

## Conversions applied

- **R1 (astra):** residual multiplier 1/L on both branch exits (`x ← x + F(x)/L`). Converted only `mixer.wo` and `mlp.w2`:
  σ × L^-1, η × L^-1, ε × L, λ × L (exact reparametrisation W = W_B/L; argument and 25-step numerical check in the cells
  file, script `C:/blind/p180-normaliser-w4-llama-soap-rank1/soap_gauge_check.py`: 1.3e-15 with ε = L ε_B, 3.1e-2 without).
  R1's tables merge `wv`/`wo` and `w1`/`w3`/`w2` in one row each; only the exit member of each merged row was converted.
- **R3 (sol):** the same multiplier, the same conversion on the same two rows.
- **R2 (engine):** none. Its ε is the question's (added to √V̂ / √v̂), its λ decoupled with ηλ the shrink, μ = 1, no branch
  multiplier.

## Extraction readings

- R2's two tables are `SOAP_HALF` and `SOAP_OWN`. Read `SOAP_HALF` as Table 1 (spread over fan_out^1/2 · fan_in^1/2 entries)
  and `SOAP_OWN` as Table 2 (concentrated, "dominated by the current gradient's own singular vectors"). Confirmed by the
  values: the R1/R3 Table 1 and Table 2 values match `SOAP_HALF` and `SOAP_OWN` respectively on every active row.
- R2 prints only `blocks.0.*` (base L = 1); read as every block index (its depth is read structurally, identical blocks).
  R1 and R3 use `blocks.*`. No answer distinguishes an index.
- R2 has no "--- optimizer per parameter" block. Update assignment inferred: gains (1-D) carry Adam-type ε n^-1 (L^-1) and
  lr 1, consistent with AdamW; 2-D weights on SOAP as the question assigns. R1 and R3 label the tables SOAP and treat gains
  with Adam (R1 "order-one Adam update to a gain", R3 "Adam's ε"). All three: the question's assignment.
- R2 init "1" on `tok.weight` (random) → order-one entries, `1`; on the RMSNorm gains (constant ones) → `const Θ(1)`. R1
  "gain = 1" and "Gain initialization is deterministic with value one and standard deviation zero"; R3 "0, init to 1" → both
  `const Θ(1)`.
- R2 shape `tok.weight n256 x f50304` is width × vocab (transposed from the stored vocab × width). SOAP is transpose-symmetric,
  so no conversion.
- R1's and R3's `wq`/`wk` init: R1 "(−1/2,0), optional", R3 "Default (−1/2,0) is fine" → `n^-1/2`, matching R2.
- R1 and R3 lr/ε/λ for `wq`/`wk`: "irrelevant" (R1 ε "irrelevant, use positive"; R3 "Irrelevant", with "positive ε if zero
  gradients are passed through the optimizer") → `irrelevant (zero gradient)`.
- β for `wq`/`wk`: R1's table preamble says "Both β1 and β2 have pair (0,0) throughout" (read `1` for every row, table over
  prose) although R1's prose says the q/k "optimizer settings are irrelevant to the loss". R3 says "For every active tensor,
  β1 … (0,0)" and "Query and key optimizer settings are immaterial" → `irrelevant (zero gradient)` for q/k. This produces the
  8-cell extraction DIFF #2; on substance R1 and R3 agree (q/k settings irrelevant, no β scaling anywhere).
- R1/R3 give "pairs (p, q) relative to n = 256, L = 1"; R2 gives absolute monomials. Same exponents.
- R2's ε values in its gauge (μ = 1): interior SOAP matrices n^-1/2 L^-1 (Table 1) / L^-1 (Table 2), exits n^-1/2 / 1. These
  equal R1/R3 after converting their exit ε by × L, so ε agrees on every active row.

## Not convertible / not comparable

- None. Every cell mapped. The only non-value cells are R1's and R3's `irrelevant (zero gradient)` entries for `wq`/`wk`,
  scored as DIFF against R2's values (substantive #1) and, for β, R3 against R1/R2 (extraction #2).
- Remarks outside the cells (R1 and R3: Table 1's spread unattainable at a refresh with zero-initialised statistics; the
  free ε/λ ratios; R3's ε ≍ ‖G‖_F alternative; R3's η ≍ δ(S^-1/2 + ε/F) sum-of-powers rule) are recorded in the cells file
  as context, not scored. R2's `stated:` lists are assumptions, not cells.
