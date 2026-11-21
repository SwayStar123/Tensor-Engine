# P180 w4 (Llama, Adafactor) blind scoring: mapping and extraction notes (not for the blind referee)

## Mapping

| label | source | file |
|---|---|---|
| R1 | engine | `results/pro_answers/P180-w4-llama-adafactor-engine.txt` |
| R2 | astra | `results/pro_answers/P180-w4-llama-adafactor-astra.txt` |
| R3 | sol | `results/pro_answers/P180-w4-llama-adafactor-sol.txt` |

## Conversions applied

- **R1 (engine):** none. μ = 1 everywhere, no residual multiplier; its eps column is Adafactor's ε1 in squared-gradient
  units (out.weight ε 1 with O(1) gradient, tok n^-2 with n^-1 gradient), the question's convention; wd = −(lr exponent),
  i.e. ηλ fixed. Axis names rewritten width → n, depth → L.
- **R2 (astra):** L^-1 multiplier on each residual branch output (both tables). Converted only `blocks.*.mixer.wo.weight`
  and `blocks.*.mlp.w2.weight`: σ × L^-1, η × L^-1, ε1 × L², λ × L, μ → 1. Exact reparametrisation W = L^-1 W^B (argument
  in the cells file). Raw (n^-1/2, n^-1, n^-2 L^-2, n) → (n^-1/2 L^-1, n^-1 L^-1, n^-2, n L). ε1 already in squared-gradient
  units ("preserves the optimizer floor relative to the squared gradient"); no ε conversion.
- **R3 (sol):** the same branch multiplier and the same conversion of the same two rows. ε1 already ∝ s² ("taking
  ε1 ≍ s²"); no ε conversion.
- **Numerical check** of the reparametrisation (allowed scratch dir): `C:/blind/p180-normaliser-w4-llama-adafactor/check_branch_map.py`,
  the source model from `C:/blind/p180-models/llama.py` (identical to the question's source), n = 256, L = 3, vocab 512,
  float64, 4 steps, both variants implemented from the question's update rules. Max relative parameter mismatch
  2.34e-13 (Table 1) and 2.36e-15 (Table 2) with parameters moving up to 5e-2 / 1.1e-1. A first run with the ε1 map
  inverted (ε1^B = L² ε1 instead of L^-2 ε1) gave a 0.31 mismatch: the ε1 conversion is load-bearing.

## Extraction ambiguities and readings

- R1 prints only `blocks.0.*` (base depth 1); read as `blocks.*` (its depth exponents are the per-block rule). R2 and R3
  give `blocks.*` wildcards. No source distinguishes an index, so no row was split.
- R1's two tables are labelled `AF_ENTRY (adafactor_unfactored ...)` and `AF_NOCLIP (adafactor_unclipped ...)`. Read as
  Table 1 and Table 2: the first table's assumption list has "update clipping changes no exponent", the second's has
  "factored second moment tracks g^2", matching the question's clipped-unfactored and factored-unclipped variants. R1's
  output has no "--- optimizer per parameter" block; each table is one optimizer on every parameter, as the question
  assigns. R1's two tables are identical cell for cell.
- R1 init "1": for `tok.weight` (a random nn.Embedding, N(0,1)) read as order-one random entries, exponent 0 → `1`; for
  the three RMSNorm gains read as a deterministic order-one init → `const Θ(1)`. R2/R3 give tok (0,0) and the gains
  "exactly zero std, gain starts at 1" / "zero, initialize to one" → same readings.
- R2's Table 2 `norm.weight` row has seven cells for six columns (an extra `(0,0)` between μ and ε1, shifting ε1 into the
  λ column). R2's next paragraph restates the row explicitly "for clarity": zero init std with gain 1, μ (0,0), η (0,0),
  ε1 (−2,0), λ (0,0), the same as Table 1. Used the restatement (an explicit correction). No DIFF results.
- `out.weight` init: R2 "σ_out(n) = σ_out(256)·256/n"; R3 "multiply the source's sampled out.weight by √(256/n)" on top
  of the default std ∝ n^-1/2. Both → n^-1, as R1.
- β: R1 prints 1 for 1-β1 and 1-β2 on every row; R2 "β1 = 0.9 and β2 = 0.95 stay fixed ... momentum introduces no
  additional exponent"; R3 "both have exponents (0,0) for every tensor; neither optimizer has an additional momentum
  coefficient". All `1`.
- R2/R3 present ε1 and λ as preservation choices (relative floor, per-step shrink), not forced by stability; R3 gives an
  alternative η ∝ a√(1 + ε1/s²) for an independently chosen floor. Recorded as qualifications in the cells file, not as
  cells.
- R1's `stated:` lists (e.g. "update clipping changes no exponent", "factored second moment tracks g^2", readout
  coherence for generic constants) are assumptions, not cells; paraphrased neutrally in the cells file where R2/R3 make
  the same point.

## Not convertible / not comparable

None. No Muon-type update in this question (no normaliser ε). Every cell of every source mapped to the canonical gauge;
all 192 cells (2 tables × 8 quantities × 12 rows) AGREE.
