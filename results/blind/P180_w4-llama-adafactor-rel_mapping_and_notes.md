# P180 w4 (Llama, relative-step Adafactor) blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | sol | `results/pro_answers/P180-w4-llama-adafactor-rel-sol.txt` |
| R2 | engine | `results/pro_answers/P180-w4-llama-adafactor-rel-engine.txt` |
| R3 | astra | `results/pro_answers/P180-w4-llama-adafactor-rel-astra.txt` |

## Conversions applied

- **R1 (sol):** residual multiplier 1/L on both branch exits (`x + F(x)/L`; the branches end in `wo` and `w2`). Converted only
  `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight`: σ × L^-1, ε1 × L², η and λ unchanged (the relative step size is
  invariant under W = L^-1 W_B because RMS(W) scales with W). Raw (σ (-1/2,0), η (-1/2,0), ε1 (-2,-2), λ (1/2,0)) →
  canonical (σ n^-1/2 L^-1, η n^-1/2, ε1 n^-2, λ n^1/2). Argument and numerical check in `P180_w4-llama-adafactor-rel_cells.md`
  §Conversion rules 1 (script `C:/blind/p180-normaliser-w4-llama-adafactor-rel/check_af.py`: 1.7e-16 with the L² ε1 factor;
  negative control `check_af_neg.py` without it: 9e-2).
- **R3 (astra):** the same 1/L multiplier on the same two exits, same conversion, same canonical values.
- **R2 (engine):** none. μ = 1, no branch multiplier; its eps is the question's ε1 added to G² (values are squared gradient
  scales: readout 1, embedding n^-2), so no ε conversion; its lr is the relative η multiplying U = RMS(W)·Q'; its wd is
  decoupled λ with ηλ the per-step shrink (per the brief). Axis names width → n, depth → L.

## Extraction ambiguities and readings

- **R3's `mlp.w2.weight` table row is malformed**: six value cells (`(-1/2,0) | (0,0) | (-1/2,0) | (-2,-2) | (-2,-2) |
  (1/2,0)`) under five columns, i.e. a duplicated ε1 cell. R3's prose immediately after the table explicitly restates the row
  ("the same as mixer.wo.weight: σ=(-1/2,0), μ=(0,0), η=(-1/2,0), ε1=(-2,-2), λ=(1/2,0)"); used that as the correction.
- **R3's prose** says "the ε1 column is the square of the gradient scale in Table 2"; its Table 2 gradient scales (embedding
  n^-1, block gains and block matrices n^-1 L^-1 in its gauge, final gain n^-1, readout 1) square to its ε1 column exactly.
  Consistent; no conflict.
- **R1/R3 gain init** ("Deterministic 1, std 0", "exactly ones") and **R2 gain init `1`** → `const Θ(1)`.
- **R2 `tok.weight` init `1`** is on the randomly initialised embedding (nn.Embedding default N(0,1)) → order-one entries,
  exponent 0; R1/R3 give (0,0) ("keep the source initialization"). AGREE.
- **R2 prints only `blocks.0.*`** (its base build has L = 1); its L-dependence is in the exponents. Read as applying to every
  block index, so the `blocks.*` wildcard is used for all three.
- **R2 has no "optimizer per parameter" block**; its single table is the relative-step Adafactor table for every parameter,
  so the update column is "Adafactor (relative)" for every row. R1/R3 use it on every parameter as the question assigns.
- **β:** R1 gives (0,0) for both coefficients on every row; R3 states β1 = 0.9, β2 = 0.95 with exponents (0,0) on every row;
  R2 prints `1` in both columns. All → `1`.
- **out.weight init:** R1 `σ(n) = σ(256)·256/n`; R3 "multiply a freshly default-initialized out.weight by √(256/n)" (default
  nn.Linear std ∝ n^-1/2, so n^-1 overall, matching its table (-1,0)); R2 n^-1. All n^-1.
- **Weight decay DIFF reading:** with η = n^-1/2 in all three, R1/R3 λ = n^1/2 gives ηλ = 1 (both say so); R2 λ = n^-1/2
  gives ηλ = n^-1. Taken at face value per the brief's statement of R2's wd convention. R2's only nearby text is its stated
  assumption on the relative step weight scale ("A step proportional to ||W|| grows ||W||^2 as decay shrinks it ... so no
  radius is restoring"); paraphrased neutrally in the DIFF list. R2 gives λ = 1 (ηλ = 1) for the embedding, gains and
  readout, where η = 1, matching R1/R3.
- **R1 alternative ε1:** R1 says a positive ε1 = o(g²) also supports the update powers and gives η ≍ η_table·√(1 + ε1/g²) for
  a different floor; R3 says a negligible positive ε1 can be made smaller. Both tables keep ε1 ∝ g². Not a cell; not a DIFF.
- **Zero tuned decay:** R1 and R3 both say a group tuned to zero decay keeps zero. Not a cell.
- Buffers: none in this model besides the RoPE tables computed in `forward`; no answer gives them hyperparameters.

## Not convertible / not comparable

- None. Every cell of every source mapped to the canonical gauge (the only reparametrisation used is a multiplier on a single
  matrix's output, which is exact).
- R2's assumption list (`stated:` entries) has no cell counterpart and is not part of the cell comparison.
