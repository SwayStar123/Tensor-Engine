# P180 w4-llama-mini-ademamix blind scoring: mapping and extraction notes (not for the blind referee)

## Mapping

| label | source | file |
|---|---|---|
| R1 | astra | `results/pro_answers/P180-w4-llama-mini-ademamix-astra.txt` |
| R2 | engine | `results/pro_answers/P180-w4-llama-mini-ademamix-engine.txt` |
| R3 | sol | `results/pro_answers/P180-w4-llama-mini-ademamix-sol.txt` |

## Conversions applied

- **R1 (astra) and R3 (sol):** both use a residual-branch multiplier 1/L on each attention and SwiGLU branch output, i.e. on
  the output of `wo` and of `w2` (each is its branch's last op). Converted only those two rows, both tables: σ × L^-1,
  η × L^-1, ε × L (ε added to the root), λ × L. Raw (σ n^-1/2, η n^-1, ε n^-1 L^-1, λ n) → canonical (σ n^-1/2 L^-1,
  η n^-1 L^-1, ε n^-1, λ n L). Exact reparametrisation W = L^-1 W_B (argument in the cells file); checked in float64 by
  `C:/blind/p180-normaliser-w4-llama-mini-ademamix/check.py` (Adam-mini row blocks and AdEMAMix, max deviation 2.7·10^-15).
  Their (p, q) pairs mean (n/256)^p L^q, read as exponents.
- **R2 (engine):** none. Gauge mup, multiplier 1 everywhere, no residual-branch multiplier; ε added to √v̂ (the question's
  convention); ηλ fixed (wd exponents are minus the lr exponents). Axis names width → n, depth → L.

## Extraction ambiguities and readings

- R2 prints only `blocks.0.*` (reference depth L = 1); its exponents carry L, so the rows are read as `blocks.*`. R1/R3 give
  `blocks.*` wildcards. No source distinguishes a block index.
- R2 init "1": for `tok.weight` (a random table, default N(0,1)) read as order-one entries, exponent 0, matching R1/R3 (0, 0);
  for `attn_norm`, `mlp_norm`, `norm` (constant-init gains) read as `const Θ(1)`, matching R1/R3 "Ones".
- R3 Table 2 `blocks.*.mlp.w3.weight` η is written `(-1,-1+1)`; read as (−1, 0) = n^-1. R3 says its Table 2 has the same
  powers as Table 1, where the entry is (−1, 0). Looks like a typo; either reading of "-1+1" as arithmetic gives n^-1.
- R1 groups rows (`wq`+`wk`, `w1`+`w3`, the two block gains); expanded to one row per parameter with the group's values.
- β: R2 tabulates 1−β1 and 1−β2 as `1`; R1 and R3 say all betas (β3 and α too) stay fixed. β3 / α are not a tabulated
  quantity; R2 gives no value, only its "ademamix slow clock" assumption (slow EMA on the first-moment clock).
- Adam-mini blocks: R2's "second-moment blocks are dense" assumption reads its partition as rows (and, for a lookup, the
  columns it reads, i.e. per-token vectors: R2 prints `tok.weight` as n × vocab), which is the question's partition; it notes
  that per-head query/key blocks (Adam-mini paper) are not derived, which does not apply here (the question uses per-row
  blocks). R1 and R3 reason per row / per block. No scope deviation.
- R2's "ademamix slow-moment bound" assumption says the per-entry slow term is uniformly bounded iff β3² < β2, which the
  question's betas violate ("outside that domain nothing is claimed"). R2's Table 2 cells are still given; recorded in the
  cells file's DIFF list item 2 as a qualification, not a cell.
- No source's table and prose disagree. R1 and R3 both mention alternatives (smaller ε, zero decay) in prose but table the
  gradient-tracking ε and fixed ηλ; tables used.

## Not convertible / not comparable

- None. Every cell of both tables converted exactly; 168 / 168 AGREE.
- R2's `stated:` lists have no counterpart format in R1/R3; they are assumptions, not cells.
