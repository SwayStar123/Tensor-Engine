# P180 w4-llama-bd-sgd blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | engine | `results/pro_answers/P180-w4-llama-bd-sgd-engine.txt` |
| R2 | sol | `results/pro_answers/P180-w4-llama-bd-sgd-sol.txt` |
| R3 | astra | `results/pro_answers/P180-w4-llama-bd-sgd-astra.txt` |

## Conversions applied

- **R2 (sol):** residual-branch multiplier 1/L "after its output projection and before the residual addition", i.e. on
  the outputs of `wo` and `w2` (single bias-free matrices). Converted only those two rows: σ × L^-1, η × L^-2, λ × L^2
  (heavy-ball SGD: the update is linear in the gradient, so η picks up the multiplier squared; ηλ unchanged). Exact
  reparametrisation W = L^-1 W_B with zero-started momentum (R2 states the zero start); no other row changes (argument in
  `P180_w4-llama-bd-sgd_cells.md` §Conversion rules 1). Raw R2 `wo`/`w2` rows: σ (−½,0,0,0), η (0,1,2,−3/2), λ
  (0,−1,−1,½) → canonical σ n^-1/2 L^-1, η L^-1 B^2 D^-3/2, λ L B^-1 D^1/2.
- **R3 (astra):** the same multiplier ("multiply each of the two residual branch outputs by 1/L immediately before its
  skip addition"), the same raw tuples for `wo`/`w2`, the same conversion and result. R3 states the zero start.
- **R1 (engine):** none (multiplier 1 on every row; decoupled decay per the brief; no ε for SGD, printed `-`). Axis names
  rewritten: width → n, depth → L, batch → B, tokens → D.

The cells were built by a scratch script from raw per-source tuples, the conversion applied to R2/R3 exits only, then
compared mechanically; it also checks ηλ ∝ B D^-1 in every row of every source (it holds).

## Extraction ambiguities and readings

- R1 prints only `blocks.0.*` (base depth 1; its depth pair is (1, 2)). Read as applying to every block index; no answer
  distinguishes an index, so `blocks.*` wildcards are used throughout.
- R1 init `1`: on `tok.weight` (source init N(0,1), random) read as order-one entries → `1`; on the three RMSNorm gains
  (constant ones) read as `const Θ(1)`. R2 "Exactly zero, gain initialized to +1" and R3 "Zero std, gains initialized
  to 1" → `const Θ(1)`. R2/R3 `tok.weight` (0,0,0,0) → `1`.
- R1 has no "--- optimizer per parameter" block; its single table header is the SGD case (`sgd`), so every row is
  heavy-ball SGD. R2/R3 state heavy-ball SGD on every row.
- R1 prints `B D^-1` in both its `1-beta1` and `1-beta2` columns. `1-beta1` read as the heavy-ball β. `1-beta2` has no
  hyperparameter behind it (one momentum coefficient): n/c, DIFF list item 1 (extraction), following the
  P180_w4-llama-relative precedent. R2's own "Table 2" says 1 − β2 "Irrelevant"; R3 says "Optimizer ε, β1, and β2 are
  irrelevant for every row" while giving "1 − β with powers (0,0,1,−1)" for every tensor: read as Adam's β1/β2 irrelevant
  and the heavy-ball β = (0,0,1,−1) → `1-β1` = `B D^-1`, `1-β2` = N/A.
- R2's "Table 2. Settings shared by every parameter" is not a second optimizer table; it holds R2's μ = 1, residual
  multiplier 1/L, 1 − β, 1 − β2 and ε settings, read into Table 1.
- R2 groups `attn_norm`/`mlp_norm`, `wq`/`wk`/`wv` and `w1`/`w3`/`w2` in single rows (all equal in its multiplier
  gauge); expanded per parameter, then `wo`/`w2` converted. R3 gives one row per parameter.
- `out.weight` init: R2 prose "s_out(256)·256/n", R3 prose "source init × √(256/n)" = 16/(√3 n) (the nn.Linear default
  std is 1/√(3n)); both n^-1, matching both tables and R1.
- R2 and R3 prose: η's B, D powers undetermined without a temporal-noise assumption (alternative under reused noise: R3
  B^5/2 D^-2; R2 only the accumulated noise S^2 σ/√B, from which the same factor follows but R2 does not write it);
  λ fixed by matched run shrinkage, not by stability; exact finite-step β and λ rules; R2 an exact finite-S displacement
  formula. Tables give monomials and the prose is conditional, not a correction, so tables used; recorded as qualifiers
  in the cells file. R1 gives monomials only; its `training:` line records a mean-gradient scale D^-1/2 and Gaussian
  innovations, read as fresh step noise (not a cell).
- R1's `stated:` list is assumptions, not cells; not compared.

## Not convertible / not comparable

- `1-β2`, 12 cells: n/c (heavy-ball SGD has no second coefficient; R1 printed `B D^-1`, R2/R3 N/A).
- Nothing else. Every other cell of every answer mapped to the canonical gauge; 84/84 comparable cells AGREE over 7
  quantities × 12 rows (the update column included), 0 DIFF.
