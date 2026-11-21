# P190 w5-dsmoe-sgd blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | astra | `results/pro_answers/P190-w5-dsmoe-sgd-astra.txt` |
| R2 | sol | `results/pro_answers/P190-w5-dsmoe-sgd-sol.txt` |
| R3 | engine | `results/pro_answers/P190-w5-dsmoe-sgd-engine.txt` |

## Conversions applied

- **R1 (astra):** residual-branch multiplier b = 1/L on the attention output and on the whole MoE output (routed + shared).
  Converted only the exit tensors `attn.wo.weight`, `moe.w_down`, `moe.shared_down.weight`: σ × L^-1, η × L^-2, λ × L²
  (heavy-ball SGD, W = b W_B; argument in `P190_w5-dsmoe-sgd_cells.md` rule 1). Raw (n^-1/2, L, L^-1) → (n^-1/2 L^-1,
  L^-1, L). Pairs (p, q) over (n/64)^p L^q rewritten as monomials. No other row changed.
- **R2 (sol):** the same multiplier, placement and conversion as R1 (its α = 1/L; "apply the multiplier to the attention
  output ... and to the combined routed-plus-shared MoE output"). Same three rows, same raw and canonical values.
- **R3 (engine):** none. Gauge `mup`, every multiplier 1; depth already in the exit tensors (init L^-1 n^-1/2, lr L^-1,
  wd L). `eps` "-" → N/A; `1-beta2` "1" → N/A (rule 3; SGD has no β2).
- Numerical check of rule 1 (float64, n = 64, L = 3, 20 heavy-ball steps with decay, source model
  `C:/blind/p190-models/moe.py`): `C:/blind/p190-normaliser-w5-dsmoe-sgd/check_reparam.py` max relative parameter
  difference 1.3e-15; negative control `check_reparam_negctl.py` (η = b η_B) 0.18.

## Extraction ambiguities and readings

- R3's init `1` on `tok.weight` is a random tensor (source `nn.Embedding`, N(0, 1)): read as order-one entries, `1`,
  matching R1/R2's `(0,0)` with "keep the source initialization for the embedding". R3's init `1` on `attn_norm`,
  `moe_norm`, `norm` (constant-init RMSNorm gains): read as `const Θ(1)`, matching R1/R2's "Ones" / "deterministic ones,
  std 0".
- R3 prints only `blocks.0.*` (base depth 1, block structure read as one repeated block); R1/R2 give `blocks.*`. Read
  as every block index having R3's `blocks.0` value.
- R2's table has no μ column; its text says every parameter has μ = 1 (exponent (0,0)) besides the 1/L branch multiplier.
- R1 groups rows (`wq`/`wk`, `wv`/`wo`, the three expert tensors, the three shared tensors, the two block gains);
  expanded to per-parameter rows. Its `wo` sits in the group with `wv` but is a branch exit: converted by rule 1 (its
  `wv` is not).
- `out.weight` and `router.weight` init: R1 "multiply the source initializer by √(64/n)" (source n^-1/2 → n^-1);
  R2 "multiply it by 64/n" applied to the std chosen at n = 64, exponent n^-1. Both = R3's n^-1.
- Router lr, table vs prose: R1 and R2 tables give n^-1 L; both prose sections discuss a first-step rate n^-1/2 L
  (R2 as an optional step-dependent schedule with decay n^1/2 L^-1 then n L^-1; R1 as incompatible with a single fixed
  rate). The prose is not a correction of the table: tables used. Recorded as DIFF-list item 2 (scope).
- Weight decay: R1 and R2 say feature-update stability alone does not fix the decay (R2: the shrinkage constant is
  undetermined) and choose ηλ fixed; both give exponents, so recorded as given. A zero reference decay stays zero (both).
- Momentum: all three keep β = 0.9 fixed; recorded in `1-β1`. R1/R2 assume momentum starts at zero (R1: "or at a
  compatibly scaled state"), which rule 1's M_B = b M needs.
- R3's assumption list (its `stated:` entries) and R1/R2's assumption lists are not cells and were not compared.

## Not convertible / not comparable

None. Every cell of all three answers mapped to the canonical gauge; no cell differs after conversion.
