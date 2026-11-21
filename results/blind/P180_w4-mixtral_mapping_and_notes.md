# P180 w4-mixtral blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | sol | `results/pro_answers/P180-w4-mixtral-sol.txt` |
| R2 | astra | `results/pro_answers/P180-w4-mixtral-astra.txt` |
| R3 | engine | `results/pro_answers/P180-w4-mixtral-engine.txt` |

## Conversions applied

- **R1 (sol):** 1/L multiplier on each attention and MoE branch before the residual add, μ = 1 per parameter. Converted
  only `blocks.*.attn.wo.weight` and `blocks.*.moe.w_down` (the single tensors whose outputs carry the multiplier; the
  MoE output is linear in `w_down` and its selection does not depend on it): σ × L^-1, η × L^-1, ε × L (ε outside the
  root), λ × L. Raw (σ n^-1/2, η n^-1, ε n^-1 L^-1, λ n) → canonical (σ n^-1/2 L^-1, η n^-1 L^-1, ε n^-1, λ n L). No other
  row changes (argument in `P180_w4-mixtral_cells.md`, rule 1).
- **R2 (astra):** identical branch multiplier and identical conversion, same two rows, same raw and canonical values.
- **R3 (engine):** none (μ = 1, no branch multiplier, ε added to √v̂, decoupled ηλ decay, axes width → n, depth → L).

No ε convention conversion for anyone: all three put ε outside the root at the gradient scale.

## Extraction ambiguities and readings

- R3 prints only `blocks.0.*` (base depth 1, so one block exists at the base build); read as applying to every block
  index, consistent with its structural depth reading. R1 and R2 use `blocks.*`. No index split needed.
- R3's init `1` on `tok.weight` (random N(0, 1) embedding) read as order-one random entries (exponent 0), matching R1/R2's
  σ (0, 0). Its init `1` on `attn_norm`, `moe_norm`, `norm` read as a deterministic constant-one gain (`const Θ(1)`),
  matching R1/R2's "deterministic 1, std 0" / "exactly zero, gain initialized to 1".
- R3's `wd` column read as λ with ηλ the per-step shrink (as the brief states); its values are −(lr exponent) everywhere,
  matching R1/R2's "λ ∝ 1/η".
- R3's file has no "--- optimizer per parameter" block; its header `=== ADAMW` covers every row. Update column: AdamW for
  all three on every row.
- R2 groups `wq`/`wk` and `wv`/`wo` and `w_gate`/`w_up` in shared rows; expanded to one row per parameter. The conversion
  applies to `wo` only within its shared row.
- R1 and R2 give β powers (0, 0) once for every row; recorded `1` per row.
- R1 and R2 both say the router and `out.weight` init should change from the source default (n^-1/2) to n^-1. R3 gives
  n^-1 for both without commenting on the source default. All three, in canonical gauge, also put L^-1 on the `wo` /
  `w_down` init (for R1 and R2 via the branch multiplier), which differs from the source default.
- Table/prose consistency: R1's and R2's prose (router ε as the init gradient scale n^-1/2 L^-1, branch factor 1/L on
  interior gradients) agrees with their tables. No table/prose conflict found.
- Row order follows `named_parameters()` (a module's own parameters precede its submodules', so `w_gate`, `w_up`,
  `w_down` precede `router.weight`); from PyTorch semantics, not run (torch is not installed for the local Python).

## Not convertible / not comparable

None. Every cell of every answer mapped to the canonical gauge. Result: 91/91 value cells and 13/13 update cells AGREE;
the DIFF list is empty.

R3's assumption list (its `stated:` entries) has no cell counterpart; summarised neutrally only where it qualifies an
agreeing cell (router ε, routed exposure).
