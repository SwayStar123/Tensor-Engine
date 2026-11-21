# P180-w4-dsmoe-muon blind scoring: mapping and extraction notes (not for the blind referee)

## Mapping

| label | source | file |
|---|---|---|
| R1 | astra | `results/pro_answers/P180-w4-dsmoe-muon-astra.txt` |
| R2 | sol | `results/pro_answers/P180-w4-dsmoe-muon-sol.txt` |
| R3 | engine | `results/pro_answers/P180-w4-dsmoe-muon-engine.txt` |

## Conversions applied

- **R1 (astra):** residual-branch multiplier L^-1 on both branches (MoE: on routed + shared sum). Absorbed exactly into
  `wo`, `w_down` (every member), `shared_down`: σ × L^-1, η × L^-1, Newton–Schulz ε × L, λ × L (argument in
  `P180_w4-dsmoe-muon_cells.md`, rule 1). Raw (−1/2,0)/(−1/2,0)/(0,−1)/(1/2,0) → n^-1/2 L^-1 / n^-1/2 L^-1 / NS 1 / n^1/2 L.
  No other row changed. Grouped rows expanded to one row per parameter.
- **R2 (sol):** identical multiplier and identical conversion, same three roles only.
- **R3 (engine):** none (μ = 1, no branch multiplier, ε added to √v̂, the question's Muon U). Axis names width → n,
  depth → L. Its Muon-row "eps" is the Newton–Schulz normaliser ε, kept raw as `NS:`.

## Extraction readings

- R3 prints only `blocks.0.*` (base build has L = 1); applied as the `blocks.*` rule. Nothing in R1/R2 distinguishes an
  index either.
- R3 init `1` on `attn_norm`, `moe_norm`, `norm.weight` (RMSNorm ones) read as `const Θ(1)`; init `1` on `tok.weight`
  (N(0,1) embedding) read as order-one random entries, exponent 0. R1/R2 "exactly zero std, initialised to ones" →
  `const Θ(1)`; their tok init (0,0) → `1`.
- R3 prints `1` in the 1-β2 column for Muon rows; Muon has no second-moment coefficient, so read as N/A (for all three).
  Its 1-β1 `1` on Muon rows read as momentum 0.95 fixed. R1/R2 "keep Muon momentum at 0.95 and AdamW (0.9, 0.95)" → `1`.
- R3's per-parameter optimizer block matches the question's assignment exactly (10 Muon, 6 AdamW); R1/R2 tables match it too.
- R1/R2 Muon ε (0,−1) read as the Newton–Schulz normaliser ε (their prose: keeps the normalised matrix from shrinking
  before the finite iteration; R1 adds it is irrelevant for an exact polar factor, R1 writes it as "ε ≲ 1/L"). Recorded as
  the tabled value; the upper-bound wording is qualification Q2.
- R1/R2 router ε: table (−1/2,−1) used; both say in prose it matches the init gradient and that the aligned gradient
  grows to L^-1 with no universal monomial. Qualification Q1, not a DIFF (the prose is not a correction of the table).
- R1/R2 λ: table (ηλ fixed) used; prose says weaker or zero decay is also allowed (R2: "leave the decay exponent
  undetermined"). Qualification Q3.
- R3's Q1/Q2/Q4 qualifications are paraphrased from its assumption list ("eps below the trained gradient", "orthogonal
  saturated Newton-Schulz branch", "balanced exposure", "routed member selected every step"); its list does not tie the
  first to the router by name.
- R2 says the RMSNorm numerical stabiliser has exponent (0,0); a module constant, not a parameter, so not a cell.
- Row order follows torch's registration order (a module's own parameters before its submodules'), so `w_gate`, `w_up`,
  `w_down` precede `router.weight`; not executed (no torch in the available interpreter), and order does not affect cells.

## Not convertible / not comparable

None. Every cell of every source mapped to the canonical gauge; all 16 rows × 8 quantities agree.
