# P180 w4-moe-raw blind scoring: mapping and extraction notes (not for the blind referee)

## Mapping

| label | source | file |
|---|---|---|
| R1 | astra | `results/pro_answers/P180-w4-moe-raw-astra.txt` |
| R2 | sol | `results/pro_answers/P180-w4-moe-raw-sol.txt` |
| R3 | engine | `results/pro_answers/P180-w4-moe-raw-engine.txt` |

## Conversions applied

- **R1 (astra) and R2 (sol):** both set `MoE.scale = E/4` after the routed sum. Converted only `blocks.0.moe.w_down`:
  W = (E/4) W_B, so σ × E, η × E, ε × E^-1, λ × E^-1 (argument in `P180_w4-moe-raw_cells.md`, rule 1). Raw (σ n^-1/2, η n^-1,
  ε n^-1, λ n) → canonical (σ n^-1/2 E, η n^-1 E, ε n^-1 E^-1, λ n E^-1). Every other row unchanged (identical trajectory).
  Numerical check: `C:/blind/p180-normaliser-w4-moe-raw/check_scale.py` (source model from `C:/blind/p180-models/moe.py`,
  which is byte-identical to the question's source; n = 64, E = 8, float64, 6 AdamW steps, c = 2): `w_down` and `w_up`
  absorption both give max |Δlogits| = 0.0; the `w_gate` control gives 0.82.
- **R3 (engine):** none. Its ε is already added to √v̂, its decay decoupled with ηλ the shrink, its gauge μ = 1 with no
  routed-sum multiplier (`scale` = 1, source forward). Axis names rewritten: `width` → n, `experts` → E; `n^(-1/2)` →
  `n^-1/2`, `experts^(-3/2)` → `E^-3/2`.
- No ε-convention conversion for any source (all three add ε to √v̂).

## Gauge choice and its alternative

The routed-sum multiplier can be absorbed exactly into `w_down` or into `w_up` (both enter the routed output linearly), or
split between them. I chose `w_down` (the tensor whose output the multiplier scales, as for a branch-exit multiplier) and wrote
the `w_up` alternative into the cells file. Under `w_up` the DIFFs on `w_down` σ / η / λ move to `w_up`, and the ε cells read
R1/R2 `w_up` n^-1 E^-1, `w_down` n^-1 (vs R3 n^-1 E^-3/2 on both): the totals stay 82 AGREE / 9 DIFF. This non-uniqueness is a
real symmetry of the μ = 1 source (rescale `w_up` by a, `w_down` by 1/a, with the matching Adam map), not an extraction
ambiguity; the referee should judge the trajectory (routed branch E/4 larger in R1/R2) rather than which tensor carries it.

## Extraction ambiguities and readings

- R3's init "1" on `tok.weight` (a random N(0, 1) embedding) read as order-one entries (`1`); its "1" on the three RMSNorm
  gains read as an order-one deterministic init (`const Θ(1)`), matching R1's "Ones" and R2's "Deterministic ones".
- R1/R2's `tok.weight` init (0, 0) read as `1` (the source N(0, 1) init kept).
- R3's router init `min(experts^(1/2) n^-1, n^(-1/2))` kept as a min of two monomials (relative to the base n = 64, E = 4):
  E^1/2 n^-1 while E/4 ≤ n/64, else n^-1/2. R1/R2's "(−1, 0), bounded uniform" read as σ n^-1 (R2: source init × √(64/n),
  entries bounded by 8/n; R1: keep PyTorch's uniform law at its n = 64 std).
- R1/R2 `out.weight` init (−1, 0) and R3 `n^-1`: AGREE (all three change the source's n^-1/2 default).
- Router ε: R1's table gives (−1/2, −1) (the unselected-row first-step gradient) and its prose names n^-1/2 as "another valid
  choice"; R2's table gives (−1/2, 0) and its prose names n^-1/2 / E as the denominator-only alternative. Tables used (the
  prose is an alternative, not a correction). R3 gives `experts^(-3/2) n^(-1/2)`.
- Betas: R1 "use β1 = 0.9, β2 = 0.95 throughout", R2 (0, 0), R3 `1` → `1` everywhere.
- Decay: all three keep ηλ fixed; R1 and R2 add that zero decay is admissible and the maximal-update criterion leaves λ
  undetermined within stable shrinkage. Recorded in the cells file as a non-cell note.
- R3's file has no per-parameter optimizer block (single AdamW table); all its rows read as AdamW, as the question assigns.
- Row order follows `named_parameters()` (MoE's own `w_gate`, `w_up`, `w_down` before the `router` submodule); R3 prints the
  router first. Depth is 1, so no block wildcards.
- R3's reasons exist only in its assumption list; in the DIFF list I quoted, neutrally, the two relevant items (balanced
  selection with probability k/E per token, giving each expert's gradient an exposure k/E) and otherwise wrote "no reason
  specific to this cell". I did not paraphrase its other assumption entries.

## Not convertible / not comparable

None. Every cell of every source mapped to the canonical gauge (the one multiplier, on the routed sum, is on a linear function of
a single tensor and was converted exactly).
