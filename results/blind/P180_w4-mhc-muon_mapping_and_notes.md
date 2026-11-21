# P180 w4-mhc-muon blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | sol | `results/pro_answers/P180-w4-mhc-muon-sol.txt` |
| R2 | astra | `results/pro_answers/P180-w4-mhc-muon-astra.txt` |
| R3 | engine | `results/pro_answers/P180-w4-mhc-muon-engine.txt` |

## Conversions applied

No value was converted for any source.

- **ε convention:** all three add ε to √v̂ (sol and astra size ε at the gradient-entry scale, e.g. head ε = 1, final gain
  n^-1; engine per its format). No halving or doubling.
- **Muon step:** all three's lr multiplies the question's 0.2·√max(fan_out, fan_in)·polar(D); no shape factor converted.
- **Weight decay:** all three keep ηλ fixed (λ = −η exponent in every row, both axes).
- **sol (R1) and astra (R2): residual-sum multiplier not convertible.** Both use the identical sublayer update
  `X + L^-1[(Bᵀ − I)X + C ⊗ F]` with per-parameter μ = 1. The branch part alone (L^-1 on C ⊗ F) would be an exact
  single-matrix reparametrisation of wo / w2; the skip part `(1 − L^-1) I + L^-1 Bᵀ` is not reachable by the source: its
  total column mass exceeds the source's bound Σ B < 4/(1 + ε_S) for every L ≥ 2 (proof in the cells file, rule 4;
  numbers from `C:/blind/p180-normaliser-w4-mhc-muon/check.py`). So their L exponents are kept raw and marked n/c in
  every cell; their n exponents are compared (the forward passes coincide at the reference L = 1 and every cell
  factors as n^a L^b). The informative branch-only map (not applied) sends their wo / w2 rows to σ n^-1/2 L^-1,
  η n^-1/2 L^-1, λ n^1/2 L, NS ε 1: exactly the engine's values for those rows.
- **engine (R3):** none (μ = 1, source forward, ε added to √v̂, question's Muon U). Its Sinkhorn-ε-∝-L^-1 transfer is in its
  `stated:` list (entries "Sinkhorn leakage over depth", "finite Sinkhorn mixing with eps", "positive sinkhorn epsilon
  transfer"); recorded in DIFF #1 in neutral words, not as a cell.

## Extraction ambiguities and readings

- Only one table: the question defines a single recipe (Muon on the seven body matrices, AdamW elsewhere), so the brief's
  Table 1 / Table 2 split collapses to one table with an "update" column. All three used the question's assignment
  (sol per row, astra by its table title and row groups, engine by its optimizer-per-parameter block).
- Row order: `named_parameters()` order, checked by instantiating `C:/blind/p180-models/mhc.py` (each module's own
  parameters `alpha_*`, `base_*` precede its `fn` submodule). The engine prints a different order and only `blocks.0`
  (its base L = 1); its block-0 values are read as the `*` row. No source distinguishes block indices; attention and
  SwiGLU hyper-connection rows are kept separate (equal in all three).
- Engine init "1": read as `const Θ(1)` for `norm.weight`, `blocks.*.{attn,mlp}.norm.weight` (ones) and the `alpha_*`
  gates (`torch.full(0.01)`); as random order-one entries (`1`) for `embed.weight` (nn.Embedding N(0, 1)). sol prints
  0.01 / 1 as deterministic values, astra "deterministic 0.01 / 1 / 0": same readings.
- Engine 1-beta2 printed `1` on Muon rows; Muon has no second moment, so N/A for all three (counted N/A). Its 1-beta1 on
  Muon rows is read as the Muon momentum (fixed), as are sol's and astra's "momentum stays fixed".
- Engine Muon "eps" read as the Newton–Schulz normaliser ε (`NS:`), raw. sol's Optimizer-ε column on Muon rows is its
  ε_Muon (its text: ε_Muon = O(1/L), "a smaller positive value works too"); astra's "t for Frobenius normalization" (its
  text: negligible against ‖D‖_F is irrelevant, a fixed positive ε eventually dominates Θ(1/L)). Both are upper-bound
  readings; recorded as their monomials. n exponents agree (n^0); L n/c.
- sol's † on routing-entry ε (alpha_*, base_*, hc.fn, collapse.*): monomials under its stated sensitivity condition; written
  `(cond.)`. Its general fallback is the gradient-scale expression in its item 5.
- astra's E(P) cells: a rule, not a monomial. Recorded with its generic monomial where it gives one (base_pre, alpha_pre,
  collapse.*); none for base_res, alpha_res; hc.fn is "E(P) across active row groups" with post rows t w^-1/2 and res rows
  smaller. All counted as n DIFF; the reading does not change any status (in every such row the other two already
  differ or astra gives no exponent).
- astra's `embed.weight` ε "w^-1 on active rows" → n^-1 (active rows).
- astra's row groups (`s` = attn and mlp, braces `{wk,wo,wq,wv}`, `{w1,w2,w3}`) expanded per parameter.
- sol bolds the head init n^-1 as a change from the source default; astra and engine give the same n^-1. sol keeps the
  source fan-in init for hc.fn / collapse.fn (DIFF #2); astra changes all three finite-output readouts to n^-1.
- Engine reasons are taken from its `stated:` list only where quoted in the cells file (DIFF #1: Sinkhorn leakage; DIFF
  #2: "readout coherence" names hc.fn, collapse.fn and head). The relations "gate ε = bias ε × n^-1/2" and "hc.fn ε =
  pre-bias ε" in DIFF #3 / #6 are read off the engine's table, not stated by it.

## Not convertible / not comparable

- Every L exponent of sol and astra (all 29 rows, all quantities): different sublayer update for L ≥ 2 (rule 4). Kept raw,
  n/c, sub-classified equal / differ / incomplete.
- astra's E(P) cells without a monomial (base_res, alpha_res in both sublayers; hc.fn as a row-group rule): counted as n
  DIFF, L incomplete.
- NS ε values kept raw in Frobenius units; comparable among the three as given (n^0 in all).
- The engine's `stated:` assumptions have no counterpart format in sol / astra; not part of the cell comparison.
