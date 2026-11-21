# P180 w4-finegrained blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | sol | `results/pro_answers/P180-w4-finegrained-sol.txt` |
| R2 | astra | `results/pro_answers/P180-w4-finegrained-astra.txt` |
| R3 | engine | `results/pro_answers/P180-w4-finegrained-engine.txt` |

## Conversions applied

- **R1 (sol):** `moe.scale = √G` on the routed sum (its main recipe, not an alternative). Converted only
  `blocks.0.moe.w_down`: σ × G^1/2, η × G^1/2, ε × G^-1/2 (ε outside the root), λ × G^-1/2. Raw (−1/2, 1/2), (−1, 1/2),
  (−1, −1/2), (1, −1/2) → canonical n^-1/2 G, n^-1 G, n^-1 G^-1, n G^-1. Exact reparametrisation W_c = √G W_s (argument in
  the cells file, rule 1); no other row changes. Numerical check: `C:/blind/p180-normaliser-w4-finegrained/check_gauge.py`
  (float64, n = 64, G = 2, 20 AdamW steps): converted run matches the canonical run to 6e-16 on w_down and 4e-16 on every
  other parameter, loss equal to 12 digits; negative control (no η/ε/λ conversion) differs by 2e-2 on w_down.
- **R2 (astra):** none on its primary Table 1 ("for the model as written", scale = 1), used for the cells. Its Table 2
  (`self.scale ∝ √G`, "if the initial routed branch must have order-one RMS"), converted by the same rule (w_down raw
  (−1/2, 1/2), (−1, 1/2), (−1, −1/2), (1, −1/2), identical to R1's raw row; router and gate/up rows as R1), equals R1's
  canonical values on every cell. Not entered as cells; mentioned in DIFF 2, 4, 5.
- **R3 (engine):** none. ε already added to √v̂; decoupled ηλ; no multipliers (all `1`); no Muon / non-Adam update.
  Axis names rewritten: `width` → n, `granularity` → G.

## Extraction ambiguities and readings

- R3 init `1` on `tok.weight` (random, source N(0, 1)): read as order-one entries, `1`. On the three RMSNorm gains: read as
  a deterministic constant init, `const Θ(1)`. R1 ("Gain 1, std 0") and R2 ("exactly zero std, initialized to ones") match.
- R3 minimum / maximum entries (router σ, w_down η, w_down λ): kept raw in the cells; on G ≤ n each is of the order of the
  other answers' monomial (ratio (G/n)^±1/2), marked `AGREE (on G ≤ n)`. If R3's terms are both normalised to 1 at the
  base (n = 64, G = 1), they cross at G = n/64 rather than G = n, so for n/64 < G ≤ n the other term is the literal
  minimum / maximum; the two terms then differ by at most the constant 64^1/2, so the order in n and G is unchanged.
- R3's asterisk on most rows ("per-axis product kept or built share bounded: maximality is not checked") is a qualifier,
  not a cell; not carried into the cells file (it would identify the source). Its `stated:` list is assumptions only; the
  two items quoted neutrally in the cells file are "balanced exposure" (k/N token share per expert) and "aligned members"
  (coherent sum over active blocks).
- R3 prints the router row before w_gate/w_up/w_down; the cells use the true `named_parameters()` order (MoE's own
  parameters before its submodules: verified with the model file).
- R1's starred routed entries use the rounded hidden width h = ⌊n/G⌋ with σ_down ∝ h^-1/2, η_down ∝ (h√k)^-1,
  λ_down ∝ h√k, ε_gate,up ∝ (nkh)^-1/2; with h = n/G, k = 2G these give exactly the table's exponents. Read as the table.
- R1's λ column "applies when retaining nonzero decoupled decay"; R2: "a reference decay of zero stays zero". Both ηλ
  fixed; recorded as the table values.
- R1 and R2 give a single statement "β1 = 0.9, β2 = 0.95 ... exponent (0, 0)" / "keep β1, β2 for every row": `1` on every
  row for 1−β1 and 1−β2. R3 prints `1` per row.
- R1 and R2 both say their ε is the first-step / init gradient scale and that no universal static ε tracks the trained
  gradient (router, gate/up). Table values used; prose recorded in the DIFF list as a qualification, not a correction.
- R1 prose and table agree (router σ ∝ √G/n, readout σ ∝ 1/n, scale √G). R2 prose and Table 1 agree.

## Not convertible / not comparable

- None. Every cell of every answer mapped to the canonical gauge; no `n/c` cells.
