# P180 w4-llama-bd-muon blind scoring: mapping and extraction notes (not for the blind referee)

## Mapping

| label | source | file |
|---|---|---|
| R1 | astra | `results/pro_answers/P180-w4-llama-bd-muon-astra.txt` |
| R2 | sol | `results/pro_answers/P180-w4-llama-bd-muon-sol.txt` |
| R3 | engine | `results/pro_answers/P180-w4-llama-bd-muon-engine.txt` |

## Conversions applied

- **R1 (astra):** residual-branch multiplier 1/L on both branch exits (Table 1 header). Converted `wo` and `w2` only: σ × L^-1,
  Muon η × L^-1, λ × L; ε "irrelevant" unchanged. Its (n, L) table multiplied by its per-optimizer (B, D) factors (its Table
  2 says the factors multiply the AdamW columns); its crossover constant `a` (A = a s/√D) renamed c. AdamW B, D kept as its
  closed form, written B^1/2 D^-1/2 F, B^-1/2 F, B^1/2 D^-1/2 F^-1 with F = (1 + c²B/D)^1/2 (checked: (B/D)√(D/B + c²) =
  √(B/D)·√(1 + c²B/D), √(1/B + c²/D) = B^-1/2 √(1 + c²B/D), 1/√(D/B + c²) = √(B/D)/√(1 + c²B/D)).
- **R2 (sol):** same 1/L multiplier on both branch exits ("x ← x + (1/L) mixer(...)", "+ (1/L) mlp(...)"). Converted `wo`,
  `w2` only: σ × L^-1, conditional Muon η × L^-1, conditional λ × L, normaliser ε × L (L^-1 B^-1/2 → B^-1/2). Its block-gain
  and interior-matrix values carry over unchanged (identical trajectory).
- **R3 (engine):** none. Already μ = 1 with no branch multiplier (multiplier column all `1`), ε added to √v̂, decoupled
  decay with ηλ the per-step shrink, Muon lr on the question's U. Axis names width/depth/batch/tokens → n/L/B/D.

## Extraction ambiguities and readings

- R3 prints only `blocks.0.*` (base build L = 1; traced over depth 1, 2). Read as the rule for every block index; R1 and R2
  give `blocks.*` wildcards, so no row split.
- R3 init `1` on `tok.weight` (random N(0,1) embedding) read as order-one random entries (`1`); `1` on the RMSNorm gains read
  as a constant order-one init (`const Θ(1)`), matching R1 "init to ones" and R2 "zero std, gain 1".
- R3 prints `1` in the 1-β2 column for the seven Muon rows. Muon has no second moment, so the cell is `N/A` for all three
  (n/c); R3's printed 1-β1 = 1 is read as the fixed Muon momentum.
- R3's Muon lr / eps / wd are whole-cell "undetermined" with one reason (the fixed-momentum normalised update's B, D
  stationary response and integrated covariance are underived). It prints no separate n, L part, so the cells carry no n, L
  exponent for R3. Rewritten neutrally in the cells file. Its "eps" on the Muon rows is the Newton–Schulz normaliser ε.
- R3's AdamW cells are single monomials; its training record shows `regime_change=False`, `mean_noise_ratio=0.5`: no
  crossover factor. Not quoted in the cells file (tool jargon).
- R1's Table 1 gives Muon (n, L) exponents (−1/2, 0) and λ (1/2, 0), with the caveat that it assumes an order-one singular
  value on the trained feature directions; its Table 2 says the Muon B, D factor is undetermined under the entrywise
  convention and gives three conditional rows. Read: n, L determined (under that assumption), B, D undetermined. R1's prose
  also says the literal fixed-K Newton–Schulz gain can acquire a rank-dependent factor, "even the feature gain used in Table
  1"; the table is used, the prose recorded in DIFF #2.
- R2's M_η / M_λ say "undetermined in the joint limit" for the whole tuple; conditional tuples given. Read: whole cell
  undetermined, conditionals recorded in the cell. R2's M_ε gives (0, −1, −1/2, 0) "for the literal iteration", irrelevant
  for an ideal polar factor; recorded as NS value with that qualifier.
- R1's Muon ε is "Irrelevant¹" (footnote: exact polar insensitive; for finite NS use zero with a guard or keep ε ≪ ‖N‖_F; a
  fixed floor can dominate as L grows). Recorded as `NS: irrelevant`; R1 gives no exponent. Classified DIFF (all three
  answered the question's ε item), not n/c.
- R1 Table 2 gives two AdamW rows (noise dominated q ≪ 1, signal dominated q ≫ 1) plus the closed form; R2 states that for
  S ≥ 1 at fixed c the second-moment scale is ≍ gB^-1/2, and gives single monomials. The cells keep R1's closed form, so
  the 15 AdamW η/ε/λ cells are DIFF though R1's q ≪ 1 limit equals R2 and R3. I added the exact identity q² = q_0² S_0/S to
  the conventions as a neutral fact (it is the question's own definitions); no judgement drawn.
- Both R1 and R2 give exact finite-S forms for β (β_0^{S_0/S}) and R2 for λ ((1 − e^{−κ/S})/η); long-run exponents are the
  same monomials, used in the cells.
- `out.weight` init: R1 and R2 both say the source's default (∝ n^-1/2) must become n^-1 (R2: √256/(√3 n), keeping the
  reference constant). R3 gives n^-1.
- Table vs prose: no conflict found in any source beyond the R1 caveat above.

## Not convertible / not comparable

- Nothing was left unconvertible: the only multiplier used (1/L on each branch exit) sits on the output of a single
  bias-free matrix (`wo`, `w2`), so the map is exact.
- Muon 1-β2 (7 cells): N/A, no second moment.
- R3's `stated:` assumption list has no cell counterpart; not compared.
