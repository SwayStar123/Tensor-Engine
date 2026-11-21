# P190 w5-auxfree-bd blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | engine | `results/pro_answers/P190-w5-auxfree-bd-engine.txt` |
| R2 | sol | `results/pro_answers/P190-w5-auxfree-bd-sol.txt` |
| R3 | astra | `results/pro_answers/P190-w5-auxfree-bd-astra.txt` |

## Conversions applied

- **R1 (engine):** none. μ = 1 on every row; ε is added to √v̂ (brief), kept raw; λ already with ηλ ∝ B/D. Axis names
  rewritten (width → n, experts → E, batch → B, tokens → D) and monomials reordered n, E, B, D. Single table `ADAMW_BD`, no
  "optimizer per parameter" block (AdamW on every row).
- **R2 (sol):** none. (n, E, B, D) tuples → monomials. Starred E exponents → `E^x (cond.)`.
- **R3 (astra):** none. Table 1's (n, E) pairs multiplied by Table 2's noise-dominated (B, D) column, which Table 2 says
  applies to "every row of Table 1". `u` → `E undetermined`. Mean-dominated column and crossover recorded in the separate
  B, D form table, not in the per-row cells.

No gauge reparametrisation, ε halving/doubling, decay or shape conversion was needed for any source.

## Extraction ambiguities and readings

- R1 init `1`: on `tok.weight` (a random `nn.Embedding`, N(0, 1)) read as order-one random entries → `1`; on the three
  RMSNorm gains read as constant init → `const Θ(1)`. R1 prints no `0` init anywhere.
- R1 router init `min(experts^(1/2) n^-1, n^(-1/2))` kept as the minimum `min(E^1/2 n^-1, n^-1/2)`; the cells file does not
  use the word for this form.
- R1 has no E factor in any training cell of the expert matrices or the router (lr, eps, wd, betas). Its table does print
  E factors where it has them (router init), so the absence is read as E^0, not as a missing column.
- R1 `training:` line (`regime_change=False`, `mean_noise_ratio=0.5`) and its single-monomial cells are read as R1 giving one
  B, D monomial throughout; it gives no mean-dominated form. Recorded as DIFF 4.
- R1 `unresolved: []` and no stated restriction on E/D: recorded as "rules given for the full limit, with no restriction on
  E/D" (DIFF 3). R1's `stated:` entries quoted neutrally only where they bear on a DIFF (readout coherence for the
  router init; balanced exposure k/N and "routed member selected every step" for the E exponents).
- R2 ε of the expert matrices and router carries E^-1/2* (conditional); η and λ carry E^0*. R2's prose: the starred
  exponents are "undetermined in the full limit". Read as conditional values, not as undetermined.
- R2 and R3 both open with "no AdamW scaling gives the requested transfer" over the full limit (E/D → ∞). Recorded as DIFF 3,
  not as a per-cell change: both still tabulate per-row values for the adequately sampled case.
- R2's B, D formulas (Q, η ≍ (Q+ε)√D/(Sσ), λ ≍ 1/(Sη)) substituted with ε ≍ Q and S = D/(32B): η ∝ √(B/D)·√(1 + c²B/D),
  ε ∝ σB^-1/2 √(1 + c²B/D), λ ∝ √(B/D)/√(1 + c²B/D), identical to R3's Table 2 crossover column (R = √(1 + c²B/D)). R2's
  noise-dominated monomials equal its table.
- β: R2 "(0,0,1,−1) for every row" plus the exact form β_ref^(4096/S); R3 "(1,−1) for long memories", (n, E) powers (0, 0),
  exact form 1 − β_{i,0}^(4096/S); R1 `B D^-1`. All → `B D^-1`.
- Router ε n exponent: R2 and R3 both say the table value n^-1/2 is matched to the initial gradient and n^0 would match an
  aligned gradient later; table used (n^-1/2), the qualification listed as a non-DIFF note.
- R3 marks the dense rows' E^0 as conditional on nondegenerate activation/gradient scales as routing changes; R2 and R1
  give E^0 unconditionally. Same value; listed as a qualification, not a DIFF.
- R3 Table 2 λ crossover `√(B/D)/R` "for large S"; recorded with that qualifier.
- Row order follows `named_parameters()` (module `moe`'s own parameters `w_gate`, `w_up`, `w_down` before its submodule
  `router`), not R1's print order.

## Not convertible / not comparable

- Nothing. Every cell of every source mapped to the canonical convention.
- R1's assumption list has no counterpart format in R2/R3; it is not part of the cell comparison.
- The balancing buffer `balance` and γ are not parameters; no source gives them cells.
