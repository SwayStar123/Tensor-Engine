# P180 w4-llama-relative blind scoring: mapping and extraction notes (not for the blind referee)

## Mapping

| label | source | file |
|---|---|---|
| R1 | sol | `results/pro_answers/P180-w4-llama-relative-sol.txt` |
| R2 | astra | `results/pro_answers/P180-w4-llama-relative-astra.txt` |
| R3 | engine | `results/pro_answers/P180-w4-llama-relative-engine.txt` |

## Conversions applied

- **R1 (sol) and R2 (astra):** both use a residual multiplier 1/L on the mixer and mlp outputs (R2 calls it CompleteP depth
  scaling), μ = 1 on every parameter. Each sits on the output of a single bias-free matrix (`wo`, `w2`), so the map
  W = L^-1 W' is exact. Under the trust-ratio updates (LAMB, LARS) it changes only σ × L^-1 and LAMB ε × L for `wo` and
  `w2`; η and λ are invariant (the step is relative to RMS(W), which scales with W). Argument in `P180_w4-llama-relative_cells.md`
  §Conversion rules 1; numerically checked (exact to 4e-16, both optimizers) by
  `C:/blind/p180-normaliser-w4-llama-relative/check_equiv.py`. Result: `wo`/`w2` σ n^-1/2 L^-1, ε n^-1, η n^-1/2, λ n^1/2.
- **R3 (engine):** none. μ = 1, no branch multiplier, ε added to √v̂ and λ decoupled with ηλ the per-step shrink (the
  question's conventions, per the brief). Axis names rewritten (width → n, depth → L).
- No ε-convention conversion for anyone (all three add ε to √v̂). No shape-factor conversion (no Muon in this question).

## Extraction ambiguities and readings

- R3 prints rows for `blocks.0.*` only (base depth 1; the depth axis was traced at 1 and 2 with depth read from the stack
  structure). Read as applying to every block index → `blocks.*`. R1/R2 give `blocks.*` wildcards (R2 groups several
  parameters per line; expanded).
- R3 init `1`: on `tok.weight` (random N(0, 1) entries, the source default) read as order-one random entries, exponent 0
  (R1/R2 `(0,0)`, "keep the source's embedding init"); on the RMSNorm gains read as the deterministic ones init,
  `const Θ(1)` (R1/R2 "ones", std exactly 0).
- All three change `out.weight` init to σ ∝ n^-1 (source default is n^-1/2); all keep the `nn.Linear` default
  (∝ fan_in^-1/2) for block matrices. R3's `wo`/`w2` init L^-1 n^-1/2 equals R1/R2's converted value.
- R3's LAMB `1-beta1`/`1-beta2` = `1` read as fixed betas. In the LARS table R3's `1-beta1` is the heavy-ball β (fixed); its
  `1-beta2` column has no LARS counterpart: recorded as n/c (DIFF list item 2, extraction), not a disagreement.
  R3's LARS eps `-`, R1/R2 "None" → N/A.
- R3's λ = n^-1/2 on block matrices is taken at face value as λ in `W ← (1 − ηλ) W` (brief: the engine's wd is in the
  question's convention). So ηλ ∝ n^-1 for R3 versus fixed for R1/R2: the one substantive DIFF. I did not read engine code
  to check whether this column is λ or something else; if it were the product ηλ, the DIFF would change (R3's ηλ ∝ n^-1/2
  would still differ from R1/R2's n^0), so the DIFF stands either way, only its size would change.
- R3's reason for λ: none in the table; its `stated:` list includes "relative step weight scale" (weight keeps its init's
  scale while training; a step proportional to ‖W‖ and decay both scale with ‖W‖², so no radius is restoring), quoted
  neutrally in the DIFF list.
- R1 and R2 prose both say maximal update alone leaves ε and decay undetermined (R1: "permits smaller decay, including
  zero"; R2: "a reference decay of zero stays zero"), while their tables give gradient-tracking ε and ηλ-fixed λ. Table
  values used; prose recorded in the cells file as qualifiers.
- R1's QK-scale remark: with a different raw scale of Q/K projections the `wq`/`wk` ε becomes r_L/[n √(s_q² + ε_RMS)] (possibly
  non-monomial); its table uses order-one raw projections (σ n^-1/2), the same as R2 and R3. Table used.
- R3 ε pattern (n^-1 L^-1 on branch interiors and pre-norm gains, n^-1 on `wo`/`w2`, n^-1 on embedding and final gain, 1 on
  readout) coincides exactly with R1/R2 after the L-conversion of the exit matrices.

## Not convertible / not comparable

- Nothing was left unconvertible.
- Table 2 `1-β2` (12 cells): n/c, LARS has no second coefficient.
- R3's `stated:` lists are assumptions, not cells; not compared.
