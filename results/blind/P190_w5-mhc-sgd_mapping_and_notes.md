# P190 w5-mhc-sgd blind scoring: mapping and extraction notes (not for the blind referee)

## Mapping

| label | source | file |
|---|---|---|
| R1 | astra | `results/pro_answers/P190-w5-mhc-sgd-astra.txt` |
| R2 | sol | `results/pro_answers/P190-w5-mhc-sgd-sol.txt` |
| R3 | engine | `results/pro_answers/P190-w5-mhc-sgd-engine.txt` |

## Conversions applied

- **R1 (astra), R2 (sol):** both use a 1/L multiplier on the whole sublayer increment, X⁺ = X + (S(X) − X)/L (skip
  becomes (1 − 1/L) I + B/L). Not exactly convertible (proof in `P190_w5-mhc-sgd_cells.md` rule 1: every Sinkhorn
  output has Σ_k (1/colsum_k − 1) ≥ 4ε, the modified mixing ≈ 4ε/L at near-uniform logits; checked numerically under
  `C:/blind/p190-normaliser-w5-mhc-sgd/check.py`). Applied: n-exponents compared (the forwards coincide at L = 1, values
  are monomials); every L-exponent marked n/c against R3; R1 vs R2 L-exponents compared (equal in every cell).
  Otherwise only notation: (a, b) pairs → `n^a L^b`; "std zero, value …" → `const Θ(1)`; zero vectors → `0`.
  The exact part (the 1/L on C·F absorbed into `wo` / `w2`: σ × L^-1, η × L^-2, λ × L²) is shown in the cells file as
  a partial map, not applied; it would give R3's `wo` / `w2` values, but the skip still differs.
- **R3 (engine):** none (gauge μ = 1, no residual multiplier, SGD has no ε, ηλ fixed). Axis names rewritten
  (width → n, depth → L; monomial order n first). Its Sinkhorn-ε-over-depth assumption (stated list: "the numeric eps
  has scale L^-1", "eps * (composed depth) fixed", the `4 exp(8H) L eps <= eta` leakage bound) is recorded as DIFF #1
  in neutral words, not converted (a model constant, not a multiplier).

## Extraction ambiguities and readings

- R3 prints only `blocks.0.*` (its base build has L = 1); read as the `blocks.*` rule. R1 and R2 use `*` wildcards and
  brace groups (`w{q,k,v,o}`, `{attn,mlp}`, `alpha_{pre,post,res}`, `base_{pre,post,res}`); expanded to 29 rows.
- R3 init `1`: embed (random, nn.Embedding N(0,1)) → order-one entries `1`; `alpha_*`, `collapse.alpha` (value 0.01)
  and the RMSNorm weights → `const Θ(1)`. Init `0` for every `base_*` / `collapse.base` → zero (source default).
- R3 `eps` `-` → N/A. R3 `1-beta1` = 1 read as the heavy-ball momentum coefficient (the only β of this update);
  R3 `1-beta2` = 1 printed for an update with no β2 → recorded raw, n/c (DIFF #4, convention).
- R3's file has no "optimizer per parameter" block; its single table header is `SGD (sgd, gauge mup)`, read as SGD +
  heavy-ball on every parameter, matching the question. R1, R2 put every row on heavy-ball SGD.
- R1 table has no μ column; its text says μ = 1 (exponents (0, 0)) for every row. R1 bases "Deterministic, as below":
  `base_pre`, `base_res` zero; `base_post`, `collapse.base` distinct fixed entries (example (−0.6, −0.2, 0.2, 0.6)),
  stated as beyond the source defaults.
- R2 bases: `base_pre` zero vector; `base_post`, `base_res`, `collapse.base` "deterministic asymmetric O(1)".
- R1's "Table 2" is a multipliers / undetermined table (whole-increment multiplier, effective mixing, decay and
  prefactors undetermined), not a second optimizer; recorded in rule 1 and the conventions, not as cells.
- Decay: all three keep ηλ at the reference value. R1 and R2 state decay is not determined by stability (zero decay
  valid); recorded as their λ cells = −(η exponent), as in their tables.
- R2 prose: "For the literal skip rule, I cannot derive transferable depth exponents" — in the canonical (literal)
  forward its L-exponents are therefore undetermined by its own statement; cells kept as n/c with the raw values.
- R1 prose: with 1/L only on C·F the stream RMS bound tends to zero; a small fixed ε only delays it. R1 does not give
  literal-skip exponents either.
- R1 and R2 both caveat first-step updates (head and coefficient contractions O(n^-1/2) at init, null directions,
  degenerate data such as a single repeated token). Assumptions, not cells.
- R3's stated / unresolved lists are assumptions, not cells; only the Sinkhorn-ε and the uniform-init-mixing items are
  quoted (neutrally) because they bear on DIFF #1 and #2.

## Not convertible / not comparable

- Every L-exponent of R1 and R2 (29 rows × init, μ, η, λ, 1−β = 145 cells) against R3: n/c (whole-increment
  multiplier). 20 of them also differ numerically: `wo`, `w2` (init, η, λ), `alpha_pre`, `base_pre` in both
  sublayers (η, λ), `collapse.fn`, `collapse.alpha`, `collapse.base` (η, λ).
- 1−β2 (29 cells): no β2 in the update; R3 prints 1, R1/R2 N/A.
