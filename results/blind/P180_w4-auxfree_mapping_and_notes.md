# P180 w4-auxfree blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | astra | `results/pro_answers/P180-w4-auxfree-astra.txt` |
| R2 | engine | `results/pro_answers/P180-w4-auxfree-engine.txt` |
| R3 | sol | `results/pro_answers/P180-w4-auxfree-sol.txt` |

## Conversions applied

- **R1 (astra):** none. μ = 1 throughout ("The gauge is μ = 1 throughout"; residual and routed-output multipliers 1),
  ε outside the root, ηλ fixed. Exponent pairs (a, b) for (n/64)^a (E/4)^b rewritten as n^a E^b.
- **R2 (engine):** none. μ = 1 (multiplier column all `1`, gauge mup), ε added to √v̂, decoupled ηλ. Axis names
  rewritten (width → n, experts → E). Its file has no "--- optimizer per parameter" block; its single table is headed
  ADAMW, so every parameter is on AdamW, as the question assigns.
- **R3 (sol):** none. Same as R1 (μ = 1 at every use, unit residual and MoE multipliers, ε outside the root, ηλ fixed).

No numerical check was run: no reparametrisation was applied, so there was no equivalence to verify.

## Extraction ambiguities and readings

- R2 init "1": on `tok.weight` (random `nn.Embedding`, N(0, 1)) read as order-one random entries → `1`; on
  `attn_norm`, `moe_norm`, `norm` (RMSNorm gains, constant 1) read as a deterministic order-one init → `const Θ(1)`,
  matching R1's "Exactly ones, std 0" and R3's "Deterministic ones".
- R2's router init `min(experts^(1/2) n^-1, n^(-1/2))` kept as a minimum: `min(n^-1 E^1/2, n^-1/2)`. At the base
  (n = 64, E = 4) the first term is the smaller; the minimum switches to the source default n^-1/2 when E ≥ n. R2 does
  not name a distribution.
- R1 and R3 give the router σ as (−1, 0) "bounded uniform" (half-width c/n, c matching the source init at n = 64 if
  desired). The source's `nn.Linear` default is already uniform (half-width n^-1/2), so this is a change of scale only;
  recorded as `n^-1 (bounded uniform)`. Same E exponent 0 in both.
- R1 and R3 both replace `out.weight`'s default (std of order n^-1/2) by n^-1; R2 gives n^-1. AGREE.
- R2's routed-expert and router ε carry E^-1/2; its stated assumptions "balanced exposure" (each member selected with
  probability k/N independently across positions, gradient summing over 1 + Binomial(P − 1, k/N) of them, exposure k/N)
  and "routed member selected every step" (true probability 1 − (1 − k/N)^P noted) are the reasons quoted neutrally in
  DIFFs 1, 2 and 4. Its router-init reason is paraphrased from its "readout coherence, generic constants" assumption
  (the router's and readout's init read as acting coherently on the trained change of their input).
- R1/R3 reasons for E^0 on the routed ε: astra item 7 ("Substituting the mean load into its denominator would give a
  spurious expert-count scaling"), sol "Expert count" section (frequency vs magnitude). Both table headers say the E
  exponents of routed rows describe active (hit) updates; both open with the 512·T/E coverage bound. Recorded as the
  scope item DIFF 4 (not a cell).
- R1 and R3 both mark the router ε as the init-matched value with no single exponent valid across init and trained
  alignment (astra item 5, sol "Router"); recorded as a qualification. R2's "eps below the trained gradient" assumption
  is the corresponding general statement.
- β: R1 "Keep β1 = 0.9 and β2 = 0.95 for every row, with exponents (0,0)"; R2 columns `1`; R3 column β1, β2 (0,0).
  Recorded `1` for both 1 − β1 and 1 − β2.
- R1 groups rows (the three norm gains; `wq`/`wk`/`wv`; the three expert tensors); expanded to one row per parameter.
- `balance` is a buffer (no hyperparameters; γ excluded by the question); no answer gives it a row.
- Row order: the true `named_parameters()` order (MoE's own `w_gate`, `w_up`, `w_down` before its `router` submodule).
  R2 lists the router first, R1 and R3 after the expert tensors; no value depends on order. Depth is 1, so the rows are `blocks.0.*`.
- R1 and R3's answers are close in wording and structure; they were scored as given.

## Not convertible / not comparable

None. Every cell of every answer mapped to the canonical gauge. The scope item (DIFF 4) is not a cell.
