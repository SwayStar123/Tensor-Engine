# P180 w4-mhc blind scoring: mapping and extraction notes (not for the blind referee)

## Mapping

| label | source | file |
|---|---|---|
| R1 | engine | `results/pro_answers/P180-w4-mhc-engine.txt` |
| R2 | sol | `results/pro_answers/P180-w4-mhc-sol.txt` |
| R3 | astra | `results/pro_answers/P180-w4-mhc-astra.txt` |

## Conversions applied

- **R1 (engine):** none. μ = 1 throughout, no residual multiplier (its exits carry the depth factor in init and lr:
  `wo`/`w2` σ L⁻¹ n^-1/2, η L⁻¹ n⁻¹, λ L n), ε added to √v̂ (the question's convention), ηλ fixed. Axis names rewritten
  width → n, depth → L.
- **R2 (sol):** none in value. Width exponents only; every σ, η, ε, λ cell carries `(L: undet.)` from its blanket
  statement that the joint depth exponents are undetermined; μ and β are (0, 0) in both axes. λ filled for 28 rows
  (rule 4 of the cells file).
- **R3 (astra):** its depth form is X' = X + h(BᵀX − X) + h C F, h = L⁻¹.
  - The h on C F is on the output of a single matrix (`wo`, `w2`): converted exactly, σ × L⁻¹, η × L⁻¹, ε × L, λ × L
    (ε added to √v̂). Raw (σ n^-1/2, η n⁻¹, ε n⁻¹ L⁻¹, λ n) → (σ n^-1/2 L⁻¹, η n⁻¹ L⁻¹, ε n⁻¹, λ n L), which equals R1's
    exit rows. No other row changed.
  - The h on the skip (BᵀX − X) is not convertible: the source's Sinkhorn column sums are all below 4/(4 + 10⁻⁶),
    while R3's effective mixing (1 − h)I + hB has column sums 1 − h·10⁻⁶/(u_k + 10⁻⁶), above that bound for L ≥ 4 at
    the near-uniform init. R3's L exponents are shown but not scored; its n exponents are compared (its forward equals
    the source's at L = 1, and h is constant along n).

## Extraction ambiguities and readings

- R1 prints only `blocks.0.*` (traced at the base depth L = 1); read as the rule for every block index, as R1's
  assumptions say depth is read from the stack structure (one block repeated with identical operations). R2 and R3 use
  `blocks.*` wildcards; R3 notes that only the sum of the first `hc.fn.weight`'s four column blocks is observable (four
  identical input streams) but gives no separate value. No row was split.
- R1's row order interleaves `alpha_*` and `base_*`; the cells follow `named_parameters()` order.
- R1 init `1`: `embed.weight` (random, nn.Embedding N(0,1)) read as order-one entries → `1`; `alpha_*` (constant 0.01)
  and the RMSNorm `norm.weight` gains (constant 1) read as deterministic order-one inits → `const Θ(1)`. `0` on `base_*`.
- R1's assumptions on the Sinkhorn (`Sinkhorn leakage over depth`, `positive sinkhorn epsilon transfer`, `finite Sinkhorn
  mixing with eps`) say the per-block leakage is bounded only while 4 exp(8H) L ε ≤ η and that the transfer keeps the
  Sinkhorn ε times the composed depth fixed ("the numeric eps has scale L^-1"). The question fixes that ε at 10⁻⁶. Not a
  parameter cell; recorded in DIFF item 1 in neutral words, without marking R1's L exponents n/c (R1's table keeps the
  source's forward and states this as an assumption). The referee may weigh it as a scope point.
- R2's table: every row but `embed.weight` has three numbers (init, η, ε) and a reason in the λ column. The third number
  is ε (e.g. head 0, alpha_res −3/2, consistent with R2's prose; λ under its ηλ rule would be −η). λ filled by
  "λ follows the inverse of whatever learning rate is used" (marked †).
- R2's deterministic inits are "given literally" (ones, 0.01, zeros); its depth-undetermined statement is blanket, so
  `(L: undet.)` is recorded on those cells too. Alternative reading (literal values at every L) would make the zero and
  const σ cells full AGREE with R1/R3 (R1 = R3 there in any case); n-level counts do not change.
- R2 has no μ or β column; its prose gives every multiplier and both betas exponents (0, 0) → `1`, determined in L.
- R2 and R3: their ε entries are first-step gradient magnitudes with smaller orders admissible; R3 adds that neither ε
  nor λ has a unique exponent. Recorded as a convention note, not as a DIFF.
- R3's starred ε entries (all `hc.*` and `collapse.*` ε) are "formal asymptotic powers" resting on the finite Sinkhorn
  and the RMSNorm ε; marked `(*)`.
- R3 gives no explicit β exponents per axis: "Keep β1 = 0.9 and β2 = 0.95 for every row" → `1`. R3's betas and μ are
  counted in full (not marked n/c in L), see the cells file's cell markers.
- Pattern in the ε DIFFs (for the record, not for the referee): R1 puts an extra n^-1/2 on the read (`pre`) and
  collapse controls and none on the residual-mixing (`res`) controls; R2 and R3 do the opposite (RMSNorm ε gives the read
  a width-independent sensitivity; the Sinkhorn total-mass first variation vanishes at uniform logits). R2 and R3 agree
  on every n exponent.
- R1's `stated` list is long and contains internal references (claim names, findings dates, prompt numbers); only the
  Sinkhorn, coefficient-gradient and uniform-init-mixing items were paraphrased into the cells file.

## Not convertible / not comparable

- R3's L exponents of every σ, η, ε, λ cell (interpolated skip; rule 2). Shown with the R3 value, scored on n only.
- R2's L exponents (undetermined) on every σ, η, ε, λ cell: not a conversion problem, a stated undetermined value;
  counted as `L-only`.
- No whole cell is n/c: every row has an n exponent from every answer.
