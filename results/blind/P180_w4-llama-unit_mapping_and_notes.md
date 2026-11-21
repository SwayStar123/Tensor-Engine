# P180 w4-llama-unit blind scoring: mapping and extraction notes (not for the blind referee)

## Mapping

| label | source | file |
|---|---|---|
| R1 | astra | `results/pro_answers/P180-w4-llama-unit-astra.txt` |
| R2 | sol | `results/pro_answers/P180-w4-llama-unit-sol.txt` |
| R3 | engine | `results/pro_answers/P180-w4-llama-unit-engine.txt` |

## Conversions applied

- **Gauge choice.** The brief's canonical gauge is μ = 1 with no residual-branch multiplier; the question asks for the
  unit-scaling gauge. Followed the brief: every source was mapped to μ = 1 by the exact absorption W' = μW (σ × μ, η × μ,
  ε ÷ μ, λ ÷ μ; argument in the cells file, rule 2). All three sources give identical μ for every parameter (after folding the
  branch multiplier), so the map is identical for each and the AGREE/DIFF pattern is the same in either gauge. The cells file
  also carries a one-table appendix in the question's gauge so the referee can read the answers as asked.
- **R1 (astra):** residual-branch multiplier `a/L` on both branch outputs (its Table 2; "CompleteP depth choice") folded into
  the μ of `wo` / `w2` (rule 1: σ, η, ε, λ unchanged; μ n^-1/2 → n^-1/2 L^-1). Then rule 2. No ε conversion (its ε is
  added to √v̂, "ratio of ε to √v̂" preserved, values equal its gradient scales). λ holds ηλ fixed.
- **R2 (sol):** residual multiplier 1/L on each complete branch "immediately before its residual addition" folded into `wo` /
  `w2` (rule 1). Then rule 2. No ε conversion (√v̂ + ε; its ε equals its stated gradient scales). λ holds ηλ fixed.
- **R3 (engine):** no residual multiplier; L^-1 already in the `wo` / `w2` multiplier (L^-1 n^-1/2). Then rule 2. ε is the
  question's convention (added to √v̂), no conversion. Monomials in width/depth rewritten as n/L.

## Extraction ambiguities and readings

- R3 prints only `blocks.0.*` (base depth 1, depth axis built at 1 and 2). Read as the rule for every block index
  (repeated identical blocks); written as `blocks.*`.
- R3's init `1` for `attn_norm`, `mlp_norm`, `norm` weights read as a deterministic order-one init (RMSNorm gains = 1),
  `const Θ(1)`; its init `1` on the random matrices and `tok.weight` read as unit-variance entries (σ exponent 0). R1 "Ones,
  std 0" and R2 "Gain = 1" read the same way.
- R2's `tok.weight` init `(0,0)` read as N(0,1) (its text: "Keep `tok.weight` at N(0,1)").
- R2's `w2` multiplier `m^-1/2`, m = 11n/4, and R1's "c/√d_in, fixed reference constant per map": exponent n^-1/2, constants
  dropped. R1's remark that 1/(2L) instead of 1/L only changes a constant: no exponent change.
- β: R1 "All rows keep β1 = 0.9 and β2 = 0.95 fixed"; R2 "Keep β1 = 0.9, β2 = 0.95 ... for every tensor"; R3 columns `1`. All
  recorded `1`.
- Update assignment: the question puts AdamW on every parameter; all three did (R3's table header is the AdamW unit-gauge
  run; it has no "optimizer per parameter" block in this file). 12/12 AGREE.
- Prose qualifications (ε and λ left open by stability alone, the α ∈ [1/2, 1) depth family) appear in R1 and R2 only; their
  tables commit to the same values as R3. Listed neutrally in the cells file, not as DIFFs.
- R3's `stated:` list (assumptions) is not part of the cell comparison; `unresolved: []`, no undetermined cells.

## Not convertible / not comparable

None. Every cell of every source mapped exactly; 84/84 cells (12 rows × 7 quantities) plus 12/12 update assignments AGREE.
