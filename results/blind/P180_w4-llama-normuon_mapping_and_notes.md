# P180 w4-llama-normuon blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | engine | `results/pro_answers/P180-w4-llama-normuon-engine.txt` |
| R2 | sol | `results/pro_answers/P180-w4-llama-normuon-sol.txt` |
| R3 | astra | `results/pro_answers/P180-w4-llama-normuon-astra.txt` |

## Conversions applied

- **R1 (engine):** none. Multiplier column 1 everywhere (canonical gauge); Adam ε added to √v̂ (question's convention);
  ηλ fixed; lr multiplies the question's U. Axis names width → n, depth → L.
- **R2 (sol):** 1/L multiplier on each branch exit (`wo`, `w2` outputs). Converted only those two rows: σ × L^-1, η × L^-1,
  λ × L; Table 2 (AdaMuon) ε unchanged (sign(M) is scale-invariant); Table 1 (NorMuon) ε not convertible (two-site image
  in cells §1b). Exponent pairs over N = n/256 written as monomials.
- **R3 (astra):** identical conversion to R2 (same 1/L branch multiplier, same two rows). E_N = ε_{N,0} min(r^-1, L^-1)
  → `min(n^-1, L^-1)`.

## Extraction ambiguities and readings

- **R1 block index.** The base build has L = 1, so R1 prints only `blocks.0.*`; read as the rule for every block index
  (its depth is read from repeated identical blocks). Wildcard rows `blocks.*` used.
- **R1 init `1`.** On `attn_norm`, `mlp_norm`, `norm` (constant-init RMSNorm gains) → `const Θ(1)`; on `tok.weight`
  (random N(0, 1) embedding) → `1`, order-one entries. R2/R3 write "Ones" / "Exactly zero, all ones" for the gains and
  (0, 0) for `tok`.
- **R1's eps column on the matrices.** Brief's generic rule says label it `NS:`. For this question the matrix ε is the
  question's single ε serving both the Newton–Schulz normalisation and the √V denominator; R1's assumption list states one
  ε per group tracks the smallest of the quantities it is added to, and R2/R3 explicitly report the same shared ε. All
  three report the same object, so no `NS:` label (it would also mark one source). No unit conversion.
- **R1 wk/wv.** Its optimizer-per-parameter block reads NorMuon's inner orthogonal step as `rank='full'` for `wk`, `wv`
  and `rank='one'` for `wq`, `wo`, `w1`, `w2`, `w3`; this matches its distinct wk/wv lr (n^-1/2), ε (min(L^-1, n^-1/2)) and
  λ (n^1/2). Reported in the cells file in neutral words. For AdaMuon all seven are `rank='full'` (its stated
  `sign_full_rank`).
- **R3 Table 2 `norm.weight` row.** Has six value cells for five columns (`(0,0)` repeated). R3's next paragraph is an
  explicit correction: lr (0, 0), ε (−1, 0), decay (0, 0), same as Table 1. Used the correction.
- **R2/R3 matrix ε.** Both give the NorMuon ε as min(N^-1, L^-1) for all seven matrices in their 1/L-branch gauge, with the
  rationale that ε must stay at most comparable to both site scales (‖M‖_F = Θ(L^-1), √V_i = Θ(n^-1)); both say a single ε
  cannot preserve both ratios. R3 adds "for each matrix's own reference value".
- **R2/R3 λ.** Both say zero decay can stay zero; the λ exponent applies to a nonzero tuned decay (ηλ fixed). Not a cell
  difference.
- **β.** R1 prints `1` for 1−β1, 1−β2 on every row (for matrices: the momentum and second-moment coefficients). R2/R3:
  "keep both NorMuon coefficients at 0.95", AdaMuon's heavy-ball and second-moment coefficients at 0.95, AdamW (0.9, 0.95),
  all exponents (0, 0) → `1`.
- **Update assignment.** All three follow the question in both tables (R1's per-parameter block: `normuon` / `adamuon` on
  the seven matrices, `adam` on the five others; R2/R3 table headings and row sets).
- R1's `stated:` lists are assumptions, not cells; `unresolved: []` in both tables.

## Not convertible / not comparable

- **Table 1 (NorMuon) ε of `wo` and `w2` for R2 and R3** (2 cells): the 1/L exit multiplier rescales the Newton–Schulz
  input's Frobenius norm by L^-1 but leaves √V unchanged, so the shared ε maps to two different canonical values
  (Newton–Schulz site min(L n^-1, 1), √V site min(n^-1, L^-1)). Exact only at L = 1 or ε = 0. Marked `n/c (§1b)`; R1's
  canonical value there is n^-1. Their own stated site scales map canonically to ‖M‖_F = Θ(1), √V_i = Θ(n^-1) for these
  two matrices (noted in the cells file, not used to fill a cell).
- No other cell needed a non-exact map. No numerical check was run (all maps are algebraic identities).
