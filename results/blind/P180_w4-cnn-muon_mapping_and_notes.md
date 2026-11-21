# P180 w4-cnn-muon blind scoring: mapping and extraction notes (not for the blind referee)

## Mapping

| label | source | file |
|---|---|---|
| R1 | sol | `results/pro_answers/P180-w4-cnn-muon-sol.txt` |
| R2 | engine | `results/pro_answers/P180-w4-cnn-muon-engine.txt` |
| R3 | astra | `results/pro_answers/P180-w4-cnn-muon-astra.txt` |

## Conversions applied

- **R1 (sol):** none. μ = 1, ε added to √v̂ (ε/s_g fixed), ηλ fixed, Muon η multiplies the question's U (it writes the
  factor as 0.6√n = 0.2√(9n)). Exponents of (n/32) rewritten as monomials of n.
- **R2 (engine):** none. Gauge μ = 1 (multiplier column all 1), ε added to √v̂ (no halving), Muon group `muon_rms`
  `UnitRMS(gamma=0.2, by='shape')` = the question's U. Its `conv2.weight` "eps" = Newton–Schulz normaliser, kept raw
  (`NS: 1`). Axis `n` = width.
- **R3 (astra):** none. Same conventions as R1 (multiplier 0.2√(9n) stated). Exponents of (n/32) rewritten as monomials.

No answer needed a gauge, ε-convention or Muon-shape conversion; nothing is not convertible.

## Extraction ambiguities and readings

- R2 init `1` read per tensor: `bn1.weight`, `bn2.weight` (constant ones init) → `const Θ(1)`; `conv1.weight`,
  `conv1.bias`, `conv2.bias`, `fc.bias` (random by default) → order-one entries, `1`. R2's inits are absolute width
  prescriptions, not "keep default": its `fc.weight` n^-1 departs from the default n^-1/2, so its `conv2.bias` `1`
  departs from the default 1/√(9n) and its `fc.bias` `1` from the default 1/√(2n). This reading drives DIFFs 2 and 3.
- R1 `fc.bias` "0, use the reference distribution" → `1` (fixed at the n = 32 distribution, not the shrinking default);
  R1 says the default's shrinking init and zero also qualify. R3 `fc.bias` "−1/2 (source)" → `n^-1/2`; R3 says the
  exponent is undetermined by stability.
- R1 `conv1.bias` / `conv2.bias` hyperparameters "Irrelevant"; R3 "free" (its Table 2: zero gradient, keep optimizer
  settings fixed with positive ε, "sufficient"). Both are readings of the same claim (zero gradient, any value works);
  R3's prose "keeping the optimizer settings fixed ... is sufficient" could also be read as exponent 0 (`1`) for η, λ, β
  with ε positive; the table says "free", and the table was used. Under that alternative reading R3 would AGREE with R2
  on η, λ, 1−β1, 1−β2 of both biases and DIFF only on ε (R2 n^-1 vs R3 any positive ε).
- R1 and R3 give one "momentum coefficients" column; read as 1−β1 = 1−β2 = `1` for AdamW rows, and Muon's 1−β = `1`
  for `conv2.weight` (R1 "0 for β = 0.95"). R2 prints both 1−β1 and 1−β2 = 1 on the Muon row; the second has no
  counterpart in the question's Muon (n/c).
- R3's `bn2.bias` row has one extra trailing cell (`0`, eight values for seven numeric columns); all values are 0, so
  the reading is unaffected.
- R3's "Table 2" is a reasons table, not a second optimizer table; the question defines only one table.
- R1's and R3's Muon ε: R1 "0" in the optimizer-ε column plus "a small fixed epsilon is sufficient because ‖N‖_F =
  Θ(1)"; R3 "0" plus "explains the constant normalization ε". Both read as the Newton–Schulz ε, exponent 0.
- R1 and R3 both note an Adam-lr crossover η ≍ d(n)(1 + ε(n)/s_g(n)) if ε is prescribed independently (R1 explicitly
  non-monomial); their table ε keeps ε/s_g fixed, so the table monomials were used.
- R2's `stated:` list contains assumptions (e.g. readout coherence for `fc.weight`, norm batch-statistic coupling,
  Newton–Schulz saturation / flat spectrum, row-space share); not cells. DIFF 1's neutral paraphrase cites its
  "batch-coupled statistics" entry (backward's batch-mean part below a fixed fraction of the gradient).

## Not convertible / not comparable

- `conv2.weight` 1−β2: n/c (Muon has one momentum coefficient; R2 prints a value for a column the update lacks).
- Nothing else is not convertible.
