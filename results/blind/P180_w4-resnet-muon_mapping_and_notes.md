# P180 w4-resnet-muon blind scoring: mapping and extraction notes (not for the blind referee)

## Mapping

| label | source | file |
|---|---|---|
| R1 | sol | `results/pro_answers/P180-w4-resnet-muon-sol.txt` |
| R2 | engine | `results/pro_answers/P180-w4-resnet-muon-engine.txt` |
| R3 | astra | `results/pro_answers/P180-w4-resnet-muon-astra.txt` |

## Conversions applied

- **R1 (sol) and R3 (astra):** residual-branch multiplier L^-1 on every block's branch output (the output of `conv2`, no
  bias). Converted only `blocks.*.conv2.weight`: σ × L^-1, η × L^-1, λ × L, Muon normalisation ε × L (raw (n^-1/2, n^-1/2,
  n^1/2, L^-1) → (n^-1/2 L^-1, n^-1/2 L^-1, n^1/2 L, 1)). Exact reparametrisation W = L^-1 W_B; no other row changes
  (argument in the cells file; numerical check `C:/blind/p180-normaliser-w4-resnet-muon/check_muon_map.py`, max error
  4e-16 over 6 Muon steps, negative control with ε unconverted 5e-5).
- **R2 (engine):** none. Already μ = 1, no branch multiplier, ε added to √v̂ (brief), λ with ηλ the per-step shrink, lr on
  the question's U. Its Muon-row "eps" is the Newton–Schulz normaliser ε, kept raw (`NS:`), same object as R1/R3's Muon ε.
- No ε-convention conversion for anyone: R1 ("ε/s with s the gradient scale", ratio to the denominator's characteristic
  scale) and R3 ("preserves the tuned ratio ε/√v̂ … exponents of a raw gradient coordinate") both use √v̂ + ε units.

## Extraction ambiguities and readings

- **R3 `blocks.*.bn1.weight` ε:** the table cell reads "(0,0) LR; see below"; the prose right after the table says "the ε
  exponent is (−1,−1), the same as for all four block BN tensors." Read as an explicit correction (the cell itself points
  to it): n^-1 L^-1. Under the table cell's literal "(0,0)" it would be a DIFF (1 vs n^-1 L^-1 for R1/R2).
- **R2 init "1"** on BN gains (`bn1/bn2/bn_f.weight`): constant-init gain → `const Θ(1)`, matching R1/R3's "zero std,
  init 1". On `stem.weight` (random, fan-in 27 fixed): order-one random entries, exponent 0 → `1`, matching R1/R3 (0,0).
- **R2 `head.bias` init "1":** the source's head bias is random (PyTorch default U(±1/√n)), so read as order-one random
  entries, std exponent 0 (not scaled with n). Under the other reading (a deterministic order-one constant) the exponent is
  still 0, so the DIFF against R1/R3's n^-1/2 holds under either reading. R1 and R3 both call the head-bias init free
  within a bounded scale (R1: "can also be constant or zero"; R3: "free up to stability"); n^-1/2 is their chosen default,
  so R2's value lies inside what both call admissible. Classified substantive, not judged.
- **R2 rows:** printed for `blocks.0.*` only (base depth L = 1); read as the rule for every block index (`blocks.*`).
- **Muon 1 − β2:** R2 prints `1` in its 1-beta2 column for the Muon rows; Muon has a single momentum coefficient, so the
  cell has no object. Recorded `N/A` for all three (R1/R3 give none). Muon momentum 1 − β: R2 `1`; R1 "momentum
  exponents (0,0)", keep 0.95; R3 "keep Muon momentum at 0.95" → `1`.
- **R1/R3 β for AdamW:** R1 momentum exponents (0,0) in every row; R3 prose "all optimizer coefficients have exponents
  (0,0)" → `1`.
- **Update assignment:** R2's optimizer block (muon_rms on conv1/conv2, adam elsewhere), R1's and R3's "Optimizer" columns
  all match the question; no scope DIFF. R2's Muon variant is UnitRMS γ = 0.2 by shape = the question's
  0.2·√max(fan_out, fan_in) (brief); R1 ("0.2√(9n) multiplier") and R3 ("specified 0.2√(9n) multiplier") use the same U.

## Qualifications attached to agreeing cells (prose, not cells)

- R1 and R3: weight decay is not fixed by the feature-update criterion; their λ exponents preserve the tuned ηλ (zero stays
  zero). R1: a smaller ε that stays negligible is also admissible ("its exponent is then underdetermined"); R3 likewise.
  Tables used.
- R1: under the weaker requirement of feature learning only in aggregate, a branch multiplier L^-1/2 would also be
  admissible; its table uses L^-1. R3 argues L^-1 from coherent depth summation of loss-reducing components. Not a cell.
- R1/R3 Muon lr rests on bounded rank (≤ min(n, 512 t)) at fixed step count and on patch alignment; R2's corresponding
  readings are in its `stated:` list (full-rank gradient, flat spectrum, saturated Newton–Schulz branch, input-covariance
  capture). The conv1/conv2 η and NS ε agree regardless.

## Not convertible / not comparable

- None. Every cell of all three answers mapped to the canonical gauge.
- R2's `stated:` list has no cell counterpart and is not part of the comparison.
