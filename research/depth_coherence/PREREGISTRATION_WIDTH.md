# Pre-registration addendum: the width discriminator and the zero-query identity

Committed and pushed before any width run. It follows the P134 referee report (`pro_answers/verify/p134.md` on
`pro-answers`, §5–§7): the decisive test of the finite-depth crossover is that the depth exponent moves with width.

## The prediction

- The movement-optimal branch exponent is set by the blocks' mean pairwise correlation ρ (this study's ρ²) through
  β_L = ½ + ½ Lρ / (1 + (L − 1)ρ).
- In the referee's Gaussian-feature model, ρ ≈ nq / (1 + (n − 1)q) rises with width n at fixed data. A heuristic.
- α = 1 and α = ½, read as pure exponents, both predict no width dependence.
- The crossover predicts that the wider model sits nearer −1.

## Runs (budget-sized; the referee's full design is ≈ 25 CPU-hours per width row, beyond this VM)

- Probes only, no loss scan, on pre-norm at widths 32 and 128.
- L = 4, 8, 16, 32 at width 64's probe factors (K = −1, −1, −1, 0), seeds 50–52, the base lr and steps of `REPORT.md`.
- Width 64 is the existing probe cells.
- Run: `scan.py OUT` (it adds the cells), then `analyze.py OUT`.

## Predictions

- **W1 (mechanism).** ρ² rises with width. For each seed, take the mean over L of log2 ρ²(wide) / ρ²(narrow); report
  its mean ± SE over seeds for 32 → 64, 64 → 128 and 32 → 128. Predicted > 0 by 2 SE.
- **W2 (the discriminator, read from ρ, not from a loss scan).** From each seed's ρ²(L), compute the crossover exponent
  over L = 4…32, the slope of −½ log2(ρ² L² + (1 − ρ²) L). Predicted: D = e(128) − e(32) < 0 by 2 SE.
- The measured-loss exponent at another width (the referee's D from k scans) is **not run**. W2 is its ρ-based
  surrogate, so it is weaker.

## Control C: the zero-query identity

`identity.py` builds the AttnRes and pre-norm `Net` with the same shared parameters (float64, L = 4 and 16). It
predicts:
- logits and every shared gradient equal to round-off (relative difference ≤ 1e-10);
- non-zero query gradients, except those that read a single source.

**Disclosure:** this deterministic check was run once, before this file was written. L = 4: logits 2.6e-15, gradients
8.0e-15. L = 16: 2.3e-14 and 7.3e-14. Query-gradient norms reach 0.17 and 0.28; the minimum is 0, from block 0's
single-source query.
