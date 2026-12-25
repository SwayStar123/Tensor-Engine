# F200-V31 report: the final norm gain's gradient below width 256 (todo O4)

**Verdict: DONE. O4's `ln_f` anomaly is a derived finite-size term, not a wrong exponent.** Every preregistered
prediction (P1–P6, `PREREG.md`, thresholds unchanged) holds. Master bbf02df, shipped path, init (step-1) gradient,
3 seeds, widths 16–2048, B ∈ {2, 8, 32}, T 16, vocab 32.

## Explanation

The gain's gradient g_j = c Σ_p x̂_pj (Wᵀ(π_p − y_p))_j is linear in the target, so it splits exactly, g = N + M:

- N = g − E_y g, the target noise: independent over the P = B T positions, ms c² P σ² (1 − 1/V). This is the
  engine's n^-1 (head σ ~ n^-1). Measured alone it reads −1.08 ± 0.06 (32–256) and −0.99 ± 0.02 (256–2048): no anomaly.
- M = E_y g, the gradient of the target-averaged loss. Its diagonal part is a positive mean, c P σ² (1 − 1/V) per
  entry (Stein on the head: a smaller gain shrinks the logits and lowers the expected loss), coherent over positions
  where N is not. Ratio to the noise: R = P σ² (1 − 1/V) ∝ n^-2. Its off-diagonal part is zero-mean, at
  R K ≈ P l² / (r_eff V) ∝ n^-1 (l the logits' RMS, r_eff the positions' effective rank).

ms(g) = ms(N)(1 + ρ), ρ ≈ R(1 + K): the slope runs from 2e (ρ ≫ 1) to e, crossing at **n\* = ρ^-1(1) ≈
sqrt(P n0 (1 − 1/V))** for a head of std 1/√n0 at base width n0. No cancellation is involved: the small-width
gradient is dominated by a mean the exponent's CLT reading does not carry.

## Predicted (frozen, forward only) against measured, B = 8 (O4's setting)

| quantity | predicted | measured |
|---|---|---|
| crossover n\* | 48.5 (closed form 44.5) | 44.0 |
| slope 16–128 (O4's window) | −1.53 | −1.53 ± 0.09 |
| slope 32–256 | −1.27 | −1.31 ± 0.04 |
| slope 32–1024 (not preregistered) | −1.15 | −1.16 ± 0.05 |
| slope 256–2048 | −1.01 | −1.01 ± 0.02 |
| ρ per width, measured / predicted | 1 | 0.81 – 1.08 (all 8 widths) |

Batch: n\* = 26.1 / 44.0 / 105.1 at B = 2 / 8 / 32 (predicted 25.9 / 48.5 / 101.1); n\*(32)/n\*(2) = 4.03 for √16 = 4.
At B = 32 the 32–256 slope is −1.52 (predicted −1.52). Full tables: `analysis.txt`.

## Controls

- **Gains not followed by the readout** (`ln_attn0/1`, `ln_mlp0/1`, same runs): derived to have no diagonal Stein
  term, because E_W |logits|² = σ²(V − 1) n whatever the stream (the final norm removes it). Measured: ρ is 4–10% of
  `ln_f`'s at n 32 and 64 (B = 8), falls as n^-0.9..-1.0 (the off-diagonal kind) against `ln_f`'s n^-1.7..-1.9, and
  bends their slope by ≤ 0.054 (their totals read −1.06..−1.12 over 32–256).
- **Linear loss** (cotangent independent of the logits): `ln_f` reads −0.97 ± 0.10 over 32–256.

## What this means for the engine

- The exponent (n^-1) is right; O4's ln_f half can close with this reading. The Shampoo ε/Q half of O4 is untouched.
- `depth_read.FINAL_GAIN_MEAN` / `final_gain_bend` already ship R for one deep-transformer conformance case
  (findings_log 2026-11-05); O4 was the same term unrecognised on `experiments/eps_onset_check.py`'s transformer.
  New here: the off-diagonal term R K (∝ n^-1, dominates ρ from n ≈ 500 at B = 8), which `final_gain_bend` omits
  (immaterial below n\*, it sets the tail), and the upstream-gain control.
- O4's "32–1024 reads n^-1.01" is not reproduced at B = 8 (−1.16, as predicted); it matches B = 2 (−1.05). Its
  source run's batch was not found.

## Caveats

- Init gradient only: steps 2–5 of O4's runs (gains off 1, head moved) are not covered.
- ρ's prediction linearises softmax; l ≈ 0.7 at n 32, which is where the 0.81 ratios sit.
- Protocol changes, all before phase 2 (`PREDICTIONS.md`): width 16 added for O4's window; closed-form R from the
  head's rule (`predicted_rms` took > 90 s per model); a first `predict.py` rebuilt the head by rank-P least squares
  and was corrected to read the executed head.
- Environment: the verified core was built here (`tools/build_core.py`, after installing elan and libgmp-dev);
  nothing outside `fleet/V31/` is changed. No tests were run.

## Files

`PREREG.md` (committed first), `PREDICTIONS.md` + `predictions.json` + `predict.log` (committed before measuring),
`measured.json` + `measure.log`, `analysis.txt`; `common.py`, `predict.py`, `measure.py`, `analyze.py`.
