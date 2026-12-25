# F200-C06 report: a nonzero activation mean caps the sign step's P_eff

Verdict by the frozen rule: **NEGATIVE** (P1's bands failed in 16 cells, all but one at n = 256). The claim itself
holds: the cap is real, sits at or just below 1/khat^2, and the counted reading over-counts by up to 170x. The misses
are a term the preregistration left out of P1 (kappa1^2 / n_in) plus 3-seed noise; nothing was re-banded.

Setup: PREREG.md (commit 1, before any run). `python run.py OUT.json` (46 s, 4 CPU threads, torch 2.16 CPU), then
`python score.py OUT.json`; `explore.py` is post hoc. 3 seeds, widths 64-2048, uses 16-1600, MLP and one pre-norm
transformer block, white cotangents (plus the read's own output as cotangent for the MLP).

Deviation from the preregistration, made before the first run: weights are N(0, 1/fan_in), not torch's default,
because the frozen khat values are for unit-variance pre-activations.

## Results (seed mean; P = 1 / (1/P))

Fresh-use P_eff of the sign step, n = 2048 (count T on the left; 1/khat^2: relu 9.87, gelu 28.55, silu 69.45):

| T | relu MLP / block | gelu MLP / block | silu MLP / block | tanh MLP (in batch) | swiglu MLP (in batch) |
|---|---|---|---|---|---|
| 16 | 9.2 / 9.0 | 28.9 / 28.0 | 76.4 / 71.1 | 15.6 | 18.9 |
| 96 | 9.7 / 9.6 | 28.8 / 27.9 | 70.6 / 65.6 | 91.9 | 99.4 |
| 400 | 9.2 / 10.2 | 26.9 / 29.8 | 65.1 / 69.5 | 341 | 401 |
| 1600 | 9.5 / 9.5 | 27.3 / 27.5 | 65.8 / 64.0 | 952 | 1585 |

In-batch P_eff at T = 1600, n = 2048: relu 9.4, gelu 26.9, silu 63.2 against a count of 1600.

- **P1 (cap, sign step): FAIL on the bands.** n >= 1024: every MLP cell inside 10% and one block cell out (silu,
  n = 1024, T = 400, +20%). n = 256: the 3-seed means scatter (seed sd up to 19%) and the block sits 30-80% above
  k asin k. Post hoc, 30 seeds: 1/P_fresh = k asin k + kappa1^2 / n_in within 2 standard errors in 21 of 24 cells
  (worst 2.6), and P_fresh <= 1/khat^2 in all 24 (relu 9.1-9.8, gelu 24-28, silu 44-66). The added term is the
  input-correlation floor the preregistration gave only to the controls; it lowers P_eff, so the cap tightens.
- **P2 (counted over-counts): PASS.** 1/P_batch = k asin k + B/T within the band in every cell; P_batch / T < 0.5
  from T = 96 and 0.006 for relu at T = 1600.
- **P3 (controls): FAIL, 4 cells.** Two are the preregistration contradicting itself (block, n = 2048, T = 400: the
  frozen formula 1/T + kappa1^2/n_in gives P/T = 0.70 and 0.59, as measured, against the "within 20% of T" clause).
  Two are real: swiglu block at T = 16 reads 1/P_batch 0.049-0.052 against 0.063 (the self term is below 1/T when
  T is small). Elsewhere tanh, centred relu and swiglu follow 1/T + kappa1^2/n_in: the count, until T ~ n_in.
- **P4 (kernel ratio): PASS.** The engine's ratio formula on the sample Gram gives P = 13.1 / 33.5 / 71.8 (predicted
  13.4 / 35.3 / 78.7): capped, but above 1/khat^2. The inequality P_eff <= 1/khat^2 belongs to the sign step's
  coherence (non-Gaussian, mean-carrying coordinates), not to the Gaussian-coordinate ratio.
- **P5 (shared-mean cotangent): FAIL on the band.** P_fresh is 2.1-2.4 (relu), 3.9-5.0 (gelu), 6.9-10.4 (silu)
  against the limit 2.0 / 3.4 / 5.3: far below 1/khat^2 as predicted, but the g -> infinity limit is approached too
  slowly for a 15% band at these sizes.

## What it means for the engine

- `finite_width.counted` gives a dense read `routed(count, 1)`, 1/P_eff = 1/T, under `UNCORRELATED_INPUTS` ("no
  shared mean"). After relu, gelu or silu that premise is false at init, and the read's P_eff is O(1) in T:
  1/P_eff = k asin k + kappa1^2/n_in + B(k)/T, lower still when the cotangents share a mean.
- Zero-mean features (tanh, centred relu, swiglu) keep the count, with the fan-in floor kappa1^2/n_in.
- Not tested: trained networks, token inputs, normalised features after the activation, eps > 0.
