# F200-V14 report: the signal-rank alignment identity, and the lr batch exponent against eps's reading

Scripts: `common.py`, `part1.py`, `part2.py` (torch CPU, ~4 min each). Preregistration: `PREREG.md` (committed first).
No engine code was edited. One model seed for Part 2; Part 1 has 3 seeds.

## Part 1: 1/P_eff(P) = (P + B_noise) / (r_s (P + B_simple)) — holds

2-block pre-LN transformer (d 64, T 32, vocab 64, order-2 Markov data), block-1 `fc1` and `fc2`, checkpoints at
steps 0 / 200 / 2000, seeds 0-2, batches 4 / 16 / 64 / 256 / 1024 sequences. Moments from pool A (8192 sequences),
direct alignment from an independent pool B (16384 sequences), units = sequences.

- **90 of 90 comparisons pass** the preregistered gate (|pred/direct - 1| <= max(3 SE, 2%)). Largest |pred/direct - 1|
  is 2.8% (at B = 1024, 16 batches, SE 2.4-3.7%); mean relative error per batch size is -0.03% to -0.17%;
  RMS z = 0.86, one |z| > 3 of 90 (3.09, a 0.3% miss at B = 4 inside the 2% floor).
- Measured ranges: r_s 2.3-30 (n = 64 or 256), B_simple 216-1049, B_noise 142-520, R = B_noise / B_simple 0.34-0.84
  (init 0.66-0.84, trained 0.34-0.52). Alignment rises 1.2-1.9x from B = 4 to 1024, as predicted.

| step | matrix | r_s (seeds 0/1/2) | B_simple | B_noise | R |
|---|---|---|---|---|---|
| 0 | fc1 | 29.6 / 28.7 / 30.5 | 261 / 276 / 266 | 214 / 226 / 225 | 0.82 / 0.82 / 0.84 |
| 0 | fc2 | 19.5 / 22.3 / 16.4 | 227 / 253 / 216 | 165 / 207 / 142 | 0.73 / 0.82 / 0.66 |
| 200 | fc1 | 3.5 / 4.1 / 4.4 | 827 / 712 / 696 | 367 / 297 / 276 | 0.44 / 0.42 / 0.40 |
| 200 | fc2 | 2.3 / 3.3 / 3.9 | 516 / 573 / 556 | 266 / 251 / 210 | 0.52 / 0.44 / 0.38 |
| 2000 | fc1 | 12.5 / 12.3 / 13.6 | 962 / 965 / 1020 | 488 / 477 / 520 | 0.51 / 0.49 / 0.51 |
| 2000 | fc2 | 15.8 / 15.4 / 16.4 | 952 / 924 / 1049 | 347 / 310 / 381 | 0.36 / 0.34 / 0.36 |

Qualifications:
- The identity is a ratio of expectations. The mean of per-batch ratios sits 0-1.6% below it (Jensen gap).
- It needs independent units. Per-token moments with P = B T also land within 3% here, because this model's
  within-sequence gradient correlation is small (B_simple per token ~ T x per sequence); that is a property of this
  model, not of the identity.
- **r_s <= 1 + B_simple** held in all 18 cases, with large slack (r_s <= 30 against 217-1050 per sequence, 6900-33600
  per token). Its proof (Cauchy-Schwarz) needs per-use units and E[|g|^2 |x|^2] >= n E|g|^2 at tr Sigma = n. That
  premise measured 1.00 for `fc1` (LayerNorm input) but 0.87-0.89 for trained `fc2` (post-GELU input), so there the
  bound held by slack, not by the proof.
- The identity is about the gradient direction. The alignment of sign(G_B) is 0.21-0.83 of it: the identity does
  not describe an Adam-like step without a metric-weighted extension (unproved, as `docs/findings.md` already says).

## Part 2: lr batch exponent vs eps's reading — ordering supported, g(R) not pinned

`B_eps`, `g(R)` and the 0.87 threshold are not defined in the repo at bbf02df; the definitions tested are mine
(`PREREG.md`): R = B_noise / B_simple, B_eps = where the local batch exponent of mean sqrt(v_hat) crosses -0.35,
B_lr = where the tuned lr's local exponent leaves 1/2 by 0.15, prediction e(B) = 1/2 + B / (2 (B + B_simple)) -
B / (B + B_noise). Case: seed 0, step 2000, `fc2`, R = 0.364 (< 0.87), B_simple 952, B_noise 347; only that matrix
trains, Adam (0.9, 0.99), eps 1e-12, 50 steps, 3 data seeds, B = 1..1024.

| B | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|---|---|
| lr* exponent, measured | 0.61 | 0.47 | 0.59 | 0.54 | 0.43 | 0.41 | 0.35 | 0.31 | 0.29 |
| lr* exponent, predicted | 0.50 | 0.49 | 0.48 | 0.46 | 0.43 | 0.38 | 0.29 | 0.18 | 0.08 |
| sqrt(v_hat) exponent, measured | -0.50 | -0.50 | -0.49 | -0.49 | -0.49 | -0.48 | -0.48 | -0.46 | -0.42 |
| sqrt(v_hat) exponent, predicted | -0.50 | -0.50 | -0.50 | -0.49 | -0.48 | -0.47 | -0.45 | -0.41 | -0.36 |

- Measured B_lr = 132 (predicted 81). Measured B_eps is above 512, the last batch with a centred exponent (predicted
  553). So **the lr exponent leaves 1/2 at least 3.9x earlier in batch than sqrt(v_hat) stops reading noise**: the
  ordering is supported.
- g(R) is not pinned: measured B_lr / B_eps < 0.26 against predicted 0.146; the lower side needs B >= 2048, not run.
  By the preregistered rule this is INCONCLUSIVE on g's value, not SUPPORTED.
- The dip is shallower than the quadratic model predicts (0.29 against 0.08 at B = 512), so the formula for e(B) is
  qualitatively right and quantitatively off for Adam; the sign-alignment gap in Part 1 is the likely reason, untested.
- Noise: lr* exponents scatter by about +-0.1 below B = 16 (3 data seeds, gains of 1e-3 in loss).

## Deviations from the preregistration

- Sigma comes from a separate 2048-sequence pool, not pool A; prediction SE is a 16-block jackknife, not a bootstrap.
- Part 2's lr grid is an adaptive window on the same sqrt(2) lattice (5-6 points per batch), not a fixed 13 points.
- Part 2's case was picked as the smallest R of seed 0 before seeds 1-2 finished (seed 1's `fc2` at 2000 has R 0.336).
- A first Part 2 run drew a different Markov chain than the checkpoint's (the table comes from the global RNG);
  it was stopped after two batch sizes, fixed, and rerun. No number from it is reported.

## Verdict

Identity: confirmed to within sampling error on all 90 cells. Bound: holds, but its proof's premise fails for
post-GELU inputs. lr-before-eps ordering at R = 0.36: supported on one model seed; the size of the gap (g) is open.
