# E-hyper: does d6's error scale like L^-1 or L^-1/2 under standard init? Pre-registration

Frozen before the confirmation runs. Harness `experiments/d6_ehyper.py` (model and update in its docstring): untied
pre-norm tanh MLP stack at α = 1 (branch a/L, Adam lr η/n at every depth, ε = 1/(nL)), two nonzero N(0, 1/n) matrices
per block, frozen embedding (h_0 RMS ≈ 1) and frozen i.i.d. N(0, 1) head through the final RMS norm, width n = 1024,
one training example, η = 0.05 (pilot seeds 900–903: one step leaves a training residual, no exact fit), a = 0.5 (the
pilot's seed-mean R′ is near 0 there at L = 64, T = 1 smoothed).

## Measured

Per seed s and depth L ∈ {4, 8, 16, 32, 64} and the reference L_ref = 256: R_L′(a) by central difference (δ = 0.01,
the same draws), R_L″, the train residual, and the floor m = min over 512 held-out examples of the final norm input's
RMS. A seed's depths share the data, the head, the embedding and their first blocks (paired).

## Statistic and decision

- Δ_L = mean_s (R_L′ − R_ref′); slope b of log|Δ_L| on log L over L ∈ {4, …, 64}, bootstrap over whole seeds.
- Optimum displacement: a_L = a − R_L′/R_L″ (one Newton step), |mean_s (a_L − a_ref)|, slope the same way.
- Seeds 0–15; if the bootstrap SE of b exceeds 0.1, seeds 16–31, then 32–47 (a precision rule, never on b's value).
- **Decision:** b's 95 % interval inside [−1.25, −0.75] supports the O(1/L) theorem under standard init; inside
  [−0.75, −0.25] means the L^-1/2 obstruction is real; an interval straddling −0.75 is inconclusive. A Δ_L whose
  sign changes across L, or |Δ_L| within 2 SE of 0 at L = 64 while larger at L = 4, is reported as such (a slope at
  the noise floor is not read as a rate).
- Runs, in order: (1) T = 1 smoothed, (2) T = 1 plain, (3) T = 4 smoothed, (4) T = 4 plain, each with the same
  seeds and a. The floor m per L is reported (its minimum not falling with L supports (H) here).
- Width check (secondary): (1) at n = 2048, seeds 0–7.

## Amendments (after the T = 1 runs, before T = 4 was analysed; review)

- The frozen bins misread the frozen estimator: for pure c·L^-p, Δ_L = R_L′ − R_256′ gives a log|Δ_L| slope of
  −1.09 at p = 1 and −0.70 at p = ½ over L = 4…64 (the reference's own error). The frozen rule is still reported;
  added as secondary: p from the profile fit Δ_L = c (L^-p − 256^-p) (p on a grid in [0.05, 3], c in closed form), and
  the optimum displacement as a ratio of seed means (a − mean R′/mean R″).
- Seen at T = 1 (both updates): the frozen slope is −0.35 (95 % [−0.72, 0.36], SE 0.26 > 0.1), so seeds 16–47 run by
  the precision rule; the profile fit puts p at its grid floor (Δ_64/Δ_4 = 0.45). The L = 256 reference has n/L = 4,
  outside n ≫ L: the width check (n = 2048) is the test of that.
- R and R″ are float32 central differences (δ = 0.01): R′ carries about 5e-5 of roundoff, R″ about 10 %.
- Width check: the L = 256 reference at n = 2048 ran out of memory (about 8 GB of parameters and gradients); its
  reference is L = 128 (n/L = 16, nearer n ≫ L than the main run's 4), analysed with `--reference 128`.
- At 48 seeds Δ_L is within about 2 SE of 0 at almost every L in every configuration: the noise-floor clause applies,
  and no rate is read.
- The L = 128 reference at n = 2048 ran out of memory too (8.6 GB beside the main sweep): the width check is read
  against L = 64, its deepest depth. At n = 2048 (8 seeds) Δ_L = R′_L − R′_64 is 0.028 ± 0.025, 0.022 ± 0.015,
  0.014 ± 0.015, 0.006 ± 0.007 at L = 4…32; at n = 1024 (48 seeds) it is −0.002 ± 0.013 … 0.002 ± 0.004. Neither
  resolves a rate; the floor stays ≥ 0.38 (n = 1024) and ≥ 0.48 (n = 2048).
