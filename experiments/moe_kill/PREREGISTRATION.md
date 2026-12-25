# MoE kill tests K1 / K2: preregistration (frozen 2026-12-25, before any run of the grids below)

Source: `results/smarter/moonshot_moe.md` section 4. Engine at `origin/master` 2026-12-25 (merge base of this branch).
Only pilot runs on seed 100 (base lr, timing, the reference score spread) preceded this file.

## Model and engine setup (both tests)

`model.TinyMoE`: bytes of TinyStories-valid (first 90% train, last 10% validation), width 64, 2 blocks, seq 64,
causal attention, MoE of sigmoid scores, top-2 normalised, expert hidden width 64. Experts E = 4, 16, 64 at fixed width
and k: active parameters fixed. Adam, betas (0.9, 0.99), no decay, constant lr, no warm-up.

Engine arm: traced at E = (4, 8) and the training step's shape; `param_groups` at each E with reference E = 4,
base eps 1e-8, `base_steps` the run's. The derived table: no lr carries an experts exponent; router, `w_up`,
`w_down` eps ~ E^-1/2.

Read off the engine before the runs (results in their own right):
- `init_` refuses the move E = 4 -> 16, 64 at fixed width: router init = min(E^1/2 n^-1, n^-1/2), branches with open
  relative constants. Every other init rule is flat along E, so the runs keep the constructed init at every E (the
  router's n^-1/2 branch, torch's default).
- A configured balancer in `route(configuration=...)` is refused by the frontend. The traced forward reads the
  balancer's bias buffer as the route's selection bias (zero at the trace); the training executor updates it with the
  shipped class (`QuantileBalancing`, `AuxFreeBias`). Balanced exposure is a stated premise; each run records its loads
  (the E = 64 pilot under `QuantileBalancing`: window-mean shares up to 1.6 - 1.9 of k / N, so the premise holds
  only to that factor in K1).
- Selection tail c >= 8 ln(N T / 0.01): K1 c = 256 at E = 64 (needs 125.5); K2's small cell c = 128 (needs 125.3).

## K1: does the loss-optimal expert lr move along E?

8192 tokens per step, 1024 steps, `QuantileBalancing`, seeds 0, 1, 2. Groups: experts (`w_up`, `w_down`) against the
rest (router included). Grid in octaves about the pilot's base lr: expert -2 .. +2 by 1/2 (9) x rest -1/2, 0, +1/2,
plus the diagonal expert = rest: one shared lr. Base lr 0.016 (pilot, E = 4, seed 100: loss 1.149 / 1.129 / 1.208 at
0.008 / 0.016 / 0.032). No separate SP arm: at fixed width the engine's groups are the constructed model with one lr
up to the routed eps (the pilot's SP run at E = 4 equals the engine's to every digit), and at base eps 1e-8 the E^-1/2
eps rule moves nothing measurable, so the diagonal is the shared-lr arm and the eps rule itself is not tested here.

Read: validation loss (4 fixed batches of 8192 tokens) at T = 16, 64, 256, 1024. Per (E, seed, T) the expert optimum is
the vertex of the parabola through the argmin and its neighbours of the profile min over rest lr; an edge argmin is
reported as censored. Shift = optimum(E = 64) - optimum(E = 4), same seed. Regret: loss at E = 64 at E = 4's optimal
grid point minus E = 64's grid minimum (seed mean), against the seed sd of the loss.

Frozen predictions for the shift over the 4 doublings (octaves):

| hypothesis | shift |
|---|---|
| engine (also Complete-muE, MSSP-Adam): lr ~ E^0 | 0, band +-0.5 |
| iso-temperature: lr ~ E^-1/2 | -2 |
| equal displacement: lr ~ E^+1/2 | +2 |
| Joint MoE Scaling Laws (arXiv 2502.05172 eq. 8, peak lr ~ E^-0.25) on a shared lr | -1 |

The published law was fit on one global peak lr of top-1 Switch MoEs (init scale 0.1, aux losses, E = 1 and 8,
validated at 4 and 32; optimizer not named in the paper): it predicts the diagonal, not the expert group.

Kill (engine wrong): |shift| >= 1 octave with one sign in all 3 seeds at T = 1024. E = 16 is recorded as the
midpoint (a monotone shift should show half).

## K2: does the balancer law hold on a trained router?

Law (hand sketch): r = lambda gamma sqrt(c) / sigma, lambda = phi(tau) / (k / N), tau = Phi^-1(1 - k / N),
c = P k / N; systematic imbalance x sqrt(c) = f(r), f(r) = sqrt(0.63 r) for small r (static toy: 0.43 at r = 0.3,
0.86 at r = 1, 1.8 at r = 3).

`AuxFreeBias`, 1000 steps, P = 4096 and 65536 tokens per step, E = 4, 16, 64, seeds 0, 1, 2, engine arm at the K1 base
lr (the P = 4096 groups at both P: no batch axis is traced). sigma0 = 0.377 is one base constant: the score spread of
the reference build's pilot (E = 4, lr 0.016, step 1024, mean of the two layers). The engine's scale of the scores (a sigmoid's output) carries no E or P exponent, so the rule
moves gamma by lambda^-1 c^-1/2 only.
- rule arm: gamma = 0.3 sigma0 / (lambda sqrt(c)) in every cell;
- fixed arm: the reference cell's (E = 4, P = 4096) gamma everywhere.

Statistic S: at every 4th step two independent held-out batches give each expert's selection share relative to k / N
minus 1 (d1, d2; bias and weights held); delta^2 = mean over experts of d1 d2 (unbiased under within-sequence
correlation); S = sqrt(mean of delta^2 over the window) x sqrt(c), windows (0, 200], (400, 600], (800, 1000], both
MoE layers pooled, seed mean. Also recorded: the per-step training load error x sqrt(c), the scores' spread and the
measured sensitivity d ln p / d b per cell.

Frozen predictions:
- rule arm: S within a factor 1.5 (max / min) over the 6 cells in the last window, near f(0.3) = 0.43;
- fixed arm: r = 0.30, 0.31, 0.21 (E = 4, 16, 64) at P = 4096 and 1.20, 1.24, 0.85 at P = 65536, so S moves by about
  x2.2 along tokens and x0.85 along E (max / min about 2.7). The task brief's "x2 per axis" drops lambda: at fixed k,
  lambda's growth nearly cancels sqrt(c) along E, so the two arms differ mainly along tokens.

Kill: the rule arm's spread exceeds the fixed arm's, or exceeds 1.5 and collapses only once each cell's measured
score spread or sensitivity replaces sigma0 (then the law is a diagnostic, not a coefficient the engine can give).
