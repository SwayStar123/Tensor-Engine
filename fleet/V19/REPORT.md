# F200-V19 report: break-it of the init row-moment calculus

`F200-V19 | DONE | C1 holds for independent Gaussian W only; C2 false for LayerNorm / BatchNorm / gained norms; C3's "iff" fails both ways outside fresh linear blocks at fixed width`

Run: `python breakit.py C1|C2|C3` (torch CPU, float64, seed 19) -> `results_C*.json`. PREREG.md was pushed first;
every prediction in it was confirmed except D2's "K falls" (it stays flat, below). K = E|x|^4 / (E|x|^2)^2.
master ships no (lo, hi, K) propagator under that name (PREREG "Object"); the claims are tested as stated.

## C1  K_y = K_x (1 + 2/n_out): HOLDS in scope, three scope boundaries

- Independent Gaussian W: holds on heavy-tailed (K_x = 81), one-hot, heavy one-hot and correlated-coordinate
  rows, n_out 1 and 3, all within 4 SE (1e6 draws). It is the conditional chi-square identity; n_in and the x law
  do not enter.
- **Tied W_O breaks it** (x = W^T u, y = W x): n_out = n_in = 4: K_y = 2.652 +- 0.006 vs claim 2.25 (+18%);
  (8, 64): 1.118 vs 1.289 (-13%); (2, 3): 3.694 vs 3.333. Either sign. Shipped: `Draw.fresh` is false for
  `tied && streamed`, so the engine does not read this case as fresh.
- **Non-Gaussian "Gaussian" init breaks it**: exact factor is 1 + (2 + (kappa_w - 3) p4) / n_out,
  p4 = E sum x_j^4 / E|x|^4. `trunc_normal_` at +-2 sd (kappa_w = 2.365) on one-hot rows, n_out = 2:
  K_y = 1.683 vs claim 2.0; uniform 1.40; Rademacher 1.0 exactly. Dense rows: p4 -> 0, the error vanishes as
  1/n_in. The claim needs "Gaussian" literally, or dense rows.
- Batch-pooled reading (K of the batch-mean square norm, rows sharing W): factor 1 + (2/n_out) |XX^T|_F^2 /
  tr(XX^T)^2, = claim only for collinear rows (1.226 vs 1.667 for 4 generic rows). Per-row K is unaffected.

## C2  normalisers never raise K: BROKEN IN SCOPE (exact enumeration, torch ops)

- RMSNorm without gain: holds. 2000 random finite laws x eps in {0, 1e-5, 1}: max K_y - K_x = 7e-16.
- **LayerNorm**: x = (1,1,1,1) or (1,-1,1,-1), each 1/2: K_x = 1, K_y = 2 (any eps > 0; the constant row maps
  to 0). Default eps 1e-5, x = 1 + s (1,-1,1,-1), s in {1e-4, 1e-3}: K_x = 1.0000, K_y = 1.957. Cause: centring
  removes the mean energy that held the norm fixed.
- **BatchNorm**: 1000 rows 2 e_j with channel frequencies (.7,.1,.1,.1): K_x = 1, K_y = 2.529
  (uncentred batch RMS: 1.964 = sum_j (1/p_j) / n^2).
- **RMSNorm with non-uniform gain** (2,1,1,.5) on one-hot rows: K_x = 1, K_y = 1.850. Not an init state while
  gains start at 1 (scope boundary).
- True statement: a per-row map s -> f(s) of the row's own square norm with f increasing and f(s)/s decreasing
  never raises K. Centring, cross-row statistics and gains are outside it.

## C3  K bounded iff alpha >= 1/2: holds only for fresh linear blocks at fixed width

Fresh linear blocks x' = x + a W x, a = L^-alpha, W ~ N(0, 1/n): per block m x (1 + a^2), K x
(1 + (4a^2 + 2a^4) / (n (1 + a^2)^2)) (closed form; MC within 4 SE at n = 4, L in {16, 128}).
- alpha = 0.4 does grow at fixed n: n = 4, K_L / K_0 = 10.9 / 545 / 7.6e6 at L = 1e2 / 1e4 / 1e6.
  alpha = 0.5: -> e^(4/n) (2.718 at n = 4). alpha = 1: -> 1. Heavy-tailed x_0 (K_0 = 120): same ratios.
- **"only if" fails width-first**: K_L / K_0 ~ exp(4 L^(1-2 alpha) / n). alpha = 0.4, n = L: 1.10, 1.0025,
  1.00006 at L = 1e2, 1e4, 1e6 while m grows 12x, 549x, 7.6e6x. K is not the witness of alpha < 1/2; m (lo, hi) is.
- **"only if" fails for pre-norm branches** x' = x + a W rmsnorm(x): alpha = 0.4, n = 4, L = 8192: m x 7.08,
  K = 1.5016 +- 0.002 (start 1.5016); alpha = 0: m x 8150, K = 1.4997. K never grows (prereg said "falls"; it
  stays at its Gaussian value 1 + 2/n here).
- **"if" fails under depth tying** (one W in every block), alpha = 1/2, n = 32: m x 266 / 1.1e6 / 6.3e14 and
  K_L = 2.1 / 33 / 979 at L = 16 / 64 / 256 (fresh blocks: m x 2.7). Free limit sum_k C(L,k)^2 L^(-2 alpha k) ~
  exp(2 sqrt L); bounded needs alpha >= 1. Shipped: `Draw.fresh` excludes `depthTied`.

## Caveats

- Delta-method SEs understate error where K is tail-dominated (D1 at alpha = 0.4, D4 at alpha = 0.5: ratios
  2.85 +- 0.41 vs 2.64); those cells rest on the closed form.
- D3's m and K at L = 256 are dominated by rare draws (20k samples): orders of magnitude only.
- D2 at L > 128 uses the exact scalar reduction of the block (checked against explicit W at L = 16, 128).
- No shipped engine path was executed; the tie to shipped code is by reading `Core/InitMoment.lean` only.
