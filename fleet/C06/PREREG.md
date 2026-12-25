# F200-C06 preregistration (frozen before any run)

Claim under test: features phi(h) of independent inputs keep pair cosine khat = (E phi)^2 / E phi^2, which caps the
effective position count of the read after them at P_eff <= 1/khat^2, while `effective_positions.routed(T, 1)` (the
counted reading, 1/P_eff = 1/T under `UNCORRELATED_INPUTS`) grows with the uses T.

## Derivation (theory.py; nothing fitted)

Coordinates of the read's input are i.i.d. given the uses; kernel S = n q [(1 - k) I + k 11'], k = khat. For a unit
cotangent row d with g = sum_u d_u (g ~ N(0, 1) for white cotangents), c = k / (1 - k):

- Sign step, fresh use: G_j has mean mu g and sd sqrt(q (1 - k)), so E sign(G_j) x*_j = mu erf(g sqrt(c/2)) and the
  law's inversion gives 1/P_fresh = (pi/2) k E erf^2 = **k asin k** (>= k^2: P_fresh <= 1/khat^2, within 2%).
- Sign step, in batch: 1/P_batch = k asin k + (1 - k)^1.5 (1 + 2k) / sqrt(1 + k) / T.
- Kernel ratio E[d'S^2d / d'Sd] / tr S (the engine's formula, Gaussian coordinates): fresh limit
  E k^2 g^2 / (k g^2 + 1 - k) **<= k^2** by Jensen, so by this reading P_eff >= 1/khat^2: capped, but above the claim.
- Cotangents sharing a mean over the uses (g -> inf; the read's own output as cotangent, loss |y|^2/2):
  1/P_fresh -> (pi/2) k.
- Zero-mean phi (k = 0): 1/P_fresh = kappa1^2 / n_in (input-correlation fluctuations, kappa1 = (E phi')^2 / E phi^2,
  n_in the fan-in of the up-projection), 1/P_batch = 1/T + kappa1^2 / n_in: the count, until T ~ n_in.

| phi | khat | 1/khat^2 | P_fresh sign | P_fresh ratio | P_fresh shared-mean | kappa1 |
|---|---|---|---|---|---|---|
| relu | 0.3183 | 9.87 | 9.70 | 13.49 | 2.00 | 0.500 |
| gelu | 0.1871 | 28.55 | 28.38 | 35.95 | 3.40 | 0.588 |
| silu | 0.1200 | 69.45 | 69.28 | 82.30 | 5.31 | 0.703 |
| tanh | 0 | inf | uncapped | uncapped | - | 0.931 |
| centred relu | 0 | inf | uncapped | uncapped | - | 0.734 |
| swiglu silu(a) b | 0 | inf | uncapped | uncapped | - | 0.120 |

## Design

- MLP: x in R^n i.i.d. N(0, 1) -> W_up (n x n) -> phi -> W_down (m x n), m = max(64, n/4); the read is W_down.
- Transformer block (pre-norm, 4 heads, sequence 8, d = n/4): x1 = x + Attn(LN x); y = x1 + W_down phi(W_up LN x1);
  loss through a final LN. The read is W_down (fan-in n), uses T = batch x 8.
- n in {64, 256, 1024, 2048}; T in {16, 96, 400, 1600}; seeds 0, 1, 2; default torch init.
- Cotangents: white (loss = <R, out>, R i.i.d. Gaussian) for both; shared-mean (loss = |y|^2 / 2) for the MLP.
- Measured: U = sign(dL/dW_down); A^2 = mean (U x)^2 over rows and tested uses (the T batch uses; 512 fresh ones);
  1/P = (A^2 / (n s) - 1) (pi/2) / (n - 1), s the mean squared input coordinate. Secondary: the kernel ratio on the
  sample Gram at n = 2048 (plug-in bias ~1/n).

## Frozen predictions (seed mean; pass bands)

P1 (cap, sign): relu / gelu / silu, white, n >= 256, T >= 400: 1/P_fresh within 10% (MLP) / 15% (transformer) of
   k asin k, so P_fresh <= 1/khat^2 x 1.1, and flat (within 10%) from T = 400 to 1600. T = 16: within 25% (G_j not
   yet Gaussian).
P2 (counted over-counts): same cells, 1/P_batch within 10% + 2/n_in of k asin k + B/T; P_batch / T < 0.5 for T >= 96
   and < 0.05 for relu at T = 1600.
P3 (controls): tanh, centred relu, swiglu: |1/P_batch - (1/T + kappa1^2/n_in)| <= 15% of it + 1/n (noise floor of
   the inversion); at n = 2048, T <= 400, P_batch within 20% of T.
P4 (ratio reading): n = 2048, T = 1600, white, MLP: kernel-ratio P_batch within 15% of 1/(ratio_fresh + (1-k)/T)
   (relu ~12.9), i.e. above 1/khat^2: the claim's inequality holds for the sign coherence, not for the ratio formula.
P5 (shared-mean cotangent, MLP, T >= 400, n >= 256): P_fresh within 15% of 2/(pi k): far below 1/khat^2.

Verdict rule: DONE (cap holds, counted over-counts) iff P1 and P2 pass and P3 passes; NEGATIVE if P1 or P2 fails;
P4 / P5 refine the statement and are reported either way. Misses are reported, not re-banded.
