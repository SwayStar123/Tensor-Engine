# R = D + F F^T + E: is the score covariance diagonal + low rank?

`factor_spectrum.py` -> `factor_spectrum.log` (run 901 s, 2 workers). Model: B=4,T=32,d_h=8,depth 4,alpha^2=.5,eps=1e-6,
value-integrated P R P^T, token-identity C^0. 4e5 heads/layer/trajectory, 2 independent full trajectories (averaged;
noise = ||R1-R2||_op/2), plus 4e4 heads/trajectory as second head count. Inputs: real (GPL-3 text), zipf (seed 5).
Fit: alternating min of ||R-D-FF^T||_F (D=clip(diag), F=top-r positive eigenpart), warm-started in r, r=0..40.
omega2 (P126 (67)) verified once vs CRN MC (real, block 0 of R^1, 2e5 heads): max|z|=2.87 PASS, control Omega2/2 max|z|=348 FAIL-as-required.

## Table: ||E_r||_op/||R||_op (1e-3 threshold is absolute for a1||E||_op; ||R||_op ~ 8, so it means rel <~ 1.2e-4)
| input l | r=0 | 1 | 2 | 4 | 8 | 16 | 32 | r*(a1E<1e-3) | r*(dOmega<1e-3) | noise (big / small n) |
|---|---|---|---|---|---|---|---|---|---|---|
| real 0 | .875 | .750 | .750 | .375 | .250 | .125 | 4e-15 | 23 | 23 | 0 (exact) |
| real 1 | .877 | .746 | .723 | .449 | .258 | .145 | 7.1e-3 | none | 34 | 6.1e-5 / 1.6e-4 |
| real 2 | .906 | .542 | .529 | .354 | .186 | .105 | 9.8e-3 | none | 39 | 5.7e-5 / 1.6e-4 |
| real 3 | .935 | .342 | .330 | .232 | .127 | .068 | 8.7e-3 | none | 39 | 4.7e-5 / 1.5e-4 |
| real 4 | .954 | .226 | .212 | .164 | .100 | .046 | 7.1e-3 | none | 39 | 3.8e-5 / 1.1e-4 |
| zipf 0 | .933 | .467 | .333 | .133 | .067 | 8e-16 | 8e-16 | 15 | 15 | 0 (exact) |
| zipf 1 | .932 | .473 | .336 | .153 | .078 | .046 | 8.6e-4 | none | 26 | 4.0e-5 / 1.2e-4 |
| zipf 2 | .933 | .527 | .359 | .186 | .111 | .067 | 1.5e-3 | none | 29 | 5.0e-5 / 1.4e-4 |
| zipf 3 | .943 | .508 | .294 | .181 | .107 | .052 | 1.7e-3 | none | 30 | 4.7e-5 / 1.4e-4 |
| zipf 4 | .956 | .382 | .220 | .155 | .070 | .035 | 1.6e-3 | none | 31 | 3.7e-5 / 1.2e-4 |
(Frobenius and max|E| columns, eig(R-D_r) top-20/tail, all in the log. Noise = op norm / ||R||_op of the 2-trajectory mean;
split-half one-layer increment gives the same size, 2.5e-5..8e-5.)

## Findings
- Layer 0 is exactly D + low rank (rank = #distinct repeated token classes: 23 real, 15 zipf, E at 1e-15), as expected.
- Layers 1-4: NOT diagonal + low rank at any r <= 40. ||E_r||_op/||R|| falls slowly (0.88 -> 0.14 at r=16 -> ~1e-2 at r=32 ->
  1e-3 at r=40 for real l=1) and is still 20-100x above the noise floor (5e-5) at r=40. No r gives a1||E||_op < 1e-3
  (a1 ~ 0.98); real tokens need r ~ 40+ and the tail is a smooth spectral decay (eig(R) 1.0 plateau ~60 wide, then 0.12, 5e-3, 0),
  i.e. R is genuinely ~100-rank with no gap. In the dOmega criterion (functional of the head law) r*=26..39 -- most of M=128/4 per block.
- Later layers need no fewer factors for dOmega (zipf: 26,29,30,31 grows; real 34,39,39,39 saturates at the r<=40 grid edge, so r*>=39).
  Relative E at small r DOES shrink with depth (r=1: .75 -> .23 real; .47 -> .38 zipf) as R^l gains a dominant common mode.
- Token-class structure (G = gamma*C0, or per-class gamma_k) removes the layer-0 rank (r*=0) but for l>=1 gives no reduction:
  at r=0 E drops .88 -> .35 (op) but then plateaus (~.05 at r=16), a1E never <1e-3; dOmega r* = 40 (real), 32 (zipf), i.e. no better than plain.
- Controls: Haar-eigenvector matrix with the same spectrum has ||E_r||/||R|| = .86/.72/.45/.27/.16/.07 (r=0,1,4,8,16,32), a1E r* = none,
  vs real l=1 .88/.75/.45/.26/.14/.007: top-eigenvalues give similar op-norm at small r (the spectrum dominates ||E||_op there),
  but at r=32 the structured R is 10x smaller (7e-3 vs 7e-2), at l=4 .23 vs .22 at r=1 -- structure matters only moderately at small r.
- Noise is not setting r: r* at 4e5 vs 4e4 heads is identical (dE/E < 1e-3 relative; e.g. real l=1 r=32: 7.092e-3 vs 7.091e-3; all r* equal);
  floor is 5e-5 (big) / 1.5e-4 (small) << E_r for r <= 40, so the residual is structure, not noise. Frobenius residual monotone in r: True everywhere.

## Meaning
At this tiny model (M=128) the exact conditional-independence (Gamma-Laplace P120) reduction via D + F F^T would need r >~ 40 factors with
E not controlled by a1||E||_op < 1e-3 -- the claim "R = D + low rank + small" is not supported beyond layer 0. At layer 0 it is exact.

## What failed / caveats
- No r <= 40 reaches the noise floor or a1||E||<1e-3 for l >= 1 (reported "none"); r* for dOmega capped at the 40 grid edge (39 = near edge).
- ||R||_op ~ 8 so absolute a1||E||<1e-3 is a very strict criterion; dOmega (relative, max over entries) is the milder one and gave r* 26-39.
- Fit is a local alternating minimiser (clipped D), not guaranteed global; warm start in r. Only one input draw per dataset (B=4,T=32).
- Runs at 4e5/4e4 heads (spec asked >=2e5); omega2 verification used 2e5 heads, one block.
