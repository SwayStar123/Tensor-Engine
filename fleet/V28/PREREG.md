# F200-V28 preregistration (frozen before main runs)

Question: does the muP-optimal lr of a two-layer ReLU net approach its width limit with only a centred
O_P(n^-1/2) seed fluctuation (H_TP, attributed by the task to 2612.01449) or with a systematic O(1/n) shift
(H_shift, attributed to 2512.22768)? Neither paper is in `docs/papers/`; the attributions are the task's, unverified.

Setup (`run.py`): f(x) = (1/n) sum_i v_i relu(w_i.x/sqrt(8)), w_i ~ N(0,I_8), v_i ~ N(0,1) (muP, mean-field form);
SGD lr = eta*n, Adam lr = eta (eps 1e-8/n). Teacher: 4 ReLU units, label noise 0.5. Online minibatch 16, 400 steps,
one fixed data stream shared by all widths and seeds; seeds vary the init only; same init across the lr grid.
Metric: mean fresh-batch loss over steps 200-400. Widths 64..8192 (x2), 40 seeds (0-39).
Grids (log2 eta, set by a width-256 pilot on seeds 1000-1003): Adam [-6.5,-4] SGD [-3,-0.5], 21 points.
Control: orthogonal features (W = stacked random orthogonal 8x8 blocks x sqrt(8), so sum_i w_i w_i^T = n I), Adam.

Estimator: per seed, u* = argmin of a quadratic fit of loss vs u = log2 eta over the 9 grid points centred on the grid
argmin (seed dropped and counted if the argmin is within 4 points of the grid edge). Per width: mean m(n), sd s(n).

Analysis (`analyze.py`), per optimizer/feature set:
1. Fluctuation: fit log s(n) = log A + p log n (OLS). Both hypotheses predict p = -0.5 (accept if |p+0.5| < 0.15).
2. Drift: WLS fit m(n) = c0 + c1/n (weights 1/SE^2) and the constant model m = c0. Report c1, SE(c1), z = c1/SE,
   chi^2 p-value of the constant model, and the extra-term test m = c0 + c1/n + c2/sqrt(n).
Predictions:
- H_TP: |z| < 2 for every set; constant model not rejected (p > 0.01); c2 consistent with 0.
- H_shift: |z| > 3 in SGD and/or Adam; constant model rejected (p < 0.01); 1/n model adequate (p > 0.01).
- Control (orth): if any drift is fluctuation-induced (second order in the init noise), c1_orth/c1_gauss ~
  (A_orth/A_gauss)^2; if it is a deterministic finite-n effect, c1_orth ~ c1_gauss. A_orth < A_gauss expected.
Power: minimal detectable |c1| = 3 SE(c1), reported; if the systematic shift over 64..8192 (|c1|/64) is below
the per-seed sd at n=64 / sqrt(40) by more than 3x the result is labelled underpowered, not negative.
Verdict: DONE with whichever hypothesis the predictions select; NEGATIVE if neither pattern holds (e.g. p far from -0.5).
