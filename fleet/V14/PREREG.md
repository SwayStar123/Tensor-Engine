# F200-V14 preregistration (written before any run; master bbf02df)

## Definitions (mine where the task or repo leaves them open; stated so the verdict is checkable)

One linear map y = W x, W of shape m x n. A *unit* is an independent draw; its gradient is G_u.
gbar = E[G_u], C = Cov(vec G_u), Sigma = E_token[x x^T] rescaled to tr Sigma = n.

- s = |gbar|_F^2, q = tr(gbar Sigma gbar^T), B_simple = tr C / s, B_noise = tr((Sigma (x) I) C) / q, r_s = n s / q.
- Update alignment of a batch-mean gradient G_P over P units: A(P) = E tr(G_P Sigma G_P^T) / (n E|G_P|_F^2).
- Identity under test: A(P) = 1/P_eff(P) = (P + B_noise) / (r_s (P + B_simple)). It is a ratio of expectations and
  exact for independent units (two lines: E|G_P|^2 = s + tr C / P, E tr(G_P Sigma G_P^T) = q + tr(Sigma C) / P).
- Bound r_s <= 1 + B_simple: by Cauchy-Schwarz it follows for *per-use* units (G = g x^T) when
  E[|g|^2 |x|^2] >= n E|g|^2 (e.g. |x|^2 = n per use). I expect it can fail to be implied for sequence units
  (G_u = mean_t g_t x_t^T) and for inputs with |x|^2 anticorrelated with |g|^2; both are measured.

## Part 1 (identity)

Model: 2-block pre-LN transformer, d = 64, 4 heads, T = 32, vocab 64, synthetic order-2 Markov source (fresh i.i.d.
sequences), trained by Adam; checkpoints at steps 0, 200, 2000; seeds 0, 1, 2.
Matrices: block-1 MLP `fc1` (input after LayerNorm) and `fc2` (input after GELU).
Units: (a) sequences, P = B (independence holds: the exact case); (b) tokens, P = B T (independence fails inside a
sequence: reported as the size of the error of using per-use moments).
Moments s, q, tr C, tr(Sigma C): unbiased estimators on pool A (8192 sequences); Sigma from pool A.
Direct: pool B (independent, 16384 sequences), disjoint batches at B in {4, 16, 64, 256, 1024}; A(B) as the ratio of
batch means (the identity's object) and, separately, the mean of per-batch ratios (the Jensen gap, reported).
Pass (a): |pred/direct - 1| <= max(3 bootstrap SE, 2%) at all 5 batch sizes, every checkpoint, matrix and seed
(SE over pool-B batches and a pool-A bootstrap). Anything else is a fail, reported with the misses.
Extension, not part of the pass: the same alignment for sign(G_B) (Adam-like step); the identity does not claim it.

## Part 2 (lr batch exponent vs eps's reading)

The task's B_eps, g(R) and "R < 0.87" are not defined in the repo at bbf02df (searched docs/, tensor_engine/). I fix:
R = B_noise / B_simple; B_eps = the batch where Adam's sqrt(v_hat) stops reading noise (per-entry
v = gbar_ij^2 + C_ij / B), operationally where the local batch exponent of mean sqrt(v_hat) crosses -0.35 (from -1/2).
Prediction (normalized-step quadratic model with Gauss-Newton curvature Sigma (x) H): lr*(B) ~ sqrt(B (B + B_simple))
/ (B + B_noise), local exponent e(B) = 1/2 + B / (2 (B + B_simple)) - B / (B + B_noise); for R < 1 it dips below 1/2
near B_noise first. B_lr = smallest B with |e - 1/2| >= 0.15; predicted g(R) = B_lr / B_eps from these two formulas.
Test: the (matrix, checkpoint) with the smallest R, required R < 0.87 (else Part 2 is BLOCKED, said so). Only that
matrix trains (others frozen), Adam betas (0.9, 0.99), eps 1e-12, K = 50 steps from the checkpoint, B = 2^0..2^10,
lr grid of 13 points x2^(1/2) apart re-centred per B, loss on a fixed 4096-sequence held-out set, 3 seeds of data
order; lr* by a parabola through the best 5 grid points of the seed-mean loss; local exponents by centred differences
over a factor 4 in B. sqrt(v_hat) read off the optimizer state at lr*.
Verdict rule: SUPPORTED if measured B_lr < measured B_eps and B_lr / B_eps within x2 of predicted g(R); REFUTED if
B_lr >= B_eps; otherwise INCONCLUSIVE (noise in lr* stated). Units for B: sequences.

No engine code is edited; nothing is fitted to pass.
