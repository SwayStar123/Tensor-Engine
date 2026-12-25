# F200-V04 preregistration (written and committed before any run)

Base: master bbf02df. Scripts: `fleet/V04/run.py` (training + measurement), `fleet/V04/analyze.py` (verdicts).
Nothing here is an engine input; the engine is not edited. Three seeds (0, 1, 2) per condition; statistics are seed means.

## Operational definitions (this task's readings; stated, not derived)

- **Read**: the input features X (P positions x fan-in) of a trained weight, on a fixed probe set of P = 1024 positions.
- **P_eff** of a read: the participation ratio of its input Gram G = X X^T, `P_eff = tr(G)^2 / ||G||_F^2` (uncentred).
  For i.i.d. width-n features this is exactly 1/P_eff = 1/P + 1/n, the form prediction 1 names.
- **Signal share**: `s = ||g_bar||^2 / E||g_B||^2` over all trained parameters, g_B a training-size minibatch gradient,
  g_bar the mean gradient, estimated from M = 32 fresh minibatches with the unbiased numerator
  `(||mean g_B||^2 - E||g_B||^2 / M) / (1 - 1/M)`.
- **Task rank** k = 4 (number of teacher directions) in every task.

## Setup (frozen)

- Widths n in {64, 128, 256, 512, 1024}; t in {0,1,2,4,8,16,32,64,125,250,500,1000,1414,2000}; Adam (0.9, 0.999, eps 1e-12),
  online (fresh batch each step), MSE on k outputs, label noise sd 0.5.
- **MLP** (tanh, 2 hidden layers, d = 64 Gaussian inputs, batch 64), muP by hand: init sd d^-1/2, n^-1/2, readout n^-1;
  lr eta/d, eta/n, eta/n. Fast task y_i = u_i.x; slow task y_i = ((u_i.x)^2 - 1)/sqrt 2 (u orthonormal).
- **Transformer** (2 pre-RMSnorm blocks, 1 head, logits /n, tanh MLP ratio 1, vocab 64, T = 8, batch 16 sequences, read at
  the last position): embeddings sd 1 lr eta; matrices sd n^-1/2 lr eta/n; readout sd n^-1 lr eta/n. With
  m = T^-1/2 sum_t E*[x_t] (E* a fixed 64 x 4 Gaussian table): fast y = m, slow y = (m^2 - 1)/sqrt 2.
- eta = 0.03 (chosen blind, no pilot). lr sweep for prediction 3: eta in {0.01, 0.03, 0.1}, fast tasks, MLP widths
  {64, 256, 1024}, transformer widths {64, 256}.
- Reads measured: MLP raw input (W1), h1 (W2), h2 (readout). Transformer: one-hot tokens (embedding), normed stream into
  block 2 (all positions of 128 probe sequences), normed final stream at the last position of 1024 probe sequences
  (readout). **Primary trained-feature read = the readout's**; the mid read is secondary and reported.
- Control L (lazy): the MLP in NTK scaling (readout sd n^-1/2; lr eta n^-1/2 / d, eta n^-3/2, eta/n), both tasks.
- Control R (raw input): the W1 / embedding read above.

## Predictions and frozen pass criteria (per architecture x task; verdict per prediction)

1. **1/P_eff(n,t) - a(t)/n is width-free.** For each t fit 1/P_eff = c(t) + a(t)/n on n in {64,128,256} and predict
   n in {512,1024}. PASS: median over t of the relative error <= 10 % and max <= 25 %, and the summed squared relative
   held-out error is below that of the competitor c + b n^-1/2 fitted the same way. Power caveat fixed now: if the
   uncorrected spread (max-min)/mean of 1/P_eff over the five widths is below 10 % at a given t, that t says nothing
   about the 1/n form; a cell where this holds at most t is reported INCONCLUSIVE on the form.
   Also reported: c(t), a(t) from the five-width fit, and the corrected spread.
2. **Trained-feature reads fall to a width-free plateau of order the task rank.** On the primary read, seed mean:
   (a) fall: P_eff(n,2000) <= 0.5 P_eff(n,0) at every width; (b) width-free: max/min over n >= 256 at t = 2000 <= 1.25;
   (c) order k: P_eff(n,2000) in [k/3, 3k] = [1.33, 12] at n >= 256; (d) plateau: |P_eff(2000) - P_eff(1000)| <=
   15 % of P_eff(2000). Expected on the fast tasks. A slow-task cell whose loss at t = 2000 is still above 50 % of its
   t = 0 value is recorded NOT REACHED, not as a failure.
3. **The signal share floors proportional to lr.** Fast tasks. Floor = mean of s over t in {1000,1414,2000}. PASS:
   s(2000)/s(1000) in [0.5, 2] (a floor) at every lr, and the log-log slope of floor against eta over the three etas in
   [0.7, 1.3], at every swept width.

Controls. L: P_eff(n,t)/P_eff(n,0) in [0.9, 1.1] for all t at n >= 256 (primary read), P_eff(n,0) increasing in n, and
P_eff(1024,2000) within [0.5, 1.5] x the raw-input read's P_eff. R: the raw-input P_eff identical across n and t
(constant by construction on a fixed probe set; it checks the estimator, expected ~ 60 for d = 64, P = 1024 and
~ 64 P/(P+64) for tokens).

Overall: DONE if every prediction gets a verdict from complete data; NEGATIVE if a prediction fails its criterion on a
fast task; BLOCKED if the runs cannot complete. Runs cut for time are listed as missing, never imputed.
