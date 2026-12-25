# F200-V01 pre-registration (frozen before any run)

Question: is a sweep-free, step-level check of the sign-action law (`finite_width.SignAction`, P300 (8)/(10)) viable on
the dense Llama replica at the CPU shape?

## Setup (fixed, nothing tuned)
- `experiments.release_models.config("llama dense", cpu=True)` with `width` in {64, 128, 256, 512}, `batch_seqs=8`
  (T = 128 uses, the traced CPU shape), `weight_decay=0` (decoupled decay is an additive non-gradient term),
  `log2_lr=-10` (one value, never swept), seeds {0, 1, 2}. Built by the shipped path `release.arms.build`
  (engine init, `param_groups`), stepped by `torch.optim.AdamW` on the groups, constant lr, 32 steps.
- Data: a fixed first-order Markov chain over the 256 ids (logits 3 N(0,1), generator seed 1234), fresh batch per step,
  next-token cross-entropy (mean).
- Classes: the `nn.Linear` matrices by role, pooled over the 4 blocks: wq, wk, wv, wo, w1, w3, w2, and the head `out`.
  (The embedding is a lookup with fan-in 1: not a fan-in read, excluded.)
- Per matrix at steps t in {1, 8, 32}: x = its input (T x n), d = its output cotangent (T x m) on step t's batch;
  `A_meas = RMS(dW x) / lr_group` (dW the executed AdamW step, lr the engine's group lr);
  `P_eff = from_kernels(x x'/n, d, coordinates=n)` (a refusal at the 1/n floor is counted and dropped);
  `u = eps_group / sqrt(mean v_hat_t)`; `A_pred = sqrt(SignAction(P_eff, u).action_sq(n, mean x^2))`;
  `rho = log2(A_meas / A_pred)`. "P_nu" in the task is read as this step-t P_eff (kernels at the step whose v_hat
  normalises); meeting h = `SignAction.meeting` (= (pi/2) P - 1 at u = 0).
- Statistics per class and step: level = mean rho; residual slope b = OLS slope of rho on log2 n over the 4 widths,
  per seed (blocks pooled first), reported mean +- SE over 3 seeds; and rho split by side (n < h vs n >= h).

## Frozen predictions
1. Step 1 (the law's scope): every class |level| <= 0.15 and |b| <= 0.06; no side dependence (|rho_before - rho_after|
   <= 0.15). The measured slope d log A / d log n is below 1 by the law's deficit, i.e. the asymptotic law (slope 1)
   would fail where widths lie before / near h.
2. Steps 8, 32 (the law is stated advisory there): the engine's law at the step's P_eff does NOT hold in level:
   rho < -0.3 for most classes (bias-corrected momentum over fresh batches: per-unit-lr update RMS < 1 and only part
   of the update is coherent with the current batch). Slope b: not predicted by the engine; I record it and expect
   |b| > 0.06 for at least some classes. If so, the step-level check is viable at step 1 only.
3. Plant: the executed lr of class w1 is multiplied by (width/64)^(1/4) (lr exponent +1/4) while the statistic keeps
   the engine's lr. Step 1: b(w1) = clean b + 0.25 within 0.02 and exceeds 3 SE; every other class unchanged
   (|delta b| < 0.01). Steps 8, 32: b(w1) - clean in [0.15, 0.35].
4. Control (one sign-stepped matrix, T = 64, m = 512, n in {64, 128, 256, 512}, Gaussian cotangents, 3 seeds):
   - Gaussian inputs, law at the population P = T: |b| <= 0.02 (the law is exact there).
   - Gaussian inputs, law at the uncorrected sample-Gram plug-in P: a finite-size slope, b <= -0.05 (the 1/n self term
     counted twice), removed by `coordinates=n`.
   - Haar-orthogonal inputs (Gram exactly I, plug-in P = T at every n, no self term): my derivation, frozen:
     A^2 = (2/pi) n^2/T + (1 - 2/pi)(1 - 1/T) n^2/(n - 1). Against this Gram-conditional form |b| <= 0.02 (no
     finite-size slope); against the engine's Gaussian law at P = T the level is low before the meeting (own term
     1 - 2/pi of the Gaussian one), which I report.

## Decision rule
Viable (DONE) iff 1, 3 (step 1) and 4 hold. NEGATIVE if the step-1 clean statistic misses its band in level or slope
for a class, or the plant is not separated. Past step one is reported as viable only if 2's level miss does not occur.
