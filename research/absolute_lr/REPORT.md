# Absolute base lr from data + graph, and graph ratios × one scalar (feasibility, 2026-11-18)

Two hypotheses on the same tiny models, both validation-only (nothing here feeds engine code):

- **H1 (absolute):** compute each architecture's optimal Adam base lr from model (Q) with the per-mode statistics
  (kernel spectrum λ, residual mass μ, gradient noise ν) measured at init, with no training.
- **H2 (owner's):** c*_g = D · r_g with r_g = 1/κ_g from the graph and init, and one data scalar D. Can D transfer
  across architectures?

## Setup

- Models: the demo skeleton `experiments/models/llama.py` (copied from `cl-131-demos` to `llama.py`). Width 64,
  depth 4, head_dim 16, vocab 64, T = 32. Layer patterns: dense (attention×4), `gdn×3, attention`,
  `kda×3, attention`. Parameters: 185k / 219k / 225k. PyTorch default init (SP).
- Data (`source.py`): an online synthetic language with a computable p*: a Zipfian bigram chain mixed with a lag-6
  copy (π = 0.3). H* = 2.46 nats, log K = 4.16. Every batch is fresh, so the population loss is exact.
- Training (`lm_sweep.py`): Adam (0.9, 0.99), ε = 1e-8, B = 16 sequences, 1000 steps, linear warmup over 50 steps,
  then constant lr. Metric: held-out excess CE (CE − H*) on 512 fixed sequences.
- Sweeps: half-octave grids, seeds 0–2 (init and data order). The optimum is a parabola in log lr through the best
  grid point of the seed-mean. Uncertainty: a bootstrap over seeds (68% interval).
- MLP control (`mlp_control.py`): a one-hidden-layer ReLU MLP (d = 16, width 512) on a 2048-point pool that *is*
  the population (batches of 16 drawn with replacement), MSE loss. The target is f0 plus a residual with an exact
  power-law mass μ([0,x]) = M x^{1/2} on the init tangent kernel. Variants: with and without fresh label noise
  σ = 2.

## H1: method (`lm_kernel.py`, `qrisk.py`)

- The CE's quadratic model at init is written in whitened output coordinates. With A Aᵀ = diag(p) − ppᵀ (so
  Aᵀl = √p (l − p·l)), the loss is ½|Aᵀδz + w|² with residual w = (p − target)/√p.
- One Gaussian sketch z per token row turns this into a scalar-output kernel problem with an unbiased loss. Each row
  r is one (sequence, position): s_r = z_r·Aᵀlogits_r and e_r = z_r·w_r.
- Kernel: K = Φ P Φᵀ / N, where P = 1/(√v + ε) is Adam's preconditioner frozen at init. v = ḡ² + Var/B comes from
  256 per-sequence gradients. So λ is the curvature per unit base constant, and the engine's κ is already inside it.
- Per mode, from the eigendecomposition:
  - μ_i = (v_i·e)²/2N, computed with the clean residual (p − p*, "oracle") or the one-hot residual ("observed").
  - ν_i = Var_n(ũ_iᵀ P^{½} g_n) over fresh per-sequence gradients.
  - This is the kernel-eigenbasis / residual-projection route, not the refuted gradient probe.
- Prediction: the argmin over c of the exact second-moment recursion of bias-corrected EMA momentum, with the same
  warmup, B and T as training. The recursion includes divergence. Also reported: (Q)'s closed form
  ρ* = (αaB/b)^{1/(α+1)}, with M and α fitted on the decade around 1/(2cT).
- Cost per architecture at N = 4096 rows: about 5–10 min on 2 threads and about 4 GB (Φ is N × P float32).
  N = 8192 was OOM-killed at a 12 GB working set.

## H1: results

### MLP control (exact population, linear-ish regime)

| run | predicted c* | measured c* (68% boot) | octaves off | min loss meas / pred |
|---|---|---|---|---|
| SGD, label noise σ=2 | 1.29e-3 | 1.49e-3 [1.30e-3, 4.36e-3] | −0.21 | 0.0444 / 0.0437 |
| Adam, label noise σ=2 | 2.81e-4 | 1.72e-4 [1.46e-4, 2.41e-4] | +0.71 | 0.0402 / 0.0391 |
| SGD, noiseless | 6.62e-3 | 3.99e-2 [3.43e-2, 4.81e-2] | −2.59 | 0.0083 / 0.0292 |
| Adam, noiseless | 7.17e-4 | 7.99e-4 [7.35e-4, 9.04e-4] | −0.16 | 0.0065 / 0.0222 |

- **SGD with additive noise matches.** The predicted optimum is right, and the whole measured loss-vs-lr curve
  matches the prediction within 2–10% from 8e-5 to 2e-2 (`logs/mlp_sgd_noisy.json`).
- **Adam with additive noise is 0.7 octave off.** The optimal loss is right; the error is Adam's adaptivity
  (the preconditioner is not frozen). At high lr Adam does better than the frozen model predicts.
- **Without label noise, (Q)'s additive-noise premise fails.** The pool target is realisable, so gradient noise
  shrinks with the residual (multiplicative noise). The noise term is overestimated about 3×, and SGD's optimum
  is missed by 2.6 octaves. Adam's 0.16-octave "match" in that case is a coincidence: its loss level is off 3.4×.
- **Sample count is not an issue here.** N = 128 of the 2048 points already gives 1.70e-3 (SGD) and 3.4e-4 (Adam).
  The MLP kernel is low-dimensional, so the window is resolved.

### Llama skeleton: predicted vs measured (N = 4096 rows, 3 init seeds)

| arch | predicted c*, oracle μ (seed mean, range) | observed μ | observed, floor-debiased | measured c* (68% boot) |
|---|---|---|---|---|
| dense | 1.60e-3 (1.57–1.64) | 2.56e-3 | 2.36e-3 | 2.16e-3 [1.95, 2.37]e-3 |
| GDN hybrid | 5.77e-4 (5.46–6.02) | 1.15e-3 | 9.6e-4 | 2.96e-3 [2.69, 3.42]e-3 |
| KDA hybrid | 5.40e-4 (5.28–5.53) | 1.04e-3 | 8.6e-4 | 2.88e-3 [2.77, 2.97]e-3 |

| ratio | predicted (oracle) | measured |
|---|---|---|
| dense / GDN | 2.77 | 0.73 [0.60, 0.86] |
| dense / KDA | 2.96 | 0.75 [0.70, 0.83] |

The predicted ratio is off by 1.9–2.0 octaves, in the wrong direction. The dense absolute value is within
0.4 octave, but that agreement is an artefact, as the next table shows.

**The prediction does not converge in N.** Oracle c* from the first n rows of the seed-0 kernel:

| N | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|
| dense | 1.59e-4 | 3.17e-4 | 7.10e-4 | 1.64e-3 |
| GDN | 7.2e-5 | 1.39e-4 | 2.78e-4 | 5.46e-4 |
| KDA | 7.9e-5 | 1.55e-4 | 2.88e-4 | 5.53e-4 |

c* ∝ N over three doublings, for every architecture.

- **Mechanism.** With Adam preconditioning the kernel trace is large: tr K = 4.8e4 (dense), 1.0e5 (GDN), 9.3e4
  (KDA), per unit constant. At N = 4096 the empirical spectrum's bulk sits at λ ~ 1–10 (median 6.3, λ_min
  0.2–1.0). The horizon window 1/(cT) is 0.35–0.5 at the measured optima. Directions below the bulk are not
  resolved, so the residual mass that lives in the window is assigned to modes at the floor λ_f ∝ tr K / N.
  The predicted bias term then vanishes once c·λ_f·T ≳ 1, and so c* ∝ N / tr K.
- **What that means for the ratio.** The predicted ratio is N-stable, but it is a trace ratio, not a window
  statistic. The hybrids' trace is twice dense's, mostly from the delta mixers' q/k/v projections (λ_max 4259,
  trace 4.6e4; κ ≈ 70–80 with large seed scatter). That doubling is exactly the factor that makes the predicted
  ratio about 3 where the measured one is 0.74.
- **The power-law fits** (α̂ = 2–4.5) are fits to the floor, not to the target. The closed form agrees with the
  exact risk where it is defined (within 30%), and inherits the same artefact.

**Sample count needed for the window.** Resolving λ ≈ 1/(c*T) requires the floor tr K / N to sit below it:
N ≳ c*·T·tr K.

| arch | N ≳ c*·T·tr K | share of the run's 512k training tokens |
|---|---|---|
| dense | 2.2e-3 × 1000 × 4.8e4 ≈ 1e5 rows | 20% |
| hybrids | ≈ 3e5 rows | 55% |

- At that N, Φ alone is 80–250 GB, and the N²P kernel product (≈ 2–20 PFLOP) costs as much as or more than the
  whole 39-run sweep (≈ 2.4 PFLOP).
- The requirement scales with T: the window holds the modes learnable within the horizon, and there are about
  c·T·tr K of them. So the kernel route is not cheaper than sweeping at this scale.
- The observed (one-hot) residual inflates μ about 1.6× through label noise (an observed χ² of 45 vs 6.5 for
  oracle). Median-floor debiasing removes only part of it. On real data, where p* is unknown, this noise floor
  competes with the window signal.

### Feature learning (N = 2048 for all rows; validation-only checkpoints of the tuned run)

| state | dense c* | GDN c* | KDA c* | GDN λ_max | KDA λ_max |
|---|---|---|---|---|---|
| init (k = 0) | 6.77e-4 | 2.86e-4 | 2.85e-4 | 2817 | 1132 |
| k = 1 | 6.77e-4 | 2.91e-4 | 2.92e-4 | 1232 | 1291 |
| k = 10 | 6.61e-4 | 2.83e-4 | 2.86e-4 | 783 | 2396 |
| k = 100 | 8.54e-4 | 4.87e-4 | 4.83e-4 | 847 | 280 |
| first-step proxy (theory-only, at the init prediction) | 6.71e-4 | 2.91e-4 | 2.89e-4 | 633 | 6608 |

- For k ≥ 1 the prediction uses the remaining horizon (T − k).
- At k = 100 the prediction moves by +0.33 octave (dense) and +0.77 octave (hybrids). Part of the hybrid move is
  that the delta mixers' huge-curvature init directions are transient. The hybrids' trace falls about 20%, so the
  predicted ratio narrows from 2.4 to 1.75. That is still the wrong direction.
- Using the checkpoint's own Adam v̂ instead of a recomputed v at k = 100 changes little: dense 8.60e-4,
  GDN 5.57e-4 (`logs/adam_v_diag.txt`). The preconditioner estimate is not the problem.
- The first-step proxy moves nothing (under 2%). One step at a predicted lr of about 7e-4 barely changes the
  kernel.
- Feature learning by step 100 moves the prediction less than one doubling of N does, and less than the 2-octave
  ratio error.

### Per-group (block-diagonal premise)

At N = 4096 each group's own-kernel c*_g lies between 9e-3 and 0.3 (dense) and between 1.8e-3 and 0.24 (GDN):
4–200× the global prediction. Each group kernel has a smaller trace and so a lower floor. These per-group numbers
are floor artefacts too, and they cannot test Proposition 1's decomposition at a feasible N. (`logs/summary.json`.)

### H1 verdict

- (Q)'s machinery is right where its premises hold: the MLP control with additive noise, SGD exact, Adam within
  0.7 octave.
- On the LM it fails, for a measurable reason. The horizon window λ ≲ 1/(cT) lies under the empirical kernel's
  floor unless N ≳ c·T·tr K. That is a large fraction of the training tokens, at N × P memory. Below that N the
  prediction is c* ∝ N / tr K, an artefact that gets the dense/hybrid ratio wrong by 2 octaves.
- Secondary breaks, each smaller than this one: Adam adaptivity (0.7 octave on the control); multiplicative noise
  where the task is realisable; label noise in the observed residual; feature learning (≤ 0.8 octave by step 100).
