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

## H2: graph ratios × one scalar (c*_g = D / κ_g)

### Method

- **κ_g** (`kappa.py`, `logs/kappa.json`): the RMS logit step per unit base constant along group g's
  frozen-preconditioner Adam update. It is a float64 central difference on a 64-sequence probe, RMS over 4
  minibatches, computed per init seed. Groups: embed, gains, head, mix_qkv, mix_out, mix_gates (delta mixers only),
  mlp_in, mlp_out.
  - Dense: embed 0.93, gains 0.70, matrices 10–16.
  - Hybrids: embed 4.7–5.3 and mix_qkv 68–81, both with large seed scatter (±50–75%); other matrices 9–21.
  - No exposure factor applies (no routed groups).
- **Families**, each swept with a 9-point half-octave grid × 3 seeds (`logs/h2_*.jsonl`, `run_h2_phase1.sh`):
  - **uniform**: one lr everywhere (the H1 sweep);
  - **kappa**: every group at D/κ_g;
  - **engine**: the engine's derived Adam lr rules at one shared base lr. They were traced by the engine itself
    (`engine_rules.py`, `logs/engine_rules.json`) at the release sweep's trace bases, width (256, 512). That gives
    multiplier 4 on the n⁻¹ matrices, 1 on embeddings, gains, convs and decay bias, and 1 on dense's L⁻¹n⁻¹ outputs.
  - Caveat on the engine family: only the lr rules were applied, on PyTorch init. At the target the engine's
    ratios depend on the trace base: at the smallest traceable base (64, 128) they are all 1 except dense's L⁻¹ = ¼.
- **Free reference**: a one-pass coordinate sweep over 4 classes (embed, head, mix = all mixer groups,
  mlp = in + out), with factors {¼, ½, 2, 4} at each arch's best D, then the per-class winners jointly
  (`run_h2_phase2.sh`, `h2_joint.py`). The reference is the best 3-seed configuration of everything measured
  (coordinate configs plus each family's best). It is a lower bound on what free tuning reaches. The embed factor
  4 sits at the coordinate grid's edge.
- **Regrets** are paired by seed (same init, same data order) and reported as mean ± SE in excess CE.

### Results (`logs/analyze_h2.md`)

| arch | best loss: uniform | kappa (tied D) | engine | free reference | its setting |
|---|---|---|---|---|---|
| dense | 0.2655 ± .0045 | 0.2710 ± .0070 | 0.2717 ± .0060 | 0.2589 | kappa, D=0.025, embed ×4, head ×½ |
| GDN | 0.2544 ± .0034 | 0.2588 ± .0114 | 0.2769 ± .0034 | 0.2512 | kappa, D=0.035, embed ×4 |
| KDA | 0.2477 ± .0044 | 0.2681 ± .0104 | 0.2788 ± .0010 | 0.2477 | uniform, lr 2.83e-3 |

| arch | regret vs free: kappa (tied D) | uniform | engine | coordinate signal (largest move) |
|---|---|---|---|---|
| dense | **+0.0121 ± 0.0018** | +0.0066 ± 0.0078 | +0.0128 ± 0.0080 | embed ×4: −0.008; mix ×¼: +0.027 |
| GDN | +0.0076 ± 0.0037 | +0.0032 ± 0.0090 | +0.0257 ± 0.0134 | embed ×4: −0.008; mix ×½: +0.039 |
| KDA | +0.0204 ± 0.0148 | 0 (is the reference) | **+0.0311 ± 0.0037** | embed ×4: −0.016; mix ×½: +0.051 |

The coordinate signal is relative to that arch's tied-D loss. For scale, the uniform family's own seed SE is
about 0.004.

**Cross-architecture transfer.** Each hybrid is run at dense's best grid value, with its own κ ratios (or the
family's own rule) and no retuning:

| family | hybrid | own optimum, octaves from dense's | regret vs hybrid's own best in the family | regret vs free |
|---|---|---|---|---|
| uniform lr | GDN | +0.46 | +0.0047 ± 0.0021 | +0.0079 ± 0.0110 |
| uniform lr | KDA | +0.42 | +0.0106 ± 0.0039 | +0.0106 ± 0.0039 |
| kappa (D) | GDN | +0.82 | +0.0093 ± 0.0080 | +0.0169 ± 0.0107 |
| kappa (D) | KDA | +1.28 | +0.050 ± 0.056 | +0.071 ± 0.069 |
| engine (base lr) | GDN | −0.12 | 0 (same grid point) | +0.0257 ± 0.0134 |
| engine (base lr) | KDA | −0.21 | 0 (same grid point) | +0.0311 ± 0.0037 |

### H2 verdict

- **Within an architecture, the one-scalar family r_g = 1/κ_g loses to plain uniform lr on all three models.**
  Its best loss is 0.004–0.020 worse. Its regret against the free reference is +0.012 ± 0.002 on dense (6σ) and
  +0.008 ± 0.004 on GDN; KDA is noisy (+0.020 ± 0.015).
- **The misallocation is the embedding.** Every architecture wants it at ≥ 4× its 1/κ share (≥ 2 octaves, at the
  grid edge), which is already 5–11× the uniform lr. The mixer groups sit at their κ share or above: ×½ costs
  +0.02 to +0.05.
- **Where the extra embedding demand comes from.** The embedding moves the logits least per unit step
  (κ = 0.9 on dense), yet it carries the most target structure: the bigram table is an embed → head map. In
  Theorem S terms that is the per-group signal-mass factor M_g^{1/(α+1)}, which a graph-only r_g omits by
  construction. So D is not one scalar: a data share per group sits on top of the graph ratio.
- **D does not transfer.** Dense's D is 0.8 (GDN) and 1.3 (KDA) octaves below the hybrids' own optima, which is
  worse than transferring a uniform lr (0.4–0.5 octave).
- **What breaks it: init-time κ for the hybrids.** Their κ_embed (≈ 5 vs 0.9) and κ_mix_qkv (≈ 75) run through
  the delta mixers' normalised q/k paths. These are high-sensitivity directions that H1's feature check shows to be
  transient: GDN λ_max falls from 2817 to 847 by step 100. So the hybrids' 1/κ ratios under-allocate the embedding
  further, and D must rise to compensate. The κ scatter across seeds (±50–75%) also makes the family's loss
  noisier: seed SE 0.007–0.011 vs 0.004 uniform.
- **The engine's rules at the release bases have the most stable base lr across architectures** (−0.1 to −0.2
  octave, inside one grid step). That fits their being exponent rules: no data and no init statistic enters.
  But their ratios (hidden matrices ×4 against embeddings ×1) point against the measured embedding demand, so
  their family best is the worst: regret +0.013 / +0.026 / +0.031.

## Side by side

| | H1: absolute from data + graph | H2: graph ratios × one D |
|---|---|---|
| works | MLP control with additive noise (SGD −0.2 octave, whole curve; Adam +0.7 octave) | nowhere better than uniform here |
| dense absolute / within-arch | 0.4 octave, but unconverged (c* ∝ N) | tied-D regret +0.012 vs free (embed under-allocated ≥ 2 octaves) |
| dense → hybrid | predicted ratio 2.8–3.0 vs measured 0.73–0.75 (2 octaves, wrong sign) | D off by 0.8–1.3 octaves; regret +0.009 / +0.05 |
| main break | horizon window below the kernel floor unless N ≳ c·T·tr K (20–55% of training tokens) | per-group signal mass M_g (embedding); transient init κ in the delta mixers |
| secondary | Adam adaptivity, multiplicative noise, label-noise floor, feature learning (≤ 0.8 octave by step 100) | κ seed scatter; free reference is a lower bound (one-pass coordinate, grid edge) |

## What the next math prompts should attack

1. **Window-resolution bound (H1's blocker).** For an empirical kernel with P ≫ N features, either prove that
   estimating μ([0, 1/(cT)]) needs N ≳ c·T·tr K samples, or construct an estimator that beats it. Candidates: a
   Marchenko–Pastur / free-deconvolution estimator for the residual-weighted spectral measure, or trace moments
   tr(K^j e eᵀ). This is the sample analogue of Theorem I.
2. **Per-group signal share from the graph?** H2 fails exactly by the M_g^{1/(α+1)} factor. When does a structural
   premise fix a group's residual share (as C1's conserved mode does)? A lookup feeding a linear head is the test
   case. And how large is the share for embeddings versus mixers?
3. **(Q) with an adaptive preconditioner.** Explain Adam's 0.7-octave gap on the exact-kernel control, and the
   delta mixers' transient curvature (λ_max ÷3 in 100 steps). Candidate starting points: a sign-descent limit, or
   P_t tracking the gradient noise.
4. **Noise model.** Find ρ* when b(t) tracks the residual (multiplicative, realisable tasks) plus an aleatoric
   floor. The noiseless control misses by 2.6 octaves under additive (Q).
5. **κ at which state?** Define κ_g along the training trajectory (or averaged over the horizon) rather than at
   init, and state when the init value is a valid proxy (it is not for normalised-q/k delta mixers).

## Files

- Scripts:
  - `source.py`, `llama.py` (copied from `cl-131-demos`);
  - H1: `lm_kernel.py`, `qrisk.py`, `lm_sweep.py`, `mlp_control.py`, `analyze.py`;
  - H2: `kappa.py`, `engine_rules.py`, `h2_joint.py`, `analyze_h2.py`;
  - drivers: `run_*.sh`.
- Raw logs: `logs/` (sweeps `*.jsonl`, kernel and MLP logs, `summary.json`, `h2_summary.json`, `analyze_h1.md`,
  `analyze_h2.md`).
- Kernel `.npz` files and checkpoints are in the gitignored `data/` and are regenerated by the drivers.
- Cost: about 6 CPU-hours on 4 cores. Kernels: 5–23 min each at N = 4096. LM runs: 30 s (dense) to 100 s (hybrids)
  per 1000 steps on 1 thread.
