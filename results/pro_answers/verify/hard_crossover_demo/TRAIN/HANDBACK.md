## TRAIN worker report: kernel numbers along real training, and the base-lr width drift (CPU shape, real FineWeb-Edu text)

The harness does not take a REPORT.md, so this message is the full report. Everything is in `<scratch>/work/TRAIN/`:
- **Code:** `common.py` (model build, data, training loop), `kernels.py` (estimators), `partA.py`, `partB.py`, `check_trace.py`, `analyzeA.py`, `analyzeB.py`, `compareW.py`.
- **Raw rows:** `A_w256.json`, `A_w512.json`, `B.jsonl`.
- **Full tables:** `A_w256.tables.md`, `A_w512.tables.md`, `W_compare.md`, `B.tables.md`.
- **Logs:** `A_w256.log`, `A_w512.log`, `B.log`.

Everything below is [numerical]. I did not edit the repo, touch git, or run pytest, lake or lean.

### Setup and every deviation from the demo protocol
- **Path.** This is the shipped path: `experiments.demos.plan.config("dense","engine",…)`, then `experiments.release.arms.build` (engine trace, `derive_for` under ADAM, MultiplierFree, `traced.init_`, `traced.param_groups`). The optimizer is `torch.optim.AdamW(groups)`. The schedule, EMA update and swap are the release `train.py` functions `_schedule`, `_ema_update` and `_swap`. There is no clipping (Engine arm).
- **Rules at the proxy.** At width 256 every group comes out at lr = base lr, eps 1e-8, wd 0.1, betas (0.9, 0.95). The width proxy is 256 (`trace_axes width [256, 512]`). The batch/tokens reference is the run's own, so those ratios are 1.
- **Deviation 1: trace check off.** The trace's graph-equals-model check is a float64 double-backward at V = 50304, and it exceeds the 5 GB cap (the watchdog killed it at 5.05 GB). The derivation at V = 50304 therefore runs with `check=False`, through a wrapper around `arms.trace` in `common.py`. `check_trace.py` ran the same check (`check=True`) on the same skeleton at V = 1024 and V = 4096: both passed, with `unresolved == []`. The trace example uses 1 sequence (`reference.trace_seqs=1`); the demo uses 8×1024. This affects memory only.
- **Deviation 2: shape.**
  - S = 128, B = 8 sequences, i.e. 1024 positions per step. One step at width 256 takes about 1.2–1.4 s; B = 16 already took 2.2 s.
  - Depth 4, V = 50304, fp32 on CPU, 2 torch threads, one run at a time.
- **Deviation 3: head dim.**
  - Part A uses head dim 64, the demo's rule: 4 heads and 1 kv head at width 256, 8 and 2 at 512.
  - Part B uses **head dim 16 at all widths**. With head dim 64, widths 64 and 128 give kv_heads = max(1, heads//4) = 1 instead of width/4. `traced.init_` then refuses: "blocks.0.mixer.wk.weight: (64, 64) is not its shape at scale width 64". Width 64 would also be 1 head. With head dim 16, every width 64–512 lies on the traced power law.
- **Deviation 4 (important): EMA half-life.** All runs used half-life **32 steps**, `plan.EMA_HALFLIFE`, which `plan.config` sets and I did not override. You asked for steps/16, i.e. 16 for Part A and 8 for Part B. So Part B's evaluated EMA weights average over a quarter of the run instead of 1/16. I found this too late to rerun.
- **Data.** Training windows are uniform random offsets in the first 132M tokens. Validation is 128 fixed windows (seed 4242) from the last 2M tokens. Within a seed, all lrs see the same data order and the same init.
- **Part A losses.** The final EMA-weights validation loss of the Part A width-256 run was **not recorded**: a stop-hook bug raised before evaluation. Use these instead:
  - Raw-weight probe loss (B = 32, train split): 10.99 (t=0), 8.42 (8), 7.96 (32), 7.33 (128), **6.85 (t=256)**.
  - Train-batch log at steps 16–128: 8.52, 8.45, 7.20, 7.52, 7.85, 7.76, 7.55, 7.18; at steps 144–256: 7.49, 7.11, 7.33, 6.69, 6.81, 6.91, 6.92, 7.28.
  - So the loss ends about 0.8 nats below the unigram entropy (7.66), after a plateau near it over steps 48–128. I did not run a 3-lr pre-pass. Part B's width-256 grid (head dim 16, T = 128) puts the optimum at log₂ lr ≈ −8.0, i.e. the centre 2⁻⁸.

### Part A: kernel numbers along one run
Width 256, T = 256, base lr 2⁻⁸, seed 1. Wall-clock 588 s.

Estimators, at frozen weights, with probe batches independent of training:
- Gradient pairs G, G′ at B = 8 and separately at B = 32.
- Held-out inputs X″ from the validation split.
- (i) P300 in-batch P_eff, the `first_step.kernels` estimator with the `law.inv_p` 1/n correction.
- (ii) ρ², pooled from 4 independent B = 8 batches (unbiased pair products), plus the row median.
- (iii) P_Ḡ = 1/(χ_raw − 1/n), pooled.
- (iv) P_x from the cross-batch Gram, d²-weighted, minus 1/n.
- The head's row statistics use 2048 random vocab rows.
- Rows "b1-3" are geometric means over blocks 1–3.

The full per-kind tables, including the B = 32 versions, the row medians and the unweighted P_x, are in `A_w256.tables.md`.

**Selected rows. Each cell is ρ² / P_x / P_Ḡ, training batch B = 8:**

| kind | t=0 | t=2 | t=8 | t=32 | t=128 | t=256 |
|---|---|---|---|---|---|---|
| b0.wq | .038/141/40 | .060/162/50 | .069/122/60 | .027/144/∞ | .016/1950/105 | .005/1600/∞ |
| b0.wo | .31/88/17.5 | .68/54/8.5 | .029/83/∞ | .023/7.3/4.4 | .24/36/6.7 | .010/27/10 |
| b0.w1 | .19/143/42 | .30/143/49 | .012/321/9.7 | .028/114/27 | .045/810/82 | .007/1170/∞ |
| b0.w2 | .23/144/41 | .34/92/33 | .046/14/4.2 | .39/7.4/4.0 | .45/11/8.4 | .003/15/2.4 |
| b1-3.wq | .037/145/35 | .064/160/44 | .11/2.8/1.0 | 1.3/2.6/1.5 | .25/3.5/3.0 | .078/5.0/3.5 |
| b1-3.wo | .47/55/11 | .89/20/4.6 | .71/1.1/1.0 | 2.3/1.3/1.2 | .89/1.9/1.3 | .31/2.6/1.8 |
| b1-3.w1 | .23/142/39 | .21/138/49 | .43/1.4/1.1 | 4.7/1.8/1.3 | .66/2.8/2.9 | .40/4.2/2.6 |
| b1-3.w2 | .21/144/40 | .21/100/36 | .72/1.1/1.1 | 3.2/1.2/1.1 | .65/2.6/2.5 | .43/6.0/3.9 |
| head | .23/159/37 | .34/152/30 | 1.2/1.06/1.04 | 1.1/1.4/1.2 | .28/3.0/2.8 | .12/4.5/2.5 |

**In-batch P_eff (P300 estimator, B = 8):**

| kind | t=0 | t=2 | t=8 | t=32 | t=128 | t=256 |
|---|---|---|---|---|---|---|
| b0.wq | 104 | 119 | 82 | 114 | 434 | 414 |
| b0.wo | 19.5 | 13.9 | 11.5 | 5.7 | 18.6 | 25.7 |
| b0.w1 | 92 | 100 | 44 | 80 | 258 | 362 |
| b0.w2 | 78 | 55 | 7.0 | 6.1 | 11 | 12.7 |
| b1-3 Q/K/V/MLP | 67–101 | 53–118 | 1.2–4.7 | 1.2–3.8 | 3.5–6.7 | 4.3–7.7 |
| b1-3.wo | 14.8 | 7.8 | 1.2 | 1.3 | 2.2 | 2.8 |
| head | 38 | 24 | 1.02 | 1.23 | 1.9 | 3.0 |

**Top-1 eigen-share of the held-out (uncentred) input covariance.** This is the T2 S1 spike check:
- Blocks 1–3 and head inputs: 0.05 (t=0, 2), then **0.64–0.97 at t=8**, 0.69–0.92 (t=32), 0.49–0.73 (t=128), 0.31–0.59 (t=256).
- Block-0 Q/K/V/w1/w3 inputs (normalised embeddings): about 0.045–0.05 throughout. Their unweighted P_x stays 115–145 at every t.

**Softmax (B = 32 probe):**

| t | loss | Σπ̄² | 1/Σπ̄² | mean_p Σπ_p² | V_eff^H(π̄) |
|---|---|---|---|---|---|
| 0 | 10.99 | 2.0e-5 | 50070 | 2.8e-5 | 50075 |
| 2 | 10.75 | 2.0e-5 | 49760 | 2.7e-5 | 49760 |
| 8 | 8.42 | 0.0137 | 73 | 0.0176 | 76 |
| 32 | 7.96 | 0.0027 | 366 | 0.0102 | 371 |
| 128 | 7.33 | 0.0068 | 147 | 0.0283 | 150 |
| 256 | 6.85 | 0.0064 | 156 | 0.0313 | 160 |

**M2: population-gradient correlation.** The statistic is ⟨G_t, G′_{t+Δ}⟩/√(⟨G_t,G′_t⟩⟨G_{t+Δ},G′_{t+Δ}⟩), with 4 B = 8 batches per time; the full table is in the tables file.
- Δ = 1: 0.6–1.0 for nearly every kind (estimates up to 1.4 occur).
- Δ = 4: mostly between −0.9 and +0.5. It is negative for most block 1–3 kinds at t = 32 (−0.5 to −0.85).
- Δ = 16 and 64: about 0 ± 0.5. At t = 0, Δ = 64: |corr| ≤ 0.3, with b0.wk at 0.28.
- So the population gradient's correlation time at this lr and batch is **about 1–4 steps**. Several Δ = 4 values are significantly negative, which looks like oscillation, not decorrelation.

**ρ² along training** (every M2 time, in the tables file):
- It swings by 10–100× between adjacent steps. For example, b1-3.w1 reads 0.43, 0.81, 5.7, 2.9, 1.3, 6.8, 4.7, 25 at t = 8, 9, 12, 16, 18, 24, 32, 33.
- At t = 0, the B = 32 estimate is (3.5–4.2)× the B = 8 one, as expected. At t = 8 and t = 128 the two do not scale ×4, and some B = 32 values are 0.005 or ∞. After step 2 the ρ² estimator is heavy-tailed or noise-limited at these batch sizes.

**Fans: T2 formulas evaluated on the measured inputs** (ρ² 4-batch at B = 8, P_Ḡ pooled at B = 8, P_x d²-weighted). h_acc(run) uses T_eff = 177, the schedule with EMA half-life 32 over 256 steps; h_∞ = P_Ḡ − 1 or more. Geometric means per kind:
- **t = 0 and t = 2.**
  - h_in: 120–185 (Q/K/V/MLP readers), 21–30 (wo), 37–59 (head).
  - h1 (fresh step 1): 81–254.
  - h_acc(20): 39–96. h_acc(run): 33–60 for readers and the head, 4–17 for wo.
  - T_mix = P_Ḡ/(ρ²P_x): 0.2–10 steps.
- **t = 8, 32, 128, 256, blocks 1–3 and head.** Every fan is ≤ 12 (h_in ≤ 11; h_acc ≤ 8; many below 1).
- **Block-0 w2 and wo.** h_acc 3–20.
- **Block-0 readers (wq, wk, wv, w1, w3; token-determined inputs).**
  - t = 8–128: h_acc(run) between 12 and 140. The largest is b0.wq at t = 128: 140, with h1 = 2410, because ρ² = 0.016 and P_x = 1950.
  - t = 256: P_Ḡ is ∞ for b0.wq, w1 and w3 (χ ≤ 1/n, so undetermined). b0.wk reads h_acc(run) 85, b0.wv 67.
- **Maximum finite h_acc(run) over all kinds and t at width 256: 140.**

### Part A at width 512 (premise W)
Same schedule (256 steps), stopped at t = 128, probes at t ∈ {0, 8, 128}. Wall-clock 522 s.

The first attempt crashed at the 5 GB cap during the t = 8 probe because stored gradients were held too long. It was fixed by freeing the probe gradients earlier (`del extra, gs`, `G1 = G2 = None` in `partA.py`) and rerun. Side by side 256 vs 512 is in `W_compare.md`.

- **t = 0: matches within estimator noise.** Per-kind ρ² (B = 8) ratios 512/256 are 0.74–1.21. P_x is within about 13%, except b1-3.wo (55 vs 90). P_Ḡ is within about 20%, except b0.wk (54 vs 28). P_eff_in is within about 10%.
- **t = 8.** Blocks 1–3 and head agree: P_x 1.0–1.5 vs 1.0–1.2 and P_Ḡ 1.0–1.5 vs 1.0–2.4 (b1-3.wq 2.8/10 and wv 6.8/17 are the outliers). The top-1 eigen-share is 0.64–0.97 at both widths. Block-0 ρ² differs by up to 10× (wq 0.069 vs 0.63). So does b0.wo P_Ḡ (∞ vs 2.3).
- **t = 128.** Blocks 1–3 and head agree within about 2×: P_x 1.9–7.0 at both widths, P_Ḡ 1.3–8.3 vs 2.1–4.0. Block-0 wq and wk disagree: P_Ḡ 105/∞ at 256 vs 541/441 at 512. Their ρ² is 0.004–0.03, so these estimates sit at the noise floor. Block-0 wq/wk h_acc(run) at width 512, t = 128: **860 and 344**.
- **Probe loss.** 10.99/10.91 (t=0), 8.42/8.36 (t=8), 7.33/7.39 (t=128).

### Part B: base-lr optimum vs width, Engine arm
- **Shape and grid.** T = 128 steps (warmup 2%, cosine to 10%), head dim 16, B = 8 × S = 128. EMA half-life 32 (deviation 4). Final EMA-weights loss on 128 fixed validation windows. Half-octave grid −9.5 … −6.5 (7 points, centred on width 256's optimum, which seed 1 put at −7.97).
- **Seeds.** Seeds 1 and 2 at widths 64, 128 and 256. Width 512: seed 1 only, 5 points (−9 … −7), for lack of time.
- **Wall-clock per run:** width 64 86–97 s, 128 118–144 s, 256 158–211 s, 512 371–377 s.

| log₂ lr | w64 s1/s2 | w128 s1/s2 | w256 s1/s2 | w512 s1 |
|---|---|---|---|---|
| −9.5 | 7.638 / 7.602 | 7.531 / 7.506 | 7.493 / 7.459 | – |
| −9 | 7.576 / 7.543 | 7.490 / 7.448 | 7.439 / 7.416 | 7.417 |
| −8.5 | 7.521 / 7.469 | 7.431 / 7.435 | 7.386 / 7.367 | 7.455 |
| −8 | 7.465 / 7.425 | 7.414 / 7.399 | 7.361 / 7.367 | 7.369 |
| −7.5 | 7.484 / 7.454 | 7.420 / 7.439 | 7.380 / 7.447 | 7.382 |
| −7 | 7.511 / 7.455 | 7.446 / 7.405 | 7.483 / 7.575 | 7.474 |
| −6.5 | 7.561 / 7.526 | 7.669 / 7.603 | 7.544 / 7.461 | – |

Parabola optimum (min ± 1, `release.analyze.parabola_fit`), log₂ lr*:

| width | seed 1 | seed 2 | seed-mean curve | sd over seeds |
|---|---|---|---|---|
| 64 | −7.879 | −7.951 | −7.914 | 0.051 |
| 128 | −7.883 | −8.013 | −7.984 | 0.092 |
| 256 | −7.970 | −8.248 | −8.150 | 0.197 |
| 512 | −7.814 | – | – | – |

Drift in octaves per doubling (positive means the optimum rises with width):

| pair | seed 1 | seed 2 | seed-mean curve |
|---|---|---|---|
| 64→128 | −0.004 | −0.062 | −0.069 |
| 128→256 | −0.086 | −0.234 | −0.166 |
| 64→256 | −0.045 | −0.148 | −0.118 |
| 256→512 | +0.156 | – | – |
| 64→512 | +0.022 | – | – |

- **Overall slope.** A least-squares fit of the 7 per-seed optima on log₂ width (64–512) gives **−0.011 ± 0.056** oct/doubling. Over 64–256 alone it gives −0.097 ± 0.059.
- **Resolution, honestly stated.**
  - The pooled per-seed sd of an optimum is 0.13 octaves. With 2 seeds, a per-doubling drift over 2 doublings has SE ≈ 0.06.
  - Only a drift of about 0.12–0.15 oct/doubling or more is detectable (2σ). A drift at τ = 0.083 cannot be confirmed or excluded.
  - Point-to-point loss noise near the optimum is about 0.02–0.07 nats. Width 256 seed 2 is non-monotone (7.575 at −7, 7.461 at −6.5), and width 512 is non-monotone at −9 vs −8.5.
- **Cross-check on the last-8 raw train-batch losses** (`analyzeB_train.py`). Widths 64 and 256 give the same endpoints (−0.11 oct/doubling). Width 128 moves to −7.16, so this readout is too noisy to use.
- **Scope.** This is a CPU-shape analogue: 1024 positions per step, not 262,144; widths 64–512, not 256–2048; 128 steps; losses near the unigram plateau (7.36–7.64). These numbers are not extrapolated to the demo.

### Which premise each number bears on (no interpretation beyond the numbers)
- **M2 (slow weights) / population-gradient correlation time.** Measured cross-time correlation is about 0.6–1.0 at Δ = 1 and about 0 (or negative) by Δ = 4–16. So T_eff in L4 would be capped at a few steps, not the run's 177.
- **Does P_Ḡ rise or fall in training?**
  - Position-mixed matrices (blocks 1–3 everywhere, block-0 wo and w2, head): it **falls**, from 31–54 (wo 11–18) at t ≤ 2 to 1–8 from t = 8 on. This coincides with the input covariance's top-1 eigen-share rising from 0.05 to 0.3–0.97, and with P_x falling from 140–190 to 1–8.
  - Block-0 token-input readers: P_Ḡ stays 25–105, or becomes undetermined (χ ≤ 1/n) as ρ² falls to 0.004–0.03.
- **Premise W (ρ², P_x, P_Ḡ width-independent).**
  - At t = 0: holds within about 10–25% between 256 and 512 (outliers b1-3.wo P_x and b0.wk P_Ḡ, up to 2×).
  - At t = 8 and 128: holds within about 2× for blocks 1–3 and the head. Block-0 ρ² and its low-SNR P_Ḡ differ by up to 10×. That is noise-limited, so W is not decided for those.
- **Whether h_acc stays below 256.**
  - Width 256: every finite h_acc(run) is ≤ 140, and every finite h_acc(20) is ≤ 379 (b0.wq at t = 128; the rest ≤ 199).
  - Width 512, t = 128: block-0 wq and wk give 860 and 344, from ρ² of 0.004–0.006 at the noise floor.
  - From t = 8 on, all blocks 1–3 and head fans are ≤ 12.
- **The T3 referee's curvature fan-out 1/Σπ̄²:** 73 (t = 8), 366 (t = 32), 147–156 (t = 128–256). The per-position mean Σπ² gives 32–98.

### What failed or is missing
- The trace check is off at V = 50304 (memory); it passed at V = 1024 and 4096.
- The EMA half-life is 32, not steps/16, in every run.
- The Part A width-256 final EMA validation loss was not recorded; raw-weight probe losses are given above.
- Part B uses head dim 16, not 64.
- Width 512 in Part B has 1 seed and 5 points.
- The first Part A width-512 attempt hit the memory cap; it was fixed and rerun.
- Part C (T = 512) was not run.
- ρ² and the block-0 P_Ḡ are noise-limited after step 2 at B = 8 and B = 32. M2 rests on 4 batches per time, so individual M2 cells carry about ±0.3–0.5 noise, and estimates outside [−1, 1] occur.
