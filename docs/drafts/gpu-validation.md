# GPU validation (draft entries for docs/findings_log.md, 2026-10-04)

Branch `gpu-validation` (worktree pinned at master 2862127; the noise-scale item ran from `gpu-validation-noise`, the same
branch merged with master 1a29fa7 for `tensor_engine.probes`). Raw outputs: `results/gpu2/` (gitignored). One job at a time
on the RTX 3090. Protocol: 3 seeds, every constant selected on validation, losses reported on test, baselines tuned per
condition. Wall time 2026-10-04 09:44 to 2026-10-06 04:22 (~43 h of GPU queue); from the night of 10-04 the GPU and CPU were
shared with other heavy workloads (a game at 99% GPU, Lean builds), which slowed runs 2-5x at times.

## 2026-10-04 — Anytime schedule on the transformer: T6's level / decay-exponent predictions (P1-P4)

Code: `experiments/anytime_level.py` (the shipped `EngineOptimizer(lr_free=True, anytime=True)`, HyperP, with two
overrides applied after the switch only: decay exponent alpha, and eta0 multiplied by `level` at the step the detector
fires), report `experiments/anytime_level_report.py`. Model and data as `anytime_eval` (d_model 128, depth x1, TinyStories
bytes, batch 16 x 128). Checkpoints 1k / 2k / 4k / 8k / 16k from one run per arm; averages r in {2, 4, 8, 16, 32}, r chosen
on validation per (arm, seed, T). Baseline: cosine (5% warmup) to 0 and to 10%, peak tuned per length and seed on a
half-octave grid on validation (`anytime_eval.tuned_cosine`, cache reused for 2k-8k after an exact reproduction of a cached
cell: val 0.952646 both times), the floor chosen on validation; to 0 only at 16k. 3 seeds, 18 arms (16 shown).
GPU time ~9.5 h. **32k was not run**: one 16k arm costs 7-17 min and a tuned 16k cosine 27-40 min per seed, so 32k
(x2 every cost, 3 seeds) did not fit next to the other items; P2's 32k entry is untested.

The detector fires at **t0 = 160 in all three seeds** (DoG angle 2^-6.09 to 2^-6.11). The current shipped detector
fires 20 steps later than the 140 of 2026-10-03 (engine changes since; same seeds).

**Gap to per-length tuned cosine** (test, mean ± sd over 3 seeds; shipped schedule = alpha 1/2, level 1):

| alpha | level | 1k | 2k | 4k | 8k | 16k |
|---|---|---:|---:|---:|---:|---:|
| 1/3 | 0.5 | +0.017 ± .002 | +0.021 ± .003 | +0.022 ± .004 | +0.026 ± .005 | +0.029 ± .009 |
| 1/3 | 0.7 | +0.006 ± .002 | +0.009 ± .001 | +0.015 ± .005 | +0.019 ± .005 | +0.021 ± .009 |
| 1/3 | 1 | +0.006 ± .002 | +0.012 ± .003 | +0.016 ± .006 | +0.021 ± .006 | +0.024 ± .009 |
| 1/3 | 1.4 | +0.021 ± .003 | +0.024 ± .003 | +0.029 ± .003 | +0.032 ± .003 | +0.034 ± .006 |
| 1/2 | 0.5 | +0.023 ± .001 | +0.032 ± .003 | +0.035 ± .004 | +0.039 ± .004 | +0.045 ± .007 |
| 1/2 | 0.7 | +0.007 ± .002 | +0.013 ± .000 | +0.020 ± .003 | +0.025 ± .004 | +0.031 ± .008 |
| **1/2** | **1** | -0.001 ± .002 | +0.004 ± .002 | +0.009 ± .005 | +0.013 ± .006 | +0.017 ± .009 |
| 1/2 | 1.4 | +0.003 ± .003 | +0.005 ± .003 | +0.008 ± .004 | +0.011 ± .004 | +0.014 ± .007 |
| 1/2 | 2 | +0.025 ± .002 | +0.021 ± .002 | +0.018 ± .004 | +0.016 ± .004 | +0.016 ± .008 |
| 1/2 | 2.8 | +0.058 ± .004 | +0.050 ± .001 | +0.044 ± .002 | +0.035 ± .003 | +0.032 ± .005 |
| 2/3 | 1 | -0.001 ± .001 | +0.008 ± .001 | +0.015 ± .003 | +0.024 ± .003 | +0.034 ± .008 |
| **2/3** | **2** | +0.004 ± .000 | +0.002 ± .002 | +0.002 ± .007 | +0.004 ± .006 | +0.008 ± .009 |
| 2/3 | 2.8 | +0.029 ± .002 | +0.019 ± .002 | +0.015 ± .004 | +0.011 ± .004 | +0.012 ± .007 |
| 2/3 | 4 | +0.070 ± .004 | +0.053 ± .004 | +0.038 ± .005 | +0.027 ± .006 | +0.025 ± .005 |
| 0.8 | 2.8 | +0.014 ± .001 | +0.005 ± .003 | +0.002 ± .007 | +0.004 ± .006 | +0.011 ± .011 |
| 0.8 | 4 | +0.044 ± .003 | +0.023 ± .003 | +0.012 ± .007 | +0.008 ± .006 | +0.011 ± .009 |

Tuned cosine test losses (seeds 0/1/2): 1k 1.022 / 1.023 / 1.018; 8k 0.836 / 0.838 / 0.832; 16k 0.791 / 0.805 / 0.789. The
seed sd of the 16k gaps (0.007-0.009) is mostly seed 1's cosine (peak 2^-7 there, 2^-6.5 in the other two).

**What this establishes (3 seeds):**
1. **The shipped schedule's gap grows with length:** -0.001, +0.004, +0.009, +0.013, +0.017 at 1k-16k (every seed).
2. **No constant level fixes it at alpha = 1/2 or 1/3.** At alpha 1/2 the level is bracketed (1.4 best from 4k on, 2 and
   2.8 worse at every T) and the best-level gap still grows, +0.003 to +0.014. At alpha 1/3 the best level is 0.7 at every
   T and its gap grows from +0.006 to +0.021: alpha 1/3 at its best level is worse than alpha 1/2 at its best level at every T.
3. **A faster decay from a higher level nearly removes it:** alpha 2/3 at level 2 (eta = 2 eta0 (t0 / t)^(2/3)) is within
   +0.002 to +0.004 of tuned cosine from 1k to 8k and +0.008 ± 0.009 at 16k, about half the shipped gap at 16k. It is the
   best arm on validation at 2k and 16k; alpha 0.8 at level 2.8 at 4k-8k (within 0.002 of it). Caveat: chosen among 16 arms
   (validation selection, but a mild multiple-comparison optimism). Paired per seed against the shipped schedule it is
   better at 2k-16k in every seed (by 0.0005-0.003 at 2k, 0.004-0.010 at 4k, 0.008-0.011 at 8k, 0.006-0.012 at 16k) and
   worse at 1k (by 0.004-0.007).
   This schedule starts one octave above DoG's angle (and above the tuned cosine peak, 2^-6 to -6.5, since eta0 ~ 2^-6.1) and
   crosses the shipped one at t / t0 = 2^6 (step ~10k).

**T6's predictions:**
- **P1 (level):** *"alpha = 1/3 best at the lowest levels"*: **held** (alpha 1/3 beats 1/2 at levels 0.5 and 0.7 at every T
  and seed, loses at 1 and 1.4, by 0.006-0.022). *"At alpha = gamma_hat the gap becomes T-independent once eta0 is scaled to
  ~1/1.5 of DoG's"*: **failed**. At level 0.7 (= 1/1.4) and alpha 1/3 the gap grows +0.006 → +0.021. *The level as the
  remaining cause*: **partly failed**: the level matters a lot (0.04 between levels 0.5 and 1 at 16k), but the direction is
  the opposite of T6's fit (it needed DoG's level to be 1.5x too HIGH); the best schedules use a level 1.4-2x HIGHER than
  DoG's together with a faster decay. Consistent with T6's other statement that averaging raises the best level (1.6-2.4x
  the last iterate's in the model): the last iterate prefers lower levels here too (e.g. alpha 1/2: last-iterate best at
  level 0.7-1, the average at 1.4).
- **e*(T) ~ T^(alpha - gamma)** (T6 item 4): **consistent**. At alpha 1/2 the best level rises with T (1 at 1k, 1.4 from 2k;
  2 overtakes 1.4 only beyond 16k: their gap difference shrinks 0.022 → 0.002); at alpha 2/3 and 0.8 the best level moves up
  (2.8 vs 2 gap difference shrinks 0.025 → 0.004), at alpha 1/3 it stays at 0.7.
- **P2 (best alpha at 8k / 16k / 32k ~ 0.54 / 0.50 / 0.48 at the DoG level):** at level 1, quadratic fit over alpha in {1/3,
  1/2, 2/3} of the seed-mean validation loss: 0.57 / 0.52 / 0.52 / 0.50 / 0.47 at 1k-16k. **Held to ~0.04** (0.50 and 0.47
  against 0.54 and 0.50), still falling slowly; 32k untested. At level 2.8 the same fit gives 1.11 / 1.06 / 1.01 / 0.80 / 0.74:
  the best alpha falls with T at every level tried.
- **P3 (best r drifts up with T when alpha > gamma):** r = 8 at 1k-2k and 16 from 8k in **every** arm, including alpha 1/3
  (one arm reaches 32 at 16k). The drift is there, but it does not separate alpha > gamma from alpha ~ gamma: **not
  confirmed as stated** (powers-of-2 grid; measured gamma itself is uncertain, below).
- **P4 (the last iterate's best alpha is 0.15-0.3 above the average's):** at level 1, fits 1.01 / 0.79 / 0.75 / 0.62 / 0.58 vs
  the average's 0.57 / 0.52 / 0.52 / 0.50 / 0.47: differences 0.44 / 0.27 / 0.23 / 0.12 / 0.11. **Held qualitatively**
  (higher, shrinking with T); smaller than predicted at 8k-16k. The average beats the last iterate by 0.02-0.08 everywhere,
  less at longer T.

**gamma from the baselines** (seed-mean of the half-octave tuned cosine peaks, log2): -5.33, -6.0, -6.33, -6.5, -6.67 at
1k-16k: gamma ~0.32 by least squares over 1k-16k, local 0.67 / 0.33 / 0.17 / 0.17 per doubling. Local gamma *falls* with T
(T6's mechanisms all push it up). The grid is coarse (±0.25 octave per point), so this is suggestive only.

**Open.** 32k; whether alpha 2/3 / level 2 keeps a flat gap beyond 16k (T6: the best alpha keeps falling, so a constant pair
eventually drifts); a level from measured quantities (P5, see the noise-scale entry below); the same sweep at another width
(d_model 512) to see whether (2/3, 2) transfers.

## 2026-10-04 — The LoRA gap is one O(1) constant: A's sphere radius, equivalently B's lr relative to A's angle

Code: `experiments/lora_gap.py` (variants as data on top of `xarch_common.make_arm`: per-group lr multipliers on the
adapters A / B, A's init scaled before the optimizer exists (on the sphere that is A's radius), A taken off the sphere with
mup's ratio (`freeA`), and for the lr-free arm the level, a forced switch and the decay exponent). Task as 2026-10-03:
rank-8 adapters on the frozen mup-pretrained GPT base, Python-source bytes, 1000 steps, batch 32, width 256 (and 1024),
depth 4. 3 seeds per variant, r and lr selected on validation, test reported. Results `results/gpu2/lora_gap*.jsonl`,
reports `lora_gap_report.txt`, `lora_gap_w1024_report.txt`. 258 runs, ~3 GPU hours.

**Diagnosis (width 256, test mean ± sd):**

| variant | test | gap to tuned sp |
|---|---:|---:|
| sp, lr 2^-6 (best tuned) | 1.498 ± .002 | 0 |
| mup, 2^-4.5 | 1.508 ± .004 | +0.010 |
| hyperp with A off the sphere (mup rules for A, same executor), 2^-4.5 | 1.508 ± .003 | +0.009 |
| hyperp, 2^-3.5 (best of a 6-point grid) | 1.583 ± .003 | +0.085 |
| hyperp, A's init (= sphere radius) x8, 2^-5 | 1.513 ± .003 | +0.015 |
| hyperp, A's radius x4, 2^-4.5 | 1.527 ± .002 | +0.029 |
| lr-free anytime, shipped | 1.740 ± .002 | +0.242 |
| anytime, B's lr x8, level x2 | 1.530 ± .003 | +0.031 |
| anytime, B's lr x8 | 1.581 ± .006 | +0.083 |
| anytime, B x16 / x32 | 1.572 / 1.571 | +0.074 / +0.073 |
| anytime, level x2 / x4 / x8 (B x1) | 1.663 / 1.616 / 1.638 | +0.16 / +0.12 / +0.14 |
| anytime, A's angle x2 / x4 | 1.660 / 1.715 | |
| anytime, forced switch at 100 / 500 (detector: 170-180) | 1.833 / 1.693 | |
| anytime, alpha 1/4 / 3/4 | 1.714 / 1.773 | |

1. **The sphere's cost on LoRA is A's radius, nothing else.** Taking A off the sphere (same EngineOptimizer, mup's ratio and
   eps for A) gives exactly mup (1.508 vs 1.508): the executor is not the cause. On the sphere A keeps its init norm; free, A's
   norm grows 5.2x (sp) / 7.5x (mup) over training and A rotates ~1.4 rad from its init. A sphere with the radius
   multiplied by 8 recovers mup within 0.005 (1.513 at 2^-5); x4 within 0.02; x16 diverges at both lrs tried.
2. **The radius is a gauge for B's lr.** Adam on B is scale-free, so scaling A by k is the same as multiplying B's lr by k:
   measured, anytime with A's init x4 and anytime with B's lr x4 agree to 2e-4 in every seed (1.6148 vs 1.6150).
3. **The lr-free arm's gap is the same constant plus the level.** DoG measures distance only on sphere matrices (A); B (zero
   init, free) gets ratio x A's angle, ~2^-6. B needs ~2^-3 (x8) while A wants an angle of ~2^-6: B x8 with level x2 takes the
   gap from +0.242 to +0.031 (to mup: +0.022). Raising the level alone (x2-x8) helps less (best +0.12) because it also
   raises A's angle, which hurts (A's angle x2 / x4: worse). A larger B multiplier lowers DoG's own level (eta0 2^-6.1 →
   2^-7.0 at B x8 → 2^-7.8 at x32: B's faster change confines A earlier) and saturates at B x16.
4. **The switch is not the problem.** The detector fires at 170-180 (first possible check 30; it fires at 30 / 50 when A's
   angle is x4 / x2, at 120-160 with larger B multipliers: it responds to the dynamics). A forced switch at 100 is much worse
   (+0.09), at 500 better (-0.05): a later switch acts as a higher level, as on the transformer.
5. **Width 1024** (3 seeds): mup 1.414 ± .003, hyperp 2^-3.5 1.490 ± .006, hyperp radius x4 at 2^-4.5 1.436 ± .002, anytime
   1.654 ± .007 (+0.240), anytime B x8 1.485 ± .003 (+0.071), B x16 1.457 ± .006 (+0.043). The same constant fixes most of the
   gap at both widths, but the best B multiplier is not width-independent at x8 vs x16 (x16 gains 0.009 at 256 and 0.029 at
   1024): the needed factor may grow slowly with width (B x32 and the level x2 combination were not run at 1024).

**Hypothesis (theory-grounded) and its status.** The engine fixes A's exponent (readout-like init n^-1, aligned A x =
Theta(1)) and leaves its O(1) constant to the base init. With free A that constant is forgotten (Adam grows A to its trained
size, 5-8x); on the sphere it becomes permanent and, by the gauge in (2), sets B's lr relative to A's angle. LoRA is the one
task where a zero-init free matrix (B) carries all of the function change, so the per-group constant between B and the sphere
matrices, which the hidden-matrix groups mostly share on other tasks, is exposed; and DoG only measures A. **Held** at width
256 (radius x8 recovers mup; B x8 + level 2 recovers the lr-free gap to 0.03); **partly** at 1024 (the factor may drift with
width). Not tested: whether the base's pretraining geometry matters (the bases are mup-pretrained; a hyperp-pretrained base
was not run). Open: a theory-derived value for the radius / B constant (e.g. A's trained norm predicted from the
alignment of its gradient, or B's lr from its own measured displacement, since B has no angle); whether a B-aware level
estimate in DoG (distance of B's output, not of A's direction) gives the factor without a sweep.

## 2026-10-04 — Frontier replicas in training: width transfer at 2x the length, experts, V4.1, K3, mHC along depth

Code: `experiments/frontier_transfer.py` (now any axis: `--axis width|depth|experts`, resumable), report
`experiments/frontier_transfer_report.py`; `experiments/frontier_mhc_depth.py` (mHC coordinate check along depth). Same
arms as the first pass: the published optimizer assignment `MOONLIGHT` (update-RMS-matched Muon, gamma 0.2, on matrices whose
fans both grow; AdamW elsewhere) with the engine's inits and per-parameter lr / eps (`engine`), or with PyTorch's init and one
lr for everything (`published`). Best lr on validation, test reported, 3 seeds. NB: from ~midnight the GPU was shared with
another heavy workload (a game at 99% GPU, plus Lean builds on the CPU), so wall times are inflated 2-5x.

**(a) DeepSeek-V4 replica, width 64 / 128 / 256, 600 steps** (the first pass was 300):

| width | engine: val at log2 lr -8 / -7 / -6 / -5 | best, test | published: val at -9 / -8 / -7 / -6 | best, test |
|---|---|---|---|---|
| 64 | 1.666 / 1.592 / **1.553** / 1.580 | -6, 1.539 ± .015 | 1.767 / 1.656 / 1.581 / **1.573** (edge) | -6, 1.559 ± .009 |
| 128 | 1.513 / 1.437 / **1.420** / 1.477 | -6, 1.397 ± .017 | 1.553 / 1.462 / **1.417** / 1.456 | -7, 1.406 ± .007 |
| 256 | 1.392 / **1.318** / 1.321 / 1.385 | -7, 1.304 ± .009 | 1.374 / **1.322** / 1.337 / 1.405 | -8, 1.305 ± .006 |

- Fitted optimum (quadratic through the best point): engine -5.91 / -6.27 / -6.54, a drift of **-0.31 octaves per
  doubling**; published (edge) / -6.96 / -7.73, **-0.77 per doubling** (grid best -1.0).
- Regret of the width-64 lr at width 256: engine **+0.003**, published **+0.083** nats (val).
- Each width's best: engine better at 64 (0.02), equal at 128 and 256 (within seed sd).
- **Prediction (engine: hidden matrices' Muon lr ~ n^-1/2 under RMS matching, readout-like and AdamW groups n^-1, so one shared
  lr must move between -1/2 and -1 per doubling): held** (-0.77). **The engine's own rules transfer with a small residual
  drift at 600 steps** (-0.31 per doubling, regret 0.003; at 300 steps it was 0): not exact transfer at longer training. The
  same order as HyperP's -0.18 to -0.28 on the vision tasks (2026-10-03): a residual constant-level drift that grows with
  training length is now seen on four architectures.

**(c) Experts axis** (DeepSeek-V4 replica, width 64, depth 2, experts 4 / 8 / 16 with top-2 routing, engine arm, 600 steps). The
engine derives no lr or init rule along experts (only Adam eps ~ (k/N)^1/2 for routed experts), so its prediction is "the
same lr at every N". Val at log2 lr -7 / -6 / -5: N=4 1.592 / **1.553** / 1.580; N=8 1.580 / **1.560** / 1.601; N=16 1.556 /
**1.541** / 1.572. Best -6 at every N, fitted -5.91 / -6.17 / -6.18 (drift -0.13 per doubling of N, within the fit's
resolution), regret 0. **Held.** Test at the best lr: 1.539 ± .015 / 1.539 ± .001 / 1.522 ± .008. (The published arm differs
from the engine arm along experts only in init and eps, so it was not run along this axis.)

**(d) DeepSeek-V4.1 and Kimi K3 (Block AttnRes) replicas, 300 steps** (both arms still `MOONLIGHT`, not V4.1's own
Sinkhorn-balanced embedding / head update; 3-point lr grids, so several optima sit at an edge):

| replica | width | engine: val at -7 / -6 / -5 | published: val at -8 / -7 / -6 |
|---|---|---|---|
| V4.1 | 64 | 1.793 / 1.751 / **1.747** (edge) | 1.885 / 1.792 / **1.750** (edge) |
| V4.1 | 128 | 1.667 / **1.627** / 1.641 | 1.685 / **1.642** / 1.648 |
| V4.1 | 256 | 1.559 / **1.526** / 1.584 | **1.516** / 1.516 / 1.577 (edge) |
| K3 | 64 | 1.381 / **1.365** / 1.394 | 1.447 / 1.383 / **1.377** (edge) |
| K3 | 256 | **1.224** / 1.234 / 1.265 (edge) | **1.229** / 1.232 / 1.253 (edge) |

- V4.1: engine optimum -5 (edge, tied with -6 within 0.004) → -5.76 → -6.14 (fitted), **~-0.4 per doubling**; published -6 → -7
  → -8 (two edges), **~-1 per doubling**. Regret of the width-64 lr at 256: engine +0.058 using its edge point -5, but 0.000 / +0.004
  using -6 (the near-tie); published +0.061. Best-lr test at 256: published 1.497 ± .004 vs engine 1.506 ± .006.
- K3 (AttnRes; the engine derives no depth factor for it, and none was swept): engine -6 → -7 (edge) over 4x width,
  regret +0.011; published -6 (edge) → -8 (edge), regret +0.025. Best at 256: engine 1.224 vs published 1.229 (test 1.228 ±
  .005 vs 1.233 ± .006).
- **Reading:** on all three replicas one shared lr drifts by ~2 octaves over 4x width (as predicted for RMS-matched Muon
  plus AdamW groups), and the engine's rules drift by ~0.3-0.5 octaves per doubling at 300-600 steps: much better, not
  exact; the grids for V4.1 / K3 are too coarse to fit the engine's residual drift well. K3 with a plain residual and the
  depth / experts axes for V4.1 and K3 were not run (the K3 runs cost ~7 min each on the shared GPU).

**(b) mHC along depth: the predicted L^1/2 growth of the mixing's updates under DeepSeek's constant gate does not occur in
this replica, and the engine's L^-1/2 makes the mixing lazy.** `experiments/frontier_mhc_depth.py`: DeepSeek-V4 replica,
width 64, 4 experts, L = 2 / 4 / 8 / 16 / 32 blocks, constant lr 2^-6 (`MOONLIGHT`), 3 seeds, probes after 1 / 3 / 10 / 30 / 100 /
300 steps on a fixed batch. Per sublayer: the stream deviation from its mean over streams at init and at step t (`dev`), the
change of the Sinkhorn matrix from the sublayer's own updates (`dB_own`), that change applied to the input streams
(`mixX_own`: the mixing's own effect on the stream), the branch's own change (`d_br_own`), their ratio. Log-log slopes vs L,
mean over blocks, mean ± sd over seeds:

| quantity | engine @10 | engine @300 | engine predicted | published @10 | published @300 | published predicted |
|---|---:|---:|---:|---:|---:|---:|
| stream deviation dev(t) | -0.97 ± .02 | -1.11 ± .10 | -1/2 | +0.02 ± .09 | -0.01 ± .10 | +1/2 |
| dB_own | -1.64 ± .02 | -0.52 ± .04 | -1/2 | -0.55 ± .04 | -0.11 ± .02 | 0 |
| mixX_own | -2.05 ± .04 | -1.51 ± .06 | -1 | -0.54 ± .06 | -0.11 ± .02 | +1/2 |
| d_br_own | -0.93 ± .02 | -0.72 ± .06 | -1 | -0.10 ± .01 | +0.22 ± .02 | 0 |
| mixX_own / d_br_own | -1.14 ± .05 | -0.67 ± .09 | 0 | -0.43 ± .07 | -0.35 ± .09 | +1/2 |

- **Prediction failed** (published arm): the stream deviation is flat in L at every step (not L^1/2) and the mixing's own
  effect shrinks with L (-0.1 to -0.8), at every probe up to step 300. The engine arm's branch change conforms (-0.93 → -0.72
  vs -1), but its mixing effect falls ~L^-1/2 to L^-1 *below* the engine's own exponent: under the engine's rules the mixing is
  lazy along depth.
- **Why (theory):** `hyper_stream_deviation` bounds the deviation by sum_l ||V_l||^2, using only that each (P - J/n) is a
  contraction (norm <= 1). The replica initialises the static bias base_res = 0, so every Sinkhorn matrix is near uniform
  (RMS distance from J/n ~0.03 at init): (P - J/n) is a *strong* contraction on the deviation subspace, so earlier blocks'
  deviations are wiped out by later mixings and the deviation is one block's write asymmetry, not a sum over L of them. That
  gives L^0 for the published arm (flat, measured +0.02) and the branch's L^-1 under the engine's rules (measured -0.97 to
  -1.11). The bound is not attained here; the engine's exponent reading treats it as two-sided. The streams also start as
  copies with equal write vectors (C = 2 sigmoid(~0) = 1), so the deviation is O(1e-3) of the stream at init.
- **Identity-like static mixing (run, `--base-res-diag 4`: base_res = 4 I, so B ~ 0.95 I at init; same grid, 3 seeds):**
  published arm at step 300: mixX_own **+0.42 ± 0.29** (uniform mixing: -0.11 ± 0.02; predicted +1/2), mixX_own / d_br_own
  +0.25 ± 0.29; at step 10 still -0.07 ± 0.15. Engine arm at step 300: mixX_own / d_br_own -0.17 ± 0.18 (predicted 0; uniform
  mixing: -0.67). So **the predicted growth appears only in the identity-like regime, and only after ~100+ steps**. But it
  does not come the way the claim says: the deviation stays flat (dev(t) +0.01 ± 0.13 at step 300; +0.20 at init) and the growth
  is in the mixing's own update dB_own (+0.25 ± 0.31, predicted 0). Seed spread is large (±0.3) at L <= 32. Which regime
  DeepSeek is in depends on the released checkpoint's base_res (the research note's open check). Candidate engine change (cloud
  side, not done here): the mixing's contraction on the deviation subspace as a structural input to the
  `hyper_stream_deviation` reading, instead of its worst case.
- The published arm's total stream change grows as L^+0.6 → +1.0 (d_out_tot), the missing L^-1 branch factor (CompleteP's
  point), as expected.

## 2026-10-04 — Gradient noise scale along the shipped lr-free runs (todo P1.9a): four hypotheses, mostly failed

Code: `experiments/noise_probe.py` on branch `gpu-validation-noise` (= this branch merged with master 1a29fa7). Every B_noise
is the shipped `tensor_engine.probes.gradient_noise_scale` (McCandlish two-batch estimator, jackknife sd), from K = 8
micro-batch gradients of the training batch size B at the current weights, drawn with a separate RNG through
`torch.autograd.grad`: a probed run's training losses are bit-identical to an unprobed one (checked on CPU). Metrics:
`euclid` (identity everywhere; for the Muon / MuonH hidden matrices this is a labelled **proxy**, since the module refuses
Muon by design), `adam` (diag 1/(sqrt(v_hat) + eps) from the optimizer's live, bias-corrected second moment on the Adam groups,
identity on Muon groups), `adam_sq` (its square, the P^2 variant without H ~ P^-1). Runs: the shipped anytime optimizer (HyperP)
on the GPT task (d_model 64 / 128 / 256 / 512, depth x1, B = 16 sequences, 4000 steps) and on ViT / CIFAR-10 (width 64-512,
depth 6, B = 128 images, 2000 steps), 3 seeds each; plus a candidate B_noise-driven schedule (below). Probes every 10 steps to
300, every 50 to 2000, then every 200, pooled over +-2 probes. Results `results/gpu2/noise_probe_v1*.{jsonl,txt}`.

**Metric caveat.** On the GPT the `adam` and `adam_sq` metrics are unusable: the byte embedding's rare rows have v ~ 0 (eps
1e-12), so P is enormous there and B_noise reads 1e3-1e15 with jackknife sd larger than the value. Everything below for the
GPT is `euclid`. On ViT the three metrics agree within ~30%.

1. **"The confinement switch t0 is where B_noise(t) ~ B": failed as a timing rule, same order of magnitude.**
   GPT: pooled B_noise first exceeds B = 16 at steps 50-110, while t0 = 140 / 160 / 180-200 / 240 at d_model 64 / 128 / 256 /
   512 (all seeds). B_noise(t0) / B = 0.95-1.36 at d_model 64, 1.5-1.7 at 128, 1.9-2.1 at 256, 2.1-2.6 at 512: t0 moves later
   with width while the crossing does not. ViT (B = 128): B_noise > B from the first probe (step 0), t0 = 140-200, B_noise(t0) / B
   = 1.4-6.3. The switch is not the noise-scale crossing.
2. **"The post-switch level follows from B_noise and DoG's distance" (T6's P5, read through the noisy-quadratic law for a
   normalised step, eta ~ eta0 sqrt((1 + Bn(t0)/B) / (1 + Bn(t)/B))): failed.** After the switch B_noise grows only as
   t^0.20-0.38 (GPT, euclid; ViT 0.26-0.39), so the law decays the angle as ~t^-0.1 to t^-0.19, much slower than any good
   schedule of the level sweep (d_model 128: predicted eta(T) / eta0 = 0.73 / 0.76 / 0.63 at 1k / 2k / 4k against 0.40 / 0.28 /
   0.20 for the shipped t^-1/2 and 0.59 / 0.37 / 0.23 for the best (2/3, level 2)). Run as a schedule (d_model 128, 8000 steps,
   3 seeds, B_noise smoothed with the shipped `OnlineNoiseScale`): test 0.991 / 0.990 / 0.981 (r = 16) against 0.849 for the
   shipped anytime and 0.836 for tuned cosine: **+0.15 worse**. (Curiously, half the measured B_noise growth exponent, ~0.14 at
   d_model 128, is close to the local horizon exponent of the tuned cosine peak at 4k-16k, ~0.17 (level-sweep entry); a
   coincidence until tested.)
3. **"At fixed loss B_noise is width-independent": held to within ~2x, not exactly.** GPT (euclid), geometric mean over seeds
   at common probe losses, max / min across d_model 64-512: 1.06-1.27 at losses 5.7-3.0, 3.4 at 2.34 (the steep rise of B_noise,
   which happens at slightly different losses), 1.22 at 1.67, 1.83 at 1.0 (the narrowest model highest). ViT: 1.04-1.6 at most
   losses, 2.3-2.5 at one (1.73-1.77).
4. **"Per-group B_noise explains the per-group lr constants": failed (wrong direction on the GPT).** GPT per-category B_noise
   relative to the overall (euclid, at t0 / step 1000 / end): head 0.65-0.94 (lowest), embedding 1.4-8, hidden 1.1-8, vectors
   1.0-8, the spread growing with width and time. The noise law gives the smallest-B_noise group the largest step, but the
   measured HyperP constants (2026-09-30) give the head a ~4x SMALLER angle and vectors a ~1.5x larger lr. ViT: head 0.9-2.7x
   (highest), vectors 0.45-0.8x (lowest), embedding 0.6-1.9x; ViT's per-group constants were not measured, so no comparison.

**Reading.** B_noise is a usable, cheap, width-robust (to ~2x at fixed loss) diagnostic, but in this setting it does not
locate the switch, does not set the level, and does not order the per-group constants. The euclid proxy for the Muon
groups (the bulk of the parameters) is the main caveat for 1, 2 and 4; a Muon-consistent metric does not exist in the shipped
module by design. Hypothesis 5 of the todo (r follows the noise / drift ratio) was not tested.

## 2026-10-04 — A larger GPT run (todo P2.17b): 8 blocks, d_model 512, 8000 steps

Code: `experiments/gpt_long.py` (cosine-to-0 peak sweep and report) and `experiments/anytime_level.py` at width x8, depth x4
(8 blocks; ~25M parameters at d_model 512), HyperP, TinyStories bytes, batch 16 x 128 (8000 steps = 16M tokens, 0.8 of the
20 MB training split: no repetition). The only text corpus on disk is the TinyStories validation file, so "larger" is bounded
by data as much as by the GPU. 3 seeds unless stated; ~11 GPU hours on a shared GPU.

**Width transfer of the engine's rules** (cosine to 0, 4000 steps, half-octave peaks, val, 3 seeds):
d_model 128: -7.5 / -7 / -6.5 / -6 → 0.816 / 0.805 / **0.803** / 0.805 (fit 2^-6.49); d_model 512: 0.736 / **0.729** / 0.731 /
0.737 (fit 2^-6.87). Drift **-0.19 octaves per doubling**, regret of the d_model-128 peak at 512: **+0.002**. Depth: the same
peak (2^-6.5) as the 2-block d_model 128 model at 4000 steps (level-sweep entry). **Held, with the same small residual drift**
seen on the vision tasks and the frontier replicas.

**lr-free gap at d_model 512** (test; the anytime arm's r chosen on validation; baselines: adaptive half-octave tuned cosine at
2k (3 seeds) and 8k (seed 0 only), the 4k sweep above):

| schedule | 2k | 4k | 8k (seed 0) |
|---|---:|---:|---:|
| shipped (alpha 1/2, level 1) | +0.001 ± .004 | +0.004 ± .001 | +0.008 |
| alpha 2/3, level 2 | **-0.009 ± .005** | **-0.004 ± .003** | **-0.002** |

The switch fires at t0 = 120 (all seeds; 160 at d_model 128 with 2 blocks), DoG angle 2^-6.8. **The gap of the shipped schedule
grows with length here too** (+0.001 → +0.004 → +0.008; at d_model 128 / 2 blocks: +0.004 → +0.009 → +0.013), **and the level
sweep's best pair transfers to the larger model without retuning:** alpha 2/3 at level 2 is below tuned cosine at 2k and 4k
in every seed and level with it at 8k (one seed). 16k was not run at this size (the 8k cosine baseline alone cost ~1.6 h).
