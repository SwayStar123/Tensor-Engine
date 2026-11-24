I tested 26 cells. Three are falsified, one is a convention split, and the other 22 hold. The three falsified cells:

- **`encoder.mu.weight` init along depth:** claimed +1/2, but it should be 0. Under the claim, the `mu` head's output grows like √L at init.
- **`encoder.logvar.bias` lr along depth:** claimed +1/2, but it should be 0. Under the claim, one step changes the raw log-variance by an amount that grows like √L.
- **`decoder.inp.bias` eps at init along batch:** claimed −1, but it should be −1/2. The measured slope is −0.485 ± 0.015.

The convention split is `encoder.mu.weight` eps at init along batch: −1/2 under the task's asserted noise-dominated regime, but 0 on the data I used.

Setup:
- **Model and scalings:** the exact source model, with the claimed exponents applied to every parameter. Base sizes are n=32, L=1; base lr 3e-3 and wd 1. Eps is set negligible (1e-30) so I can measure the quantity it is added to.
- **Data:** synthetic. x = tanh(s·A) + 0.1·noise, where s is a 4-dim Gaussian draw. It has zero mean.
- **Fits:** log-log slope ± standard error over all (size, seed) points, with 3–4 seeds per size.
- **Sizes:** width n ∈ {64…1024} at L=2; depth L ∈ {1…16} at n=128; batch B ∈ {8…512}.
- **"Trained" regime:** 400 steps of training (1500 for the width cells) with the claimed lrs.
- **Batch/duration axes:** a per-entry AdamW simulation of the asserted regime. The real model can't be made to have a mean gradient that scales as D^−1/2. I ran it noise-dominated: mean/per-example noise 0.05 at base, plus a run at the stated 0.5. At 0.5 the base minibatch is not noise-dominated (mean/minibatch-noise ≈ 1.4), so that run was pre-asymptotic, with residual slopes up to about ±0.13.

## Falsified cells

**`encoder.mu.weight|init_std|depth`** (claimed +1/2).
- **Derivation:** the head reads the output of the final encoder LayerNorm, which is Θ(1) whatever L is. Any depth factor in this init lands directly on `mu`.
- **Predictions:** the claim gives a `mu` RMS slope of +1/2 at init; the alternative exponent 0 gives slope 0.
- **Measurement:**
  - `mu` RMS slope is **+0.512 ± 0.037** with the claimed init, and **+0.012 ± 0.037** with depth exponent 0.
  - The KL gradient is proportional to `mu`, so the encoder gradients inflate too: `encoder.inp.weight` gradient slope +1.01 ± 0.05 at init.
  - A step on all fc2 weights changes `mu` with slope +0.55 (init) and +0.95 (trained). With exponent 0 this becomes −0.002 ± 0.026.
- **Caveat:** in 300-step training runs nothing blows up. Loss is flat at about 0.599 at every depth, and KL shrinks `mu`. The violation is at init and in the first steps, which criterion 1 covers.

**`encoder.logvar.bias|lr|depth`** (claimed +1/2).
- **Derivation:** under Adam, a step on a bias moves the raw log-variance by about lr, independent of L. Nothing in the path to this bias depends on depth.
- **Measurement:** Δraw_logvar has slope **+0.500 ± 0.000** at init and after training. With exponent 0 the slope is 0.000.
- **Consequence:** under the claim the raw log-variance (a pre-activation) grows without bound. Each step's effect grows as √L, which pushes the tanh bound towards saturation.

**`decoder.inp.bias|eps_init|batch`** (claimed −1).
- **Derivation:** sqrt(v̂) at the first step is the size of the minibatch gradient. For a noise-dominated gradient that scales as B^−1/2; for a mean-dominated one, B^0. Nothing gives B^−1.
- **Measurement:** **−0.485 ± 0.015** at init. The other decoder parameters measure −0.36 to −0.49.

## Convention

**`encoder.mu.weight|eps_init|batch`** (claimed −1/2). Under the task's asserted noise-dominated regime, −1/2 is right. On my data the encoder's gradient at init is mean-dominated, because the KL term shrinks the weights deterministically. The slope measures −0.034 ± 0.018 at init and −0.12 ± 0.04 after training. Under that reading the exponent is 0.

## Measurement table

| cell | claim | alternative (predicted slope) | measured slope | verdict |
|---|---|---|---|---|
| enc.mu.weight init, depth | 1/2 | 0 → `mu` slope 0 | +0.512±0.037 (claim), +0.012±0.037 (alt) | FALSIFIED → 0 |
| enc.logvar.bias lr, depth | 1/2 | 0 → Δ slope 0 | +0.500±0.000 (claim), 0.000 (alt) | FALSIFIED → 0 |
| dec.inp.bias eps_init, batch | −1 | −1/2 noise / 0 mean | −0.485±0.015 | FALSIFIED → −1/2 |
| enc fc1.weight init, width | −1/2 | 0 → +½; −1 → −½ (pre-act ∝ std·√n) | pre-activation −0.006±0.005 | HOLDS |
| enc fc2.weight init, depth | −1 | −1/2 → increment −½ | per-block increment −0.996±0.004; stream −0.007±0.007 | HOLDS |
| enc fc1.weight lr, width | −1 | −1/2 → +½ | Δpre-act −0.023±0.008 (init), −0.012±0.016 (trained); alt +0.477, +0.554 | HOLDS |
| enc fc2.weight lr, depth | −1 | 0 → 0 | one block −0.992±0.010 / −0.999±0.054; all blocks +0.002±0.010 | HOLDS |
| enc fc2.bias lr, depth | −1 | 0 → 0 | −1.000±0.000 | HOLDS |
| dec.out.weight lr, width | −1 | −1/2 → +½ | Δrecon −0.013±0.017 / −0.022±0.026 | HOLDS |
| enc.mu.weight eps_init, width | −1/2 | −1 or 0 | −0.472±0.043 | HOLDS |
| dec fc1.weight eps_init, width | −1 | −1/2 | −1.002±0.010 | HOLDS |
| dec fc1.weight eps_init, depth | −1 | 0 | −0.972±0.015 | HOLDS |
| dec.out.weight eps_trained, width | 0 | −1 | +0.016±0.031 | HOLDS |
| enc.inp.weight eps_trained, width | −1 | −3/2 (init value, measured −1.475±0.033) | −0.746±0.095 (400 steps), −0.934±0.253 (1500) | HOLDS (medium) |
| enc.logvar.weight eps_trained, width | 0 | −1/2 (init value, measured −0.494) | +0.096±0.092 (400), +0.025±0.164 (1500) | HOLDS (medium) |
| enc fc1.weight eps_trained, depth | −1 | 0 | −0.288±0.115 with all claims applied; −1.207±0.110 with the `mu` init fixed | HOLDS (medium) |
| enc fc1.weight wd, width | 1 | 0 → −1 | decay/update ratio +0.213±0.143 | HOLDS |
| dec fc2.weight wd, depth | 1 | 0 → −1 | +0.010±0.093 (encoder fc2: −0.106±0.141) | HOLDS |
| enc block norm.weight wd, width | 0 | ±1 | +0.174±0.200 | HOLDS (medium) |
| dec.out.weight lr, batch | 1/2 | 1 → drift +0.30 to +0.39 | drift −0.001±0.000, diffusion −0.004±0.004 | HOLDS |
| enc.inp.weight lr, duration | −1/2 | −1 → −0.47 | drift +0.001±0.000, diffusion +0.004±0.004 | HOLDS |
| dec fc2.weight wd, duration | −1/2 | 0 → decay fraction +0.30 | 0.000 | HOLDS |
| enc.norm.weight one_minus_beta1, duration | −1 | 0 → memory fraction −1 | 0.000 | HOLDS |
| dec.out.bias one_minus_beta2, batch | 1 | 0 → +1 | 0.000 | HOLDS |
| dec.inp.weight eps_trained, batch | −1/2 | −1 (simulated eps/√v −0.502) | real model −0.485±0.066; simulated eps/√v −0.002 | HOLDS |
| enc.mu.weight eps_init, batch | −1/2 | 0 (mean-dominated) | −0.034±0.018 (init), −0.119±0.044 (trained) | CONVENTION |

Notes on the table:
- **fc1 init alternatives:** an override bug meant I didn't run the fc1 init alternatives. The ±1/2 shown is analytic, since the pre-activation is exactly proportional to std·√n.
- **eps_trained, `enc fc1.weight`, depth:** with every claimed scaling applied, the slope is −0.29, because the wrong `mu` init inflates the gradient flowing back into the encoder by √L. With that init corrected to depth exponent 0, the slope is −1.21 ± 0.11 trained and −0.959 ± 0.035 at init. The cell itself is consistent with −1.
- **Beta cells:** the trajectory barely reacts to the betas (fixed betas give drift slope −0.001). The "memory spans a fixed fraction of the run" check is close to arithmetic given the task's facts, so these cells only confirm the arithmetic.
- **Unclaimed observation:** encoder hidden parameters have an eps-at-init width slope of −3/2 (−1.475 ± 0.033 for `encoder.inp.weight`). That is consistent with the claim leaving those eps_init width cells out.

```json
{"cells": [
{"id": "encoder.mu.weight|init_std|depth", "claimed": "1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "mu rms slope +0.512 +- 0.037 under the claim; +0.012 +- 0.037 with exponent 0", "confidence": "high", "why": "The head reads the final LayerNorm output, which is Theta(1) at any depth, so a sqrt(L) init makes mu grow as sqrt(L) and inflates the KL gradient flowing back into the encoder (encoder.inp grad slope +1.0). Exponent 0 keeps mu, and the change in mu after a step on all fc2 weights, flat in L (-0.002 +- 0.026)."},
{"id": "encoder.logvar.bias|lr|depth", "claimed": "1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "delta raw_logvar slope +0.500 +- 0.000 under the claim; 0.000 with exponent 0", "confidence": "high", "why": "An Adam step on an output bias moves the raw log-variance by about lr, and nothing in its path depends on depth. A sqrt(L) lr makes the per-step change grow without bound, breaking size-independence and driving the tanh bound towards saturation."},
{"id": "decoder.inp.bias|eps_init|batch", "claimed": "-1", "verdict": "FALSIFIED", "supported": "-1/2", "measured": "-0.485 +- 0.015", "confidence": "high", "why": "At the first steps sqrt(v) is the size of the minibatch gradient, which scales as B^-1/2 when noise dominates and B^0 when the mean does; nothing gives B^-1. The measured slope matches -1/2."},
{"id": "encoder.mu.weight|eps_init|batch", "claimed": "-1/2", "verdict": "CONVENTION", "supported": "-1/2 under the asserted noise-dominated regime; 0 if the init gradient is mean-dominated", "measured": "-0.034 +- 0.018 (init), -0.119 +- 0.044 (trained) on my synthetic data", "confidence": "medium", "why": "The task asserts noise dominance, which gives -1/2. On real data the KL term's deterministic shrinkage of the weights makes the encoder's init gradient mean-dominated, which gives 0."},
{"id": "encoder.blocks.*.fc1.weight|init_std|width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "pre-activation slope -0.006 +- 0.005 (alternatives 0 / -1 give +1/2 / -1/2 analytically)", "confidence": "high", "why": "The fc1 pre-activation stays Theta(1) across n=64..1024. Any other exponent shifts it by exactly that power times sqrt(n)."},
{"id": "encoder.blocks.*.fc2.weight|init_std|depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "per-block increment -0.996 +- 0.004; stream -0.007 +- 0.007", "confidence": "high", "why": "Each block adds Theta(1/L) at init while the stream stays Theta(1), as criterion 3 requires. Exponent -1/2 would give -1/2."},
{"id": "encoder.blocks.*.fc1.weight|lr|width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.023 +- 0.008 (init), -0.012 +- 0.016 (trained); alternative -1/2 gives +0.477, +0.554", "confidence": "high", "why": "One Adam step on fc1 alone changes its pre-activation by a width-independent amount. The alternative lr grows it as sqrt(n)."},
{"id": "encoder.blocks.*.fc2.weight|lr|depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "single block -0.992 +- 0.010 (init), -0.999 +- 0.054 (trained); all blocks stream +0.002 +- 0.010", "confidence": "high", "why": "One block's update changes the stream by Theta(1/L), and all blocks together by Theta(1). Exponent 0 would give 0 for one block and +1 in total."},
{"id": "encoder.blocks.*.fc2.bias|lr|depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-1.000 +- 0.000", "confidence": "high", "why": "The bias adds directly to the branch output, so its step size sets the block's contribution. 1/L per block is what criterion 3 demands."},
{"id": "decoder.out.weight|lr|width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.013 +- 0.017 (init), -0.022 +- 0.026 (trained)", "confidence": "high", "why": "The readout step changes the reconstruction by a width-independent amount. The alternative lr n^-1/2 predicts +1/2."},
{"id": "encoder.mu.weight|eps_init|width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "-0.472 +- 0.043", "confidence": "high", "why": "At init dL/dmu is about n^-1/2, from both the decoder backward through the Theta(1) decoder.inp weights and the KL term on mu. The measured slope matches and separates from 0 and -1."},
{"id": "decoder.blocks.*.fc1.weight|eps_init|width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-1.002 +- 0.010", "confidence": "high", "why": "The decoder stream gradient is 1/n behind the muP readout, and fc1's gradient inherits it. The measurement is clean."},
{"id": "decoder.blocks.*.fc1.weight|eps_init|depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.972 +- 0.015", "confidence": "high", "why": "The backward pass through fc2, whose init is 1/L, gives fc1's gradient a 1/L factor. The alternative 0 is excluded."},
{"id": "decoder.out.weight|eps_trained|width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "+0.016 +- 0.031 (1500 steps), -0.012 +- 0.028 (400 steps)", "confidence": "high", "why": "The readout gradient is a Theta(1) residual times a Theta(1) normalised feature. It is flat in width before and after training."},
{"id": "encoder.inp.weight|eps_trained|width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.746 +- 0.095 (400 steps), -0.934 +- 0.253 (1500 steps); init value -1.475 +- 0.033", "confidence": "medium", "why": "Training moves the encoder hidden gradient from n^-3/2 at init towards n^-1 as the heads align, and the longer run is consistent with -1. The trend is pre-asymptotic and the error bar wide, but -3/2 is excluded."},
{"id": "encoder.logvar.weight|eps_trained|width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "+0.096 +- 0.092 (400), +0.025 +- 0.164 (1500); init value -0.494", "confidence": "medium", "why": "Once aligned, dL/dz is Theta(1), so the head's gradient is width-independent, unlike the n^-1/2 at init. The measurement agrees but the error bar is wide."},
{"id": "encoder.blocks.*.fc1.weight|eps_trained|depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-1.207 +- 0.110 with the mu init corrected; -0.288 +- 0.115 with all claims applied", "confidence": "medium", "why": "With the mu head at depth exponent 0 the fc1 gradient carries the 1/L from fc2, as claimed. The as-claimed run is distorted by the falsified mu init, which inflates the encoder backward pass by sqrt(L)."},
{"id": "encoder.blocks.*.fc1.weight|wd|width", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "decay/update output-effect ratio +0.213 +- 0.143", "confidence": "medium", "why": "With wd proportional to n (lr*wd fixed), one step's decay and one step's aligned update move fc1's output by the same order. wd exponent 0 would give slope -1."},
{"id": "decoder.blocks.*.fc2.weight|wd|depth", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "+0.010 +- 0.093 (encoder fc2: -0.106 +- 0.141)", "confidence": "medium", "why": "lr*wd fixed along depth keeps the decay/update ratio flat. Exponent 0 predicts -1, which is excluded."},
{"id": "encoder.blocks.*.norm.weight|wd|width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "+0.174 +- 0.200", "confidence": "medium", "why": "The gain is Theta(1) and its Adam step is Theta(lr), so the ratio is width-free. The measurement is noisy but excludes plus or minus 1."},
{"id": "decoder.out.weight|lr|batch", "claimed": "1/2", "verdict": "HOLDS", "supported": "1/2", "measured": "simulated drift -0.001 +- 0.000, diffusion -0.004 +- 0.004 (lr linear in B: +0.30 to +0.39)", "confidence": "medium", "why": "In the asserted noise-dominated regime, Adam's normalised update has mean proportional to sqrt(B) per step over D/B steps, so lr proportional to sqrt(B) keeps both drift and diffusion fixed. This was checked in simulation of the asserted regime, not on the VAE, whose gradients cannot be made to follow the asserted scaling."},
{"id": "encoder.inp.weight|lr|duration", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "simulated drift +0.001 +- 0.000, diffusion +0.004 +- 0.004 (lr D^-1: -0.47)", "confidence": "medium", "why": "With the mean gradient proportional to D^-1/2 asserted, lr proportional to D^-1/2 keeps the normalised-time trajectory fixed. This was checked in simulation of the asserted regime."},
{"id": "decoder.blocks.*.fc2.weight|wd|duration", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "decay fraction slope 0.000 (wd fixed: +0.30)", "confidence": "medium", "why": "lr*wd*steps must stay fixed, which with the claimed lr gives wd proportional to D^-1/2. The simulation confirms the decay fraction stays flat."},
{"id": "encoder.norm.weight|one_minus_beta1|duration", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "memory fraction of run slope 0.000 (fixed beta: -1.000)", "confidence": "medium", "why": "A memory spanning a fixed fraction of D/B steps needs 1-beta proportional to B/D. The trajectory is insensitive to beta1 here, so only the memory criterion separates the alternatives."},
{"id": "decoder.out.bias|one_minus_beta2|batch", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "memory fraction of run slope 0.000 (fixed beta: +1.000)", "confidence": "medium", "why": "Same reasoning as beta1 along the batch axis. Trajectory metrics did not discriminate, so the support is the memory criterion."},
{"id": "decoder.inp.weight|eps_trained|batch", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "real VAE trained -0.485 +- 0.066; simulated eps/sqrt(v) -0.002 (eps B^-1: -0.502)", "confidence": "high", "why": "The decoder's trained gradient is noise-dominated on real data, so sqrt(v) scales as B^-1/2. Scaling eps the same way keeps the eps/sqrt(v) ratio fixed."}
]}
```

Everything is in `/tmp/claude-0/-home-user/e7f12b34-e6c8-576d-ab0b-cf7834a5a8a2/scratchpad/exp/`. The scripts are `e1_init.py` through `e7_eps2.py`, and each one's log sits beside it.
