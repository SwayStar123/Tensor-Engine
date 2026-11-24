I tested 26 cells. Three are falsified, two depend on how the regime is read (`CONVENTION`), and the other 21 hold.

**The three falsified cells:**
- **`stages.1.*.conv2.weight:init_std:width`** (claimed −1): it should be −1/2. With the claimed init, one step changes the layer output in proportion to n.
- **`stages.0.*.conv1.weight:lr:batch`** (claimed 5/2): it should be 2. With 5/2 the weight's trajectory no longer matches across batch sizes.
- **`transitions.0.conv2.weight:wd:batch`** (claimed −1/2): it should be −1. With −1/2 the weight shrinks more and more as the batch grows.

In all three cases the corrected exponent brings the measured slopes back to zero.

**Two things that drive the results:**
- Every convolution is followed by BatchNorm, so a conv weight's overall scale does not change the forward pass. Its init scale and lr are therefore not independent. They form a family: init ∝ size^a with lr ∝ size^(2a+1). The same applies along depth.
- Decaying such a weight changes the BN output by exactly zero; I measured it at about 1e-12. That makes criterion 5 ambiguous for every conv weight.

**Setup:** CPU PyTorch on the exact source. The claimed scalings were applied to the whole model. Slopes are pooled log-log least-squares fits ± standard error, over 3–6 seeds per size.
- **Width:** n = 16 to 256, up to 512 for the borderline cells; depth 1, batch 4.
- **Depth:** L = 1 to 32 at width 16.
- **Batch:** B = 4 to 32 at width 16, depth 1, with 2048 images per run (512 down to 64 steps), noisy labels, base 1−μ = 0.1.

One-step tests update one parameter alone and measure the change in the output of the BatchNorm that parameter feeds ("Δfeed"), in the block output ("Δblk") and in the logits.

### Width

| cell | claim | prediction (claim / alternative) | measured |
|---|---|---|---|
| `stages.1.*.conv2.weight` init −1, lr 0 | −1 | Δfeed 0 / +1 if the init is off the family | **Δfeed +0.97±0.02**, Δlogit +0.95±0.03; pre-BN variance −0.99±0.01. Same tensor with init −1/2: Δfeed −0.03±0.02 |
| `stages.0.*.conv2.weight` lr 0 | 0 | 0 / ±1 | −0.11±0.02 over 16–256, levelling off: 9e-4 at n=32, 8e-4 at n=64 through 512 |
| `stages.2.*.conv1.weight` lr 0 | 0 | 0 / ±1 | +0.02±0.02 |
| `transitions.0.shortcut.0.weight` lr 0 | 0 | 0 / ±1 | −0.18±0.01 over 32–512, −0.09±0.015 over 128–512 (still flattening); Δlogit flat. `transitions.1` shortcut: −0.003±0.019 |
| `bn1.weight`, `stages.0.*.bn1.weight`, `stages.2.*.bn1.bias` lr +1 | 1 | 0 / ±1 | +0.04±0.03, +0.05±0.03, +0.03±0.02 |
| `fc.weight` init −1 | −1 | hidden-layer Δfeed 0 / +1/2 with the source's −1/2 | claim −0.02±0.02; −1/2 gives **+0.48±0.02**. Logits at init −0.47±0.03, so still O(1) |
| `fc.weight` lr −1, `fc.bias` lr 0 | | Δlogit 0 / ±1 | −0.00±0.04, −0.01±0.04 |
| `fc.weight` wd +1 (after 60 training steps) | 1 | decay/update effect ratio 0 / ±1 | +0.06±0.12 |
| `bn1.weight` wd −1 (after training) | −1 | ratio 0 / ±1 | −0.18±0.09 |
| hidden conv weights, change from one step | | | relative (Frobenius) size of the update: −0.49±0.02 |

On the first row: with init ∝ n^−1 and lr ∝ n^0 the tensor is off the family. The pre-BN variance shrinks like 1/n, so BatchNorm's fixed eps of 1e-5 will eventually swamp it. Either init −1/2 with lr 0, or init −1 with lr −1, is consistent.

**Conv wd along width (`stages.1.*.conv1.weight:wd:width`, claimed 0):**
- Decay's effect on the BN output is exactly 0.
- Measured on the pre-BN output instead, the decay/update ratio is −0.03±0.08.
- After a fixed 100 steps, the weight-norm ratio has slope −0.03±0.00 with the claimed 0. With wd ∝ n^−1 it is +0.70±0.05, so decay disappears as width grows.
- At long-run equilibrium the per-step rotation of the weight becomes √(2·lr·wd), while the update's relative size scales as n^−1/2. That reading would give wd ∝ n^−1.

So it is `CONVENTION`: 0 under the fixed-step or pre-BN reading, −1 under the equilibrium reading. The claim's 0 fits the "fixed number of steps" regime better.

### Depth (one step on the middle block; claimed lr ∝ L for conv/bn1, ∝ 1/L for bn2)

| cell | prediction: claim / alternative lr∝L⁰ | measured, stage 0 (stage 2) |
|---|---|---|
| conv1 lr +1 | Δfeed 0, Δblk −1 / −1, −2 | 0.00±0.02, −0.97±0.03 (+0.02, −0.95). Alternative: −1.00, −1.97 |
| bn1.weight lr +1 | 0, −1 | +0.02, −0.94 (+0.04, −0.90). Alternative: −0.99, −1.91 |
| bn2.weight lr −1 | Δblk −1 / 0 | −0.81±0.05 (−0.95±0.02). Alternative: +0.19 (+0.04) |
| bn2.bias lr −1 | −1 / 0 | −0.99±0.04 (−0.96±0.03). Alternative: +0.01 (+0.04) |
| bn2.weight init −1 (γ = 1/L) | per-block change −1, stream rms 0 | −0.94±0.00 and −0.11±0.01. The stream settles near 0.71, the stem's ReLU level, so it does not collapse. γ=1: stream +0.46 (5.2 at L=32). γ=1/√L: per-block change −0.45 |
| bn2.weight wd +1 (after training) | decay/update ratio 0 / ±1 | −0.11±0.03 |
| conv1.weight wd −1 (after training) | pre-BN ratio 0 / ±1 | −0.04±0.05; logits −0.11±0.05, loss flat |

### Batch (total images fixed; slopes of quantities that should not depend on B)

| quantity | claim as given | with corrections (2, −1) | alternative: μ fixed, lr∝B, wd∝B⁰ |
|---|---|---|---|
| `stages.0.*.conv1` angle moved from init / norm ratio | **+0.60±0.01 / −0.23±0.00** | +0.02±0.01 / −0.00 | +0.01 / −0.00 |
| `transitions.0.conv2` angle / norm ratio | **+0.46±0.02 / −0.41±0.01** | +0.01±0.01 / −0.00 | −0.02 / −0.00 |
| `conv1.weight` displacement / angle | −0.03±0.01 / −0.04±0.02 | +0.02 / +0.02 | +0.01 / +0.01 |
| `stages.0.*.conv2` norm ratio, `fc.weight` displacement, `bn1.weight` displacement | 0.00, +0.01, 0.00 | 0.00, +0.01, 0.00 | 0.00, +0.01, 0.00 |
| test loss at 25/50/75/100 % of the run | ≈0 | ≈0 | ≈0 |

On the momentum exponent: the alternative (μ fixed) also keeps every trajectory measure flat. The workable choices form a family: 1−μ ∝ B^c, lr ∝ B^(1+c), wd ∝ B^(−c). The claim picks c = 1, which also keeps the momentum time constant fixed as a fraction of the run. It needs 1−μ ≤ 1, so B can grow at most 10× from the base with μ = 0.9. That cell is `CONVENTION`.

```json
{"cells": [
{"id": "stages.1.*.conv2.weight:init_std:width", "claimed": "-1", "verdict": "FALSIFIED", "supported": "-1/2", "measured": "one-step dBN-out slope +0.97+-0.02 (control with -1/2: -0.03+-0.02)", "confidence": "high", "why": "The conv feeds BatchNorm, so init and lr form the family (a, 2a+1); with lr width 0 the init must be -1/2. With init -1 the one-step feature change grows like n and the pre-BN variance shrinks like 1/n, so BN's fixed eps eventually dominates."},
{"id": "stages.0.*.conv1.weight:lr:batch", "claimed": "5/2", "verdict": "FALSIFIED", "supported": "2", "measured": "angle-from-init slope +0.60+-0.01, norm-ratio -0.23+-0.00 (with 2: +0.02+-0.01, 0.00)", "confidence": "high", "why": "With 1-mu ~ B, the effective lr lr/(1-mu) must scale like B for the same drift and noise per unit of run, so lr ~ B^2. The extra B^1/2 makes the weight's trajectory depend on batch size, as measured."},
{"id": "transitions.0.conv2.weight:wd:batch", "claimed": "-1/2", "verdict": "FALSIFIED", "supported": "-1", "measured": "norm-ratio slope -0.41+-0.01, angle +0.46+-0.02 (with -1: 0.00, +0.01+-0.01)", "confidence": "high", "why": "Total decay over the run is exp(-lr*wd*N/B), which needs lr*wd ~ B, i.e. wd ~ B^-1 given lr ~ B^2. With -1/2 the total decay grows like B^1/2 and the weight shrinks more at larger batch."},
{"id": "stages.0.*.conv1.weight:lr:depth", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "dBN-out -0.00+-0.02, dblock -0.97+-0.03 (lr L^0: -1.00, -1.97)", "confidence": "high", "why": "The gradient passes through bn2's gain 1/L, so lr ~ L keeps the block's internal features learning at Theta(1) while the block's output changes by Theta(1/L). The measurement separates this cleanly from the alternative."},
{"id": "stages.0.*.bn2.weight:init_std:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "per-block stream change -0.94+-0.00; stream rms -0.11+-0.01 (settles at ~0.71)", "confidence": "high", "why": "A gain of 1/L gives each branch Theta(1/L), as criterion 3 asks; gamma=1 grows the stream (+0.46) and gamma=1/sqrtL gives per-block -0.45. The slight rms decline is pre-asymptotic: it approaches the stem's ReLU level and does not collapse."},
{"id": "stages.0.*.bn2.weight:lr:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "dblock -0.81+-0.05 stage0, -0.95+-0.02 stage2 (lr L^0: +0.19, +0.04)", "confidence": "high", "why": "The gain's gradient does not depend on L, so dgamma ~ lr must be Theta(1/L). The alternative makes each block's change size-independent and the total grow like L."},
{"id": "stages.2.*.bn2.bias:lr:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "dblock -0.96+-0.03 (lr L^0: +0.04)", "confidence": "high", "why": "Same reasoning as the gain: the shift adds straight to the branch output, so its step must be Theta(1/L). Measured as predicted."},
{"id": "stages.0.*.bn2.weight:wd:depth", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "decay/update effect ratio after 60 steps -0.11+-0.03", "confidence": "medium", "why": "gamma ~ 1/L and dgamma ~ 1/L make the relative update L-independent, so lr*wd must be fixed and wd ~ L. The ratio is roughly flat; the alternatives predict +-1."},
{"id": "stages.0.*.conv1.weight:wd:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "pre-BN decay/update ratio -0.04+-0.05 (post-BN decay effect exactly 0)", "confidence": "medium", "why": "lr ~ L with a Theta(1) relative update needs lr*wd fixed, so wd ~ 1/L. The pre-BN reading and the equilibrium-rotation reading agree along depth."},
{"id": "stages.1.*.conv1.weight:wd:width", "claimed": "0", "verdict": "CONVENTION", "supported": "0 (pre-BN / fixed-step norm reading) or -1 (equilibrium-rotation reading)", "measured": "pre-BN ratio -0.03+-0.08; norm ratio after 100 steps -0.03+-0.00 (wd n^-1: +0.70+-0.05); relative update size -0.49+-0.02", "confidence": "medium", "why": "Decaying a BN-followed conv changes its output by exactly zero, so criterion 5 is inapplicable as written. Over a fixed number of steps wd 0 keeps the norm trajectory width-independent; at equilibrium the per-step rotation sqrt(2 lr wd) must match the n^-1/2 update size, which gives -1."},
{"id": "stages.0.*.conv2.weight:lr:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "-0.11+-0.02 over n=16-256, flat from 64 to 512", "confidence": "high", "why": "Hidden SGD weights with init ~ n^-1/2 behind a 1/n-scaled head need a width-independent lr. The slight slope comes from the smallest width."},
{"id": "stages.2.*.conv1.weight:lr:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "+0.02+-0.02", "confidence": "high", "why": "Same muP reasoning as the other hidden convs. Flat, against an alternative of +-1."},
{"id": "transitions.0.shortcut.0.weight:lr:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "-0.18+-0.01 (32-512), -0.09+-0.015 (128-512); transitions.1: -0.003+-0.019", "confidence": "medium", "why": "The slope keeps flattening with width and the logit change is flat, which points to a pre-asymptotic effect rather than a nonzero exponent. Clearly rejects +-1."},
{"id": "bn1.weight:lr:width", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "+0.04+-0.03", "confidence": "high", "why": "The gain's gradient carries the backward signal of order 1/n per channel, so lr ~ n gives a Theta(1) change. Flat as predicted."},
{"id": "stages.0.*.bn1.weight:lr:width", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "+0.05+-0.03", "confidence": "high", "why": "Same as the stem gain. The alternatives predict +-1."},
{"id": "stages.2.*.bn1.bias:lr:width", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "+0.03+-0.02", "confidence": "high", "why": "Like any bias, the shift needs lr ~ fan_out. Flat as predicted."},
{"id": "bn1.weight:wd:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "decay/update ratio after training -0.18+-0.09", "confidence": "low", "why": "lr ~ n with a Theta(1) relative update needs lr*wd fixed. The measurement is noisy but rules out +-1."},
{"id": "fc.weight:init_std:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "hidden one-step change -0.02+-0.02 (source -1/2: +0.48+-0.02); logits at init -0.47+-0.03", "confidence": "high", "why": "With width-independent hidden lr the head must scale like 1/n, otherwise hidden updates blow up like n^1/2, as measured. Logits stay O(1)."},
{"id": "fc.weight:lr:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "dlogit -0.00+-0.04", "confidence": "high", "why": "The head's update is aligned with its n-dimensional input, so lr ~ 1/n gives a Theta(1) logit change. The alternatives predict +-1."},
{"id": "fc.weight:wd:width", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "decay/update logit-effect ratio +0.06+-0.12", "confidence": "medium", "why": "After training W h is Theta(1), so lr*wd must be fixed and wd ~ n. The ratio is flat within error."},
{"id": "fc.bias:lr:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "-0.01+-0.04", "confidence": "high", "why": "The logit bias's gradient does not depend on width. Flat."},
{"id": "conv1.weight:lr:batch", "claimed": "2", "verdict": "HOLDS", "supported": "2 (given 1-mu ~ B)", "measured": "displacement -0.03+-0.01, angle -0.04+-0.02", "confidence": "high", "why": "Noise-dominated SGD needs lr/(1-mu) ~ B, and with the claimed 1-mu ~ B that gives lr ~ B^2. The trajectory and test loss at every fraction of the run are B-independent."},
{"id": "conv1.weight:one_minus_beta1:batch", "claimed": "1", "verdict": "CONVENTION", "supported": "family c in [0,1]: 1-mu ~ B^c, lr ~ B^(1+c), wd ~ B^-c; claim c=1, alternative c=0", "measured": "c=1: displacement -0.03+-0.01; c=0: +0.01+-0.01; test-loss slopes ~0 for both", "confidence": "medium", "why": "Both choices keep drift and noise per unit of run fixed, and both keep every measured trajectory flat. c=1 also keeps the momentum time constant fixed as a fraction of the run but needs 1-mu <= 1."},
{"id": "stages.0.*.conv2.weight:wd:batch", "claimed": "-1", "verdict": "HOLDS", "supported": "-1 (given lr ~ B^2)", "measured": "norm-ratio slope -0.00+-0.00, angle -0.04+-0.01", "confidence": "high", "why": "lr*wd*N/B stays fixed, so the decay over the run does not depend on B. This contrasts directly with the -1/2 cell."},
{"id": "fc.weight:lr:batch", "claimed": "2", "verdict": "HOLDS", "supported": "2", "measured": "displacement +0.01+-0.01", "confidence": "high", "why": "Same linear-scaling argument as for the other weights. Flat."},
{"id": "bn1.weight:lr:batch", "claimed": "2", "verdict": "HOLDS", "supported": "2", "measured": "displacement -0.00+-0.00", "confidence": "high", "why": "Same linear-scaling argument. Flat."},
{"id": "stages.0.*.conv2.weight:lr:depth", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "dBN-out/gamma flat (dBN-out -0.98+-0.02 includes gamma ~ 1/L), dblock -0.95+-0.02 (lr L^0: -1.98, -1.95)", "confidence": "high", "why": "The internal normalised feature changes by Theta(1) and the block output by Theta(1/L), as criterion 3 requires. The lr L^0 alternative leaves the block lazy."}
]}
```

The experiment scripts are in `/tmp/claude-0/-home-user/5f69a3ca-e7df-5373-8427-430597d107ee/scratchpad/exp/`.
