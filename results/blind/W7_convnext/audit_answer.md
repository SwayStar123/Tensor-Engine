I tested 19 cells, at least one per parameter class (stem conv, downsampling conv, dwconv, pwconv1/2 weights and biases, LayerNorm gains, LayerScale γ, head) and on both axes. **16 hold, 3 are falsified.** All three failures are cells where stage 1 breaks the pattern that stages 0 and 2 follow.

**Setup.** I wrote a harness around the given `model.py`, scaling each parameter's init, lr and wd by the claimed exponents across the whole model, with base lr 1e-3 and base wd 0.1, and a Lion step written by hand. Every measurement uses 3 seeds and a fixed batch of 4 images. The width sweep is n = 32, 64, 128, 256, 512 at L = 1; the depth sweep is L = 1, 2, 4, 8, 16 at n = 32. Slopes are least-squares log-log fits with standard errors. "Trained" means after 10 full-model Lion steps.

One measurement caveat: in float32, the decay effects on γ and the init-time contributions of the blocks are below rounding error, and the first slopes I got for them were wrong. I re-ran those in float64 and report only the float64 numbers for them.

## Derivation (what I expected before measuring)
Lion's update is a sign, so every entry moves by exactly lr. That gives the usual Adam-style μP rules:
- **Matrices whose fan-in grows with n** (pwconv1/2, the downsampling convs): init n^-1/2, lr n^-1, wd n^+1.
- **Head:** init n^-1, lr n^-1, wd n^+1.
- **Fixed fan-in kernels and all vectors** (stem conv, dwconv, biases, LayerNorm gains): exponent 0 for init, lr and wd.
- **The dwconv feeds a LayerNorm**, so its output scale cancels; only lr relative to init matters. That leaves a family (init a, lr a, wd −a), and "no extra multipliers" picks a = 0. The claim's stage-1 init of −1/2 combined with lr 0 is not in that family.
- **Depth:** the factor 1/L sits in γ (init L^-1, lr L^-1, wd L^+1), so γ ends up of size 1/L. The weights inside the block keep depth exponent 0 and still learn features at full strength.

## Measurements (slope ± se)

**Width axis (n = 32 … 512)**

| cell (claim) | what was measured | claimed scaling | alternative scaling | verdict |
|---|---|---|---|---|
| **stages.1 dwconv.weight init_std (−1/2)** | one step on the stage-1 dwconv alone: relative change of its output, and change of the following block LN output | rel: **+0.494±0.004** at init, **+0.239±0.012** trained; LN out: **+0.48±0.003** at init, +0.19±0.02 trained | init 0: rel +0.004±0.003; LN out −0.008±0.004 | **FALSIFIED → 0** |
| | knock-on: one step on the stage-1 pwconv1 / pwconv2 weight alone | +0.15±0.02 / +0.20±0.04 | init 0: −0.08 / −0.10 | |
| **stages.1 pwconv1.bias lr (+1/2)** | change of the pwconv1 output from one bias step | **+0.500±0.000** | lr 0: 0.000 | **FALSIFIED → 0** |
| **stages.1 pwconv2.bias wd (−1/2)** | (decay effect)/(update effect) on the pwconv2 output, trained, float64 | **−0.497±0.024**; the trained bias size is flat (+0.003±0.024) | wd 0: −0.005±0.024 | **FALSIFIED → 0** |
| head.weight init_std (−1) | logit RMS after 10 steps | −0.002±0.012 | −1/2: **+0.321±0.013**, logits grow 1.26 → 3.07 | HOLDS |
| head.weight lr (−1) | logit change from one head step | +0.001±0.039 (trained), −0.001±0.005 (init) | lr 0 predicts +1 | HOLDS |
| head.weight wd (+1) | (decay effect)/(update effect) on the logits | −0.012±0.026 | wd 0 predicts −1 | HOLDS |
| stages.1 pwconv2.weight lr (−1) | change of the pwconv2 output from one step on it | −0.097±0.036 (stage-1 plants corrected), still flattening | lr −1/2 predicts +1/2; lr 0 predicts +1 | HOLDS |
| stages.1 pwconv2.weight wd (+1) | (decay effect)/(update effect) | +0.012±0.013 (plants corrected); −0.065±0.016 as claimed | wd 0 predicts −1 | HOLDS |
| stages.1 pwconv1.weight init_std (−1/2) | pwconv1 output RMS at init | −0.005±0.001 | init 0 predicts +1/2 | HOLDS |
| downsample_layers.0.0.weight lr (0, stem) | change of the stem conv output from one step | +0.001±0.001 | lr −1 predicts −1 | HOLDS |
| downsample_layers.1.1.weight init_std (−1/2) | output RMS | −0.013±0.002 | init 0 predicts +1/2 | HOLDS |
| downsample_layers.1.1.weight lr (−1) | change of its output from one step | −0.063±0.008 (means 0.0178 → 0.0148, flattening) | lr −1/2 predicts +1/2 | HOLDS |
| stages.0 dwconv.weight lr (0) | change of the block LN output | −0.014±0.004 | — | HOLDS |
| norm.weight lr (0) | logit change from one final-norm-gain step | −0.003±0.011 | lr −1 predicts −1 | HOLDS |

**Depth axis (L = 1 … 16; float64 where marked)**

| cell (claim) | what was measured | claimed scaling | alternatives | verdict |
|---|---|---|---|---|
| gamma lr (−1) | logit change from one step on all γ, trained | +0.09±0.06 | lr 0: +0.90±0.06; lr −1/2: +0.55±0.06 | HOLDS |
| gamma init_std (−1), float64 | total stream change from all blocks at init | −0.499±0.003; each block's own share is −1 exactly | init 0: +0.501±0.003, grows without bound | HOLDS (degenerate) |
| gamma wd (+1), float64 | (decay effect)/(update effect) on the block output | −0.001±0.005 | wd 0: −1.001±0.005 | HOLDS |
| pwconv1.weight lr (0) | logit change from one step on all pwconv1 weights; feature change inside one block | +0.06±0.06; −0.05±0.03 | lr −1: −1.37±0.09; −1.11±0.02 (block goes lazy) | HOLDS |
| pwconv2.weight wd (0), float64 | (decay effect)/(update effect) | +0.009±0.021 | — | HOLDS |

Two things to know from the sweeps:
- With the claimed scaling, a full training step's logit change and the logit RMS stay flat in depth (−0.01±0.03 and 0.00±0.01). Nothing blew up or froze at any size I ran.
- One width slope stays slightly negative: a step on all non-head parameters moves the logits with slope −0.14±0.02. It is the same with the stage-1 cells corrected (−0.135±0.021) and looks pre-asymptotic: the per-size values level off from n = 128 (0.0075, 0.0074, 0.0067). Under the head-init −1/2 alternative it turns positive (+0.115±0.051).

```json
{"cells": [
{"id": "stages.1.*.dwconv.weight:init_std:width", "claimed": "-1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "relative output change per step +0.494+-0.004 (init), +0.239+-0.012 (trained); with init 0: +0.004+-0.003", "confidence": "high", "why": "The dwconv feeds a LayerNorm, so only lr relative to init matters; shrinking init as n^-1/2 while lr stays at 0 makes its effect on the LN output grow as sqrt(n) (+0.48), and it also inflates the stage-1 pwconv updates downstream. The supported family is (init a, lr a, wd -a) with a = 0, matching stages 0 and 2."},
{"id": "stages.1.*.pwconv1.bias:lr:width", "claimed": "1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "+0.500+-0.000 (claim) vs 0.000 (lr exponent 0)", "confidence": "high", "why": "A Lion bias step moves every pre-activation by exactly lr, whatever the width. Any positive exponent makes the pre-activation change grow with n, which breaks stability."},
{"id": "stages.1.*.pwconv2.bias:wd:width", "claimed": "-1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "decay/update ratio -0.497+-0.024 (claim) vs -0.005+-0.024 (wd 0); trained |b| +0.003+-0.024", "confidence": "high", "why": "The trained bias size does not depend on width, so the decay/update ratio is wd*|b| and needs wd exponent 0. With -1/2 the balance between decay and learning shifts as n^-1/2."},
{"id": "head.weight:init_std:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "trained logit rms -0.002+-0.012 vs +0.321+-0.013 with init -1/2", "confidence": "high", "why": "Hidden features move by Theta(1) along the head's own init direction, so a 1/sqrt(n) head makes the logits grow as sqrt(n) after training. A 1/n head keeps them flat."},
{"id": "head.weight:lr:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "+0.001+-0.039 (trained), -0.001+-0.005 (init)", "confidence": "high", "why": "A sign update of size lr against n aligned Theta(1) inputs moves the logits by lr*n. lr ~ 1/n keeps that flat, while lr 0 would predict slope +1."},
{"id": "head.weight:wd:width", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "-0.012+-0.026", "confidence": "high", "why": "The decay effect lr*wd*(W x) is Theta(lr*wd) and the update effect is Theta(lr*n). wd ~ n keeps the ratio flat, as measured."},
{"id": "stages.1.*.pwconv2.weight:lr:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.097+-0.036 with the stage-1 plants corrected (+0.197+-0.035 as claimed, from the dwconv plant)", "confidence": "medium", "why": "Once the stage-1 dwconv init is corrected, the output change per step is flat and still levelling off, far from the +1/2 or +1 of the alternatives. As written, the slope is inflated by the wrong dwconv init upstream, not by this cell."},
{"id": "stages.1.*.pwconv2.weight:wd:width", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "+0.012+-0.013 (plants corrected), -0.065+-0.016 (as claimed)", "confidence": "high", "why": "The decay/update ratio on the pwconv2 output is flat, while wd 0 would give slope -1."},
{"id": "stages.1.*.pwconv1.weight:init_std:width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "pwconv1 output rms at init -0.005+-0.001", "confidence": "high", "why": "The input is a LayerNorm output with Theta(1) coordinates and fan-in C, so 1/sqrt(n) keeps the pre-activations Theta(1). Init 0 would give +1/2."},
{"id": "downsample_layers.0.0.weight:lr:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "+0.001+-0.001", "confidence": "high", "why": "The stem has a fixed fan-in of 12, so a fixed lr moves its outputs by Theta(1). lr -1 would give slope -1."},
{"id": "downsample_layers.1.1.weight:init_std:width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "-0.013+-0.002", "confidence": "high", "why": "The fan-in is 4C with Theta(1) LayerNorm inputs, so the output rms stays flat. Init 0 would give +1/2."},
{"id": "downsample_layers.1.1.weight:lr:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.063+-0.008 (flattening, pre-asymptotic)", "confidence": "medium", "why": "The output change per step is nearly flat and levelling off at large n, the batch-rank pre-asymptote. lr -1/2 would give +1/2."},
{"id": "stages.0.*.dwconv.weight:lr:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "-0.014+-0.004 (LN output change)", "confidence": "high", "why": "The depthwise fan-in is a fixed 49 and the init has exponent 0, so the relative output change is width-independent."},
{"id": "norm.weight:lr:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "-0.003+-0.011 (logit change, trained)", "confidence": "high", "why": "A gain step of lr changes the normalized features by Theta(lr), and a 1/n head summing n aligned terms keeps the logit change Theta(1)."},
{"id": "stages.1.*.gamma:lr:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "+0.09+-0.06 (all-gamma step -> logits) vs +0.90 (lr 0), +0.55 (lr -1/2)", "confidence": "high", "why": "Each block's gamma step moves the stream by Theta(1/L), so the summed function change stays flat. The alternatives grow with depth."},
{"id": "stages.1.*.gamma:init_std:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "total init stream change -0.499+-0.003 (float64) vs +0.501+-0.003 with init exponent 0", "confidence": "medium", "why": "Each block contributes LAYER_SCALE_INIT/L, so the total init contribution stays bounded, while exponent 0 grows it without bound. With a base of 1e-6 any exponent <= -1 works in practice (a degenerate direction), and -1 is the natural member."},
{"id": "stages.1.*.gamma:wd:depth", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "-0.001+-0.005 vs -1.001+-0.005 with wd 0 (float64)", "confidence": "high", "why": "The trained gamma scales as 1/L (measured -1.005), so the decay/update ratio wd*|gamma| needs wd ~ L. The float32 result was swamped by rounding and is discarded."},
{"id": "stages.1.*.pwconv1.weight:lr:depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "+0.06+-0.06 (all pwconv1 -> logits); in-block feature change -0.05+-0.03; lr -1 gives -1.37 / -1.11", "confidence": "high", "why": "The 1/L is carried by gamma, so the blocks' weights still change their own features by Theta(1) and the total logit change stays flat. lr ~ 1/L makes the blocks lazy."},
{"id": "stages.1.*.pwconv2.weight:wd:depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "+0.009+-0.021 (float64)", "confidence": "high", "why": "Decay and update both act inside the block before the gamma factor, so their ratio does not depend on L."}
]}
```

The scripts are in `/tmp/claude-0/-home-user/67bc4325-bc94-50f7-a028-a2f1ac6f8eb7/scratchpad/cx/`: `h.py` is the harness, `ew.py` the width sweep and `ed.py` the depth sweep. Set `F64=1` to run in float64.
