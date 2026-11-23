# Verdict: no cell falsified; one `CONVENTION` (head wd along width)

I derived 34 cells independently and then measured them. All 34 derivations match the claim, and 33 measurements separate it from the nearest alternatives. The exception is `head.weight.wd.width`, where the init-time reading of the weight-decay criterion gives +1/2 instead of the claimed 0.

## Setup

- **Scalings:** every claimed knob, lr, eps and wd exponent was applied to the whole model; base lr 0.02, base eps 1e-8, base wd 0.1.
- **Width sweep:** n = 32…1024 (six sizes) at L = 2, 5 seeds.
- **Depth sweep:** L = 1…32 (six sizes) at n = 64, 5 seeds.
- **Data:** batch 2×16, random targets, measured at init and again after 8 AdamW steps ("trained").
- **Slopes:** log-log OLS over all (size, seed) points, ± standard error; "tail" is the last three sizes.

Per parameter class P (block index L//2 for block parameters) I measured:

- **act:** RMS of the knob-scaled output of the layer P feeds.
- **grad / sqrt(v̂):** RMS of the stored-tensor gradient at init, and of Adam's sqrt(v̂) after 8 steps (the quantity eps is added to).
- **dout:** RMS change of P's layer output from one AdamW step on P alone.
- **dloss_one / dloss_all:** loss decrease from one step on P alone, in one block or in all blocks. This is the aligned part of the function change.
- **dlogit:** RMS logit change from the same step. This also contains an unaligned part that shrinks like n^-1/2, so it is pre-asymptotic at these sizes.
- **decay/update:** `lr·wd·rms(out) / dout`. The decay's effect on the layer output is exactly `lr·wd·out`, since the output is linear in P.

## Derivation (matches the claim everywhere)

- **Knobs:** stored entries are N(0,1), so each knob is the effective init std. Hidden weights have fan-in ∝ n, giving n^-1/2; `m_head` is n^-1 (mean-field readout); the branch-final knobs `m_o` and `m_fc2` carry L^-1.
- **lr:** an Adam step moves stored entries by about lr, so the aligned output change is fan_in·m·lr. That is n^{1/2}·lr for hidden weights (lr ∝ n^-1/2), lr for the head, embeddings and gains (exponent 0). The L^-1 already sits in the knob, so lr has depth exponent 0.
- **eps:** the gradient of the loss with respect to a stream coordinate is ∝ n^-1. Stored-tensor gradients are therefore n^-1 for embeddings, head and `ln_f`; n^-1·L^-1 for block gains; and m·n^-1·L^-1 = n^-3/2·L^-1 for block matrices.
- **wd:** the decay effect is lr·wd·out and the update effect is the same order as out, so lr·wd must be constant. That gives n^{+1/2} for hidden weights and 0 elsewhere, with depth 0.

## Width (slope vs n; claim predicts the "pred" column)

| quantity | pred | nearest alternative | measured (init) | measured (trained) |
|---|---|---|---|---|
| act q / k / v / fc1 (knob −1/2) | 0 | ±1/2 | +0.005±0.003 / −0.002±0.003 / 0.000±0.003 / +0.002±0.002 | ≈0 (all within ±0.007) |
| attention-logit std | 0 | +1 if knob 0 | +0.006±0.005 | −0.010±0.010 |
| branch out o / fc2 (knob −1/2) | 0 | ±1/2 | +0.003±0.006 / +0.004±0.005 | −0.007±0.008 / −0.026±0.005 |
| final stream RMS | 0 | – | +0.002±0.003 | −0.001±0.004 |
| logits RMS (`m_head` −1) | −1/2 | 0 if −1/2 | −0.499±0.004 | −0.161±0.008 (tail −0.09; trained part is Θ(1)) |
| grad wte / wpe / head / ln_f | −1 | −1/2 | −1.015±0.007 / −1.021±0.007 / −1.002±0.003 / −1.081±0.016 (tail −0.99) | sqrt(v̂): −1.005 / −1.007 / −0.993 / −0.913 (tail −0.97) |
| grad ln_1 / ln_2 | −1 | −1/2, −3/2 | −1.020±0.009 / −1.018±0.013 | −0.975±0.015 / −1.004±0.008 |
| grad q / k / v / o / fc1 / fc2 | −3/2 | −1, −2 | −1.534 / −1.526 / −1.511 / −1.517 / −1.512 / −1.509 (se ≤0.013) | sqrt(v̂): −1.506 / −1.500 / −1.497 / −1.504 / −1.500 / −1.499 (se ≤0.013) |
| dout q / k / v / fc1 (lr −1/2) | 0 | +1/2 (lr 0), −1/2 (lr −1) | −0.10 / −0.12 / −0.09 / −0.09 (tails −0.04, −0.05, −0.03, −0.04) | same pattern, tails −0.04 |
| dout o / fc2 | 0 | ±1/2 | −0.031±0.013 / −0.029±0.007 | −0.119±0.016 (tail −0.02) / −0.071±0.007 (tail −0.02) |
| dout wte / wpe / gains (lr 0) | 0 | – | 0.000 (exact) | 0.000 |
| dlogit head (lr 0) | 0 | ±1/2 | −0.023±0.006 | −0.038±0.014 |
| dloss_one, all 12 classes | 0 | ±1/2 | −0.007 … −0.034; ln_f −0.083±0.017 (tail +0.002) | −0.069 … +0.034, tails within ±0.03 |
| decay/update wte / wpe / gains | 0 | – | 0.00 | 0.00 (ln_f +0.016±0.002) |
| decay/update q / k / v / o / fc1 / fc2 (wd +1/2) | 0 | −1/2 if wd 0 | +0.105 / +0.121 / +0.087 / +0.034 / +0.093 / +0.033 (tails ≤+0.04) | +0.11 / +0.12 / +0.10 / +0.11 / +0.10 / +0.05 (tails ≤+0.05) |
| decay/update head (wd 0) | 0 | – | **−0.476±0.007** | −0.123±0.013 (tail −0.07±0.03) |

- **Pre-asymptotic dout:** the −0.1 slopes for q/k/v/fc1 are a finite-size correction; the means flatten (for example fc1: 0.0279, 0.0240, 0.0221, 0.0211, 0.0204, 0.0200). They are far from ±1/2.
- **dlogit is inconclusive on its own:** RMS logit change has slopes of −0.2 to −0.47 at init, with tails still at −0.08 to −0.41. I rely on dloss and dout instead; dlogit is not counted as support.
- **Training:** loss drop over 8 steps has slope +0.015±0.003 (3.18 → 3.37), all runs finite, and the maximum attention logit after training is about 4.5–6.5 at every width.

## Depth (slope vs L, n = 64)

| quantity | pred | nearest alternative | measured (init) | measured (trained) |
|---|---|---|---|---|
| branch out o / fc2 (knob −1) | −1 | −1/2 | −1.014±0.010 / −1.003±0.004 | −1.015±0.013 / −1.010±0.006 |
| final stream, logits, attention-logit std | 0 | – | −0.094±0.007 (2.0 → 1.43, tail −0.04) / 0.000±0.005 / +0.007±0.006 | −0.098 / +0.002 / −0.005 |
| grad wte / wpe / head / ln_f (eps 0) | 0 | −1 | −0.037 / −0.038 / +0.001 / −0.008 | sqrt(v̂): −0.043 / −0.045 / −0.002 / +0.013 |
| grad ln_1 / ln_2 (eps −1) | −1 | 0, −1/2 | −0.938±0.019 / −0.929±0.019 (tails −1.00, −0.99) | sqrt(v̂): −0.871±0.020 / −0.914±0.012 (tails −0.98, −0.97) |
| grad q / k / v / o / fc1 / fc2 (eps −1) | −1 | −1/2, −2 | −0.96 / −0.95 / −0.94 / −0.95 / −0.92 / −0.92 (tails −0.99 … −1.06) | sqrt(v̂): −0.93 / −0.92 / −0.95 / −0.97 / −0.94 / −0.94 (tails −0.98 … −1.02) |
| dout q / k / v / fc1 (lr 0) | 0 | ±1/2 | −0.006 / −0.002 / −0.014 / −0.023 (se ≤0.007) | ≤0.013 in magnitude |
| dout o / fc2 (per-block Θ(1/L)) | −1 | −1/2 | −1.043±0.018 / −1.024±0.008 | −1.027±0.016 / −0.996±0.007 |
| dloss_one, block parameters | −1 | −1/2 | −0.91 … −0.96 (tails −0.97 … −1.06) | −0.74 (ln_1) … −1.04 |
| dloss_all, block parameters (total Θ(1)) | 0 | +1/2 (branch knob −1/2), −1/2 (lr −1/2) | +0.04 … +0.08, tails within ±0.02 | −0.03 … +0.09; ln_1 **+0.258±0.020** (tail +0.107±0.034) |
| decay/update, block matrices (wd 0) | 0 | ±1 | 0.00 … +0.03 | −0.014 … +0.012 |
| decay/update head | 0 | – | +0.094±0.011 (tail +0.055) | +0.049±0.012 |

- **`ln_1` after training:** the all-block loss decrease still grows with L (0.0047, 0.0065, 0.0089, 0.0101, 0.0109, 0.0117), but it is saturating. I read this as pre-asymptotic and lowered confidence on that cell.
- **Training:** loss drop over 8 steps has slope +0.032±0.004, all runs finite.
- **Joint growth:** from (32, 1) to (512, 16) everything stayed finite; final loss went 1.41 → 0.65, stream RMS 1.98 → 1.45, maximum attention logit ≤6.4, and the per-class all-block loss decrease was flat (for example fc1 0.090 → 0.126, wte 0.060 → 0.055).

## Controls (can the harness see a wrong exponent?)

Each control changes one group of exponents and leaves the rest as claimed.

| control | metric | predicted shift | measured |
|---|---|---|---|
| `m_head` width −1/2 | dloss_one wte / fc2 | +1/2 | +0.486±0.014 / +0.494±0.011 |
| hidden lr width 0 | dout fc1 / fc2 / o; dloss_one fc1 | +1/2 | +0.392±0.009 (tail +0.44) / +0.471±0.009 / +0.480±0.019; +0.478±0.009 |
| `m_o`, `m_fc2` depth −1/2 | dloss_all fc1 / o / q (init) | +1/2 | +0.531±0.009 / +0.556±0.014 / +0.446±0.014 |

With the `m_head` control, trained logits also grow with width (slope +0.225±0.007). So a half-power error would have been detected in each case.

## The one `CONVENTION` cell

`head.weight.wd.width`: with `m_head` ∝ n^-1, the init logits are n^-1/2 while one head step moves them by Θ(1)·lr. At init the decay-to-update ratio therefore falls as n^-0.48, and balancing it would need wd ∝ n^{+1/2}. After training, the learned (aligned) part of the head gives Θ(1) logits and the ratio flattens (−0.12, tail −0.07±0.03), which is the reading behind the claimed 0. The case specifies the trained regime, so 0 is defensible; the sizes here do not fully reach the plateau.

```json
{"cells": [
{"id": "blocks.*.attn.m_q.value.width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "q coord rms slope +0.005 +- 0.003; attention-logit std +0.006 +- 0.005 (pred 0; alt knob 0 gives +1/2)", "confidence": "high", "why": "Query coordinates and attention logits stay Theta(1) across n=32..1024 at init and after 8 steps. Any other exponent would give a +-1/2 slope."},
{"id": "blocks.*.attn.m_v.value.width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "v coord rms slope 0.000 +- 0.003 (pred 0)", "confidence": "high", "why": "Value coordinates are width-independent at init and after training. Fan-in is n with unit stored entries, so n^-1/2 is forced."},
{"id": "blocks.*.attn.m_o.value.width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "attn branch rms slope +0.003 +- 0.006 init, -0.007 +- 0.008 trained (pred 0)", "confidence": "high", "why": "The attention branch output is width-independent at init and after training. A +-1/2 knob error would show as a +-1/2 slope."},
{"id": "blocks.*.attn.m_o.value.depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "attn branch rms slope -1.014 +- 0.010; all-block one-step loss change slope +0.054 +- 0.013 (tail -0.02) (pred -1 and 0)", "confidence": "high", "why": "Each attention branch is Theta(1/L) and the summed one-step effect of all blocks is depth-independent. The L^-1/2 control gave +0.556 +- 0.014 for the summed effect, i.e. blow-up."},
{"id": "blocks.*.mlp.m_fc1.value.width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "MLP pre-activation rms slope +0.002 +- 0.002 (pred 0)", "confidence": "high", "why": "MLP pre-activations are Theta(1) at every width at init and after training. Alternatives differ by +-1/2."},
{"id": "blocks.*.mlp.m_fc2.value.depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "MLP branch rms slope -1.003 +- 0.004 init, -1.010 +- 0.006 trained; all-block fc1 loss change +0.076 +- 0.010 (tail 0.00)", "confidence": "high", "why": "The MLP branch is Theta(1/L) and total function change per step is Theta(1). The L^-1/2 control gave +0.53 for the all-block effect."},
{"id": "m_head.value.width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "init logits slope -0.499 +- 0.004; one-step loss change from wte -0.012 +- 0.008, from fc2 -0.008 +- 0.006 (pred 0; alt -1/2 pred +1/2)", "confidence": "high", "why": "With n^-1 the aligned logit response to hidden updates is width-independent. The n^-1/2 control measured +0.486 +- 0.014 and +0.494 +- 0.011, with trained logits growing at +0.225."},
{"id": "m_wte.value.width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "embedding output rms slope +0.003 +- 0.003; final stream +0.002 +- 0.003", "confidence": "high", "why": "Unit-std embeddings already give Theta(1) stream coordinates at every width. Any nonzero exponent would break stability at init."},
{"id": "wte.weight.lr.width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "dout slope 0.000 (exact); one-step loss change -0.012 +- 0.008 init, -0.066 +- 0.009 trained (tail -0.025 +- 0.021)", "confidence": "high", "why": "One step moves stream coordinates by exactly lr and the loss by a width-independent amount. lr +-1/2 would shift both slopes by +-1/2."},
{"id": "wte.weight.eps.width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "grad rms slope -1.015 +- 0.007 init; sqrt(v_hat) -1.005 +- 0.005 after 8 steps", "confidence": "high", "why": "The quantity eps is added to scales as n^-1 at init and after training. Alternatives -1/2 or -3/2 are excluded by many standard errors."},
{"id": "wpe.weight.eps.depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "grad rms slope -0.038 +- 0.007 (tail -0.025 +- 0.016); sqrt(v_hat) -0.045 +- 0.006", "confidence": "high", "why": "The embedding gradient is depth-independent up to a small drift that flattens. The alternative of -1 (as for block parameters) is excluded."},
{"id": "blocks.*.ln_1.weight.lr.depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "dout slope 0.000; all-block loss change +0.063 +- 0.014 init (tail +0.019 +- 0.020), +0.258 +- 0.020 trained (tail +0.107 +- 0.034)", "confidence": "medium", "why": "At init the per-block effect is 1/L and the total is flat, as claimed. After training the total still grows mildly but is saturating, so this is pre-asymptotic rather than evidence for a negative exponent."},
{"id": "blocks.*.ln_1.weight.eps.width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "grad rms slope -1.020 +- 0.009 init; sqrt(v_hat) -0.975 +- 0.015", "confidence": "high", "why": "The gain gradient scales as n^-1, unlike the n^-3/2 of block matrices. Both -1/2 and -3/2 are excluded."},
{"id": "blocks.*.ln_2.weight.eps.depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "grad rms slope -0.929 +- 0.019 (tail -0.991 +- 0.043); sqrt(v_hat) -0.914 +- 0.012 (tail -0.971 +- 0.027)", "confidence": "high", "why": "Block gain gradients carry the 1/L of the branch knob. The slope converges to -1 from above and is far from 0 or -1/2."},
{"id": "blocks.*.ln_2.weight.wd.width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "decay/update slope 0.000 init, -0.003 +- 0.002 trained", "confidence": "high", "why": "The gain stays near 1 and both decay and update move the output by an amount proportional to lr. The ratio is width-independent by construction and by measurement."},
{"id": "blocks.*.attn.q.weight.lr.width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "dout slope -0.099 +- 0.006 (tail -0.044 +- 0.009); one-step loss change -0.034 +- 0.013 (tail -0.003)", "confidence": "high", "why": "One step changes query coordinates by a width-independent amount once finite-size corrections flatten. lr exponent 0 or -1 would give +1/2 or -1/2; the lr-0 control measured +0.381 +- 0.008."},
{"id": "blocks.*.attn.k.weight.eps.width", "claimed": "-3/2", "verdict": "HOLDS", "supported": "-3/2", "measured": "grad rms slope -1.526 +- 0.013 init; sqrt(v_hat) -1.500 +- 0.013", "confidence": "high", "why": "The key gradient scales as n^-3/2 at init and after training. -1 and -2 are excluded."},
{"id": "blocks.*.attn.q.weight.eps.depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "grad rms slope -0.960 +- 0.015 (tail -1.057 +- 0.042); sqrt(v_hat) -0.929 +- 0.013 (tail -1.003 +- 0.034)", "confidence": "high", "why": "The query gradient inherits 1/L from m_o. 0 and -1/2 are excluded."},
{"id": "blocks.*.attn.v.weight.wd.width", "claimed": "1/2", "verdict": "HOLDS", "supported": "1/2", "measured": "decay/update slope +0.087 +- 0.008 init (tail +0.028 +- 0.010), +0.103 +- 0.008 trained (tail +0.049)", "confidence": "high", "why": "With lr*wd constant the decay-to-update ratio is flat up to a finite-size drift. wd exponent 0 would give -1/2 and wd exponent 1 would give +1/2."},
{"id": "blocks.*.attn.o.weight.lr.width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "dout slope -0.031 +- 0.013 init, -0.119 +- 0.016 trained (tail -0.019 +- 0.026); loss change -0.015 +- 0.008", "confidence": "high", "why": "The branch-output change per step is width-independent. The lr-0 control gave +0.480 +- 0.019."},
{"id": "blocks.*.attn.o.weight.lr.depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "dout slope -1.043 +- 0.018 (pred -1); all-block loss change +0.054 +- 0.013 init (tail -0.019), -0.033 +- 0.012 trained (pred 0)", "confidence": "high", "why": "Each block moves the stream by Theta(1/L) and the sum is Theta(1). lr exponents of -1/2 or -1 would give -1/2 or -1 on the total."},
{"id": "blocks.*.attn.o.weight.wd.depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "decay/update slope +0.028 +- 0.011 init, +0.012 +- 0.012 trained", "confidence": "high", "why": "Decay and update effects on the branch both scale as 1/L, so their ratio is depth-independent. A +-1 exponent would show as a +-1 slope."},
{"id": "blocks.*.mlp.fc1.weight.lr.width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "dout slope -0.091 +- 0.007 (tail -0.040 +- 0.008); loss change -0.011 +- 0.006 init, -0.037 +- 0.007 trained", "confidence": "high", "why": "Pre-activation change per step is width-independent with a decaying finite-size correction. The lr-0 control measured +0.392 +- 0.009 (tail +0.44) and loss change +0.478 +- 0.009."},
{"id": "blocks.*.mlp.fc1.weight.lr.depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "dout slope -0.023 +- 0.005; one-block loss change -0.916 +- 0.009 (tail -0.99); all-block +0.076 +- 0.010 (tail 0.00), trained -0.006 +- 0.010", "confidence": "high", "why": "Every block keeps a Theta(1) change of its own pre-activations, contributes Theta(1/L) to the function, and the total is Theta(1). A negative lr exponent would make blocks lazy and the total shrink."},
{"id": "blocks.*.mlp.fc1.weight.eps.width", "claimed": "-3/2", "verdict": "HOLDS", "supported": "-3/2", "measured": "grad rms slope -1.512 +- 0.005 init; sqrt(v_hat) -1.500 +- 0.005", "confidence": "high", "why": "The fc1 gradient scales as n^-3/2 at init and after training. -1 and -2 are excluded."},
{"id": "blocks.*.mlp.fc2.weight.eps.depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "grad rms slope -0.924 +- 0.011 (tail -1.001 +- 0.023); sqrt(v_hat) -0.944 +- 0.008 (tail -0.996 +- 0.022)", "confidence": "high", "why": "The fc2 gradient carries its own L^-1 knob. 0 and -2 are excluded."},
{"id": "blocks.*.mlp.fc2.weight.wd.width", "claimed": "1/2", "verdict": "HOLDS", "supported": "1/2", "measured": "decay/update slope +0.033 +- 0.008 init, +0.045 +- 0.005 trained (tail +0.014 +- 0.009)", "confidence": "high", "why": "The decay-to-update ratio is flat with the claimed n^+1/2. wd exponent 0 would give -1/2."},
{"id": "blocks.*.mlp.fc2.weight.lr.depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "dout slope -1.024 +- 0.008 (pred -1); all-block loss change +0.078 +- 0.012 init (tail 0.00), -0.025 +- 0.011 trained", "confidence": "high", "why": "Per-block update is Theta(1/L) and the total is Theta(1). The alternatives -1/2 and -1 are excluded."},
{"id": "ln_f.weight.lr.width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "dout slope 0.000; loss change -0.083 +- 0.017 init (tail +0.002 +- 0.009), +0.034 +- 0.004 trained; rms logit change -0.449 +- 0.005 init, -0.178 +- 0.009 trained", "confidence": "medium", "why": "The aligned effect (loss change) is width-independent. The rms logit change is still dominated by an n^-1/2 unaligned part at init, so that metric alone is pre-asymptotic."},
{"id": "ln_f.weight.eps.width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "grad rms slope -1.081 +- 0.016 (tail -0.993 +- 0.011); sqrt(v_hat) -0.913 +- 0.009 (tail -0.972 +- 0.004)", "confidence": "high", "why": "The final-gain gradient scales as n^-1 with a small pre-asymptotic drift on either side. -1/2 and -3/2 are excluded."},
{"id": "head.weight.lr.width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "one-step logit change slope -0.023 +- 0.006 init, -0.038 +- 0.014 trained; loss change -0.007 +- 0.004", "confidence": "high", "why": "A head step moves logits by a width-independent amount. lr +-1/2 would give +-1/2."},
{"id": "head.weight.eps.width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "grad rms slope -1.002 +- 0.003 init; sqrt(v_hat) -0.993 +- 0.003", "confidence": "high", "why": "The head gradient is m_head times Theta(1), i.e. n^-1. -1/2 is excluded."},
{"id": "head.weight.eps.depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "grad rms slope +0.001 +- 0.003; sqrt(v_hat) -0.002 +- 0.004", "confidence": "high", "why": "The head gradient is depth-independent. -1 is excluded."},
{"id": "head.weight.wd.width", "claimed": "0", "verdict": "CONVENTION", "supported": "0 (trained/aligned reading); +1/2 (init reading)", "measured": "decay/update slope -0.476 +- 0.007 at init; -0.123 +- 0.013 after 8 steps (tail -0.072 +- 0.033)", "confidence": "medium", "why": "At init the head output is n^-1/2 while its update is Theta(1), so balancing at init needs wd n^+1/2. Once the trained Theta(1) part of the logits dominates the ratio flattens, which is the reading the case specifies, though it is not fully reached at these sizes."}
]}
```

The harness is `/tmp/claude-0/-home-user/81f94051-0f99-5e0c-8abc-e951091f3dd5/scratchpad/x/exp.py`; full per-metric outputs are `width.txt` and `depth.txt` in the same folder.