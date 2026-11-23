All three groups are now measured. Group 1 is an exact symmetry (EQUIVALENT), group 2 is an init-versus-trained reading of the eps rule (CONVENTION), and in group 3 B's depth exponents are rejected at init and after training, while A's 0 is confirmed only loosely for the decoder and not at all for the encoder.

Setup for all measurements: the given source on CPU, base width 32 / depth 1, fixed batch with random targets, AdamW with one group per tensor. Hyperparameters were scaled by my own derived table, which matches A's rows; B's rows were used where B's gauge was tested. Slopes are pooled log-log OLS over seeds, ± standard error. Scripts are in `/home/user/ref` (`exp1.py`, `exp2.py`, `exp3.py`).

The first group 2/3 run hit the time limit and was stopped, so those two groups were rerun smaller: width ≤ 512 with 6 seeds, depth ≤ 16 with 8 seeds, 20 training steps.

## Group 1: tied embedding/head, decoder final gain, o / ff.wo (width)

**Derivation.** Every reader of the residual stream is an RMS norm, so the stream's scale s is a gauge. The tied logit is n^-1/2 · Σ_i W_vi g_i x̂_i; once W aligns with x̂ (it does at init, because the head is the input embedding) it is n^1/2 · w · g, where w is the embedding's coordinate scale and g the gain's. Stability therefore forces w·g = n^-1/2. The rest follows from s = w:

| quantity | general | A (s = n^-1/2, g = 1) | B (s = 1, g = n^-1/2) |
|---|---|---|---|
| shared init / lr | s / s | -1/2 / -1/2 | 0 / 0 |
| shared eps (grad ~ n^-1/2·g) | | -1/2 | -1 |
| shared wd (~ 1/w) | | 1/2 | 0 |
| final gain init / lr (~ n^-1/2/w) | | 0 / 0 | -1/2 / -1/2 |
| final gain eps (grad ~ n^-1/2·w) | | -1 | -1/2 |
| final gain wd (~ 1/g) | | 0 | 1/2 |
| o, wo init / lr | s·n^-1/2 / s·n^-1 | -1 / -3/2 | -1/2 / -1 |
| o, wo eps (grad ~ n^-1/2·g) | | -1/2 | -1 |
| o, wo wd (~ n/s) | | 3/2 | 1 |

Both columns satisfy the regime, and they are related by W → cW, o/wo → c·o/wo, g_final → g/c with c = (n/32)^-1/2. Under AdamW this is exact if lr scales with the parameter, eps with the gradient (inverse), and lr·wd is unchanged. Every one of A's and B's linked cells obeys this.

**Predictions before measuring.** Source as written: own-token logit slope +1/2. A and B trajectories identical. Gradient slopes: A gauge shared -1/2, final gain -1, o/wo -1/2; B gauge -1, -1/2, -1.

**Measured** (widths 32–1024, depth 2, 8 seeds):

- Source init: own-token |logit| slope **0.500 ± 0.011** (2.7 at n=32, 14.6 at n=1024); other logits 0.006 ± 0.010. The blow-up is real, so a fix is required.
- A versus B, each with its own lr/eps/wd (eps and wd active, float64, 10 steps, logits move by about 5): max relative logit difference **4e-16** with NORM_EPS = 0, and 2e-7 to 1e-6 with the source's NORM_EPS = 1e-6. A control using B's gauge with A's eps and wd differs by 2.6e-3 (n=64) and 2.6e-2 (n=256).
- Gradient-RMS slopes:

| tensor | A gauge, init | A gauge, 10 steps | B gauge, init | B gauge, 10 steps |
|---|---|---|---|---|
| shared | -0.491 ± 0.006 | -0.576 ± 0.023 | -0.991 ± 0.006 | -1.076 ± 0.023 |
| decoder final gain | -0.958 ± 0.017 | -1.026 ± 0.016 | -0.458 ± 0.017 | -0.526 ± 0.016 |
| enc attn.o | -0.485 ± 0.020 | -0.529 ± 0.029 | -0.985 ± 0.020 | -1.029 ± 0.029 |
| enc ff.wo | -0.506 ± 0.016 | -0.536 ± 0.025 | -1.006 ± 0.016 | -1.036 ± 0.025 |
| dec self_attn.o | -0.503 ± 0.011 | -0.514 ± 0.024 | -1.003 ± 0.011 | -1.014 ± 0.024 |
| dec cross_attn.o | -0.494 ± 0.014 | -0.522 ± 0.026 | -0.994 ± 0.014 | -1.022 ± 0.026 |
| dec ff.wo | -0.487 ± 0.009 | -0.506 ± 0.025 | -0.987 ± 0.009 | -1.006 ± 0.025 |

**Verdict: EQUIVALENT for the whole group.** Two qualifications:

- B's member rescales a constant-initialised gain from 1 to (n/32)^-1/2, which the question says keeps its init. Under that rule A's member is the admissible one, and A's "no alternative" statement is true only under that rule.
- A's member lets raw stream coordinates shrink as n^-1/2 (post-norm activations stay Θ(1)), and the symmetry is broken at relative order NORM_EPS·n.

## Group 2: cross_attn_norm gain and cross q eps (width)

**Derivation.** Aligned scores need q_coord · k_coord = 1/n: A takes n^-1/2 each (a = 1/2), B takes q ~ 1, k ~ n^-1 (a = 0). This is an exact q ↔ k symmetry, and each side's init and lr cells are consistent with it.

The score gradient ∂L/∂score = ⟨∂L/∂x, o·Δv⟩ is a sum of n terms: random at init (n^-1/2 · L^-1), coherent after o trains (n^0 · L^-1). So:

| tensor | init | trained |
|---|---|---|
| cross_attn_norm gain (gauge-invariant) | -3/2 | -1 |
| q, a = 1/2 | -1 | -1/2 |
| q, a = 0 | -3/2 | -1 |
| k, a = 0 | -1/2 | 0 |

A gives the trained values for its member; B gives the init values for its member. That also reproduces B's undisputed k eps of -1/2.

**Predictions before measuring.** Gain: B predicts -3/2, A predicts -1; if I am right, init is -3/2 drifting toward -1. q moves the same way, offset by exactly 1/2 between gauges.

**Measured** (widths 32–512, depth 2, 6 seeds):

| tensor | t=0 | t=3 | t=10 | t=20 |
|---|---|---|---|---|
| gain (either gauge) | -1.42 ± 0.04 | -1.31 ± 0.04 | -1.22 ± 0.13 | -1.15 ± 0.16 |
| q, a = 1/2 | -0.89 ± 0.04 | -0.85 ± 0.05 | -0.75 ± 0.12 | -0.64 ± 0.15 |
| q, a = 0 | -1.39 ± 0.04 | -1.35 ± 0.05 | -1.25 ± 0.12 | -1.14 ± 0.15 |
| k, a = 0 | -0.37 ± 0.04 | -0.30 ± 0.04 | -0.29 ± 0.11 | -0.16 ± 0.14 |

Init slopes sit about 0.1 above the init predictions, which is pre-asymptotic. They then drift monotonically toward the trained values without fully arriving in 20 steps, and the late points are noisy because the loss collapses on the fixed batch. The gauge offset is exactly 0.50.

**Verdict: CONVENTION for both cells.** The readings are "eps tracks the init-time gradient" (B) and "eps tracks the trained, aligned gradient" (A). No single exponent keeps the ratio fixed at both times. The regime text ("after training correlates things", worst-case alignment) supports A's reading better. The remaining 1/2 on the q cell is the exact q/k exchange.

## Group 3: position-bias eps (depth)

**Derivation.** The table's gradient is the sum over the stack's L blocks of per-block score gradients.

- Decoder: each block is ~L^-1. With independent o_l at init the sum is L^-1/2; fully coherent after training it is L^0. B's -1 is the per-block value with no accumulation over the shared table.
- Encoder: ∂L/∂memory is itself a sum over L decoder cross-attentions (L^-1/2 at init, L^0 aligned), times L^-1 per encoder block, summed over L encoder blocks. That gives **L^-1 at init** and L^0 fully aligned. B's -3/2 is again the per-block value. A's side statement of L^-1/2 at init is right for the decoder but not for the encoder.

**Predictions before measuring.** Encoder: B -3/2, A 0 (trained), mine -1 at init. Decoder: B -1, A 0, mine -1/2 at init.

**Measured** (width 64, L = 1–16, 8 seeds):

| table | fit | t=0 | t=1 | t=3 | t=10 | t=20 |
|---|---|---|---|---|---|---|
| encoder | all L | -0.74 ± 0.06 | -0.70 ± 0.04 | -0.69 ± 0.05 | -0.83 ± 0.07 | -0.70 ± 0.16 |
| encoder | L ≥ 4 | -0.99 ± 0.10 | -0.71 ± 0.09 | -0.63 ± 0.11 | -0.82 ± 0.12 | -0.73 ± 0.37 |
| decoder | all L | -0.36 ± 0.07 | -0.21 ± 0.06 | -0.11 ± 0.08 | -0.29 ± 0.18 | -0.06 ± 0.32 |
| decoder | L ≥ 4 | -0.34 ± 0.14 | -0.46 ± 0.13 | -0.12 ± 0.16 | -0.18 ± 0.43 | -0.14 ± 0.79 |

- **Decoder:** B's -1 is rejected at every time. After training the slope is consistent with A's 0, but the noise cannot exclude -1/2.
- **Encoder:** B's -3/2 is rejected (init is -0.99 ± 0.10 for L ≥ 4, and never below about -1). A's 0 is not reached either: the slope stays near -0.7 after 20 steps, so cross-block coherence is only partial at these sizes.

**Verdict: A for both, as the regime's worst-case-aligned value.** Decoder is medium confidence. Encoder is low confidence: the measurement refutes B but supports A's 0 only as an upper bound.

```json
{"cells": [
{"id": "shared.weight:init_std:width", "verdict": "EQUIVALENT", "correct": "-1/2 with final gain kept at 1 (A's member); 0 only if the gain's constant init is rescaled by n^-1/2 (B's member)", "confidence": "high", "measured": "source-init own-token logit slope 0.500 +- 0.011; A vs B logits agree to 4e-16 over 10 AdamW steps", "why": "Stability only fixes w*g = n^-1/2, and stream scale cancels through every RMS norm, so the two members are the same function. A's is the one that respects the keep-constant-init rule."},
{"id": "shared.weight:lr:width", "verdict": "EQUIVALENT", "correct": "-1/2 (A's member) / 0 (B's member)", "confidence": "high", "measured": "A vs B trajectories identical to 4e-16 (control with crossed eps/wd differs 2.6e-2)", "why": "Adam lr scales with the parameter's coordinate scale, so lr follows the init exponent in each gauge. Each side's lr is consistent with its own init."},
{"id": "shared.weight:eps:width", "verdict": "EQUIVALENT", "correct": "-1/2 (A's member) / -1 (B's member)", "confidence": "high", "measured": "grad slope A gauge -0.491 +- 0.006 init, -0.576 +- 0.023 trained; B gauge -0.991 +- 0.006, -1.076 +- 0.023", "why": "The gradient is n^-1/2 times the final gain's scale, so it is n^-1/2 in A's gauge and n^-1 in B's. Each eps matches the measured gradient in its own gauge."},
{"id": "shared.weight:wd:width", "verdict": "EQUIVALENT", "correct": "1/2 (A's member) / 0 (B's member)", "confidence": "high", "measured": "A vs B trajectories with wd active identical to 4e-16", "why": "Decay matches the update when wd ~ 1/coordinate scale, i.e. lr*wd is gauge-invariant. Both sides have lr*wd ~ n^0."},
{"id": "decoder.final_norm.weight:init_std:width", "verdict": "EQUIVALENT", "correct": "0, constant 1 kept (A's member); -1/2 is the same function but changes a constant init", "confidence": "high", "measured": "A vs B logits agree to 4e-16 at init and through training", "why": "Scaling the gain by n^-1/2 is exactly compensated by scaling the embedding and o/wo up by n^1/2. The question says a constant init is kept, which selects A's member."},
{"id": "decoder.final_norm.weight:lr:width", "verdict": "EQUIVALENT", "correct": "0 (A's member) / -1/2 (B's member)", "confidence": "high", "measured": "A vs B trajectories identical to 4e-16", "why": "One step moves logits by n^1/2 * w * lr, so lr ~ n^-1/2 / w. That is n^0 for w = n^-1/2 and n^-1/2 for w = 1."},
{"id": "decoder.final_norm.weight:eps:width", "verdict": "EQUIVALENT", "correct": "-1 (A's member) / -1/2 (B's member)", "confidence": "high", "measured": "grad slope A gauge -0.958 +- 0.017 init, -1.026 +- 0.016 trained; B gauge -0.458 +- 0.017, -0.526 +- 0.016", "why": "The gain's gradient is n^-1/2 times the embedding's coordinate scale. Each side's eps matches the measured gradient slope in its gauge."},
{"id": "decoder.final_norm.weight:wd:width", "verdict": "EQUIVALENT", "correct": "0 (A's member) / 1/2 (B's member)", "confidence": "high", "measured": "A vs B trajectories with wd active identical to 4e-16", "why": "wd ~ 1/gain scale keeps decay equal to the aligned update. lr*wd is n^0 on both sides."},
{"id": "encoder.blocks.*.attn.o.weight:init_std:width", "verdict": "EQUIVALENT", "correct": "-1 (A's member, stream n^-1/2) / -1/2 (B's member, stream n^0)", "confidence": "high", "measured": "A vs B logits agree to 4e-16", "why": "A residual writer's std is stream scale times n^-1/2. The stream scale is a gauge that cancels through the RMS norms."},
{"id": "encoder.blocks.*.attn.o.weight:lr:width", "verdict": "EQUIVALENT", "correct": "-3/2 (A's member) / -1 (B's member)", "confidence": "high", "measured": "A vs B trajectories identical to 4e-16", "why": "lr is stream scale times n^-1 so an aligned step changes the stream by a fixed fraction. Both sides keep lr/init ~ n^-1/2."},
{"id": "encoder.blocks.*.attn.o.weight:eps:width", "verdict": "EQUIVALENT", "correct": "-1/2 (A's member) / -1 (B's member)", "confidence": "high", "measured": "grad slope A gauge -0.485 +- 0.020 init, -0.529 +- 0.029 trained; B gauge -0.985 +- 0.020, -1.029 +- 0.029", "why": "The stream gradient is n^-1/2 times the final gain's scale. Each eps matches the measured slope in its gauge."},
{"id": "encoder.blocks.*.attn.o.weight:wd:width", "verdict": "EQUIVALENT", "correct": "3/2 (A's member) / 1 (B's member)", "confidence": "high", "measured": "A vs B trajectories with wd active identical to 4e-16", "why": "wd ~ n / stream scale. lr*wd is invariant on both sides."},
{"id": "encoder.blocks.*.ff.wo.weight:init_std:width", "verdict": "EQUIVALENT", "correct": "-1 (A's member) / -1/2 (B's member)", "confidence": "high", "measured": "A vs B logits agree to 4e-16", "why": "Same residual-writer argument as attn.o. The two differ only by the stream-scale gauge."},
{"id": "encoder.blocks.*.ff.wo.weight:lr:width", "verdict": "EQUIVALENT", "correct": "-3/2 (A's member) / -1 (B's member)", "confidence": "high", "measured": "A vs B trajectories identical to 4e-16", "why": "lr follows the parameter scale under the gauge. Both sides keep lr/init ~ n^-1/2."},
{"id": "encoder.blocks.*.ff.wo.weight:eps:width", "verdict": "EQUIVALENT", "correct": "-1/2 (A's member) / -1 (B's member)", "confidence": "high", "measured": "grad slope A gauge -0.506 +- 0.016 init, -0.536 +- 0.025 trained; B gauge -1.006 +- 0.016, -1.036 +- 0.025", "why": "The gradient scales inversely with the stream gauge. Each eps matches the measured slope in its gauge."},
{"id": "encoder.blocks.*.ff.wo.weight:wd:width", "verdict": "EQUIVALENT", "correct": "3/2 (A's member) / 1 (B's member)", "confidence": "high", "measured": "A vs B trajectories with wd active identical to 4e-16", "why": "lr*wd is gauge-invariant. Both sides satisfy it."},
{"id": "decoder.blocks.*.self_attn.o.weight:init_std:width", "verdict": "EQUIVALENT", "correct": "-1 (A's member) / -1/2 (B's member)", "confidence": "high", "measured": "A vs B logits agree to 4e-16", "why": "Residual writer: std is stream scale times n^-1/2. Stream scale is a gauge."},
{"id": "decoder.blocks.*.self_attn.o.weight:lr:width", "verdict": "EQUIVALENT", "correct": "-3/2 (A's member) / -1 (B's member)", "confidence": "high", "measured": "A vs B trajectories identical to 4e-16", "why": "lr follows the parameter scale under the gauge. Both sides are consistent with their inits."},
{"id": "decoder.blocks.*.self_attn.o.weight:eps:width", "verdict": "EQUIVALENT", "correct": "-1/2 (A's member) / -1 (B's member)", "confidence": "high", "measured": "grad slope A gauge -0.503 +- 0.011 init, -0.514 +- 0.024 trained; B gauge -1.003 +- 0.011, -1.014 +- 0.024", "why": "The gradient is n^-1/2 times the final gain's scale. Each eps matches the measured slope in its gauge."},
{"id": "decoder.blocks.*.self_attn.o.weight:wd:width", "verdict": "EQUIVALENT", "correct": "3/2 (A's member) / 1 (B's member)", "confidence": "high", "measured": "A vs B trajectories with wd active identical to 4e-16", "why": "lr*wd is gauge-invariant. Both sides satisfy it."},
{"id": "decoder.blocks.*.cross_attn.o.weight:init_std:width", "verdict": "EQUIVALENT", "correct": "-1 (A's member) / -1/2 (B's member)", "confidence": "high", "measured": "A vs B logits agree to 4e-16", "why": "Residual writer: std is stream scale times n^-1/2. Stream scale is a gauge."},
{"id": "decoder.blocks.*.cross_attn.o.weight:lr:width", "verdict": "EQUIVALENT", "correct": "-3/2 (A's member) / -1 (B's member)", "confidence": "high", "measured": "A vs B trajectories identical to 4e-16", "why": "lr follows the parameter scale under the gauge. Both sides are consistent with their inits."},
{"id": "decoder.blocks.*.cross_attn.o.weight:eps:width", "verdict": "EQUIVALENT", "correct": "-1/2 (A's member) / -1 (B's member)", "confidence": "high", "measured": "grad slope A gauge -0.494 +- 0.014 init, -0.522 +- 0.026 trained; B gauge -0.994 +- 0.014, -1.022 +- 0.026", "why": "The gradient is n^-1/2 times the final gain's scale. Each eps matches the measured slope in its gauge."},
{"id": "decoder.blocks.*.cross_attn.o.weight:wd:width", "verdict": "EQUIVALENT", "correct": "3/2 (A's member) / 1 (B's member)", "confidence": "high", "measured": "A vs B trajectories with wd active identical to 4e-16", "why": "lr*wd is gauge-invariant. Both sides satisfy it."},
{"id": "decoder.blocks.*.ff.wo.weight:init_std:width", "verdict": "EQUIVALENT", "correct": "-1 (A's member) / -1/2 (B's member)", "confidence": "high", "measured": "A vs B logits agree to 4e-16", "why": "Residual writer: std is stream scale times n^-1/2. Stream scale is a gauge."},
{"id": "decoder.blocks.*.ff.wo.weight:lr:width", "verdict": "EQUIVALENT", "correct": "-3/2 (A's member) / -1 (B's member)", "confidence": "high", "measured": "A vs B trajectories identical to 4e-16", "why": "lr follows the parameter scale under the gauge. Both sides are consistent with their inits."},
{"id": "decoder.blocks.*.ff.wo.weight:eps:width", "verdict": "EQUIVALENT", "correct": "-1/2 (A's member) / -1 (B's member)", "confidence": "high", "measured": "grad slope A gauge -0.487 +- 0.009 init, -0.506 +- 0.025 trained; B gauge -0.987 +- 0.009, -1.006 +- 0.025", "why": "The gradient is n^-1/2 times the final gain's scale. Each eps matches the measured slope in its gauge."},
{"id": "decoder.blocks.*.ff.wo.weight:wd:width", "verdict": "EQUIVALENT", "correct": "3/2 (A's member) / 1 (B's member)", "confidence": "high", "measured": "A vs B trajectories with wd active identical to 4e-16", "why": "lr*wd is gauge-invariant. Both sides satisfy it."},
{"id": "decoder.blocks.*.cross_attn_norm.weight:eps:width", "verdict": "CONVENTION", "correct": "-3/2 at init (B's reading), -1 after training aligns the score gradient (A's reading); the regime text favours -1", "confidence": "medium", "measured": "-1.42 +- 0.04 at init, drifting to -1.31 +- 0.04 (t=3), -1.22 +- 0.13 (t=10), -1.15 +- 0.16 (t=20)", "why": "The gain's gradient is (score gradient)/n, and the score gradient is n^-1/2 at init but n^0 once o*v aligns with the stream gradient. B scales eps to the init gradient and A to the trained one; the measured slope starts at B's value and moves toward A's without fully reaching it."},
{"id": "decoder.blocks.*.cross_attn.q.weight:eps:width", "verdict": "CONVENTION", "correct": "trained reading: a-1, i.e. -1/2 for A's member (a=1/2) and -1 for B's (a=0); init reading: a-3/2, i.e. -1 and -3/2", "confidence": "medium", "measured": "a=1/2: -0.89 +- 0.04 init -> -0.64 +- 0.15 at t=20; a=0: -1.39 +- 0.04 init -> -1.14 +- 0.15 at t=20", "why": "Half of the gap is the exact q/k exchange symmetry (q coords n^-a, k coords n^-(1-a)), with which each side's init and lr cells are consistent. The other half is init-time versus trained gradient scale, where the regime's aligned-regime wording favours A's reading."},
{"id": "encoder.relative_attention_bias.weight:eps:depth", "verdict": "A", "correct": "0 under worst-case cross-block alignment; -1 at init; -3/2 at no time", "confidence": "low", "measured": "init -0.99 +- 0.10 (L>=4), -0.74 +- 0.06 (all L); after training -0.63 to -0.83 (+- 0.05 to 0.37)", "why": "B's -3/2 is the per-block score gradient and omits the sum over the L blocks sharing the table; it is rejected at init and after training. A's 0 is the fully aligned limit the regime asks for, but the measured slope stays near -0.7, so it is supported only as an upper bound."},
{"id": "decoder.relative_attention_bias.weight:eps:depth", "verdict": "A", "correct": "0 under worst-case cross-block alignment; -1/2 at init; -1 at no time", "confidence": "medium", "measured": "init -0.36 +- 0.07; after training -0.11 +- 0.08 (t=3), -0.29 +- 0.18 (t=10), -0.06 +- 0.32 (t=20)", "why": "The table sums L per-block gradients of size 1/L, giving L^-1/2 when incoherent and L^0 when aligned; B's -1 is the per-block value and is rejected at every time. Trained slopes are consistent with A's 0 but too noisy to exclude -1/2."}
]}
```
