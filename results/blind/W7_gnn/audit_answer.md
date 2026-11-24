# Hyperparameter-scaling exponents for the residual message-passing graph network: falsification results

I measured 22 cells and falsified 4 of them. All four are on the input side of the network: the node encoder, and the edge block plus edge encoder. Every depth cell, weight-decay cell, readout cell and other hidden-layer cell I tested held up.

**Setup.** I built the source model on CPU and applied the claimed scalings to the whole model. Base sizes are width 32 and depth 1. Base lr is 1e-2 for every tensor, and AdamW eps is set to about 0, so the first step is effectively lr·sign(g).
- **Sweeps:**
  - width n ∈ {32…512} at L = 2, extended to n = 2048 for the gradient cells;
  - depth L ∈ {1…16} at n = 64, extended to L = 128 at n = 32.
- **Repeats and fits:** 4 seeds (12–16 for the depth checks). Slopes are ordinary least-squares log-log fits with their standard error.
- **Quantities measured:**
  - activation and logit scales at init;
  - |g| at init (`eps_init`), and sqrt(v̂) and |g| after 40 training steps (`eps_trained`);
  - one step on one tensor alone, at init and after 40 steps: the change in that tensor's own module output, in its block's residual increment, and in the logits;
  - the ratio of decay effect to update effect on that module's output.
- **Alternative runs:**
  - "alt": node_encoder lr width exponent 0 and edge-block init −1/2;
  - "roinit": readout.2 init −1/2.

**Caveats on the method:**
- At small sizes, depth slopes drifted about −0.18 for every parameter. That drift came from the fixed per-seed residual dL/dy. After normalising by |dL/dy|, the stream gradient is flat from L = 2 to 128 (0.023→0.033 over L = 2…128, rising rather than falling), so the depth verdicts use the normalised numbers.
- Running 300 steps fits the 4-graph batch to zero loss, so |g| there is unusable. The trained-regime gradient numbers come from the 40-step runs.

## Per-cell results

| cell (claimed) | prediction: claim / alternative | measured | verdict |
|---|---|---|---|
| node_encoder.weight lr width (−1/2) | Δh and Δlogit after one step: −1/2 / 0 if lr ∝ n⁰ | Δh −0.49±0.01, Δlogit −0.45±0.08 (init); trained −0.49±0.01 / −0.48±0.11. With lr width 0: Δh +0.01±0.01, Δlogit +0.04±0.08, trained logits stay O(1) | **FALSIFIED → 0** |
| node_encoder.bias eps_init width (−1/2) | \|g\| slope −1/2 / −1 | −0.85±0.09 (n 32–512); −1.04±0.08 (n 128–2048); ratio to receiver.weight's \|g\| −0.04±0.03 (claim predicts +0.5) | **FALSIFIED → −1** |
| node_encoder.bias eps_trained width (−1) | −1 / −1/2 | sqrt(v̂) −1.07±0.08; −0.95±0.04 (wide) | HOLDS |
| message_in.edge.weight init width (−1) | edge-term/receiver-term ratio at init: −1/2 / 0 | −0.51±0.02 (−0.50±0.01 to n = 2048); edge_encoder one-step Δlogit at init −0.48±0.04. With init −1/2: ratio −0.01±0.02, Δlogit +0.05±0.04, stable after training | **FALSIFIED → −1/2** (medium) |
| edge_encoder.weight eps_init width (−1) | −1 / −3/2 (my derivation, given the claimed edge-block init) | −1.46±0.10; −1.51±0.10 (n to 2048); −0.94±0.10 with edge-block init −1/2 | **FALSIFIED → −3/2** under the claimed set |
| edge_encoder.weight eps_trained width (−1) | −1 / −3/2 | sqrt(v̂) −1.56±0.11; \|g\|@40 −1.32±0.21 and −1.17±0.23 (wide); −1.09±0.10 with edge-block init −1/2 | INCONCLUSIVE |
| edge_encoder.weight eps_init depth (−1/2) | −1/2 (random sum over layers) / 0 / −1 | −0.51±0.04 (L 8–128, normalised); −0.44±0.02 (all L) | HOLDS |
| edge_encoder.weight lr width (0) | Δe: 0 / −1/2 | +0.00±0.01 at init and trained | HOLDS |
| update.2.weight init depth (−1) | block increment: −1 / −1/2 | −1.03±0.03 | HOLDS |
| update.2.weight lr depth (−1) | one-step block change: −1 / 0 | −1.03±0.05 at init, −1.10±0.08 trained | HOLDS |
| update.2.bias lr depth (−1) | −1 / 0 | −1.00±0.00 | HOLDS |
| update.2.weight eps_init depth (0) | 0 / −1 | normalised \|g\| flat (0.16→0.24 over L 2–128) | HOLDS |
| message_in.receiver.weight lr width (−1) | Δout and Δlogit: 0 / +1/2 if lr width −1/2 | Δout −0.03±0.01, Δlogit +0.09±0.06; trained −0.02±0.02 / +0.05±0.13 | HOLDS |
| message_in.receiver.weight lr depth (0) | Δout 0 and Δblock −1 / Δout −1 (lazy) | Δout +0.01±0.01, Δblock −0.99±0.04; trained −0.01 / −0.98±0.07 | HOLDS |
| message_in.sender.weight eps_init depth (−1) | −1 / −1/2 | −0.99±0.08; update.0 \|g\|·L flat from L 2 to 128 | HOLDS |
| layers.*.norm.weight eps_trained depth (−1) | −1 / −1/2 | −1.00±0.07 | HOLDS |
| layers.*.norm.weight lr width (0) | Δlogit 0 / −1/2 | +0.10±0.06 at init, +0.02±0.11 trained | HOLDS |
| update.0.weight wd width (+1) | decay/update ratio: 0 / −1 if wd width 0 | −0.01±0.02 | HOLDS |
| update.2.weight wd depth (+1) | 0 / −1 | +0.01±0.02 | HOLDS |
| update.2.bias wd depth (+1) | 0 / −1 | +0.01±0.03 | HOLDS |
| readout.2.weight init width (−1) | hidden-step Δlogit: 0 / +1/2 if init −1/2 | 0 under the claim; with init −1/2, +0.53 to +0.63 (blows up) | HOLDS |
| readout.2.weight eps_init width (0) | 0 / −1 | +0.05±0.09 (sqrt(v̂) −0.04±0.06) | HOLDS |

### Reasoning for the falsified cells

- **node_encoder.weight lr width.** The node encoder has a fixed fan-in of 4, exactly like the edge encoder, which the claim itself gives lr width 0. An Adam step moves h by Θ(lr). With lr ∝ n^(−1/2), the node encoder's effect vanishes, and nothing becomes unstable at exponent 0.
- **node_encoder.bias eps_init width.** Its gradient is the summed dL/dh. The output layer's 1/n init makes dL/dh scale as 1/n already at init. No "init vs trained" difference exists for this tensor.
- **edge block and edge encoder.** e = edge_encoder(edges) is an ordinary vector with Θ(1) coordinates. A standard 1/√n random matrix maps it to Θ(1), and Adam updates through that matrix stay stable, just as for the receiver and sender blocks. Shrinking the init to 1/n has two effects:
  - The edge term in the message drops as n^(−1/2), and the edge encoder loses its influence on the logits at init. That breaks criterion 2 for edge_encoder at init.
  - The edge encoder's gradient scales as n^(−3/2). The claimed eps_init of −1 is therefore inconsistent with the claimed edge-block init. The set becomes consistent again once the edge-block init is −1/2.

Scripts and raw JSON results are in `/tmp/claude-0/-home-user/47f8b257-d20b-5ec4-b37b-2b4b3c932a50/scratchpad/` (`exp.py`, `exp2.py`, `an.py`, `res_*.json`).

```json
{"cells": [
{"id": "node_encoder.weight:lr:width", "claimed": "-1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "one-step dh -0.49+-0.01, dlogit -0.45+-0.08 under claim; +0.01+-0.01 / +0.04+-0.08 with exponent 0", "confidence": "high", "why": "Fan-in is fixed at 4, so an Adam step moves h by Theta(lr) and the claimed n^-1/2 makes the encoder's influence on h and logits vanish. Exponent 0 keeps the one-step effect constant and training stays stable, matching the claim's own edge_encoder lr of 0."},
{"id": "node_encoder.bias:eps_init:width", "claimed": "-1/2", "verdict": "FALSIFIED", "supported": "-1", "measured": "|g| at init -0.85+-0.09 (n 32-512), -1.04+-0.08 (n 128-2048); ratio to receiver.weight |g| -0.04+-0.03", "confidence": "high", "why": "The bias gradient is the summed dL/dh, which is already 1/n at init because of the 1/n readout init. It scales exactly like the other hidden gradients whose eps is claimed -1, with no init/trained difference."},
{"id": "node_encoder.bias:eps_trained:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "sqrt(vhat) -1.07+-0.08; -0.95+-0.04 to n=2048", "confidence": "high", "why": "After 40 steps the second-moment scale follows 1/n. This separates cleanly from -1/2."},
{"id": "layers.*.message_in.edge.weight:init_std:width", "claimed": "-1", "verdict": "FALSIFIED", "supported": "-1/2", "measured": "edge/receiver term ratio at init -0.51+-0.02 under claim vs -0.01+-0.02 at -1/2; edge_encoder one-step dlogit at init -0.48+-0.04 vs +0.05+-0.04", "confidence": "medium", "why": "e is an ordinary hidden vector with Theta(1) coordinates, so the standard 1/sqrt(n) init is stable, and at -1/2 training stays stable with edge/receiver flat. Init -1 makes the edge path and the edge encoder's influence on the output vanish at init, which violates maximal update for edge_encoder (only the stability criterion alone would allow the smaller init)."},
{"id": "edge_encoder.weight:eps_init:width", "claimed": "-1", "verdict": "FALSIFIED", "supported": "-3/2 (under the claimed edge-block init; -1 if that init is -1/2)", "measured": "-1.46+-0.10 (n 32-512), -1.51+-0.10 (n 128-2048); -0.94+-0.10 with edge-block init -1/2", "confidence": "high", "why": "Under the claimed 1/n edge-block init, the gradient reaching e is W_e^T delta, about n^-1/2 times 1/n. The claimed -1 holds only with the 1/sqrt(n) edge-block init, so the claimed set is internally inconsistent."},
{"id": "edge_encoder.weight:eps_trained:width", "claimed": "-1", "verdict": "INCONCLUSIVE", "supported": "-1 (theory, once aligned) / -3/2 (measured under claimed init)", "measured": "sqrt(vhat) -1.56+-0.11; |g| after 40 steps -1.32+-0.21 and -1.17+-0.23 (wide); -1.09+-0.10 with edge-block init -1/2", "confidence": "low", "why": "Theory says aligned updates of W_e restore a 1/n gradient, but within the trainable horizon the measured slope sits between -1 and -3/2 under the claimed init. Longer runs interpolate the tiny batch, so the gradients collapse to zero and are unusable."},
{"id": "edge_encoder.weight:eps_init:depth", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "-0.51+-0.04 (L 8-128, normalised by |dL/dy|); -0.44+-0.02 over all L", "confidence": "high", "why": "Each of the L independent layers adds a random ~1/(nL) contribution to e's gradient, giving L^-1/2 at init. This separates from both 0 and -1."},
{"id": "edge_encoder.weight:lr:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "one-step de +0.00+-0.01 at init and trained", "confidence": "high", "why": "Fixed fan-in of 3 means the change in e is Theta(lr). The vanishing logit effect seen under the claim comes from the edge-block init, not from this lr."},
{"id": "layers.*.update.2.weight:init_std:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "block increment at init -1.03+-0.03", "confidence": "high", "why": "Each block's residual increment scales as 1/L, as criterion 3 requires. The -1/2 alternative would give -0.5."},
{"id": "layers.*.update.2.weight:lr:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "one-step block change -1.03+-0.05 (init), -1.10+-0.08 (trained)", "confidence": "high", "why": "The block's change through its own output weight is Theta(1/L). Exponent 0 would give Theta(1) per block."},
{"id": "layers.*.update.2.bias:lr:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-1.00+-0.00", "confidence": "high", "why": "The bias writes directly into the stream, so its lr must carry the 1/L factor. Measured exactly."},
{"id": "layers.*.update.2.weight:eps_init:depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "normalised |g| flat, 0.16 -> 0.24 over L 2-128", "confidence": "medium", "why": "Its gradient is hidden activation times the stream gradient, and both are depth-independent once the dL/dy drift is removed. The -1 alternative is clearly excluded."},
{"id": "layers.*.message_in.receiver.weight:lr:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "dout -0.03+-0.01, dlogit +0.09+-0.06 (init); -0.02+-0.02 / +0.05+-0.13 (trained)", "confidence": "high", "why": "The aligned update of an n x n hidden matrix gives Theta(lr*n), so lr ~ 1/n keeps the effect constant. Exponent -1/2 would make it grow as n^1/2."},
{"id": "layers.*.message_in.receiver.weight:lr:depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "dout +0.01+-0.01, dblock -0.99+-0.04 (init); -0.01 / -0.98+-0.07 (trained)", "confidence": "high", "why": "Features inside the block move by Theta(1) while the block's stream contribution moves by Theta(1/L), so the parameter learns without going lazy. Exponent -1 would make it lazy."},
{"id": "layers.*.message_in.sender.weight:eps_init:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.99+-0.08 (L 2-64); update.0 |g| times L flat over L 2-128", "confidence": "high", "why": "Internal gradients carry the 1/L of the block's output weight. The raw L>=8 slope (-1.19) is the shared dL/dy drift, which disappears after normalisation."},
{"id": "layers.*.norm.weight:eps_trained:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "sqrt(vhat) -1.00+-0.07", "confidence": "high", "why": "The LN gain gradient is the gradient at x, which is ~1/(nL) inside the block. Matches."},
{"id": "layers.*.norm.weight:lr:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "dout +0.00, dlogit +0.10+-0.06 (init), +0.02+-0.11 (trained)", "confidence": "medium", "why": "A gain step changes x by Theta(lr) per coordinate, and its logit effect is width-flat. This is distinct from the +-1/2 alternatives."},
{"id": "layers.*.update.0.weight:wd:width", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "decay/update ratio -0.01+-0.02", "confidence": "high", "why": "Decay effect is lr*wd*Theta(1) against an update effect of Theta(1) with lr ~ 1/n, so wd ~ n. wd exponent 0 would give a ratio slope of -1."},
{"id": "layers.*.update.2.weight:wd:depth", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "decay/update ratio +0.01+-0.02", "confidence": "high", "why": "Both effects are ~1/L, but lr carries 1/L, so wd needs L. Measured flat."},
{"id": "layers.*.update.2.bias:wd:depth", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "+0.01+-0.03", "confidence": "medium", "why": "Same balance as the weight: the bias is ~1/L and its lr ~1/L. Ratio flat."},
{"id": "readout.2.weight:init_std:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "hidden-param one-step dlogit ~0 under claim; +0.53 to +0.63 with init -1/2", "confidence": "high", "why": "With a 1/sqrt(n) readout, Adam-normalised hidden updates aligned with the readout make the logits grow as n^1/2, violating stability. The 1/n init removes this."},
{"id": "readout.2.weight:eps_init:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "+0.05+-0.09 (sqrt(vhat) -0.04+-0.06)", "confidence": "high", "why": "Its gradient is dL/dy times Theta(1) hidden activations. Width-independent."}
]}
```
