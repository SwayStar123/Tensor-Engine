I tested 22 cells and three of the claimed exponents are wrong: `edge_encoder.weight` init_std along depth, `message_in.receiver.weight` lr along width, and `message_in.sender.weight` eps_trained along depth. One more cell, `readout.2.weight` init_std along width, depends on convention, and one I could not settle. The remaining 17 hold.

**Setup.** All runs use CPU, float64, and the model source as given with the claimed init scalings applied to the whole model. The optimizer is Shampoo with inverse fourth roots for 2-d weights and Adam for 1-d parameters, as specified. Each fit is an ordinary least-squares slope of log(measured quantity) on log(size), pooled over 4–6 seeds, with its standard error.
- **Width sweeps:** n = 32 to 512 at L = 2, fitted on n ≥ 64; the 144-count weights were also measured at n = 256 to 2048.
- **Depth sweeps:** L = 1 to 16 at n = 64, extended to L = 4 to 64 for the eps-at-init cells.
- **Training runs:** 40 steps on 8 fixed batches.

**One deviation from the spec.** With the 10-step refresh of the inverse roots, training at n = 512 blew up within about 8 steps: a cached inverse root amplifies gradient directions that appeared after it was computed. The task's premises rule this case out, so for the training runs I recompute the roots every step, which is how I enforced those premises.

**Trained-regime eps.** I measure the trained-regime gradient scales with a probe gradient of Σ c_b·y_b (fixed c, unit residual) at the trained parameters. Reading the optimizer's raw statistics instead mixed in an extra slope of about −0.2 to −0.4, because wider and deeper models reach a lower loss in 40 steps.

## Derivation
Under the premises, the Shampoo update for a weight is P_L·G·P_R with every nonzero singular value ≈ 1, i.e. the gradient orthogonalised. That gives four consequences:
- **lr:** the layer's output changes by about lr·√(f_in/f_out) per coordinate, so lr ∝ √(f_out/f_in). That is +1/2 for the encoders, 0 for every n×n weight (receiver included) and −1/2 for `readout.2`.
- **Depth:** the update ignores the gradient's scale, so inside a block only the residual write (`update.2`) needs a 1/L lr.
- **Shampoo eps:** it is set against σ², the squared gradient singular value. Hidden-gradient coordinates are about 1/n (because the output weight is about 1/n), times a 1/L factor inside the blocks. So eps for in-block weights scales as L⁻², `update.2.weight` as L⁰, `readout.2.weight` as n¹, and the encoders as n⁻¹.
- **Shared edge encoding:** its gradient sums L independent contributions at init (L⁻¹ for the weight's eps, L⁻¹ᐟ² for the bias's).

I found no reason for the receiver and sender blocks to scale differently, and no reason for the edge encoding to grow with depth.

## Measurements

| cell | claim predicts | alternatives predict | measured | verdict |
|---|---|---|---|---|
| edge_encoder.weight init_std, depth (claim 1/2) | e rms slope +1/2; claim says that's fine | correct exponent 0 → slope 0 | claimed init: e rms **+0.517±0.011**, message_in pre-activation +0.508±0.017; with exponent 0: +0.017±0.011, +0.008±0.017 | FALSIFIED → 0 |
| receiver.weight lr, width (claim −1/2) | output change slope 0 | lr exponent 0 → claimed lr gives slope −1/2 | with claimed lr **−0.500±0.000** (Δ logits −0.45±0.08); with lr exponent 0: +0.000±0.000; sender at exponent 0: +0.000±0.001 | FALSIFIED → 0 |
| sender.weight eps_trained, depth (claim −5/2) | σ² slope −5/2 | −2 | L 4–32: **−2.01±0.07**; ratio sender/receiver slope −0.008±0.014 | FALSIFIED → −2 |
| receiver.weight eps_trained, depth (−2) | −2 | −5/2, −1 | −2.006±0.067 | HOLDS |
| message_in.edge.weight init_std, width (−1/2) | edge-block output slope 0 | 0 → +1/2 | −0.006±0.017 | HOLDS |
| readout.2.weight init_std, width (−1) | output at init slope −1/2 | −1/2 → output slope 0 | −0.54±0.19 | CONVENTION |
| node_encoder.weight lr, width (1/2) | output change slope 0 | 0 → −1/2 | +0.001±0.005 | HOLDS |
| readout.2.weight lr, width (−1/2) | logit change slope 0 | 0 → +1/2 | +0.047±0.046 | HOLDS |
| update.2.weight lr, depth (−1) | residual-write change slope −1 | −1/2 | −0.965±0.026; total Δ logits from a full step +0.11±0.08 | HOLDS |
| update.2.bias lr, depth (−1) | change slope −1 | −1/2 | −1.000±0.000 | HOLDS |
| message_out.weight eps_init, width (0) | 0 | −1/2, −1 | n 256–2048: −0.095±0.032 (top two sizes +0.07±0.08) | HOLDS |
| sender.weight eps_init, width (0) | 0 | −1 | 64–512: −0.015±0.096; 256–2048: −0.11±0.03 | HOLDS |
| readout.2.weight eps_init, width (1) | +1 | 0, +1/2 | +0.959±0.106; 256–2048: +0.926±0.016 | HOLDS |
| readout.2.weight eps_trained, width (1) | +1 | 0, +1/2 | +1.086±0.039 | HOLDS |
| update.0.bias eps_trained, width (−1) | −1 | −1/2 | −0.961±0.022 | HOLDS |
| layers.norm.weight eps_init, depth (−1) | −1 | −1/2, 0 | L 4–64: −0.978±0.031 | HOLDS |
| edge_encoder.weight eps_init, depth (−1) | −1 | −2, −1/2 | L 4–64: −0.902±0.064 | HOLDS |
| edge_encoder.bias eps_init, depth (−1/2) | −1/2 | 0, −1 | L 4–64: −0.472±0.037 | HOLDS |
| update.2.weight eps_trained, depth (0) | 0 | −1, −2 | L 4–32: +0.12±0.07 (+0.32±0.05 including L = 1–2) | HOLDS (medium) |
| node_encoder.weight wd, width (−1/2) | decay/update ratio slope 0 | 0 → +1/2 | −0.005±0.043 | HOLDS |
| edge_encoder.weight wd, width (−1/2) | ratio slope 0 | 0 → +1/2 | −0.031±0.049 | HOLDS |
| update.2.weight wd, depth (1) | ratio slope 0 | 0 → −1, 1/2 → −1/2 | −0.013±0.037 | HOLDS |
| readout.2.weight wd, width (1/2) | ratio slope 0 | 1 → +1/2, 0 → −1/2 | direct ratio +0.10±0.27 (noisy); trained output rms +0.02±0.08 with an exactly √n-sized update | INCONCLUSIVE |

Two more things from the sweeps:
- **Checks along both axes:** with the corrected settings, the full-step change of the output (Δy) is flat in width (+0.03±0.06) and in depth. Training never blew up or froze.
- **Two cells missing from the claim:** it gives no exponent for `edge_encoder.weight` or `edge_encoder.bias` eps_trained along depth. After training I measured −0.66±0.08 (weight) and −0.26±0.04 (bias) over L = 4–32, both drifting toward 0 at the largest L. That fits the per-layer contributions becoming coherent once training aligns things, so I'd expect both to be 0.
- **`update.2.bias` wd along depth:** the measured ratio slope was −0.29±0.08 over L = 1–16, but the bias size it depends on comes from a short training trajectory. I treat it as inconclusive and did not count it as a picked cell.

```json
{"cells": [
{"id": "edge_encoder.weight:init_std:depth", "claimed": "1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "e rms +0.517+-0.011, message_in preact +0.508+-0.017 (claimed); +0.017+-0.011 with exponent 0", "confidence": "high", "why": "The edge encoding feeds message_in.edge, whose init does not shrink with depth, so a sqrt(L)-growing e makes message pre-activations blow up as sqrt(L), breaking criterion 1. Exponent 0 keeps both flat and leaves e's gradient-driven change depth-independent."},
{"id": "layers.*.message_in.receiver.weight:lr:width", "claimed": "-1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "receiver output change -0.500+-0.000 under claimed lr; +0.000+-0.000 with lr exponent 0", "confidence": "high", "why": "The Shampoo update is orthogonalized (singular values ~1), so an n x n block's output changes by lr x O(1) per coordinate, exactly like the sender block, for which the claim itself gives 0. With -1/2 the receiver's feature update vanishes as n^-1/2, violating maximal update."},
{"id": "layers.*.message_in.sender.weight:eps_trained:depth", "claimed": "-5/2", "verdict": "FALSIFIED", "supported": "-2", "measured": "-2.014+-0.074 (L 4-32, trained probe); sender/receiver ratio slope -0.008+-0.014", "confidence": "high", "why": "The sender gradient's singular values scale like the receiver's (incoming gradient ~1/L via update.2, input O(1)), so sigma^2 ~ L^-2. The constant sender/receiver ratio rules out a different exponent."},
{"id": "layers.*.message_in.receiver.weight:eps_trained:depth", "claimed": "-2", "verdict": "HOLDS", "supported": "-2", "measured": "-2.006+-0.067", "confidence": "high", "why": "Matches sigma^2 ~ L^-2 from the 1/L residual write. -5/2 and -1 are excluded by many SE."},
{"id": "layers.*.message_in.edge.weight:init_std:width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "edge-block output rms -0.006+-0.017", "confidence": "high", "why": "1/sqrt(fan-in) keeps the pre-activation Theta(1). Exponent 0 would make it grow as sqrt(n)."},
{"id": "readout.2.weight:init_std:width", "claimed": "-1", "verdict": "CONVENTION", "supported": "-1 or -1/2", "measured": "output rms at init -0.54+-0.19", "confidence": "medium", "why": "-1 (muP output layer, output at init -> 0) and -1/2 (Theta(1) random output at init) both meet criteria 1-3 because Shampoo ignores gradient scale. The claim's eps exponents are consistent with -1; choosing -1/2 would shift every hidden eps exponent."},
{"id": "node_encoder.weight:lr:width", "claimed": "1/2", "verdict": "HOLDS", "supported": "1/2", "measured": "output change +0.001+-0.005", "confidence": "high", "why": "Orthogonalized update with fixed fan-in 4: the output change per coordinate is lr/sqrt(n), so lr ~ sqrt(n). Exponent 0 would give slope -1/2."},
{"id": "readout.2.weight:lr:width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "logit change +0.047+-0.046", "confidence": "high", "why": "The update's one unit singular value acts on an input of norm sqrt(n), so lr ~ n^-1/2. Exponent 0 would give a +1/2 slope."},
{"id": "layers.*.update.2.weight:lr:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.965+-0.026; full-step dy flat", "confidence": "high", "why": "Each block's residual write changes by Theta(1/L) per step while the total function change stays Theta(1). -1/2 would give slope -0.5."},
{"id": "layers.*.update.2.bias:lr:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-1.000+-0.000", "confidence": "high", "why": "Adam's per-coordinate step is O(lr), so the residual change is ~lr and must be 1/L. This follows directly from the Adam step."},
{"id": "layers.*.message_out.weight:eps_init:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "-0.095+-0.032 (n 256-2048), top-two sizes +0.07+-0.08", "confidence": "medium", "why": "Above the 144-input count the rank is fixed and sigma^2 is width-independent. Below that the fan-limited rank gives a pre-asymptotic -0.5 slope (n 64-512)."},
{"id": "layers.*.message_in.sender.weight:eps_init:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "-0.015+-0.096 (64-512); -0.11+-0.03 (256-2048)", "confidence": "medium", "why": "Gradient coordinates ~1/n times input norm sqrt(n) over a fixed rank 24 gives sigma ~ O(1). The small residual slope is far from the -1 alternative."},
{"id": "readout.2.weight:eps_init:width", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "+0.959+-0.106; +0.926+-0.016 (256-2048)", "confidence": "high", "why": "A rank-1 gradient g z^T with an O(1) residual and |z| ~ sqrt(n) gives sigma^2 ~ n. 0 and 1/2 are excluded."},
{"id": "readout.2.weight:eps_trained:width", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "+1.086+-0.039", "confidence": "high", "why": "Same sigma^2 ~ n after training with a unit-residual probe. The output gradient does not depend on the alignment."},
{"id": "layers.*.update.0.bias:eps_trained:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.961+-0.022", "confidence": "high", "why": "Hidden-gradient coordinates are ~1/n because the output weight stays ~1/n after training. All 1-d hidden params measured -0.93 to -1.0."},
{"id": "layers.*.norm.weight:eps_init:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.978+-0.031 (L 4-64)", "confidence": "high", "why": "The LN output feeds only its own block, whose write is scaled 1/L, so the gradient is ~1/L. 0 and -1/2 are excluded."},
{"id": "edge_encoder.weight:eps_init:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.902+-0.064 (L 4-64)", "confidence": "medium", "why": "At init the gradient sums L independent ~1/L contributions, giving sigma ~ L^-1/2 and sigma^2 ~ L^-1. -2 (coherent ~1/L each, no sum) and -1/2 are excluded."},
{"id": "edge_encoder.bias:eps_init:depth", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "-0.472+-0.037 (L 4-64)", "confidence": "high", "why": "An incoherent sum of L independent ~1/L terms gives L^-1/2. The coherent reading (0) only appears after training, where I measured -0.26+-0.04 trending to 0 (that cell is missing from the claim)."},
{"id": "layers.*.update.2.weight:eps_trained:depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "+0.12+-0.07 (L 4-32); +0.32+-0.05 including L=1-2", "confidence": "medium", "why": "The gradient is the residual-stream gradient times O(1) hidden activations, with no 1/L factor. It rises from L=1 to 4, then plateaus."},
{"id": "node_encoder.weight:wd:width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "decay/update ratio -0.005+-0.043", "confidence": "high", "why": "Px is Theta(1) while the update's effect is lr/sqrt(n), so wd ~ n^-1/2. Exponent 0 would give a +1/2 slope."},
{"id": "edge_encoder.weight:wd:width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "ratio -0.031+-0.049", "confidence": "high", "why": "Same mechanism as the node encoder. The ratio is flat under the claim."},
{"id": "layers.*.update.2.weight:wd:depth", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "ratio -0.013+-0.037", "confidence": "high", "why": "Px ~ 1/L (init and trained), and lr cancels between the decay and the update, so wd ~ L keeps the balance. 0 would give slope -1, 1/2 slope -1/2."},
{"id": "readout.2.weight:wd:width", "claimed": "1/2", "verdict": "INCONCLUSIVE", "supported": "1/2 (indirect)", "measured": "direct ratio +0.10+-0.27; trained output rms +0.02+-0.08", "confidence": "low", "why": "The direct decay/update ratio is too noisy to separate 1/2 from 0 or 1. Indirectly, the trained Px stays Theta(1) against an update of size sqrt(n), which supports 1/2 under the trained reading (the init reading would give 1)."}
]}
```

The scripts and raw results are in `/tmp/claude-0/-home-user/f805703f-2162-5ab8-adea-921b934652d1/scratchpad/`:
- `exp.py`: the model, optimizer, and init and one-step measurements
- `epsinit.py`, `probe.py`: the eps measurements
- `fit.py`, `fit2.py`: the slope fits
- `res_*.json`: the raw results
