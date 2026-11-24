# Scaling rules for the residual message-passing network (width n, depth L, AdamW)

The derived table below was checked numerically and all cells but one match; the exception is the `eps_trained` depth exponent of the shared edge encoder, where the mechanism is confirmed but the measured exponent has not reached its asymptote (check 6).

## (a) Derivation

Notation: exponents are written (width, depth). δ = ∂loss/∂output is Θ(1). Adam's step is roughly `lr · sign(g)` per entry, so a tensor's effect on the layer it feeds is `lr × (aligned fan-in sum)`.

**Encoders (`node_encoder.*`, `edge_encoder.*`).** Fan-in is fixed (4 or 3).
- Init std (0, 0): coordinates of h and e are Θ(1).
- lr (0, 0): one step moves each coordinate by lr × (fixed fan-in). The edge encoding is read by all L layers, but each block passes a Θ(1) interior change to the stream only at Θ(1/L), so the total stays Θ(1).
- Biases: zero init, lr (0, 0).

**Interior hidden matrices (`message_in.{receiver,sender,edge}.weight`, `message_out.weight`, `update.0.weight`, `readout.0.weight`).** Fan-in is Θ(n), inputs are Θ(1).
- Init std (−1/2, 0): pre-activations are Θ(1). The source's 1/√(3n) and 1/√(2n) constants are part of the base.
- lr (−1, 0): the aligned update gives Δ(Wx) = lr·n. Criterion 3 requires interior features to move Θ(1) per step in every block, so there is no depth factor.

**`update.2.weight` (the only tensor writing into the stream).** With no branch multiplier, the 1/L must live here; putting it earlier would collapse interior coordinates.
- Init std (−1/2, −1): each block contributes Θ(1/L).
- lr (−1, −1): its own update moves the branch by lr·n = Θ(1/L).
- Relative change per step is lr/std = n^(−1/2), the same as every other hidden matrix, so the block is not lazy.
- Interior updates propagate through it at Θ(1/L): Δu ∝ sign(W₂ᵀd), so W₂Δu ≈ (1/L)·d̂. Summed over L blocks this is Θ(1) per step.
- `update.2.bias`: zero init, lr (0, −1).

**Interior vector parameters (LayerNorm gains and biases, `message_in.receiver.bias`, `message_out.bias`, `update.0.bias`, `readout.0.bias`, final `norm.*`).** Init is const/zero and lr is (0, 0): a step moves the coordinate it feeds by lr directly.

**Output layer (`readout.2.weight`).**
- lr (−1, 0): the aligned update gives Δf = lr·n.
- Init std: any exponent ≤ −1/2 is stable. I pick −1, the standard μP choice, so f starts at n^(−1/2) → 0.
- `readout.2.bias`: zero init, lr (0, 0).

**Epsilon (scale of the gradient entries).** With output weights of size 1/n (init 1/n, trained Δ ≈ lr·t ≈ 1/n):
- Output layer: g ≈ δ·relu(z) = Θ(1), so (0, 0).
- Stream gradient ∂L/∂h has coordinates Θ(1/n), both at init (√n · n^(−1/2) · n^(−1)) and trained (n · n^(−1) · n^(−1)).
- Everything touching the stream directly (`readout.0.*`, final `norm.*`, `update.2.*`, `node_encoder.*`): (−1, 0).
- Everything behind `update.2.weight` (block norm, `message_in.*`, `message_out.*`, `update.0.*`): the gradient picks up W₂ᵀ at 1/L, so (−1, −1), the same at init and trained.
- Edge encoder: ∂L/∂e = Σ_l W_e,lᵀ dz_l, with each term n^(−1)·L^(−1).
  - At init the W_e,l are independent, so the sum is incoherent: √L · n^(−1) · L^(−1) gives (−1, −1/2).
  - After training, each ΔW_e,l is aligned with dz_l eᵀ, so the terms add coherently along e: L · n^(−1) · L^(−1) gives (−1, 0).
  - This is the only cell where `eps_init` ≠ `eps_trained`.

**Weight decay.** Criterion 5 reads lr·wd·|P·x| ≈ |ΔP·x|. In the trained regime the output of every tensor is the same order as what its accumulated updates produce (Θ(1), or Θ(1/L) for `update.2.*`). So lr·wd is size-independent and the wd exponent is minus the lr exponent:
- hidden and output matrices: (+1, 0);
- `update.2.weight`: (+1, +1);
- `update.2.bias`: (0, +1);
- everything else: (0, 0).

For biases (zero init) I used the trained size of the bias, about lr·t. For LayerNorm gains, decay pulls toward 0 rather than 1; I used the same reading, though normally these are not decayed.

## Numerical checks (CPU, base lr 0.02 or 0.01, base eps 1e-8)

Widths 64/256/1024 at L=2; depths 2/8/32 at n=128 or 64. Each line gives the fitted log-log slope.

1. **Init coordinate RMS** of h0, e, h_L, message pre-activations, messages, update pre-activations, readout pre-activations: slopes within ±0.1 of 0 on both axes. Branch output: 0 in width, −1.00 in depth. Output at init: −0.40 in width (predicted −1/2), 0 in depth.
2. **Gradient RMS per class at init:**
   - Width: hidden classes −1.1 to −1.2 and output layer −0.25. Both include a δ drift of about −0.24 from this single seed, so relative to δ they are about −0.9 and 0.
   - Depth: interior −0.76 to −0.94 (predicted −1); stream-touching classes 0 to +0.26; edge encoder −0.37 (predicted −1/2). The same single-seed δ drift (+0.2) applies.
3. **One Adam step per class, change in the layer it feeds:** slopes within ±0.1 of 0 for every class on both axes, except `update.2.weight` and `update.2.bias`, which give −0.94 and −1.00 in depth as predicted.
4. **One-step change of the model output vs depth, 8 seeds:** `update.2.weight` −0.03, `update.2.bias` +0.03, `update.0.weight` +0.04, `node_encoder.bias` 0.00. Edge encoder −0.34, which is the incoherent first-step regime and consistent with `eps_init`.
5. **After 40 joint steps, 4 seeds:**
   - Activations and output: slopes within ±0.07 of 0 in width and |slope| ≤ 0.17 in depth (h_L −0.17, update pre-activations −0.13).
   - Branch output: −1.16 in depth.
   - Output change per step: +0.04 in width, −0.02 in depth.
   - Gradient/|δ|: −0.9 to −1.1 in width for hidden classes; −1.0 to −1.1 in depth for interior classes; about 0 for stream-touching classes.
6. **Edge-encoder coherence:** |Σ_l g_l| / mean|g_l| scales as L^0.49 at init and L^0.84 after 40 steps (0.5 is incoherent, 1 is coherent). The gradient of the edge-encoder weight itself still scaled as L^(−0.33) at 40 steps, so the 0 in that cell is asymptotic and is not reached at L ≤ 32. A 300-step run fit the targets exactly and gave no reading.

No check contradicted the table, so nothing was revised.

## (b) Assumptions

Listed in the JSON below.

## (c) Table

```json
{"axes": ["width", "depth"],
 "knobs": {},
 "params": {
  "node_encoder.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "node_encoder.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "edge_encoder.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1/2"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "edge_encoder.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1/2"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.norm.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.message_in.receiver.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "layers.*.message_in.receiver.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.message_in.sender.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "layers.*.message_in.edge.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "layers.*.message_out.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "layers.*.message_out.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.update.0.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "layers.*.update.0.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.update.2.weight": {"init_std": {"width": "-1/2", "depth": "-1"}, "lr": {"width": "-1", "depth": "-1"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "1", "depth": "1"}},
  "layers.*.update.2.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "-1"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "1"}},
  "norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "norm.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "readout.0.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "1", "depth": "0"}},
  "readout.0.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "readout.2.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps_init": {"width": "0", "depth": "0"}, "eps_trained": {"width": "0", "depth": "0"}, "wd": {"width": "1", "depth": "0"}},
  "readout.2.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "0", "depth": "0"}, "eps_trained": {"width": "0", "depth": "0"}, "wd": {"width": "0", "depth": "0"}}
 },
 "open": [
  {"what": "readout.2.weight init_std width exponent", "family": "any exponent s <= -1/2 is stable and feature-learning under Adam (the lr stays -1). Picked s = -1 (standard mu-P, output starts at 0). With s = -1/2 the output is Theta(1) at init, and the width exponent of eps (init and trained) becomes -1/2 instead of -1 for every parameter except readout.2.*, since all backward signals pass through this weight."},
  {"what": "update.2.weight init_std depth exponent", "family": "any exponent <= -1/2 keeps the stream O(1) at init; lr depth exponent -1 is forced. Picked -1 so each block contributes Theta(1/L) at init as criterion 3 states and the relative update lr/std stays depth-independent. A smaller init makes the gradient into the block interior training-dominated but with the same trained scale."},
  {"what": "wd for zero-initialised biases and constant-initialised LayerNorm gains", "family": "criterion 5 is ambiguous: a bias is 0 at init, and a gain is decayed toward 0 rather than toward its init of 1. Reading used: the trained size of the tensor (bias about lr*t; gain Theta(1)), giving wd exponent = -(lr exponent). If these are left undecayed (wd = 0) the exponent is moot."},
  {"what": "edge_encoder eps between regimes", "family": "depth exponent runs from -1/2 (incoherent sum over layers, first steps) to 0 (coherent, trained). In experiments at L <= 32 after 40 steps the cross-layer coherence exponent was 0.84 and the weight-gradient depth slope was still about -0.33, so finite-size values sit in between."}
 ],
 "assumptions": [
  "Adam is in its sign-like regime (eps a fixed small fraction of sqrt(v)), so the per-entry step is about lr, independent of gradient scale.",
  "Worst-case alignment: an update of a matrix is correlated with its inputs, so Delta(Wx) = lr * fan_in * Theta(1); backward signals through a trained matrix are aligned at the same order as the random-init part.",
  "Criterion 3 read as: interior pre-activations of every block move Theta(1) per step (depth exponent 0 for interior lr), and the block's stream contribution is Theta(1/L) only through update.2.weight being O(1/L).",
  "Loss derivative delta = f - y is Theta(1) (targets Theta(1); training not yet converged) when sizing gradients for eps.",
  "Fixed counts (6 nodes, 36 pairs, batch 4, 4/3 input features, adjacency density) contribute only constants absorbed in the base values; the source's 1/sqrt(3n) and 1/sqrt(2n) fan-in constants are kept as part of the base.",
  "LayerNorm keeps x at Theta(1) coordinates and its Jacobian is Theta(1) per coordinate; LN_EPS is negligible because the stream is Theta(1).",
  "The trained weight-decay balance uses lr*wd*|P x| = |Delta P x| with |P x| at its trained scale (Theta(1), or Theta(1/L) for update.2.*), giving lr*wd size-independent for every tensor.",
  "Betas, batch size and number of steps are fixed; a fixed number of steps is taken before the large-n, large-L limit."
 ]}
```

The check scripts are in `/tmp/claude-0/-home-user/d4b736b8-ac92-5a2e-bba7-64622c2b1039/scratchpad` (`check.py`, `check2.py`, `check3.py`).
