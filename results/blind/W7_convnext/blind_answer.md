I derived the scaling table for the ConvNeXt under Lion and checked it numerically on CPU. Because Lion's update is the sign of the momentum, every entry moves by exactly ±lr whatever the gradient's size. So each rule below is a direct count of how many aligned ±lr terms add up in the layer that parameter feeds.

## (a) Derivation per parameter class

**Width, inputs with a fixed fan-in: stem conv (fan-in 12) and depthwise conv (fan-in 49).** These behave like μP input weights.
- An output is a sum over a fixed number of terms, so an O(1) init std gives Θ(1) outputs: init exponent 0.
- One Lion step changes each output by lr·O(1), so lr exponent 0.
- Their biases start at zero and keep an O(1) lr.

**Width, hidden matrices: pwconv1, pwconv2 and the downsampling convs (fan-in ∝ n).**
- At init the inputs are Θ(1) (they come after a LayerNorm or GELU), so std ∝ n^-1/2 keeps outputs Θ(1).
- In the aligned regime, the sign update makes ΔW·z = lr·Σ|z_i| = Θ(lr·n), so lr ∝ n^-1.

**Head (fan-in 4n).**
- The update gives Δlogit = Θ(lr·n), so lr ∝ n^-1.
- Init std must be ∝ n^-1, not n^-1/2. After training, the hidden change Δx lines up with the initial head weights (the backward pass runs through them), so W₀·Δx ~ n·std. Only std ≲ 1/n keeps logits O(1); the least restrictive allowed choice is −1.

**Vectors: LayerNorm gains and biases, and LayerScale gamma.**
- Each acts entrywise on Θ(1) coordinates, so their width exponents are 0 for both init and lr.

**Depth.** Each block's contribution is gamma ⊙ u, with u = pwconv2(GELU(pwconv1(LN(dwconv(x))))).
- If gamma's constant init ∝ 1/L, the block adds Θ(1/L) to the stream, and the residual stream stays Θ(1) over L blocks.
- Every parameter inside the block keeps depth exponent 0 for init and lr. So the block's internal features (dwconv output, LayerNorm output, pwconv1, u) still change by Θ(1) per step and nothing becomes lazy. Their effect on the stream passes through gamma, so it is Θ(1/L) per block.
- gamma's own step gives Δγ·u = ±lr_γ·Θ(1), so lr_γ ∝ 1/L. That keeps both its trained size and its update at Θ(1/L).
- The L blocks' Θ(1/L) changes are correlated, so the total change per step is Θ(1).

**Weight decay (criterion 5).**
- After training, every parameter's effect on its layer's output, P·input, is Θ(1) times its natural scale. For hidden matrices, both the random init part and the learned part give Θ(1).
- One decay step changes that output by lr·wd·(that effect). One gradient step changes it by Θ(lr·(fan-in alignment)), which is the Θ(1)-per-unit-lr amount fixed above.
- Matching the two gives lr·wd = const for every tensor, so wd exponent = −(lr exponent): wd ∝ n for the hidden matrices and the head, and wd ∝ L for gamma.
- For zero-init biases and LayerNorm vectors, trained size grows like lr·t, which gives the same rule with exponent 0.
- One reading note: decay pulls LayerNorm gains towards 0, not towards 1. I applied the criterion literally.

**eps:** the optimizer has none, so every eps cell is n/a.

## Checks I ran

- **Init scales at widths 32/64/128 and depths 1/2/4/8:** the stream, pwconv1 and pwconv2 coordinates are flat. Each block's contribution falls as 1/L. Logits at init shrink like n^-1/2, as expected with the 1/n head init.
- **One sign step per class at the same sizes:**
  - Flat across width for stem, downsampling conv, depthwise conv, head, LayerNorm, biases and gamma.
  - In depth, block-0's contribution scales as 1/L for every in-block class, and the change in logits is flat.
  - pwconv1/pwconv2 at stage 0 fall like n^-1/2. That is because a sign step over 1024 positions (more than C) acts like a random matrix early in training.
- **Re-check of pwconv1/pwconv2 with positions well below C (stage 2, and batch 1, up to n=256):** the change is flat, which confirms the 1/n rule for the aligned regime. I kept it.
- **30 Lion steps with the full table:** the logit change is 5.5–6.0 at every width and depth tested and loss reaches 0, so training is stable and Θ(1).

## (b) Assumptions

- Worst-case alignment after training (criterion 2), so updates add up across fan-in coherently. Early on, with many positions relative to C, the realised early-step change for the hidden matrices is smaller.
- Lion's step is ±lr per entry regardless of gradient size.
- Inputs to every hidden layer stay Θ(1) because a LayerNorm or GELU sits in front of each one.
- The 7×7, 2×2 and 3-channel fan-ins do not scale.
- gamma, a trainable entrywise multiplier, carries the 1/L residual factor.
- Weight decay is matched to the update in the layer-output sense, giving lr·wd = const.

## (c) Table

```json
{"axes": ["width", "depth"],
 "knobs": {},
 "params": {
  "downsample_layers.0.0.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "downsample_layers.0.0.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "downsample_layers.0.1.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "downsample_layers.0.1.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "downsample_layers.1.0.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "downsample_layers.1.0.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "downsample_layers.1.1.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "1", "depth": "0"}},
  "downsample_layers.1.1.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "downsample_layers.2.0.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "downsample_layers.2.0.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "downsample_layers.2.1.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "1", "depth": "0"}},
  "downsample_layers.2.1.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "stages.0.*.dwconv.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "stages.0.*.dwconv.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "stages.0.*.norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "stages.0.*.norm.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "stages.0.*.pwconv1.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "1", "depth": "0"}},
  "stages.0.*.pwconv1.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "stages.0.*.pwconv2.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "1", "depth": "0"}},
  "stages.0.*.pwconv2.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "stages.0.*.gamma": {"init_std": {"width": "0", "depth": "-1"}, "lr": {"width": "0", "depth": "-1"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "1"}},
  "stages.1.*.dwconv.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "stages.1.*.dwconv.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "stages.1.*.norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "stages.1.*.norm.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "stages.1.*.pwconv1.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "1", "depth": "0"}},
  "stages.1.*.pwconv1.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "stages.1.*.pwconv2.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "1", "depth": "0"}},
  "stages.1.*.pwconv2.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "stages.1.*.gamma": {"init_std": {"width": "0", "depth": "-1"}, "lr": {"width": "0", "depth": "-1"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "1"}},
  "stages.2.*.dwconv.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "stages.2.*.dwconv.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "stages.2.*.norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "stages.2.*.norm.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "stages.2.*.pwconv1.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "1", "depth": "0"}},
  "stages.2.*.pwconv1.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "stages.2.*.pwconv2.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "1", "depth": "0"}},
  "stages.2.*.pwconv2.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "stages.2.*.gamma": {"init_std": {"width": "0", "depth": "-1"}, "lr": {"width": "0", "depth": "-1"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "1"}},
  "norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "norm.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}},
  "head.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "1", "depth": "0"}},
  "head.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": "n/a", "eps_trained": "n/a", "wd": {"width": "0", "depth": "0"}}
 },
 "open": [
  {"what": "gamma vs pwconv2 depth split (gamma*W2 is a product; GELU sits before W2, not after)", "family": "a in [0,1]: gamma init and lr L^-a, wd L^a; pwconv2.weight init n^-1/2 L^-(1-a), lr n^-1 L^-(1-a), wd n L^(1-a); pwconv2.bias lr L^-(1-a), wd L^(1-a). Picked a=1 (LayerScale carries the 1/L)."},
  {"what": "gamma vs pwconv2 width split, and LayerNorm-affine vs the next linear map (same rescaling symmetry)", "family": "gamma n^b with W2 init/lr times n^-b (likewise LN gain/bias n^c with the following weight times n^-c); picked b=c=0"},
  {"what": "head init", "family": "any init exponent <= -1 in width, or zero init; picked -1"},
  {"what": "eps", "family": "Lion has no eps: n/a"}
 ],
 "assumptions": [
  "Lion update is +/-lr per entry, independent of gradient scale",
  "worst-case alignment in the trained regime: hidden-matrix updates add up coherently over fan-in (Delta = lr*fan_in); with many positions relative to C, the early-step change is smaller (seen numerically at stage 0)",
  "inputs to every width-scaled linear map are Theta(1), because a LayerNorm or GELU precedes each one",
  "the stem (3x2x2), depthwise (7x7) and downsampling-kernel fan-in factors do not scale; only the channel factor scales",
  "gamma is the residual-branch multiplier carrying the 1/L factor; the gamma init exponent applies to the value of its constant init",
  "weight decay matched in layer-output terms gives lr*wd = const, so wd exponent = -lr exponent for every tensor; LayerNorm gains are decayed towards 0 when decayed"
 ]}
```

The check scripts are in `/tmp/claude-0/-home-user/8748026b-03a4-53aa-b914-0bea626d2134/scratchpad`: `check.py` does the init and one-step checks, `check2.py` the stage-2 and batch-1 re-check, and `check3.py` the 30-step run.
