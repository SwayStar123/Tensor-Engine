# Scaling rules for the Mamba LM (width n, depth L, AdamW)

I derived these on paper and did not run any numerical check. Notation: exponents are written (width, depth). Adam's step moves each entry by about `lr`, in the sign of its gradient.

## (a) Derivation per parameter class

**Forward scales that must hold.** Stream, `norm(h)`, x, z, s, y and the 4-dim B, C must be O(1) per coordinate. Inside a block everything is non-homogeneous (SiLU, softplus, sigmoid), so interior coordinates must stay Θ(1). The only place the 1/L branch scale can live is `out_proj`.

**Backward scales (trained, aligned regime).**
- d(loss)/d(logit) is Θ(1).
- Head entries are Θ(1/n), so the stream gradient is Θ(1/n) per coordinate at every depth.
- `out_proj` entries are Θ(n^-1/2 L^-1), so every interior per-channel gradient (y, z, x, s, the dt bottleneck) is Θ(n^-1 L^-1).
- A scalar that moves Θ(1) features in all channels at once (B_k, C_k) has gradient Θ(L^-1): n channels × n^-1 L^-1, summed coherently.

**Input-like and vector-like tensors** (`embedding.weight`, norm gains, `conv_weight`, `conv_bias`, `dt_proj.bias`, `D`). Each entry acts on one coordinate, with no sum over n.
- Init is Θ(1) or the source's const/zero; lr is (0, 0), since a step of size lr moves the coordinate by lr·Θ(1).
- In-block ones get depth exponent 0 for lr: a Θ(1) interior change is a Θ(1/L) stream change through `out_proj`, which is exactly the target.
- eps follows the gradient: (-1, 0) for `embedding` and `norm_f.weight`; (-1, -1) for the in-block ones.

**Hidden matrices** (`in_proj`, `dt_in`, `dt_proj.weight`; both dimensions ∝ n).
- Init std fan_in^-1/2, so (-1/2, 0).
- An aligned Adam step changes the output by lr·fan_in, so lr is (-1, 0).
- Gradient = (interior signal n^-1 L^-1) × (input Θ(1)), so eps is (-1, -1).

**`out_proj`.**
- It must map Θ(1) features to a Θ(1/L) branch: init (-1/2, -1).
- One step changes the branch by lr·2n, which must be Θ(1/L): lr (-1, -1).
- Gradient = stream gradient n^-1 × input Θ(1): eps (-1, 0).
- Summed over L blocks, the per-step function change is L·Θ(1/L) = Θ(1), and interior features still move Θ(1) per step, so no block goes lazy.

**Output-like matrices** (`head`, `B_proj`, `C_proj`; fan_in ∝ n, fan_out fixed).
- Their input's update is correlated with their own rows, because the gradient into x contains W_Bᵀ·dL/dB. So W·Δx ≈ n·std, which forces std ∝ 1/n: init (-1, 0). This departs from the source's fan_in^-1/2.
- I checked that n^-1/2 fails for B/C: the W_B term then dominates dL/dx and B grows like n^1/2 after one step.
- lr (-1, 0), since the aligned step is lr·n.
- eps: head gradient = error × feature = Θ(1), so (0, 0). B/C gradient = Θ(L^-1) × x, so (0, -1).

**Weight decay.** In the maximal-update regime one step changes each tensor's layer output by a Θ(1) fraction of that output's own scale. Decay changes it by the fraction lr·wd. So lr·wd must be size-independent, and the wd exponent is minus the lr exponent for every tensor:
- (1, 0) for hidden and output-like matrices;
- (1, 1) for `out_proj`;
- (0, 0) for vector-like tensors and the embedding.

For zero-init `conv_bias` and the const-init gains the criterion is vacuous at init; I applied it to the trained value.

## (b) Assumptions and open points

The main judgement call is eps for the scan path. With B/C init at 1/n, B and C are Θ(n^-1/2) at init, so the scan term C·h vanishes like 1/n there. Gradients of `B_proj` and `C_proj` are then n^-1 smaller at init than in the trained regime, and those of `dt_in`, `dt_proj.weight` and `dt_proj.bias` are n^-1 smaller too (they scale with B·C). I set eps from the trained regime. The cost is that escaping the B = C ≈ 0 saddle takes about log n steps rather than O(1). The alternative (eps from the init scale) escapes in O(1) steps but leaves eps negligible afterwards.

The same vanishing means the scan state h is not Θ(1) at init, only after training. I read B, C as logit-like quantities, where O(1) is enough.

The remaining assumptions and open families are listed in the JSON.

## (c) Answer

```json
{"axes": ["width", "depth"],
 "knobs": {},
 "params": {
  "embedding.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mixer.in_proj.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.mixer.conv_weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mixer.conv_bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mixer.dt_in.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.mixer.dt_proj.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.mixer.dt_proj.bias": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mixer.B_proj.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "0", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.mixer.C_proj.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "0", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.mixer.D": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mixer.out_proj.weight": {"init_std": {"width": "-1/2", "depth": "-1"}, "lr": {"width": "-1", "depth": "-1"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "1", "depth": "1"}},
  "norm_f.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "head.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "0", "depth": "0"}, "wd": {"width": "1", "depth": "0"}}
 },
 "open": [
  {"what": "eps regime for B_proj, C_proj (and dt_in, dt_proj.weight, dt_proj.bias): gradients are n^-1 smaller at init than once B, C are Theta(1)", "family": "width exponent of eps = trained value minus c, c in [0,1]: B/C eps width 0 (trained) down to -1 (init); dt-path eps width -1 (trained) down to -2 (init). Picked c=0 (trained regime); c=1 gives O(1)-step escape from the B=C~0 saddle but eps negligible afterwards."},
  {"what": "init of output-like tensors head, B_proj, C_proj", "family": "any init std width exponent <= -1 (including zero init) is stable and maximal; for B/C only the product matters early, so one may be smaller than the other. Picked -1 (the largest stable value; avoids an exact saddle)."},
  {"what": "out_proj init", "family": "any std <= n^-1/2 L^-1 (including zero) satisfies stability; the lr is pinned at n^-1 L^-1. Picked n^-1/2 L^-1 so the branch is Theta(1/L) at init as required."},
  {"what": "dt bottleneck gauge: dt_in output is a purely linear intermediate, so its scale is free", "family": "dt_in init (-1/2+a), lr (-1+a), eps (-1-a), wd (1-a); dt_proj.weight init (-1/2-a), lr (-1-a), eps (-1+a), wd (1+a) in width, any a. Picked a=0 (bottleneck coordinates Theta(1))."},
  {"what": "weight decay on zero/const-initialised vectors (conv_bias, gains, D, dt bias)", "family": "criterion vacuous at init for conv_bias and pulls gains away from 1; read as lr*wd size-independent, giving wd (0,0)."}
 ],
 "assumptions": [
  "Adam is in its sign-like regime (eps a fixed fraction of the typical |gradient|), so each entry moves by about lr per step regardless of gradient scale.",
  "Worst-case alignment: a tensor's update is fully correlated with its input (aligned sum = fan_in x lr), and inputs to output-like tensors (head, B_proj, C_proj) align with those tensors' rows after training.",
  "Per-block updates add coherently across depth: L blocks x Theta(1/L) = Theta(1) function change per step.",
  "Target branch scale is Theta(1/L) per block at init and in training, as stated in the task (not the 1/sqrt(L) alternative).",
  "eps and wd are set from the trained/aligned regime, where B, C and the scan state are Theta(1).",
  "B and C are treated as logit-like quantities (O(1) required, vanishing at init allowed); the scan state h therefore vanishes like n^-1/2 at init and becomes Theta(1) only after training.",
  "RMSNorm eps (1e-5) is negligible; batch, sequence length, vocabulary, state size, kernel and step count are fixed, so sums over them are O(1).",
  "No numerical experiment was run; all exponents come from scale counting."
 ]}
```
