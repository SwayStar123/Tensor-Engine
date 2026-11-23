I worked this out on paper only and did not run any PyTorch checks. Throughout, n is width (base 32) and L is depth (base 1).

## (a) Derivation by parameter class

**Width (μP for Adam, no extra multipliers).** Adam turns each gradient into a step of about lr per entry, whatever the gradient's size. So for a matrix acting on n inputs, an update correlated with those inputs moves its output by about lr·n.
- **Hidden matrices** (q, k, v, gate, up, o, down): init std n^-1/2 keeps outputs Θ(1). lr n^-1 makes each update move outputs by Θ(1), which is the maximal update.
- **Embedding:** its input is a one-hot over a fixed vocabulary, so init and lr are both Θ(1).
- **Head:** lr n^-1 gives Θ(1) logit change after training. Init must be n^-1, not n^-1/2. Training moves the stream h by Θ(1) per coordinate, aligned with W₀ᵀ (the backprop direction), so W₀·Δh grows like √n unless W₀ has entries of size 1/n.
- **Gains** (vector-like): an Adam step of Θ(lr) per entry moves the next layer's output by Θ(lr), so lr is Θ(1). Init stays at the constant 1.
- **Attention logits:** the head dimension is 8 and q and k are RMS-normalised per head, so the logits stay O(1) at any width.

**Depth (each block contributes Θ(1/L), no branch multiplier).** The 1/L that a branch multiplier would normally carry goes into the branch output matrices, o and down:
- **o, down:** init std n^-1/2·L^-1, so each branch outputs Θ(1/L). lr n^-1·L^-1, so each branch's update also moves the stream by Θ(1/L).
- **In-block matrices** (q, k, v, gate, up) and all in-block gains: lr depth exponent 0. Their features still change by Θ(1) relative, so no block goes lazy. Adam's invariance to gradient scale cancels the 1/L that their gradients pick up.
- **Result:** L aligned Θ(1/L) contributions add up to a Θ(1) change per step. At init, the random branches add up to O(L^-1/2), which is fine.
- **Embedding, head and final norm:** depth exponent 0 everywhere.

**eps follows the gradient size per entry.**
- **Gradients through the network:**
  - Logit gradients are Θ(1).
  - Through the head (entries ~1/n), the stream gradient dL/dx is Θ(1/n) per coordinate.
  - Inside a branch, dL/dφ = W_outᵀ·dL/dx is Θ(1/(nL)), and the same holds for dL/dh.
- **Gradient per parameter, which is the eps exponent:**
  - head: Θ(1), so (0, 0)
  - embed, o, down, final norm: Θ(1/n), so (-1, 0)
  - q, k, v, gate, up, attn_norm, mlp_norm: Θ(1/(nL)), so (-1, -1)
  - q_norm, k_norm: each of the n/8 heads contributes Θ(1/(nL)), and after training those contributions align, so the sum is Θ(1/L), giving (0, -1)

**wd: decay should match the update where its effect lands.** One step of decay moves the layer's output by lr·wd·|output|. One gradient step moves it by Θ(|output|) relative to its size, or by its maximal amount. Matching the two means lr·wd must be Θ(1), so wd ∝ 1/lr:
- in-block matrices: wd (+1, 0)
- o and down: wd (+1, +1)
- head: wd (+1, 0)
- embedding and gains: wd (0, 0)

**Ambiguity for q and k:** QK-norm makes their output independent of the matrix's overall scale. Measured after the norm, decay has no direct effect and only raises the effective learning rate. I measured at the linear projection's output instead, which gives the same answer as the relative-change reading.

## (b) Assumptions
- Worst-case alignment after training: updates are correlated with their inputs, and q_norm/k_norm gradients add coherently across heads.
- Adam is used away from the eps-dominated regime, so it is invariant to gradient scale.
- Branch nonlinearities (SiLU, softmax) have Θ(1) derivatives at Θ(1) pre-activations.
- The stream root-mean-square value (rms) stays Θ(1), set by the embedding.
- The decay criterion is read in the trained regime, at each linear layer's own output (before QK-norm for q and k).

## (c) Answer

```json
{"axes": ["width", "depth"],
 "knobs": {},
 "params": {
  "embed.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.attn_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.attn.q.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.attn.k.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.attn.v.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.attn.q_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "0", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.attn.k_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "0", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.attn.o.weight": {"init_std": {"width": "-1/2", "depth": "-1"}, "lr": {"width": "-1", "depth": "-1"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "1", "depth": "1"}},
  "blocks.*.mlp_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mlp.gate.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.mlp.up.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.mlp.down.weight": {"init_std": {"width": "-1/2", "depth": "-1"}, "lr": {"width": "-1", "depth": "-1"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "1", "depth": "1"}},
  "norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "head.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "0", "depth": "0"}, "wd": {"width": "1", "depth": "0"}}
 },
 "open": [
  {"what": "q and k weights are followed by per-head RMSNorm, so their output does not depend on the matrix's overall scale",
   "family": "init n^(-1/2+a) L^b, lr n^(-1+a) L^b, eps n^(-1-a) L^(-1-b), wd n^(1-a) L^(-b) for any a, b (relative update lr/init held fixed); chosen a=b=0"},
  {"what": "The branch is linear in v·o and in up·down, so the 1/L (and any width factor) can be moved between v and o, or between up and down",
   "family": "v: init L^-c, lr L^-c, eps L^(c-1), wd L^c; o: init L^(c-1), lr L^(c-1), eps L^(-c), wd L^(1-c) (likewise up/down) for c in [0,1]; chosen c=0 (all on o/down)"},
  {"what": "Head init only needs to be small enough",
   "family": "any init exponent <= -1 in width, or zero init; chosen -1"},
  {"what": "eps for q_norm/k_norm depends on how coherently the heads' gradient contributions add up",
   "family": "width exponent -1/2 at init (independent heads) vs 0 after training (aligned heads); chosen 0 (aligned, worst case)"},
  {"what": "wd for q/k: measured after QK-norm, decay has no direct effect on the output",
   "family": "the criterion is degenerate there; used the pre-norm linear output, which gives lr*wd = Theta(1)"}
 ],
 "assumptions": [
  "Worst-case alignment: updates correlated with their inputs; trained head and output matrices aligned with backprop signals; per-head gain gradients add coherently",
  "Adam behaves sign-like (gradient-scale invariant) because eps is scaled with the gradient",
  "The residual stream stays Theta(1) per coordinate (embedding init Theta(1)); every RMSNorm input has Theta(1) rms",
  "Depth criterion: each block contributes Theta(1/L) per step and at init; the 1/L sits in the branch output matrices since no branch multiplier is allowed",
  "Weight decay balanced as lr*wd*|layer output| ~ one update's effect on that same output in the trained regime",
  "Vocabulary, sequence length, batch size, head dimension and group size are fixed, so the attention logit scale is Theta(1) through QK-norm"
 ]}
```
