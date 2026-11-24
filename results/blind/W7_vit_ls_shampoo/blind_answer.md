I derived the full table. Every exponent I could check cheaply on CPU (init scales, one-step effects, gradient scales at init, and stability after 30 trained steps) matches it. Two exponents I could not confirm, and one stability problem stays open: with the attention scale fixed at 1/√d, updates to upstream parameters slowly grow the attention logits as width grows.

**Checks run (scripts in `/tmp/claude-0/-home-user/f31d295a-263a-54f7-92ce-59873307286c/scratchpad/`):**
- **Init scales**, widths 64/256/1024 and depths 1/4/16: stream, q/k/v, attention logits and the normalised hidden all have slope ≈0. Each block's branch has slope −1 in depth. Output logits have slope −½ in width (head std ∝ 1/n, so they shrink, which is allowed).
- **One optimizer step per parameter at init**, same sizes:
  - Every parameter changes the output it feeds by Θ(1) in width.
  - `ls*.gamma` changes the stream by Θ(1/L), and the internal weights don't shrink with depth.
  - `qkv` moves the attention logits by Θ(1) but `v` only by n^-½ (slope −0.5), as intended.
  - A step on all parameters together changes the output by Θ(1).
- **Gradient scales at init**, 4 seeds: they match eps_init in every cell. This check also caught something I had missed: the patch-token stream gradient scales as L^-½ at init. I revised `patch_embed`'s eps_init and set `pos_embed`'s eps_init from the same effect.
- **30 steps of the real Shampoo/Adam optimizer** at widths 64/256/512 and depths 1/4/16: attention logits, output logits and stream stay flat in width and depth. The qkv gradient Gram's slope rises from 0 at init to 0.48, then 0.86, heading toward the +1 predicted for eps_trained.
- **Logit drift from upstream updates**: one step on `patch_embed`, `proj`, `fc2` or `norm1` moves the next block's attention logits with slopes of 0.1 to 0.37 in width, rising with width. This is the open problem below.

## (a) Derivation

**What the optimizer does.** With the flat-spectrum and diagonal premises, Shampoo with inverse fourth roots and small eps gives U = P_L G P_R = Σ uᵢvᵢᵀ. That is a rank-r partial isometry: spectral norm 1, the same whatever the gradient's scale. So for each matrix, lr *is* the spectral size of the update. The μP spectral condition is then lr ∝ √(f_out/f_in), and for Shampoo depth only enters through eps. eps is added to the eigenvalues of the Gram statistics, so eps ∝ σ², where σ is a typical singular value of the gradient. Adam's first steps are sign-like, so its eps ∝ the RMS gradient coordinate.

**Forward pass.** Stream coordinates are Θ(1). The stream's backward signal has coordinates ~1/n (head entries ~1/n). Each branch is multiplied by γ ~ 1/L, which is the CompleteP-style 1/L multiplier.

**Embeddings** (`patch_embed`, `cls_token`, `pos_embed`):
- init std n⁰, since the input dimension (48, 1 or one-hot) is fixed.
- lr ∝ √n: the spectral condition with f_in fixed.
- σ² ∝ 1/n.
- In depth, the patch tokens get gradient only through attention, so the per-block contributions add incoherently at init (σ ∝ L^-½) and coherently once trained (σ ∝ L⁰). Hence `patch_embed.weight` and `pos_embed` eps_init depth −1 → eps_trained 0, and `patch_embed.bias` −½ → 0.
- wd ∝ |Uh|/|Wh| ∝ 1/‖W‖ = n^-½.

**Hidden matrices** (`proj`, `fc1`, `fc2`):
- init n^-½; lr n⁰L⁰. Because Shampoo normalises the update, each block keeps learning features (non-lazy).
- The 1/L comes from γ.
- The gradient carries a factor γ, so σ ~ 1/L and eps ∝ L⁻² n⁰.
- wd n⁰.

**`qkv`** (the key constraint):
- Logits = q·k/√(n/2), and the scale is fixed.
- init must be n^-½: q, k and v must stay Θ(1) with no collapse, and random q·k/√d is then Θ(1).
- After an update, Δq aligns with k, so the logits move by √n·lr. Stability forces lr ∝ n^-½.
- The fused matrix shares one L/R pair, and the row-slice premise makes the q, k and v slices move together. So v is forced to learn at n^-½: that is the most stability allows.
- eps: at init, ∂L/∂logit ~ 1/(L√n) (dy and v are uncorrelated), so σ² ~ L⁻². Once trained, ∂L/∂logit ~ 1/L, so the q/k slices give σ² ~ n/L².
- `qkv.bias` follows the same lr through its q slice. Its Adam eps goes from n⁻¹L⁻¹ at init to n^-½L⁻¹ trained.
- `norm1` gains and biases inherit that q route: eps −1 at init, −½ trained.
- The k-bias gets exactly zero gradient, because a per-query constant cancels in the softmax.

**LayerScale `γ`:**
- Constant init ∝ L⁻¹. That is how each block contributes Θ(1/L).
- Adam lr ∝ L⁻¹, so the relative change per step is Θ(1).
- The gradient (g_x · f) is ~1/n, so eps n⁻¹L⁰.
- Decay balance gives wd ∝ 1/γ ∝ L.

**LayerNorm gains/biases and other biases (Adam):**
- lr n⁰L⁰.
- eps tracks the gradient coordinate: n⁻¹ for the final norm, n⁻¹L⁻¹ inside the blocks.

**Head:**
- init n⁻¹ (the spectral condition, needed because Δh aligns with W₀).
- lr n^-½.
- σ² ∝ n.
- wd n^½: the logits are Θ(1), so 1/‖W‖ ∝ √n.

**Weight decay for zero-initialised parameters.** Read as lr·wd·|P| ≈ lr·|U| in output units. For a parameter that starts at zero, its trained size is ~lr, so wd ∝ 1/lr: n^½ for `qkv.bias`, n⁰ for the other biases.

## (b) Assumptions
- The backward signal in the stream stays at the μP scale (~1/n per coordinate).
- Logit stability is bounded per parameter, through Δq·k. The drift check showed that upstream updates aligned with W_qᵀk still raise the logits slowly, heading toward √n. With the 1/√d scale fixed and q/k/v sharing one init, nothing in the allowed parameters removes that without collapsing q, k and v at init. I list it under "open".
- Where the q and v slices disagree, eps is sized to the dominant q/k slice.
- `init_std` for `ls*.gamma` gives the exponents of the constant's value, since the case lets LAYERSCALE_INIT scale. The schema's "const" wouldn't carry that.
- Two cells are derived but not confirmed. qkv's eps_trained = +1 is only trending there (slopes 0.48, then 0.86). The trained depth exponent 0 for `patch_embed` and `pos_embed` did not show up after 30 steps; it still read ≈ −1.

```json
{"axes": ["width", "depth"],
 "knobs": {},
 "params": {
  "patch_embed.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "1/2", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "-1/2", "depth": "0"}},
  "patch_embed.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1/2"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "cls_token": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "1/2", "depth": "0"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "-1/2", "depth": "0"}},
  "pos_embed": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "1/2", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "-1/2", "depth": "0"}},
  "blocks.*.norm1.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1/2", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.norm1.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1/2", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.attn.qkv.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1/2", "depth": "0"}, "eps_init": {"width": "0", "depth": "-2"}, "eps_trained": {"width": "1", "depth": "-2"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.attn.qkv.bias": {"init_std": "zero", "lr": {"width": "-1/2", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1/2", "depth": "-1"}, "wd": {"width": "1/2", "depth": "0"}},
  "blocks.*.attn.proj.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "0", "depth": "-2"}, "eps_trained": {"width": "0", "depth": "-2"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.attn.proj.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.ls1.gamma": {"init_std": {"width": "0", "depth": "-1"}, "lr": {"width": "0", "depth": "-1"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "1"}},
  "blocks.*.norm2.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.norm2.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mlp.fc1.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "0", "depth": "-2"}, "eps_trained": {"width": "0", "depth": "-2"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mlp.fc1.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mlp.fc2.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "0", "depth": "-2"}, "eps_trained": {"width": "0", "depth": "-2"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mlp.fc2.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.ls2.gamma": {"init_std": {"width": "0", "depth": "-1"}, "lr": {"width": "0", "depth": "-1"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "1"}},
  "norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "norm.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "head.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-1/2", "depth": "0"}, "eps_init": {"width": "1", "depth": "0"}, "eps_trained": {"width": "1", "depth": "0"}, "wd": {"width": "1/2", "depth": "0"}},
  "head.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "0", "depth": "0"}, "eps_trained": {"width": "0", "depth": "0"}, "wd": {"width": "0", "depth": "0"}}
 },
 "open": [
  {"what": "LayerScale vs branch-output weights symmetry: gamma*(W y + b) is invariant under gamma->c*gamma, (W,b)->(W,b)/c, and Shampoo/Adam are scale-equivariant, so the 1/L (and any width factor) can sit in gamma or in proj/fc2 (+their biases)", "family": "gamma init & lr x n^b L^(a), gamma eps x n^(-b) L^(-a), gamma wd x n^(-b) L^(-a); proj/fc2 init & lr x n^(-b) L^(-a), Shampoo eps x n^(2b) L^(2a), bias lr x n^(-b) L^(-a), bias eps x n^(b) L^(a), wd x n^(b) L^(a); picked a=b=0 (gamma carries 1/L, weights plain muP)"},
  {"what": "LayerNorm gain/bias vs the following matrix (norm1/qkv, norm2/fc1, norm/head): same reparametrisation symmetry", "family": "pinned by keeping LN init at 1/0 (not a listed scalable base)"},
  {"what": "k-slice of blocks.*.attn.qkv.bias has exactly zero gradient (a per-query constant cancels in the softmax); it stays at its zero init", "family": "its lr/eps/wd are irrelevant; it shares the tensor's values"},
  {"what": "eps for fused qkv (weight & bias) in the trained regime: the q/k slices' gradient is ~sqrt(n) larger than the v slice, contrary to the comparable-slices premise", "family": "eps_trained width in [0,1] for qkv.weight, [-1,-1/2] for qkv.bias; picked the dominant q/k slice (1, -1/2)"},
  {"what": "pos_embed eps_init in depth: the cls row's singular value is ~L^0 at init, the 4 patch rows' ~L^(-1/2)", "family": "depth exponent in [-1,0]; picked -1 so the patch directions stay above eps"},
  {"what": "wd reading for qkv (output coordinates vs attention logits) and for zero-initialised parameters (trained size ~ lr)", "family": "qkv.weight wd width 0 (output-coordinate reading) or +1/2 (logit reading); zero-init params wd ~ 1/lr"},
  {"what": "With the attention scale fixed at 1/sqrt(head_dim) and q/k/v sharing one init, upstream feature updates aligned with W_q^T k still move attention logits with a slowly growing width slope (measured 0.1-0.37); no allowed parameter scaling removes this without collapsing q/k/v at init", "family": "accepted per-parameter reading: qkv lr n^(-1/2); a fully worst-case reading would also slow every upstream parameter"},
  {"what": "head init: any std <= n^(-1) is stable", "family": "init exponent <= -1; picked -1 (spectral condition)"}
 ],
 "assumptions": [
  "Shampoo update = rank-r partial isometry (flat spectrum, signal-dominated, eps below the gradient's eigenvalues), so matrix lr = spectral size of the update; mu-P spectral condition lr ~ sqrt(f_out/f_in)",
  "Shampoo eps ~ typical sigma^2 of the gradient; Adam eps ~ RMS gradient coordinate; Adam's early steps are sign-like",
  "Depth: CompleteP-style 1/L branch multiplier carried by LayerScale (gamma init ~1/L, Adam lr ~1/L); internal weights keep L^0 lr so blocks stay non-lazy",
  "Stream backward signal ~1/n per coordinate (head entries ~1/n); patch-token gradients add incoherently over blocks at init (L^(-1/2)) and coherently once trained (L^0)",
  "Attention logit stability bounded per parameter through Delta q . k (aligned), giving shared qkv lr ~ n^(-1/2); trained dL/dlogit ~ 1/L, at init ~ 1/(L sqrt n)",
  "Row-slice premise: the q, k, v slices of fused qkv updates move at the same scale",
  "Weight decay: lr*wd*|W h| ~ lr*|U h| in output units in the trained regime (wd ~ 1/effective spectral norm of W); zero-initialised parameters take their trained size ~ lr",
  "init_std of ls*.gamma reports the scaling exponent of the constant init value (LAYERSCALE_INIT scales by the case)"
 ]}
```
