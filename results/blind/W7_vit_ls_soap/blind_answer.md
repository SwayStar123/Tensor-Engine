I derived the table from first principles, and the cheap numerical checks match it, with three conflicts to know about up front:

- **Fused qkv with a fixed attention scale.** Keeping attention logits O(1) after training means q, k and v start at about n^{-1/4} per entry rather than Θ(1), which breaks the "no collapse at init" part of criterion 1. Because v shrinks with q and k, `proj` is scaled up to compensate.
- **Trained-state checks.** In the real optimizer with a 10-step eigenbasis refresh, the larger width breaks the task's premise that the gradient stays diagonal in the eigenbasis: the update's spectral norm reached 17–36 at n=512 against about 3 at n=32. The trained-state checks along width only come out flat when I refresh the eigenbasis every step, which is the premise's world.
- **Real rank growth.** With a fresh random batch every step, the update's rank grows with width, which the rank premise forbids.

## (a) Derivation per parameter class

**What the optimizer does under the premises.** In the eigenbasis, G′ is diagonal with r comparable entries (σ, a typical singular value of G), and Adam turns each into roughly ±1. So U ≈ U_G V_Gᵀ: rank r, spectral norm Θ(1). The rank r (20, 16, 4, 5 or 1 uses) does not grow with n or L. One step changes a layer's output by lr·‖x‖/√f_out per coordinate when the update lines up with the input x. So keeping the change Θ(1) needs lr ∝ √(f_out/f_in) times the output's own scale. eps is compared with σ ≈ ‖G‖_F/√r for matrices, and with |g| per entry for Adam vectors. Ranks are fixed, so eps simply tracks the gradient's size.

**Depth.** Each branch is multiplied by γ, so γ is the natural 1/L branch multiplier:
- γ starts at a value ∝ L⁻¹, with lr_γ ∝ L⁻¹, so γ changes by a Θ(1) fraction and each block moves the stream by Θ(1/L).
- Weights inside a block keep depth exponent 0 for init and lr: a Θ(1) feature change inside the block, times γ, gives Θ(1/L) per block and Θ(1) in total.
- Gradients inside a block pick up a factor of γ, so their eps get depth −1. γ's own gradient (stream gradient × branch output) has no γ factor, so its eps has depth 0.

**Attention (`qkv`, fused, fixed 1/√d scale).**
- Training lines q up with k. That comes not only from qkv's own update but from any upstream feature learning, since q's backward signal lies in the span of the keys. Aligned q·k/√d ~ √d·|q||k|, so logits stay O(1) only if q and k are about n^{-1/4}.
- Scaling q and k by d^{-1/4} each turns 1/√d into the μP 1/d. Because q, k and v share one init and one lr, the whole matrix gets init −3/4 and lr −1/4, and q, k, v all sit at about n^{-1/4}.
- I rejected the alternative of keeping q, k, v Θ(1) with lr −1/2. It still lets upstream feature learning blow logits up by √n, and v barely learns.
- v at n^{-1/4} is compensated in `proj`: init −1/4 so its output is Θ(1), and lr +1/4 because its input y has ‖y‖ ~ n^{1/4}. The q, k and v rows of `qkv.bias` all have to move by about n^{-1/4}, so its lr is −1/4.
- σ_qkv ~ ‖δ‖‖x̂‖ ~ L⁻¹n^{-1/4}·n^{1/2} = L⁻¹n^{1/4}. At init the v rows dominate, since the q and k gradients are about n^{-1/2} smaller while attention is uniform; after training they are comparable. The order is the same either way.

**Hidden matrices (`fc1`, `fc2`) and in-block vectors.**
- `fc1` and `fc2`: init std ∝ 1/√fan_in (−1/2), lr 0 because f_out/f_in is a constant. The gradient's σ is ‖dh‖‖x‖ ~ L⁻¹n^{-1/2}·n^{1/2}, so eps is (0, −1).
- In-block biases and LayerNorm weights/biases: Adam moves each coordinate by about lr and the output changes Θ(1), so lr is 0. Gradients are about L⁻¹n⁻¹ per entry, so eps is (−1, −1). The qkv bias is the exception at (−3/4, −1), sized on its v part.

**Embeddings (`patch_embed`, `cls_token`, `pos_embed`).**
- The inputs (48 pixels, one-hot positions, a constant) have fixed size and the outputs are n-wide. Init exponent 0, lr +1/2 (√(f_out/f_in)); `patch_embed.bias` has lr 0.
- The stream gradient is about n⁻¹ per coordinate, so σ ~ n^{-1/2}.
- `patch_embed` sees only patch tokens. Those receive gradient only through the blocks' attention: L random terms of size 1/L at init, about L^{-1/2} in total, versus L coherent terms after training. So `patch_embed`'s eps_init has depth −1/2 and eps_trained depth 0.

**Head.**
- Init −1, the largest init that keeps W₀·Δx O(1) once the features x have moved in a direction lined up with W₀.
- lr −1/2, because a rank-4 update with input ‖x̂‖ ~ √n gives Δlogit ~ lr·√n.
- σ ~ ‖δ‖‖x̂‖ ~ √n, so eps is (+1/2, 0). The final LayerNorm's gradient is W_headᵀδ ~ n⁻¹, so its eps width exponent is −1.

**Weight decay.** By μP construction, after training a layer's output is the same order as one step's update to it divided by lr. So criterion 5, lr·wd·(Px) ~ lr·(Ux), gives wd ∝ 1/lr: **wd exponent = −(lr exponent) for every parameter**, which keeps lr·wd fixed.

**Checks run** (CPU, float64, my own SOAP written to the spec, with base eps set at 1e-4 of the gradient size measured at width 32, depth 1):
1. **Coordinates at init, n = 32/128/512:** q and v ∝ n^{-1/4}, attention logits ∝ n^{-1/2}, proj and fc1 outputs and the stream are flat, output logits fall as n^{-1/2}. ✓
2. **Coordinates at init, L = 1/4/16:** everything is flat. ✓
3. **Step-1 gradient size divided by the predicted eps scale, along width:** flat for all 22 classes. ✓
4. **Same check along depth:** flat for every class except `patch_embed` weight and bias, which fell as about L^{-0.55}. I revised `patch_embed`'s eps_init to depth −1/2 because of this; its trained ratio is flat.
5. **First-step effect of each class on the layer it feeds, along width:** flat (qkv→v goes as n^{-1/4}, as derived). ✓
6. **Trained-state effects along depth:** each block's contribution through ga/gm goes as 1/L, and the total stream change is flat. ✓
7. **Trained-state effects along width:** flat only with the eigenbasis refreshed every step (see the top of this reply).
8. **Decay-to-update effect ratio (wd = −lr):** flat along both axes for every class. ✓

## (b) Assumptions
- SOAP under the stated premises acts as an orthogonalised update with spectral norm Θ(1) and fixed rank.
- Worst-case alignment holds after training: queries with keys, updates with their inputs, and features with the head's weights.
- The depth regime has the branch multiplier at 1/L ("complete" feature learning), with γ carrying it.
- Where one tensor's coordinates have gradients of different sizes, eps is sized on the dominant part.
- The flat-spectrum premise is used literally (σ = ‖G‖_F/√r).
- Criterion 5 is applied literally to LayerNorm gains, which decay toward 0.

## (c) Result

```json
{"axes": ["width", "depth"],
 "knobs": {},
 "params": {
  "patch_embed.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "1/2", "depth": "0"}, "eps_init": {"width": "-1/2", "depth": "-1/2"}, "eps_trained": {"width": "-1/2", "depth": "0"}, "wd": {"width": "-1/2", "depth": "0"}},
  "patch_embed.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1/2"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "cls_token": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "1/2", "depth": "0"}, "eps_init": {"width": "-1/2", "depth": "0"}, "eps_trained": {"width": "-1/2", "depth": "0"}, "wd": {"width": "-1/2", "depth": "0"}},
  "pos_embed": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "1/2", "depth": "0"}, "eps_init": {"width": "-1/2", "depth": "0"}, "eps_trained": {"width": "-1/2", "depth": "0"}, "wd": {"width": "-1/2", "depth": "0"}},
  "blocks.*.norm1.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.norm1.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.attn.qkv.weight": {"init_std": {"width": "-3/4", "depth": "0"}, "lr": {"width": "-1/4", "depth": "0"}, "eps_init": {"width": "1/4", "depth": "-1"}, "eps_trained": {"width": "1/4", "depth": "-1"}, "wd": {"width": "1/4", "depth": "0"}},
  "blocks.*.attn.qkv.bias": {"init_std": "zero", "lr": {"width": "-1/4", "depth": "0"}, "eps_init": {"width": "-3/4", "depth": "-1"}, "eps_trained": {"width": "-3/4", "depth": "-1"}, "wd": {"width": "1/4", "depth": "0"}},
  "blocks.*.attn.proj.weight": {"init_std": {"width": "-1/4", "depth": "0"}, "lr": {"width": "1/4", "depth": "0"}, "eps_init": {"width": "-1/4", "depth": "-1"}, "eps_trained": {"width": "-1/4", "depth": "-1"}, "wd": {"width": "-1/4", "depth": "0"}},
  "blocks.*.attn.proj.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.ls1.gamma": {"init_std": {"width": "0", "depth": "-1"}, "lr": {"width": "0", "depth": "-1"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "1"}},
  "blocks.*.norm2.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.norm2.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mlp.fc1.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "0", "depth": "-1"}, "eps_trained": {"width": "0", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mlp.fc1.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mlp.fc2.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "0", "depth": "-1"}, "eps_trained": {"width": "0", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mlp.fc2.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.ls2.gamma": {"init_std": {"width": "0", "depth": "-1"}, "lr": {"width": "0", "depth": "-1"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "1"}},
  "norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "norm.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "head.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-1/2", "depth": "0"}, "eps_init": {"width": "1/2", "depth": "0"}, "eps_trained": {"width": "1/2", "depth": "0"}, "wd": {"width": "1/2", "depth": "0"}},
  "head.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "0", "depth": "0"}, "eps_trained": {"width": "0", "depth": "0"}, "wd": {"width": "0", "depth": "0"}}
 },
 "open": [
  {"what": "LayerScale vs output-projection rescaling symmetry (ls1.gamma with attn.proj, ls2.gamma with mlp.fc2): forward is gamma*W_out, and SOAP/Adam are scale-free in the gradient", "family": "for any b, c: gamma init and lr exponents (b, c-1), W_out init (prev - b, -c), W_out lr (prev - b, -c), gamma eps (-1 - b, -c), W_out eps (prev + b, prev + c), wd = -lr; picked b = c = 0 (gamma is the 1/L branch multiplier)"},
  {"what": "Fused qkv with fixed 1/sqrt(head_dim): q and k must be about n^-1/4 for O(1) aligned logits, so v is too, breaking 'hidden Theta(1) at init' for q, k, v", "family": "compensate v's n^-1/4 in attn.proj (picked: init -1/4, lr +1/4) or in ls1.gamma (b = 1/4 in the family above). Rejected: qkv init -1/2 / lr -1/2, because upstream feature learning still blows logits up by sqrt(n) and v barely learns"},
  {"what": "head.weight init", "family": "any width exponent <= -1 (including zero init) is stable and maximal; picked -1"},
  {"what": "k-part of attn.qkv.bias", "family": "exactly zero gradient and no forward effect (softmax shift invariance); its lr, eps and wd exponents are arbitrary"},
  {"what": "eps of attn.qkv.bias at init", "family": "the q part's gradient at init (uniform attention) is n^-1/2 below the v part; sized on v (-3/4); sizing on the q part would give eps_init width -5/4"},
  {"what": "eps_init of pos_embed", "family": "the 4 patch-position rows' singular values are L^-1/2 at init (cls row Theta(1)); under the flat-spectrum premise (Frobenius / sqrt(r)) depth 0 (picked); sizing on patch rows gives depth -1/2"}
 ],
 "assumptions": [
  "Under the given premises SOAP's update is about U_G V_G^T: fixed rank r, spectral norm Theta(1); eps is compared with ||G||_F / sqrt(r)",
  "Worst-case alignment after training: q with k (from any learning, not only qkv's own update), updates with their inputs, features with head rows",
  "Depth target is the 1/L-per-block (non-lazy, 'complete') regime; the LayerScale gamma carries the 1/L",
  "Within a tensor whose coordinates have gradients of different sizes, eps is sized on the dominant part",
  "Criterion 5 is applied literally to every tensor, including LayerNorm gains (decay toward 0) and zero-initialised biases; it gives wd exponent = -(lr exponent) everywhere",
  "Base sizes width 32 and depth 1 with fixed rank counts (32 >= 20 uses), so ranks do not change along either axis"
 ]}
```

The check scripts are in `/tmp/claude-0/-home-user/0423b2f5-b0ec-5441-9ed1-fce02f2d700f/scratchpad/`: `check.py` (model and SOAP) and `run.py`, `run2.py`, `run3.py`, `run4.py` (the sweeps).
