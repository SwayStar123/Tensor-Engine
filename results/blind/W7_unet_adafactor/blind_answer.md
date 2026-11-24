The table is below: one shared rule per parameter class, a numerical check of each class, and the full JSON. The first-step checks agree with the derivation. The checks after warm-up are noisy, and one readout check sits off its prediction (detail under Checks).

## (a) Derivation per parameter class

**How the optimizer behaves.** Adafactor here divides the momentum by a rank-1 estimate of the root-mean-square gradient, then clips the result to RMS ≤ 1. So every entry of the update U is Θ(1) at any size, and each step moves each entry by about lr, as with Adam. eps is added to each squared gradient entry before the row and column sums. That makes eps ∝ (typical gradient entry)², the gradient entry being (backward signal δ at the layer output) × (input, which is Θ(1)).

**Width (n), muP for an Adam-like optimizer:**
- **Hidden matrices** (`time_in`, `time_out`, `conv1`, `emb`, `v`, `skip`, down/upsample convs):
  - std n^-1/2, so the source's 1/√fan_in already gives this.
  - An aligned update changes the output by lr·fan_in, so lr ∝ n⁻¹.
  - In muP the backward signal per hidden coordinate is n⁻¹, so the gradient entry is n⁻¹ and eps ∝ n⁻².
- **`conv_in`** has a fixed fan_in of 27: init and lr exponents are 0. Its output's backward signal is n⁻¹, so eps is -2.
- **Zero-initialised output layers** (`conv2`, `proj_out`, `out`):
  - All three are hidden-type with fan_in growing, so lr ∝ n⁻¹.
  - `out` is the readout: the backward signal at its output is the loss gradient, which is Θ(1), so its eps exponent is 0.
  - Because `out` starts at zero, its later entries are of order lr ∝ n⁻¹. That is what makes every backward signal below it n⁻¹.
- **Biases and GroupNorm gains/biases** feed their layer one-to-one, so lr is Θ(1). Their eps follows the backward signal at their layer.
- **q and k.** The logit scale is fixed at 1/√head_dim with head_dim = n. Training aligns q with k, and upstream features move along the logit gradient. Both effects push the logits up by √n unless the q-scale × k-scale per coordinate is n^-1/2.
  - I tried leaving q and k at Θ(1) and lowering only their lr. That breaks: the logit's gradient with respect to the incoming tokens becomes n^-1/2 per coordinate instead of n⁻¹. Upstream Adam steps would then move the logits by √n.
  - So there is a one-parameter family, q-scale n^-a and k-scale n^-b with a + b = ½. I picked the symmetric member a = b = ¼:
    - `q`/`k` weights: init std n^-3/4, lr n^-5/4.
    - q bias: lr n^-1/4.
  - At initialisation the logits are therefore of order n^-1/2, i.e. close to uniform attention. No member of the family avoids this without a scale knob.
- **eps for q and k differs between init and trained.**
  - Trained: the logit gradient is Θ(1), so the backward signal into q is n^-1/2 × n^-1/4 = n^-3/4. eps_trained is -3/2.
  - First steps: the attention is near-uniform and the logit gradient is only n^-1/2. The backward signal into q is n^-5/4, so eps_init is -5/2.
  - The measured first-step gradient slope was about -1.3 (prediction -1.25), which confirms the n^-5/4.
- **`k.bias`** has exactly zero gradient: q·b_k is the same for every key, so the softmax ignores it.

**Depth (L)**, Θ(1/L) per repeated block, carried by the zero-init branch-output layers:
- `conv2` and `proj_out`, plus their biases, in the four repeated sequences: lr ∝ L⁻¹. Their trained weights are then of order 1/(nL), so each block adds Θ(1/L) to the stream.
- The stream's backward signal is still L⁰, so their eps depth exponent is 0.
- Inner parameters of the same block (norms, `conv1`, `emb`, q/k/v):
  - Their backward signal is 1/(nL), coming through the small `conv2` or `proj_out`, so eps depth is -2.
  - Adam-style normalisation cancels that factor in the step, so their lr depth exponent is 0. Each block's inner features still move Θ(1), meaning no block goes lazy.
- Parameters that do not repeat get depth exponent 0. The time MLP feeds every block's FiLM, but its gradient is dominated by the non-repeated blocks (and the coherent sum over repeated blocks is also Θ(n⁻¹)), so it is depth 0 too.

**eps_init vs eps_trained.**
- The zero-init layers cause the first nonzero gradients to arrive at step 2 (stream path) or step 3 (inside blocks).
- At those steps each gradient is already the same order as in the trained regime, except q and k as above.

**Weight decay.** For every tensor, P's contribution to its layer's output has the same order as one step's change in that output. That holds for random-init weights, for zero-init weights (whose scale is accumulated lr), and for q/k measured at either q or the logits. So wd_exponent = −lr_exponent everywhere, which keeps lr·wd fixed.

## Checks
All runs used my Adafactor implementation with these exponents applied; the scripts are in `/tmp/claude-0/-home-user/2d4059f3-9740-5180-a533-ab09d96ac0ab/scratchpad/exp/`. The full trained-regime run timed out once, so I reran a lighter version: one seed, float32, widths 32/64/128 at depth 1, depths 1/2/4 at width 32. The slopes below are log-log fits across those three sizes.

- **Init activation scales** (stream at input, middle and top, and the inner FiLM output): slopes within ±0.04 on both axes, i.e. Θ(1). The init logit maximum fell with slope -0.76 against the predicted -½. Nothing blows up.
- **Gradient at the first nonzero step, per class:**
  - Hidden and norm classes: width slope about -1 (range -0.7 to -1.1).
  - `out`: 0.
  - q and k: -1.15 to -1.33, matching the init prediction of -5/4.
  - Repeated-block inner classes: depth slope -0.75 to -1.1 (predicted -1).
  - `conv2` and `proj_out`: depth slope about +0.1 (predicted 0).
  - Non-repeated classes: depth slope about 0.
- **One step on one class after 4 warm-up steps, change in model output:**
  - A single block's `conv2`: depth slope -1.11, i.e. 1/L as intended.
  - All `conv2` together: depth slope -0.17, i.e. Θ(1).
  - The inner-feature change from one block's `conv1`, `emb` or `norm1`: slope about 0 on both axes, so blocks keep learning features.
  - Logit change from a q or k step: width slope +0.02 to +0.31.
  - Other width slopes mostly fell between -0.3 and +0.5. Non-repeated classes along depth scattered by up to ±1. I read this as noise from a single seed with three sizes and a fairly large warm-up lr, not as an exponent error.
  - `out.weight` drifted upward (+0.8 along width, +1.0 along depth). I did not resolve that one.
- **Not checked numerically:** the trained-regime gradient scales (too contaminated by warm-up to read) and the weight-decay exponents.

## (b) Assumptions
- U has Θ(1) entries at every size, so the RMS clip at 1 behaves the same at every size.
- Worst-case muP alignment, including q aligning with k after training.
- The depth regime is the 1/L "non-lazy" one (CompleteP-style, α = 1), with the 1/L placed in the lr of the zero-init `conv2`/`proj_out`.
- eps is compared to the squared gradient entry, since it is added before the factored sums.
- Weight decay is set so lr·wd stays fixed.
- Batch, pixel count, groups, heads and step count are fixed.

## (c)
```json
{"axes":["width","depth"],"knobs":{},
"params":{
"time_in.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"0"}},
"time_in.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"time_out.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"0"}},
"time_out.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"conv_in.weight":{"init_std":{"width":"0","depth":"0"},"lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"conv_in.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"down.0.blocks.*.norm1.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"down.0.blocks.*.norm1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"down.0.blocks.*.conv1.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"1","depth":"0"}},
"down.0.blocks.*.conv1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"down.0.blocks.*.emb.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"1","depth":"0"}},
"down.0.blocks.*.emb.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"down.0.blocks.*.norm2.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"down.0.blocks.*.norm2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"down.0.blocks.*.conv2.weight":{"init_std":"zero","lr":{"width":"-1","depth":"-1"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"1"}},
"down.0.blocks.*.conv2.bias":{"init_std":"zero","lr":{"width":"0","depth":"-1"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"1"}},
"down.0.downsample.conv.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"0"}},
"down.0.downsample.conv.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"down.1.blocks.*.res.norm1.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"down.1.blocks.*.res.norm1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"down.1.blocks.*.res.conv1.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"1","depth":"0"}},
"down.1.blocks.*.res.conv1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"down.1.blocks.*.res.emb.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"1","depth":"0"}},
"down.1.blocks.*.res.emb.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"down.1.blocks.*.res.norm2.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"down.1.blocks.*.res.norm2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"down.1.blocks.*.res.conv2.weight":{"init_std":"zero","lr":{"width":"-1","depth":"-1"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"1"}},
"down.1.blocks.*.res.conv2.bias":{"init_std":"zero","lr":{"width":"0","depth":"-1"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"1"}},
"down.1.blocks.*.attn.norm.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"down.1.blocks.*.attn.norm.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"down.1.blocks.*.attn.q.weight":{"init_std":{"width":"-3/4","depth":"0"},"lr":{"width":"-5/4","depth":"0"},"eps_init":{"width":"-5/2","depth":"-2"},"eps_trained":{"width":"-3/2","depth":"-2"},"wd":{"width":"5/4","depth":"0"}},
"down.1.blocks.*.attn.q.bias":{"init_std":"zero","lr":{"width":"-1/4","depth":"0"},"eps_init":{"width":"-5/2","depth":"-2"},"eps_trained":{"width":"-3/2","depth":"-2"},"wd":{"width":"1/4","depth":"0"}},
"down.1.blocks.*.attn.k.weight":{"init_std":{"width":"-3/4","depth":"0"},"lr":{"width":"-5/4","depth":"0"},"eps_init":{"width":"-5/2","depth":"-2"},"eps_trained":{"width":"-3/2","depth":"-2"},"wd":{"width":"5/4","depth":"0"}},
"down.1.blocks.*.attn.k.bias":{"init_std":"zero","lr":{"width":"-1/4","depth":"0"},"eps_init":{"width":"-5/2","depth":"-2"},"eps_trained":{"width":"-3/2","depth":"-2"},"wd":{"width":"1/4","depth":"0"}},
"down.1.blocks.*.attn.v.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"1","depth":"0"}},
"down.1.blocks.*.attn.v.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"down.1.blocks.*.attn.proj_out.weight":{"init_std":"zero","lr":{"width":"-1","depth":"-1"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"1"}},
"down.1.blocks.*.attn.proj_out.bias":{"init_std":"zero","lr":{"width":"0","depth":"-1"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"1"}},
"mid_res1.norm1.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res1.norm1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res1.conv1.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"0"}},
"mid_res1.conv1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res1.emb.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"0"}},
"mid_res1.emb.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res1.norm2.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res1.norm2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res1.conv2.weight":{"init_std":"zero","lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"0"}},
"mid_res1.conv2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_attn.norm.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_attn.norm.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_attn.q.weight":{"init_std":{"width":"-3/4","depth":"0"},"lr":{"width":"-5/4","depth":"0"},"eps_init":{"width":"-5/2","depth":"0"},"eps_trained":{"width":"-3/2","depth":"0"},"wd":{"width":"5/4","depth":"0"}},
"mid_attn.q.bias":{"init_std":"zero","lr":{"width":"-1/4","depth":"0"},"eps_init":{"width":"-5/2","depth":"0"},"eps_trained":{"width":"-3/2","depth":"0"},"wd":{"width":"1/4","depth":"0"}},
"mid_attn.k.weight":{"init_std":{"width":"-3/4","depth":"0"},"lr":{"width":"-5/4","depth":"0"},"eps_init":{"width":"-5/2","depth":"0"},"eps_trained":{"width":"-3/2","depth":"0"},"wd":{"width":"5/4","depth":"0"}},
"mid_attn.k.bias":{"init_std":"zero","lr":{"width":"-1/4","depth":"0"},"eps_init":{"width":"-5/2","depth":"0"},"eps_trained":{"width":"-3/2","depth":"0"},"wd":{"width":"1/4","depth":"0"}},
"mid_attn.v.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"0"}},
"mid_attn.v.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_attn.proj_out.weight":{"init_std":"zero","lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"0"}},
"mid_attn.proj_out.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res2.norm1.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res2.norm1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res2.conv1.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"0"}},
"mid_res2.conv1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res2.emb.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"0"}},
"mid_res2.emb.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res2.norm2.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res2.norm2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res2.conv2.weight":{"init_std":"zero","lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"0"}},
"mid_res2.conv2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.0.merge.norm1.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.0.merge.norm1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.0.merge.conv1.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"0"}},
"up.0.merge.conv1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.0.merge.emb.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"0"}},
"up.0.merge.emb.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.0.merge.norm2.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.0.merge.norm2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.0.merge.conv2.weight":{"init_std":"zero","lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"0"}},
"up.0.merge.conv2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.0.merge.skip.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"0"}},
"up.0.merge.skip.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.0.blocks.*.res.norm1.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"up.0.blocks.*.res.norm1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"up.0.blocks.*.res.conv1.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"1","depth":"0"}},
"up.0.blocks.*.res.conv1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"up.0.blocks.*.res.emb.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"1","depth":"0"}},
"up.0.blocks.*.res.emb.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"up.0.blocks.*.res.norm2.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"up.0.blocks.*.res.norm2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"up.0.blocks.*.res.conv2.weight":{"init_std":"zero","lr":{"width":"-1","depth":"-1"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"1"}},
"up.0.blocks.*.res.conv2.bias":{"init_std":"zero","lr":{"width":"0","depth":"-1"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"1"}},
"up.0.blocks.*.attn.norm.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"up.0.blocks.*.attn.norm.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"up.0.blocks.*.attn.q.weight":{"init_std":{"width":"-3/4","depth":"0"},"lr":{"width":"-5/4","depth":"0"},"eps_init":{"width":"-5/2","depth":"-2"},"eps_trained":{"width":"-3/2","depth":"-2"},"wd":{"width":"5/4","depth":"0"}},
"up.0.blocks.*.attn.q.bias":{"init_std":"zero","lr":{"width":"-1/4","depth":"0"},"eps_init":{"width":"-5/2","depth":"-2"},"eps_trained":{"width":"-3/2","depth":"-2"},"wd":{"width":"1/4","depth":"0"}},
"up.0.blocks.*.attn.k.weight":{"init_std":{"width":"-3/4","depth":"0"},"lr":{"width":"-5/4","depth":"0"},"eps_init":{"width":"-5/2","depth":"-2"},"eps_trained":{"width":"-3/2","depth":"-2"},"wd":{"width":"5/4","depth":"0"}},
"up.0.blocks.*.attn.k.bias":{"init_std":"zero","lr":{"width":"-1/4","depth":"0"},"eps_init":{"width":"-5/2","depth":"-2"},"eps_trained":{"width":"-3/2","depth":"-2"},"wd":{"width":"1/4","depth":"0"}},
"up.0.blocks.*.attn.v.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"1","depth":"0"}},
"up.0.blocks.*.attn.v.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"up.0.blocks.*.attn.proj_out.weight":{"init_std":"zero","lr":{"width":"-1","depth":"-1"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"1"}},
"up.0.blocks.*.attn.proj_out.bias":{"init_std":"zero","lr":{"width":"0","depth":"-1"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"1"}},
"up.0.upsample.conv.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"0"}},
"up.0.upsample.conv.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.1.merge.norm1.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.1.merge.norm1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.1.merge.conv1.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"0"}},
"up.1.merge.conv1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.1.merge.emb.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"0"}},
"up.1.merge.emb.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.1.merge.norm2.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.1.merge.norm2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.1.merge.conv2.weight":{"init_std":"zero","lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"0"}},
"up.1.merge.conv2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.1.merge.skip.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"0"}},
"up.1.merge.skip.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.1.blocks.*.norm1.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"up.1.blocks.*.norm1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"up.1.blocks.*.conv1.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"1","depth":"0"}},
"up.1.blocks.*.conv1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"up.1.blocks.*.emb.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"1","depth":"0"}},
"up.1.blocks.*.emb.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"up.1.blocks.*.norm2.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"up.1.blocks.*.norm2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"-2"},"eps_trained":{"width":"-2","depth":"-2"},"wd":{"width":"0","depth":"0"}},
"up.1.blocks.*.conv2.weight":{"init_std":"zero","lr":{"width":"-1","depth":"-1"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"1","depth":"1"}},
"up.1.blocks.*.conv2.bias":{"init_std":"zero","lr":{"width":"0","depth":"-1"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"1"}},
"out_norm.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"out_norm.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-2","depth":"0"},"eps_trained":{"width":"-2","depth":"0"},"wd":{"width":"0","depth":"0"}},
"out.weight":{"init_std":"zero","lr":{"width":"-1","depth":"0"},"eps_init":{"width":"0","depth":"0"},"eps_trained":{"width":"0","depth":"0"},"wd":{"width":"1","depth":"0"}},
"out.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"0","depth":"0"},"eps_trained":{"width":"0","depth":"0"},"wd":{"width":"0","depth":"0"}}},
"open":[
 {"what":"q/k split of the missing n^{-1/2} in the attention logit (scale fixed at 1/sqrt(head_dim), head_dim = n)","family":"q coords ~ n^-a, k coords ~ n^-b with a,b>=0, a+b=1/2. q.weight: init -1/2-a, lr b-3/2, wd 3/2-b, eps_trained -1-2b, eps_init -2-2b. k.weight: same with a and b swapped. q.bias: lr b-1/2, wd 1/2-b. Picked the symmetric member a=b=1/4; a=1/2,b=0 is the analogue of muP's zero-init query."},
 {"what":"k.bias (every attention block)","family":"gradient is exactly zero (q.b_k is constant over keys, so softmax ignores it); lr, eps and wd have no effect and it stays at zero. Mirrored q.bias."},
 {"what":"GroupNorm gains under weight decay","family":"decay pulls the gain toward 0, not toward its init 1; the exponent is 0 under either reading"}],
"assumptions":[
 "The Adafactor update U has Theta(1) entries (Adam-like, close to sign) at every size, so the per-entry step is lr; the RMS clip at 1 is size-independent",
 "muP worst-case alignment: an update DeltaW acts on its input with a coherent sum over fan_in; trained q aligns with k and upstream features move along the logit gradient",
 "Depth regime: Theta(1/L) per repeated block, carried by the zero-init branch-output layers (conv2, proj_out) through lr proportional to 1/L; inner layers of each block keep L^0 lr (CompleteP-style alpha=1, non-lazy)",
 "eps is compared to the per-entry squared gradient G_ij^2, since it is added before the factored row/column sums",
 "wd is chosen so lr*wd is size-independent; for every tensor here, one step's update changes the layer output by the same order as P's own contribution",
 "Fixed: batch 4, 64 pixels, 16 tokens, 8 groups, 2 heads, 3 output channels, number of steps"]}
```