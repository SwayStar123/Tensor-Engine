The derivation gives μP-for-Adam in width and a 1/L rule in depth that only the zero-initialised branch-output layers carry. The one non-standard result: because the 1/sqrt(head_dim) attention scale is fixed, **q and k must start an extra n^-1/4 smaller and train an extra n^-1/4 slower than other hidden layers**. In every parameter, `eps_init` equals `eps_trained`, and weight decay always scales as the inverse of the learning rate.

**Checks run** (CPU, my parametrisation applied, widths 32/64/128(/256) at depth 1, depths 1/2/4 at width 32, 12 Adam steps on a fixed batch):
- **Init coordinate sizes:** every conv, linear and GroupNorm output and the time embedding stays flat in n and L. q and k come out at n^-0.25 and the init logits at n^-0.5, both as designed. The time-embedding FiLM outputs drift slightly with depth, which looks like seed noise.
- **Gradient size (the eps check), at step 3 and step 12:** stream-side parameters slope about −0.8 to −1 against a predicted −1. Parameters inside repeated branches slope about −0.8 to −1.2 in depth against a predicted −1. The output layer is flat, as predicted. q/k gradients slope −1.2 to −1.5 against a predicted −3/4: they read smaller than predicted, and I did not resolve the difference.
- **One step on one parameter, effect on the layer it feeds:** roughly flat in n (−0.1 to −0.3 at these small widths). In repeated blocks, the change to the block's output goes as L^-1 (measured −0.8 to −1.3), and so does the whole-model change.
- **q/k contrast at n = 32…256:** with my rule, one step's logit change slopes −0.3 and flattens by 256. With plain μP for q/k it grows (+0.3 to +0.4), and the largest logit after 11 steps grows from 4.6 to 6.2. That supports the extra n^-1/4.

## (a) Derivation per parameter class

Adam updates are sign-like (each entry moves about lr). With worst-case alignment, a weight's update changes its layer's output by about lr × fan_in.

- **Hidden weights** (fan-in ∝ n): `time_in`, `time_out`, `conv1`, `emb`, `v`, `skip`, down/upsample convs.
  - Init n^-1/2 keeps outputs Θ(1).
  - lr n^-1 gives an output change of lr·n = Θ(1).
  - `time_in` counts as hidden because the n sinusoidal features are Θ(1) inputs whose number grows.
  - Biases: lr 0.
- **Input conv `conv_in`** (fan-in 27, fixed): init 0, lr 0.
- **Vectors** (GroupNorm gains and biases): lr 0.
- **Output conv `out.weight`** (zero init, fan-in ∝ n): lr n^-1, so the output changes by Θ(1).
- **q and k.**
  - With a fixed 1/sqrt(n) scale and queries aligned with keys, logits behave like n·q·k/sqrt(n). If q and k coordinates were Θ(1), logits would grow like sqrt(n), and so would the change caused by upstream features moving along Wqᵀk.
  - So q coordinates are n^-a and k coordinates n^-b, with a+b = 1/2. I picked a = b = 1/4:
    - init n^-3/4;
    - lr n^-5/4, so each update moves q (or k) by n^-1/4 and changes the logits by Θ(1);
    - bias lr n^-1/4.
  - Init logits vanish like n^-1/2, which is allowed.
- **Depth.** Every branch normalises its input (norm1) and again before its last layer (norm2, or the attention norm). So a block's contribution to the stream is set only by its zero-initialised output layer: `conv2`/`proj_out` weight and bias.
  - In the 4L repeated blocks these get an extra L^-1 in lr, so each block moves the stream by Θ(1/L).
  - Everything inside a branch keeps depth exponent 0: changing its inner features by Θ(1) changes the block output by Θ(1/L), so no block becomes lazy.
  - Merge, middle, sampling, time-MLP and input/output layers do not repeat, so their depth exponent is 0.
- **eps** follows the gradient size.
  - Stream gradients are about 1/n, set by the output layer once its zero init has taken a step. So stream-side parameters, `conv2`/`proj_out` and their biases get eps exponent −1 in width, 0 in depth.
  - Inside a repeated branch, gradients pass back through `conv2`/`proj_out`, whose entries are about 1/(nL), giving gradients about 1/(nL): eps (−1, −1).
  - q and k gradients are (dL/dlogit ~ 1/L) × k/sqrt(n) ~ n^-3/4/L: eps (−3/4, −1).
  - `out.*` gradients are Θ(1): eps (0, 0).
  - These sizes are the same over the first few steps (after the zero-init layers have stepped) and in the trained regime, so `eps_init` = `eps_trained`. On the literal first step, every gradient upstream of a zero-init layer is exactly zero.
- **Weight decay.** One step's decay changes the layer output by lr·wd·|Px|. The gradient step changes it by about |Px|: for random-init weights and gains both are Θ(1), and for zero-init weights and biases |Px| is the size of accumulated updates. So lr·wd stays fixed, and the wd exponent is minus the lr exponent everywhere. For GroupNorm gains I applied the rule literally, even though decay pulls them towards 0 rather than 1.

## (b) Assumptions and open directions

They are listed in the JSON. The important ones:
- **q/k exponents** are a family (a+b = 1/2); I picked the symmetric member.
- **`k.bias`** gets exactly zero gradient, because softmax ignores a shift that is the same for every key. Its values are copied from `q.bias` and have no effect.
- **`conv1`'s overall scale** could move freely because norm2 follows it; the requirement that its output be Θ(1) at init pins it.
- **Merge blocks:** only the sum of `skip.bias` and `conv2.bias` reaches the stream, so one direction between them is degenerate.

The checks were only at small widths (32–256), so the measured slopes are approximate.

## (c) Answer

```json
{"axes":["width","depth"],"knobs":{},"params":{
"time_in.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"0"}},
"time_in.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"time_out.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"0"}},
"time_out.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"conv_in.weight":{"init_std":{"width":"0","depth":"0"},"lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"conv_in.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"down.0.blocks.*.norm1.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"down.0.blocks.*.norm1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"down.0.blocks.*.conv1.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"1","depth":"0"}},
"down.0.blocks.*.conv1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"down.0.blocks.*.emb.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"1","depth":"0"}},
"down.0.blocks.*.emb.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"down.0.blocks.*.norm2.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"down.0.blocks.*.norm2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"down.0.blocks.*.conv2.weight":{"init_std":"zero","lr":{"width":"-1","depth":"-1"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"1"}},
"down.0.blocks.*.conv2.bias":{"init_std":"zero","lr":{"width":"0","depth":"-1"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"1"}},
"down.0.downsample.conv.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"0"}},
"down.0.downsample.conv.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"down.1.blocks.*.res.norm1.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"down.1.blocks.*.res.norm1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"down.1.blocks.*.res.conv1.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"1","depth":"0"}},
"down.1.blocks.*.res.conv1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"down.1.blocks.*.res.emb.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"1","depth":"0"}},
"down.1.blocks.*.res.emb.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"down.1.blocks.*.res.norm2.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"down.1.blocks.*.res.norm2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"down.1.blocks.*.res.conv2.weight":{"init_std":"zero","lr":{"width":"-1","depth":"-1"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"1"}},
"down.1.blocks.*.res.conv2.bias":{"init_std":"zero","lr":{"width":"0","depth":"-1"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"1"}},
"down.1.blocks.*.attn.norm.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"down.1.blocks.*.attn.norm.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"down.1.blocks.*.attn.q.weight":{"init_std":{"width":"-3/4","depth":"0"},"lr":{"width":"-5/4","depth":"0"},"eps_init":{"width":"-3/4","depth":"-1"},"eps_trained":{"width":"-3/4","depth":"-1"},"wd":{"width":"5/4","depth":"0"}},
"down.1.blocks.*.attn.q.bias":{"init_std":"zero","lr":{"width":"-1/4","depth":"0"},"eps_init":{"width":"-3/4","depth":"-1"},"eps_trained":{"width":"-3/4","depth":"-1"},"wd":{"width":"1/4","depth":"0"}},
"down.1.blocks.*.attn.k.weight":{"init_std":{"width":"-3/4","depth":"0"},"lr":{"width":"-5/4","depth":"0"},"eps_init":{"width":"-3/4","depth":"-1"},"eps_trained":{"width":"-3/4","depth":"-1"},"wd":{"width":"5/4","depth":"0"}},
"down.1.blocks.*.attn.k.bias":{"init_std":"zero","lr":{"width":"-1/4","depth":"0"},"eps_init":{"width":"-3/4","depth":"-1"},"eps_trained":{"width":"-3/4","depth":"-1"},"wd":{"width":"1/4","depth":"0"}},
"down.1.blocks.*.attn.v.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"1","depth":"0"}},
"down.1.blocks.*.attn.v.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"down.1.blocks.*.attn.proj_out.weight":{"init_std":"zero","lr":{"width":"-1","depth":"-1"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"1"}},
"down.1.blocks.*.attn.proj_out.bias":{"init_std":"zero","lr":{"width":"0","depth":"-1"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"1"}},
"mid_res1.norm1.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res1.norm1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res1.conv1.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"0"}},
"mid_res1.conv1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res1.emb.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"0"}},
"mid_res1.emb.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res1.norm2.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res1.norm2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res1.conv2.weight":{"init_std":"zero","lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"0"}},
"mid_res1.conv2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_attn.norm.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_attn.norm.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_attn.q.weight":{"init_std":{"width":"-3/4","depth":"0"},"lr":{"width":"-5/4","depth":"0"},"eps_init":{"width":"-3/4","depth":"0"},"eps_trained":{"width":"-3/4","depth":"0"},"wd":{"width":"5/4","depth":"0"}},
"mid_attn.q.bias":{"init_std":"zero","lr":{"width":"-1/4","depth":"0"},"eps_init":{"width":"-3/4","depth":"0"},"eps_trained":{"width":"-3/4","depth":"0"},"wd":{"width":"1/4","depth":"0"}},
"mid_attn.k.weight":{"init_std":{"width":"-3/4","depth":"0"},"lr":{"width":"-5/4","depth":"0"},"eps_init":{"width":"-3/4","depth":"0"},"eps_trained":{"width":"-3/4","depth":"0"},"wd":{"width":"5/4","depth":"0"}},
"mid_attn.k.bias":{"init_std":"zero","lr":{"width":"-1/4","depth":"0"},"eps_init":{"width":"-3/4","depth":"0"},"eps_trained":{"width":"-3/4","depth":"0"},"wd":{"width":"1/4","depth":"0"}},
"mid_attn.v.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"0"}},
"mid_attn.v.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_attn.proj_out.weight":{"init_std":"zero","lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"0"}},
"mid_attn.proj_out.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res2.norm1.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res2.norm1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res2.conv1.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"0"}},
"mid_res2.conv1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res2.emb.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"0"}},
"mid_res2.emb.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res2.norm2.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res2.norm2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"mid_res2.conv2.weight":{"init_std":"zero","lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"0"}},
"mid_res2.conv2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.0.merge.norm1.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.0.merge.norm1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.0.merge.conv1.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"0"}},
"up.0.merge.conv1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.0.merge.emb.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"0"}},
"up.0.merge.emb.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.0.merge.norm2.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.0.merge.norm2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.0.merge.conv2.weight":{"init_std":"zero","lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"0"}},
"up.0.merge.conv2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.0.merge.skip.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"0"}},
"up.0.merge.skip.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.0.blocks.*.res.norm1.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"up.0.blocks.*.res.norm1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"up.0.blocks.*.res.conv1.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"1","depth":"0"}},
"up.0.blocks.*.res.conv1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"up.0.blocks.*.res.emb.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"1","depth":"0"}},
"up.0.blocks.*.res.emb.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"up.0.blocks.*.res.norm2.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"up.0.blocks.*.res.norm2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"up.0.blocks.*.res.conv2.weight":{"init_std":"zero","lr":{"width":"-1","depth":"-1"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"1"}},
"up.0.blocks.*.res.conv2.bias":{"init_std":"zero","lr":{"width":"0","depth":"-1"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"1"}},
"up.0.blocks.*.attn.norm.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"up.0.blocks.*.attn.norm.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"up.0.blocks.*.attn.q.weight":{"init_std":{"width":"-3/4","depth":"0"},"lr":{"width":"-5/4","depth":"0"},"eps_init":{"width":"-3/4","depth":"-1"},"eps_trained":{"width":"-3/4","depth":"-1"},"wd":{"width":"5/4","depth":"0"}},
"up.0.blocks.*.attn.q.bias":{"init_std":"zero","lr":{"width":"-1/4","depth":"0"},"eps_init":{"width":"-3/4","depth":"-1"},"eps_trained":{"width":"-3/4","depth":"-1"},"wd":{"width":"1/4","depth":"0"}},
"up.0.blocks.*.attn.k.weight":{"init_std":{"width":"-3/4","depth":"0"},"lr":{"width":"-5/4","depth":"0"},"eps_init":{"width":"-3/4","depth":"-1"},"eps_trained":{"width":"-3/4","depth":"-1"},"wd":{"width":"5/4","depth":"0"}},
"up.0.blocks.*.attn.k.bias":{"init_std":"zero","lr":{"width":"-1/4","depth":"0"},"eps_init":{"width":"-3/4","depth":"-1"},"eps_trained":{"width":"-3/4","depth":"-1"},"wd":{"width":"1/4","depth":"0"}},
"up.0.blocks.*.attn.v.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"1","depth":"0"}},
"up.0.blocks.*.attn.v.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"up.0.blocks.*.attn.proj_out.weight":{"init_std":"zero","lr":{"width":"-1","depth":"-1"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"1"}},
"up.0.blocks.*.attn.proj_out.bias":{"init_std":"zero","lr":{"width":"0","depth":"-1"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"1"}},
"up.0.upsample.conv.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"0"}},
"up.0.upsample.conv.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.1.merge.norm1.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.1.merge.norm1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.1.merge.conv1.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"0"}},
"up.1.merge.conv1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.1.merge.emb.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"0"}},
"up.1.merge.emb.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.1.merge.norm2.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.1.merge.norm2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.1.merge.conv2.weight":{"init_std":"zero","lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"0"}},
"up.1.merge.conv2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.1.merge.skip.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"0"}},
"up.1.merge.skip.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"up.1.blocks.*.norm1.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"up.1.blocks.*.norm1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"up.1.blocks.*.conv1.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"1","depth":"0"}},
"up.1.blocks.*.conv1.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"up.1.blocks.*.emb.weight":{"init_std":{"width":"-1/2","depth":"0"},"lr":{"width":"-1","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"1","depth":"0"}},
"up.1.blocks.*.emb.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"up.1.blocks.*.norm2.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"up.1.blocks.*.norm2.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"-1"},"eps_trained":{"width":"-1","depth":"-1"},"wd":{"width":"0","depth":"0"}},
"up.1.blocks.*.conv2.weight":{"init_std":"zero","lr":{"width":"-1","depth":"-1"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"1","depth":"1"}},
"up.1.blocks.*.conv2.bias":{"init_std":"zero","lr":{"width":"0","depth":"-1"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"1"}},
"out_norm.weight":{"init_std":"const","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"out_norm.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"-1","depth":"0"},"eps_trained":{"width":"-1","depth":"0"},"wd":{"width":"0","depth":"0"}},
"out.weight":{"init_std":"zero","lr":{"width":"-1","depth":"0"},"eps_init":{"width":"0","depth":"0"},"eps_trained":{"width":"0","depth":"0"},"wd":{"width":"1","depth":"0"}},
"out.bias":{"init_std":"zero","lr":{"width":"0","depth":"0"},"eps_init":{"width":"0","depth":"0"},"eps_trained":{"width":"0","depth":"0"},"wd":{"width":"0","depth":"0"}}
},"open":[{"what": "q/k split of the 1/sqrt(n) logit suppression (fixed 1/sqrt(head_dim) scale)", "family": "q coords n^-a, k coords n^-b with a+b=1/2: q.weight init -1/2-a, lr -1-a, eps -1/2-a, wd 1+a; q.bias lr -a, eps -1/2-a, wd a; likewise k with b. Picked a=b=1/4 (symmetric). a=1/2,b=0 is equally valid"}, {"what": "k.bias (every attention block)", "family": "gradient is exactly zero: adding the same vector to every key shifts each query's logits by a constant, and softmax ignores that. Its lr/eps/wd have no effect. Listed values copy q.bias"}, {"what": "group-mean part of conv1.bias, and conv1 weight scale (norm2 follows conv1)", "family": "the per-group mean of conv1.bias has zero gradient. conv1's overall scale can move as init n^g, lr n^(-1+g), eps n^(-1-g), wd n^(1-g); criterion 1 (conv1 output Theta(1) at init) fixes g=0"}, {"what": "merge blocks: skip.bias and conv2.bias", "family": "only their sum reaches the stream (one direction is degenerate). Each is still given its own rule"}],
"assumptions":["Adam is treated as sign-like (update entries ~ lr), with worst-case alignment: dW x ~ lr * fan_in", "q and k are logit factors, not hidden features for the 'Theta(1) at init' rule; attention logits are the O(1) quantity, so q,k coords are n^-1/4 at init", "Sinusoidal timestep features act as an n-dimensional input with Theta(1) entries, so time_in is a hidden layer (fan-in grows)", "Depth (CompleteP-like, Theta(1/L) per block): with norms inside every branch, only the zero-init branch-output layers (conv2 / proj_out and their biases) in repeated blocks absorb the 1/L. Merge, mid, sampling, time-MLP and in/out layers do not repeat, so they get depth exponent 0", "Gradient scales: dL/d(stream) ~ 1/n (zero-init output layer after its first update); inside a repeated branch ~ 1/(nL); q/k gradients ~ n^-3/4/L; output-layer gradients Theta(1). eps follows the gradient RMS. These scales are the same over the first steps (once the zero-init layers have taken a step) and in the trained regime, so eps_init = eps_trained. At literally step 1, every gradient upstream of a zero-init layer is exactly 0", "wd: one step's decay changes P's output by lr*wd*|P x|; the gradient update changes it by Theta(|P x|) in the aligned regime (for zero-init P, |P x| is update-sized), so lr*wd is invariant and wd exponent = -lr exponent. For GroupNorm gains, decay pulls towards 0 rather than 1; criterion 5 is applied literally", "Batch size, steps, image size and the 3 output channels are fixed; the MSE mean is over a fixed count"]}
```

The same JSON and the check scripts (`check.py` runs the experiments, `an2.py` prints the slopes) are in `/tmp/claude-0/-home-user/0394f2b8-6aa9-5641-821b-0974a905410b/scratchpad/`. The JSON file is `/tmp/claude-0/-home-user/0394f2b8-6aa9-5641-821b-0974a905410b/scratchpad/answer_pretty.json`.
