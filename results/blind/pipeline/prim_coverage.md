# Primitive coverage of the blind probes (P170-P179, base-blind4 = 9ca8e43e5)

Every class in `tensor_engine/primitives/` (43, all registered in `PRIMITIVES`, `primitives/__init__.py:54`), the
plain-torch idiom the frontend maps to it, and the probe case (`cases_prim.py`, models `models/prim_<group>.py`).
`frontend.py` lines are `D:/wt/base-blind4/tensor_engine/frontend.py`; `(traced fn)` means the frontend reaches the
primitive only through a torch-level function (`Primitive.traced`, autowrapped leaf, `frontend.py:4871-4873`): the
original calls it (`prim_originals.py`), the standalone copy inlines its body. Gather / identity-type classes (marked
"structural") pass scales through and are covered incidentally.

| # | Primitive (class) | Idiom -> frontend path | Probe case(s) | Not covered here |
|---|---|---|---|---|
| **Linear family** |||||
| 1 | Linear `linear.py:167` | `nn.Linear` -> `linear_module` 4179 -> `param_linear` 4708; `nn.Embedding` 4147; `F.linear` 5014; `nn.ConvNd` (groups 1) 4202 -> `g.conv` 4221 | prim-linear-linear (a, b); every probe's `tok`/`out`; vision stems / `a` / `b` (conv) | tied / free-multiplier uses |
| 2 | Bias `bias.py:45` | `nn.Linear(bias=True)` 4188 -> `param_bias` 4841; `x + nn.Parameter` -> `add_param` 5583 (g.bias 5601) | prim-linear-linear (`b.bias`); LayerNorm bias (prim-norm-layernorm); conv biases (vision) | |
| 3 | Gain `gain.py:28` | `x * nn.Parameter` -> `multiply` 6070-6099 (g.gain 6088); BatchNorm eval 4339 | prim-affine-gain | BatchNorm eval affine |
| 4 | Scale `scale.py:38` | `x * c` (python number, per-build literal -> fixed Mono factor) -> `multiply` 6109-6139; fused into a preceding output-factor op (linear, contract, scale, ...) 6133; `neg` 4914; `multiplier()` 4864 | prim-affine-scale (after ReLU so it is not fused); fused 1/sqrt(32) in prim-attention-attention / prim-scores-sink | fixed-table multipliers 6063 |
| 5 | Offset `offset.py:19` | `x + c` -> `add_constant` 5731 (g.offset 5742); fixed table `add_table` 5945; shifted activations (cos) 4912 | prim-affine-offset | fixed-table offsets |
| 6 | Grouped `grouped.py:39` (Linear subclass) | `nn.Conv1d/2d(groups>1)` -> `convolution_module` 4228 (`g.grouped_conv`); (traced fn) `grouped_linear` `grouped.py:129,197`; top-k index dispatch rewritten by `topk_dispatch.py:576` | prim-linear-grouped (Conv1d k=1, groups 4); prim-routing-moe (broadcast `w_up`, batched `w_down`) | |
| **Norms and fixed reductions** |||||
| 7 | Norm `norm.py:136` | `nn.RMSNorm` / `nn.LayerNorm` / `_BatchNorm` -> `feature_norm_module` 4279; `F.rms_norm` / `F.layer_norm` 4932; `F.normalize` (l2) 5036; GroupNorm 4400; hand-written RMS norm canonicalised 2092 | prim-norm-rmsnorm, -layernorm, -headnorm (per-head gain over fixed 32); l2: prim-sequence-delta; gainless `F.rms_norm`: prim-streams-hyper | BatchNorm, GroupNorm |
| 8 | FeatureReduce `feature_reduce.py:52` | `.mean/.sum` over feature axes -> `reduction` 6700 (g.feature_reduce 6747) | prim-norm-featuremean (mean over n/32 heads, a growing count) | sum, keepdim |
| 9 | PositionReduce `position_reduce.py:43` | `.mean/.sum` over position axes -> `reduction` 6741; fixed table `A @ h` -> `position_table` 7433 (7444); segment sums 7380 | prim-pooling-positionmean; prim-vision-unfold head (mean over 16 patches) | `operation="table"` |
| **Elementwise** |||||
| 10 | Act `act.py:160` | activation functions / methods / modules 4874-4884, 4356; hand-written formulas `fx_rewrites.py:255` | prim-elementwise-act (silu, gelu, relu, tanh); sigmoid in prim-combine-mix, -sequence-delta, -streams-hyper | |
| 11 | Mul `mul.py:17` | `a * b` of two activations -> `multiply` 6100-6108; `x ** k` 6150 | prim-elementwise-mul | integer powers |
| 12 | Add `add.py:15` | `a + b` outside a residual stack -> `addition` 5458 (g.add 5478) | prim-elementwise-add; branch sums in prim-elementwise-act, prim-combine-detach | |
| 13 | Lerp `lerp.py:24` | `torch.lerp(a, b, nn.Parameter)` 4925 -> `lerp` 6175 | prim-elementwise-lerp | |
| 14 | Dropout `dropout.py:60` | `nn.Dropout` 4364; `F.dropout`, `drop_path`, timm / torchvision drop-path (traced fn) `dropout.py:249`; SDPA `dropout_p` 4460 | prim-combine-dropout (coordinate mask) | per-example (drop-path) |
| 15 | StopGradient `stop_gradient.py:23` (structural) | `x.detach()` / `torch.detach` 4908 | prim-combine-detach | |
| **Combining and layout** |||||
| 16 | Concat `concat.py:71` (structural) | `torch.cat` 5058 -> `concat` 6930; `torch.stack` -> cat `fx_rewrites.py:44`; feature `F.pad` 5196 | prim-combine-concat; RoPE halves inside the traced `rotary` are not graph ops | position-axis concat |
| 17 | Mix `mix.py:209` | (traced fn) `mix` `mix.py:200,534` | prim-combine-mix; read and collapse in prim-streams-hyper | per-pair weights (`keys`) |
| 18 | Reshape `reshape.py:112` (structural) | `.view/.reshape` 5076 -> 6422; `transpose/permute` 6633; `flatten` 5081; slices `getitem` 7484 | incidental: head split / merge (prim-attention-*, prim-scores-*, prim-norm-headnorm/-featuremean, prim-routing-groupsoftmax), ProbeMix's `view`, ProbeHyper's `flatten` / `view` | no dedicated probe (no scale rule of its own) |
| 19 | Expand `expand.py:25` (structural) | `.expand/.repeat` of a float 5106 -> `copies` 7013 / `expand_copies` 7035; broadcasts 5834 (5860); GQA shared heads 6257 | incidental: ProbeHyper's 4 stream copies (`unsqueeze(2).expand`) | GQA (covered by the P157 Llama cases) |
| 20 | Zero `zero.py:13` (structural) | `x * <all-zero fixed table>` 6046; zero `F.pad` of features 5219; MHA `add_zero_attn` 4659 | none | an exact zero tensor: nothing to scale; no plain probe needs it |
| **Attention core** |||||
| 21 | Contract `contract.py:74` | `q @ k.transpose(-2, -1)` -> `matmul` 6293-6305; SDPA / MHA -> `attention` 4443; in-batch scores 6323 | prim-attention-attention (exposed); fused in -causal, -window, prim-scores-rope; exposed in prim-scores-scorebias, -sink | in-batch scores |
| 22 | Softmax `softmax.py:64` | `softmax(-1)` over the key axis -> `softmax` 4370 (4397); SDPA masks `attention` 4459 (mask none / causal) | prim-attention-attention (none, exposed); prim-attention-causal (causal, fused); prim-scores-scorebias | |
| 23 | Attend `attend.py:44` | `probs @ v` -> `matmul` 6307-6320; SDPA / MHA 4471 | prim-attention-attention (exposed), -causal, -window; prim-scores-* | |
| 24 | Keymask `keymask.py:65` | SDPA / MHA fixed sliding-window mask -> `attention_mask` 4473 (window 4524) -> `g.keymask` 4453; (traced fn) `keymask(..., mode)` `keymask.py:270,344` (window / blocks / topk) | prim-attention-window (window 4, fused) | modes blocks / topk (DeepSeek-V4 only, reached through `keymask()`); causal masking is Softmax's `mask="causal"`, not this class |
| 25 | ScoreBias `score_bias.py:26` (Bias subclass) | learned table at a fixed index added to scores -> `add_score_bias` 5721 / `score_bias` 5655; as SDPA `attn_mask` 6392; a (.., T, T) parameter added 5588 | prim-scores-scorebias (T5 buckets, exposed) | ALiBi's fixed finite bias is refused (`attention_mask` 4499, "needs a fixed-table score rule") |
| 26 | SinkSoftmax `sink_softmax.py:49` | (traced fn) `sink_softmax` `sink_softmax.py:242,352` | prim-scores-sink (causal) | |
| 27 | Rope `rope.py:28` | (traced fn) `rotary` `rope.py:21,81`; written-out RoPE with its tables matched by `_rotary_match` 2312 -> `rotary_rope` 3504 | prim-scores-rope (original calls `rotary`, copy writes it out) | frequency buffers, partial rotary |
| **Sequence mixers and pooling** |||||
| 28 | Scan `scan.py:40` | `torch.cumsum / cumprod` 5054 -> `scan` 5385 | prim-sequence-scan (cumsum over 16 positions) | cumprod |
| 29 | ShortConv `shortconv.py:81` | (traced fn) `short_conv` `shortconv.py:232,275` | prim-sequence-shortconv | (a depthwise `nn.Conv1d` is Grouped, not this) |
| 30 | DeltaRule `delta_rule.py:434` | (traced fn) `torch_ops.delta_rule` `delta_rule.py:848`, `torch_ops.py:33` | prim-sequence-delta (DeltaNet: no decay, sigmoid beta) | decay (GDN / KDA: P157 hybrid cases), `erase=False` |
| 31 | Pool `pool.py:83` | (traced fn) `pool` `pool.py:408,625` | prim-pooling-pool (ratio 4, learned positional bias) | overlap |
| **Routing** |||||
| 32 | Route `route.py:365` | (traced fn) `route` `route.py:631,892`; top-k index dispatch -> `canonical_routes` `topk_dispatch.py:576` | prim-routing-moe (softmax router, top-2 of 4, normalised) | selection bias, scale, configurations (wave-4 B1 cases) |
| 33 | FeatureSoftmax `feature_softmax.py:46` | `softmax(dim)` over a feature axis -> `softmax` 4382 -> `feature_softmax` 5878; grouped over a position axis `group_softmax` 7350 | prim-routing-moe (router over 4 experts); prim-routing-groupsoftmax (groups of 8) | group softmax over positions |
| **Streams and depth** |||||
| 34 | Residual `residual.py:74` | `stream + branch` inside a residual stack (depth axis) -> `addition` 5469-5473 | prim-streams-residual | normalised (nGPT) residual (geometry, not a plain-torch idiom) |
| 35 | Stream `stream.py:12` (structural) | a stack's input -> `start_stream` 3197 (3213) | incidental: prim-streams-residual, -hyper | |
| 36 | HyperResidual `hyper_residual.py:99` | (traced fn) `torch_ops.hyper_residual` `hyper_residual.py:421`, `torch_ops.py:235` | prim-streams-hyper | |
| 37 | Sinkhorn `sinkhorn.py:77` | (traced fn) `torch_ops.sinkhorn` `sinkhorn.py:371`, `torch_ops.py:61` | prim-streams-hyper (mixing of the 4 copies) | |
| 38 | DepthStack `depth_stack.py:61` (structural) | (traced fn) `depth_stack` `depth_stack.py:151,175` | prim-streams-depthread | |
| 39 | DepthPush `depth_push.py:37` (structural) | (traced fn) `depth_push` `depth_push.py:167,180` | prim-streams-depthread | |
| 40 | DepthRead `depth_read.py:139` | (traced fn) `depth_read` `depth_read.py:329,369` | prim-streams-depthread (block reads and the final read) | `partial` source |
| **Vision** |||||
| 41 | SpatialPool `spatial_pool.py:118` (Reshape subclass) | `nn.MaxPool2d / AvgPool2d / Adaptive*` (module rule 7557) and `F.*pool2d` 4890 -> `pooling` 6837 (6860) | prim-vision-maxpool (2x2 max); `AdaptiveAvgPool2d(1)` heads of -maxpool / -upsample | avg with padding |
| 42 | SpatialTransform `spatial_transform.py:22` (structural) | `F.interpolate(nearest)` 5050 -> 5278 (5311); `F.pad` of positions 5048 -> 5230 (5271); `torch.roll` 5052 -> 5317 (5346) | prim-vision-upsample (x2 nearest) | pad, roll |
| 43 | Unfold `unfold.py:21` (Reshape subclass) | `nn.Unfold` 4191 / `F.unfold` 4892 -> `spatial_unfold` 6761 (6799); `Tensor.unfold` 5084 -> `tensor_unfold` 6810 (6833) | prim-vision-unfold (2x2 patches, stride 2) | `Tensor.unfold` |

36 probe cases in 12 groups (`cases_prim.GROUPS`): linear 2, affine 3, norm 4, elementwise 4, combine 4, attention 3,
scores 3, sequence 3, pooling 2, routing 2, streams 3, vision 3. Every class above is reached by at least one probe
except Zero (no plain-torch probe needs an exact zero); Reshape, Expand and Stream only incidentally. Copies checked
bit-exact (|dy| = |dgrad| = 0 at both equivalence sizes) against the base worktree's function bodies extracted as
source text (no package import).
