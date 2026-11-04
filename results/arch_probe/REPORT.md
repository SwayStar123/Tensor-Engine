# Architecture probe: what the public library path handles today

Engine commit `d8a9037` (no engine changes). Pinned versions of `tests/requirements-corpus.txt`: torch 2.14.1+cpu,
torchvision 0.29.1, transformers 5.20.2, timm 1.0.30, diffusers 0.42.0; CPU only. Every model is tiny (widths 8 / 16,
T = 4, vocab 32) and goes through the user path `trace(build, example, (8, 16), layouts)` → `derive_for(graph, ADAM)` and
`derive_for(graph, MUON)` → `parameterize` → `lint`. 40 cases ran: 13 trace, 27 are rejected at trace time.
"Derives" = `parameterize` returned a rule for every traced parameter and `Derivation.issues` was empty.

Layout of this directory: `models.py` (the models), `probe.py` + `runall.sh` (the main run: `raw/<case>.txt` = rule tables, lint
findings, full tracebacks; `summary.json`; `rejections.txt` = every rejection text), `variants*.py` + `variants*_output.txt`
(single-construct bisections: which op inside a rejected model is the blocker).

## Headline

* Every rejection is loud and at trace time; no case traced and then failed to derive, and nothing crashed in `derive_for`
  or `lint`. Under MUON the outcome of each case is identical to ADAM (derives the same parameter set; same lint kinds).
* 14 families, 40 cases: the families that go through **as written** are U-ViT (width only), BatchNorm ResNet (train and eval),
  RetNet's parallel form, and tied embeddings / untied head with the loss outside the module. Everything else
  is rejected as written; most families trace after one or two **small model rewrites**, a few need an engine change (below).
* Recurrences written as a Python loop do **not** reach the `delta_rule` primitive. It is reached only through the
  engine's own `torch_ops.delta_rule` function, imported by bare name (§Findings 1).
* Two of the rejection paths are not clean rejections: `nn.LSTM` / `nn.GRU` die with a bare `AttributeError`
  (`frontend.py:2551`), and `ops.delta_rule(...)` (module attribute) gives a misleading "fixed table shape" error.

## Table

`derives` is ADAM / MUON (same in every row). "as written" = the natural model; "→" = the smallest rewrite found that
traces (from `variants*_output.txt`). Lint kinds are those of the case that traced.

| # | family (case) | traces | derives | lint | blocking reason (exact, abridged) | engine location |
|---|---|---|---|---|---|---|
| 1 | Mamba / S6, python loop over T (1a) | no | – | – | `getitem_5: resolving a runtime position extent to its traced value is not supported` (the causal conv's `[:, :, :t]` with `t = x.shape[1]`) | `frontend.py:2676` `reject_runtime_literal` |
| 1 | Mamba, parallel scan via cumprod (1b) / log-space cumsum (1c) | no | – | – | same first error as 1a. Behind it, by bisection: (i) `exp`, `cumsum`, `cumprod` are `unsupported op`; (ii) `A_log` with the S4D-real init: `exp: value-changing map exp of parameter 'mixer.A_log' requires a fixed O(1) initial constant`; (iii) the (B,T,D,N) state: `dA: broadcast expansion along pos axis 3 is not modelled`; (iv) causal depthwise conv via `F.pad` + `conv1d`: `operation conv1d does not handle non-token physical layout` | `frontend.py:2676`, `:4533`, `:2172`, `:4976`, `:3027` |
| 1 | minimal diagonal scan `h = a_t*h + b_t` on 3-D tensors, loop with `a[:, i]` + `torch.stack` | no | – | – | `zeros_like: operation zeros_like does not handle non-token physical layout`; with step one peeled: `stack: operation stack does not handle non-token physical layout` | `frontend.py:3027` |
| 2 | GLA, data-dependent decay loop (2a) | no | – | – | `a: selection on multiple or nonstandard position axes` (`alpha[:, :, i]` on B,H,T,dk) | `frontend.py:6112` `index` |
| 2 | RWKV token shift + wkv (2c) | no | – | – | `pad: F.pad may pad only position axes` (`F.pad(x, (0,0,1,0))` on B,T,F); `torch.roll` is `unsupported op` | `frontend.py:4549` `spatial_pad` |
| 2 | DeltaNet python loop (2d) | no | – | – | `ki: selection on multiple or nonstandard position axes` | `frontend.py:6112` |
| 2 | RetNet parallel form `(q kᵀ ⊙ D) v`, D a fixed (T,T) buffer (2b) | **yes** | 8/8, 8/8 | dead ×4 (my module's unused params), gauge | – | – |
| 2 | GLA / DeltaNet / gated DeltaNet via `from tensor_engine.torch_ops import delta_rule` (2e–2g) | **yes** | 9/9, 9/9, 10/10 (both optimizers) | gauge (+ dead = my unused params) | – (via `ops.delta_rule`, the module attribute: `state_1: fixed table shape differs between builds … no entry-scale rule`) | `frontend.py:1527` `_leaf_functions` (bare names only) |
| 3 | `nn.LSTM` (3a), `nn.GRU` (3b) | no (**crash**) | – | – | `AttributeError: 'tuple' object has no attribute 'shape'` | `frontend.py:2551` `shapes`, from `call_module` `:3585` |
| 3 | hand-unrolled LSTM cell (3c) | no | – | – | `linear_2: operation linear on parameter 'wh.weight' is not an elementwise map` (`wh(zeros)` for h₀ = 0) | `frontend.py:2139` |
| 3 | hand-unrolled GRU cell (3d) | no | – | – | `linear_2: arithmetic between parameters ['wh.bias', 'wh.weight'] is not modelled` | `frontend.py:3125` |
| 3 | → 2-step RNN on (B,F), first step peeled (3e) | **yes** | 5/5 | none | (no zero state, no position axis; with a learned h₀ and a T-loop: `IndexError: list index out of range`, `frontend.py:3616`) | – |
| 4 | GCN `index_add_` (4a), GCN `scatter_add` (4b), GAT (4c) | no | – | – | `getitem: indexing with a tensor of indices (a gather) is not supported` (`h[src]`). Dense-adjacency GCN `A @ h`: `matmul with a fixed left operand (a fixed map over the right operand's rows) is not supported` (nodes as batch) / `matmul does not handle non-token physical layout` (nodes as positions) | `frontend.py:6059` `index`; `:5329` |
| 5 | ConvNeXt block, custom (5a) and timm `ConvNeXt` (5b) | no | – | – | `mul: physical layout requires one batch and 1 position axes` / `mul: operation mul does not handle non-token physical layout`: the **layer scale** (`h * gamma` on an NHWC tensor; also fails as `gamma.view(1,-1,1,1)` in NCHW and as a post-pool `(B,F)` gain after a conv stem) | `frontend.py:4956` `physical_token_order`, `:3027` |
| 5 | → ConvNeXt block without layer scale (5c); timm with `ls_init_value=None` | **yes** | 12/12 | gauge | (depthwise conv, channels-last LN, inverted MLP all trace) | – |
| 6 | Swin block, custom (6a): window partition, `torch.roll`, relative-position-bias table | no | – | – | `roll: operation roll does not handle non-token physical layout`. Without roll: `view_1: reshape changes the features of a tensor whose positions come from a conv or flatten (a recorded physical layout ['batch','pos','pos','pos','pos','feat']); splitting its features needs a redistribution rule` (window partition) | `frontend.py:3027`, `:5592` |
| 6 | timm `SwinTransformer` (6b) | no | – | – | `pad: resolving a runtime position extent to its traced value is not supported` (its padding is computed from `x.shape`) | `frontend.py:2676` |
| 7 | MLA, hand-written (7a) and HF `DeepseekV3ForCausalLM`, dense layer (7b) | no | – | – | `(8, 12) is not a power law along width (e.g. a logarithm of a size)`: the fused `kv_a_proj_with_mqa` output is `kv_lora_rank` (scales) + `qk_rope_head_dim` (fixed). With `kv_lora_rank` held fixed, HF then stops at `q1: a strided slice of a feature axis is not supported` (the interleaved rope); hand-written with split projections stops at `expand: copies along axis 1 are ambiguous (positions or features?)` (shared rope key broadcast over heads, heads-first layout) | `frontend.py:2528` `exponents`; `:6102`; `:6026` |
| 8 | BatchNorm ResNet, train mode (8a) | **yes** | 20/20, 20/20 | gauge | none: batch statistics are modelled as a per-channel norm over batch × positions | `frontend.py:3707-3716` |
| 8 | BatchNorm ResNet, eval mode (8b) | **yes** | 20/20, 20/20 | gauge, unchecked | none: running stats are a loaded table (stated `loaded table entries`); lint liveness is `unchecked` because buffers are not kept | – |
| 9 | Perceiver (latent array cross-attending to inputs) (9) | no | – | – | `nq: normalized trailing axes must all be feature axes` (LayerNorm on a (L, W) latent parameter expanded over batch). Without the LN: `IndexError: list index out of range` / `graph check could not run an engine op: permute(sparse_coo): number of dimensions … input.dim() = 2 is not equal to len(dims) = 3` (the (L,W) parameter) | `frontend.py:3731`; `:1282` `_run_check_graph` |
| 10 | U-ViT / long skips with `torch.cat` across depth, width axis only (10) | **yes** | 58/58, 58/58 | gauge, vanishing (diagnostic) | – | – |
| 10 | U-ViT with depth as a scaling axis (10b) | no | – | – | `stack 'down': repeated block connections are not sequential` | `frontend.py:2353` `_validate_stack_connections` |
| 11 | MTP heads + tied embeddings + label-smoothed CE **inside** the module (11a) | no | – | – | `unsupported op <built-in method roll …> at roll` (on the int targets); with slicing instead: `getitem_7: position selection requires a canonical token layout` | `frontend.py:4533`, `:6124` |
| 11 | tied embedding + CE with int `targets` as a module input (11b) | no | – | – | `cross_entropy: a feature map of integer or per-sample scalar inputs (e.g. a sinusoidal timestep embedding) enters the network only through a linear map` | `frontend.py:3096` |
| 11 | tied embedding / head, logits returned, loss outside (11d); untied (11c) | **yes** | 13/13 and 12/12, both optimizers | gauge, vanishing (diagnostic) | – (see suspicions S3). Two MTP heads sharing the final norm: `duplicate parameter 'norm.weight' (use linear(..., shared=name) …)` | `graph.py:457` |
| 12 | CLIP two-tower, `logit_scale.exp() * i @ t.t()`, symmetric CE (12) | no | – | – | `t: operation t does not handle non-token physical layout`; `torch.matmul(i, t.transpose(0,1))`: `unsupported matmul pattern for a non-token physical layout`; `einsum`: same family | `frontend.py:3027` |
| 12 | → paired logits `(i*t).sum(-1)` with learned temperature `exp(logit_scale)` (12b) | **yes** | 10/10, 10/10 | gauge, unchecked | (no B×B similarity: the in-batch contrastive structure is gone, so this is not CLIP's loss) | – |
| 13 | VAE with `torch.randn_like` (13a) | no | – | – | `unsupported op randn_like: a hand-written random mask. Dropout traces as nn.Dropout, F.dropout, …` | `frontend.py:4530` |
| 13 | VAE, noise passed as an input, `exp(0.5*logvar)` (13b) | no | – | – | `unsupported op <built-in method exp …> at exp` (`pow` is also unsupported) | `frontend.py:4533` |
| 13 | → noise as an input, std = `softplus(·)` (13c) | **yes** | 14/14, 14/14 | gauge | | – |
| 14 | MLP-Mixer token-mixing `nn.Linear(T, hidden)` over the position axis (14) | no | – | – | `t1: nn.Linear over a position axis (a learned map over positions, e.g. MLP-Mixer token mixing) needs a primitive the engine does not have` | `frontend.py:3617` (`TOKEN_MIXING`, `:299`) |

## Raw rejection output

All 27 are in `rejections.txt` (first line of each message + last engine frame) and `raw/<case>.txt` (full traceback).
The ones the table abridges:

```
### 1a_mamba_loop   (1b, 1c identical)
FrontendError: getitem_5: resolving a runtime position extent to its traced value is not supported
  last engine frame: tensor_engine/frontend.py:2676 in reject_runtime_literal
### 3a_nn_lstm   (3b nn.GRU identical)
AttributeError: 'tuple' object has no attribute 'shape'
  last engine frame: tensor_engine/frontend.py:2551 in shapes
### 7b_mla_hf_deepseekv3
FrontendError: (8, 12) is not a power law along width (e.g. a logarithm of a size)
  last engine frame: tensor_engine/frontend.py:2528 in exponents
### 11b_tied_ls_ce
FrontendError: cross_entropy: a feature map of integer or per-sample scalar inputs (e.g. a sinusoidal timestep embedding) enters the network only through a linear map
  last engine frame: tensor_engine/frontend.py:3096 in visit_materialized
### 13a_vae_randn
FrontendError: unsupported op <built-in method randn_like of type object at 0x…> at randn_like: a hand-written random mask. Dropout traces as nn.Dropout, F.dropout, timm's drop_path / DropPath, torchvision's stochastic_depth / StochasticDepth and tensor_engine.primitives.dropout.drop_path; write the mask with one of them
  last engine frame: tensor_engine/frontend.py:4530 in call_function
### 6a_swin_custom
FrontendError: roll: operation roll does not handle non-token physical layout
  last engine frame: tensor_engine/frontend.py:3027 in visit_materialized
```

Which activations the frontend knows (`fx_ops.ACTIVATION_FUNCTIONS`): `bounded_decay, gelu, hardsigmoid, hardswish, relu,
relu6, sigmoid, silu, sin, softplus, sqrt_softplus, tanh`. Probed on a plain LM (`variants_output.txt`): `exp`, `cumsum`,
`cumprod`, `roll`, `sqrt`, `abs`, `pow` → `unsupported op`; `log` → `log has no scale rule (unbounded near 0, …)`;
`x[:, :x.shape[1]]` → runtime extent; `F.normalize`, `chunk`, `transpose`, `zeros(b, …) + h` trace.

## Findings

1. **`delta_rule` is not reached from a plain torch implementation.** The frontend has no pattern for an unrolled scan.
   `delta_rule` / `short_conv` / `bounded_decay` are recognised only as the engine's own functions
   (`tests/test_recurrence.py` imports them by bare name). 2a / 2d (loops) are rejected; the same GLA / DeltaNet / gated DeltaNet written with
   `from tensor_engine.torch_ops import delta_rule` trace and derive. `import tensor_engine.torch_ops as ops; ops.delta_rule(…)`
   is **not** recognised, because fx autowrap resolves globals only (`_leaf_functions`, `frontend.py:1527`; `ModuleTracer(autowrap_functions=…)` at `:1577`): the trace walks into the function and fails on
   `state_1: fixed table shape differs between builds …; a multiplied table that grows with a scaling axis has no entry-scale rule (rotary tables are rope only …)`, a message that points away from the cause.
   Per its docstring the op also covers Mamba-2's scalar gate; I did not test that. Mamba-1's per-(channel, state) decay is not a per-key-channel decay.
2. **The hand-written recurrence is rejected at the first `x[:, i]` / `zeros` / `stack`, before any arithmetic.** The minimal diagonal scan
   (3-D tensors only, `variants_output.txt`) already fails. Whatever the SSM, the loop pattern cannot pass until the position axis can be selected,
   carried and restacked.
3. **Several ubiquitous elementwise ops have no rule**: `exp`, `abs`, `sqrt`, `pow`, `roll`, `cumsum`, `cumprod`. `exp` alone blocks Mamba's discretisation and the VAE's standard
   `exp(0.5 logvar)`. (`exp` of a scalar *parameter* is not the issue: `logit_scale.exp()` in 12b traces.)
4. **Non-token physical layouts are the second family-killer**: anything permuted to NHWC and then multiplied (layer scale), windowed (Swin),
   transposed (CLIP's `t()`), rolled, stacked or `zeros_like`d is refused with `does not handle non-token physical layout`. Yet `LayerNorm` and `Linear` on the
   same NHWC tensor trace (5c), so the layout machinery exists; it is the individual ops that are missing.
5. **Fused outputs whose size is a sum of a growing and a fixed part are not power laws** (`frontend.py:2528`): MLA's `kv_a_proj_with_mqa`. It is the first
   blocker of HF DeepSeek-V3 whenever `kv_lora_rank` scales (it fires for `kv_lora_rank = w/2` and `2w`). With `kv_lora_rank` fixed, it is the interleaved-rope strided slice.
6. **Batch-coupled statistics**: BatchNorm in train mode does not reject. The frontend models it as a per-channel norm over batch × positions
   (`frontend.py:3707-3716`); `derive` returns rules for all 20 parameters with no issue, and nothing in `Derivation.stated`
   (`vanishing Z-dot`, `norm eps dominance`, `LayerNorm uncorrelated coordinates`, …) names the cross-example coupling of batch statistics. I did not check the
   coefficients against a training run. In eval mode the running statistics become a stated loaded table.
7. **Where the loss lives matters.** Anything that builds the loss inside the module (CE with int targets, label smoothing, MTP's rolled targets, CLIP's
   labels = arange) is refused; returning logits traces and the loss is invisible to the trace. In particular, label smoothing cannot be represented, and the message for 11b
   (`feature map of integer or per-sample scalar inputs …`) does not say "labels".
8. **`nn.LSTM` / `nn.GRU` raise `AttributeError`** at `frontend.py:2551` because `call_module` reads the output's `.shape` (`:3585`) before checking that the
   module type is supported; the fall-through `unsupported module … at …` (`:3790`) is never reached. Loud, but not a `FrontendError`.
9. **`lint` caveats on traced cases**: 12b `[unchecked] liveness: the graph does not execute at these sizes after 'normalize_1': mul_operand0_layout: input has 1040 elements, but traced reshape requires 16`; 8b
   `[unchecked] … loads module buffers … which a trace does not keep` (documented open item). The `dead` findings in 2b / 2e / 2f are my modules' unused parameters (correct findings, not engine issues).
10. Also loud but cryptic: `chunk(4)` on a (B,F) input traces but the graph check fails (`graph check could not run an engine op: getitem: sliced feature reshape requires (2, 8), but the input has 64 elements`, `frontend.py:1282`);
    a block that uses `for t in qkv.chunk(3, -1)` traces in the full model but fails the standalone block comparison of a depth axis (`FX tracing failed (Proxy object cannot be iterated …)`).

## Suspicions about derived rules (not fixed, not verified)

Read from the rule tables in `raw/`, against standard μP intuition. Each could be a correct consequence of an assumption I did not chase.

* **S1. Fused `qkv` (one `nn.Linear(w, 3w)`, 2 heads, head_dim = w/2 grows)**: Adam init n^(-3/4), lr n^(-5/4); `o` init n^(-1/4), lr n^(-3/4) (10, 11d, in every `TokenLM`-style block). Where q, k, v are separate
   (2g, delta-rule mixer) q, k get init n^(-1/2) / lr n^-1 and v n^-1 / n^(-3/2). A single parameter can carry only one exponent; the fused one sits between the q/k and v readings.
   Compare with the engine's own `hf_llama_growing_head_dim` case before believing either.
* **S2. Delta-rule value projection `v`**: init n^-1, lr n^(-3/2) (a readout-like rule) rather than the hidden-matrix n^(-1/2), n^-1 of q, k, o in 2g, in a block where v is a hidden-to-hidden matrix.
* **S3. Tied head without `free=`** (11d): the tied weight keeps the embedding rule (init 1, lr 1) and the 1/n readout scale is absorbed by the *final LayerNorm gain*
   (`norm.weight` init std n^-1, lr n^-1, wd n; bias 0). Consistent, but a LN gain initialised at n^-1 is not what a user expects and nothing flags it. With `free={"lm": ("width",)}` the head multiplier n^-1 is derived and `norm.weight` is 1.
* **S4. A learned log-temperature** (12b `logit_scale`, `exp()` of it multiplies the logits) gets the same rule as any vector parameter (init 1, lr n^0, wd 1) and lint is silent. Weak: width-independent, but the step moves the logit scale by a factor per step.
* **S5. BatchNorm train mode (8a)**: gains and biases lr 1, hidden convs lr n^-1 / wd n under Adam, Muon lr 1 for the hidden convs and n^(1/2) for the stem; lint reports the scale gauges ("weight decay or a fixed-radius manifold") as it should. Nothing wrong seen; flagged only because the cross-example coupling is unstated (Finding 6).

## Optimizers

Public descriptors, `tensor_engine.__all__` (verified against `calculus.py`, `filter_transforms.py`, `relative.py`, `update_norms.py`, `dual.py`, `geometry.py`):

* Transforms (`Chain`): `SGD` (heavy ball only, `calculus.py:721`), `ADAM`, `LION` (`Elementwise(damped=False)`: "also sign descent: same rules"), `ADAFACTOR`, `ADAM_MINI`, `MUON`
  (Nesterov by default; `Momentum.EMA` / `NESTEROV_EMA` exist), `SHAMPOO`, `SHAMPOO2`, `SOAP`, `DUAL`, `LAMB`, `LARS`, `NORMUON`, `ADAMUON`, `ADEMAMIX`, `MARS`, `MARS_LION`, `MARS_SHAMPOO`.
* Assignments (per-parameter transform + manifold): `HYPERP`, `NGPT`, `SYNTHESIS`, `MOONLIGHT`, `BLOCK_UNIT_RMS`, `DEEPSEEK_V41`; `PRESETS`: `mup`, `unit`, `block_unit_rms`, `hyperp`, `ngpt`, `synthesis`.
* Manifolds: `Sphere(...)`, `Stiefel`, `SpectralBall`; wrappers `Relative`, `Clipped`, `Corrected`, `Grafted`.

No transform and no executor (grep over `tensor_engine/*.py` and `tensor_engine/*/*.py`, whole-word, excluding `claims/`):
**Sophia, Prodigy, schedule-free AdamW, Adagrad, RMSprop, AMSGrad, NAdam, RAdam, Adan, Lookahead, CAME, GaLore, Apollo** (Sophia, Prodigy, schedule-free, Adagrad, Adadelta occur only in `docs/`, RMSprop only in docs and one claim's comment; Prodigy and schedule-free only in `docs/cloud_leads/18.md`, `24.md`).
**SGD with Nesterov momentum**: `SGD.execute` is `Momentum.HEAVY_BALL` only; the `Momentum.NESTEROV` form is wired to Muon-style transforms. **signSGD**: only as `LION` ("same rules"), whose executor is Lion's (a β-filtered sign), so momentum-free signSGD is Lion at degenerate betas, not its own descriptor.
Several of these are the same *scaling* class as an existing descriptor (RMSprop, AMSGrad, NAdam ≈ `Elementwise` with other filters; Adagrad = an `Elementwise` second moment with no forgetting;
Sophia a clipped, curvature-preconditioned `Elementwise`; schedule-free AdamW an `Elementwise` with an averaged evaluation point; Prodigy Adam with a learned step), but the engine has no descriptor, so `derive_for` cannot be called with them and `EngineOptimizer` cannot run them.

## Gaps that block the most real-world use, ranked

Smallest engine change that closes each, in CLAUDE.md's terms (one primitive rule or one frontend lowering, nothing architecture-specific).

1. **Scan / recurrence from a Python loop** (Mamba-1/2 reference code, RWKV, GLA, DeltaNet, hand LSTM/GRU, `nn.LSTM`/`nn.GRU`): blocked at the first `x[:, i]`.
   *Smallest change:* a frontend lowering that recognises the unrolled causal loop `for i in range(T): s = f(s, x[:, i]); out.append(…)` is large; the cheap, general pieces are
   (a) one **`diag_scan` primitive** (`h_t = a_t ⊙ h_{t-1} + b_t`, per-entry decay; `delta_rule` already has the matrix-state version) plus its `torch_ops` function, so a user has a target to write against;
   (b) make `torch_ops.*` recognised through module attribute access (`ModuleTracer(autowrap_modules=(torch_ops,))` / resolve in `_leaf_functions`), a one-line frontend change that removes a footgun;
   (c) raise `FrontendError("unsupported module LSTM at …")` before `self.shapes(n)` in `call_module` (`frontend.py:3585`).
   A gated-recurrence cell primitive would then cover `nn.LSTM` / `nn.GRU`.
2. **Missing elementwise ops with a stated bounded-input assumption**: `exp`, `abs`, `sqrt`, `pow`, and `cumsum` / `cumprod` / `roll` along the position axis. One `activations.py` entry each (like `log`'s existing
   rejection reason, but with the argument-stays-O(1) regime *stated* instead of refused); `cumsum` is a causal-sum primitive, `roll` a fixed-permutation of positions. `exp` unlocks Mamba's discretisation and the VAE's std. Highest reach per line of rule.
3. **Ops on non-token physical layouts**: `mul` by a per-feature parameter on NHWC (ConvNeXt layer scale; also kills timm's `ConvNeXt` default), `roll` (Swin), window partition `view` (Swin), `zeros_like`, `stack`, `t()` / `matmul` between batch-like axes (CLIP). One frontend lowering each;
   the first is the smallest and the most valuable: a per-feature gain is already a primitive (`g.gain`), the lowering just has to accept the physical layout when the feature axis is identifiable (LayerNorm and Linear already do on the same tensor).
4. **Fixed-index gather / segment-sum on activations** (GNNs: GCN / GAT). `GATHERED_USE` already handles a parameter table read at a fixed index table added to scores (T5 bias). *Smallest change:* one `gather` + one `segment_sum` primitive over a fixed index table, with the degree
   distribution (the number of edges per node) a stated assumption.
5. **Position-axis learned maps** (MLP-Mixer, Perceiver's fixed-size latents, Hyena-style filters): the message already says "needs a primitive". When the position extent is *not* a scaling axis, the smallest change is a lowering: transpose
   the fixed-extent position axis into the feature axis, apply an ordinary `linear` with a fixed fan-in, transpose back. Perceiver additionally needs LN on a parameter-derived (L, W) latent (`frontend.py:3731`) and the (L, W) parameter itself (`_run_check_graph` crash, `:1282`).
6. **MLA** (DeepSeek-V2/V3, Kimi-K2 MLA): allow a `Linear` output whose size is a sum of power-law pieces when every consumer slices it (`frontend.py:2528`), then the interleaved-rope strided slice (`:6102`) and the shared-rope-key `expand` over heads (`:6026`).
   Three small lowerings; the first is the gate. This is the one *named flagship* model in the list that fails at its own attention.
7. **Additive Gaussian noise** (VAE reparameterisation, Gaussian dropout, diffusion-style input noise): treat `randn_like(x) * s` as the same fresh-per-step noise channel `dropout` already has (`Derivation.noise`), instead of `RANDOM_OPS` refusal (`frontend.py:4530`).
8. **U-ViT with a depth axis**: `_validate_stack_connections` (`frontend.py:2353`) needs to accept a stack whose blocks are connected by a skip to a symmetric stack. Width-only transfer already works.
9. **Loss inside the module** (CE with int labels, label smoothing, CLIP's in-batch contrastive loss, MTP): not a one-rule fix. Recommend documenting that the trace is of the logits, and make 11b's message say "labels / targets". The in-batch contrastive loss couples examples (it is the B×B similarity) and has no counterpart in the engine's per-example loss model.
10. **Optimizers**: Adagrad / RMSprop / Nesterov-SGD / signSGD are one `Transform` instance each over the existing `Elementwise` / `Identity` classes (filters differ: no forgetting, β₁ = 0, Nesterov filter, no momentum). Sophia, Prodigy and schedule-free AdamW need new descriptors.

## What I did not test

Only widths (no depth, batch, duration axes except 10b); no `validate` / `module_conformance`, no training; no MoE layers in 7b; Mamba-2 via `delta_rule` (claimed in the op's docstring, untested);
`transformers` models other than DeepseekV3; the rule *values* were read, not checked against a training run. The "smallest change" column is my judgement from the rejection sites, not a prototype.
