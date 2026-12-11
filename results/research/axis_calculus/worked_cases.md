# Worked cases: what the shipped path does (master c2b094b52a), hand-traced, nothing executed

Labels: QUOTED (path:line), PROVED (argument given), CONJECTURE (unexecuted). Paths are under `tensor_engine/` unless
`tests/`. "Build" = one of the N traced model builds (base, one pair per scaling axis, third builds).

## 0. Facts common to all three cases (PROVED from the quoted code)

F1. **Axis roles of inputs come from a user string.** `LAYOUT_ROLES = {"B": batch, "F": feat, "C": feat, "THWSD": pos}`
(frontend.py:401); `placeholder` (frontend.py:6050) maps each letter to a role. Roles of computed values come from the
per-op handler (reshape: "each group's output axes take the role of the group's largest input axis", frontend.py:8956 doc).
So `Axis.role` in {batch, pos, feat} is derived by hand-written propagation, not by a type system.

F2. **Extent growth is measured, not declared.** `_Builder.dim(*sizes)` (frontend.py:4715) takes a feature axis's size
in every build, fits a power law per scaling axis (`probe_law` frontend.py:4631, `_exponent_reading`, third-build check
`_check_third_build` 4650) and creates `Graph.dim(name, base_size=sizes[0], **exps)`. `Dim.size` is a `Mono` (graph.py:35).
Names are `n<base>` (grows) / `f<base>` (fixed). A `Dim` is a frozen dataclass.

F3. **Dim identity = size tuple across builds.** `self.dims[sizes]` memo (4717-4719): two different torch axes whose
sizes agree in every build are the same `Dim`. PROVED (the memo key). Consequence (CONJECTURE, unexecuted): heads*head_dim
= d_model share one Dim with the residual width (wq's output Dim equals the stream's Dim); N experts = a hidden width at
all builds would alias; `Grouped.trace` checks `x.axes[-2].dim == group` (primitives/grouped.py:158) and `Route.trace`
`values.axes[-2].dim != over` (route.py:779) by this identity.

F4. **The engine IR has no position axes.** `Tensor.dims` holds feature Dims only; positions are implicit and, where
needed, recorded in `Tensor.layout` (graph.py:292-308): a tuple of "batch", `Dim`s and count expressions
(`graph.count_value`, graph.py:72: int / Mono / ("input",name,k) / add / mul / floordiv / mod / slice / resize /
conv / pool). Parameters: `Param(out_dims, in_dims, group_dims)` (graph.py:215); `fan_in = total_size(in_dims)`,
`fan_out = total_size(out_dims)` (graph.py:249-254), where `total_size` multiplies Monos (graph.py:60). Exponents of
every rule are Monos over the named scaling axes.

F5. **Frontend `Axis`** (frontend.py:177): `role`, `dim` (feat), `runtime_position` (an extent expression over
("input", name, k) leaves; set on inputs by `placeholder`, rewritten by `rebase_position_lineage` 4866),
`source_extent` (inputs only), `merged` (batch axis that swallowed pos axes), `keys` (pairwise key axis), `inserted`
(size-1 axis the model inserted). Only `role`, `dim`, `inserted`, `merged`, `keys` take part in equality.

F6. **The extents `soundness.check_extents` compares are NOT the frontend's.** `check_extents` (soundness.py:338)
runs over `_corpus()` (tests/test_soundness.py:~250: `GRAPHS` + `conformance_cases()` + ~20 hand-built graphs), i.e.
hand-built engine graphs executed by `GraphModel`; it compares `index_maps.extents(graph)` (derived from
`Primitive.index_map` + recorded `Tensor.layout`) with torch shapes of executed ops. Frontend-traced real models are
checked by `_check_graph` (frontend.py:2476): graph output and gradients equal the module's at the traced builds (and at
other inputs via tests' `_check_at`, tests/test_frontend_reach.py:795). Neither compares a frontend `runtime_position`
expression to the module's shape symbolically.

---

## Case 1. Unfold / conv extents (the #702 bug)

### 1.1 Test models
* `tests/test_frontend.py:6796` `test_spatial_unfold_executes_with_dynamic_extent_lineage`: `Conv2d(3,w,1)` then `nn.Unfold((2,3), dilation=(1,2), padding=(1,0), stride=(2,1))` or `F.unfold`, input `"BCHW"`, H scales (7,9), W=10, `check=True`.
* `tests/test_physical_layouts.py:275` `Merged(mode="unfold")`: `Conv2d(3,w,2,stride=2,bias=False)` on (2,3,8,8) `"BCHW"`, `F.unfold(h,2,stride=2).transpose(1,2)` -> `Linear(4w,2w)` -> mean(1) -> head. Widths (8,16).
* Soundness corpus: `primitives/unfold.py:168 conformance_graph` (hand-built).

### 1.2 Ground truth (torch)
Per spatial dim a: `L'_a = floor((L_a + 2 p_a - d_a (k_a - 1) - 1) / s_a) + 1` (QUOTED graph.py:94-96 `count_value` "conv": `(source + 2*padding - dilation*(kernel-1) - 1)//stride + 1`; core encoding index_maps.py:387-390).
Conv2d NCHW -> (B, Cout, H', W'): grid H' x W' (two independent position axes), fan_in = Cin * k_h * k_w (channels x kernel taps, positions not in fan_in).
`F.unfold` -> (B, Cin*k_h*k_w, L) with `L = H'*W'` flattened row-major (`l = h'*W' + w'`); feature index channel-major `c*k_h*k_w + i*k_w + j`; fan_in of a following Linear = Cin*k_h*k_w. Position axis = the last (L); feature axis = dim 1.

### 1.3 Step trace: `Conv2d(Cin, Cout, k, stride=s, padding=p, dilation=d)` on `x` "BCHW" -- `convolution_module` frontend.py:6324
1. Input `x`: `placeholder` 6050: axes `[batch, feat(Cin Dim f3), pos rt=("input","x",2), pos rt=("input","x",3)]`, `record_extent` stores `Graph.position_extents[("x",2)] = (base, scale Mono|None)` (4780). `data_value` 6086: graph input tensor dims `(Cin,)`, `layout = ("batch", Cin, ("input","x",2), ("input","x",3))` (`input_layout` 4806, `extent_entry` 4798), `physical_axes = [batch,feat,pos,pos]` (non-standard layout).
2. Role check 6330-6335: roles must equal `(batch, feat, pos*rank)`.
3. `out = self.dim(*self.sizes(n,1))` = Cout Dim (size Mono fitted, e.g. width^1); `kernel = self.dim(*[prod(kernel_size)]*builds)` = fixed Dim `f(k*k)` (6343-6344).
4. Primitive: `self.g.conv(x.tensor, out, kernel, ...)` -> `Linear.conv` (primitives/linear.py:679): `Param(out_dims=(out,), in_dims=x.dims+(kernel,))`, so **fan_in = Cin.size * kernel.size** (Mono product), fan_out = out.size; `Op(kind="linear", attrs={kernel: Dim, positions, uses, factor=ONE})`; output `Tensor.dims = (out,)`. Grouped: `Grouped.grouped_conv` (grouped.py:98), `group_dims=(groups,)`, in_dims `(inp, kernel)`.
5. Spatial attrs (6377-6392): `op.attrs["spatial"] = {kernel_size, stride?, padding?, dilation?, groups?, padding_mode?}` stored only where non-default (these are what `torch_ops.convolution` executes: linear.py:228 `spatial`).
6. Output layout: `Graph._op` (graph.py:657) sets `output.layout = MatrixUse.output_layout(op)` (linear.py:259), which returns None for NCHW (features are not the trailing axes). **The conv output's layout stays unrecorded** until a consumer writes it (e.g. `spatial_unfold` 9390 `x.tensor.layout = tuple(self.physical_shape(...))`). `MatrixUse.index_map` for a conv = `Map(("window", True), "all")` (linear.py:254-257).
7. Output axes (6393-6407): `[x.axes[0], Axis("feat", out), Axis("pos", runtime_position=E_h), Axis("pos", runtime_position=E_w)]`, `E_a = ("conv", src_a, k_a, s_a, p_a, d_a)` where `src_a` is the input axis's `runtime_position`; the `("conv", ...)` node is skipped when k=s=d=1,p=0 (extent unchanged); `padding="same"` requires s=1 and keeps `src`; `"valid"` -> p=0; int `padding_mode!="zeros"` still uses the integer padding. No `source_extent`, no `merged`/`keys`/`inserted`. `physical_axes=[batch,feat,pos,pos]`.
8. Scaling exponent per axis: only on `out`/`Cin` Dims (F2). Spatial extents H', W' carry **no Dim**: they are count expressions, scale known only through `position_extents[("x",k)]` (base, scale Mono) via `Context.position_count` (torch_ops.py:443). If H grows with a scaling axis, `scale` is a Mono; else the extent is "known at the base shape only" (torch_ops.py:459-463 raises at other ratios).
9. Soundness: conv outputs -> `("linear","output","not derived")` in `UNCHECKED_EXTENTS` (tests/test_soundness.py:336, comment "a convolution's (channel-first) positions"); inputs `("linear","input","not derived")` (337). So **`check_extents` compares nothing about a conv's grid** (`unchecked_extent` soundness.py:325 returns "not derived" because `index_maps._transfer` 227 finds no axis: window map is not in `KEEPS`, `_related` -> `NOT_DERIVED`, and `_recorded_axis` finds no layout).

### 1.4 Step trace: `F.unfold(h, k, stride=s, padding=p, dilation=d)` (frontend.py:7074 -> `spatial_unfold` 9372; `nn.Unfold` -> `unfold_module` 6313 -> same)
1. `config = {kernel_size, dilation, padding, stride}` each a pair, equal across builds (7075-7089).
2. `spatial_unfold` 9372-9418: requires roles `[batch,feat,pos,pos]`; per **traced** build recomputes `output = (shape[a+2] + 2p - d(k-1) - 1)//s + 1` and refuses `<= 0` (9378-9385) -- only at traced shapes.
3. `x.tensor.layout` set from `physical_shape` (8436): `("batch", Cin-or-Cout Dim, rt_h, rt_w)` where a position entry is its `runtime_position` expression or the base int.
4. `taps = self.dim(*[prod(kernel)]*builds)` (fixed Dim); `output_feature = self.dim(*self.sizes(node,1))` = Dim of `Cin*k_h*k_w` (fitted: width^1 times constant).
5. `sources = [x.axes[k].runtime_position for k in (2,3)]`; `extents[a] = ("conv", source, kernel[a], stride[a], padding[a], dilation[a])` (9391-9396) or None if the source has no runtime lineage (then `fixed_output(a)` int, 9398-9402). `position = ("mul", E_h, E_w)` (9404): **the flat L extent is the product; the grid factorisation is not kept**.
6. Primitive 1: `self.g.unfold(x.tensor, x.tensor.dims + (taps,), name+"_gather", {"kind":"spatial", **config})` -> `Unfold.unfold` (primitives/unfold.py:57) `Op(kind="unfold", attrs={"unfold": config})`, output dims `(Cin, taps)`. `Unfold.output_layout` (unfold.py:76-100): spatial, no split_taps: `("batch", ("mul", layout[1], taps), windows)`; `windows = ("mul", ("conv", layout[2], kernel_h, stride_h, pad_h, dil_h), ("conv", layout[3], ...))` built from `EXTENT_DEFAULTS` order (kernel_size, stride, padding, dilation) = `count_value`'s argument order. With `split_taps` (corpus only): `(batch, channel, taps, windows)`.
7. Primitive 2: `self.g.reshape(gathered, (output_feature,), node.name)` with `attrs["physical_identity"]=True` (9411-9412), `output.layout = ("batch", output_feature, windows)`; `Reshape.axis_links` -> `row_major_kept(x.dims, y.dims)` (reshape.py:175-176).
8. Result `Value(output, [batch, feat(output_feature), pos rt=("mul", E_h, E_w)], physical_axes=[batch,feat,pos])`.
9. `.transpose(1,2)` -> `permute` (frontend.py:9223): physical_axes recorded -> `self.g.reshape(..., order=...)`, axes `[batch,pos,feat]`; `Linear(4w,2w)` then sees fan_in = `output_feature.size` (Mono of width), group of taps folded into one Dim -- the (C, k, k) factorisation lives only in the unfold op's dims `(Cin,taps)`.
10. `tensor_unfold` (frontend.py:9421; `Tensor.unfold(dim,size,step)`): window count `("add", ("floordiv", ("add", src, -size), step), 1)` = conv formula with k=size, s=step, p=0, d=1; new feat axis `taps` appended last (role fixed to feat by the handler); `Unfold.output_layout` 'tensor' branch (unfold.py:82-87) the same expression.

### 1.5 What #702 / #697 fixed (QUOTED diffs `git show fce71ddb80`, `b18dbcb715`)
* #697 listed the split-taps unfold's output as `("unfold","output","a feature axis or no batch axis leads")` in `UNCHECKED_EXTENTS`: `positions()` (soundness.py:125) gives `lead()` None for a (batch, C, taps, grid) tensor because features are not trailing, so `unchecked_extent` skipped it.
* #702: (a) `index_maps.recorded_index` (index_maps.py:262) now returns the *index* of the recorded position entry (entry after batch, else the single non-Dim entry of a channels-first layout); `_recorded_axis` uses it. (b) `soundness.position_axis` (soundness.py:132) = 1 after batch, else `recorded_index(t)` when the layout has one entry per executed axis; `unchecked_extent` and `check_extents` use it (`x.shape[k]`, was `x.shape[1] if positions>=2 else 0`). (c) corpus `unfold.conformance_graph` spatial 2x2 -> 4x4 and `seq` 4 -> 16 so the grid is 3x3 = 9 positions, not 1 (a 1x1 grid made the extent comparison vacuous). (d) new test `test_a_channels_first_extent_is_compared_at_its_recorded_axis` (tests/test_soundness.py:352): plant `output_layout` returning the grid as one spatial entry (3) -> "position axis is 9, derived ...". The two `UNCHECKED_EXTENTS` rows for unfold output / reshape input removed.
* PROVED what is now compared: for the corpus split-taps unfold (k=(2,2), s=1, p=0, d=1, input hand-recorded layout (batch, width, 4, 4)) `count_value(("mul",("conv",4,2,1,0,1),("conv",4,2,1,0,1)))` = 9 equals `F.unfold(...).shape[3]` = 9 (sites run in float64 by `_executed`).

### 1.6 What remains uncompared (PROVED by reading `UNCHECKED_EXTENTS`, tests/test_soundness.py:334-339, and `_corpus`)
1. **Conv grid**: conv output extent "not derived" and conv input "not derived"; no soundness comparison for any `Conv` stride/padding/dilation (the `("conv", ...)` expression emitted by `convolution_module` 6407).
2. **Unfold input extents**: `("unfold","input","not derived")`; the 4x4 comes from the corpus author's hand-set `physical_shape`, so only the unfold's `output_layout` arithmetic is checked, not the derivation of H, W.
3. **Stride, padding, dilation terms** of the formula: the corpus case has s=1, p=0, d=1 (only the kernel term -(k-1) is exercised); square H=W so an h/w swap or a per-axis `_pair` index error is invisible (grid is `("mul", ...)` of two equal values). CONJECTURE: a wrong `EXTENT_DEFAULTS` order or `_pair(...)[a]` for stride/dilation would pass soundness; the frontend test (tests/test_frontend.py:6796, k=(2,3), d=(1,2), p=(1,0), s=(2,1)) executes graph-vs-model only at the traced extents.
4. **Non-split frontend variant**: the frontend emits `Unfold` without `split_taps`; soundness never runs it (only the split variant is in the corpus). CONJECTURE (unexecuted): `recorded_index` on its layout `("batch", ("mul", C, taps), windows)` returns index 1 (`isinstance(layout[1], tuple)`), i.e. the channel*tap product tuple is read as the position axis of the gathered intermediate; downstream `reshape` output (batch, Dim, windows) is read correctly (index 2). No check would catch it.
5. Position extent at **other runtime sizes**: `spatial_unfold` guards `output > 0` at traced builds only; `count_value` floor-div may be <= 0 at smaller runtime sizes (CONJECTURE).
6. Flattening index map `l = h'*W' + w'` of F.unfold's L axis is not represented anywhere; the engine treats the L positions as one axis of extent H'*W' with a "window"/"top" read (`Unfold.index_map` unfold.py:62).

### 1.7 Ground-truth box (any correct calculus)
```
Conv(NCHW; k,s,p,d per spatial a): index map  (b,c_out,h',w') <- (b, c_in, s_h h' - p_h + d_h i, s_w w' - p_w + d_w j)
  extents: L'_a = floor((L_a + 2p_a - d_a(k_a-1) - 1)/s_a) + 1   (two pos axes, independent)
  fan_in = Cin * k_h * k_w (feature Dim product; positions never in fan_in), fan_out = Cout
  scaling: exponent(Cout)=e_w (fitted/declared), exponent(Cin)=e_in, kernel taps exponent 0; grid extents scale only if the input extents do
Unfold: out[b, c*k_h*k_w + i*k_w + j, h'*W' + w'] = x_padded[b, c, s_h h' + d_h i, s_w w' + d_w j]
  position axis L = H'*W' (row-major merge of the conv grid), feature axis C*k_h*k_w (channel-major)
```
Hand knowledge relied on by the shipped path: `convolution_module` extent tuple (frontend.py:6393-6407) and role check (6330); `spatial_unfold` (9372-9418) incl. `("mul",E_h,E_w)` and `fixed_output`; `tensor_unfold` formula 9438; `Unfold.output_layout` (unfold.py:76-100) re-derives the same formula a second time; `count_value` "conv" (graph.py:94) a third copy; index_maps.py:387 a fourth (core encoding); `Linear.conv` fan_in rule (linear.py:679-690); `MatrixUse.index_map` conv (linear.py:254); channels-first special case in `recorded_index` (index_maps.py:262) and `position_axis` (soundness.py:132).

---

## Case 2. GQA head split

### 2.1 Test models
* `tests/test_frontend.py:3994` `test_llama_with_fixed_gqa_ratio_is_mup`: `model_zoo/torch_models.py:69 LlamaBlock`, `Llama(w, kv_heads=max(1, w//32))`, head_dim 16: H = w/16, Hkv = w/32, G = 2 fixed (heads grow, head_dim fixed). Explicit `repeat_interleave(group, dim=1)` then `F.scaled_dot_product_attention(q,k,v,is_causal=True)`.
* `tests/test_frontend.py:4012` `...fixed_kv_heads...`: default `kv_heads=2`: H grows, Hkv fixed, G ~ width.
* `tests/test_frontend.py:3885` `test_sdpa_enable_gqa_executes_and_matches_explicit_repeat_interleave` (heads 4/kv 1 and 8/2 fixed, head_dim = w/heads grows; `view` then `enable_gqa=True` vs explicit repeat): same rules required.
* `tests/test_frontend_reach.py:121` `test_grouped_query_heads_copied_per_query_head`: `expand` + `reshape` form of `repeat_kv`.

### 2.2 Ground truth (torch, LlamaBlock)
x (B,T,w) -> `wq` (w->H*d), `wk`,`wv` (w->Hkv*d), view (B,T,H,d)/(B,T,Hkv,d), transpose -> (B,H,T,d)/(B,Hkv,T,d), `repeat_interleave(G,dim=1)` (head h' reads kv head floor(h'/G)), SDPA contracts d per (b,h), softmax over keys, weighted V, transpose, view (B,T,H*d), `wo`. Heads H = w/d_h grows (head_dim d_h fixed) in the μP-GQA regime.

### 2.3 Step trace
1. `wq = nn.Linear(w,w)`: `linear_module` (frontend.py:6291-6305). Input axes `[batch,pos,feat(w Dim)]` (RMSNorm preserves). `out = self.dim(*sizes(n,-1))` = **the same Dim as the input w** (F3: size tuple identical). `param_linear` -> `Linear.linear` (linear.py:640): `Param(out_dims=(w,), in_dims=(w,))`: fan_in = w.size, fan_out = w.size. `wk`: out Dim `n(w/2)` or `n(Hkv*16)`: fan_in = w, fan_out = (w/2). All with `Mono.of(width=1)` fitted per F2.
2. `.view(B,T,H,16)`: `reshape` frontend.py:8956. `ins=(B,T,w)` and `outs=(B,T,H,16)` per build; groups matched by equal size products (loop 9034-9046): group_in=[2], group_out=[2,3]. Output roles = role of the group's largest input axis = `feat`; each output feat axis gets `self.dim(*outs[k])`: H -> `Dim n(w/16)` (width^1), head_dim -> `Dim f16` (fixed). **Nothing marks H as "heads"**: it is a feat Dim distinguished by size tuple and position. `regroup` 9123 -> `same_features` false, `physical_axes None` -> `sum(d.size for d in new, ONE) == x.tensor.size` (H.size*16 = w.size as Monos) -> `self.g.reshape(x.tensor, new, n.name)`: `Reshape` op, `dims (H, d)`.
   * kv_heads == 1 (MQA, test 3885): the size-1 output axis is taken as `Axis("pos", inserted=True)` (frontend.py:9060-9064, condition `outs[j]==one` in all builds): role pos, not feat. PROVED by the branch. So the role of a head axis is a function of its traced size being 1.
3. `.transpose(1,2)`: `permute` 9223: `physical_axes is None`, `position_order` unchanged, `feature_order == original_features` (H before d) and `new == feat_dims(x.axes)` -> `replace(x, axes=axes)`: metadata only, axes `[batch, feat H, pos, feat d]`, **no engine op**. (A permutation that reorders feature axes is refused 9238.) Storage/`storage_axes` stay canonical.
4. rope etc. omitted (fixed tables broadcast).
5. `k.repeat_interleave(G, dim=1)`: frontend.py:7249 -> `repeat` 9636: `axes = [Axis("feat", self.dim(*self.sizes(n,k))) if a.role=="feat" ...]`: the repeated head axis stays feat and gets the **Dim of the output size tuple = H, the very Dim of the query heads** (F3). `expand_copies` (9676): no new axes, no physical axes, -> `self.g.expand(x.tensor, feat_dims(axes), name, new=())` = `Expand.expand` (expand.py:128): `sources = placed_sources(2,2,()) = [0,1]`, `check_repeat` (expand.py:343): requires `Hkv.size.le(H.size)` (Mono order) and `H.base_size % Hkv.base_size == 0`. Op dims `(H,d)`, `attrs={"sources": (0,1)}`. Copy count = `output_size - input_size` Mono (expand.py:~100 `sum_rule`: `copies = op.output.size - x.size`): G ~ 1 when Hkv and H share growth (test 3994), width^1 when Hkv fixed (test 4012). Constant G (2) is not retained as exponent ("GQA-muP's (1+sqrt r)/2 lr factor ... below the engine's exponent resolution", tests/test_frontend.py:3996).
   `Expand.axis_links` (expand.py:39) links an output axis to its input axis only `if out[j] == x[i]` -- a repeat (different Dim) is not a link; `Expand.permutes`/`repeats` mark it.
6. `F.scaled_dot_product_attention`: `sdpa` frontend.py:8868. q axes `[batch, feat H, pos, feat d]`; `attention_operand` (8732) canonicalises; `broadcast_heads` 8860 (size-1 pos axes before the (pos, feat) pair broadcasting against a query feat axis = copies of it); `enable_gqa=True`: `_validate_gqa_heads` frontend.py:536 (key==value heads; `query % key == 0`, read from `sizes(n.args[0], -3)`: **the head axis is "axis -3" by torch's convention**), then `attention_operand(..., grouped=True, target_features=query_features[:-1]+k_features[-1:])`: `grouped_matches` (8760) -> `self.g.expand(x.tensor, feat_dims(axes), name+"_shared", new=())`: **the same `Expand` op as `repeat_interleave`** (hence tests assert identical rules).
   `scale = 1/sqrt(sizes(n.args[0], -1))` per build (8935): last axis = head_dim by position.
7. `attention` frontend.py:6605: `self.g.contract(q, k, over=q.axes[-1].dim=d, ...)` -> `Contract.contract` (contract.py:117): `graph._same(a,b)` (equal dims, hence the expand), `over = _suffix(a, d)`, output dims `a.dims[:-1] = (H,)`: **heads = the non-contracted leading feature dims**. `keys=factor(*key_sizes)`, `queries=attending`: growth of T. `Contract.index_map` (contract.py:97): q identity, k "all". `axis_links` 101: free dims linked a<->b<->out, over dims linked in/in/attr.
   `softmax` (mask "causal") dims `(H,)`; `Attend` `g.attend(probs, v, ...)` (attend.py:68): output dims = v's `(H,d)`; `SUMMED = output_size - input_size` (attend.py:52) = d. `_grows_apart` (attend.py:40-46) reasons about "heads at fixed head_dim = width/heads" from the Monos of the Dims alone (`HEAD_AVERAGED_SCORES`, `ALIGNED_HEAD_CHANGE` assumptions, tests/test_frontend.py:4021).
8. Output `Value(attend, q.axes[:-1] + [v.axes[-1]])` = `[batch, feat H, pos, feat d]`; `.transpose(1,2).contiguous().view(B,T,C)`: `permute` + `reshape` (group_in=[2,3] -> group_out=[2]): feat Dim of size tuple (w) = **wq's out Dim again**; `Reshape` op (H,d)->(w,).
9. `wo`: `Param(out=(w,), in=(w,))`. fan_in/fan_out of every projection is a Dim of the width stream, not a heads x head_dim product; the head split is a separate reshape.
10. Soundness: corpus graphs with heads (`_window_rows` etc., tests/test_soundness.py:~220) have `heads`,`head_dim` Dims hand-declared; `check_extents` concerns position axes only; head axes are covered by `check_local_along` (soundness.py:411; skips "names several axes"), `check_copy_axes` 446 / `check_copy_flow` 474 for `Expand`, `check_contracts_pairs` 1173, and `check_index_map`. None compares "q head h reads kv head floor(h/G)" except the executed `expand_copies` (expand.py:351: `repeat_interleave(want // have, dim)`); the engine's `lineage.copied` records "an axis larger than its source repeats it" (expand.py:~160). Tile (`Tensor.repeat`) is refused (frontend.py:9663-9668); `repeat_interleave` of a non-token physical layout is refused (5496-5497).

### 2.4 What grows
Dims (via fitted laws): in test 3994 `H`: width^1, `Hkv`: width^1, `d`: fixed, `w`: width^1, copy factor G: fixed (Mono difference ONE). In test 4012 `Hkv` fixed -> copies width^1. In test 3885 heads fixed, `d`: width^1. The engine does not know a role "heads"; it knows (i) an axis is feat, (ii) its Mono, (iii) the contract's `over` dim, (iv) an `expand` source map.

### 2.5 Ground-truth box
```
heads H, kv heads Hk = H/G (G | H), head_dim d;  h(q-head index) -> kv index floor(h/G)   (repeat_interleave order)
q: (b,t,H*d) -> (b,t,H,d);  k,v: (b,t,Hk*d) -> (b,t,Hk,d)->(b,t,H,d) via kv'(.,h,.) = kv(., floor(h/G), .)
scores (b,h,t,s) = sum_d q(b,t,h,d) k'(b,s,h,d);  out(b,t,h,d)=sum_s softmax_s(.) v'(b,s,h,d);  merge to (b,t,H*d)
fan_in(wq)=w, fan_out(wq)=H*d; fan_in(wk,wv)=w, fan_out=Hk*d; wo: fan_in H*d, fan_out w
scaling: one exponent per Dim; heads and head_dim separately declared grow/fixed; copies G = H/Hk has exponent exp(H)-exp(Hk) AND an exact value
gradient of k,v sums over the G copies (coherently or CLT); the exact G (not only its exponent) matters for (1+sqrt G)/2-type constants
```
Hand knowledge in the shipped path: view/reshape role + size-1-axis-is-inserted rule (frontend.py:9051-9064), group matching by size products (9034-9046); `permute` feature-order refusal (9238); `repeat` (9636) + `copy_axis` (9724) + `trailing_copies` (466); `sdpa`'s axis -3 = heads, -1 = head_dim, -2 = positions (8868-8946); `_validate_gqa_heads` (536); `attention_operand` suffix/grouped matching (8760-8764: matches *Dims*, `source_dims[-1]==target_dims[-1]`); `Expand.sources` placement rule (`placed_sources` expand.py:334) and "never read from the dims, which may coincide" (expand.py module doc): the engine **knowingly avoids** F3 here by recording `sources`.
Discrepancies (CONJECTURE, unexecuted): (a) F3 aliasing: a model with `H*d` equal to a different axis at all builds would share a Dim, so head split and width Dim are indistinguishable by identity; (b) role flips between Hkv=1 (pos/inserted) and Hkv>=2 (feat) for the same module code; (c) kv-copy exactness: G enters only as `output_size - input_size` Monos plus `base_size` divisibility; G's value after rescaling builds is not a first-class quantity.

---

## Case 3. MoE expert axis

### 3.1 Test model
`tests/test_frontend_moe.py` `_MoE` (line 29): `Embedding` -> `router = Linear(w, members)` -> sigmoid/softmax -> `topk(k)` (plus bias/group variants) -> a dispatch via index ops (`batched`: `repeat_interleave` + gathered matrices + `bmm`; `scattered`: `argsort` + `index_add_`) over stacked parameters `up (members, 2w, w)`, `down (members, w, w)` -> residual -> head. Tests: `test_topk_dispatch_traces_as_a_route_over_grouped_members` (45), `test_routed_members_get_their_exposure_along_the_member_count` (`axes={"width":(8,16),"members":(4,8)}`, asserts `eps["members"] == -0.5`, "exposure k / N").

### 3.2 Ground truth (torch)
tokens x (T,d); logits = x W_r^T (T,E); scores s=sigmoid(logits) (T,E); top-k indices e(t,j) (k per token); weights w(t,j) = s(t,e(t,j)) / sum_j s (normalised) * scale; expert e computes f_e(x) = down_e(act(up_e x)); y_t = sum_j w(t,j) f_{e(t,j)}(x_t). Each token selects k of E experts: expert e sees on average B*T*k/E tokens per step (data exposure B k / E).

### 3.3 Step trace
1. **Rewrite before tracing** (`trace` runs `topk_dispatch.canonical_routes(gm, record)`, topk_dispatch.py:786): for each `topk` node whose axis is the output axis of a linear map (`router_axis` :117, `off_members` :144: "a top-k off a linear map's output axis is no token-choice dispatch" else rejects), `_Region` (:200+) certifies each index tensor as a slot tensor (`Slots(quantity, order)` sort permutations / inverses; `Weight(normalize, scale, eps)`), and `rewrite` (:735) replaces the weighted slot sum by `route(scores, values, k, normalize, scale, bias, eps)` over dense `grouped_linear(x, W, batched)` member evaluations (`emit` :765, `routes_experts` :170 supplies the routing evidence: a gate/gather of an expert computation). Anything outside the certified index algebra rejects (e.g. `histc`-based grouped_mm, tests/test_frontend_moe.py:~224). **The experts axis is identified by structure: it is the router linear's output axis that top-k selects over.** (topk_dispatch.py:117-141; `routes_experts` 170.)
2. Router: `linear_module` (frontend.py:6291): out = `self.dim(members sizes per build)` = **members Dim `E`** (Mono: members^1 when `axes` includes members; fixed `f4` else), `Param(out=(E,), in=(w,))`: router fan_in = w.size, fan_out = E.size. Output axes `[... , feat E]`. sigmoid -> `act` op (dims (E,)); softmax -> `feature_softmax`.
3. Flattening `h.reshape(-1,d)`: `reshape` frontend.py:9034: `parts[0].role=="batch"` and rest pos -> `Axis("batch", merged=((batch,B),(pos,T)))` (9070-9078); `flattened=True`; no engine op (tokens-as-rows view): the token axis is a batch axis in the frontend.
4. Experts: `grouped_linear(x, up, batched=False)` -> `Grouped.trace` (primitives/grouped.py:150): `group, out, inp = builder.dim(*(s[k] for s in shapes)) for k in 0..2` from the weight's (G,out,in) shape (**no name; the first axis of a 3-D parameter is the group by the call's contract**); `feats == (inp,)` (broadcast) or `(group, inp)` (batched, requires `x.axes[-2].dim == group` :158); `builder.g.grouped(...)` -> `Grouped.grouped` (grouped.py:98): `Param(out_dims=out, in_dims=in, group_dims=(group,))`, `Op(kind="grouped", attrs={batched})`. **fan_in(expert) = total_size(in_dims) excluding the group; the experts Dim lives in `group_dims`** (grouped.py doc: "the fans exclude the group"). Output axes `[..., feat E, feat out]` (broadcast) or `[..., feat out]` (batched). `up` outputs (E, 2w) -> chunk/gate/act ops (`mul`, `act`) act per member; `down` batched.
5. `route(...)` -> `Route.trace` (route.py:763): `over = scores.axes[-1].dim` (the members Dim; same Dim object as the grouped group by F3 identity), `values.axes[-2].dim == over` required (779); `top = builder.dim(*k per build)` (a Dim: executed k and its growth); `Route.route` (route.py:563): `Op(kind="route", inputs=(scores (E,), values (E,*d)), dims = values.dims[1:], attrs top=k Mono, top_dim, normalize, factor, eps, ...)`, requires `k.le(E.size)`, `over.base_size` and k base exact; `**_exposure(name, k, over, support_base)` (route.py:825): `Exposure(k - over.size, Fraction(top_base, over.base_size))` = exposure **scale k/E as a Mono, constant k0/E0**.
6. `refresh_routed_support(graph)` (route.py:853): for each `over` in {route groups}: `carried_selections(graph, over)` (route.py:1146) walks ops in reverse and assigns each tensor the route whose selection its gradient is supported on, using `Primitive.local_along(op, over, i)` (Route.local_along route.py:612: `dim != op.inputs[0].dims[0]`; Grouped inherits `MatrixUse.local_along`: `dim not in summed_side(op)`; Contract: `dim not in op.attrs["over"]`) and `onset.invariances`; every parameter use with `over in op.param.shape` and a carried route gets `attrs support_over=over, support=k, exposure_scale, exposure_constant, support_spreads, private_input`. **Per-parameter exposure is derived from the graph: "parameter has the routed Dim among its shape, and its output gradient carries the route's selection".** Router matrix: spans the members (not `member_share`, param_geometry.py:~429) so gets exposure 1; `up`/`down`: exposure k/E.
7. Rule consumers: `param_geometry.member_share/op_share/use_terms` (param_geometry.py:421-446): per-step outer-product terms of a routed member = uses + exposure scale (base * constant), the P_eff of sign-like updates and Adam's eps scale; `claims.ROUTE_BACKWARD_VALUES` (route.py doc :24-26) = values' gradient RMS carries k/E. Test asserts `eps` exponent along `members` = -0.5 for `up` and `down`.
8. Output axes `values.axes[:-2] + values.axes[-1:]`: the E axis disappears (summed), dims `values.dims[1:]`.
9. Which axes grow with width: `w`, `out` (2w, w) width^1, E fixed unless the `members` scaling axis is traced, k fixed unless varied (here fixed: exposure k/E = members^-1). In the model_zoo/primitive conformance graph (`route.moe_block`, route.py:808-818, axes `("width","experts")`) E is declared `g.dim("experts", experts=1)` by hand.
10. Soundness: `index_map` of Route = `position_wise` (route.py:443) -> extents trivially kept; corpus covers route via `conformance_cases()["route"]` (`moe_block`); the dispatch rewrite itself is checked only by the trace's graph-equals-model check (tests/test_frontend_moe.py docstring: "Every trace runs the graph-equals-model check"); nothing in soundness compares "expert e sees B k/E tokens" (that is a stated assumption: `BALANCED_EXPOSURE`, route.py:895 `support_stated`).

### 3.4 Ground-truth box
```
experts axis E (group), router output axis; expert weights W_e in R^{out x in} for e in [E]; fan_in = in (NOT E*in), fan_out = out
exposure per expert: fraction k/E of tokens (balanced assumption); gradient of W_e supported on selecting tokens; Adam eps / sign-update P_eff scale with B*k/E
router weight: fan_in = d, fan_out = E; sees every token (exposure 1); k=1 + renormalise => no gradient
scaling: exponent(E), exponent(k) independent; exposure exponent = exp(k)-exp(E); expert width dims follow width
combine: y = c * sum_{e in topk} w_e f_e, w_e ~ s_e/S (normalised) => 1/k each; selected outputs uncorrelated at init => k^(-1/2)
```
Hand knowledge relied on: `router_axis` (topk_dispatch.py:117) and the whole slot/index algebra (`Slots`, `Weight`, `_Region`, `SELECTION_KEEPS`, `GATES` :~140-160); `Grouped.trace` group = axis 0 of a 3-D parameter (grouped.py:150-160); `Route.trace` axis conventions (route.py:776-780); `local_along` of every primitive for `carried_selections`; `Route.route`'s `scores.dims == (over,)`, `values.dims[0] == over`; F3 Dim identity for `over`; `_exposure` k/E formula and "balanced exposure" assumption.
Discrepancies / limits (CONJECTURE, unexecuted): (a) the experts axis is recovered only through `top-k -> linear output axis` (expert-choice routing and k-max pooling are rejected, topk_dispatch.py:~48-55 `EXPERT_CHOICE`, `NOT_ROUTING`); (b) expert Dim aliasing with a width Dim at all builds (F3) would make `x.axes[-2].dim == group` accept the wrong axis; (c) the exposure constant k0/E0 uses base sizes (`routed_share` param_geometry.py:399 refuses non-integral shares), i.e. an exact rational must be reconstructed from builds; (d) `tests/test_frontend_moe.py:206` shows the engine's exposure is tested for the `members` axis only on `eps`, not on lr/init.

---

## Cross-case observations for a named-axis / dimension-type calculus (PROVED unless marked)
1. Axis identity today = (role string from user layout letters or from per-op propagation) + (size tuple across builds). No axis has a name carried through ops; the soundness corpus hand-names Dims (`g.dim("heads", groups=1)`, grouped.py:177) while the frontend auto-names `n<base>`. Same torch sizes -> same Dim (F3).
2. Per-axis scaling exponents live only on feature `Dim.size` Monos; position-axis extents are count expressions with separate machinery (`graph.count_value`, `Graph.position_extents`, `Context.position_count`), and the conv/pool/unfold/slice/mul/floordiv arithmetic is re-implemented in four places (graph.py:72, index_maps.py:360-400 core encoding, unfold.py:76, frontend.py 9391/9438/6407).
3. Index maps exist per primitive (`Primitive.index_map`, `axis_links`, `local_along`, `sources`, `output_layout`), each hand-written; heads, groups, experts, taps are *only* distinguished by which primitive consumes them (Contract `over`, Expand `sources`, Grouped `group_dims`, Route `over`), never by a type.
4. `check_extents` compares only "the position axis" (one per tensor, index from `position_axis`); feature-axis factorisations (heads x d, C x taps, experts) are not extents and are checked only through `check_local_along`/`axis_links`/provenance (tests/test_provenance.py:711) and graph-equals-model.
