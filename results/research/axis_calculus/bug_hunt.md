# axis_calculus bug hunt (master c2b094b52a)

Every finding is UNEXECUTED: read from the code only, nothing run. Labels: QUOTED (path:line), PROVED (follows from the
quoted code alone), CONJECTURE (needs a run or code I did not read). Already fixed and not re-reported: #702 (channels-first
extents compared at `recorded_index`), #697 (split-taps unfold listed uncompared).

## Part 1. soundness.py: every reason an extent / index map is NOT compared

`check_extents` (soundness.py:338) compares a tensor's derived position extent with the executed axis only when
`unchecked_extent` (:325) returns None. Reasons, with the constructs that reach them:

| # | reason (path:line) | reached by | hides a risk? |
|---|---|---|---|
| R1 | "not derived": `extents(graph)[t].axis is None` (:328) | QUOTED tests/test_soundness.py UNCHECKED_EXTENTS: outputs of reshape, spatial_pool, spatial_transform, linear (conv channel-first); inputs of linear, position_reduce, reshape, spatial_pool, spatial_transform, unfold | YES, the big one (below) |
| R2 | "a feature axis or no batch axis leads": `position_axis(t,x) is None` (:331, :132-143): layout[0] != "batch", or `lead` is None (a feature axis precedes a position axis) and no `recorded_index` | any tensor with a non-trailing feature axis and no recorded tuple entry; none in the corpus (UNCHECKED_EXTENTS has no such row) | yes, latent: any new op of that shape is silently uncompared |
| R3 | "no executed value at this shape": `_evaluable` false (:313-322) | a Mono other than `graph.seq`; an ("input",..) key missing from `ctx.position_extents`; ANY leaf that is not int / Dim / Mono / tuple: the string "batch" (a Count over the batch axis, graph.py CountExpr), a float or Fraction operand such as ("resize", src, 2.0) | yes for batch-count and resize extents; not in the corpus list either, so unseen |
| R4 | `check_index_map` returns None unless `positions(op.output,out) == 2` (:222) and skips each input with `positions != 2` (:250) | every op whose output or input is channels-first, a 2-D grid (lead 3 with a recorded layout) or has lead None | yes: no position-read check at all for the spatial family |
| R5 | `Skipped("a feature axis precedes a position axis")` for rows / keeps / gathers (:367) | QUOTED SKIPPED: spatial_transform, reshape | same family as R1 |
| R6 | `Skipped("... Map.through")` (:285) | stream_map | read comes from the graph, not this op |
| R7 | extents compared only at ONE executed seq (`site.seq`, :350) | everything | a wrong derived extent that equals the executed value at that one size passes: a literal 8 where the truth is T//2 at T = 16, ("add", T, T) vs ("mul", T, 2) is fine but `T` vs `T*1` vs a fixed int equal to the size is not told apart. `_evaluable`/`count_value` return an int unchanged (:316). The #702 fix moved the corpus grid to 4 x 4 for exactly this kind of coincidence (grid 1) |

**R1 is the real gap.** PROVED from `index_maps._transfer` (:227-246): when `m` derives no axis, `recorded_axis` is
`_recorded_axis(op.output)`, which is None for ints, so the Extent is "not derived". Consequence: no soundness check ever
compares the extents of conv, pool, pad, interpolate, roll, unfold or physical reshape outputs. The frontend's
`runtime_position` formulas for those (`("conv",...)` frontend.py:6394 and :9398, `("pool",...)` :9494, pad :7475,
interpolate :7515, tensor unfold :9440) are checked only by the graph-equals-model `check=True` at the traced builds. A
formula that is right at the traced extents and wrong elsewhere (a stride/dilation swap at a size where they coincide, a
ceil_mode correction, the floor on a negative numerator) passes everything. Also three copies of the conv arithmetic
exist: `graph.count_value` (graph.py:94-96), the encoder's `("floordiv", ("add", source, shift), stride)` rewrite
(index_maps.py:387-390), and `counts.py` (:113-118, :155). Only the first is executed Python; whether the core's `/`
floors a negative numerator like Python `//` is CONJECTURE (not read, `formal/TensorEngine/Core` untouched). A differential
test of count_value against the core on negative numerators is the check.

## Part 2. Suspected bugs

### AB1. `fold_positions` refuses a fixed-int position lineage (valid model refused)
- frontend.py:9273-9274: `x.axes[k].runtime_position is not None` raises "grows or is read at runtime". An adaptive pool
  sets `runtime_position` to a plain int (frontend.py:9486-9487, `extent = ... size`), and frontend.py:9019 states "an int is
  a fixed extent, which cannot grow". The two guards disagree on what an int means.
- PROVED path: `flatten` (:9247) sends a group with a non-size-1 position axis to `fold_positions` (:9266-9267).
- Module (not run): `class M(nn.Module): pool = nn.AdaptiveAvgPool2d((6, 6)); fc = nn.Linear(C * 36, 10);
  forward: x = conv(x); x = self.pool(x); x = torch.flatten(x, 1); return self.fc(x)` (the AlexNet / VGG head). The pooled axes
  have `runtime_position` 6 and 6, `flatten(1)` has group (feat, pos, pos) with sizes 6, so `fold_positions` raises.
  `AdaptiveAvgPool2d(1)` is fine only because the size-1 group skips `fold_positions` (:9266). tests/test_frontend.py uses
  only adaptive 1 (QUOTED: lines 3320, 3430, 3477, 8929 are all (1,1)/(1,2)/1).
- Effect: refusal of a valid model (coefficient path unreachable). Confidence: high on the guard mismatch, medium that no
  other path rescues the AlexNet head.
- Fix direction: test `isinstance(runtime_position, tuple)` (as 9019) or `canonical_extent(...)` being non-int.

### AB2. Literal-only lineage tuples are never canonicalised outside `concat` (refusal, or a fake cross-attention)
- Only `concat` folds a literal lineage to fixed (frontend.py:9589-9592, `fixed = isinstance(canonical_extent(lineage), int)`).
  `flatten` builds `("mul", *sources)` whenever any source is non-None (:9254-9256), so flattening two int lineages gives
  `("mul", 7, 7)` or `("mul", 1, 1)`, a tuple that is a constant.
- Effects, all PROVED from the quoted lines:
  (a) reshape (:9019) raises "a position axis of traced extent 1 that its runtime extent can grow" for `("mul",1,1)`:
  `AdaptiveAvgPool2d(1)` then `.flatten(2)` then `.reshape(B, C)` / `.view(B, C)`.
  (b) `finite_key_count` (:245) raises "fixed-size key axis with a runtime-varying query axis" when the queries carry
  `("mul", 7, 7)` and the keys carry None, although the query count is the constant 49.
  (c) conversely `canonical_extent` does not fold `("conv", T, 3, 1, 1, 1)` to T, so queries from a padded 3-wide conv and
  keys from the unconvolved axis compare unequal at :249 and return a "finite key count" of T: a cross-attention marking on
  numerically equal extents (conservative, but it changes which attention rules apply).
- Minimal module for (a): `y = self.pool(x).flatten(2).reshape(x.shape[0], -1)` with `pool = nn.AdaptiveAvgPool2d(1)`.
  For (c): `q = conv3x3pad1(x)` flattened to tokens, `k = x` flattened, `F.scaled_dot_product_attention(q, k, k)`.
- Effect: refusal of a valid model (a, b), conservative structure (c). Confidence: medium (I did not read `squeeze`, which
  may route (a) elsewhere).

### AB3. `concat` along a batch/pos axis uses the torch dim as the stored axis even when the value is a pending permutation
- frontend.py:9596: `execution_axis = dim if x.physical_axes is not None or dim <= 1 else None`. For `physical_axes is
  None` the tensor is stored canonical (batch, pos, feat) but `permute` (:9223-9238) returns `replace(x, axes=axes)` with a
  lazily swapped batch/pos (`position_order == original_positions` holds when only one pos axis exists, and nothing checks
  the batch moved). `concat` never calls `position_layout`/`materialize_layout` on such operands (no call between :9541 and
  :9598), unlike `reduction`, `gather`, `spatial_unfold`.
- Module (not run): seq-first memory prepend, `h = x.transpose(0, 1)` (T, B, C), `h = torch.cat([cls.expand(1, B, C), h],
  dim=0)`. Axis 0 has role pos, `execution_axis = 0` = the stored batch axis, so the executor concatenates samples.
- Effect: the `check=True` graph-vs-model comparison should catch it (it executes at the traced builds), so a refusal with
  a misleading mismatch error, not a silent wrong graph. Confidence: medium (depends on the dispatcher not materialising
  `torch.cat` operands; `LAYOUT_TARGETS` lists cat as layout-handling, :417, so it does not).

### AB4. Merging the batch with a feature axis takes the role of the larger traced size
- frontend.py:9056-9058: `largest = max(group_in, key=order(ins[k]))`, `role = x.axes[largest].role`. A group (batch, feat)
  such as `(B, H, T, D) -> (B*H, T, D)` has no guard (the batch-merge branch :9042 needs all-pos parts; `regroup_features`
  :9170 only runs for a recorded physical layout). The output axis is "batch" if B > H at the traced sizes, else "feat":
  the same model graphs differently at batch 2 and batch 8.
- Module: manual bmm attention, `q = q.reshape(B * H, T, D)` after a `(B, H, T, D)` transpose.
- Effect: either a refusal from the graph-vs-model check (feat branch: a feature Dim of size B*H, a batch folded into
  features) or a head axis folded into the batch axis (batch branch). The role must never depend on the traced batch size.
  Confidence: medium-low (downstream guards may refuse both; no test covers this reshape: grep of tests for
  `reshape(B * ...)` finds none).

### AB5. A window mask at least as wide as every traced key count is read as causal
- frontend.py:6745-6760: the visible table is classified causal first (`torch.equal(visible, causal)`), window only if not.
  With a real window w >= keys in every build, `visible == tril`, so mode "causal" and `attending` counts grow with T.
  Mode equality across builds (:6765) cannot detect it. At a larger T the model's window caps the visible count; the engine
  derives a growing visible-count law.
- Module: sliding-window causal `F.scaled_dot_product_attention(q, k, v, attn_mask=window_mask(T, 128))` traced at T <= 128.
- Effect: coefficient path when seq is a scaling axis; the derivation should carry a stated "window not exceeded by the
  traced length" premise. Confidence: low-medium (identifiability limit, but nothing states it).

### AB6. Feature `Dim` identity is keyed by the per-build size vector alone
- frontend.py:4715-4718, `if sizes in self.dims: return self.dims[sizes]`. Two semantically different axes with equal
  size vectors across all builds (heads == head_dim at fixed sizes, a conv's `taps` dim == the channel dim, a depthwise
  conv's `inp` == `out_per_group` == 1 at :6358-6360) get one `Dim` object, so a tensor's dims tuple repeats it.
  Soundness already knows (`Skipped("... names several axes")`, soundness.py:423) and `feature_softmax` identifies its axis
  by `x.dims[-1] != over` (feature_softmax.py:91), `check_index_map` by `dims.index(dim)` (soundness.py:274, first match).
- Reshape grouping is disambiguated by the multi-build ratios only when the sizes differ between builds; for fixed
  numerically equal factors nothing does. CONJECTURE for a concrete wrong coefficient; the safe statement is that
  `dims.index(dim)` on such a tensor returns the first of two axes.
- Effect: soundness-check gap (the probes skip or probe the wrong axis); confidence low.

### AB7. Lower-value crashes and a stale comparison
- `repeat` (:9636) never reads `dim`; `x.repeat_interleave(2)` (flattening) has output rank 1, so `self.sizes(n, k)` at
  :9648 is an IndexError for rank >= 2 inputs (the batch axis raises a FrontendError first unless the batch is 1). Low.
- `unfold_module` (:6313) / `F.unfold` (:7081): a 1-tuple `kernel_size=(3,)` is kept as a 1-tuple, so
  `config["kernel_size"][1]` (:9395) is an IndexError, not a FrontendError (torch broadcasts the 1-tuple). Low.
- soundness.py:143: `position_axis` returns 1 for any layout-not-None tensor with `lead >= 2`, including a two-position
  grid layout (batch, pos, pos, feat). The extent is then compared with the first grid axis only. No corpus tensor has it
  (R4 means such ops are not index-map checked either). CONJECTURE.

## Part 3. The same axis fact computed twice, inconsistently

| fact | place A | place B |
|---|---|---|
| "is this position lineage a runtime (growing) extent" | frontend.py:9019 only a tuple | :9061/:9068/:9075 truthiness (int 0 would be falsy); :9273, :4902, :245, :8391 `is not None` |
| "which layout entry is the position axis" | index_maps.py:216-224 `_input_axis` (layout[1] unless a Dim) | index_maps `recorded_index` (the one non-Dim, non-batch entry) and soundness.py:132-143 `position_axis` (1 first, else recorded) |
| lineage of a concat/slice axis | `source_extent` (:9581, :9806-9812, :6845) | `runtime_position` (every other producer builds `Axis(...)` with only `runtime_position`, e.g. :9418, :9497, :6396, :7478), so `concat` falls back from one to the other (:9581-9584) |
| conv output count | graph.py:94-96 `count_value` | index_maps.py:387-390 encoder rewrite; counts.py:113-155 scale analysis |
| number of position axes | soundness.py:125-129 `positions` (layout lead, else min(count, 2)) | soundness.py:118 `lead` and the unconditional `1` of `position_axis` |

## Dropped (checked, no bug found)
Reshape greedy group search (:9033-9040): the two-pointer on reversed size vectors always ends at equality because the
totals are equal. `_permutation_order` (movedim, t, mT, negative dims). Pool / conv / unfold output formulas versus
`count_value` (argument order matches in all four producers). `canonical_extent` cancellation and equality (no two
different extents collapse; the only loss is AB2(c)). `_piece_range` / `concat_pieces` offsets. Merged-axis restoration
(:9050) under B == T coincidence (identical to a plain view).
