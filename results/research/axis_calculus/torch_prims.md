# What a generic index-map rule for the frontend can rest on (torch primitives)

Sources: torch 2.13.0+cu130 at `C:/Users/ASUS/AppData/Local/Python/pythoncore-3.14-64/Lib/site-packages/torch` (below `T/`).
Engine at master c2b094b52a. Read-only; nothing run. Labels: QUOTED (path:line), PROVED (argument given), CONJECTURE.
Prims = `T/_prims/__init__.py` (P), refs = `T/_refs/__init__.py` (R), decomps = `T/_decomp/decompositions.py` (D),
metas = `T/_meta_registrations.py` (M).

## 1. The primitive set torch decomposes shape/view/index ops to

### 1.1 View prims (P:`__all__`, 142-150) and the index map each denotes
QUOTED P:142-150: `as_strided, broadcast_in_dim, collapse_view, conj, expand_dims, "slice", split_dim, squeeze, transpose,
view_of, view_element_type`; shape prims `collapse, cat, reshape, rev`. There is NO `prims.slice`: "slice" is a dangling
`__all__` entry (grep finds no definition; P:147 carries a `bad-dunder-all` suppression). Slice/narrow go through
`as_strided` (below). Every view prim's meta computes its result via `a.as_strided(new_shape, new_strides, offset)`
(P:1233-1262, 1612-1630, 1657-1675, 1695-1712). Strides alone are therefore the common denominator, but each prim
fixes a *named* map. With o = output coordinate, i = input coordinate:

| prim | index map (PROVED from the quoted meta) | evidence |
|---|---|---|
| `transpose(perm)` | out_k = in_{perm[k]} (axes permuted, extents `shape[perm[k]]`) | P:1695-1712: `new_shape[idx]=a.shape[dim]` for `idx,dim in enumerate(permutation)` |
| `broadcast_in_dim(shape, bdims)` | in_m = o_{bdims[m]} if a.shape[m]!=1 else 0; unlisted dims are new, stride 0; bdims strictly ascending (no reorder) | P:1337-1352 "Assigns a stride of zero"; P:1316-1325 ascending check; doc P:1390-1400 |
| `expand_dims(dims)` | insert size-1 axes = `broadcast_in_dim` (Python helper, not a prim) | P:1577-1600 |
| `squeeze(dims)` | drop size-1 axes (coordinate 0) | P:1657-1675 |
| `split_dim(dim, outer)` | in_d = o_outer*inner + o_inner, inner = L/outer, divisibility required | P:1603-1630: strides `(stride*inner, stride)`, error "outer length divides it with a remainder" |
| `collapse_view(start,end)` | o = sum_k in_k * prod(later extents in the run), legal iff `stride[i]==stride[i+1]*shape[i+1]` (or a size-1 neighbour, or numel 0) | P:1429-1500, doc P:1540-1546. Doc says "end (exclusive)"; code uses `shape[start:end+1]` (P:1418): inclusive. Doc/code disagree. |
| `collapse` (shape prim) | same map, but copies when strides do not nest | P:1827-1850, R:3236-3257 (`flatten` tries view, else `prims.collapse`) |
| `as_strided(size, stride, off)` | storage index = off + sum o_k stride_k; the map is NOT named | P:1234-1272 |
| `cat(dim)` | out[o] = in_t[o - prefix_t] on the t-th slab of dim; extent `sym_sum` of the slab extents | P:1859-1888 (`new_shape[dim]=torch.sym_sum(sym_sum_args)`) |
| `rev(dims)` | o -> n-1-o | P:1942-1960 |
| `reshape` | flat row-major index preserved (see 2) | P:1910-1935 |

### 1.2 Ops with no prim: as_strided decompositions, and how to recover a named map
- slice (dim,start,end,step): `as_strided(sizes, strides*step, offset + start*stride)`, extent `(len + step - 1)//step`
  (D:755-805, QUOTED D:799). Recovery: if strides are those of the input with `stride[dim]*=step` and offset
  `+= start*stride[dim]`, the map is o -> start + step*o. This is a *decode* of (offset, stride) against the input's own
  strides and works only because the input strides are known; as_strided itself is not decodable in general.
- narrow: `as_strided(shape with new length, same stride, offset + stride[dim]*start)` (R:3286-3320). chunk = list of
  narrows (R:3214-3233); `split_with_sizes` = as_strided per piece with offset += stride*size (R:4429-4458). Map: o -> start_t + o.
- `Tensor.unfold(dim,size,step)`: `as_strided(shape+[size], strides+[stride[dim]], ...)` with `shape[dim]=(L-size)//step+1`,
  `strides[dim]*=step` (QUOTED R:3860-3866 `_get_unfold_shape_stride`). Recovered map: out[..,w,..,k] = in[..,w*step+k,..].
- `repeat` is NOT a view: unfold_copy of an expanded tensor, permute by sorted strides, reshape (R:3872-3926). The reshape
  crosses the unfold boundaries, so the decomposition obscures the map; the named map is o -> o mod n per axis (CONJECTURE
  from `target_shape = padded*repeat`; PROVED easy: tiling = in[o mod n]).
- `roll`: not a roll primitive: `a.index_select(dim, fmod(start + arange(size), size))`, `start=(size-shift)%size`
  (QUOTED R:4141-4143), multi-dim by recursion, dims=() by flatten/roll/view (R:4126). Map: o -> (o - shift) mod n.
- `stack`: `cat` then `view` (split_dim) when dim < ndim, else `cat` of unsqueezed (R:4191-4210).
- `flatten/view/reshape/unflatten/ravel`: `collapse_view`/`split_dim`/`prims.reshape` (R:3236, 4013-4078, 4248-4252).
- `permute/transpose/movedim/t/T`: `prims.transpose` (R:3519-3523, 4855-4868; movedim R:5697).
- `unsqueeze`: `prims.expand_dims` (R:4937-4946); `expand`: `prims.broadcast_in_dim` after `sym_or(x==1, req==x)` check (R:3136-3205).
- `pixel_shuffle` = view(split) + permute + reshape(merge) (QUOTED R-nn:`_refs/nn/functional/__init__.py`:1279-1301): a pure
  mixed-radix split/permute/merge (see 2).

### 1.3 Pad / conv-like / pooling / resampling (ATen-level, via index tensors from iota)
- Constant pad: `constant_pad_nd` = negative pads become `narrow`, positive: fill `empty` then `copy_to(narrow(output), input)`
  (R:3030-3111). Map: out[o] = in[o - lo] on [lo, lo+n), else the constant. Equivalent to `cat([fill, x, fill])`
  (PROVED, same support and values). New extent `n + lo + hi` (R:3077).
- Reflection/replication pad: `aten._unsafe_index` with per-dim iota-derived index: reflect
  `middle - 1 - (middle - 1 - |j|).abs()`, replicate `clamp(j, 0, middle-1)`, j = arange(-left, middle+right)
  (QUOTED D:5454, 5471). Piecewise-affine, data-independent.
- im2col (F.unfold/nn.Unfold): `F.pad`, then advanced index `padded[:, :, rows, cols]` with
  `rows = arange(0, blocks, stride)[None,:] + arange(0, k*dil, dil)[:,None]` (D:928-946, 1016), permute, then
  `reshape(N, C*kh*kw, nbh*nbw)` (D:1018-1021). Output extent per dim `1 + (L + 2p - dil*(k-1) - 1)//stride` (QUOTED D:978-980).
  QUOTED D:928: "`blocks_d = input_d + padding_d*2 - dilation_d*(kernel_d-1)`"; map in[l*s + k*d - p].
- col2im (F.fold): reshape (split) + permute + `_unsafe_index_put(..., accumulate=True)` (scatter-add) + negative `F.pad`
  crop (D:1100-1122). It is the adjoint of im2col; the index map is the same, direction reversed.
- conv: no decomposition in `_decomp` (aten.convolution stays core-ATen); only the shape formula exists. QUOTED
  M:2584: `return (ln + 2 * p - d * (k - 1) - 1) // s + 1`; transposed M:2586-2600:
  `(ln - 1) * s - 2 * p + d * (k - 1) + op + 1`; channels `weight.shape[0]` or `groups*weight.shape[1]`; check
  `weight.shape[1]*groups == input.shape[1]` (M:2610-2614). Semantics (CONJECTURE, standard): conv = im2col index map
  composed with a contraction over (c_in/groups, taps); groups = split_dim on both channel axes.
- max_pool: pad with -inf (asymmetric for ceil_mode), then gather with
  QUOTED D:2976 "`idx[out_pos, ker_pos] = out_pos * stride + ker_pos * dilation`", reduce over kernel axes (D:2906-3040).
  Output extent QUOTED M:4899-4935 `pooling_output_shape_pad_lr`: `div_rtn(L + pl + pr - dil*(k-1) - 1 + (stride-1 if ceil_mode), stride) + 1`, minus 1 when `(out-1)*stride >= L + pl`.
- adaptive_avg_pool: when `in % out == 0` it IS avg_pool with stride in//out, kernel `in - (out-1)*stride`
  (QUOTED D:2803 area, "Optimisation"); otherwise ragged windows `start=floor(i*in/out)`, `end=floor(((i+1)*in+out-1)/out)`
  with lengths differing per output: not an affine map (D:2830-2870).
- interpolate nearest: `_unsafe_index` with `int((arange(osize)+offset)*scale)`, scale=isize/osize or 1/scale_factor
  (QUOTED D:3651). Float arithmetic. Output size `sym_int(input*s)` for non-integer scale (QUOTED D:3565).
  Bilinear: 2^n gathers at `x`, `min(x+1, size-1)` + lerp weights (D:4562-4650): a weighted sum of index maps (not a single map).
- Gather family: `index_select(dim, idx)` = `x[(slice(None),)*dim + (idx,)]` (R:4377-4392); `embedding` = `index_select`/`weight[indices]`
  (QUOTED D:1364-1383); `take_along_dim` = broadcast + `gather` (R:4983-5020); `index_add` = clone + `index_add_` (R:4358);
  `aten.index` meta: boolean mask indices call `index.nonzero()` (QUOTED M:3763: `result.append(nonzero.select(1, j))`);
  advanced-index subspace placement rule `has_contiguous_subspace` (M:3777+).

### 1.4 Instruction set implied by 1.1-1.3 (for item 4)
Nine named view maps (transpose, broadcast_in_dim/expand_dims/squeeze, split_dim, collapse, cat, rev) + one affine-window family
(slice, unfold, pad-as-cat, strided/dilated windows) + mod (repeat, roll) + clamp/abs reflect (pads, nearest) + gather by an index
tensor, which for the above (roll, im2col, pads, nearest, max-pool windows) is an index tensor built only from `arange`
(CONJECTURE that these are all recognisable as iota-affine by symbolic evaluation of the index subgraph; the engine already does
a related thing: `fixed_index_table`, frontend.py:9951).

## 2. Reshape = mixed-radix merge/split; when it is not

Setup. In shape (a_1..a_m), out shape (b_1..b_n), P = prod a = prod b > 0. Torch's reshape preserves the row-major flat index
r (P:1910-1935 and R:4013-4078: contiguous strides, copy otherwise). Let A = {a_1...a_k : 0<=k<=m} (prefix products incl. 1 and P),
B likewise. Both are chains under <=.

Torch's algorithm (QUOTED R:3928-4010, `_reshape_view_helper_core_alg`): for each output length, accumulate input dims
until `accum % length == 0`; if more than one input was accumulated, `flatten` (collapse) them; then if `accum != length`
`prims.split_dim(a_, idx, length)`; tail size-1 dims are squeezed/`split_dim`ed. So every reshape is factored as
sequences of `collapse_view`/`collapse` and `split_dim`. QUOTED R:3931-3943: "greedily construct the desired dimensions...
accumulating dimensions of the original tensor". (The flatten may copy: R:3992-3999.)

**Theorem 1 (common digit string).** The reshape is a pure split/merge of whole digits iff A u B is a divisibility chain
(totally ordered by |). PROVED.
- (=>) Suppose c_1..c_p is a digit sequence (radices) with each a_k a product of a contiguous run of c and each b_j likewise.
  Then every element of A and of B is a prefix product of c, and prefix products of one sequence form a divisibility chain.
- (<=) If A u B = u_0 | u_1 | ... | u_p, set c_t = u_t/u_{t-1}. Each a_k = A_k/A_{k-1} is a ratio of two chain elements, hence a
  product of the c_t between them; same for b_j. With r = sum_t d_t u_{t-1}, d_t = floor(r/u_{t-1}) mod c_t, the input coordinate
  i_k and output coordinate j_l are each the mixed-radix number of a contiguous run of digits. Hence the reshape = split of
  every input axis into its digits, then merge of digit runs into output axes. Every digit belongs to exactly one input axis (its label).
- Failure: if x in A and y in B with x not| y and y not| x, no common refinement exists (it would contain both as prefix products).
Examples: (6,4)->(2,12): A={1,6,24}, B={1,2,24}, chain 1|2|6|24, c=(2,3,4): j_0 = floor(i_0/3) (a digit of axis 0 only), j_1 = (i_0 mod 3)*4 + i_1 mixes
axes 0 and 1: a merge-after-split that crosses the input boundary but is still digitwise. (2,3)->(3,2): A={1,2,6}, B={1,3,6}, 2 and 3 incomparable:
j_0 = (3 i_0 + i_1) // 2, j_1 = (3 i_0 + i_1) mod 2, a carry, no digit decomposition. (pixel_shuffle: chain.)

**Theorem 2 (independent segments).** Let C = A n B (common prefix products, as numbers). Between consecutive common values c<c' the dims
on both sides have equal products c'/c; segments are independent: the coordinates of a segment depend only on the same segment of
the other side. PROVED: r is a mixed-radix number in which the digits above and below the segment are fixed by the other segments'
coordinates since the cut value is common. Inside a segment with one input axis: a pure split; with one output axis: a pure merge;
with >=2 on both sides and no common interior cut ("crossing" segment): either Theorem-1-chain (digitwise crossing), or a carry reshape.
Torch's algorithm (merging as many as needed before splitting) always succeeds since merge-all-then-split is valid inside a segment (PROVED: flat index map).
Size-1 dims are the degenerate chain elements (u = u): they add/remove no digit (`inserted` axes in the engine).

Label consequences (PROVED from Theorem 1/2; the policy part is a design decision):
1. Digit provenance is exact: each output axis's digits come from named input axes; a split piece is `(axis, digit range)`, a merge is a tuple of such pieces.
2. A pure split keeps the label; a pure merge of one label keeps it; any other merge needs a role-join policy (token merge
   "2x2 positions folded with channels -> features" is a join(pos,feat)=feat decision, not derivable from the index map).
3. In a carry segment there is no per-digit provenance: the output axis depends on all input axes of the segment; only the segment-level label join is available.
4. Symbolic extents: Theorem 1 needs divisibility between extents; for monomials in the scaling axes it is syntactic (B*T | B*T*D), for floors/convs it is undecidable (a guard).

Engine today (QUOTED frontend.py:8956-9100 `reshape`): matches input/output axes into groups of equal size products at all builds (= Theorem 2
segments, using traced sizes, not symbols), output axes in a group take "the role of the group's largest input axis"
(frontend.py:9049-9050 `largest = max(group_in...)`), plus ad hoc `Axis.merged` provenance only for batch-led merges
(frontend.py:9020-9038; `Axis.merged` doc frontend.py:182-184). I.e. a hand-written, coarser form of Theorem 2 without digit provenance;
the `merged` record is exactly the digit list Theorem 1 produces generally.

## 3. Symbolic extents versus the engine's builds

QUOTED engine side: extents are already an expression language: `("add"|"mul"|"floordiv"|"mod"|"slice"|"resize"|"conv"|"pool")`
evaluated by `graph.count_value` (graph.py:70-103), scale-analysed in `counts.py` (conv/pool handled as `(source + O(1))//stride + 1`,
counts.py:113-125). The frontend constructs them op by op: `("conv", source, k, s, p, d)` (frontend.py:9400-9404, 6394),
`("pool", ...)` (9483-9490), `("add", ("floordiv", ("add", source, -size), step), 1)` for Tensor.unfold (9438),
`padded_extent` (frontend.py:233) etc. These duplicate torch's meta formulas by hand (conv formula appears in graph.py:94,
frontend.py:9382-9385, 9410-9413, primitives/unfold.py:88-92, spatial_pool.py:169 and torch M:2584).

QUOTED torch meta formulas to replace them: conv M:2584 above; unfold R:3865 `shape[dim] = (shape[dim] - size) // step + 1`;
im2col D:978; pooling M:4899-4935; slice D:799; cat `torch.sym_sum` P:1884; constant_pad R:3077; upsample D:3565 `sym_int(input_size*s)`.

How the engine traces: FX first, else `torch._dynamo.export(m, aten_graph=False)` with `use_duck_shape=False` (frontend.py:3071-3077); the result
holds torch-level calls plus `sym_size.int` and scalar operators on SymInts (frontend.py:4829-4840 `read_axis`; `extent_expression` 4920). So the
input-axis extents already come out as symbolic scalar graphs; the engine re-derives per-op extents itself instead of reading the ShapeEnv's.

Could torch's ShapeEnv give each op's output extent as a sympy expression? Yes for input-derived axes (batch, seq, spatial):
under a `FakeTensorMode` with a `ShapeEnv`, `out.shape[i].node.expr` is a sympy expr (`FloorDiv`, `ModularIndexing`, `Where` exist:
`T/utils/_sympy/functions.py`:206 `class FloorDiv`, 330 `class ModularIndexing`, 399 `class Where`; `x.node.expr` is read in
symbolic_shapes.py ~1586). CONJECTURE that conv/unfold/pool outputs then print as e.g. `FloorDiv(s0 + 2p - d(k-1) - 1, s) + 1` with ints folded.
Using it needs the exported graph at op level (needs meta on every op of the user's model: metas exist for the whole core-ATen set).

Obstructions (each QUOTED or PROVED):
1. **Width axes are never symbolic.** QUOTED `T/_dynamo/config.py`:222 `force_parameter_static_shapes = True`, 227
   `force_nn_module_property_static_shapes = True`; and PROVED by construction: `nn.Linear(d, 4d)` is built from Python ints before any trace, so
   feature extents are fixed integers in the weights. They are what the multi-build `law`/`probe_law` (frontend.py:4601-4655) reads
   (power laws in the scaling axes, a third build to check). Symbolic shapes replace the multi-build reading only for input
   axes, not for width, depth or heads. (The builds also read how an input-axis extent depends on a scaling axis.)
2. **0/1 specialization.** QUOTED `T/fx/experimental/symbolic_shapes.py`:5629 `if val in (0, 1) and specialize_zero_one:` returns the literal;
   the engine already hits it ("Dynamo erases size-1 extents", frontend.py `unit_batch`, 8990-9000, 9080). Mitigation: examples >= 2, or
   `backed_size_oblivious`/`mark_unbacked`, which change semantics (guard_or_false/guard_or_true paths in metas, P:1316-1360).
3. **Duck shaping**: equal sizes share a symbol unless `use_duck_shape=False` (QUOTED symbolic_shapes.py:3951; engine patches it, frontend.py:3071).
4. **Guards/specialization**: Python control flow on sizes adds guards or specializes (metas use `guard_or_false/true`, symbolic_shapes.py:1567-1580);
   the expression is then valid only on the guarded region (e.g. kernel > padded input; conv check M:2640+). The extent expression is a *piecewise* statement.
5. **Data-dependent shapes**: `nonzero` meta raises unless an assumption flag is set (QUOTED M:3721-3728), bool-mask index calls `nonzero` (M:3763),
   `repeat_interleave.Tensor` needs `output_size` (M:3682-3685), masked_select, unique: extents are unbacked symbols `u0`; no function of the input extents.
6. **Non-rational arithmetic**: float scale factors `sym_int(input*s)` (D:3565), nearest `int((o+offset)*scale)` in float32 (D:3651), adaptive pooling
   ragged windows (D:2830+): extents/maps are floors of real products; the engine's `("resize", ...)` kind is `floor(count*factor)` (graph.py:82-83).
7. **Symbolic divisibility** for reshape (Theorem 1) is a guard/`CleanDiv` question, not an expression (`T/utils/_sympy/functions.py`:551).
8. Backed sizes carry hints: graph is valid for the hint's region; the engine's third-build "rounded power law" cases (frontend.py:4693-4715) have no symbolic analogue.

## 4. Conclusion

### 4.1 Minimal index-primitive set (output coordinate o as a function of input coordinates; extents symbolic)
1. `perm(sigma)`: o_k = i_{sigma(k)}.
2. `bcast(bdims)`: i_m = o_{bdims[m]} (size-1 -> any length; new dims inserted; squeeze/unsqueeze/expand are instances).
3. `affine-window(dim, start, step, len)`: o -> start + step*o; len = ceil((end-start)/step). (slice, narrow, chunk, split piece, select (len 1 then squeeze), rev (step -1).)
4. `radix(split or merge, radices)`: Theorem 1/2 digit maps (split_dim, collapse, reshape, view, flatten, unflatten, pixel_shuffle, stack-as-view); carries (non-chain) as a segment merge+split.
5. `concat(dim, extents)` (cat, stack, pad-with-constant, chunk adjoint, hstack...); constant pad = concat with fill slabs.
6. `window(dim, k, stride, dilation, pad)`: new axis k plus output axis l with in = l*stride + k*dilation - pad (+ padded-slab fill): Tensor.unfold, im2col, conv taps, pooling windows, col2im (adjoint), conv_transpose (adjoint with `(L-1)s - 2p + d(k-1) + op + 1`).
7. `modular(dim, n, shift)`: o -> (o - shift) mod n and its tiling form o mod n (roll, repeat/tile, circular pad).
8. `piecewise-affine index (clamp/reflect/floor-scale)`: reflection/replication pad, nearest upsample (integer scale: floor(o/s) = repeat_interleave); bilinear = weighted sum of two of these per dim.
9. `gather(dim, idx)` / `scatter-add` with an index tensor: data-independent when the index subgraph is iota-affine (all of 6-8 are special cases), data-dependent otherwise.
The first five are exactly torch's view prims + cat (Section 1.1); 6-9 are ATen/decomposition-level index tensors built from `arange` (1.3).

### 4.2 Outside the set
Gather/index by data (token ids as indices: embedding, index_select, take_along_dim, advanced indexing with tensors), bool-mask select (nonzero, masked_select),
sort/argsort/topk indices and what they select (`sort` permutes by data; topk has static k but data-chosen positions), unique, adaptive pooling with
ragged windows (index tensor depends on in/out only, so it IS data-independent but not affine: needs a per-output table or floor-of-rational map; CONJECTURE: representable as
a fixed table, as the engine does for `fixed_index_table`), float-scale interpolation (floor of real product; exact only for rational scale), scan/cumsum (prefix relation,
engine relation "prefix" index_maps.py:100), attention score pairs (contraction, not index map), `repeat_interleave` with tensor repeats.
Also the engine-level execution lowering (layouts, physical axes, `materialize_layout`) is not an index-map question.

### 4.3 What fraction of the frontend per-op table is mechanical (CONJECTURE, with reasoning)
Counted (from the `def` list): the view/shape/index/pad handlers are about 1,440 lines of 10,287 (reshape+regroup 356, unfold/pool/conv 169+87,
concat/repeat/copies 220, getitem/index/gather/crop 375, pad/interp/roll 209, unsqueeze 25), ~14% of the file.
Within them, three jobs are mixed: (a) deciding output axes' roles/extents from the input axes and the op's parameters; (b) lowering to the executor graph
(`g.reshape/slice/unfold/spatial_pool`, `materialize_layout`, `physical_axes`, `storage_axes`, executor-order bookkeeping); (c) refusals for unsupported
cases (runtime-extent slices, size-1 erasure, per-build differing literals). My estimate: (a) is 50-65% of those lines and fully mechanical given Theorem 1/2
digit provenance + extent expressions from torch's metas + a role-join policy (data); (c) about 15-20%, mostly derived by the same checks
(divisibility/guard failures, data-dependent index); (b) 20-30% stays per-op unless the executor primitives are also expressed by index maps.
Hence ~45-55% of the handler lines (about 7% of the file) are replaceable by one rule reading an index map; the remainder is layout lowering, which the question
did not include. The reshape handler's policies "role of the largest input axis" and `Axis.merged` (batch-only digit provenance) are the clearest cases the generic rule subsumes
(it would carry provenance for every merge/split, not only batch-led ones). Role-join for pos x feat (token merge/space-to-depth) is an assumption to state, not a derivation.

Where a generic rule needs verified-core status (CLAUDE.md): the digit-chain test (Theorem 1), segment partition (Theorem 2), and extent algebra
(floor/mod soundness) are small decision procedures; per the project's rule they belong in executable Lean in `formal/TensorEngine/Core/`, not a Python twin.
