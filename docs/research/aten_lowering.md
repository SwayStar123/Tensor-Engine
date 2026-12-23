# Lowering traced ops through Core ATen

**Problem** (census `census_bfed589.json`, torch 2.14.1, 193 Core ATen overloads, public spellings): 0 derived, 13 hand,
97 refused, 83 no probe. 72 of the 97 refusals are `unsupported op <name>` (70 of them `_VariableFunctionsClass.<name>`):
the frontend maps
torch callables to builders one name at a time (`Tracer.call_function`'s arm chain), and the term language already has
the constructor most of them need.
**Target:** every traced call the frontend has no registered arm for is lowered to Core ATen and then to term constructors.
Knowledge stays in per-scalar-function laws and per-constructor rules (`compositional_rules.md` §1). The Core ATen opset
is closed and versioned with torch, so lowering into it covers the public functions that decompose into it.

## 1. Mechanism

**Per node, not whole graph.** The Dynamo trace stays. Only a node that would raise `unsupported op` is lowered:
`make_fx(call, decomposition_table=core_aten_decompositions())` on each build's recorded operands. The subgraph must
agree across builds up to extents, which the existing power-law read of extents and literals checks; otherwise it is
refused. Whole-graph `run_decompositions` would break the frontend's inputs: parameter and module identity, `multiplier`
calls, stack blocks, `detach` in post-autograd IR, and the registered terms (norms, sdpa, softmax) that steps 4-6 have
not replaced yet.

**Core ATen to term: four readers, keyed by family.**
- *(a) Pointwise* (`torch.Tag.pointwise`): `Co(key)`, where the key is the overload's packet name. The scalar registry
  maps it to a chart leaf (`Chart.Unary`, the registered activations) or to a definitional expansion over leaves
  (`expm1 = exp − 1`, `max(a, b) = (a + b + |a − b|)/2`, `clamp(x, a, b) = a + relu(x − a) − relu(x − b)`). With neither,
  it refuses and names the missing law. Inside one-leaf regions, `where(cmp(x, c), f(x), g(x))` is a piecewise chart, so
  decomposed activations (elu, threshold, hardswish, softplus's threshold) stay one region.
- *(b) Index-only ops* (one membership bit per Core ATen op): evaluate the op at every build on two injective integer
  encodings of each operand, arange and a fixed non-monotone permutation, both exact in int64. That gives an explicit
  index table (plus fill). Python proposes a composition of `Radix/Aff/Gat/Mod/Bc/Drop/Cat`. The core checks that the
  composition reproduces the table at every build. One reader replaces every view, pad, repeat, flip, roll, cat and
  split arm.
- *(c) Reductions and contractions*: a small table (`sum/mean/amax` → `Red`, `amin/var/prod/any` → expansions,
  `mm/bmm/addmm/convolution` → `Ein`).
- *(d) Multi-output nodes*: each `getitem` projection becomes its own term over the shared operands.

`run` executes the user's call; the term is used only for analysis. The graph-equals-model check (values and gradients at
every build) now also covers lowered nodes, so a wrong decomposition or table entry fails at trace time. Without the
core, lowering still runs, and the checks that need the core (index certificate, charts) refuse and say the core was
unavailable.

## 2. Increments

"Reach" means the calculus decides: either derived, or a refusal naming the missing certificate. "Derived" uses the
census definition. Rows are projected for the census probes after the probe-harness fix in Q5; they are not measured.

| # | lands | rows (D / R) | probes: novel · respellings | deletes from the frontend | core proves · stays stated |
|---|---|---|---|---|---|
| I1 | the per-node lowering; readers (a) without `where` and (c) without `Ein`; Scalar overloads → `Const`; creation ops → `Const/Draw/Pred` | 49 (44 / 5) | `expm1`, `sinh`, `F.elu`, `torch.var` and `amin` (refuse until I1b), `maximum(a, b)` · `clamp(x,-1,1)` / `hardtanh` / `minimum(maximum(x,-1),1)`; `cos(x)` / `sin(x+π/2)`; `2**x` / `exp(x·ln 2)`; `var` / its mean-of-squares spelling | the `unsupported op` fallback; `neg`, `SHIFTED_*`, `IDENTITY_METHODS`, `ACTIVATION_FUNCTIONS/METHODS` (registry keyed by ATen name); pow / rsqrt / log / clamp refusal arms; the `reduction` arm | each expansion is an `Ops` definition with a primcheck spot check against the torch op · CHART_LAW as now |
| I2 | detached indicators: comparisons, step leaves, indicator algebra, `where`, argmax ids | 42 (42 / 0) | `(x>0)*y`, `round`, `remainder(x,1)`, straight-through `x+(round(x)-x).detach()` · `where(x>0,x,0)` / `(x>0)*x` / `relu`; `logical_and` / `&` / product; `where(x>0,x,.1x)` / `leaky_relu` | non-score `where` / `masked_fill` arms and `MASK_HINT` (the score mask stays until step 5) | a discontinuous leaf's change is bounded by its range width, never by φ′; VJP 0 a.e. (spot check); {0,1} algebra by `equivalent`; piecewise chart picks the eventual branch at ±∞ · small-ball for P(indicator)>0 |
| I3 | reader (b) with its core certificate; pools = `Aff` + `Red`; `col2im` = adjoint `Aff` | 36 (36 / 0) | `flip`, `F.pad(reflect)`, `diagonal`, `avg_pool1d`, `cdist` · `transpose` / `permute` / `.mT` / `rearrange`; `x.unfold` / `F.unfold`; `repeat` / `expand+reshape` | `reshape`, `permute`, `flatten`, `unsqueeze`, `movedim`, `copies`, `roll`, `concat`, `spatial_pad`, `tensor_unfold`, `POOL_FUNCTIONS`; `fixed_index_table` becomes the reader | index-map certificate: the composition's semantics equal the table (new core decider) · the membership bit is declared; the two-encoding agreement is a guard, not a proof |
| I4 | multi-output nodes | 7 (6 / 1) | `max(x,d).values`, `max_pool2d(return_indices)`, `native_dropout` · `x.max(-1).values` / `amax` / `max(x,-1)[0]`; `F.dropout` / `native_dropout` | "tuple output" refusals; `_MASKED` dropout table | nothing new (MAX_REDUCE, Draw) |
| I5 | leaf families: saturating (`erf`, `atan`), log tail (`asinh`), log on a certified floor, domain inverses | 13 (4 / 9) | `erf`, `atan`, `asinh`, `log_softmax` over a fixed axis · `gelu` / `x·Φ(x)` via erf; `log1p(exp x)` / `softplus`; `log(sigmoid x)` / `logsigmoid` | `log` and `x**y` refusal arms | per leaf a chart patch (records at ±∞, 0) and `Ops` + primcheck; `log` only on a core-certified positive floor; no growing chart for log tails |
| I6 | lookups (`Gat` over an ids operand) and scatters (one-hot `Ein`) | 11 (10 / 1) | `gather`, `x[ids]`, `embedding_bag`, `scatter_add` · `F.embedding` / `W[ids]` / `index_select`; `one_hot(ids)@W` / `W[ids]`; `index_add` / `scatter_add` | `index_select` and `gather` arms, `SEGMENT_SUMS`, the embedding option parsing | ids independent of the gathered values (core draw independence) · unique destinations for overwriting scatters; data law for counts |
| I7 | data-dependent permutations | 2 (2 / 0) | `sort(x).values`, `x[randperm(n)]`, `msort` · `sort(desc)` / `topk(k=n)`; `sort` / `flip(sort)` | sort refusal | sort is ℓ2-nonexpansive and norm-preserving (rearrangement inequality); the backward permutes g |
| I8 | generic `Ein` (`compositional_rules.md` step 6) | 5 (5 / 0) | `mm` of two activations, `bmm`, `convolution` · `x@W.T` / `F.linear` / `addmm` / `einsum` | `matmul` arm, outer-product einsum refusal, `_refold_convolutions`, `spatial_interpolate` | step 6's |
| I9 | degree reader (step 4) | 4 (4 / 0) | `native_layer_norm`, `native_group_norm`, `atan2` · manual / `F.layer_norm` / native | step 4's list, `_canonical_norms` | P496 |

Steps 5 and 7 add `_softmax` (derived) and `cumsum` (reaches; along a growing feature axis it stays refused).

I2 as landed: one law over eight step leaves φ(x) = slope·x + r(x), r ∈ [low, high] (`steps.STEPS`; the four
indicators 1[x>0], 1[x<0], 1[x≥0], 1[x≤0] with slope 0, floor/ceil/round/trunc with slope 1). The core holds each
leaf's (slope, low, high) and proves it on the real semantics, with the change bound |slope|·|dx| + (high − low) and
the value bound |slope|·|x| + max(|low|, |high|) (`Core/Step.lean`). The rule never pulls. A bool is its 0/1 indicator:
comparisons, `sign`, `heaviside`, logical/bitwise algebra (and = product, or = 1[p+q>0], not = 1[c≤0]),
`where(c,a,b) = c·a + 1[c≤0]·b` and `any` = max are definitions over the leaves, so a mask is a selection whose
gradient reaches the selected branch only. fmod/remainder are x − c·trunc/floor(x/c). Not landed: argmax/argmin
(`Stop` of a winner index), isnan/isinf (no real semantics), `heaviside` in a model (torch has no autograd for it).

## 3. Cumulative coverage (of 193; 181 are forward ops)

| after | I1 | I2 | I3 | I4 | I5 | I6 | I7 | I8 | I9 | +S5, S7 |
|---|---|---|---|---|---|---|---|---|---|---|
| reach | 49 | 91 | 127 | 134 | 147 | 158 | 160 | 165 | 169 | 171 |
| derived | 44 | 86 | 122 | 128 | 132 | 142 | 144 | 149 | 153 | 154 |

The 17 refusals that remain are correct on the census's centred probe input: no floor, an infinite inverse moment, or a
logarithmic scale. The 22 rows left out are listed in §4.

## 4. Gaps

- **Index reader (b), landed in part**: `view`, `permute` (`transpose`, `swapaxes`), `unsqueeze`, `squeeze`,
  `expand`, `select`, `alias` propose `Radix/Gat/Bc` moves; the core's `index.table` certifies the moves' table at
  every build (`Core/IndexTable.lean`, `check_sound`). A shape list sized by the runtime extents is certified by
  replay (`_Builder.follows_extents`). Not yet: `slice`, `cat`, `index_select`/`gather`, batch/position regroups.

- **I1b reductions** (done): mean = sum times the builder's `Fac` and count correction (`correspondence._checked_unscaled`),
  broadcast back by `Bc`, squares of graph operands as graph products. Open: `Red(max)` over a fixed count, var with
  correction c != 0, position reductions (runtime extents in lowered operands), no-core means.

- **Jump law** (refines I2): with an input density ≤ ρ, E|f(x+δ) − f(x)|² ≤ J²ρ E|δ| + Lip² E δ², so the change is Θ(√δ).
  Until then, I2's bound is O(1), which is loose where the input change shrinks with width. Needs a new premise, a
  density upper bound (the dual of small-ball).
- **Batch statistics** (2): BatchNorm in training reduces over the batch axis. Needs a batch-axis law (statistics
  concentrate at rate 1/√B).
- **Data-dependent continuous coordinates** (1): `grid_sampler_2d`.
- **Complex dtype** (2): `_fft_r2c`, `_fft_c2r`.
- **Logarithmic scales**: log of a growing input, top order statistics of a growing axis (`topk`), log-sum-exp over a
  scaling axis. Out of scope (`compositional_rules.md` §8).
- **Never** (5): data-dependent shape (`nonzero`), uninitialised memory (`empty*`), `.item()`, metadata mutation
  (`resize_`).
- **Not forward ops** (12): `sym_*` (handled as frontend extents) and seven `*_backward` ops (a lowered term's own pull).

## 5. Open questions

1. Does any Core ATen decomposition hide a gradient stop that `make_fx` erases? Lowering per node keeps `detach` at
   torch level, but a decomposition that detaches internally must lower to `Stop`.
2. Decompositions drift across torch versions. Should the derivation record the lowered subgraph, or should the golden
   pin torch?
3. `torch.Tag.pointwise` is torch metadata. A wrong tag only changes which reader is tried, and the graph check catches
   a value mismatch. Is there a usable reduction tag?
4. Activations that decompose (`silu`, `softplus`, `hardswish`, `mish`) must reproduce their current rules through the
   chart: derive-must-match before `ACTIVATION_FUNCTIONS` goes.
5. All 83 no-probe rows are probe-harness limits, not engine verdicts: 37 overloads with no public spelling, 6 Scalar
   overloads exported as `.Tensor`, 8 creation ops with no activation, 8 attribution failures, and about 24 input
   generation failures (int/bool/index inputs, shapes, writable arguments). After I1 the census should probe through
   direct ATen intake. The projection assumes that.
6. Steps 2-3 (master `06cdb37`) may already have moved up to 12 hand rows to derived. A re-census is needed; it was not
   run here.
7. Reader (b) must carry axis roles (batch/pos/feat) and the stored layout. Does `materialize_layout`/`regroup` encode
   anything `Ix` cannot?

## Appendix: op → constructor

Expected class on the census probe after the increment (D derived, R calculus refusal, G gap, X never, N not forward) ·
census class now (h hand, r refused, n no probe).

| inc | constructor | exp | now | ops |
|---|---|---|---|---|
| I1 | `Co`, chart leaf | D | h9 r2 | abs, relu, exp, sin, cos, tanh, sigmoid, gelu, leaky_relu, neg, pow.Tensor_Scalar |
| I1 | `Co`, definitional expansion | D | r7 | expm1, sinh, cosh, elu, hardtanh, clamp.default, pow.Scalar |
| I1 | max/min := (a + b ± \|a − b\|)/2 (clamp's tie gradient stated: `TIES`) | D | r3 | maximum, minimum, clamp.Tensor |
| I1 | `Co`, leaf refuses a centred input | R | r5 | sqrt, rsqrt, reciprocal, tan, div.Tensor |
| I1 | add/sub/mul transfers; Scalar → `Const` | D | h3 n4 | add.Tensor, sub.Tensor, mul.Tensor, add.Scalar, sub.Scalar, mul.Scalar, div.Scalar |
| I1 | `Red`; amin = −amax(−x); var = mean of squared deviation · n/(n−c); prod over a fixed axis = monomial | R until `Graph.define` binds `Red` (I1b) | n3 r6 | sum.dim_IntList, mean.default, mean.dim, amax, amin, var.correction, var.dim, prod.default, prod.dim_int |
| I1 | `Const` / `Draw` / `Pred(coord)` | D | n6 r1 | arange.start_step, full, full_like, scalar_tensor, rand, randn, fill.Scalar |
| I2 | detached comparison indicator | D | r14 | eq, ne, lt, le, gt, ge (.Scalar, .Tensor), isinf, isnan |
| I2 | indicator algebra; any = `Red` max | D | n8 r6 | logical_and/or/xor/not, bitwise_and/or/xor (.Scalar, .Tensor), bitwise_not, any.default, any.dim, any.dims |
| I2 | where(c, a, b) = ca + (1 − c)b | D | n1 | where.self |
| I2 | step leaves; fmod/remainder = x − c·floor(x/c) | D | n1 r10 | ceil, floor, round, trunc, sign, div.Tensor_mode, div.Scalar_mode, fmod (.Scalar, .Tensor), remainder (.Scalar, .Tensor) |
| I2 | `Stop`(winner index) | D | r2 | argmax, argmin |
| I3 | `Move` by evaluation | D | h1 n15 r11 | view, permute, expand, squeeze.dim, squeeze.dims, unsqueeze, slice.Tensor, select.int, cat, split_with_sizes, flip, alias, clone, _to_copy, copy, repeat, constant_pad_nd, diagonal, as_strided, reflection_pad1d/2d/3d, replication_pad2d/3d, upsample_nearest2d.vec, slice_scatter, select_scatter |
| I3 | adjoint `Aff` | D | n1 | col2im |
| I3 | `Aff` + `Red` mean | D | n2 r4 | avg_pool1d/2d/3d, adaptive_avg_pool1d, _adaptive_avg_pool2d/3d |
| I3 | pairwise `Bc` + sub + \|·\|^p + `Red` + root | D | n2 | _cdist_forward, _pdist_forward |
| I4 | one term per projection | D | n1 r5 | native_dropout, max.dim, min.dim, max_pool2d_with_indices, max_pool3d_with_indices, _native_batch_norm_legit_no_training |
| I4 | projection + `Sel` (logarithmic order statistic) | R | n1 | topk |
| I5 | saturating / log-tail leaves | D | r3 | erf, atan, asinh |
| I5 | log on a certified floor | D | n1 | _log_softmax |
| I5 | log / domain leaves | R | r9 | log, log1p, log2, log10, pow.Tensor_Tensor, asin, acos, atanh, acosh |
| I6 | `Gat` over ids | D | n5 | embedding, index.Tensor, index_select, gather, _embedding_bag |
| I6 | one-hot `Ein` | D | n5 | scatter_add, scatter_reduce.two, index_put, scatter.src, scatter.value |
| I6 | positions from a computed mask | R | n1 | masked_scatter |
| I7 | data-dependent permutation | D | n1 r1 | sort, randperm |
| I8 | `Ein` by label role | D | n2 r3 | mm, bmm, addmm, convolution, upsample_bilinear2d.vec |
| I9 | degree reader | D | n2 r2 | native_layer_norm, native_group_norm, atan2.default, atan2.out |
| S5 | shift reader | D | n1 | _softmax |
| S7 | `Rec`/`Fold` | R | r1 | cumsum |
| gap | batch statistics | G | n2 | _native_batch_norm_legit.default, .no_stats |
| gap | data-dependent coordinates | G | r1 | grid_sampler_2d |
| gap | complex | G | n2 | _fft_r2c, _fft_c2r |
| never | shape / uninitialised / item / mutation | X | n4 r1 | nonzero, empty.memory_format, empty_strided, _local_scalar_dense, resize_ |
| n/a | extents; backward ops | N | n12 | sym_size, sym_numel, sym_stride, sym_storage_offset, sym_is_contiguous; the seven `*_backward` |
