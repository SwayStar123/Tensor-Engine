# axis_calculus census: axis / shape / extent / role / layout bookkeeping outside frontend.py

Master c2b094b52a. Nothing executed; every claim is QUOTED (path:line, read this session), PROVED (argument given) or CONJECTURE.
Line counts are `wc -l` (whole file) or `awk` spans over `def` bodies (incl. docstrings; approximate, +-10%).
Not read in full (gaps): `primitives/base.py` outside the hook region and lines 2900-2972, `provenance.py`, `measurable.py`, `lineage.py`, `solve.py` axis walks (only grep hits), `tp/*` (limit calculus, out of scope except as consumer evidence).
Stage 1 = branch `origin/claude/stage-1-primitive-definitions-dfglea` (read via `git show`): `defn/term.py` (250), `defn/reads.py` (138), `defn/counts.py` (44), `defn/run.py` (173), `Core/Term.lean` (295), `Proofs/Core/Term.lean` (268).

## 0. What stage 1 already covers (do not redo)

QUOTED (stage-1 `docs/done.md` diff): six kinds (act, attend, delta_rule, linear, norm, route) define one label-typed `Primitive.defn`; `Core/Term.lean` derives `index_map`, `local_along`, `key_consumed`; `axis_links` and `forward_sums` come from its labels; the hand-written hooks of those six kinds are deleted. Open (its todo): the other 38 kinds; `base_counts`; `sum_rule` lengths; uncovered-window mode; `Rec` along multi-axis labels.
QUOTED `defn/term.py:25` `BATCH, POSITION, KEY, FEATURE = "b","p","k","f"`; `Label(name, sort, dim: Dim|None, count: Mono|None, shows)` (`term.py:28-37`): a FEATURE label carries a graph `Dim` and its count defaults to `dim.size` (`term.py:39-41`, `Label.terms`). So stage 1 types axes by *sort* inside one op's term; extents stay `Dim.size` Monos and nothing about exponents/roles/fans/layout-propagation/copy axes moves into it.
QUOTED `term.py:56-90` `laid_out(t, features, b, p)`: re-implements "layout tuple -> labels" (a 7th reader of `Tensor.physical_layout`, see D2).
NOT touched by stage 1 (checked via `git diff master...B --stat`: no change to `roles.py`, `param_geometry.py`, `graph.py`, `counts.py`, `lipschitz.py`, `copies.py`; in `primitives/linear.py` only `index_map`, `local_along`, `forward_sums`, `axis_links`, `run` replaced): `output_layout`, `layout_map`, `carried`, `param_roles`, `count_dims`, `copy_axes`, `copy_flow`, `repeats`, `equivariant_at`/`permutes`, fan_in/fan_out, `Graph`/`Dim`/`Reduction`/`Count`.

## 1. Census table

Legend: P = Python-decided, C = core-decided (compiled Lean, `core.py`), P+C = Python walk feeding a Lean decision. S1 = covered by stage 1 (Y / partly / N).

| module (path) | category | lines | what it does | decided | S1 |
|---|---|---|---|---|---|
| `graph.py:30-45` `Dim(name,size:Mono,base_size)` | extent | 16 | named extent: `size` = exponent vector over scaling axes; `extent` = `base_size` iff `size.powers` empty (`:38-40`); `validate_extent` | P | N (Label wraps Dim) |
| `graph.py:58-60` `total_size` | extent | 5 | product of sizes = `Mono` `+` over dims | P | N |
| `graph.py:63-100` `CountExpr`, `count_value`, `exact_count` | extent/count | 40 | evaluator of count/extent expression trees (`add,mul,floordiv,mod,slice,resize,conv,pool`) at a shape | P (Lean `Reads.CExpr` re-implements a fragment) | N |
| `graph.py:105-165` `Count`, `Reduction` (+`.of` checks, `.size`, `.couples_examples`, `.mapped`) | extent/reduce | 100 | reduced-axis extents of a norm statistic, executed axes, GroupNorm groups | P | partly (Red labels) |
| `graph.py:200-210` `parameter_axes` | role/layout | 12 | match param dims to input axes from the right by `Dim ==` | P | N |
| `graph.py:213-250` `Param` (`in_dims,out_dims,group_dims`, `fan_in`,`fan_out`,`group`) | role/extent | 40 | fan_in = `total_size(in_dims)` (`:253-254`), fan_out likewise; no role field, "roles derived from structure" | P | N |
| `graph.py:256-322` `IdMap`, `Tensor` (`dims`, `layout`, `physical_layout`, `size`) | layout | 70 | `layout`: tuple mixing `"batch"`, `Mono`, `Dim`, count tuples, ints; `physical_layout` merges `attrs["physical_shape"]` (`:303-314`) | P | N |
| `graph.py:324-366` `Op` (`has_copies`, `factor`, `free_axes`) | role | 40 | op-level axis facts: `has_copies` compares `output.size` with param extent | P | N |
| `graph.py:386-410` `_unreserved`, `batch_factor`, `use_batch` | axis kind | 25 | reserved prefixes; "batch" hardcoded (`:392-399`) | P | N |
| `graph.py:416-457` `Graph.__init__` (`seq`,`positions`,`uses`,`batch=Mono.of(batch=1)`, `position_extents`, `base_uses`, `base_depths`) | axis kind | 45 | axis registry is implicit: `scaling_axes` is the union of keys seen (`:816-824`) | P | N |
| `graph.py:459-470` `Graph.dim` | extent | 12 | `Mono.from_dict(axes)`; only guard: names starting `#`, reserved prefixes | P | N |
| `graph.py:691-705` `_parameter_uses` | count/role | 15 | hard uses = external count x sizes of the feature axes the param is *broadcast* over (axes not matched by `parameter_axes`) | P | N |
| `graph.py:707-750` `Graph.along` | extent | 45 | substitutes every `Mono` (dims, layout entries, attrs, extents, `Reduction`s) by its ray projection `along_scale = Mono.at(rates)` | P (unproved) | N |
| `exponents.py:317-445` `Mono` | extent algebra | 130 | `of/from_dict`, `+` (product of sizes), `-`, `neg`, `*k` (rational power), `==`, `le`, `max/min`, `strictly_below`, `at(rates)`, `value/factor/count` | P ops; order `le/max/add` also C (`Core/Scale.lean`, `core.py:189-217`) | N |
| `exponents.py:494-600, 728-980` `Envelope` + normal form | extent algebra | 450 | max-of-min of monos on rays; `axes_carried` / `carries_axis` by name prefix (`:708-725`) | P + C (`le`) | N |
| `exponents.py:979-1082` `Var`, `Affine` | LP unknowns | 100 | affine forms over LP variables | P | N |
| `exponents.py:751` `RESERVED_AXIS_PREFIXES = (":", "?")`; `:21` `AXIS_SYMBOLS = {width:n, depth:L, batch:B, tokens:D}` | axis kind | 3 | only axis "typing" in the algebra: print symbols and reserved prefixes | P | N |
| `index_maps.py:1-685` | positions/keys/features | 685 | `Reads` lattice, `Map`/`IndexMap` (relations `identity,prefix,across,all,permute,gather,regroup,pick,slice,part,reduce,table,window,block,top`), `Extent`, `extents()` forward walk (`:187-325`), `reads()` backward walk (`:611-685`) | transfer/join/count arithmetic **C** (`Core/Reads.lean`, `:472-560`); walk, `extents`, `_related`, `_broadcast` **P** | indexes: Y for 6 kinds (`Map` derived from term); `extents` walk N |
| `counts.py:1-280` | extent/count | 280 | `raw_scale`/`positive_count_scale` (upper-bound / attained count scales, `MAX_COUNT_TERMS=128`), `layout_lead` (`:183-199`), `Positions`, `position_counts`, `layout_positions` | P | N |
| `physical_layout.py:1-112` | layout | 112 | `factors/expanded` (packed `("mul", dims...)` axes), `fixed_extent`, `PhysicalLayout.pack/unpack/physical/tape` | P (runtime reshape checks raise) | N |
| `coordinates.py:1-78` | layout/coordinates | 78 | `Root/Part` digit atoms, `regrouped`, `covers`, `normal`: equality of regrouped coordinate maps | P | N |
| `along.py:1-181` | not axis typing | 181 | second moments over fixed-size axes (`fixed_dims = dims with no scaling`, `:62-64`); a *statistics* object | P | N |
| `roles.py:1-1017` | roles | 1017 | stream/block structure, write means, `copied_axes` (`:644`), `stream_sides` (`:807`), `_RoleStructure` (`:832`), `parameter_roles` (`:972`) | P | N |
| `param_geometry.py:1-602` | role/extent | 602 | `ParamGeometry(fan_in,fan_out,read_fan_in,...)`, `ParamNorm` from `Primitive.param_roles` runs via `_LAYOUTS` table (`:~120-135`), `_block_norm` (`:286-300`), hard use counts | P | N |
| `lipschitz.py:298-333` | layout | 35 | `layout_of`, `feature_axes`, `trailing`, `features_last` | P | N |
| `counts`/`validate.py:1016-1080`, `:918`, `:2975-3000`, `:4632`, `:6024-6027` | layout/roles | ~120 | executor-layout readers (`_lead`, role strings `("batch","pos","key","feat")`) | P | N |
| `torch_model.py:60-90` `Shape.size/blocks` | extent at a scale | 30 | `max(1, d.size.count(ratios, base))` | P | N |
| `torch_bridge.py:30-283`, `codegen.py:1-173`, `setup_plan` | exponent attachment | 456 | `ratios={axis: size/base}`; `lr = rule.lr.value(ratios, base_lr)`; params keyed by torch name via `engine_name`/`transposed`/`member_shapes` | P | N |
| `fx_ops.py:48-185` | extent (traced) | 140 | `fixed_extent`, `_traced_extent`, `extent_term`: proves "this torch axis has the same extent at every input shape" by walking fx nodes (linear: weight rows replace last axis `:166-170`) | P | N |
| `fx_rewrites.py:261-275, 425-462` | axis labels | 60 | `einsum_plan`/`explicit_equation`: einsum letters as axis names, lowered to matmul + permutes | P | N |
| `soundness.py:108-500` | oracle for axis hooks | ~390 | numerical probes of declared `index_map`, `extents`, `local_along`, `copy_axes`, `copy_flow` (see §4) | P (test-time oracle, not a decision) | their targets partly |
| `copies.py:~100-160` | copy axes | 60 | `flows` / `ties`: copy axis identified by **dim name** (`d.name == axis`), serialised to `Core/Ties.lean` | P inputs, C verdict | N |
| `tp/spaces.py:1-234` | consumer of axis_links | 234 | union-find over `axis_links` slots to name index spaces (out of scope: TP limit) | P | consumer |
| `rules.py:166-200` `summed_links`, `summed_dims`, `coherence_dims` | roles | 40 | summed coordinates re-derived from `axis_links` | P | derived from S1 labels for 6 kinds |
| `rulelang/vocabulary.py:152-200` | role/extent | 50 | `fixes_sums` via `axis_links`; `VARS["param_fan_in"] = op.param.fan_in` (`:189`), `over_size`, `rows_size`, `block_size`, `kernel_size`, `targets_size`, `support_over_size` | P (values) -> Lean `Rules/Op.lean` | N |
| `primitives/base.py` hook region | per-op bookkeeping | see §3 | `axis_links`(`:959`) `repeats`(`:998`) `copy_axes`(`:1005`) `carried`(`:1050`) `count_dims`(`:1067`) `output_layout`(`:478`) `layout_map`(`:486`) `index_map`(`:496`) `local_along`(`:502`) `equivariant_at/permutes`(`:1239-1245`); helpers `same_axes`, `suffix_axes`, `param_axes`, `linked_slots` (`:2919-2960`) | P | partly (5 hooks x 6 kinds) |
| `formal/TensorEngine/Core/Reads.lean` (764), `ReadsApi.lean` (180) | positions/features | 944 | transfer, join, count arithmetic of read sets; `CExpr` (`dim id extent`, `leaf`, `+ * / slice max min other`) | C | S1 adds `Term.lean` |
| `Core/Scale.lean` (156), `Rules/Exp.lean` (93) | extent algebra | 249 | `Exp = List (String x Rat)` sorted/zero-free = `Mono`; `Scale` envelope order with witnesses/Gordan certificates | C | N |
| `Core/Ties.lean` (28), `TiesApi.lean` (39) | copy axes | 67 | `tie ops on inputs losses`: ops carry flags `equivariant, param, drawn`, tensors are `Nat` ids | C (hypotheses trusted from Python) | N |
| `Core/Lookup.lean` (19) | role | 19 | `selects`: input 0 is a graph input with encoding `one_hot`/`position_index` | C | N |
| `Rules/Op.lean:50-100` `OpInfo` | extents (Lean mirror) | 50 | ~60 hand-listed fields incl. `paramFanIn/FanOut : Exp`, `over, keys, queries, size, top, rows, depth, block, targets, kernel, group, support, supportOver, inputSizes, inFeatures, outputSize, copyAxis, copyAxisSize` all "trusted from Python attrs" | extents are Python inputs | N |
| `stage-1 Core/Term.lean` (295) | positions/keys/features reads | 295 | labels with `Kind = batch|position|key|feature`, `Mode = point|pfx|window|whole|top`, node DAG | C | Y |

## 2. Mono is already units of measure; what exists and what is missing

QUOTED `exponents.py:316-320` "A monomial in the scaling axes, e.g. width^(1/2). Zero exponents are dropped." Fields: `_powers: tuple[tuple[str, Fraction], ...]` sorted by axis name.
PROVED (from the operators `exponents.py:355-380`, `:459-490`): `Mono` is the free Q-module on axis names: `+` pointwise exponent addition (identity `ONE`, `:437`), `-`, `neg`, `*k` with `k` rational; so (Mono, +) is an abelian group (written multiplicatively as sizes) and `*k` makes it a Q-vector space. This is exactly the dimension-vector structure of "units of measure" (F# / Pint), with axes as base dimensions. Lean twin `Rules/Exp.lean:18` `abbrev Exp := List (String x Rat)` (QUOTED).
QUOTED extras beyond the group: partial order `le`/`strictly_below` (`:390-405`), lattice `max/min` (`:381-389`) and its envelope closure (`Envelope`, `:494-600`), ray homomorphism `at(rates)` (`:345-349`; `Graph.along` is its extension to a whole graph, `graph.py:380-383`, `:707-749`), evaluation `value/factor/count` (`:407-422`, rounded via `certified`).
Missing for per-axis typing (each QUOTED/PROVED by absence):
1. Axes are bare `str` keys. No registry, no kind (width-like, depth-like, batch-like, tokens, heads, experts). The only structure: reserved prefixes (`exponents.py:751`), print symbols (`:21`), and the graph's `scaling_axes` = union of keys seen (`graph.py:816-824`).
2. Names are special-cased in code: `Graph.batch = Mono.of(batch=1)` (`graph.py:~429`), `batch_factor` (`:392-399`), `Reduction.couples_examples` tests `"batch" in extent.scale.axes` (`:~165`), `sde.py:231,442,589,1125-1141` ("batch","tokens"), residual/depth_read/hyper_residual/stream read `attrs["depth"]` and `Mono.of(**{stacks[prefix]:1})` (`frontend.py:5026`, out of scope), `validate.py:572` `axes=("width",)`, `build(values["width"])` (`:3307, :4826`). 27+ "batch" string literals in `graph.py/counts/soundness/primitives/*` (`grep -c`: spatial_transform 9, unfold 6, reshape 6, spatial_pool 4, counts 4, graph 7, sde 7, validate 10).
3. The one derived axis role: `roles._RoleStructure.stream_axes = {axis for start in starts for dim in start.dims for axis in dim.size.axes}` (`roles.py:850`) marks stream-width axes `s`, all others `o`; QUOTED `roles.py:856-860` "heads and experts are not told apart". CONJECTURE: the same derivation (axes of the dims of a stream start) is the seed of an axis-kind lattice.
4. A `Dim` carries a name, a `Mono` and an optional integer `base_size` (`graph.py:31-34`); the constant factor is not part of the `Mono`; two dims with equal `Mono` and equal name collide (frozen-dataclass equality). Non-axis quantities are smuggled in as `Dim`s with `#` names (`COUNT`, `AVERAGED`, `SUMMED`, `graph.py:55-57`; `base.py:1067-1073` `count_dims`).
5. Tensor axes of sort batch/position/key are not in `Tensor.dims` (QUOTED `graph.py:4-5` "Batch and sequence positions are fixed-size and implicit"); they exist only in the heterogeneous `layout` tuple (entries: `"batch"` str, `Mono` seq, `Dim`, count tuples `("add",...)`/`("floordiv",...)`, ints, packed `("mul", dims)`: `graph.py:303-314`, `counts.py:183-203`, `physical_layout.py:11-18`). Stage 1 types sorts only inside `Defn`.
6. No axis-instance identity: `Dim` equality is by (name, size, base_size), so (n, n) mixing axes are indistinguishable (see D10).
7. No relation between a Tensor's axes across an op except the per-primitive `axis_links` groups (PROVED necessary: nothing else records that `out[k]` is `in[k]`).

## 3. Per-op hook families (primitives/*.py), lines (awk span sum over all files, incl. docstrings and `base.py` defaults)

| hook | defs | lines | stage 1 (6 of 44 kinds) |
|---|---|---|---|
| `axis_links` | 44 (one per primitive incl. base) | ~520 | derived for 6, hooks deleted |
| `index_map` | 43 | ~230 | derived for 6 |
| `local_along` | 18 | ~110 | derived for 6 |
| `output_layout` | 13 | ~170 | no |
| `carried` | 46 (pool, sink_softmax have 2) | ~140 | no |
| `copy_flow` | 6 | ~70 | no |
| `param_roles` | 11 | ~40 | no (CONJECTURE derivable: `Param` slots of the term (`term.Param.slots`) summed vs kept vs broadcast = in / out / diag) |
| `layout_map` | 4 | ~40 | no |
| `multiplicative_inputs` | 9 | ~36 | no |
| `equivariant_at` | 4 | ~15 | no |
| `copy_axes` / `count_dims` / `repeats` | 2 / 2 / 2 | ~15 / ~10 / ~12 | no |
Total of the above ~1400 lines, ~6% of `primitives/` (22,992 lines incl. `base.py` 2,972). Only the first three rows (~860) are in stage 1's scope and 6/44 done.
Examples: linear `axis_links` `linear.py:627-636` (prefix/read/other by `len(param side)`; transposition by `op.attrs.get("transpose")`); attend `attend.py:72-76` (`same_axes(op,[1])` + q links); `base.same_axes/suffix_axes/param_axes` (`base.py:2948-2960`) are the shared helper vocabulary.

## 4. soundness.py axis checks: what each compares, what it cannot, who decides

All are numerical oracles over `GraphModel.run` (QUOTED `soundness.py:1-8`: "returns the refutations it found (empty: not refuted, which is no proof)"); they validate declarations, they do not decide. Helpers `feature_axis/lead/positions/position_axis/prefix` (`:113-149`) = yet another layout reader (D2).

| check (`soundness.py`) | compares | cannot compare / "why uncompared" (QUOTED) |
|---|---|---|
| `check_index_map` `:211-288` | autograd of `run` with loss on output position 0 / last / all / either half of last dim reaches each input only at `pulled(...)` `may`, at every `must`; feature parts | returns None without the core (`:219` "without the core every read is TOP: nothing to refute"); None unless `positions(out)==2` (`:221-223`); inputs with `Map.through` -> `Skipped("an input read through other ops of the graph", :283-285)`; ids/non-floating inputs skipped; at finite inputs only |
| `_key_reads` `:289-312` | key axis `all`/`prefix` of a 3-lead input | only `lead(...)==3`; lag/first/last query only |
| `unchecked_extent` `:325-335` | whether `check_extents` can compare | three reasons: `"not derived"`, `"a feature axis or no batch axis leads"`, `"no executed value at this shape"` (`_evaluable` `:313-322`) |
| `check_extents` `:338-410` | derived position axis `count_value(axis)` at the site's executed sizes vs executed `x.shape[k]`; `position_map` claims `rows/keeps/of/gathers` by finite-difference bumps | `Skipped("a feature axis precedes a position axis")` (`:372`); `DRAWS=3` random positions; one site shape |
| `check_local_along` `:411-445` | an entry at coordinate c of a dim moves only output entries at c; first-position reaches a window | `Skipped(f"{dim.name} names several axes")` (`:~428`): **name-aliasing** cannot be checked; compares `index[a_in]` coordinates by tensor axis index; `DRAWS+1` draws |
| `check_copy_axes` `:446-465` | output equal to one slice repeated along declared axes; "no other axis is a copy" at a moved point | constant output returns None (`forward_value`'s job) |
| `check_copy_flow` `:474-499` | inputs made identical along claimed axes -> output identical along claimed axes | exhaustive 2^n only for <=6 axes else 64 random picks; `_copied` makes copies by mean (domain-preserving only for affine constraints) |
Python-decided? The *facts* checked are Python-decided (hooks) except reads (C, via `Reads.lean`) and, for stage-1 kinds, reads derived by `Term.lean`. The checks are test-time, run on traced models at one shape (PROVED: they take a `Site` of an executed model).

## 5. Facts computed in two or more places (duplication evidence)

D1. **"Which axes of a linear are contracted" / fans.** `linear.py:175-178` `summed_side` ; `linear.py:279` `local_along` (`dim not in summed_side`); `linear.py:325-328` `param_roles` ("in"/"out" by `param_transposed`); `linear.py:627-636` `axis_links` (re-reads `transpose`, `:632`); `linear.py:181-190` `use_axes` (re-derives prefix/fan-in from `axis_links`); `rules.py:166-180` `summed_links` (re-derives sums from `axis_links`); `graph.py:253-254` `Param.fan_in`; `param_geometry.py:305` `ParamGeometry.fan_in` (copies `p.fan_in`, `:567`) and `:296-300` `_block_norm.size("in")`; `linear.py:39-43` `_USED_FAN_IN = If(Flag("transpose"),...)` + `vocabulary.py:189`; `Rules/Op.lean:56-57` `paramFanIn`; `min_width.py:236-249` `fan_in_dims`; stage-1 `defn` linear term (6th statement, now sole source for 5 hooks). The `transpose` swap is stated in 5 places.
D2. **The position axis / feature-axis placement of a tensor from its layout tuple.** `index_maps.py:216-224` `_input_axis`, `:262-276` `recorded_index/_recorded_axis`; `counts.py:183-203` `layout_lead`, `:271-280` `layout_positions`; `soundness.py:113-149` `feature_axis/lead/positions/position_axis`; `validate.py:1070-1075` `_lead`, `:1016-1040`, `:4632-4634`, `:6024-6027`; `lipschitz.py:298-333` `layout_of/feature_axes`; `physical_layout.py:28-112` `PhysicalLayout`; stage-1 `defn/term.py:56-90` `laid_out`; default `("batch", seq, *dims)` stated at `graph.py:~486`, `validate.py:4634` (`"positions"`), `index_maps.py:~211` (`graph.seq`), `soundness.py:125-130` (`min(count,2)`).
D3. **Layout propagation through an op.** `Primitive.output_layout` (13 defs, e.g. `linear.py:259-266`, `reshape.py:260-282`, `concat.py:141`, `expand.py:90`, `position_reduce.py:86`) vs `Primitive.layout_map` (`base.py:486-494`, `linear.py:268-277`, `reshape.py:283`, `spatial_transform.py:106`), chosen between by `lipschitz.layout_of` (`:298-309`); `linear.output_layout` requires trailing dims, `layout_map` requires trailing *or conv*: two statements of the same map with different conditions.
D4. **Axis sort vocabulary.** frontend `Axis.role in {"batch","pos","feat"}` (`frontend.py:177-189`, out of scope); `validate.py:918, :2975, :2997` roles `("batch","pos","key","feat")`; stage-1 `BATCH/POSITION/KEY/FEATURE` (`term.py:25`); layout strings `"batch"`, `"positions"`; `tp/tape.py:335` `sizes = {"B","P","K"}`.
D5. **Extent of a dim at a scale.** `torch_model.py:69-72` `max(1, d.size.count(ratios, base))`; `tp/tape.py:330-332` `round(base * virtual) if grows else base`; `exponents.py:407-422` `Mono.value/count`; `counts.py:~58-70` Dim = `(ONE, size)` with "minimum-one clamp" (QUOTED `raw_scale` docstring); `graph.py:36-40` `Dim.extent`; `graph.py:63-100` `exact_count`. Three rounding/clamping conventions.
D6. **Count-expression grammar and evaluation.** `graph.py:63-88` `count_value`; `physical_layout.py:25-31` `fixed_extent` (wrapper); `counts.py:58-130` `raw_scale/positive_count_scale` (interprets the same tree for scale); `soundness.py:313-322` `_evaluable`; `index_maps.py:279-308` `_related` (constructs `("add",...)`, `("floordiv",...)`, `("slice",...)`); `Core/Reads.lean` `CExpr` + `ReadsApi.lean:5-12` grammar; `fx_ops.py:133-185` `extent_term` (produces `("input",name,axis)` leaves).
D7. **Copy axes.** hooks `copy_axes` (`base.py:1005`, `expand.py:173`), `repeats` (`base.py:998`), `copy_flow` (6 defs, `expand.py:164`), `equivariant_at`/`permutes` (`base.py:1239-1245`); re-derived walks `roles.py:644-662` `copied_axes` (via `axis_links`) and `copies.py:~110-135` `flows` (via `d.name == axis`); `Core/Ties.lean`; oracles `soundness.py:446-499`.
D8. **Stream-width axes.** `roles.py:821-822` `_stream_dims` (set of dims) vs `roles.py:850` `stream_axes` (set of axis names) vs `roles.py:807-829` `stream_sides` (dims-equality fallback `_side`).
D9. **Axis aliasing workarounds** (the same "a dim named on two axes" problem handled five ways): `index_maps.py` `Map` docstring (QUOTED "A dim named on two axes of either tensor (an (n, n) mixing's) is no one axis: it is read whole"); `soundness.py:~428` `Skipped(... names several axes)`; `defn/term.py:46-47` `features()` `#k` suffix; `graph.py:200-209` `parameter_axes` consumes occurrences right-to-left; `copies.py` / `Ties` identify axes by *name*; `tp/spaces.py:1-8` ("a name must not label two index spaces", `split` re-labels); `roles.py:~811` ("a traced d -> d weight has the same dim on both sides"). Plus frontend dim identity by size vector (`frontend.py:4713` `self.dims[sizes]`): two torch axes with equal extents in every build become one `Dim`.
D10. **Param axis role.** `param_roles` (`in/out/diag`, 11 defs) vs `axis_links` `("param", side, k)` slots vs `Param.in_dims/out_dims/group_dims` fields vs `_LAYOUTS` run table (`param_geometry.py:~120`): four encodings of "what each stored axis does".
D11. **Extent attributes as Python/Lean twin lists.** `rulelang/vocabulary.py:182-200` VARS (`over_size, targets_size, rows_size, block_size, kernel_size, ...`) vs `Rules/Op.lean:56-90` `OpInfo` fields vs `Rules/Fields.lean:175` parser vs `rulelang/lean.py` generator: each op-attribute extent is named in 3-4 places (generated, but the *set* is hand-listed).

## 6. Soundness-critical axis decisions made in Python only

(core-decided already: read transfer/join/count arithmetic `Reads.lean`; scale `le/max/add` `Scale.lean`; tie verdict `Ties.lean`; lookup `selects`; update structure; certificate replay. Everything below is Python.)
P1. `index_maps.extents` forward walk and `_related/_broadcast/_transfer` (`:187-325`): a tensor's position axis/count, including the "engine bug" equality vs recorded layout (`:240-247`) and `_shared` renaming. Only oracle-checked (`soundness.check_extents`), at one shape.
P2. `counts.raw_scale/positive_count_scale` (`:58-168`): upper bounds on counts feeding `solve._use_sum_stated`; term cap `MAX_COUNT_TERMS`.
P3. `Graph.along` (`graph.py:707-749`): ray projection of every scale; correctness (homomorphism on all stored Monos, incl. layout entries and `Reduction`s) is unproved Python. `rederive_positions` after it.
P4. `param_geometry.param_geometry` (`:491-570`): hard use counts, lookup-only detection, class-readout side, `read_fan_in = min(ids, uses)` (`:348-380`), `ParamNorm` kind via `_LAYOUTS` (`:~120`) from `Primitive.param_roles`.
P5. `roles.parameter_roles` / `stream_sides` / `copied_axes` / `blocks` (`roles.py:58, 644, 807, 972`): role keys derived structurally (QUOTED `roles.py:3-5` "never from names") but the structure walk is Python; `_side` has a dims-based fallback (`:825-829`); `powers` merges heads and experts.
P6. `copies.flows/ties` flags (name-based, `copies.py:~110-135`) are the *hypotheses* of `Ties.lean` (QUOTED `Ties.lean` header "trusted as the traced graph and the primitives' `equivariant_at`").
P7. `axis_links`-derived decisions: `rules.summed_links/coherence_dims` (`rules.py:166-200`), `vocabulary.fixes_sums` (`:152-163`; listed in `Linear.lean` `Cond.decided` as `"fixed sums (vocabulary.fixes_sums)"`: a certificate rule whose condition Python decided), `solve.py:3637-3645`, `provenance.py:2074,2085,2462`, `measurable.py:218`. For the six S1 kinds `axis_links` is now core-derived; for 38 it is a hand hook.
P8. Layout propagation and storage: `output_layout` (13), `layout_map` (4), `lipschitz.layout_of`, `Tensor.physical_layout` merge (`graph.py:303-314`), `PhysicalLayout` pack/unpack (runtime `ValueError`s).
P9. Parameter use geometry at build: `Graph._parameter_uses` + `parameter_axes` (`graph.py:200, 691`): which feature axes are "broadcast" (adds `dim.size` to the hard count) is decided by `Dim ==` matching.
P10. Extent facts handed to Lean as trusted: `OpInfo.paramFanIn/paramFanOut/inputSizes/inFeatures/outputSize/...` (`Rules/Op.lean:56-90`), `Reads` dim extents (`CExpr.dim id extent`). The checker proves rules *given* these exponent vectors.
P11. Where `Dim.size` comes from: hand-built graphs declare it (`Graph.dim("hidden", width=1)`, `graph.py:459`); traced graphs *infer it from extent probes at several builds* (`frontend.py:4598-4640` `exponents/law/probe_law`: exponent read from the pair, checked at the third build; `dim()` `:4713-4728`). So the central input of every derivation (which dims grow with which axis) is measured, not derived from the module's code; `Dim.size` is only "checked by construction" against the probe builds (QUOTED `frontend.py:4614-4617` raises when a build disagrees).
P12. Axis-name special cases: "batch"/"tokens"/"depth"/"width" literals (see section 2.2), `AXIS_SYMBOLS`.

## 7. Exponent / scaling-axis attachment end to end (nn.Linear)

1. `trace(build, example, widths, ...)` (`frontend.py:1450`) builds the module at base, at a pair along each scaling axis and at a third build (`probe_points` `:4645-4650`). [out of scope for census; recorded for the chain]
2. `linear_module` (`frontend.py:6307-6315`): `out = self.dim(*self.sizes(n, -1))`; `_Builder.dim(*sizes)` (`:4713`) memoises by the size tuple, computes `exps = self.exponents(sizes)` (`:4598`, power-law probe) and calls `Graph.dim(name, base_size=sizes[0], **exps)` (`graph.py:459-470`) -> `Dim(name, Mono.from_dict(exps), base_size)`. Input dims come from the previous value's `Axis("feat", dim)`.
3. `self.param_linear(x.tensor, out, path.weight, mod.weight, n.name)` -> `graph.linear` builder (`primitives/linear.py:642-`): `over` defaults to all feature dims of `x` (`:646`), `Graph._param(name, out_dims, in_dims=over, ...)` (`graph.py:619-635`), which stores `Param(out_dims, in_dims, group_dims)` (`graph.py:213-231`).
4. `Graph._op` (`graph.py:637-661`): `Tensor(name, dims)`; `op.output.layout = of(op).output_layout(op)` (linear: `linear.py:259-266`, requires trailing dims); `read_by(op)`; hard uses via `_parameter_uses` (`graph.py:691-705`) using `parameter_axes` (`:200-210`).
5. `Param.fan_in = total_size(in_dims)` (`graph.py:253-254`): a `Mono` (sum of dims' exponent vectors).
6. `param_geometry(graph)` (`param_geometry.py:491`): `ParamGeometry(p.fan_in, p.fan_out, ..., read_fan_in via lookup rows)`; `ParamNorm` via `Primitive.param_roles` (`linear.py:325-328`) and `_LAYOUTS`.
7. Rules: `Var("param_fan_in")` (`linear.py:39-43`, `vocabulary.py:189`) read by `FAN_IN`/`FAN_OUT` in claims (`linear.py:93-124`), evaluated by `rules.py` / `solve.py` into `Mono`/`Envelope`/`Affine` exponents per parameter (`Rule` in `parameterization.py`); Lean mirror `paramFanIn` (`Rules/Op.lean:56`).
8. Application: `torch_bridge.param_groups(params, rules, ratios, ...)` (`:30`): `ratios = {axis: size / base}` (str keys), `moving(rule.lr, ratios, name)` (`exponents.joint`), `lr.value(ratios, base_lr)` (`exponents.py:407`); torch parameters joined to engine parameters by `engine_name(key)`/`transposed`/`member_shapes`; `codegen.generate` -> `setup_plan` renders the same numbers.
PROVED (by reading the chain): the only link between a traced torch axis and its scaling exponent is the `Mono` stored in `Dim.size`; no step checks that `fan_in`'s axes are the ones the op contracts except through `Primitive.param_roles/axis_links` hand statements (D1, D10) and the finite-build probe (P11).

## 8. Assessment for the swarm question (CONJECTURE unless marked)

- What a dimension-type calculus would subsume (CONJECTURE, supported by stage 1's six kinds): `axis_links`, `carried`, `param_roles`, `local_along`, `output_layout`/`layout_map`, `count_dims`, `copy_axes/repeats/copy_flow`, `equivariant_at`, and the derived walks `summed_links`, `copied_axes`, `parameter_axes`, `use_axes`, if `Dim` became an axis-instance with a sort and each op's definition were a labelled term (`Term.Param.slots` already names each param axis).
- Roles/fans already "derive from structure" (QUOTED `roles.py:3-5`); what is hand-maintained is the per-primitive statement of which axes link, contract and move.
- Not derivable by typing alone: the exponent of each `Dim` for traced models (measured, P11), read relations beyond sort (`Mode` lattice stays in `Term.lean`), alignment assumptions.
- Natural first additions to the core, by duplication count: (a) axis-instance identity replacing `Dim ==` and name matching (D9), (b) one layout reader (D2/D3) fed to `Term.laid_out`, (c) one extent-at-scale function (D5), (d) a `Mono`-axis registry with kinds (section 2).
