# Census of `tensor_engine/frontend.py` 4535-10287 (`_Builder`, `_module_rule`)

Master c2b094b52a. Read only; nothing executed. Labels: QUOTED = path:line (frontend.py unless stated), PROVED = argument
given, CONJECTURE = estimate with a one-line reason. Line counts are span counts (def line to next def, docstrings
included) from `grep -n "^    def "`; raise counts from a paren-balance scan of `raise ...Error(` statements (QUOTED
tool output, my own awk; approximate by a few lines per multi-line message).

## 0. What the system is today (QUOTED)

- Axis types are the dataclass `Axis` (177-188): `role` in {batch,pos,feat}; `dim` (feature extent, a `Dim`);
  `runtime_position` (a symbolic extent expression, tuple IR: `("input",name,k)`, `"conv"`, `"pool"`, `"slice"`,
  `"add"`, `"mul"`, `"floordiv"`); `source_extent`; `merged` (product of batch/pos axes a reshape fused); `keys` (key vs
  query sort of pos); `inserted` (a fresh size-1 axis). This is a hand-propagated mini dimension-type system; every
  handler below re-derives it. Input roles are the only seed: user layout letters `LAYOUT_ROLES` 400-401 ("B","F","C",
  "T","H","W","S","D"), consumed in `placeholder` 6050-6075.
- Feature extents and scaling exponents are NOT derived from index maps. `dim` (4715-4739) reads each size at every
  traced build and fits a power law (`exponents` 4598 -> `law` 4601 -> `probe_law` 4631, third build
  `_check_third_build` 4656). So per-axis scale exponents are measured from builds; handlers only call
  `self.dim(*self.sizes(n,k))` (26 sites, listed in 7.3).
- A second, executor-driven layer sits on top: `Value.physical_axes` / `storage_axes` (113 mentions in 4535-10287),
  `materialize_layout` (21 calls), `position_layout` / `canonical_operand` / `traced_layout` (20 calls). It exists because
  the executor stores `(batch, pos, *feat)` (`standard_layout` 9219-9221) while torch tensors have any axis order.

## 1. Dispatch tables (every route)

### 1.1 `_Builder.visit` 5355 -> `visit_materialized` 5462-5850 (389 lines), in order

| lines | routes | handler |
|---|---|---|
| 5463-5464 | `F.conv_transpose{1,2,3}d` | refusal |
| 5465-5466 | `RANDOM_DRAWS` (15 names, 366-368) | `random_draw` 6089 |
| 5467-5468 | `SORTS` (sort, argsort) + topk | `selection_refusal` 6154 |
| 5469-5471 | `INDEX_READS` (5 names) / `INDEX_WRITES` (12 names) at data values | refusal |
| 5474-5476 | any operand `kind=="objective"` | refusal |
| 5480-5506 | physical-layout gate: ops not in `handles_layout` 5452 (`LAYOUT_NAMES` 412-416, ~48 names, + `LAYOUT_TARGETS`, `LAYOUT_KEYS`, `TRAILING_FEATURE_TARGETS`, leaf primitives, pad, interpolate) refuse "non-token physical layout" unless entrywise/linear/conv/Unfold/Flatten/MHA/BatchNorm/LayerNorm/RMSNorm/GroupNorm/pool modules | gate (layout) |
| 5507-5509 | views/selections of fixed tables | `selected_table_use` 5939 |
| 5511-5512 | placeholder | `placeholder` 6050 |
| 5513-5551 | output | inline (materializes layout of returned values, loss, `Stated`) |
| 5552-5557 | get_attr | inline (param / buffer-const) |
| 5558-5559 | call_module | `call_module` 6186 |
| 5566-5568 | `LOSS_FUNCTIONS` | refusal |
| 5569-5576 | any operand `gathered` | `gathered_view` 8095 or refusal |
| 5578-5582 | `VALUE_FREE` / `FACTORIES` (ones, zeros, full) | const Value |
| 5583-5586 | integer ids arithmetic `ID_ARITHMETIC` (19 names) | `window_ids` 7600 |
| 5588-5589 | `RELABELS` (where, masked_fill, 4+ clamps) on ids | `relabel` 6171 |
| 5590-5594 | feature-map composition | inline const Value / refusal |
| 5599-5607 | position ids + tables only -> fixed table | inline const Value |
| 5608-5612 | non-tensor result (shape reads, `split`/`chunk`/`tensor_split`/`unbind` tuples) | `tuple_value` 10148 |
| 5613-5629 | param-table getitem at fixed index; `F.embedding` of fixed ids | `gathered_lookup` 8085 |
| 5630-5848 | arithmetic / views of a parameter | **inline, 219 lines**: `ParameterMap` with axis lineage (see 7.1) |
| 5849 | everything else | `call_function` 7041 |

### 1.2 `call_function` 7041-7365 (325 lines), in order (each is one `if` branch)

| lines | ops | handler |
|---|---|---|
| 7046-7052 | `multiplier` | inline `g.scale` |
| 7053-7055 | functions a primitive traces (`_leaf_functions` 2558, registry-derived) | `primitive.trace` |
| 7056-7066 | `ACTIVATION_FUNCTIONS` / `ACTIVATION_METHODS` (registry-derived, fx_ops.py:12-13) | `activation` 6495, `g.act` |
| 7067-7071 | `IDENTITY_METHODS` (contiguous, float, to, type, type_as, clone) | inline identity |
| 7072-7073 | `POOL_FUNCTIONS` (4) | `pooling` 9448 |
| 7074-7089 | `F.unfold` | `spatial_unfold` 9372 |
| 7090-7091 | detach | `g.stop_gradient` |
| 7092-7095 | `SHIFTED_FUNCTIONS/METHODS` (cos = sin(x+pi/2)) | `g.offset` + `g.act` |
| 7096-7098 | neg | `g.scale` |
| 7099-7103, 7106-7108 | log, rsqrt | refusals |
| 7104-7105 | pow, square | `power` 8655 |
| 7109-7110 | lerp | `lerp` 8682 |
| 7111-7115 | `F.group_norm` | `group_norm` 6572 |
| 7116-7173 | `F.rms_norm`, `F.layer_norm` | inline 58 lines |
| 7174-7199 | `F.embedding` | inline 26 lines + `parameter_embedding` 6982 |
| 7200-7224 | `F.linear` | inline 25 lines + `param_linear` 6880 |
| 7225-7236 | `F.normalize` | inline + `normalize_over` 8362 |
| 7237-7240 | `F.pad`, `F.interpolate` | `spatial_pad` 7366, `spatial_interpolate` 7486 |
| 7241-7244 | roll; cumsum, cumprod | `roll` 7525, `scan` 7842 |
| 7245-7250 | movedim; cat; repeat_interleave | `movedim` 8695, `concat` 9541, `repeat` 9636 |
| 7251-7260 | add; sub/subtract/rsub; mul/div/truediv; matmul; index_add(_)/scatter_add(_) | `add` 7867, `subtract` 7873, `multiply` 8526, `matmul` 8773, `segment_sum` 10050 |
| 7261-7264 | sdpa; softmax | `sdpa` 8868, `softmax` 6530 |
| 7265-7272 | view/reshape/unflatten; transpose/permute/t/T/mT; flatten | `reshape` 8956, `permute` 9223, `flatten` 9247 |
| 7273-7276 | Tensor.unfold; mean/sum/amax | `tensor_unfold` 9421, `reduction` 9311 |
| 7277-7284 | getitem; index_select | `getitem` 10194, `gather` 9974 |
| 7285-7300 | unsqueeze | inline 16 lines |
| 7301-7305 | expand_as (float) | `implicit_broadcast` 9709 or refusal |
| 7306-7307 | expand / repeat (float) | `copies` 9650 |
| 7308-7352 | expand / repeat (ids) | inline 45 lines |
| 7353-7364 | arange; masked_fill; where; einsum; else "unsupported op" | `score_mask` 6512 / refusals |

### 1.3 `call_module` 6186 + `_module_rule` 10282 + `_MODULE_RULES` 10268-10279 (QUOTED)

`kind_of(module) in ACTIVATION_MODULES` (registry-derived) -> `activation_module` 6485; else first isinstance match:
MultiheadAttention -> `multihead_attention` 6754; Embedding -> `embedding_module` 6265; Linear -> `linear_module` 6299;
Unfold -> `unfold_module` 6313; Conv1d/2d/3d -> `convolution_module` 6324; GroupNorm -> `group_norm_module` 6400;
(LayerNorm, RMSNorm, `_BatchNorm`) -> `feature_norm_module` 6408; Dropout -> `dropout_module` 6506; the 4 pool modules
-> `pooling`; Flatten -> `flatten`. 10 table rows (+ activations), 17 module classes. None -> `unsupported module`.

## 2. Category table (totals PROVED to sum: 1048+1343+1395+619+168+474+446+260 = 5753 = 10287-4535+1)

| cat | lines | n methods | % | members (def span; length) |
|---|---|---|---|---|
| P pure index/shape | 1343 | 40 | 23.3 | unfold_module 6313 (11); spatial_pad 7366 (38); feature_pad 7404 (34); pad_positions 7438 (48); spatial_interpolate 7486 (39); roll 7525 (21); rolled_entries 7546 (13); broadcast_result 7939 (14); materialize_virtual_broadcast 7953 (32); broadcast 8318 (44); movedim 8695 (3); broadcast_heads 8860 (8); reinserted 8941 (15); reshape 8956 (151); regroup_rows 9107 (16); regroup 9123 (47); regroup_features 9170 (40); permute 9223 (24); flatten 9247 (22); fold_positions 9269 (19); spatial_unfold 9372 (49); tensor_unfold 9421 (27); concat 9541 (80); position_copies 9621 (15); repeat 9636 (14); copies 9650 (26); expand_copies 9676 (33); implicit_broadcast 9709 (15); copy_axis 9724 (27); index 9751 (138); feature_index 9889 (24); position_crop 9913 (38); gather 9974 (24); segment_base 9998 (11); fresh_zeros 10009 (11); segment_sum 10050 (34); position_table 10103 (20); tuple_value 10148 (6); concat_pieces 10154 (40); getitem 10194-10265 (72) |
| C compute -> primitive | 1395 | 43 | 24.2 | embedding_module 6265 (34); linear_module 6299 (14); convolution_module 6324 (76); group_norm_module 6400 (8); feature_norm_module 6408 (77); activation_module 6485 (10); activation 6495 (11); dropout_module 6506 (6); score_mask 6512 (18); softmax 6530 (42); group_norm 6572 (33); attention 6605 (40); attention_mask 6645 (67); reject_runtime_masks 6712 (37); require_supported_causal_rows 6749 (5); multihead_attention 6754 (126); param_linear 6880 (57); limit_lookup_rows 6955 (17); parameter_embedding 6982 (24); along 7829 (13); scan 7842 (19); add 7867 (6); subtract 7873 (5); positional_operands 7878 (4); combination 7882 (29); scaled 7911 (4); addition 7915 (24); add_constant 8208 (14); normalize_over 8362 (12); feature_softmax 8374 (11); multiply 8526 (120); varied_axes 8646 (9); power 8655 (27); lerp 8682 (13); traced_pair_counts 8701 (5); attention_operand 8732 (41); matmul 8773 (63); batch_scores 8836 (24); sdpa 8868 (73); reduction 9311 (54); pooling 9448 (55); pool_config 9503 (38); group_softmax 10020 (30) |
| O other (dispatch, driver, observability, objective, random draws) | 1048 | 22 | 18.2 | `_Builder` 4535 (1); __init__ 4536 (58); result 4594 (4); argument 4979 (4); run 5211 (69); observe 5289 (6); hide 5295 (5); alias_layout 5300 (19); carries_gradient 5319 (7); shared_source 5326 (12); hide_shared_layout_grads 5338 (6); visit 5355 (19); **visit_materialized 5462 (389)**; random_draw 6089 (24); drawn_axes 6113 (30); call_module 6186 (19); **call_function 7041 (325)**; state 7714 (3); uses 8698 (3); objective_reduction 9288 (10); boundary_objective 9298 (13); `_MODULE_RULES` table 10266-10281 (16); `_module_rule` 10282 (6) |
| R params / tables / gathered | 619 | 38 | 10.8 | is_zero 5145 (3); refuse_zero_gain 5148 (11); record_param 5159 (13); parameter_use 5172 (13); use_raw_parameter_storage 5185 (9); parameter_storage_shape 5194 (6); preserve_scalar_storage 5200 (11); frozen 5344 (7); dropped 5351 (4); feature_input 5851 (30); rms_exponent_drift 5881 (11); sampling_drift 5892 (16); feature_map_on_base_data 5908 (31); parameter_orientation 6937 (18); parameter_uses 6972 (4); use_counts 6976 (6); parameter_owner 7006 (8); use_name 7014 (4); param_bias 7018 (14); parameter_bias 7032 (9); param_variation 7985 (19); param_tensor 8004 (58); add_param 8062 (23); gathered_lookup 8085 (10); gathered_view 8095 (15); gathered_entries 8110 (22); score_bias 8132 (66); add_score_bias 8198 (10); added_table 8222 (13); fixed_table_values 8235 (11); fixed_reads 8246 (17); traced_zero 8263 (4); input_free 8267 (4); table_source 8271 (6); executor_table 8277 (22); table_rows 8299 (11); add_table 8446 (32); add_loaded_table 8478 (48) |
| I ids / positions / windows / rotary / selectors | 474 | 31 | 8.2 | rotary_position 5374 (8); frequency_options 5382 (13); declared_family 5395 (9); attach_family 5404 (27); rope_tensor 5431 (7); rotary_rope 5438 (14); selected_table_use 5939 (33); select_table 5972 (22); buffer_views 5994 (6); selection_step 6000 (12); unified_step 6012 (16); selector_expression 6028 (22); indexed_by_data 6143 (11); selection_refusal 6154 (17); relabel 6171 (15); rolled_lookup 7559 (16); ids_source 7575 (4); operand_window 7579 (8); window_of 7587 (5); position_axis_of 7592 (8); window_ids 7600 (26); shift_ids 7626 (12); slice_ids 7638 (18); window_lookup 7656 (13); token_domain 7669 (8); reach_rows 7677 (37); id_maps 7771 (34); reached 7805 (19); time_first 7824 (5); refuse_ids_as_data 7861 (6); fixed_index_table 9951 (23) |
| X axis/extent/layout infra | 446 | 40 | 7.8 | dim 4715 (26); extents 4741 (6); split_blocks 4747 (24); factor 4771 (3); shapes 4774 (3); sizes 4777 (3); record_extent 4780 (5); built 4785 (4); extent 4789 (9); extent_entry 4798 (7); input_layout 4805 (5); axes_of 4810 (5); shape_axes 4815 (12); read_axis 4827 (15); extent_roles 4842 (16); reads_batch_arange 4858 (7); runtime_extent 4865 (5); rebase_position_lineage 4870 (29); depends_on_runtime_extent 4899 (21); extent_expression 4920 (26); reject_runtime_literal 4946 (4); feat_dims 5142 (3); handles_layout 5452 (10); placeholder 6050 (27); data_value 6077 (12); physical_token_order 8310 (8); count 8385 (10); record_layout 8395 (9); executed_axes 8404 (8); materialize_layout 8412 (24); physical_shape 8436 (10); canonical_operand 8706 (17); without_singletons 8723 (9); kept_fraction 9210 (9); standard_layout 9219 (4); fixed_count 9365 (7); base_extent 10084 (19); position_layout 10123 (6); traced_layout 10129 (14); position_shape 10143 (5) |
| L law / probes / readings | 260 | 18 | 4.5 | exponents 4598 (3); law 4601 (19); observed_extent 4620 (11); probe_law 4631 (25); _check_third_build 4656 (20); probe_points 4676 (6); rounded_power 4682 (11); rounded_extents 4693 (22); literal 4950 (16); numeric 4966 (13); check_reads 6205 (21); compare 6226 (24); reading_nodes 6250 (6); carry 6256 (5); node_tensors 6261 (4); grows_as 7717 (9); exact_count 7726 (7); count_law 7733 (38) |
| S streams / stacks / feedback | 168 | 16 | 2.9 | val 4983 (9); block_of 4992 (3); stack_of 4995 (4); find_stream_inputs 4999 (17); start_stream 5016 (20); continue_streams 5036 (12); note_feedback 5048 (6); hand_on 5054 (12); refuse_other_feedback 5066 (15); ancestors 5081 (5); kept_shapes 5086 (11); stream_head 5097 (6); continuation 5103 (27); _updated 5130 (4); is_stream 5134 (8); tie_outside_reads 5280 (9) |
| **total** | **5753** | 248 | | |

Placement judgement calls (CONJECTURE that another reader would move at most ~150 lines between categories): rotary
in I per the brief; `placeholder`/`data_value` in X (they seed roles from user letters); score_bias / gathered_* in R;
`fixed_index_table` in I; `segment_sum` family in P (scatter); `group_softmax` in C; `pool_config` in C.

### 2.1 Inline content of the two big O methods (not separately counted above)

| span | content | cat-equivalent | lines |
|---|---|---|---|
| visit_materialized 5463-5509 | refusals + layout gate | X/O | 47 |
| 5511-5559 | placeholder / output / get_attr / call_module | X/O | 49 |
| 5560-5629 | const / ids / feature-map / gathered classification | I/R | 70 |
| 5630-5848 | parameter-map arithmetic and views (axis lineage of params) | R (duplicates P) | 219 |
| call_function 7046-7071 | multiplier, primitive, activations, identity | C | 26 |
| 7072-7110 | pool, F.unfold, detach, shift, neg, log, pow, rsqrt, lerp | C/P | 39 |
| 7111-7236 | group_norm, rms/layer_norm, embedding, linear, normalize | C | 126 |
| 7237-7284 | thin dispatch to handlers | O | 48 |
| 7285-7352 | unsqueeze 16, expand_as 5, expand/repeat float 2, expand/repeat of ids 45 | P | 68 |
| 7353-7364 | arange, masked_fill, where, einsum, unsupported | C/I | 12 |

If those inline blocks are re-booked to their natural category, P gains 68, C gains ~190, R gains ~219, I ~70 and O
shrinks by ~560 (CONJECTURE: line ranges as listed, categories judged by content).

## 3. Counts

- Distinct torch ops/methods named in explicit branches of `call_function` (QUOTED 7041-7365): ~58 (multiplier, detach,
  neg, log, pow, square, rsqrt, lerp, group_norm, rms_norm, layer_norm, embedding, linear, normalize, F.unfold, pad,
  interpolate, roll, cumsum, cumprod, movedim, cat, repeat_interleave, add, sub, subtract, rsub, mul, div/truediv, matmul,
  index_add(_), scatter_add(_), sdpa, softmax, reshape, view, unflatten, transpose, permute, t, T, mT, flatten,
  Tensor.unfold, mean, sum, amax, getitem, index_select, unsqueeze, expand_as, expand, repeat, arange, masked_fill,
  where, einsum), plus 4 pool functions, 6 identity methods, the shifted family (cos...), plus registry-derived activations
  (count lives in `activations`/primitives, not here). `visit_materialized` adds name sets: RANDOM_DRAWS 15,
  INDEX_READS 5, INDEX_WRITES 12, SORTS 2 (+topk), ID_ARITHMETIC 19, RELABELS 2+clamps, TABLE_VIEWS 6, 3 transposed convs
  (some overlap with the above): ~40 more names. Modules: 17 classes + registry activations. Total specially handled: ~115
  names (CONJECTURE on exact count: overlaps between sets not deduplicated).
- Refusals (`raise FrontendError(` / `raise self...refusal` statements, multi-line messages counted whole, my scan): 409
  statements, 630 lines of 5753 = 10.9%. By category: P 112/178, C 115/155, O 74/113, R 43/70, I 34/59, X 18/25, L 8/16, S 5/14.
  Biggest: call_function 30/40, visit_materialized 26/40, multiply 13/18, reshape 5/17, add_loaded_table 5/13,
  attention_mask 10/13, index 11/12, concat 9/11, power 5/11, pad_positions 7/11. The guard `if` lines are not counted;
  a refusal costs ~1.3x its raise lines (CONJECTURE).
- Per-build equality reads: `self.literal(...)` appears in nearly every handler to compare an argument across builds
  (e.g. 7077, 7271, 9313, 9555); they belong to L, are a cross-cutting cost of the multi-build design, not of torch ops.

## 4. What a generic index-map rule would be, and what it cannot replace

Generic rule G: input = op's index map (each output coord an affine / floor-div / broadcast / concat / gather function of
input coords) + input axis types (role, Dim or extent expression, lineage, merged, keys, inserted); output = output axis
types incl. extent expressions. G replaces: (a) output Axis list; (b) extent expressions (`runtime_position` tuples);
(c) role of merged / split groups; (d) broadcast alignment; (e) type-directed refusals (e.g. scan along batch).
G does not replace: (i) per-build config equality (`literal`); (ii) executor layout (`physical_axes`, `materialize_layout`:
no index-map content, it is the executor's (batch,pos,feat) order); (iii) engine-primitive emission (`self.g.reshape/
slice/expand/...` with `attrs`); (iv) parameter/table/gather semantics; (v) scale-exponent measurement (`dim` -> `law`,
which G would turn into a derived value plus a check); (vi) the assumption-bearing refusals ("selecting 1 of n width-scaling
coordinates has no rule" 9896-9900: an engine-theory fact, not an index-map fact).

## 5. (P) handlers: axis facts, extra knowledge, replaceable lines

"A" = lines of the handler a generic G would replace (axis/extent/role derivation). Every A is CONJECTURE with the stated
reason. "Extra" = knowledge beyond the index map.

| handler (span) | output axes | extents / lineage | layout | extra knowledge beyond the index map | A (CONJ) | reason |
|---|---|---|---|---|---|---|
| reshape 8956 (151) | groups equal-product runs of in/out axes (9016-9042); role of group = role of **largest input axis** (9059-9060) | runtime lineage via `runtime_expression` 8971-8983: `("mul")`, `("floordiv")`, inferred -1 extent 9066-9078; `merged` for batch*pos 9044-9052, un-merge 9053-9058; size-1 inserted 9027-9031 | flattened -> `regroup_rows`/layout error 9093-9104 | role of a group is a heuristic ("largest axis"), not derived from a type of mixed roles; batch*pos merge keeps `keys=None` rule 9048; refuses runtime axis regrouped to literal sizes 9083-9088 | 105 | 8985-9092 is pure index-map grouping plus extent algebra; 8962-8984 arg parsing and 9093-9105 layout stay |
| regroup_rows 9107 (16), regroup 9123 (47), regroup_features 9170 (40) | takes the axes reshape built | none | all of it: `position_layout`, `g.reshape(... physical_shape ...)`, `source_batch_axis`, `slice` fallbacks | executor layout rules: when to emit reshape vs slice vs identity (`same_features`, `spatial`, `physical_change` 9139-9147); refuses "mix features with batch/positions" 9196-9203 | 0 | layout/primitive emission; replaced only if layout were a separate lowering pass (see 8) |
| permute 9223 (24), movedim 8695 (3) | `axes=[x.axes[k] for k in order]` 9226 | none | refuses position/feature reorder without recorded layout 9233-9236; `g.reshape(order=)` 9244 | executor can only reorder if layout recorded; param-view version duplicated 5766-5775 | 6 | 2 lines of axes reorder + type check; rest layout |
| flatten 9247 (22), fold_positions 9269 (19) | all-pos group -> one pos with `runtime_position=("mul",...)` 9254-9256 and `keys` rule 9257-9259; feats -> one feat `dim(sizes)` 9264; pos folded into feat -> `fold_positions` | product extent | `fold_positions` executes space-to-depth 9277-9285 | `keys` of merged axes (same fact as reshape 9048); only fixed blocks fold 9273-9276 | 15 | product of extents + role join; fold stays (refusal + exec) |
| unsqueeze inline 7285-7300 (16) | `Axis("pos", inserted=True)` 7288 | none | materialize / regroup choice 7290-7300 | inserted-axis is typed "pos" regardless of context | 5 | one axis insertion; rest layout |
| expand/repeat of ids inline 7308-7352 (45) | role of each new/grown axis read **from the roles of the axes its size expression reads** (`extent_roles` 4842, 7329-7351) | none | none | erased size-1 batch (Dynamo) refusals 7332-7346 | 35 | exactly "role from named dim"; with named dims the role is the dim's type, no expression reading |
| copies 9650 (26), repeat 9636 (14), copy_axis 9724 (27), expand_copies 9676 (33), implicit_broadcast 9709 (15), position_copies 9621 (15) | size-1 axis grown becomes `Axis("feat", dim(sizes))` iff `trailing_copies` or `inserted` & value has positions 9738-9749 else refuses "ambiguous (positions or features?)" | new feat dim | `expand_copies` removes physical singletons, reshapes to canonical order 9686-9707 | a size-1 axis grown has no type until a layout heuristic assigns it (`trailing_copies` 466; `inserted`) | 71 (copies 18, repeat 8, copy_axis 27, expand_copies 5, implicit_broadcast 15, position_copies 0) | with a named target dim the copy axis type is the dim's type, ambiguity cannot arise; implicit_broadcast is the same fact as torch broadcasting |
| index 9751 (138) | loop over items: None -> `Axis("pos", inserted)` 9802; slice keeps axis, runtime lineage `("slice",ext,start,stop,step)` 9809-9811; int drops pos 9834-9844; tensor list -> `Axis("pos", runtime_position=len(it))` 9843 | `("slice",...)` | `g.slice(position_index=, select=)`, `g.reshape(_insert_axes)` 9856-9886, `without_singletons` 9852 | refuses integer index of feat 9833, strided feat slice 9826, selection on multiple pos 9816; selects **fixed fraction** of a feat axis (`kept_fraction` 9210) | 60 | 9787-9845 is index-map -> axes; 9846-9887 emission |
| feature_index 9889 (24) | drops feat axis 9905 | none | `g.slice(...physical_index)` | refuses selecting 1 of n scaling coordinates 9896-9900 (theory) | 6 | axes drop is 1 line |
| getitem 10194 (72) | split/chunk piece: `Axis("feat", dim(sizes))` 10227 | fraction from `kept_fraction` 10236 | `g.slice(select=)` 10246 | `PIECES` peephole 10196; position split refused 10224 | 15 | piece axes; rest tuple/param/dispatch |
| position_crop 9913 (38) | crop = `F.pad` by negative amounts 9944-9947; end axes unchanged type | extents `difference(stop, extent)` 9946 | `pad_positions` | expresses a slice as a pad (a second form of the same extent as index's `("slice",...)` 9809): `canonical_extent` 199 and `padded_extent` 233 exist to reconcile | 20 | extent algebra 9936-9946 |
| gather 9974 (24), position_table 10103 (20), segment_sum 10050 (34), segment_base/fresh_zeros 9998-10019 (22) | `axes[k]=Axis("pos")` fixed extent 9993, 10119 | fixed | `g.slice(position_index=list)`, `g.position_reduce(table)` | requires fixed 1-D integer table; batch coupling refusal `BATCH_COUPLING` 9987, 10106; zero-base proof for scatter_add 9998-10019 | 23 (gather 8, table 5, segment 10) | one type rule: axis k pos -> pos(fixed) |
| concat 9541 (80) | pos/batch dim: `Axis(role, runtime_position=("add",*extents), source_extent=lineage)` 9589-9593 (extent = `source_extent` else `runtime_position` else build sizes 9579-9588); feat dim: `Axis("feat", dim(sizes))` 9617 | `("add",...)`, `canonical_extent` to test fixed 9590 | `g.concat(along="positions", physical_axis=)`, `canonical_operand` 9614 | params in cat (`param_tensor`) 9566; CLS-token case 9580 comment; feat-concat roles must equal 9608 | 30 | extents sum + role equality check |
| concat_pieces 10154 (40) | none | none | peephole: reader of cat that is exactly one operand | optimisation (skips concat+split) | 0 | no axis facts |
| spatial_pad 7366 (38), feature_pad 7404 (34), pad_positions 7438 (48) | pos axes get `("add",source,before+after)` / `padded_extent` 7476-7478; feat pad -> new `dim` | `("add")` | `g.spatial_transform(("pad",...))`, physical_shape | zero-pad of non-pos axes is identity 7457; batch pad refused 7455; nonzero value with runtime amounts refused 7445 (theory: constant inserted only at some extents) | 35 (12+8+15) | extent algebra and role checks |
| spatial_interpolate 7486 (39) | `("mul",source,factor)` 7515 | `("mul")` | `g.spatial_transform(("interpolate",factors))` | nearest, integer factor only 7498-7508 (config) | 10 | 5-line extent + roles check; rest config |
| roll 7525 (21), rolled_entries 7546 (13) | axes unchanged | none | `g.spatial_transform(("roll",...))`; ids rolled lazily 7538-7540 | roll along batch/merged/keys refused by `along` 7829 | 2 | identity on axis types |
| spatial_unfold 9372 (49), tensor_unfold 9421 (27), unfold_module 6313 (11) | `[batch, feat(out), pos(prod of per-axis ("conv"...))]` 9417; tensor_unfold: pos `("add",("floordiv",("add",source,-size),step),1)` 9440 plus new feat axis `taps` 9443 | `("conv",...)` same tuple as conv 6394 | physical identity reshape | `taps = dim(prod kernel)` | 35 (25+10+0) | extent formulas + axes; checks 9374-9386 duplicate the extent formula |
| broadcast_result 7939 (14), materialize_virtual_broadcast 7953 (32), broadcast 8318 (44), broadcast_heads 8860 (8), reinserted 8941 (15) | right-aligned: at each axis the operand that does not broadcast gives the lineage 7947-7950; broadcast of size-1 non-feat -> feat copies if inserted / trailing 8336-8347 | none | `materialize_virtual_broadcast` exposes metadata-only axes in one order before torch broadcasts 7953-7983; `broadcast` emits `g.expand` + canonical reorder 8350-8359 | batch axes must align 7957-7960; unequal-rank "virtual" broadcasts refused 7966 | 52 (14+0+25+8+5) | right-aligned broadcast is the standard rule; materialize is layout |

**P total A ≈ 530 lines of 1383 P-handler lines (1343 + 40 inline from call_function) ≈ 38% (CONJECTURE: per-row
estimates above; remaining ~62% is executor layout, primitive emission, per-build config equality, and refusals).**

## 6. (C) handlers: axis facts, extra knowledge, replaceable lines

C handlers are dominated by config checks, parameter/table classification and primitive emission, not axis derivation.

| handler (span) | output axes | extents | extra knowledge | A (CONJ) | reason |
|---|---|---|---|---|---|
| linear_module 6299 (14), F.linear inline 7200-7224 (25), param_linear 6880 (57), parameter_orientation 6937 (18) | `x.axes[:-1] + [Axis("feat", out)]` 6311, 7224 (`out = dim(sizes)`) | feat dim | requires trailing feat axis and no pos 6303-6306, 7206-7209 (type check = TOKEN_MIXING refusal); fan_in = `over` = last feat dim; `orientation` (0,1)/(1,0) from `parameter_map.axes` 6937-6953; tied-weight transpose 6919-6925; `uses` counts = batch*pos product 6972 | 8 | out axis is 1 line; param_linear is parameter/graph bookkeeping |
| embedding_module 6265 (34), F.embedding 7174-7199 (26), parameter_embedding 6982 (24), limit_lookup_rows 6955 (17) | ids axes + `Axis("feat", out)` 6297 | rebased lineage `rebase_position_lineage` 6280 (X) | embedding = linear on one-hot ids (`g.input(vocab)` 6277); options equality 6271; sparse/scale_grad refusals | 6 | out axis; the one-hot modelling is engine knowledge |
| convolution_module 6324 (76) | `[batch, feat(out), pos...]` 6397; each pos `("conv", source, k, s, p, d)` 6394 (same padding 6387 stays) | `("conv",...)` | requires exactly (batch, feat, pos*rank) roles 6327-6331; grouped vs ungrouped build equality 6334; kernel dim `prod(kernel_size)` 6341; groups dims 6352-6354; bias along channel 6379 | 20 | roles check 6327-6331 + extents loop 6383-6396 |
| pooling 9448 (55), pool_config 9503 (38) | `x.axes[:2] + [Axis("pos", extent)]` 9498; extent `("pool",...)` 9494 or adaptive size 9484 | `("pool",...)` | fixed count guard 9453-9454 (pool of growing count not modelled); only 2D | 20 | extents loop 9480-9497 + role check 9450 |
| reduction 9311 (54), objective_reduction 9288 (10) | `x.axes` minus reduced / keepdim -> feat dim 1 9343-9345 | `position_reduce` | batch reduction = objective, only mean/sum over all axes 9291; mixed pos+feat reduction refused 9333; amax refused 9334-9341 (theory: depends on tail law) | 12 | axes dropped is 3 lines + role checks |
| matmul 8773 (63), batch_scores 8836 (24) | q@k^T (a feat-last, b feat-pen-ultimate & pos-last): `a.axes[:-1]+[Axis("pos", runtime_position=b.axes[-1].runtime_position, keys=True)]` 8818; probs@v: `probs.axes[:-1]+[v.axes[-1]]` 8833 | key counts `checked_key_count` 8816, 8830 | **matches role patterns** instead of einsum labels (8802, 8806, 8820); primitive choice = contract (feat contraction) vs attend (pos contraction) by role pattern; param/const operands refused or special 8777-8801 | 28 | label contraction generalises both patterns; keys flag + primitive choice are type-directed |
| sdpa 8868 (73), attention_operand 8732 (41), attention 6605 (40), attention_mask 6645 (67), multihead_attention 6754 (126), score_mask 6512 (18), softmax 6530 (42) | attention output = q axes[:-1]+[v.axes[-1]] 8932; head axes via inserted-singleton detection 8879-8880 | key count | GQA/head broadcast `broadcast_heads` 8860; mask classification by executed values 6645-6711; softmax: dim role -> primitive (`feature_softmax` for feat, key softmax for pos pair; batch refused) 6542-6552 | 45 (sdpa 15, attention_operand 5, softmax 15, mha 10) | role -> primitive dispatch at softmax/sdpa is type-directed; masks/GQA are not index-map facts |
| multiply 8526 (120), power 8655 (27), lerp 8682 (13), add/addition/combination 7867-7938 (~65), add_constant 8208 (14) | `broadcast_result` 8611; feature-dims equality else `broadcast` 8606-8609; const/param/table cases keep x.axes | none | 100 of 120 `multiply` lines classify table / param / const operand and refuse (8535-8600); constant fused into the producer 8638-8642 (engine knowledge: `Primitive.output_factor`); residual add detected via stream 7926-7930 | 14 | only the `broadcast_result` call and feat-dim equality |
| feature_norm_module 6408 (77), group_norm 6572 (33), rms/layer_norm inline 7116-7173 (58), normalize_over 8362 (12) | axes unchanged | none | `normalized trailing axes must all be feature axes` 7125-7126 (type check); `over = feat_dims[-count:]` 7156; gain param/const classification; eps default from dtype 7146 | 12 | type check + `over`; rest eps/gain/param |
| scan 7842 (19), along 7829 (13) | unchanged | none | scan along batch / merged / keys refused 7834-7839 (type rule: "batch mixes examples") | 8 | the refusals are type rules |
| convolution/group/activation/dropout module wrappers 6400-6511 | unchanged | none | option equality across builds | 0 | config |

**C total A ≈ 175 lines of ~1520 C-handler lines (1395 + 126 inline) ≈ 11.5% (CONJECTURE per rows).**

## 7. Derived twice (same axis fact, different handlers)

### 7.1 Axis lineage of a getitem / permute / reshape of a *parameter* vs of an *activation*
`visit_materialized` 5654-5810 builds `ParameterMap.axes` for a parameter view three ways: getitem selectors 5661-5732
(own `scalar_expression` 5669 and `selector_expression` closures 5692), permutation 5766-5775, reshape/view by
size+stride matching 5777-5810. The activation counterparts: `index` 9787-9845, `permute` 9225-9226, `reshape` 9016-9092.
A third getitem-grammar parser serves fixed tables: `selector_expression` 6028 / `unified_step` 6012 / `selection_step`
6000. Three parsers of the same index grammar (5692, 6028, 9773-9845); `_permutation_order` 4475 is the only shared helper
(used at 5774 and 9225).

### 7.2 Extent formulas
- Conv/unfold extent `("conv", source, k, s, p, d)`: 6394 (conv_module) and 9397 (spatial_unfold); the same output-size
  arithmetic `(size+2p-d(k-1)-1)//s+1` at 9382-9384 (validation) and 9404-9406 (`fixed_output`) inside one method.
- Product extent `("mul", ...)`: reshape 9076, flatten 9256, unfold 9408, interpolate 7515. Reshape and flatten both
  compute the merged position extent AND the `keys` flag of merged positions (reshape 9048, flatten 9257-9259).
- Slice extent: `("slice",...)` in `index` 9809-9811; as a pad `("add", source, before, after)` in `position_crop`
  9946; `padded_extent` 233-239 and `canonical_extent` 199-217 exist to reconcile the two forms (the code itself
  needs a normaliser because two handlers derive the same extent in two shapes).

### 7.3 Feature extent `self.dim(*self.sizes(n,k))` (26 sites, 5873 6070 6282 6307 6340 7210 7434 7517 7518 8799 9264
9336 9347 9348 9361 9393 9473 9475 9617 9645 9670 9739 9749 9860 10145 10227): each handler re-derives "this output axis's
feature dim" by re-reading traced sizes; none derives it from the input axes. This is the scale-exponent derivation that
a typed calculus would do once.

### 7.4 Physical shape tuple `("batch" | pos size | feat dim)`
`input_layout` 4807; `spatial_interpolate` 7516; `reduction` 9346 and 9360; `pooling` 9472; `expand_copies` 9697;
`position_shape` 10143 (helper); `physical_shape` 8436 (another helper that overrides with `runtime_position`).
Two helpers and five inline copies.

### 7.5 Canonical (batch, pos, feat) order comprehension `[k for role in ("batch","pos","feat") for k,... if ...]`
5489 (token_order), 8286 (executor_table), 8316 (physical_token_order), 8421 (materialize_layout), 8519
(add_loaded_table), 9099 (reshape), 9204 (regroup_features), 9701 (expand_copies): 8 sites.

### 7.6 Right-aligned broadcast
`broadcast_result` 7947-7950, `param_variation` 7993 ("from the right"), `varied_axes` 8650, `add_table` 8460
(`lead = len(x.axes) - ndim`), `add_loaded_table` 8509 (`k = rank - len + j`), `broadcast_heads` 8863 (`offset`),
`materialize_virtual_broadcast` 7957-7966 (batch alignment): 7 sites for torch's one broadcasting rule.

### 7.7 "Size-1 axis becomes feature copies (vs positions)" decision
`copy_axis` 9738-9749 (`trailing_copies` 466 / `inserted`), `broadcast` 8336-8347 (same `trailing_copies` and
`inserted`), expand-of-ids role reading 7329-7351, `broadcast_heads` 8864-8866, `sdpa` single-head detection 8879-8880,
`attention_operand` 8737, `reinserted` 8941. Seven places; the underlying cause is `Axis("pos", inserted=True)` being
typed "pos" at birth (7288, 9029, 9802) and re-typed later by layout heuristics.

### 7.8 Selecting a fixed fraction of a feat axis
`index` 9824-9829 and `getitem` 10236 both call `kept_fraction`; `feature_index` 9889 re-derives the unbind case.

## 8. Answer to the swarm question (assessment)

1. **How much is a per-torch-op table a generic index-map rule would replace?** Axis/extent/role derivation inside P and
   C handlers: ≈ 705 lines (530 P + 175 C) of 5753 = 12% directly (CONJECTURE: sum of the per-row estimates in 5 and 6).
   Adding axis-lineage plumbing that exists only because dims are not first-class values (`shape_axes`, `read_axis`,
   `extent_roles`, `runtime_extent`, `depends_on_runtime_extent`, `extent_expression`, `rebase_position_lineage`,
   `base_extent`, `reads_batch_arange`: 12+15+16+5+21+26+29+19+7 = 150 lines; CONJECTURE: they vanish if FX size
   expressions carry named dims) gives ~855 lines = 15%. The duplicated parameter-view lineage (219 lines 5630-5848) would
   collapse into the same rule (CONJECTURE: it is the same index-map derivation applied to parameters): ~1070 = 19%.
2. **The bigger prize is layout, not roles.** The executor-order layer (`physical_axes`/`storage_axes` 113 mentions,
   `materialize_layout`/`position_layout`/`canonical_operand`/`traced_layout` 41 calls, X layout methods ≈124 lines,
   `regroup*` 103, `materialize_virtual_broadcast` 32, `expand_copies` 33) is ≈ 300 lines of methods plus scattered
   branches in nearly every P/C handler (CONJECTURE: ~400 total). It has no index-map content; it exists because the
   executor stores (batch,pos,feat) while handlers decide per op when to transpose. With axes as unordered named dims,
   layout becomes one lowering pass (emit transposes only where a primitive needs canonical order). This is the part a
   named-axis calculus would delete if the IR dropped positional axis order; a pure typing calculus over the current
   positional `Value` would not.
3. **Roles would become derived, and today's heuristics would be exposed.** Three cases decide an axis type by
   a rule that is not in the op: reshape "role of the largest input axis" 9059-9060; copies "feat iff trailing or inserted"
   9738-9749; matmul "role pattern" 8802-8820. In a typed calculus these become: join of input types for merged groups
   (with product types for batch*pos, already approximated by `merged`), the declared type of the new dim for copies, and
   label contraction typed by the contracted axis (feat -> contract, pos -> attend). That is a gain in generality and a
   cost: reshape of mixed-role groups must either be refused or given a product type (today it silently takes the largest).
4. **Extents/exponents are measured, not typed.** `dim` + `law` (L 260 lines + X) read exponents from traced builds.
   A typed calculus could derive each output exponent from the index map (sum for flatten/merge, same for pointwise/conv
   channels, etc.) and keep `_check_third_build` as the check; the 26 `self.dim(*self.sizes(...))` sites would shrink to
   an input-seed lookup. (CONJECTURE; exponent algebra for non-affine maps such as floor-div by build-dependent factors
   is the open case: `rounded_extents` 4693 shows the engine already meets these.)
5. **What does not go away** (PROVED by inspection of the tables above): refusals that carry engine theory (10.9% of
   lines), per-build config equality (`literal`), parameter/table/gather semantics (R 619 lines), id/window/rotary
   bookkeeping (I 474), stream/stack machinery (S 168), and primitive emission. ≈ 65-70% of the range is outside any axis
   calculus (CONJECTURE: 5753 minus ~1070 axis-derivable minus ~400 layout = ~4280 = 74%; conservatively 65-70% if I
   have over-credited P).
6. **Verified-core fit** (CLAUDE.md "single source"): the extent-expression IR (`"conv"`, `"pool"`, `"slice"`, `"add"`,
   `"mul"`, `"floordiv"`) and `canonical_extent` are the frontend-side soundness-relevant decision (is this axis fixed? do
   two extents agree?). They are Python (199-239) with no Lean twin in this range (QUOTED absence: no `core.` call in the
   handlers listed); a typed calculus would move them into `formal/TensorEngine/Core/` as the single source.

## 9. Caveats

- Method spans include docstrings and comments, as requested; refusal-line counts are from a paren-balance scan and
  undercount by a few lines where a message contains an unbalanced paren in a string.
- Tables outside 4535-10287 (`ACTIVATION_FUNCTIONS`, `_leaf_functions`, `LAYOUT_NAMES`, line 1-4534 helpers
  `_index_items`, `_piece_range`, `_parameter_operation`, `_apply_parameter_operation`, `trailing_copies`) are only
  quoted where the builder names them; their content belongs to the other worker's census.
- Handlers I did not read line by line (skimmed from docstring and call sites): `feature_input`, `feature_map_on_base_data`,
  `attention`, `attention_mask`, `reject_runtime_masks`, `multihead_attention`, `score_bias`, `gathered_entries`,
  `param_tensor`, `add_param`, `window_ids`, `reach_rows`, `id_maps`, `count_law`, `group_norm`, `feature_norm_module`.
  Their A-values are 0-10 each by name; none is a P handler except those flagged.
