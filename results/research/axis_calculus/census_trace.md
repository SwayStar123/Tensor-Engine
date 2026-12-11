# frontend.py 1-4534 census (master c2b094b52a)

Method: spans = outline start to next outline start, docstrings and comments included; `Traced` (714-1433) and a few constants blocks are split at method / item boundaries (a class cannot sit in one category without lying). Spans were summed by awk (4534 lines, no remainder). Nothing executed. Labels: QUOTED = read in the file at the cited line; PROVED = by the argument given; CONJECTURE = estimate or prediction. Per-op fractions are line estimates from reading each span (CONJECTURE unless a count is given).

## 1. Category totals

| cat | lines | % | spans (frontend.py:start-end) |
|---|---|---|---|
| a fx tracing / isolation / state / hooks / RNG | 740 | 16.3 | 536-593, 1434-1448, 1769-1818, 1855-1897, 2553-3126 |
| b graph-equals-model check | 676 | 14.9 | 956-1095, 2049-2552, 4370-4401 |
| c stacks / repeated blocks / depth | 636 | 14.0 | 1691-1759, 2021-2048, 3901-3966, 3970-4299, 4300-4369, 4402-4474 |
| d pattern canonicalisation | 542 | 12.0 | 137-140, 1819-1854, 3127-3166, 3216-3441, 3500-3735 |
| e per-op name tables / constant sets | 77 | 1.7 | 132-136, 345-348, 351-359, 362-372, 375-378, 399-425, 528-535, 596-598, 3442-3444, 3967-3969 |
| f axis / extent / layout bookkeeping | 458 | 10.1 | 177-312, 466-480, 657-713, 810-955, 3167-3186, 3445-3468, 4475-4534 |
| g multipliers / init / groups / Traced API | 702 | 15.5 | 125-127, 163-176, 714-809, 1096-1433, 1449-1690, 1760-1768 |
| h refusal message text | 71 | 1.6 | 128-131, 141-162, 360-361, 373-374, 379-398, 426-436, 520-527, 594-595 |
| i other | 632 | 13.9 | see 1.1 |
| total | 4534 | 100 | |

### 1.1 Category i (other), named
| sub | lines | spans |
|---|---|---|
| module docstring, imports, `ProbedEffectivePositions` record | 124 | 1-124 |
| P_eff diagnostics of linear uses (`_probe_effective_positions`; keyed on op.kind == "linear") | 123 | 1898-2020 |
| behavioural classification of an op on a parameter (layout vs elementwise map, finite differences) | 165 | 3736-3900 |
| activation cap / sign / magnitude analysis of parameter maps | 58 | 599-656 |
| parameter-map record + 3 `Stated` assumptions | 32 | 313-344 |
| generic fx walkers (`_value_inputs`, `_ancestors`, `_chain`, `_score_path`, `_runtime_sources`, `_multiplied`) | 68 | 437-465, 481-519 |
| `_apply`, `_activation` (registry option lookup), `_rms_spread`, `_token_root`, `_extracted`, `_same_map`, EXPORT_CONSTANT, EXPONENT_DENOMINATOR | 62 | 349-350, 3187-3215, 3469-3499 |

Sum of i = 124+123+165+58+32+68+62 = 632 (PROVED by the awk total above).

## 2. Per category: per-op share and what an index-map rule would do

"Per-op" = logic keyed on a specific op name, target, module class or primitive kind. "Index-map rule" = a generic rule that reads the op's index map (output coordinate to input coordinate, plus extents) and derives role, extent, layout and lineage.

| cat | per-op lines (est.) | per-op share | index-map verdict |
|---|---|---|---|
| a | ~50: SDPA gqa check and `max_norm` table restore in `_Recorder` (536-575, QUOTED `n.target is F.scaled_dot_product_attention` 566), `_leaf_functions` over `ACTIVATION_FUNCTIONS` (2558-2568), RANDOM_DRAWS in `_data_dependent_branch` (2589) | ~7% | Not replaced. Tracing, isolation, state digests, closures, RNG fingerprints are about the user's Python, not axes. The gqa check duplicates a head-count fact the index map of SDPA would carry (partial). |
| b | ~110: dropout family `_MASKED` / `_MASKED_INPLACE` / `_RowMajorDropout` (2389-2410), `_FloatDtype.CASTS` (2411-2456), `_ReplayedDraws` keyed on DATA_DRAWS (2457-2475), norm-ball compare (2523-2537), `_stored_reshaped` (2049-2056) | ~16% | Stays. It is the independent oracle (numerical execution), by design must not read the calculus. Only the per-op emulation of random draws and dtype casts is op-keyed, and those are torch semantics, not index maps. |
| c | ~40: `AFFINE_NORMS` and `_carried` (3967-4000, norm gain/bias vs data argument); numeric constants go through `Primitive.numeric_args` (registry, not names, QUOTED near 4380, 4410) | ~6% | Mostly stays (module-tree and executed-structure matching). `_carried` partly replaced: "which argument carries the stream" is the identity-like input of the op's index map. `_numeric_*` (73) is a depth law per constant: orthogonal. |
| d | 542 of 542 are pattern-specific (norms 3216-3323, rotary 3500-3735, grouped softmax 3675-3696, piece ranges 3352-3395, broadcast ranks 3324-3351, conv refold 3127-3166, `canonical_graph/_canonical` driver 1819-1854) | 100% pattern, ~0% op-name-free | Partly: ~170 lines (31%) would go: `_explicit_broadcast_ranks` (28, writes the broadcast index map by hand), `_piece_range` (44, a slice-of-cat index map), `_keeps_entries/_view_source/_literal_product` (~30, "which ops keep entries"), `_rotate_half_sign` (46, already evaluates a signed permutation on distinct entries: that is a probed index map). Stays: norm and rotary recognisers (composite value-level rewrites, need the term IR of stage 1, not an index map), conv refold (Dynamo artifact), grouped softmax (value-level). |
| e | 77 of 77 | 100% | See section 3: most tables enumerate view / index / layout ops and would go; draw, loss, sort, relabel tables are not index maps. |
| f | ~75: `_permutation_order` (4475-4534: t, T, mT, permute, transpose, movedim by name), `_index_items`, `trailing_copies` (466-480) | ~16% | Replaced: `_permutation_order`, `_index_items`, getitem parsing. Generic but exactly what an extent-typed calculus owns: `canonical_extent`, `_combined_terms`, `padded_extent` (~65) would become the extent algebra of the types. `Axis`/`Value` (136) are the carrier of five untyped side facts (see section 4): would become derived from the index map. `_storage_blocks/_singleton_placements/_built_sizes` (57+146) infer which stored dim is which extent by entry counts and guess singleton placement (QUOTED 683-713): a labelled storage index map would make it a lookup. |
| g | ~0 per-op | ~0% | Not replaced (user-facing API; init, groups, multipliers consume the derived coefficients). `trace` (242) drives builds and stack discovery: generic. |
| h | ~35 mention ops in text (HAND_WRITTEN_MASK, MASK_HINT, TRANSPOSED_CONVOLUTION_UNSUPPORTED, `_expression`) | ~50% text names an op, 0% logic | Not replaced; refusals follow whatever the types forbid. Several (BATCH_COUPLING 395, TOKEN_MIXING 392) describe a fact an axis-typed index map would state ("a gather along a batch label"). |
| i | ~250: P_eff keyed on linear (123), `_score_path` / SCORE_CONTRACTIONS (68), activation cap/sign by op_key neg/mul/truediv (58) | ~40% | The 165-line parameter-map probe is behavioural (op classified by perturbation, QUOTED in 3736-3900): it is already a probed index map and would stay as the fallback or be replaced by the declared map. Rest stays. |

Whole-region totals (CONJECTURE, from above): per-op logic about 330 of 4534 lines (7%); per-op tables+logic that an index-map rule replaces or shrinks: e (about 50 of 77) + d (170) + f (75) + parts of c/i (~40) = about 335 lines (7.4%). The other builder half (4535-end, other worker) holds the large dispatch (`op_key`/`call_key` hits: 50 here, 54 there; `target is`/`target in (...)` tests: 5 here, 17 there, counted by grep).

## 3. Name tables (frontend.py defs; readers by line)

Entries count the names enumerated (overlaps double counted). "builder" = `_Builder`, lines 4535 on (the other worker's span).

| table (def line) | entries | read at (frontend.py) | outside file | index-map replaces? |
|---|---|---|---|---|
| SHAPE_ONLY (347) | 6 | 5579, 6230, 6237 | `structural.py:417` has its own SHAPE_ONLY (aten, 6 ops) used 496 | partly: signature says which args are shapes |
| FACTORIES (348) | 3 | 5581 | - | no (factory, not a map) |
| INDEX_READS (351) | 5 | 5469, 5601 | - | yes (gather index map) |
| ID_ARITHMETIC (353) | 23 | 5584 | - | no (value law on ids, window ids) |
| TABLE_VIEWS (357) | 6 | 596 (via CAP_KEEPING), 5953, 5995, 5997 | - | yes |
| SELECTOR_OPERATIONS (358) | 5 | 4852, 6041 | - | no (runtime-extent selector grammar) |
| POSITION_VIEWS (363) | 17 | 5600 | - | yes |
| RANDOM_DRAWS (366) | 15 | 2589, 5465, 5606, 5921, 7792 | - | no |
| STANDARD_NORMAL_DRAWS / UNIFORM_DRAWS / DATA_DRAWS (368-370) | 3 / 2 / 5 | 370; 6108, 6138; 2181, 2466, 6094 | `tests/test_frontend_cases_misc.py` reads DATA_DRAWS | no |
| INDEX_WRITES (371) | 12 | 5469 | - | partly (scatter index map; write semantics stay) |
| SORTS (375) | 2 | 5467 | - | partly (data-dependent map: derived refusal) |
| RELABELS (376) (+ `fx_rewrites.CLAMPS`, 5) | 7 | 5588 | - | no |
| LOSS_FUNCTIONS (378) | 2 | 5566, 5568 | - | no (objective) |
| SEGMENT_SUMS (399) | 4 | 418, 3687, 7259 | - | yes |
| ZERO_FACTORIES (400) | 3 | 8253, 10016 | - | no |
| LAYOUT_ROLES (401) | 8 letters | 402-403, 6057, 6062 | - | no (user layout alphabet) |
| POOL_MODULES / POOL_FUNCTIONS (404-405) | 4 / 4 | 5505, 10277; 417, 7072 | - | yes (window index map) |
| LAYOUT_NAMES (412) | ~47 | 5453, 5457 | - | yes (the op list for "acts on entries wherever the layout puts them") |
| LAYOUT_TARGETS (417) | 7 | 5457 | - | yes |
| LAYOUT_KEYS (418) | 11 | 5458 | - | yes |
| TRAILING_FEATURE_TARGETS (419) | 5 | 5458 | - | yes (feature axis last = a type constraint) |
| FIRST_ARGUMENT_VALUES (422) | 9 | 443 | - | yes |
| SCORE_CONTRACTIONS (423) | 4 | 506, 516, 517 | - | partly (contraction labels) |
| CAP_KEEPING (596) | ~17 | 605 | - | yes |
| ENTRY_MOVES (3396) | 13 | 3412, 3421 | - | yes |
| VIEW_READS (3442) | 11 | 3501, 3503 | - | yes |
| AFFINE_NORMS (3967) | 2 | 3990 | - | partly |
| CONVOLUTION_MODULES (134) | 3 | 3132, 5503, 10273 | - | partly (conv window map) |
| TRANSPOSED_CONVOLUTION_FUNCTIONS (132) | 3 | 5463 | - | refusal today; derivable once conv map exists |
| ACTIVATION_MODULES / SHIFTED_* (345-346) | registry-derived | 599-640 (`_activation_names`), builder | - | no (read from `activations.ACTIVATIONS`, not hand-listed here) |

Totals: 30 hand-written sets, about 270 name entries, of which roughly 130 are repeats of the same view / identity / entry-moving ops. At least 8 sets answer "does this op only move entries, and how": TABLE_VIEWS, POSITION_VIEWS, CAP_KEEPING, VIEW_READS, ENTRY_MOVES, FIRST_ARGUMENT_VALUES, LAYOUT_NAMES (+ LAYOUT_KEYS), `fx_ops.IDENTITY_METHODS`. PROVED by reading the defs: their members differ (POSITION_VIEWS has repeat, TABLE_VIEWS flatten, CAP_KEEPING squeeze/cat, VIEW_READS transpose/permute/double), so each caller silently sees a different notion of view. Most readers sit in `_Builder` (4535-end); inside 1-4534 only 12 name sites read a table.

## 4. Duplicated axis facts inside 1-4534

1. Which ops keep entries (a view): `_view_of`+CAP_KEEPING (599-610), `_keeps_entries`+VIEW_READS (3500-3510), `_placeholder_view` (652), `_chain` (481), `_value_inputs`+FIRST_ARGUMENT_VALUES (437-446), ENTRY_MOVES (3396), LAYOUT_NAMES (412): seven computations of one fact with seven op lists.
2. getitem index parsing: `_index_items` (472-479), `_piece_range` (3374-3386), `_keeps_entries` (3505-3509), plus `_permutation_order` (4475) for permutes.
3. Where a stored dim sits relative to extents: `Value.storage_axes/part_roles` (264-312), `_storage_blocks`/`_singleton_placements` (657-713), `Traced._built_sizes/_block_sizes` (842-911), `_stored_reshaped` (2049), `Traced.parameter_layouts` (field, 760-770), `linear_nodes ... transposed` (field).
4. Stack membership and index: `Traced._unstacked_name` (778), `Traced.layer` (796) = `_stack_layer` (2021), `_concrete_stack_members` (2033), `_sharing_key` (1769), `stack_member/stack_block` (3911-3925), `_renumbered` (4125), `Traced.stack_members` vs `trace` (1449-1690 builds `stack_members` again at 1651-1656).
5. Exponent of a size: `_exponent_reading` (3181, log ratio limited to denominator 16), `_extent_options` (835, floor/ceil), `_rounded_base_sizes` (875, bounds), `_power/_monomial` (3445-3468), `_numeric_depths` (4427): the same power law read five ways; `_third_value` (3167) picks the check build.
6. Roles: `LAYOUT_ROLES` letters (401), `Axis.role` strings, `Value.part_roles` and `loss_roles` ("key"), `Traced.loss_roles` field; "batch/pos/feat" re-typed in each.
7. Five side facts hung on `Axis` with `compare=False` (177-190): `runtime_position`, `source_extent`, `merged`, `keys`, `inserted`: each is a lineage the index map of the op that created the axis already determines. `finite_key_count/checked_key_count` (242-262) rederive "keys" from `runtime_position`. QUOTED 181-189. CONJECTURE: each is set by hand per op in `_Builder`, the other worker's span.
8. Broadcast rank: `_explicit_broadcast_ranks` (3324) rewrites leading size-1 axes; `trailing_copies` (466) and `Axis.inserted` track size-1 axes again.
9. Tied/shared parameter identity: `parameter_identity` (2569), `_sharing` (1775), `Traced._alias_tied_names` (801): three views of one identity.
10. Table-name duplication across files: `SHAPE_ONLY` in `frontend.py:347` (torch names) and `structural.py:417` (aten ops).

## 5. Answer to the swarm question (this half)

- Per-torch-op knowledge in 1-4534 is small: about 7% of lines (section 2), 77 lines of name tables (1.7%), 50 `op_key/call_key` sites. The mass is not an op table: 14.9% is the graph-equals-model oracle, 16.3% tracing and state, 14.0% depth/stack machinery, 15.5% the user API. PROVED by the awk table: e + f(per-op part) + d(index-map part) < 8%.
- Roughly 335 lines here (7.4%) are replaceable by a generic index-map rule, concentrated in: the 8 overlapping "does this op only move entries" sets, `_permutation_order`, `_index_items`, `_explicit_broadcast_ranks`, `_piece_range`, and part of `_rotate_half_sign`.
- Axis facts (role, extent, layout, lineage) are not mainly an op table here; they are re-derived at least 8 times with different op lists (section 4). A dimension-type calculus's gain in this half is consistency (one definition of a view and of a stored layout), not line count. CONJECTURE.
- The oracle (b), tracing (a) and API (g) must stay whatever the calculus is: 2118 lines (46.7%) in a, b, g.
