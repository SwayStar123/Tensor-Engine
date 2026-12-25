F200-G01d | DONE | 16 of 18 index/layout ops (89%) are certifiable with zero new core code; gather (N-d index) and scatter need a new Action/checker

Census at master bbf02df. Every op but `gather` and `scatter` already has a term row (`defn/term.py` `Ix`) that
`defn/reads.py:211-236` encodes into a `Core/TermIndex` `Action` with proved read semantics
(`Proofs/Core/Term.lean` `Action.Read`, `substitute_may`). The missing piece is the proposer, not the checker:
`aten_lowering.to_term` reads pointwise ops and reductions only, so `squeeze`, `select`, `flip`, `tile` die there
today with "no scalar law". Probe (45 small models, torch 2.16, **core not built**): 20 derive, 21 refused at
trace, 4 trace then stop on "verified core unavailable". "Certify" = sound index reads of the proposed row;
term = torch stays differential (`check_forward`, primcheck), and extent/role laws (e.g. width + pad is no power
law) stay refusals. Not measured: a core-backed run, and how much of the 903 arm lines is role typing that stays.

## Per-op table

Today: H = hand-ruled arm, R = refused, H/R = arm with refused sub-cases (probe evidence in `probe.out`).

| op | today | index-map row the proposer emits | Core action (exists) | new core? |
|---|---|---|---|---|
| view / reshape | H/R (literal regroup of a runtime position axis refused) | `Radix(axes, outs)` | `radix` (flat-index equality) | no |
| flatten | H/R (batch or growing position into features refused) | `Radix` | `radix` | no |
| permute | H/R (feature reorder without a recorded layout refused) | `Radix((), ())` (labels are named) | `copy` | no |
| transpose | H/R (same arm) | same | `copy` | no |
| expand | H (needs core: `Copy`) | `Bc(axis, extent)` | `copy` + `Core/Copy` | no |
| slice | H/R (strided feature slice, slicing positions of a split refused) | `Gat(slice)` | `slice` (start/stop/step) | no |
| index_select | H/R (fixed ids on positions; a table growing with a scaling axis refused) | `Gat(ids)` | `gather` | no (fixed ids) |
| gather | R (falls to lowering, refused) | index constant along all but one axis: `Gat(ids)`; a true N-d index has no row | `gather` for the separable case only | **yes**: a multi-axis table action |
| scatter | R (`scatter_add` is hand-ruled as a segment sum) | permutation index: the inverse `Gat(ids)` | `gather` reads it, nothing certifies injectivity (`Selection.injectiveMove` lists radix/drop/crop/range) | **yes**: an injective-ids check; colliding writes stay refused |
| cat | H (needs core: copies) | `Cat(out, axes)` | `part` | no |
| stack | H via rewrite `stacks_as_cat` | `Bc(unit, 1)` then `Cat` | `copy`, `part` | no |
| split | H/R (only as cat's inverse; tuple output and positions refused) | one `Gat(slice)` per piece | `slice` | no |
| chunk | H/R (same) | same | `slice` | no |
| pad | H/R (constant; fixed pad of a scaling feature axis refused: extent law, stays) | `Aff(lo, hi, fill)` | `affine`, one frame | no (constant mode) |
| roll | H | `Mod(axis, out, shift)` | `roll` | no |
| unfold | H (`Tensor.unfold`, `F.unfold`, `nn.Unfold`) | `Aff(window, tap)` (+ `Radix` to pack) | `affine`; packed multi-frame windows read as unconstrained (sound, coarse) | no |
| pixel_shuffle | H via rewrite `canonical_depth_to_space`; `pixel_unshuffle` R | `Radix`, permutation, `Radix` | `radix`, `copy` | no |
| also: unflatten, narrow, movedim | H | as above | as above | no |

Precision caveat, no soundness cost: `substitute` keeps a `radix` only over plain outputs, so radix-over-radix
(pixel_shuffle, flatten then view) widens to `unknown`; an exact composed regroup would be new core code.

## Hand-written lines that would go (upper bounds)

- `frontend.py`, 903 lines in 32 layout methods of `_Builder`: `reshape` 9500-9651, `regroup` 9669-9714, `permute`
  9773-9795, `flatten` 9797-9818, `spatial_unfold` 9915-9952, `tensor_unfold` 9954-9979, `concat` 10074-10160,
  `copy_extents` 10177-10223, `repeat` / `copies` / `broadcast_copy` / `implicit_broadcast` 10260-10354, `gather`
  10618-10640, `segment_sum` 10694-10726, `concat_pieces` 10798-10836, `getitem` 10838-10909, `spatial_pad`
  7876-7912, `roll` 8035-8054, `slice_ids` 8148-8164, layout helpers (`materialize_layout`, `record_layout`,
  `traced_layout`, `position_layout`, `select_table`, `table_rows`, `split_blocks`, `alias_layout`,
  `handles_layout`), plus dispatch arms 7563-7650 and the op-name sets 406-480. Their axis-role typing
  (batch / pos / feat, runtime extents) is not index-only and must move into the proposer's label choice.
- `fx_rewrites.py`, about 250 lines: `slice_writes_as_cat` with helpers 78-165, `canonical_depth_to_space` 172-215,
  `stacks_as_cat` 260-282, `narrows_as_slices` 301-328, `parameter_splits_as_indexing` 334-374.
- Hand twins of what the core derives from the row: `Map(...)` declarations at `primitives/reshape.py:520-534` and
  `primitives/concat.py:150-153`. `index_maps.py` (1,082 lines) was not audited line by line; `fx_ops.py` loses
  only `RESHAPES` (line 122).

## Reproduce

`python fleet/G01d/probe.py` from the repo root with torch installed (about 4 minutes).
