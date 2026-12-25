# One index-map reader for the frontend's layout facts (prototype, master bbf02df)

Question: can one reader of each op's index map, with the facts decided by the verified core, replace
`frontend.py`'s per-op axis tracking and its refusals?

Answer: yes for the layout facts (98.9% agreement on the corpus with no per-op code), no for "most of
`frontend.py`": about a quarter of the file is layout (estimate below); the rest is semantic lowering and checks.

## Prototype

`reader.py` reads a traced op's index map from the op alone: it perturbs one slab of one operand axis and records
which output slabs move. The relation is classified in a small language: shared radix digits (identity, flatten,
split, tile), affine (slice, stride, flip, pad), prefix, window, table, copy, an operand's part, none/whole. Axis
labels (radix digits of root axes) are carried along the relations; role, flattened parts and extent lineage are
functions of the labels. No op name is read anywhere. `compare.py` runs it on every node of the corpus against the
frontend's `Value.axes`; `layout_probes.py` on layout ops the frontend refuses; `lines.py` counts lines.

The probe is a measurement, not a proof. The shipped reader is symbolic (below) and the probe becomes its
differential test.

## Measurements (26 corpus cases, torch 2.14.1; 20 traced, 6 refused by the frontend)

| | |
|---|---|
| nodes read / not replayed | 3,180 / 0 |
| relations inside the language | 34,240 of 34,380 (119 `other`, 21 unprobed) |
| axes compared (extent > 1, frontend keeps a layout) | 4,538 |
| agree | 4,489 (98.9%) |
| reader sharper: `arange(batch)` is a batch axis, the frontend says position | 20 |
| reader finer: an unpatchify axis kept as (position, feature) digits | 2 |
| convention: a fixed-extent index axis the frontend calls a position, the reader has no lineage for | 9 |
| reader looser: a 3x3 window on a 2x2 or 4x4 map reads as whole, and what follows it | 18 |
| unit axes (role is a label only): same / different | 128 / 312 |
| axes the frontend keeps no layout for (constants, parameters, masks), all labelled by the reader | 3,639 |
| runtime extents the frontend records, traced by the reader to an input axis | 1,133 of 1,133 |
| nodes read differently at the two widths (all in `diffusers_unet`: channels = H*W = 16) | 27 of 3,180 |

Every "looser" and "differently at two widths" case is the probe's resolution at the corpus's tiny, coinciding
extents (B = heads = 2, T = head_dim = 4), not the map language. It is the reason the shipped reader must not probe.

Refusals:
- `diffusers_unet` fails on master in this environment (`test_community_model_corpus[diffusers_unet]`, 1 failed):
  "the axes of operand ...conv1.bias are unknown ..., so the broadcast between them is not derived". The reader reads
  that node: two axes line up, two are copies.
- `layout_probes.py`: 14 layout ops between two linear maps. The frontend refuses 7 (flip, `repeat_interleave`,
  `repeat`, both feature/position regroups, `expand` of a flattened batch, `diagonal`); the reader reads all 14 inside
  the language, alike at both widths. "Batch into positions" comes out as a (batch, position) axis under a copied
  one: a refusal with its reason derived from the label, not written per op.
- The other five corpus refusals (padding mask values, `histc` dispatch, LayerDrop) are semantic; the reader does not
  touch them.

## Lines (`frontend_functions.json`: one reading of each function; fractions are estimates, not measurements)

| category | functions | lines | layout lines | refusals | layout refusals |
|---|---|---|---|---|---|
| layout | 74 | 1,272 | 1,272 | 66 | 65 |
| layout mixed with lowering | 87 | 3,357 | ~1,490 | 282 | 123 |
| semantic lowering | 194 | 2,829 | 0 | 137 | 1 |
| checks, replay, isolation | 94 | 1,587 | 0 | 42 | 0 |
| other | 58 | 755 | 0 | 13 | 0 |

About 2,760 of 10,931 lines (25%) and 189 of 540 refusals (35%). Deleted whole: `_Builder.reshape` (152),
`_permutation_order` (58), `copy_extents` (47), `stand_in` (44), `broadcast` (43), `replays` (40),
`regroup_features` (39), `_piece_range` (37), `position_crop` (37), `copy_axis` (36),
`materialize_virtual_broadcast` (31), `rebase_position_lineage` (28), `extent_expression` (26), `flatten`,
`canonical_extent`, `_combined_terms`, `Axis.merged/inserted`. Mostly deleted: `index` (139), `concat` (87),
`getitem` (72), `pad_positions`, `concat_pieces`, `regroup`, `expand_copies`, `permute`, `extent_free`.
The prototype reader is 506 lines, half of it the probe.

## Design

1. **One map language, the core's.** `Core/TermIndex.lean` already has it for primitive terms: `Action` (`copy`,
   `bind`, `pick`, `slice`, `gather`, `part`, `radix`, `affine` windows, `roll`, `table`, `unknown`) and `Size`
   (extents as `lit/dim/axis/add/mul/div`). The frontend emits each traced op as a `defn.term.Move` in that language.
2. **Reader = one table, no layouts.** Core ATen op -> its `Action`s from its arguments: about 25 movement ops, and
   three schema classes for the rest (pointwise: `copy` with broadcast; reduction: `bind`; contraction and
   convolution: `bind` and `affine`). Composite ops go through the decomposition `aten_lowering.py` already runs. An
   op outside the table is `unknown`, which decides nothing.
3. **The core decides every fact** (new `Core/Layout.lean`, composing what exists):
   - role and flattened parts: `AxisImage.compile/classify` (digits `own/copy/repeated/cut/fixed/spread`; proved
     `coverage`, `slots_sound`, `regroup_sound`);
   - bijection, crop, copy: `Selection.once` and `Transport.analyse` (`unchanged/single/active`);
   - coverage of positions: `Reads` over the composed map (`Term.lean`'s `Mode.then`, `joinIndices`);
   - extent dependence: `Size` normal forms (replaces `canonical_extent`, `read_at_runtime`, `padded_extent`).
   The verdict per axis is a positive certificate or `unknown` with the first undecided instruction: the refusal text
   is derived. Without the core, every axis is `unknown`.
4. **Boundary test.** The probe of this prototype, at distinct prime extents, checks each table row against torch
   (as `primcheck` does for ops). It replaces the per-arm layout tests.

Open: roles of axes with no lineage (the 9 "convention" axes) need a stated rule; `Axis.keys` (query/key) is a
label fact (two position digits of one root) not yet compared here.

## Migration (each step lands alone)

1. Reader table for the movement ops plus a shipped cross-check: after `_Builder.run`, each movement node's
   `Value.axes` must equal the roles the core decides from its `Move`; a mismatch is a `FrontendError` naming both.
   Deletes nothing, turns silent layout holes into refusals, has a plant and the prime-extent probe as its test.
2. Regroups: the map is the authority for view/reshape/flatten/unflatten. Delete `reshape`, `regroup`,
   `regroup_features`, `flatten`, `_permutation_order`.
3. Selections: slice, index, getitem, crop, pad, flip, roll. Delete `index`'s and `getitem`'s axis code,
   `position_crop`, `pad_positions`, `_piece_range`.
4. Copies and joins: expand, repeat, broadcast, cat, stack. Delete `copy_extents`, `copy_axis`, `expand_copies`,
   `broadcast`, `materialize_virtual_broadcast`, `concat_pieces`.
5. Extents as `Size`: delete `canonical_extent`, `_combined_terms`, `extent_expression`, `replays`, `stand_in`,
   `extent_free`, `rebase_position_lineage`.
6. Computing ops take their axis facts from their primitive's own term; `Axis` becomes a view of the label; delete
   `merged`, `inserted`, `physical_axes`, `storage_axes` and the cross-check of step 1.
