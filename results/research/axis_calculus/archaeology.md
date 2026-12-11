# Axis bug archaeology (master c2b094b52a, 2010 commits, 2026-09-30 .. 2026-12-11)

Labels: Q = QUOTED (commit, path or findings entry), P = PROVED (read directly from a diff/stat), C = CONJECTURE (my verdict or estimate).
Method: git log --grep over axis/extent/layout/... (785 subject/body hits), `git log -- frontend.py index_maps.py soundness.py physical_layout.py roles.py counts.py lineage.py`, findings_log.md, done.md, todo.md; diffs read for the rows below. Nothing was run.

## 0. What the hand-maintained bookkeeping is today (P, measured by grep/wc)
- `frontend.py` 10,287 lines. `Axis` (frontend.py:177) = `role` ("batch"/"pos"/"feat") + `dim` + five `compare=False` side fields: `runtime_position`, `source_extent`, `merged`, `keys`, `inserted`. 148 `role ==` tests, 97 `physical_axes`, 35 `storage_axes` uses; a `Value` carries both `axes` and a separate `physical_axes`/`storage_axes` (layout) record.
- Primitive hooks: 48 primitive files; 45 define `axis_links`, 44 `index_map`, 11 `lineage`, 19 touch `physical_layout`/`output_layout`. A second axis-identity system exists in `tp/spaces.py` (222 lines, "a name must not label two index spaces", Q docstring).
- Position axis is a convention: `soundness.position_axis` = axis 1 after batch, else a channels-first "recorded entry" (`index_maps.recorded_index`) (Q fce71ddb80). todo.md:731 (Q): "Positions are implicit in the IR, so position independence can't be stated; ~40 lineage rules".
- After #702 the extent check STILL skips (tests/test_soundness.py:334-339, Q): outputs of reshape, spatial_pool, spatial_transform, linear (a convolution's channel-first positions) "not derived"; inputs of linear, position_reduce, reshape, spatial_pool, spatial_transform, unfold "not derived".

## 1. Per-commit table
Class codes: A extent never compared / compared wrongly; B wrong role or axis identity; C layout permutation lost/misread; D merged/flattened lineage lost; E position lineage/count wrong; F head/group/expert attached wrong; G op missing from a table / silent default; H read set over/under-claimed; I grid/stride/pad arithmetic; J scaling exponent on wrong/missing axis or hidden axis; K fan_in/fan_out; L copy-axis (dependence) lineage; M premise attached to wrong row.
Verdict: IMP = calculus makes the wrong state unrepresentable/derived; CAUGHT = a by-construction check fails; NOT = not addressed (theory, mask semantics, executor, content of an index map). All verdicts are C (conjecture) except where noted.
Lines = tensor_engine/ source lines (+add/-del) attributable to the axis fix; "~" = my estimate from file-level numstat of a squash that mixes concerns (P for the whole-commit numbers in notes); tests excluded.

| # | commit (PR) | date | bug (one line) | class | lines | verdict |
|---|---|---|---|---|---|---|
| 1 | fce71ddb80 (#702) | 12-11 | channels-first unfold output (batch,width,taps,grid): extent never compared (`check_extents` read axis 1 only); corpus grid was 2x2/seq 4, recorded grid 1 vs executed 3x3 | A (I,C) | +35/-15 (P) | IMP (never compared); the grid formula would be CAUGHT |
| 2 | b18dbcb715 (#697) | 12-11 | same gap listed in an `UNCHECKED_EXTENTS` allow-list instead of closed (split-taps unfold output, reshape input) | A | 0 src (tests +4/-1) | IMP (no allow-list: comparison uniform over axes) |
| 3 | c8f2e71453 (#698, E14/E15) | 12-11 | key restriction's empty rows claimed shown through earlier mask / queries-concat / zeroing op / differential weights; fixed with `NARROWED` state + executed probes (whole squash +162/-51, incl. E1/E3/E9) | H | +162/-51 | NOT (mask-emptiness semantics inside an index map) |
| 4 | 3ae0b5c915 (#696, E3) | 12-11 | undecided position mean read independent by attend/pool/delta; now coherent (E1 parity part is not axis) | E | ~+10/-5 | NOT (dependence reading of a position mean) |
| 5 | 438ffa7c15 (#688) | 12-10 | execution dump built `Shape` with width/depth ratios only; engine axis `seq` missing -> `--freeze-rules` crash | J | +8/-1 (tools) | CAUGHT (a total per-axis map over derived axes) |
| 6 | e7b5c3cd59 (#647, ports #318/#321) | 12-09 | `provenance.grows` / dilution read `d.size.get("width")` only: sums over a dim growing along fx/depth/heads/experts read CLT; executed slope ~0 vs derived -1/2 (findings 12-07) | J | ~+32/-9 (P: provenance.py of +625/-158) | IMP (growth = symbolic extent expression in all axes) |
| 7 | 7cfa0c1bef (#517) | 11-30 | GQA key bias kept live: `Expand.invariance` passed only the feature-constant shift, not position/key-constant shifts (findings 11-29: gradient exactly 0, engine stepped it) | B (F) | +4/-2 (P) | IMP (shift invariance per axis sort from the copy's index map) |
| 8 | 8bfdb95953 (#492) | 11-27 | traced batch concat layout ("add" of batches) read as a position count; keepdim-less reduction has no position axis; traced input axes frozen at sampled length; position table claimed every position per row; attention values read at every key (findings 11-25) | E (A) | ~+55 bug parts; whole refactor +812/-623 (P) | CAUGHT (extents as one forward pass vs executed); the refactor itself IS the calculus' first step |
| 9 | f2eac81eb3 (#506) | 11-27 | read-set overclaims through the "every position" default: one-slot pool, feature scan, RoPE partner, causal keys, window after a query concat; keymask kept entries | H | +218/-115 (P) | NOT (the map content was wrong; found by executed autograd oracle) |
| 10 | a59c048c3f (#505) | 11-27 | `keeps_entries` default False hid fixed tables from the frontend walk (stop-gradient); 39 primitives inherited it; `built_gradient_order=1` default | G | ~+80 of +466/-105 | IMP (entry-keeping derived from an identity index relation, no default) |
| 11 | a9ada71853 (#436) | 11-24 | `expand` repeat not a whole multiple (GQA) unchecked; repeated position selection (duplicate table index) unstated | A | ~+32/-2 | CAUGHT (`check_repeat`: divisibility of extents; by construction) |
| 12 | 5fd5baffd3 (#429) | 11-24 | bias before BatchNorm behind a flatten of a conv's two position axes: regroup over channel-first layout read as moving positions, bias stepped instead of loss-invariant (findings 11-23) | D (C) | ~+60/-25 (P: reshape.py +~25, frontend +2, rest coverage) | IMP (merge of position axes carries every feature axis whole) |
| 13 | 20bcae4230 (#425) | 11-24 | Conv1d tokens transposed to channels-first not materialised (`storage_axes != roles`); feature slice kept storage order wrongly; Mamba broadcast product's two operands both named n.name+"_expand" | C (F) | ~+25/-15 of +189/-89 | IMP (layout is an axis attribute, op names unique per operand) |
| 14 | 3b82c3fa30 | 11-22 | after #364 any axis order moving a position axis refused a position-wide shift (GPT-2 key-bias slice live again) | C (B) | +13/-3 (P) | IMP |
| 15 | 54fb05e239 | 11-20 | `Graph.along` mapped scales of layout dims but not inside layout count tuples ('add', seq, seq): #267's extent check raised | J (A) | +7/-1 (P) | IMP (one symbolic extent type mapped uniformly) |
| 16 | 4b8004f118 | 11-26 | `drawn_axes`: `axes_of(src) or [None]` turned a 0-d source's empty axis list into "untraced" | D | +3/-1 (P) | IMP (total type, no None/[] ambiguity) |
| 17 | 51a9b3ecf7 (#267) | 11-18 | per-tensor position counts: a use's gradient not scaled by its positions over the loss's; BTF input layout read graph default seq=1 vs downstream seq; pool/concat counts (findings 11-15) | E (A) | ~+130/-30 (P: counts +88, frontend +22/-7, pool +20/-14) | IMP (per-tensor extent derived by index maps; this became counts.py) |
| 18 | plant fdf2d921f1 / #279 fuzzer | 11-17 | FeatureReduce's summed axes "read as the first axis holding each dim" (axis identified by dim name); fix in train 1120 (hash not found) | B | plant +21/-4 (fix lines unknown) | IMP (unique axis labels) |
| 19 | 3e680d9bb8 (task 81) | 11-08 | TP limit keyed dims by name: heads merged into d_model put W_o's output-side keys on heads; attention gradients 7-13% below finite width (findings 11-07, `spaces.split`) | F (B) | ~+313 (spaces.py +222, reshape.py +91 of +2072/-466) | IMP (label identity); it is a hand-built second labelled-axis system |
| 20 | (findings 11-06; `Layout.linked`) | 11-06 | `Layout.along` (dropping sources by summed dims' names) unsafe: a reshape merging growing `heads` into `d_model` made independent q,k scores read coherent (r^0 vs r^-1/2); TP had the same flaw | F (D) | n/a (commit not pinned; excluded from totals) | IMP |
| 21 | dbef94baf7 | 10-01 | contract backward summed over the wrong (implicit) key positions: engine said T^-1 for SGD lr of W_q/W_k, measured flat | J (E) | ~+40 of +160/-8 | IMP (summed axes from the op's index map) |
| 22 | 85c3aec368 | 10-01 | `flatten` ignored `end_dim`: wrong axes merged | D | +15/-13 (P) | IMP |
| 23 | 9ddd2fa3e2 (task 100, F-3..F-13) | 11-09 | expand copy axes decided from sizes (GQA with n_kv == n_rep, MQA): now from axis provenance "never their sizes" (Q #425 docstring) | F | ~+90 of +954/-643 | IMP (axes carry identity, not size) |
| 24 | 86a71c76fd | 10-22 | merged backward paths with different position extents silently averaged; empty fixed-mask query rows | A (E) | ~+110 of +125/-92 | CAUGHT (check added: "gradient paths have different position extents") |
| 25 | 859a7e5975 (#420 metamorphic) | 11-23 | a constant-extent concat read as a runtime position; a concat's layout crashed on an axis beyond its parts'; split-back concat piece read as the largest slice (findings 11-23) | E (C,H) | ~+80 of +255/-27 | IMP (constant vs runtime extent is the expression's form) |
| 26 | db84040d4e (#713) | 12-11 | routed member's exposure attr unrecorded -> `KeyError` in `base_counts`/`parameter_exposures` (expert share kept as stale op attr; main bug there is memo staleness, not axis) | F | ~+15 | IMP for the attr, NOT for the memo |
| 27 | eed5e3a4f9 (#230) | 11-13 | `Linear.lineage`: one weight applied along a prefix axis is a copy axis of its input (under-stated CLT) | L | +87/-28 (P) | NOT (dependence theory; axis metadata carries no sources) |
| 28 | e6fe6f759e (#239) | 11-14 | three copy-axis under-states: random bias broadcast along prefix axis (+1/2 vs +1.01), rms norm over fixed head of copies, contract of copies | L | +170/-72 (P) | NOT |
| 29 | a9ada71853 (#436, part 2) | 11-24 | lookup rank read the use's fans; a lookup reads one column (fan-in 0) of a gradient of rank min(R, rows read, fan-out) | K | ~+15 | NOT (fan semantics of a gather) |
| 30 | 0f9947053f (#712) | 12-11 | `REPEATED_SELECTION` (repeated position table) premise placed on the scatter row, not broadly | M | ~+24/-12 | NOT |

Not counted (axis-adjacent but no extractable fix): 39b7ecb5ee (10-14, runtime position lineage "or rejected": origin of `runtime_position`/`source_extent`), b4230ba4d1/6da32cd063/b7e97b77ba (Oct frontend reach: unfold, pads, masks: features that added new side fields), 2eb6307695 (conv raised instead of silently wrong), 6cfcd26546 (#516: `key_axis` role bool propagated through hooks), 402737de60 (#364). Many axis fixes are inside multi-hundred-line train squashes and are not separable; the table is a lower bound on count.

## 2. Tallies (primary class; 30 rows; row 20 has no line count)
| class | rows | IMP | CAUGHT | NOT | lines |
|---|---|---|---|---|---|
| A extent | 4 (#1,2,11,24) | 2 | 2 | 0 | 194 |
| B role / identity | 2 (7,18) | 2 | 0 | 0 | 31 |
| C layout | 2 (13,14) | 2 | 0 | 0 | 56 |
| D merge lineage | 3 (12,16,22) | 3 | 0 | 0 | 117 |
| E position lineage/count | 4 (4,8,17,25) | 2 | 1 | 1 | 310 |
| F head/group/expert | 4 (19,20,23,26) | 4 | 0 | 0 | 418 (+row 20 n/a) |
| G table/default | 1 (10) | 1 | 0 | 0 | 80 |
| H read set | 2 (3,9) | 0 | 0 | 2 | 546 |
| I grid arithmetic | 0 primary (inside #1) | | | | |
| J exponent on axis | 4 (5,6,15,21) | 3 | 1 | 0 | 98 |
| K fan_in/out | 1 (29) | 0 | 0 | 1 | 15 |
| L copy-axis dependence | 2 (27,28) | 0 | 0 | 2 | 357 |
| M premise placement | 1 (30) | 0 | 0 | 1 | 36 |
| total | 30 | 19 | 4 | 7 | 2258 (29 counted rows) |
By verdict, lines: IMP ~1081 (48%), CAUGHT ~208 (9%), NOT ~969 (43%). Excluding the two classes that are about dependence/read content (H, L: 903 lines, all NOT) the calculus covers ~1289 of ~1355 lines (95%). C: line figures are estimates, +/-30%; the shape (H and L dominate NOT) is robust because those rows are whole-commit numbers.

## 3. Last week (#690-#713, 12-09 .. 12-11) explicitly
Axis-related: #702 fce71ddb80 (A/I/C, row 1), #697 b18dbcb715 (row 2; same session, 7 hours before #702: the gap was first listed, then closed), #698 c8f2e71453 (H, row 3), #696 3ae0b5c915 (E3, row 4), #688 438ffa7c15 (J, row 5), #647 e7b5c3cd59 (J, row 6, 12-09), #713 db84040d4e (F partial, row 26), #712 0f9947053f (M, row 30), #602 13fdf4ff1c (index-map reads moved to Lean core, `index_maps.py` +399/-251: the reads decider is now verified but still keyed on hand-written maps).
Not axis: #690 abd64ee233 (token-id law), #694 44cca30c5f (decided concat premise exported), #684 b544cda399 (frozen rules copy-sum sites, executor), #685 relu write L^-1 (theory), #687, #674 878daeeac3 (attend rebuild gap in certificates), #695/#699/#700/#701/#703/#711 (verified-core moments, certificates, update structure), #704-#710 (test/disposition reds).
Pattern: within 3 days the same weak point (extent comparison for non-leading positions; read-set content) produced #697, #702, #698, #712 and a prior #506/#492 cluster two weeks earlier.

## 4. Five most instructive cases (axis-type terms)
1. #702 channels-first unfold. The output is (batch, width, taps, grid) but the engine only knows "position axis = axis 1 after batch, else a recorded entry"; the position sort was an index convention, not a property of the axis, so the comparison with execution was skipped and the grid extent was 1 against executed 3x3. In a labelled calculus the grid axis has sort `position`, extent `conv_out(h,k,s,p,d)` x2 and a layout slot, and the shape comparison covers every axis. Residual: the formula itself must be right (CAUGHT by the shape check).
2. TP index spaces (task 81, findings 11-06/07). Axes were identified by dim name; merging heads into d_model made two different index spaces share a label, so independent q,k scores read coherent (r^0 vs r^-1/2) and gradients were 7-13% low. The fix introduced unique spaces linked by positional `axis_links` (45 primitives): a second hand-built named-axis calculus. A single label-unique calculus would have made the wrong state unrepresentable.
3. Shift invariance through regroups (#364 -> 3b82c3fa30 -> #429). "A shift the same at every position" must survive any op that moves whole position axes, flattens positions, or permutes. Three rounds: over-refusal on any moved position axis, then permutations, then merges of a conv's (H,W): each re-derived from `physical_shape`/`order` attrs. With sorts carried per axis through reshape, the answer is "positions stay positions, features carried whole", derived once.
4. #318 `grows` reads width only. A scaling exponent was attached to one named axis (`size.get("width")`); sums over dims growing along fx/depth/heads/experts were read CLT (executed ~0 vs -1/2). `dilution_extent` still gates to width-only. A per-axis exponent vector on every extent makes "which axes grow" structural.
5. #506/#698 read sets (the limit of the idea). Pool with one slot, RoPE partner at half a dim, causal prefix, window after a query concat, a blocks mask's empty first block: the labels were right, the index RELATION (prefix, partner, window, visible set under masks) was wrong or too coarse. A labelled-axis calculus needs relations, not just sorts, and an executed oracle (autograd plant) found every one; the by-construction check cannot.
Honourable mention: GQA with n_kv == n_rep (task 100 F-*, #436, #517): axes decided by size coincidence; copy axes now from provenance.

## 5. Take-aways for the swarm (C)
- Roughly half the axis fixes (by lines, and 19 of 30 rows) concern exactly the state the proposed calculus would make unrepresentable: identity-by-name, size-coincidence, width-only exponents, layout/position-as-convention, None-vs-[] axes, uncompared extents.
- The other ~45% by lines is dependence/read content (copy-axis correlation, key-restriction emptiness, RoPE/pool relations, mean coherence). A named-axis calculus does not touch these; it only fixes where they are attached.
- The calculus is already half-built piecemeal: `counts.py` (extent forward pass, #492), `index_map` (44 primitives), `tp/spaces.py`, `Axis.runtime_position/source_extent/merged/keys/inserted` side fields. Each was added after a bug of the classes above.
