# X · Index and locality — first pass (base 2e0665dd31)

**Not a drop-in switch.** This is a conservative structural image and a few exact subqueries.
The legacy Map is only a projection. In particular do not consume its missing mask, row form,
pair or locality evidence as negative facts. No shared files changed. No deletion credit yet.

## Boundary

Import TensorEngine.Core.ReadImage in Queries; dispatch `read.image` to ReadImage.run on the
remaining tokens, and check exhaustion. Import TensorEngine.Proofs.Core.ReadImage in Axioms;
move its #prints there and register **all** the printed names in proved. Remove the standalone
query entry and test library fixture. Keep core.available outside memoization; register the
fallback in core.verified and update the test_core inventory together on integration.

Use a topologically sorted, well-formed term with the root last, distinct input vertices by
port, closed recurrence bodies, and labels bound to the executed digits (expanded packs in
storage order). The current valued wire supplies these observations, not a proof of
kernel correspondence. Use L's checked layout/extent contract at each actual build. Never
infer a digit equality from an equality of sizes. Unsupported auxiliary operands (Red.first,
Param.differential), one-hot, reversed recurrences or unplaced storage give no credit. Refresh
the wire before using such terms. In particular don't infer a missing zero from HA.

|Reply → consumer|Theorem and scope|Otherwise|
|---|---|---|
|Port.fixed, earlier, Map.detached → reads|image_sound for every Term.Unroll path, every demand point, arbitrary build, separately for value and paths outside Stop/Sel/shape. No numerical noncancellation.|Unrestricted digits; may carry gradient.|
|Map.identity, local_along → reads, route, measurable|diagonal_sound, local_sound: ordered non-feature frame, and for locality all occurrences of the requested dim, equal pointwise; spread ≤ 1.|Top, None (neither False nor SCALE).|
|groups → positional axis consumers|links_sound: checked physical placement on both ends of a unary path; each common digit copied on every read. Other input digits require a direct reduction and attribute. Attribute slots are the term's declared label bindings.|UnlinkedAxes; do not treat as [].|
|keeps_entries → frontend, TP|view_sound, view_send: direct whole permutation, identical coordinate domain, value in source order, exactly one cotangent at each source point. With diagonal_sound, uniform single-row transport retaining the sole origin; no row claim for a moving frame.|None.|
|pull → concrete move probes|direct_sound: exact value and complete scatter of an admitted single direct Move at supplied actual extents. Require valid output points and TermEval's admitted Action.index semantics.|None; distinguish (port,None), actual padding.|
|visible → finite mask probes|mask_sound, visible_sound: direct where(Pred, input, −∞), actual predicate integer semantics at the supplied extents and row, assuming finite input. Exact list, not a global singleton or nonempty claim.|None, not the empty row.|
|product → gate probes|gate_sound: same-coordinate multipliers for each distinct port, before combining aliases. Needs a nonzero peer and seed to witness activity; no such evidence inferred.|No unconditional must.|
|indexed → solve._unplaced_tables|Top by construction: withhold the exemption for every parameter, even without the core. Never use as proof of indexing.|Same.|

The sweep pushes each edge once using array updates and intersections of digit lists (rank
charged separately). It never executes Term.arcs, which can revisit ancestors. Shared codec
cost is separate: before wide-arity deployment replace termDims' port-list indexing and
duplicate checks by array lookups. Keep the graph token on the program and the decoded reply.
A protocol error is not an unsupported program.

## Comparison and blockers

On defn_corpus (287 ops, all 24 kinds) these are the differences from the overrides:

* Fixed frame retained or widened to top; e.g. losing a prefix, block, window, partition,
  position gather, table, rotated feature or contraction never shortens a may set.
  Non-view maps forget passes/whole, crops/regroups, lag, covers, moves, row use and certainty;
  no conditional premise is discharged. Missing origins, uniformity, key alignment, support,
  centres and row counts are unknown. Both singleton softmax cases widen detached to live.
  Discrete selectors still detach. Only an exact diagonal view can return a must.
* Correction: moves/patch_tokens and conformance_unfold/tokens use the same direct
  (batch, channel, tap, position) → (batch, position, channel, tap) order. Master
  computes rows=None before restoring the identity position relation. The reader
  returns rows=1; the test runs the real unfolded patches through the actual permute
  and checks that a selected output position reaches exactly that input position.
* All four feature reductions and all four unfolds keep their placed links. Common
  attribute/input/output slots form one equivalence class rather than separate pairs.
  Of 67 reshapes, 16 have equivalent placed groups, 51 refuse. Three keep entries;
  55 true and nine false become None. Locality without a certificate shrinks to None. Grouped softmax over a leading axis
  can send a gradient to another position (probe); do not inherit unconditional locality.
* Missing precision **blocks migration** of the legacy row engine. Need checked conditional
  active products, nonempty/singleton/two-key support over the whole growth domain, score
  selection/indexing, row use, pair/centre and retained-origin rules, joint coverage, exact
  crop/regroup/tap/prefix relations, bounded windows and softmax SCALE factorisation. The
  concrete per-point queries do not establish symbolic counts. No consumer should infer
  independence, a visible row, an exact zero, or a dense routed count from an unknown.

## Integration checklist (after L, HA and those proofs)

1. Bind read_image.read(op) in defn/reads.py and primitives/base.py. Keep unrelated
   key_consumed, member, sibling tiling and reduction queries separate. Base index_map
   needs the richer typed unknowns first. Preserve the special obligations for indexed
   uses and possibly masked paths in solve._unplaced_tables and _conditional_read_edges;
   refuse missing placement rather than skipping a branch. Propagate core.UNAVAILABLE once.
2. In index_maps.py split value and cotangent demand in position_map, spans, _flows,
   row forms, _siblings, _pull and _backward. Unknown support must stop discharges, not
   bypass masking. Gate pair/alignment/whole-key uses in base, keymask, softmax, separable,
   measurable and solve; retain the conditional-read statements or refuse. Keep the
   soundness oracle independent of the new recogniser.
3. Switch axis_links only with complete placement. Forward UnlinkedAxes through copies,
   contractions, stochastic, measurable, graph, roles, provenance, rulelang, solve, TP spaces
   and reshape consumers. Do not remove add (HA) or reshape layout hooks. Switch route
   member_private/carried_selections and measurable._carries to positive local certificates
   only. Unknown route support must refuse, naming unavailability when appropriate.
4. frontend._Builder.added_table must retain its None refusal. Require an ordered entry
   certificate for TP tape check_regroups/regroup, defn/queries, parts and reshape; do not
   silently skip a mandatory base-size check on unknown.
5. Delete exactly these overrides and matching primitive_hooks.json entries together:
   * index_map: concat, contract, depth_push, depth_read, depth_stack, feature_reduce,
     feature_softmax, grouped, hyper_residual, keymask, mix, mul, pool, position_reduce,
     reshape, rope, scan, score_bias, shortconv, sink_softmax, softmax, spatial_pool,
     spatial_transform, unfold.
   * axis_links: feature_reduce, reshape, unfold.
   * local_along: concat, feature_softmax, grouped, keymask, reshape, spatial_pool.
   * keeps_entries: reshape.
   Recount dispatch and inherited overrides against the live merge base. Migrate shared
   plant keys and exemptions; replace the pre-switch comparison by kernel probes. Run V0
   and the X verification stems on the integrated tree.

## Reproduce the unswitched boundary

With the matching master native core and its Linux runtime cache installed, run
`LEAN_NUM_THREADS=2 python tools/lean_cache.py build TensorEngine.Proofs.Core.ReadImage`
then `python -m pytest -q tests/test_hooks_X.py`. The module fixture links only that
query's generated C closure in a temporary directory. No edits to the master dispatch;
the fixture routes only read.image. Test plants with `python -m pytest -q tests/test_plants.py
-k defn.read_image`.
