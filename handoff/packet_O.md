# O — first pass, 2e0665dd31

## Boundary and switch order

1. Reconcile IP (including recpar), D/DE, X/V and F first. Do not mix the old
   joint-flip shortcut for a once-read bias with finite source flips. Require
   the actual input actions on each port (including aliases), effective init zeros,
   coupled draws and finite defined arithmetic. The scalar projection must preserve
   label identity, stored Param sides and actual growth; unknown extents are **not**
   fixed counts. Require coverage before converting raw sites to graph sums.
2. Register `init.actions` → `InitActions.run` in Core/Queries; add the guarantees
   below to proved, import the proof in Proofs/Core/Axioms and move the axiom
   prints there. Drop standalone export and test linker. Use core.ask, the verified
   fallback registry and test_core's expected key set; never cache across availability.
   Absent core: refuse with UNAVAILABLE before modifying the sweep. Unsupported
   matrix use: refuse. Malformed reply: CoreError. Keep the error plants.
3. In primitives/base implement init_parity once. In provenance._sweep call
   read for **both** sweeps before the layer join, with xs in port order and
   possible including all earlier opposite-feed sources (maintain the union
   incrementally per weight and orientation). Apply Actions.record once before
   lineage, retain Actions.sums in order per use and return Actions.parity.
   Keep the incoming history union and layer join. No new primitive dispatch.
   In defn/stochastic._project use the verified feed port and orientation for
   input parity, dims, history and opposite fed lookup, not inputs[0]. A patched
   feed is ancestry only; require X/V before transporting it as an identity.
4. Keep sum sites distinct by instruction, not dimension names. Bind through
   the checked accumulation/read sites to actual input slots, self-contraction,
   counted position dimensions, recurrence read vs erasure and of_output. Do not
   map all internal sums to output Contractions: e.g. depth_read has a key
   statistic, logits, denominator and mixture. Keep the intermediate read
   even when its query is zero. In _sum_decisions, coherent_at_init, zero_mean
   and premised_sums keep unknowns upper only (UNDECIDED_SUMS); do not mark
   a dimension decided by mere record presence. Preserve any necessary existing
   premises/rejections and keep graph-input lineage separate from flip actions.
   Sum.clt_if[j] is the obligation for growing[j], **not** a true bit: only
   use it with a proved or explicitly accepted and stated joint symmetry.
   Count multiplicities from the labels. Do not infer fixed size from an
   absent growth tag for a label with no count or dimension.
   Do not switch a CLT, own-key reset, or attainment consumer until its evidence
   is supplied. Without the core use the explicit refusal, not {}.
5. Remove init_parity overrides and *only* these 26 init_parity allowlist values:
   concat, contract, delta_rule, depth_push, depth_read, depth_stack, expand,
   feature_reduce, feature_softmax, grouped, hyper_residual, keymask, linear,
   mix, pool, position_reduce, rope, scan, score_bias, shortconv, sink_softmax,
   sinkhorn, softmax, spatial_pool, spatial_transform, unfold. MatrixUse owns
   linear + grouped (also delete _contraction); AddedParameter owns score_bias
   **and IP's bias**, so delete that method together. Remove dead imports and
   orphaned helpers only after checking other callers. Replace differential
   override probes after the switch with end-to-end conformance, retain plants.
   Run V0, the six O stems, no-core controls and derivation comparisons on the
   combined head; no execution golden update.

## Credit limits (TensorEngine.Core.InitActions)

|Reply|Guarantee and required evidence|Consumer / unknown|
|---|---|---|
|finite, simultaneous|action_sound (prefix_sound): valid paired port valuations, fixed layouts and the node kernels in Runs. Each step from zero or an actual prior next. Real defined domain, no NaN/overflow claim.|Signs only, not a symmetry of the probability law. Opaque/moving → mixed.|
|parity|expose_sound under the same conditions; own keys all mixed. A growing weight flip and opposite reuse are weakened.|Layer join only; no CLT from a finite sign.|
|Gaussian leaf|ownLeaf_sound: product law of other families and fresh symmetric innovations, fixed joint Gram factor, law-preserving action on other families.|Conditional IP port only; no reset applied. Never use on a finite product or on Z-dot.|
|sums|sites_exact + sites_ordered, ein_axes + red_axes for supplied growth and labels. sum_sound needs the stated Apart premise on that exact instruction and axis.|Per-site upper by default. Even a conditional zero cross moment is not independence or attainment.|
|feed, opposite, zdot|update_sound (origins, candidate_sound): one matrix site, actual storage sides, incoming history bits and both-side growth. Zero matrix excluded at binding.|Append actual source port, extend history, flag Z-dot obligation only. No magnitude or cancellation.|

## Differences from master

Finite signs keep a growing matrix's exact sign (the sweep masks it), and
zero products have a separate ZERO result, not an arbitrary parity. In particular
zero shortconv taps give zero rather than merely inheriting x's parity. Unfold is
odd: zero-padded gathers commute with negation. Tests exercise both kernels.
Unavailable scalar kernels (spatial_pool, padded pool) and shifts without
a joint symmetry (score_bias) can widen to mixed. The explicit parameter
key can appear mixed for depth_read, pool, score_bias and sink_softmax.
Compare depth_stack *before* the outer stream join, not to the settled stream. The separate sweep view deliberately widens own keys, zeros,
growth/reuse and adds possible parameter sources. Raw sums include intermediate
and fixed sites ignored by old overrides. There is no automatic CLT, Gaussian
reset or probability credit in this first pass. Do not count the deletions yet.

Pinned zero-map control: _across_graph("zero") has {W_x, x} at h on this
base (not the older review snapshot), {W_v, x_v, W_z} at v and no Correlated
record. The read at o is intermediate. Keep that separation, not a categorical
rule dropping every data input from lineage.
