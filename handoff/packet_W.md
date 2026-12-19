# W · Norm bounds — first pass on 2e0665dd31

No consumer switched. This is a conservative **max-only** certificate, not a precision-preserving replacement.
Do not delete the live rules on the strength of the max certificate alone. In particular it cannot prove the
RMS growth, floor and spread results used in the existing growth tests.

## Typed boundary

The query takes the valued DAG plus the measured weight geometry, input restrictions, actual extent
witnesses (0 for missing), and per-node observations. It returns one line per instruction in execution order,
or unknown. Node references are absolute and strictly earlier; source indices are input ports then the weight.
Terms and program arrays are shared, not expanded; reverse accumulation includes repeated operands. Complexity
is one forward and one reverse pass, plus label operations, observation/codec cost and emitted Bound edges.
The standalone parser uses the existing valued parser, including its limitations (notably duplicate input
leaves). The first-pass test links the same compiled Lean parser via a temporary shim, not a Python oracle.

|Consumed field|Guarantee (TensorEngine.Core.NormBounds)|Premises at the call|Use / unknown|
|---|---|---|---|
|size, both points|read_sound; eval_sound on TermEval's domain|Valid coordinates, positive extents (extend unused coordinates by singleton); Sizes identifies every nonzero count witness with execution. Same fixed leaves and factor; both points in the source balls.|op_bound → certify; no_rule|
|reads, inputs, weight|certificate_sound, Line.eval and Reverse|Max over all input entries and differences; port count from the op; weight as used (not stored before transforms); Render and Reverse are the two local arithmetic equations implemented by the renderer.|certify's per-source sum; no_rule, never zero|
|weight conversion|Block.entry|On the full measured view a coordinate belongs to an output column of energy ≤ k r², k ≤ stored count. Apply spectral RMS→RMS or column l1→RMS to a basis vector; for rows or sign use a singleton. Same for ΔW. Slice or measured crop not admitted.|weight_norm, no_rule|
|layout independence|read_sound pointwise for **every** valid coordinate|Max over slots of max over features is max over entries under any regrouping. RunsAt.Gather requires a fixed partial gather from the listed edges at both points (or zero padding); eval_sound proves it for TermEval pulls.|Only the returned max bound. No layout transport, never use as permission to infer a predecessor layout.|
|also, keys, growth|none claimed|No key count inferred from seq_len; no reciprocal key powers. Count and geometry factors carry unknown growth.|Empty, None, underived. No spread or floor symbols.|

RunsAt is the two-point semantics on the original node array, not a projected tree. In addition to TermEval
it admits a fixed multi-input gather (Cat), a Fold step as executed by run.py, and a top-k indicator with k
distinct members. Only all-member selection passes. A normalized quotient needs a strictly positive numerator,
a sum containing the very same numerator, optionally plus a fixed nonnegative scalar. Ratio bounds account for
the stopped max as a *value* and for both denominator and numerator changes on every round. They are deliberately
loose. No differentiation at ties, approximation by a converged matrix, or probability-law premise.

## Integration checklist

1. Land L's actual/hypothetical layout contract and a physical extent witness for every counted axis. Distinguish
   default from failed layout propagation. Before deleting methods remove the method-identity test in
   Primitive.lipschitz_layouts: split layout_of's propagation permission from op_bound's placement guard.
   Never fall through to trailing on failed inference. Use a dedicated layout refusal at feature_entries /
   feature_axes, including direct op_bound. A successful W result certifies **no layout image**.
2. Import Core.NormBounds from Core/Queries; dispatch norm.bounds to NormBounds.answer.run' tokens.tail;
   register read_sound, eval_sound and certificate_sound in proved, import the proof in Proofs/Core/Axioms and
   move the axiom prints there. Remove te_norm_bounds and the local link fixture. Register core.verified
   with unavailable fallback, distinguish '?' from unavailable and malformed replies, and supply core.ask
   instead of the injected parser. Update release closure, import checks and fallback registry.
3. Before a full switch, extend the proof and reader for unresolved variants below. Keep the existing
   defn/lipschitz.py entrywise and radial contracts separate until proved, including numerator_rms for
   measured_floors. Do not mix uncertified RMS gains into a W reply. Preserve spread_ratio and
   measured_spreads for any future spread claim including the difference. Refuse unavailable core before
   any layout lookup or memo reuse, in both op_bound and Primitive.lipschitz; pass the unbounded reason
   through certify's runner and collapsed stack. Test that no unsupported result is converted to a smaller
   constant or default layout.
4. Switch Primitive.lipschitz and lipschitz.op_bound together. Delete these exact override/allowlist pairs
   (file stem = kind except MatrixUse in linear.py supplies both linear and grouped):
   - lipschitz: attend, concat, contract, delta_rule, depth_push, depth_read, depth_stack, expand, feature_reduce,
     feature_softmax, grouped, hyper_residual, keymask, linear, mix, pool, position_reduce, reshape, rope,
     route, scan, score_bias, shortconv, sink_softmax, sinkhorn, softmax, spatial_pool, spatial_transform, unfold.
   - lipschitz_layouts: concat, grouped, linear, position_reduce, reshape, spatial_pool, spatial_transform, unfold.
   Drop dead helpers/imports and retire the base layout hook after its two callers above are split.
   Migrate plant keys and allowlists; retain harness, claims, growth, differential and fallback checks. Re-run
   against live MROs and verify all 37 entries, then run V0 on the integration head.

## Differential verdicts and switch blockers

The test uses the Lipschitz harness corpus and Defn corpus on equal local max balls, unit weight and common
factors. For a finite shipped result it converts the new max result **to the old output norm** and each old
input norm to max, then compares sizes and every input and weight constant. This is a finite-shape regression
comparison, not a proof of dominance over arbitrary symbolic calls. For unknown the entire OpBound is top.

* **Equal or looser at the comparison boundary:** reshape/expand/unfold and pure spatial gathers, depth_stack,
  depth_push and plain concat (join uses a sum); feature_reduce and position means; full linear/grouped,
  shortconv, contract, mix, hyper_residual, all-member unnormalised route, non-overlapping pool. No RMS
  isometry, l1 lookup, spread or alternate-size credit. A dot uses the product of the summed extents;
  each weight entry costs the full storage count times the measured norm, not the sharp operator gain.
  Unmasked softmax / feature_softmax return max size 1 and gain 4 (two-sided log comparison with a moving
  shift), not a key-sum bound or 1/sqrt(features). Sinkhorn returns 1 and 2·4^rounds, not an RMS size.
* **Newly finite:** packed spatial unfold and grouped convolution (master no_rule), and linear on the
  dim_lead graph (master feature_entries ValueError). No feature partition is used. Concrete probes exercise
  the actual kernels; the max argument gives no new RMS layout, key count or permission for another rule.
* **Same refusal, different reason:** scan; position sum without count; top-k selection that omits members;
  all-member route divided by an unfloored score sum.
* **Lost finite cases — do not switch these yet:** attention Ein without an actual key extent; masked and
  grouped rows, sink_softmax, fixed keymask, masked concat and overlap pooling; dynamic rotary tables,
  score_bias and position tables; fills, unsupported affine windows, padded convolutions and spatial pools;
  depth_read and delta_rule. Need counted position evidence (not a guessed sequence length), a masked-real
  domain, table and floor rules, and state induction for Rec. No finite radial claim, exp overflow analysis,
  non-max growth, measured slice or hypothetical predecessor inference is provided by this packet.
  The step theorem for Fold is not a recurrence theorem. No native library: all cases no_rule naming
  core.UNAVAILABLE, layouts false. Present core unknown: no_rule with a distinct unsupported reason.
