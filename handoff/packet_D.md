# D — dependence obligations, first pass

Pinned master: 2e0665dd317d30882a35175efbc705db4b86b82e. No live dispatch or consumer change.
Switch after the refreshed DE port (not the old h2 tree), X/V layout and source evidence,
and a transfer/claim → instruction binding. D is an upper envelope at the **use**,
not a replacement proof of the distributional law of a tensor. Never copy the whole envelope
into a legacy Dependence: some consumers use fields positively.

## Core contract

Use `defn.meet_obligations.read(op, ask)`. The wire uses Term indices, with extra references for
first masks and differentials. Movement, shapes and local resources are opaque. Keys are local:
resolve port i to op.inputs[i] and its actual provenance, Param to the same storage/init key,
Draw to its draw occurrence and Buf/Const/Fac to their supplied values. Different keys need NOT
be independent. Preserve references even when child IDs repeat. DE should share this pass rather
than running the old recursive Meets.root/summands or inflow fixed-point scan per instruction.
A slot sees all keys; there is no first-step or disjointness credit.

All theorems below are in TensorEngine.Core.Term.MeetCoverage. Hypotheses include the actual
well-formed Defn wire and label/extent correspondence; the codec itself is a differential boundary.

|Read|Guarantee on success|Consumer / unknown|
|---|---|---|
|pairs|pairs_sound: every distinct port pair incl. aliases|provenance checks; diagonal and same-key repetitions also at the site; unknown all|
|sites[i], children, ports/resources|coverage_sound for any two reads at i; evaluation_sound: changing unreported inputs cannot change that value for ordered local functions of children and own resources (fixed layout, run, supplied callbacks/draw keys)|claim binding, not independence; require() refuses unknown|
|over, feature/position, layers, along/uncorrelated, means/across|coverage_sound + obligations_sound charge each read on each reduced label and loop; reductions_sound identifies each sum and Ein product box on Fragment executions|provenance may-sets, not proof of any cross moment; unknown all ports/axes|
|memory|memory_sound: Rec, effective declaration iff root with Defn.coherence, otherwise Rec.memory|delta_rule.sum_rule and G read this, never guess from normalisation. Not proof of decay. Refuse missing horizon|
|require_row(i), row_count(i)|mixture_sound: actual shifted exponential numerator, denominator and weighted product summed on the same axis (either factor order); mass_sound gives unit mass for a nonempty finite row. fragment_eval supplies Fragment on Term.evaluable. Else require the local sum, max, stop, Ein and arithmetic equations at the executed extents, finite logits and nonempty row. Count is that label's **declared growth**, not its finite length.|Only charge that occurrence. No row or missing count → refuse required read. A masked -∞ or unproved execution gets no real-valued identity credit; retain obligations and establish the separate visibility/masked contract before use.|
|sum, given_input, across_moment, weights|No such positive permissions returned.|Always keep full obligations. No weakening to zero covariance, norm-only exemption, consumed Gram or zero-init uniformity. Require an independent proof at this use or state the premise / record correlation.|

## Switch (one integration owner)

1. Import MeetCoverageApi into Core/Queries; dispatch `reads.coverage` to MeetCoverage.query,
   register all nine names above in `proved`, import Proofs.Core.MeetCoverage in Proofs/Core/Axioms
   and move its prints there. Remove standalone te_meet_call and the tests' temporary linker.
   Wire the native ask through core.py and @core.verified, update test_core's fallback registry.
   Gate *before* memoisation as here. Unknown (?) and unavailable have full may sets and distinct
   refusals. Name core.UNAVAILABLE once if continuing; never swallow protocol errors.
2. Keep DE's 22 separate. In primitives/base.py route dependence through the combined reader,
   not via count_dims/coherence_count_dims. Bind count_dims directly to labelled sites and the
   declared effective horizon; no mutual recursion. In primitives/delta_rule.py:334 use root memory
   even when no row exists. Do not equate any Rec with a normalised average.
3. In provenance._correlated_operands bind each consuming claim to its instruction(s), preserving
   ordered factors, all selectors and repeated keys. Use existing lineage/reads/writes at the actual
   init, including shared stream writes; only look up stream_of on established stream ports.
   May-pairs can add records, never discharge. Do not collapse multiple means into the product
   of their union, skip a pair globally because another contraction is coherent, or infer independence
   from disjoint port IDs. State any unmet mixed moment (including diagonal, conditional, along,
   layer or across reads) or report correlation. Keep genuine raw position sums' counts **separate**
   from averages, including mean/coherent checks. In averages/score_readers/coherent_averages and
   rules.average_coherence select only the claim's own declared average/horizon. Unknown growth:
   coherent upper only, refuse if the branch needs an exact count.
4. In rules.operands keep DE's reads_logits port contract. D returns the logits **node** plus all
   its sources, not permission to append the first input as logits. A required tensor/zero regime
   needs checked binding; otherwise refuse. In measurable.summed_terms use separately proved
   exact reduction axes or return None (not True/False from may-along).
5. In torch_model.GraphModel._dependent keep all undischarged records; no sum, law_mean or
   across_moment filtering from D. In unpredicted/predicted_rms keep the refusal through
   scalar-map/own-row handling unless a proved replacement covers that very mixed moment.
   Retire the pre-switch assertions/mocks only after checking these paths with the actual switch.
6. Delete the `dependence` method in each corresponding primitives/<kind>.py and remove precisely
   the 22 names below from tests/primitive_hooks.json:dependence. Remove unused imports, recheck
   MRO/dispatch, migrate shared plant keys, rebuild and run V0 on the combined head.

## Differential manifest (202 op occurrences on the pinned corpus)

All additions below are **may** requirements. F means both along and uncorrelated on all
logical feature axes of the affected ports (possibly already partly present); P means means,
plus across pairs where applicable. A layer candidate is not a claim that the input is a stream.

- expand, rope, unfold: equal projected obligations. concat: add possible pairs.
- contract: F, no given_input. mix: F on both sides. feature_reduce: F (incl. uncorrelated).
- depth_push: layers, no sum exemption. depth_stack: layers. hyper_residual: all pairs, F,
  layers, no sum exemption.
- depth_read: F, P and row site, plus the pair with a partial. **Confirmed correction:**
  stack(x), partial=x, zero query gives (x+x)/2=x. Master records nothing and predicts
  1/√2 for unit RMS. The paired reading records x and rejects that prediction.
- feature_softmax: F or P by variant. keymask: P for selected rows, otherwise equal.
- pool: same growth and logit input, with the actual biased/windowed node retained. P also
  charges the logit mean. No given_input on fixed counts or across_moment on any count.
- position_reduce, sink_softmax, softmax: P. scan and spatial_pool: F or P by axis.
  shortconv and sinkhorn: F. spatial_transform: equal or P.
- Without core, every kind widens to every pair/port/axis, with mandatory site/count refusal.

## Reproducing before dispatch

On the Linux sandbox with the master native core and its cached runtime, build the test
objects and proof with LEAN_NUM_THREADS=2:

```sh
python tools/lean_cache.py build TensorEngine.Proofs.Core.MeetCoverage \
  TensorEngine.Core.{Reads,TermIndex,Term,TermEval,ReadsDemand,Protocol,Member,ReadsApi,TermEvalApi,MeetCoverage,MeetCoverageApi}:o.export \
  TensorEngine.{Ops,Ops.Elementwise}:o.export
python -m pytest -q tests/test_hooks_D.py tests/test_plants.py -k 'test_hooks_D or meet_obligations'
```
