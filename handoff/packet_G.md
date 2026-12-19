# G · first pass, pinned 2e0665dd317d30882a35175efbc705db4b86b82e

Not a switch. **Keep the overrides until the prerequisites below are proved.** Packet D's
current may-coverage is not a per-use active count, much less a coherence or trained-exposure law.
The typed Gram and Members ports in defn/gain_sites.py are evidence interfaces, not estimators.
Never fill them with graph uses, the full box, a fitted statistic or old override results.

## What can be consumed

All names below are in TensorEngine.Core.GainSites. Assume a well-formed, placed reads.valued
encoding of the executed Defn, at its actual extents, with TermEval's real-domain and kernel
correspondence conditions. The text codec is a differential boundary. No result grants a
derivative at a singularity. For VJP use TermEval's admitted differentiability/tie domain.

|Field → theorem|Required facts → consumer / failure|
|---|---|
|sites.node, edge, target, kernel, over → node_sound, trace_at, instruction_sound, v_fix, reverse_sound, length_sound|In instruction order, one row per node; one send per operand occurrence in **send** order, including repeated targets, intermediate sums, broadcasts, ties and scatter preimages. For a scatter use the indicator in send, not a dense read. All box members including zeros; empty axis list = one term. Precision needs actual formed adjoints, not all potential sends. Missing program → UndeclaredSums.|
|Loop.state/step/output/carry/write/body → loop_sound, writes_sound, trace_at, instruction_sound, reverse_sound|Root Fold or Rec, supplied slots at each step. Carry and write are ordered addends, NOT evidence that one depends only on state. Require the actual finite unroll and additive suffix transports of the carry. The body equations use the supplied node values; never evaluate the header or slot placeholder. depth, memory and effective are separate Defn observations, not a derived decay law. No transport, history adjoint or effective horizon evidence → no loop Accumulation.|
|Gram.active, repeats → members_sound, precision_sound, power_sound|At **each** free coordinate on this occurrence, give the active addresses and counts K and R, positive common second moment and a partition into equal classes of R peers including self. Cross moments equal that moment within class and zero outside. Conditional finite law. Then squared RMS gain KR, any partial sum no larger in RMS. Require actual nonzero count leading constants on every ray, scale powers k,r; gain power (k+r)/2. sum_rule attaches the witness premises and trained reading even if only a second leaf changed. Missing evidence refuses the entire reading, not just that edge.|
|selected_count → exposure_sound, selected_average|D provides the complete **trained** member partition of every row of this weight/lookup use (even under init gradient settings), including empty rows. Same Gram contract; uniform positive k and singleton classes give selected average second moment ms/k. This is a finite count test, not permission to shift an exposure exponent. Unknown/repetition/nonuniform → refuse conversion.|
|own.power, coefficient → leading_sound, exact_sound|One source simultaneously on all ports, at addressed coordinates and the common executed scalar factor (Run). Use signed powers on one scaling ray at a time; the normalized difference tends to coefficient × source amplitude. Solve gets an upper order; attainment needs nonzero limit. A cancelled coefficient is not absence. All powers zero and fixed evaluations give the exact signed response for own_rows/torch_model. No response → no value/zero; require_own refuses a required read.|
|conditional average → mean_sound|Finite conditioning cell with Run per outcome, fixed factors within each comparison. Average the signed responses with the conditional weights. No independence, concentration or invariant-through-depth inference. Without such evidence roles must retain unknown.|
|copy_response.held, over → mix_sound|The varying input changes by one common amount across all members; the held input and factor truly unchanged. Response = that amount × factor × signed sum of held weights. Different indices do not prove a port held (aliases!). Does not license RMS × size as an attained coefficient.|

The analysis passes are topological arrays at fixed rank/arity (Ein capped at four); no path
enumeration. Charge rational bit sizes, serialized members and coordinates separately. Use the
common codec owner's linear token budget for size and predicate parsing before switching:
ReadsApi.size and Val.parse currently take remaining-list lengths.

## Switch order

1. After HA and D, obtain actual support/placement and adjoint formation, including mask and
   first-winner eligibility, custom differentials, packed coordinates, padding, table buckets,
   one-hot selection, route support, repeated members and per-use trained changes. Bind every
   Gram/Member proof to the graph, parameter, port, occurrence, free slice, gradient mode and
   assumption token. Require claim-backed scaling evidence or state the **full** local Gram
   hypothesis with its support; do not make a new independence assumption to preserve coverage.
2. Import Core.GainSitesApi in Core/Queries; dispatch gain.sites to GainSites.query; register
   the above guarantees in proved. Move the proof's prints to Proofs/Core/Axioms with its import.
   Remove the standalone export and Linux test linker. Bind in core.py via @verified, update
   test_core's fallback keys; gate outside memoization. Name core.UNAVAILABLE once or in refusal.
   Unsupported (?) is not a protocol error. No core: no accumulation, conversion, own value,
   exponent or mean. Never translate missing sites into () or unknown path into zero.
3. In primitives/base.py and defn/accumulate.py replace the declared-sum dispatch, preserving
   intentional Sums.NONE / undeclared policies. Bind local sites once; splice in loop-body and
   history adjoints, combine reverse contributions at each node, prune only proved dead sends
   (e.g. stopped max, fixed factor), and stop appending duplicate pointwise peer gradients.
   Keep the inner query sum before the later batch and position uses. Precision/accumulation.py
   must key base lengths by occurrence and direction; a weight's use count is not that of its
   inner contractions. In sde.exposure_unit_errors replace name matching by trained parameter
   and row evidence, requiring growth and selection probability on every exposure axis as well
   as selected_count; do not pass precision's generic names into the old SDE loop.
4. In defn/structure.py and primitives/base.py replace the recursive own paths **after** the
   remaining transports have proofs. solve._own_scales/_own_fixed_point/_own_walk propagate
   per-source signed leads, handling tied, earlier-block and per-block copies and all scaling
   rays. own_rows._missing and torch_model's coefficient pass require exact numeric responses
   at executed multiplicities; keep the unknown-parameter/source guards. In roles._op_mean
   require separate mean evidence, not an inexact-reason string. Retain refusals on mixed
   sources, changing buffers, shared draws or absent evidence.
5. Delete sum_rule in primitives/{delta_rule,depth_read,hyper_residual,linear,norm,pool,residual,
   route,score_bias,shortconv,sink_softmax}.py together with the corresponding 11 allowlist
   names **plus grouped** (inherits linear). Delete own_gains and the corresponding entries
   for depth_stack, feature_softmax, hyper_residual, keymask, mix, position_reduce, rope, scan,
   shortconv, spatial_transform. Leave concat, depth_push, expand, unfold to HA. Remove dead
   imports and migrate existing plant keys; rerun V0, release and fallback checks at switch.

## Differential (tests.defn_corpus; master native library, same graphs)

- Box coverage: 525/578 uses admitted (linear 376, grouped 17, norm 123, depth_read 8,
  sink_softmax 1). Includes the full mathematical contraction even when one-hot data can
  eliminate it; a sparse active count cannot be read from its length. Also includes potential
  adjoints to fixed operands and behind Stop. These are **obligations**, not permission
  to add fake error terms. Each precision read without the unlanded occurrence witnesses
  refuses, more conservative than master's declared sums. The depth_read override already
  names the query-gradient inner sum; it is the generic weight-gradient shortcut that loses
  it. The projection preserves it ahead of the two broadcast transposes in both modes.
- Not full programs: residual 8, hyper_residual 1 and delta_rule 5 need loop unrolling,
  memory/transport and reverse evidence (additive steps have a separate body reader; no
  normalized-stream claim). pool 12, depth_read 12, norm 5, route 6, score_bias 2,
  shortconv 1 and sink_softmax 1 still need extended semantics/codec for joins, grouped
  reductions, selection and non-real masks, multi-index Pred tables, symbolic windows or
  other unsupported instructions. Refuse rather than reuse nominal window or graph counts.
  The bucket and tap probes distinguish actual VJP counts under local exposure fixtures,
  not a claim that the current valued wire encodes a two-dimensional gather.
- Own: identity rotary (1) is exact instead of inexact: the term is Input and the executed
  kernel at zero position scale returns the input unchanged. Other rotary (8), keymask (14),
  position_reduce (10), scan (6), spatial_transform (6), depth_stack (4), grouped
  feature_softmax (2), hyper_residual (1), shortconv (1) and mix (4) lose exponent-only
  readings until coordinate transport, mixing, mask, prefix and memory evidence is available.
  The conditional mix formula is not a standalone exponent. Plain feature_softmax (2) stays
  unknown. No-core refuses all required reads, including rotary; it never reuses a positive
  cached result. No waiver of an existing premise, or claim on shipped coefficients.

## Local verification before dispatch

Use the pinned master native library and cached runtime. In this Linux worktree:

```sh
export LEAN_NUM_THREADS=2
python tools/lean_cache.py build TensorEngine.Proofs.Core.GainSites \
  TensorEngine.Core.{Reads,TermIndex,Term,TermEval,ReadsDemand,Protocol,Member,ReadsApi,TermEvalApi,GainSites,GainSitesApi}:o.export \
  TensorEngine.{Ops,Ops.Elementwise}:o.export
python -m pytest -q tests/test_hooks_G.py tests/test_plants.py -k 'test_hooks_G or gain_sites'
```
