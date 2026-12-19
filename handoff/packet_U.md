# U — population capture (first pass)

Pinned master 2e0665dd317d30882a35175efbc705db4b86b82e. No live dispatch or consumer edits.
The site reader is conditional on **joint** evidence, not a way of obtaining unconditional
population credit from marginal exponents. A read is the actual output of one invocation;
a write is a history segment or the entire scaled addend, **not** the unweighted branch.

## Switch (after reviewed CP, F and H)

1. Import Core.CaptureLaw in Core/Queries, dispatch `capture.law` to `CaptureLaw.query` and
   register the theorems below under that key. Move their prints to Proofs/Core/Axioms
   and import Proofs.Core.CaptureLaw there. Delete the standalone export, the temporary
   test link and injected `ask`; register the unavailable branch with core.verified and its
   fallback tests. Rebuild the native core, check direct imports, release and generated files.
2. Unify the Value fixture with CP's law/uses/stated/scale/attained (keep gate node pairs
   and refusal reason). Feed actual solved site scales, factor observations including
   fixed ONE, attainment and assumptions from the **same** sweep. Never infer attainment
   from the law. Don't enable a stronger fallback in a CP cache. Use F's update binding
   for writes and H's schedule on the same definition. Respect the ordinary valued wire's
   admitted layouts and the actual window maps; unsupported encodings refuse.
3. In capture.input_laws replace derive_result's three separate reads by one result.
   Propagate its ledger even on UNKNOWN; keep unmet requirements distinct from assumptions
   actually accepted. Replace combine and param_input_laws' leading-use pruning with CP's
   verified joint join, including the actual matrix activation ports. Until covered, a
   stream fixed point / multiple use is UNKNOWN with the union of ledgers, not another
   application of a one-step theorem. On nonconvergence refuse. Don't let a Law alone
   certify a transform: require_input_laws must reject a required unknown or unaccepted
   coupling. certificates/_capture and _persistence must keep the law premises, distinguish
   conditional from derived and not grant frame, persistence or descent from UNKNOWN.
   Carry site identifiers and held factors into the exported Muon ledger. Preserve the
   independent rank/row-space/VJP and cotangent hypotheses. Without the core retain
   core.UNAVAILABLE once, refuse mandatory certificates, skip neither scale work nor F refusals.
4. Remove the second lookup from defn/premises.capture_stated and the duplicate H lookup
   from Primitive.capture_stated once CP also binds the other transfers. In primitives/base
   replace capture_law/inputs and capture_write_law/inputs/scale projections with CP site
   data; keep F's non-capture consumers. Bind through the operation calculus (not a kind
   switch). Remove obsolete imports and migrate factor/scale plants and tests of old
   overrides; replace fake attr-only ops with real terms.
5. Remove these exact override/primitive_hooks.json pairs (14 + 8):
   - Both: concat, depth_push, depth_read, hyper_residual, keymask, mix, pool, sinkhorn.
   - Law only: depth_stack, expand, grouped, position_reduce, rope, shortconv.
   - grouped inherits MatrixUse.capture_law: delete **once** with CP's linear entry.
     Don't delete the base defaults independently of CP or restore pre-F overrides.

## Typed reply → guarantee → consumers

All names below are in TensorEngine.Core.CaptureLaw. The parser, Defn/kernel correspondence,
external layout and actual row enumeration are differential boundaries. Apply at **each**
size on **every** ray with the same constants and finite dictionary budget. The statistical
domain is finite uniform empirical rows (multiplicities allowed); no continuous-law or
large-sample limit follows from these theorems.

|Field|Theorem and hypotheses|Use / unknown|
|---|---|---|
|Executable values|eval_run: Term.eval on evaluable terms; Run extends Term.step to an actual fixed single-source index map (including zero padding), offset Cat and one Fold step with supplied history.|site_sound identifies the root, actual additive term or offset history segment. No loop, masked infinity or selection credit.|
|ports, gates|ledger_sound: every ordered input port (including aliases) and every recorded multiplication coefficient; signals follow the non-gate paths from the selected site.|Union upstream requirements, hold these exact nodes fixed within each pair. No negative independence inference.|
|frame|frame_sound: deterministic image of at most B joint environment/address templates, including leaves, history and row address (CONTEXTS).|At most B dictionary vectors, not a training-time gap or drift result.|
|mean|mean_sound: PAIR on signal inputs, fixed layout, paired row addresses, gates held, common executed reference row, positive energy and uniform upper budget C relative to the reference.|Shared fraction in [1/C,1], not gradient alignment.|
|diffuse|diffuse_sound: PAIR with opposite input data, gates held per pair; positive energy.|Zero shared fraction, hence O(1/n). No covariance, rank or independence claim.|
|spread|spread_sound: H schedule plus BOUNDED_LOGITS and **additional** SPREAD on actual final entries, b > 0 and uniform K. Positive total energy.|Shared fraction in [1/K²,1], not exact balancing.|
|scale, attained|Opaque CP observations only; no power comparison, attainment or dominance claim.|Never omit any operand. No evidence → UNKNOWN, every upstream requirement, no certificate.|

Dynamic products require declared JOINT_CAPTURE_INDEPENDENCE **and** the pairing; disjoint
operand identities only reject obvious aliasing, never prove independence. All these premises
are obligations, not facts discharged by a matcher. No domain-wide upgrade from a finite probe.

## Differential decisions

The corpus test enumerates the Cartesian product of input laws in both joint modes on
every U occurrence. At equal RMS scales, the returned tag is the shipped tag or UNKNOWN
except for an executed identity (zero-angle rotation). Even equal tags now have explicit
joint premises. Missing factors, unsupported instructions, first masks, differentials,
moving buffers and draws give UNKNOWN. No native core: all 14 give UNKNOWN on all ports,
including after a warm read. Protocol errors are not unsupported operations.

- expand and depth_stack: retain unary laws; grouped: likewise for supported feature
  contractions. No iid matrix or trained-scale assumption silently guarantees survival.
- concat/depth_push: uniform FRAME or DIFFUSE under the corresponding stronger premise;
  no joining different tags or co-leading means. A push write uses the singleton segment.
- hyper_residual: no mixing exemption. The full step needs joint diffuse support; the
  isolated write needs the actual factor and held independent write coefficient. A
  depth-only ray erases any strict width advantage in the stream probes. Even a strictly
  lower term can add infinitely many dictionary entries or change a diffuse fraction.
- depth_read (including partial): the score reads its values. No independent-gate proof.
  keymask: the sentinel is not a real population vector. Both are UNKNOWN.
- mix/pool: no averaging marginal laws. Only a disjoint, declared joint diffuse
  transfer under the coupling, including an actual weight/logit premise. Overlap with
  nonzero padding and an aliased weight/value refuse that inference.
- position_reduce and shortconv: no automatic mean from a frame; supported sums and
  fixed-window maps may preserve paired mean/diffuse. Unsupported tables give UNKNOWN.
- rope: unsupported angular programs are UNKNOWN. The identity term retains its input
  under the stronger premise: kernel check with position_scale=0 (master F/M → U).
- sinkhorn: retain MEAN only with the executed spread bound and H premises; include
  logits and their ledger. A uniform mixture of n cyclic permutations has both sums
  one but share 1/n. Logits concentrating this way as n grows need not satisfy master's
  bounded-logits premise. This is not a counterexample under that premise.

## First-pass reproduction (Linux)

With the pinned master's native core and cached runtime, LEAN_NUM_THREADS=2:

```sh
python tools/lean_cache.py build TensorEngine.Proofs.Core.CaptureLaw \
  TensorEngine.Core.{Reads,TermIndex,Term,TermEval,ReadsDemand,Protocol,Member,ReadsApi,TermEvalApi,CaptureLaw}:o.export \
  TensorEngine.{Ops,Ops.Elementwise}:o.export
python -m pytest -q tests/test_hooks_U.py tests/test_plants.py -k 'test_hooks_U or capture_proof'
```
