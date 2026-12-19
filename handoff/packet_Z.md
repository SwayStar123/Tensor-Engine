# Z — first pass on 2e0665dd317d30882a35175efbc705db4b86b82e

Not switched. Land only with integration glue, after HA (especially its independent backward-zero guard), the
stop/first domain contract and a reviewed finite-value wire. The isolated Linux test links lean_cache's C output.
Drop its shim fixture and ValueOrder.query when dispatch lands.

## Guarantees and limits

All fields: TensorEngine.Core.ValueOrder.read_sound on the **last node**, from Law at every DAG offset.
The slice is all inputs at fixed parameters for affinity; one port (all occurrences of that activation,
including aliases) or the parameter for order. The two endpoints are separate, simultaneous evaluations.
No assumption of a nonzero change is needed for either finite-step field.

|Field|Premises beyond the domain below|Consumer|Unknown|
|---|---|---|---|
|zero|true start flags imply whole-tensor zero|forward_zero / forward_value, solver and onset zero sweeps|false is no proof, not activity|
|not changes|true end flags imply whole-tensor zero; false moved flags imply equal values; same draw, factor and fixed buffers|onset._step_changes including changed_alone|may change, not guaranteed motion|
|affine|all-input slice; linear coordinate maps, including fixed offsets, and bilinear contractions|seeded, roles, absorption, scalar_maps, entrywise_cones, provenance, copies, affine_lineage|no credit; **no** parameter-only Jacobian inference|
|order inf|inactive ports constant on slice|step_damping._gradient_reads may omit edge|None, not inf|
|order 1|active projections differ at a,b; differences survive each linear map, nonconstant side of each product and do not cancel at sums (MapLaw, MulLaw, AddLaw)|same, multiply path orders|None, report undetermined|

At order one the conclusion is an exact line with a nonzero coefficient, not just tangent syntax.
State these local genericity conditions alongside BUILT_DERIVATIVE_ORDER before consuming it. They need not
hold for arbitrary user definitions (e.g. projections onto a zero row); with no such premise use None.
The theorem **does not** infer the expansion point, loss-gradient activity, stochastic independence or attainment.

Domain: exact real kernels, actual positive extents (including dynamic reduced axes and size reads),
finite inputs, parameters, gains, fixed shape reads, buffers and draws at both endpoints. Not a floating-point
overflow guarantee. Supply these premises or refuse; never reinterpret an unknown extent as singleton.
The wire checks recorded numeric tables/literals, rejects masked inputs, max/eligibility, selectors, one-hot,
Rec/slots and differential-bearing parameter reads. Division and real power here only compose fixed data
with a strictly positive divisor/base. Fold means exactly the executed step (run.py), not all repetitions.
Layout supplies linear maps for movement/sums, fixed padding offsets, and a bilinear map for binary Ein;
the product reduction is over actual coordinates and uses a proved visible factor at index 0. Law is the
kernel boundary, not a proof of the text parser, layout, torch implementation or arbitrary callbacks.

## Switch checklist

1. Dispatch `value.order` to ValueOrder.run in Core/Queries; register ValueOrder.read_sound under proved,
   import its proof and move its axiom print into Proofs/Core/Axioms. Add to release/import checks.
   Replace the local availability gate with core.verified (same UNAVAILABLE reply); register the fallback in
   test_core. Keep availability outside memoisation. Preserve the unsupported vs absent vs CoreError distinction.
2. In primitives/base.py bind `r = value_order.read(self, op, ...)`. For forward_zero use `z,pz`; for changes
   pass `z0,pz0,d,z1,dp` in that order. At reads assuming activity use `r.required(op)` before consuming a
   bit. Do not lose existing scalar row/domain checks, uniform fallback or backward_zero. Audit onset._values,
   _blocks and _step_changes, solve._build_rows/refute_premise/_propagate, roles._op_mean, input_set._reads
   and the mul source check: if loss of a proof
   can promote activity or drop a premise, refuse or carry unknown through those rows. State core.UNAVAILABLE once.
3. For affine use the all-input reply, retaining the separate ScalarAffine plain proof for parameter_jacobian.
   For gradient_order use `slot=i` (None for parameter); let step_damping._gradient_reads propagate None to
   the existing undetermined status, not to an absent edge. Delete diff.reads_value with its only caller;
   retain tangent for actual AD. Never treat Stop as a value cut.
4. **Do not globally replace the base methods with this partial domain.** Combine with HA and the other
   verified transfers first, preserving coverage of unrelated default cases. Unsupported nonlinear and masked
   orders need a stratum/visibility proof for further precision. No kind dispatch or fallback to first_order.
5. Remove these exact overrides and matching tests/primitive_hooks.json entries (17); delete first_order and
   its imports. Leave grouped/pool and their guards to their owners. Reconcile plants/exemptions and rerun V0.

- forward_zero: position_reduce, rope, scan, spatial_transform
- changes: hyper_residual, shortconv
- affine: position_reduce, spatial_transform
- gradient_order: contract, depth_push, depth_read, depth_stack, hyper_residual, keymask, mix, rope, scan

## Differential verdicts

- Corpus zeros and affinity match. Order 1 retained except: aliasing both sides of contract (quadratic),
  product scan (nonlinear), depth_read (normalised mixture), keymask (visibility/selection, including the
  detached selector). None is conservative; these are not claims of vanishing derivatives.
- Each change override checks one expansion. Scalar.Jet.bilinear proves both. On the full flag cube the
  second expansion additionally proves unchanged for 2 shortconv and 913 hyper_residual cases; no lost
  equality. E.g. x initially zero and unchanged, later not marked zero, taps moving: the old dw x1 term is
  live but dw x0 + w1 dx vanishes. For c0≠0, b0=0, c1=0, b1≠0, both write products are zero despite two
  live terms in dc b1 + c0 db. test_hooks_Z executes the shipped kernels for every such correction.
- No core: no zero/affine certificate, change possible, order unknown; the mandatory guard refuses.
  No evidence from a warm native cache. Recheck public derivations with the combined defaults before switching.
