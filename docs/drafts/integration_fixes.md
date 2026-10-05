# Integration fixes

## M1 — structural parameter dispatch

**Cause.** The frontend classified layout operations by membership in values from a negative linspace probe. Reductions,
scans, piecewise-constant functions, and active one-sided clamps could therefore look like layouts; the finite-difference
step was also too small for low-precision dtypes, and `call_module`/Bool results followed unsafe generic paths.

**Fix.** `_parameter_operation` now separates storage-sharing views from value maps, evaluates only detached clones under
`torch.random.fork_rng`, requires shape preservation and a sampled diagonal Jacobian at the real initial value, and uses a
dtype-aware step. Non-tensors remain metadata. Reductions, scans, singular maps, Bool outputs, and other structural changes
raise `FrontendError` with the operation and parameter. Copying `clone`/`contiguous` parameter operations are deliberately
not accepted as layouts: without an operation-specific reconstruction, equality alone cannot prove layout semantics.
The obsolete autograd/no-grad branch, membership probe, and unused perturbation arrays were removed.

**Files/tests.** `tensor_engine/frontend.py` (parameter probing and atomic multiplier setup);
`tests/test_frontend.py` (layout/metadata and regular-map positives, reduction/scan/piecewise/Bool negatives, RNG state).

## S1 — sampled-Muon resume

**Cause.** Cold-cache resume splits for `MuonNoise` had been removed and its docstring described an obsolete switch.

**Fix.** Restored splits 7, 12, and 14 without a hard-coded `t0`, and corrected the docstring. The deterministic sampled
maps do not switch in this 30-step pure-noise scenario, so there is no honest after-switch case to add.

**Files/tests.** `tests/test_optimizer_state.py::test_resumed_run_is_the_uninterrupted_run`.

## S2 — code generation and original names

**Cause.** Generation consumed post-parametrization names and deferred invalid pretrained/constant-map multipliers until
generated code ran.

**Fix.** INIT, GROUPS, parameter multipliers, and `Traced.param_groups` now use the shared original-name mapping. Generation
rejects non-unit multipliers for pretrained and constant-map parameters immediately.

**Files/tests.** `tensor_engine/frontend.py`, `tensor_engine/codegen.py`, and `tests/test_codegen.py` (already-parametrized
model and generation-time rejection).

## S3 — atomic multiplier application

**Cause.** Validation and registration were interleaved, so a late error could leave earlier parameters parametrized.

**Fix.** Both engine and generated runtimes collect and validate all parameter registrations and module factors before
performing any registration.

**Files/tests.** `tensor_engine/frontend.py`, `tensor_engine/codegen.py`, and setup-order/error tests in
`tests/test_codegen.py`.

## S5 — constant-map assumptions

**Cause.** The former structural probe did not establish the documented elementwise, regular-map premise at the actual
initial value.

**Fix.** The frontend now establishes fixed O(1) initialization plus finite, nonzero `f` and sampled diagonal `f'` before
adding “regular map of a constant parameter” to `Graph.stated`; derivation carries `Graph.stated` into
`Derivation.stated`. Nonconstant, zero-derivative, nonfinite, and non-unit-multiplier paths are rejected (the latter in both
`Traced` and `generate`). Constant-map rules have unit init-scale in the covered derivations, so `init_plan` does not alter
the constant; no separate ratio correction is needed.

**Files/tests.** `tensor_engine/frontend.py`, `tensor_engine/solve.py`, `tests/test_frontend.py`, and `tests/test_codegen.py`.

## S6 — confinement floor

**Cause.** The prior 48x48 integration test's sampled-map interpolation estimate was zero after noise subtraction; its
positive floor came from the early-step remainder, so its docstring overstated what it tested.

**Fix.** The docstring now says this explicitly. A focused test injects a view with known interpolation error and verifies
that `confinement_floor` includes it. `SampledMapView.interpolation_error` documents that its noise-subtracted estimate can
be zero.

**Files/tests.** `tensor_engine/sampled_map.py`, `tests/test_confinement_early.py`.

## S7 and sampled-map cleanup

**Cause.** A minimum draw batch of 32 violated the old memory cap, while repeated concatenation made cache growth
quadratic. Statistics were duplicated between the mutable store and immutable views.

**Fix.** Logical chunks/pilots remain fixed at 32, but each chunk is drawn in memory-bounded sub-batches from its own
generator in a prefix-stable interleaved `(a,z)` order. The store keeps a chunk list; only `SampledMapView` owns statistics,
interpolation, and calls. Borrowed method aliases and view `source`/`refine` were removed. Cache keys include device.
Confinement views are cached for each optimizer step.

**Files/tests.** `tensor_engine/sampled_map.py`, `tensor_engine/torch_optim.py`, and `tests/test_confinement_null.py`
(partition/sub-batch identity and immutable views).

## Nits

- `Derivation.stated` documents `Graph.stated`; graph imports were ordered.
- `NORM_EPS_DOMINANCE` states the executor's concrete `1e-12` epsilon and the corresponding RMS regime.
- `ConformanceCase.run` rejects empty expected-quantity sets.
- Fraction sign formatting works on all supported Python versions.
- Cross-architecture smoke tests skip when CIFAR-10 data is absent.

**Files/tests.** `tensor_engine/{solve.py,graph.py,assumptions.py,validate.py}` and
`tests/{test_claims_positivity.py,test_xarch_smoke.py}`.
